"""Frame-wise, teacher-forced checks on held out episodes. Does not estimate rollout success."""
from carry_model import *
from progress_watch import O,atomic
from geometry import decode,base
from live_model import wheels
def measure(d,ids):
    predictions=[];scores=[]
    for i in ids:
        z=torch.load(R/'models'/f'{i}.pt',map_location='cpu',weights_only=True)
        net=Carry().eval();net.load_state_dict(z['net'])
        x=torch.cat([d[a] for a in ('vis','arm','prev','body')],1)
        x=((x-z['mx'])/z['sx']).clamp(-5,5)
        pred=torch.cat([net(d['im'][j].float()/127.5-1,x[j])[0] for j in torch.arange(len(x)).split(128)])
        y=pred[:,:,:21]*z['sy']+z['my']
        if z['info']['config']['relative']:y[:,:,:18]+=d['prev'][:,None]
        predictions.append(y)
        scores.append(pred[:,:,21:])
    y=torch.stack(predictions).mean(0);flag=torch.stack(scores).mean(0)
    a=d['target'].reshape(-1,4,4,23).mean(2)
    vel=torch.where(flag[:,:,2:]>0,0.,y[:,:,18:21]).clamp(-2,2)
    grip=torch.where(flag[:,:,:2]>0,-1.,1.);grip[:,:,1]*=-1
    out=decode(torch.cat([y[:,:,:18],grip,wheels(vel)],2),None,'absolute6')
    assert torch.isfinite(out).all() and torch.allclose(base(out),vel,atol=1e-5)
    for i in (3,10):assert (out[:,:,i:i+4].norm(dim=-1)-1).abs().max()<1e-4
    h=(flag[:,0,1]>0)
    starts=[];missing=0;exact=0
    for e in d['episode'].unique():
        rows=torch.where(d['episode']==e)[0]
        idx=rows[h[rows]]
        if not len(idx):missing+=1
        else:starts.append(int(d['remaining'][idx[0]]))
        good=(h[rows] & (d['remaining'][rows].abs()<=12)).any()
        exact+=int(good)
    return dict(ids=ids,episodes=49,right_mm=round(float((y[:,:,3:6]-a[:,:,3:6]).norm(dim=2).mean())*1e3,2),release_vote_near_demo=exact,first_vote_over_12_steps_early=sum(s>12 for s in starts),no_vote=missing)
if __name__=='__main__':
    with torch.inference_mode():
        d=torch.load(R/'data.pt',map_location='cpu',weights_only=True)
        d={k:v[d['dev']] for k,v in d.items()}
        assert d['episode'].unique().numel()==49
        a=[measure(d,[i,i+1]) for i in range(0,8,2)]
        print(a)
        atomic(O/'GalBot-packing-validation.json',json.dumps(dict(note='Teacher-forced dev frames, one release vote suffices for this diagnostic. The rollout requires two successive votes.',methods=a),indent=2))
