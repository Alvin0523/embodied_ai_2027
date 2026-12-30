"""Evaluate both wipe heads on identical held-out examples with the same preprocessing as deployment."""
from wipe_fit import *
from confirm_watch import O
def evaluate():
    shards=[torch.load(f,weights_only=True,map_location='cpu') for f in sorted((W/'data').glob('??.pt'))]
    d={k:torch.cat([q[k][q['dev']] for q in shards]) for k in shards[0]}
    x=inputs(d['x'],d['vl'],d['age']);prev=d['x'][:,18:36]
    a=d['y'][:,:,:21].reshape(-1,4,4,21).mean(2)
    cases={'hold':torch.cat([prev,prev.new_zeros(len(prev),3)],1)[:,None].expand_as(a)}
    for i,mode in enumerate(['relative','absolute']):
        vec=[]
        for j in [2*i,2*i+1]:
            z=torch.load(W/'models'/f'{j}.pt',weights_only=True,map_location='cpu')
            m=Net().eval();m.load_state_dict(z['net'])
            y=m(((x-z['mx'])/z['sx']).clamp(-5,5))*z['sy']+z['my']
            if i==0:y[:,:,:18]+=prev[:,None]
            vec.append(y)
        y=torch.stack(vec).mean(0)
        y[:,:,:18]=prev[:,None]+torch.clamp(y[:,:,:18]-prev[:,None],-z['cap'],z['cap'])
        vel=y[:,:,18:].clamp(-z['vel'],z['vel'])
        y[:,:,18:]=torch.where(vel.abs()<.013,0.,vel)
        cases[mode]=y
    rows=[]
    for name,y in cases.items():
        for subset,mask in [('all',d['age']>0),('transfer',(d['age']>=90)&(d['age']<=310)),('moving',a[:,0,18:20].norm(dim=1)>.05)]:
            err=(y-a)[mask]
            result=dict(method=name,group=subset,n=len(err),episodes=len(d['ep'][mask].unique()),first_mm=round(float(err[:,0,3:6].norm(dim=-1).mean()*1000),2),chunk_mm=round(float(err[:,:,3:6].norm(dim=-1).mean()*1000),2),wheel_xy=round(float(err[:,0,18:20].norm(dim=-1).mean()),4))
            print(result);rows.append(result)
    atomic(O/'GalBot-wipe-offline.json',json.dumps(rows,indent=2))
if __name__=='__main__':
    with torch.inference_mode():evaluate()
