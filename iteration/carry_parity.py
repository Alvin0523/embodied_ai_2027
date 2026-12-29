"""After a run, verify the live packing path on raw dev frames against the saved cache."""
from types import SimpleNamespace
from carry_policy import *
from carry_data import J,load,mark,record
import json
@torch.inference_mode()
def check(m,idx):
    episodes=[int(p.stem) for p in sorted((R/'cache').glob('*.pt')) if record(int(p.stem))['split']=='dev']
    assert len(episodes)==49
    ep=episodes[idx]
    d=torch.load(R/'cache'/f'{ep:03}.pt',weights_only=True,map_location='cpu')
    assert d['dev'].all()
    _,a,s=load(ep);g,_=mark(a)[2:]
    with np.load(J/'frames'/f'{ep:03}.npz') as z:images={c:z[c] for c in CAMS};ix=z['ix']
    errors=[]
    for j in [int((d['delta']-56).abs().argmin()),len(d['ix'])//2,int(d['remaining'].abs().argmin())]:
        t=int(d['ix'][j]);i=int(np.where(ix==t)[0][0])
        obs={c:images[c][i] for c in CAMS};raw=torch.tensor(s[t:t+1])
        def example():
            return SimpleNamespace(m=m.m,ensemble=m.ensemble,proj=m.proj,cmd=[torch.from_numpy(a[g:t])],grasp_tick=0,votes=0,carry_log=[],release_tick=None)
        live=example()
        out=Placement.pack(live,obs,raw,arm_state(raw))
        x=torch.cat([d[k][j:j+1] for k in ('vis','arm','prev','body')],1)
        y=[];f=[]
        for net,z in m.ensemble:
            p,_=net(d['im'][j:j+1].cuda().float()/127.5-1,((x-z['mx'])/z['sx']).clamp(-5,5).cuda())
            b=p[0,:,:21].cpu()*z['sy']+z['my']
            if z['info']['config']['relative']:b[:,:18]+=d['prev'][j]
            y.append(b);f.append(p[0,:,21:].cpu())
        y=torch.stack(y).mean(0);f=torch.stack(f).mean(0)
        v=torch.where(f[:,2:]>0,0.,y[:,18:21]).clamp(-2.,2.)
        grip=torch.where(f[:,:2]>0,-1.,1.);grip[:,1]=-1.
        expected=decode(torch.cat([y[:,:18],grip,wheels(v)],1),None,'absolute6').repeat_interleave(4,0)
        errors.append(dict(t=t,max_abs=float((expected-out).abs().max()),right_mm=float((expected[:,7:10]-out[:,7:10]).norm(dim=1).max()*1000),release_difference=abs(float(f[0,1].sigmoid())-live.carry_log[0][1])))
    print('Placement raw dev parity',ep,errors,flush=True)
    return dict(episode=ep,errors=errors)

if __name__=='__main__':
    import sys
    from joint_features import Whole
    from front_data import projection
    from approach_confirm import S,atomic
    k=int(sys.argv[1])
    r=json.loads((S/'guardedC04.json').read_text())[k]
    p=next((S/'guardedC04').glob(f'{k}-*/summary.json')).parent
    if not (p/'parity.json').exists():
        context=SimpleNamespace(m=Whole(),guard=SimpleNamespace(min_quiet=10),proj=projection().cuda())
        Placement.configure(context,r['carry_pair'])
        atomic(p/'parity.json',check(context,k))
