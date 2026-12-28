"""CPU checks for native history, future label alignment and observation distributions."""
from pathlib import Path
import numpy as np
import torch
from generalist_codec_audit import train_rows, load, save
from generalist_codec_check import ARCHIVE,RUNS
from generalist_codec import fk,accepted,encode,decode
from geometry import mat

CACHE=Path('out/recheck/generalist/aligned-v1')
# These are public tick lags, never sparse cache row numbers.
LAGS=(0,4,12,32,64)
FUTURE=(16,36,72)
def read(p):return torch.load(p,map_location='cpu',weights_only=True,mmap=True)
def peak(t):return float(t.abs().max())
def body(a):
    projection=a.new_tensor([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]])/4
    return a[:,16:]@projection

def observation(q,b):
    measured=fk(q)[:,0]
    return torch.cat([measured[...,:3,3].flatten(1),measured[...,:2,:3].flatten(1),q,b],-1)
def history(signal,rows,stride):
    lags=torch.tensor(LAGS)
    assert not (lags%stride).any()
    a=signal[(rows[:,None]-lags[None,:]//stride).clamp_min(0)]
    return torch.cat((a[:,0],(a[:,:1]-a[:,1:]).flatten(1)),1)
def verify(r,d,stats):
    assert r['split']=='train'
    _,an,qn,_=load(r)
    q,a=torch.from_numpy(qn),torch.from_numpy(an)
    ix=d['ix']
    measured=observation(q,torch.cat([torch.zeros(1,3),body(a[:-1])]))
    c=history(measured,ix,1)
    hgap=peak(c-d['context'])
    assert hgap<1.e-6
    assert not d['context'][0,95:].any()
    cmd=a[ix[:,None]+torch.arange(16)]
    y=encode(cmd)
    assert torch.equal(y,d['target'])
    z=(y-stats['mu'])/stats['sd']
    pred=decode(z*stats['sd']+stats['mu'])
    matrix_gap=peak(mat(pred[...,:14].unflatten(-1,(2,7))[...,3:])-mat(cmd[...,:14].unflatten(-1,(2,7))[...,3:]))
    e=peak((cmd-pred)[...,[0,1,2,7,8,9,14,15,16,17,18,19]])
    assert e<2e-6 and matrix_gap<2e-6
    future_gap=0.
    for i,lead in enumerate(FUTURE):
        valid=ix+lead<len(a)
        assert torch.equal(valid,d['valid'][:,i])
        start=ix[valid]
        end=start+lead
        odom=body(a)[start[:,None]+torch.arange(lead)].sum(1)/50
        fut=torch.cat([measured[end,:6]-measured[start,:6],odom,-a[end,14:16]],1)
        future_gap=max(future_gap,peak(fut-d['future'][valid,i]))
    assert future_gap<3.e-6
    return dict(episode=int(r['episode']),batch=int(r['batch']),windows=len(ix),context_max=hgap,future_max=future_gap,
                norm_roundtrip=e,matrix_roundtrip=matrix_gap)

def describe(c,stats):
    z=(c-stats['hm'])/stats['hs']
    z=z.view(len(z),len(LAGS),98)
    q=z[:,:,18:95]
    groups={'wrist':z[:,:,:18],'passive':q[:,:,6:46],'active_wheels':q[:,:,1:5],
        'arms':q[:,:,50:65],'grip':q[:,:,[65,69]],'velocity':z[:,:,95:98]}
    out={}
    for name,x in groups.items():
        largest=x.abs().flatten(1).amax(1)
        out[name]=dict(max_abs_z=peak(x),p99_abs_z=float(torch.quantile(largest,.99)),
            any_z8=float((largest>8).float().mean()),any_z20=float((largest>20).float().mean()))
    return out

def main():
    torch.set_num_threads(1)
    rows=train_rows();stats=read(CACHE/'stats.pt')
    assert stats['episodes']==len(rows) and not stats['mu'][21:].any() and (stats['sd'][21:]==1).all()
    sample=set()
    for batch in ('1','2','3','4'):
        pool=[i for i,r in enumerate(rows) if r['batch']==batch]
        sample.update(pool[k] for k in (0,len(pool)//4,len(pool)//2,3*len(pool)//4,len(pool)-1))
    stream=[];checks=[];moving=[];grips=[];offsets=[];nrow=nunique=0;total=0
    for i,r in enumerate(rows):
        ep=int(r['episode'])
        d=read(CACHE/f'{ep:03d}.pt')
        assert not d['dev'].any() and (d['episode']==ep).all()
        assert d['ix'][0]==0 and not d['context'][0,95:].any()
        assert torch.isfinite(d['context']).all()
        stream.append(d['context'].clone())
        nrow+=len(d['ix'])
        moving.append(d['target'][:,0,18:21].clone())
        grips.append(d['target'][:,0,21:23].clone())
        offsets.append(d['ix'].clone())
        nunique+=int(torch.unique(d['ix'][:,None]+torch.arange(16)).numel())
        total+=int(r['frames'])
        if i in sample:
            checks.append(verify(r,d,stats))
            print('verified',i,ep,checks[-1]['windows'],flush=True)
    c=torch.cat(stream)
    assert nrow==len(c)==stats['training']
    assert torch.allclose(c.mean(0),stats['hm'],atol=1.e-6)
    assert torch.allclose(c.std(0).clamp_min(.02),stats['hs'],atol=1.e-6)
    report=dict(train_episodes=len(rows),selected_windows=nrow,unique_actions_covered=nunique,total_actions=total,
                checked_examples=checks,context={'train':describe(c,stats)})
    v,g,t=map(torch.cat,[moving,grips,offsets])
    def part(m):
        return dict(windows=int(m.sum()),speed_over_002=float((v[m].norm(dim=1)>.02).float().mean()),
                    grip_close=(g[m]>0).float().mean(0))
    report['observed_groups']={'all':part(t>=0),'initial':part(t==0),'early':part(t<=160),'later':part(t>=1000)}
    for run in RUNS:
        with np.load(ARCHIVE/run/'robot.npz') as x:
            q,prev=[torch.from_numpy(x[k]) for k in ('q','prev')]
            stride=int(x['stride'])
        h=history(observation(q,prev[:,16:]),torch.arange(len(q)),stride)
        report['context'][run]=describe(h,stats)
    save('context.json',report)
    print('PASS',nrow,nunique,total,report['observed_groups'])
if __name__=='__main__':main()
