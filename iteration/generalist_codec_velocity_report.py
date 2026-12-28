"""CPU reproduction of full base labels, transform sensitivity, and rollout motion audit."""
import sys,json
from pathlib import Path
import torch,numpy as np
from geometry import fk,mat
from generalist_codec import accepted
from generalist_codec_velocity import DEV, G,dev,td,save,sample_data,evaluate,profile

def report(pred,reference=None):
    out=dict(n=len(pred))
    if not len(pred):return out
    diff=pred if reference is None else pred-reference
    speed=diff[...,:2].norm(dim=-1)
    yaw=diff[...,2].abs()
    out.update(xy_mps=float(speed.mean()),yaw_rad_s=float(yaw.mean()),
               xy_q50_q90_q99=np.quantile(speed.numpy(),[.5,.9,.99]),
               yaw_q50_q90_q99=np.quantile(yaw.numpy(),[.5,.9,.99]),
               xy_fraction_over_02=float((speed>.02).float().mean()),
               mean_command=pred.double().mean((0,1)))
    if reference is not None:
        out['reference_mean_xy']=float(reference[...,:2].norm(dim=-1).mean())
    return out
def slices(prev,truth=None):
    xy=prev[:,:2].norm(dim=-1);yaw=prev[:,2].abs()
    idle=(xy<.01)&(yaw<.01)
    moving=(xy>.1)|(yaw>.1)
    if truth is None:return dict(prior_idle=idle,prior_moving=moving)
    following=truth[:,:,:2].norm(dim=-1)
    turns=truth[:,:,2].abs()
    still=(following.amax(1)<.01)&(turns.amax(1)<.01)
    active=(following.amin(1)>.1)|(turns.amin(1)>.1)
    return dict(sustained_idle=idle&still,sustained_motion=moving&active,
                acceleration=idle&((following.amax(1)>.04)|(turns.amax(1)>.04)),
                deceleration=moving&still)
def development():
    models,target=dev()
    with np.load(DEV/'0/predictions.npz') as z:
        episode=z['episode']
        idx=z['ix']
    previous=torch.empty(len(idx),3)
    for ep in np.unique(episode):
        d=td(G/'tracks-v1'/'dev'/f'{ep:03}.pt')
        assert d['split']=='dev' and d['episode']==int(ep)
        mask=episode==ep
        previous[mask]=d['feedback'][idx[mask],16:]
    buckets=slices(previous,target)
    results={}
    for name,p in models:
        results[name]={k:report(p[m],target[m]) for k,m in buckets.items()}
    return results
def rollout(path):
    with np.load(path/'robot.npz') as f:
        q,p,r=[torch.tensor(f[k]).double() for k in ('q','p','r')]
        assert np.array_equal(f['tick'],4*np.arange(len(q)))
    with np.load(path/'trace.npz') as f:
        action=accepted(torch.from_numpy(f['cmd']))[:,16:].reshape(-1,4,3)
        assert len(action)==len(q)
    wrist=fk(q)[:,0,0].double()
    R=(mat(r[:,0])*q.new_tensor([1.,-1.,-1.]))@wrist[:,:3,:3].transpose(-1,-2)
    base=p[:,0]-(R@wrist[:,:3,3:4]).squeeze(-1)
    velocity=(R[:-1].transpose(-1,-2)@base.diff(dim=0).unsqueeze(-1)).squeeze(-1)/.08
    turn=R[:-1].transpose(-1,-2)@R[1:]
    yaw=torch.atan2(turn[:,1,0],turn[:,0,0])/.08
    measured=torch.cat([velocity[:,:2],yaw[:,None]],1)
    return measured,action[1:]
def live():
    inputs=[]
    individual={}
    for f in sorted(Path('out/recheck').glob('night-generalist-live-*/[0-9]*/[0-9]*/robot.npz')):
        p=f.parent
        info=json.loads((p/'summary.json').read_text())
        assert info['prefix']==4 and info['rate']==50 and not info['assisted']
        prior,action=rollout(p)
        inputs.append((prior,action))
        individual[str(p)]={k:report(action[m]) for k,m in slices(prior).items()}
    p,a=map(torch.cat,zip(*inputs))
    return dict(conditions='Past measured motion estimated from independent public wrists over previous 4 ticks. Prior idle has xy and yaw below .01. Prior moving has either over .1. Future objectives are unknown, so command size is not a rollout prediction error.',
                count=len(inputs),combined={k:report(a[m]) for k,m in slices(p).items()},runs=individual)
def main():
    torch.set_num_threads(1)
    if '--full' in sys.argv:
        allv,win,rows=sample_data()
        save('base-labels.json',dict(train=profile(allv),cache=profile(win)))
        save('base-sensitivity.json',evaluate(allv,win,rows))
    report_live=live();report_dev=development()
    save('base-conditions.json',dict(live=report_live,dev=report_dev))
    print('live',report_live['count'],report_live['combined'])
    for k in list(next(iter(report_dev.values())).keys()):
        v=[row[k] for row in report_dev.values()]
        print(k,v[0]['n'],[round(x,5) for x in sorted(row['xy_mps'] for row in v if row['n'])])
if __name__=='__main__':main()
