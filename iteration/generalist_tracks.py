"""Per-tick training annotations in the current robot frame and causal feedback.
Each tensor is indexed at observation t. feedback[t] is the public action from
t-1. There is no upcoming command or time index in the serving input.
"""
from concurrent.futures import ProcessPoolExecutor
from generalist_data import ROOT,manifest
from generalist_codec import previous
from generalist_codec_tracks import labels,odometry
from ground_data import load
from night_start import allowed
from pathlib import Path
import os,torch,hashlib,json
T=ROOT/'tracks-v1'
LEADS=(4,16,48)
def make(row):
    i=int(row['episode'])
    assert allowed(ROOT)
    name=T/row['split']/f'{i:03}.pt'
    assert not name.exists()
    _,act,raw=load(i)
    assert hashlib.sha256(act.tobytes()).hexdigest()==row['action_hash']
    a,q=torch.from_numpy(act),torch.from_numpy(raw)
    n=len(a)
    t=torch.arange(n)
    feedback=previous(a,t)
    assert feedback.shape==(n,19) and (feedback[0]==0).all() and torch.equal(feedback[1:,14:16],a[:-1,14:16])
    motion,mask=labels(q,a,t,leads=LEADS)
    ix=(t[:,None]+torch.tensor(LEADS)).clamp_max(n-1)
    R,p=odometry(a)
    body=(R[t,None].transpose(-2,-1)@(p[ix]-p[t,None])[...,None]).squeeze(-1)
    theta=(R[t,None].transpose(-2,-1)@R[ix])
    yaw=torch.atan2(theta[:,:,1,0],theta[:,:,0,0])
    world=torch.cat((motion,body[:,:,:2].float(),yaw[:,:,None].float(),-a[ix,14:16]),2)
    assert world.shape==(n,3,11) and torch.isfinite(world).all() and torch.isfinite(feedback).all()
    payload=dict(split=row['split'],episode=i,feedback=feedback,world=world,mask=mask,leads=LEADS,
                 action_hash=row['action_hash'])
    tmp=name.with_suffix('.tmp')
    torch.save(payload,tmp)
    tmp.replace(name)
    def moments(x):
        x=x.double()
        return torch.stack((torch.ones_like(x).sum(0),x.sum(0),x.square().sum(0)))
    return i,n,row['split'],moments(feedback),moments(world[mask])
def stats(s,floor):
    n,s1,s2=s
    mean=s1/n
    return mean.float(),((s2-s1.square()/n)/(n-1)).clamp_min(0).sqrt().float().clamp_min(floor)
def main():
    torch.set_num_threads(1)
    assert allowed(ROOT) and int(os.environ['SLURM_CPUS_PER_TASK'])>=6
    (T/'train').mkdir(parents=True)
    (T/'dev').mkdir()
    seen=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for count,(i,n,split,f,w) in enumerate(pool.map(make,manifest())):
            if split=='train':seen.append((i,n,f,w))
            if count%100==0:print(count,i,n,flush=True)
    assert len(set(x[0] for x in seen))==802 and sum(x[1] for x in seen)==4064520
    pm,ps=stats(sum(x[2] for x in seen),.02)
    fm,fs=stats(sum(x[3] for x in seen),.02)
    assert all(torch.isfinite(v).all() for v in [pm,ps,fm,fs])
    out=dict(pm=pm,ps=ps,fm=fm,fs=fs,leads=LEADS,training=802)
    tmp=T/'stats.tmp'
    torch.save(out,tmp)
    tmp.replace(T/'stats.pt')
    print('PASS',len(seen),pm,ps,fm,fs,flush=True)
if __name__=='__main__':main()
