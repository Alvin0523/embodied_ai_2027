"""EventVLA-inspired endpoint supervision versus a fixed 40-step future; no state leaks into execution."""
from carry_model import train,R,torch,os
def settings(k):
    return dict(seed=441+k%2,relative=True,plan=True,event=bool(k&2),descent=bool(k&4))

def event_targets(d):
    # Anchor on the first sustained grip's release command. Compute the base
    # change over the last four ticks from the demonstrated wheel velocities.
    e=d['episode']
    i=torch.where(d['remaining']==4)[0]
    assert len(i)==851 and len(e[i].unique())==851
    by_id=torch.full((int(e.max())+1,),-1,dtype=torch.int64)
    by_id[e[i]]=i
    j=by_id[e]
    assert (j>=0).all() and (e[j]==e).all()
    assert (d['ix'][j]+4==d['ix']+d['remaining']).all()
    v=d['target'][i,:4,18:21]
    start=d['body'][i,:3]
    yaw=start[:,2:3]+(v[:,:,2].cumsum(1)-v[:,:,2])/50
    c,s=yaw.cos(),yaw.sin()
    vel=torch.stack([c*v[:,:,0]-s*v[:,:,1],s*v[:,:,0]+c*v[:,:,1],v[:,:,2]],2)
    end=torch.zeros(int(e.max())+1,3)
    end[e[i]]=start+vel.sum(1)/50
    return torch.cat((end[e]-d['body'][:,:3],d['target'][j,4,:6]-d['prev'][:,:6]),1)
if __name__=='__main__':train(int(os.environ['SLURM_ARRAY_TASK_ID']),True)
