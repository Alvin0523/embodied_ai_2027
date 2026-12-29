"""Learn sparse human subgoals and dense corrections. Labels are offline wrist-motion proxies."""
import torch,json
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path
ROOT=Path('out/recheck/intent-goal')
NAMES=['approach','align','rise','support']
AXES=[0,1,2,7,8,9]
def data():
    d=torch.load('out/approach-study/front/inside/cache.pt',weights_only=True,map_location='cpu',mmap=True)
    key,order=(d['episode']*100000+d['ix']).sort()
    assert (key.diff()>0).all()
    t,ep,phase,offset,dev=[d[k][order] for k in ('ix','episode','phase','offset','dev')]
    y=d['target'][order]
    ix=torch.arange(len(t))
    # Obtain the command immediately before each image from a strictly earlier window.
    prev=ix-1
    dt=t-t[prev]
    valid=(dt>0)&(dt<=16)&(ep[prev]==ep)
    last=y[prev,(dt-1).clamp(0,15),:6]
    assert torch.allclose(y[prev[valid],dt[valid],:6],y[valid,0,:6],atol=1e-6)
    # First sampled pre-lift and peak from expert trajectories, never used as inputs.
    first=torch.full((int(ep.max())+1,),len(t),dtype=torch.long)
    def onset(p):
        z=first.clone()
        j=phase>=p
        z.scatter_reduce_(0,ep[j],ix[j],reduce='amin')
        assert (z[ep]<len(t)).all()
        return z[ep]
    apex=onset(2)
    align=onset(1)
    engage=torch.minimum(apex,torch.searchsorted(key,key[align]+24))
    before=torch.maximum(align-4,torch.searchsorted(key,ep*100000))
    stage=(ix>=before).long()+(ix>=engage).long()+(ix>=apex).long()
    # The support slice has almost stationary left hand. Never copy a subsequent right reach.
    support=stage==3
    quiet=(y[:,:,:3]-last[:,None,:3]).norm(dim=-1).amax(1)<.020
    valid &= (offset<=-16)&(y[:,:,22]>0).all(1)&(~support|((t-t[apex]<48)&quiet))
    event=torch.where(stage==0,before,torch.where(stage==1,engage,apex))
    fixed=torch.minimum(torch.searchsorted(key,key+36),apex)
    # For quiet support we supervise the left hand's short stable pose in both arms of the test.
    z=d['vis'][order].view(-1,3,4,64)
    body=d['body'][order];arm=d['arm'][order,:6]
    x=torch.cat([z[:,0].flatten(1),z[:,1:].mean(2).flatten(1),arm,body,last-arm],1)
    targets={}
    for mode,idx in [('fixed',fixed),('event',event)]:
        idx=torch.where(support,ix,idx)
        assert (ep==ep[idx]).all() and (idx>=ix).all()
        dst=y[idx,0,:6].clone()
        dst[support,:3]=y[support,12:16,:3].mean(1)
        dst[support,3:]=last[support,3:]
        targets[mode]=torch.cat([dst-last,body[idx,:3]-body[:,:3]],1)[valid]
    # Four executed ticks, same aggregation as the deployed spatial controller.
    step=y[:,:4,:6].mean(1)-last
    step[support,3:]=0.
    tr,va=(~dev[valid]).nonzero().flatten(),dev[valid].nonzero().flatten()
    counts={}
    for k,j in [('train',tr),('dev',va)]:
        counts[k]=dict(episodes=int(ep[valid][j].unique().numel()),windows=stage[valid][j].bincount().tolist())
    assert counts['train']['episodes']==802 and counts['dev']['episodes']==49
    print(counts,flush=True)
    return x[valid],stage[valid],step[valid],targets,tr,va,counts
class Intent(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(408,160),nn.LayerNorm(160),nn.SiLU(),nn.Dropout(.08),nn.Linear(160,128),nn.SiLU())
        self.intent=nn.Linear(128,13)
        self.actor=nn.Sequential(nn.Linear(128+13+24,96),nn.SiLU(),nn.Linear(96,6))
    def forward(self,x):
        h=self.enc(x)
        v=self.intent(h)
        act=self.actor(torch.cat([h,v[:,:4].softmax(1),v[:,4:],x[:,384:]],1))
        return v[:,:4],v[:,4:],act
def fit(d,mode,seed):
    torch.manual_seed(seed)
    x,s,a,targets,tr,va,counts=d
    g=targets[mode]
    def scale(t,floor):
        parts=t[tr]
        mu=parts.mean(0);sd=parts.std(0).clamp_min(floor)
        return mu,sd,((t-mu)/sd).clamp(-5,5)
    mx,sx,u=scale(x,.008)
    mg,sg,v=scale(g,.03)
    ma,sa,b=scale(a,.003)
    w=s[tr].bincount().float().rsqrt()[s[tr]]
    model=Intent()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(24):
        if epoch==17:opt.param_groups[0]['lr']=.00045
        for j in tr[torch.multinomial(w,len(tr),replacement=True)].split(512):
            logits,goals,y=model(u[j])
            loss=F.smooth_l1_loss(y,b[j])+.45*F.smooth_l1_loss(goals,v[j])+.22*F.cross_entropy(logits,s[j])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    model.eval()
    with torch.no_grad():
        logits,goals,y=model(u[va])
        pred=y*sa+ma
        def mm(error):return error.view(-1,2,3).norm(dim=-1)*1000
        report=dict(mode=mode,seed=seed,accuracy=float((logits.argmax(1)==s[va]).float().mean()),counts=counts)
        for i,k in enumerate(NAMES):
            q=s[va]==i
            action=mm(pred[q]-a[va][q])
            stay=mm(a[va][q])
            report[k]=dict(wrist_mm=action.mean(0).tolist(),hold_mm=stay.mean(0).tolist(),
                           phase_recall=float((logits[q].argmax(1)==i).float().mean()))
        report['rise_align_mm']=float(mm(pred-a[va])[(s[va]==1)|(s[va]==2)].mean())
        print(report,flush=True)
        assert torch.isfinite(pred).all()
        torch.save(dict(state=model.state_dict(),mx=mx,sx=sx,ma=ma,sa=sa,mg=mg,sg=sg,report=report),ROOT/f'{mode}-{seed}.pt')
        (ROOT/f'{mode}-{seed}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    d=data()
    for seed in [110,111]:
        for mode in ['event','fixed']:fit(d,mode,seed)

