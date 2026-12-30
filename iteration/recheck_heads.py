"""Two matched training seeds on frozen GalBot inputs. Offline screening, no score labels."""
from landing_model import L,point_features,torch,nn,F
from hand_intent import rot
from confirm_watch import atomic
from pathlib import Path
import sys,json,math,hashlib
R=Path('out/recheck')
methods=['control','hand','keypoints','history','ground','motion','combined','loss','relative','predict','track','rel_motion','rel_history','rel_hands','rel_full','rel_ground']
class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(402+14+64,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU())
        self.goals=nn.Linear(128,18+14+32)
        self.action=nn.Sequential(nn.Linear(128+64,128),nn.SiLU(),nn.Linear(128,4*9))
    def forward(self,x,gate):
        h=self.body(x)
        g=self.goals(h)
        return self.action(torch.cat([h,g*gate],1)).view(-1,4,9),g
def run(k):
    seed=1701+k%2
    name='curriculum' if '--practice' in sys.argv else methods[k//2]
    torch.manual_seed(seed)
    sampling={}
    d=torch.load(L/'combined.pt',map_location='cpu',mmap=True,weights_only=True)
    ep,ix=d['episode'],d['ix'];key=ep*10000+ix
    assert (key[1:]>key[:-1]).all()
    tr,va=[torch.where(d['dev']==b)[0] for b in [False,True]]
    assert len(ep[tr].unique())==802 and len(ep[va].unique())==49 and not torch.isin(ep[tr],ep[va].unique()).any()
    def at(h):
        t=key+h;j=torch.searchsorted(key,t).clamp_max(len(t)-1)
        ok=(key[j]==t)&(ep[j]==ep)
        return torch.where(ok,j,torch.arange(len(t))),ok
    def standardized(x,valid=tr):
        return ((x-x[valid].mean(0))/x[valid].std(0).clamp_min(.025)).clamp(-5,5)
    arm=d['arm'];pose=d['body'][:,:3];vis=d['vis']
    a=d['target'].reshape(len(ep),4,4,23).mean(2);true=torch.cat([a[:,:,:6],a[:,:,18:21]],2)
    pts,mask=point_features(d['points'])
    joint=name in ('combined','rel_full')
    mem=joint or name in ('rel_history','rel_hands','rel_ground')
    inject=name in ('keypoints','history','track') or mem
    x=standardized(torch.cat([vis,arm,d['body']],1))
    hist=x.new_zeros((len(x),64))
    previous,pair=at(-12);older,pair2=at(-24)
    # Coarse memory of the current and prior three-view detections plus wrist and base motion.
    # No depth, simulator object pose, future labels or episode id in controller input.
    if name=='history' or mem:
        cols=[]
        for j,ok in [(previous,pair),(older,pair2)]:
            h=torch.cat([pts[j],mask[j][:,[5,9,13]],(arm-arm[j])/.12,(pose-pose[j])/.18,(arm[j]-.5)],1)
            cols.append(h*ok[:,None])
        hist=torch.cat(cols,1).clamp(-5,5)
    if name in ('motion','rel_motion'):
        hist[:,:12]=torch.cat([(arm-arm[previous])/.1,(arm-arm[older])/.1],1)
    if name=='track':
        for j in [previous,older]:
            pts=torch.where((mask==0)&(mask[j]>0),pts[j],pts)
    x=torch.cat([x,pts if inject else pts*0,hist],1)
    assert x.shape[1]==480
    # Three future hand targets in the current mobile-base frame.
    goals=[];valid=[]
    for h in (12,24,36):
        j,ok=at(h)
        w=a[j,0,:6].reshape(-1,2,3).clone()
        world=w[...,:2]@rot(pose[j,2]).transpose(-1,-2)+pose[j,None,:2]
        w[...,:2]=(world-pose[:,None,:2])@rot(pose[:,2])
        goals.append(standardized(w.flatten(1)-arm,tr[ok[tr]]))
        valid.append(ok[:,None].expand(-1,6))
    j,ok=at(12)
    delta=(vis[j]-vis)@torch.randn(384,32,generator=torch.Generator().manual_seed(710))/384**.5
    aux=torch.cat([*goals,pts,standardized(delta,tr[ok[tr]])],1)
    aux_mask=torch.cat([*valid,mask.bool(),ok[:,None].expand(-1,32)],1)
    gate=x.new_zeros(64)
    if name in ('hand','rel_hands') or joint:gate[:18]=1
    if name in ('ground','rel_ground') or joint:gate[18:32]=1
    if name=='predict':gate[32:]=1
    y=true.clone()
    if name.startswith('rel'):y[:,:,:6]-=arm[:,None]
    mu=y[tr].mean((0,1));sd=y[tr].std((0,1)).clamp_min(.035)
    y=(y-mu)/sd
    torch.manual_seed(seed);m=Probe()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.005)
    draws=torch.randint(len(tr),(760,192),generator=torch.Generator().manual_seed(seed+19))
    trseq=tr[draws]
    for step,b in enumerate(trseq):
        if step==190 and name=='curriculum':
            # Offline proxy for intermediate difficulty. The median and every
            # episode weight come exclusively from the training partition.
            with torch.no_grad():
                pred=torch.cat([m(x[q],gate)[0][:,0,:6] for q in tr.split(512)])
                e=((pred-y[tr,0,:6])*sd[:6]).reshape(-1,2,3).norm(dim=2).mean(1)
                threshold=e.median()
                group,inverse,count=torch.unique(ep[tr],return_inverse=True,return_counts=True)
                assert len(group)==802 and count.sum()==len(tr)
                frac=torch.bincount(inverse,weights=(e<=threshold).float())/count
                w=(.2+.8*4*frac*(1-frac))[inverse]
                g=torch.Generator().manual_seed(seed+8)
                seq=torch.multinomial(w,(760-190)*144,replacement=True,generator=g)
                trseq[190:,:144]=tr[seq].reshape(-1,144)
                assert not d['dev'][trseq].any()
                sampling=dict(training_median_mm=float(threshold*1000),min_weight=float(w.min()),
                              max_weight=float(w.max()),episodes=int(ep[trseq].unique().numel()),
                              uniform_per_batch=48,weighted_per_batch=144,warmup=190)
        if step==190 and name=='loss':
            with torch.no_grad():
                e=torch.cat([(m(x[q],gate)[0]-y[q]).square().mean((1,2)) for q in tr.split(512)])
                trseq[190:]=tr[torch.multinomial(e+.01,(760-190)*192,replacement=True,generator=torch.Generator().manual_seed(seed+8))].reshape(-1,192)
        pred,g=m(x[b],gate)
        loss=F.smooth_l1_loss(pred,y[b],beta=.45)
        if gate.sum()>0:
            mask1=aux_mask[b]*gate
            loss=loss+.25*(F.smooth_l1_loss(g,aux[b],reduction='none')*mask1).sum()/mask1.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step in (480,650):opt.param_groups[0]['lr']*=.35
    m.eval()
    with torch.no_grad():
        out=torch.cat([m(q,gate)[0] for q in x.split(1024)])*sd+mu
        if name.startswith('rel'):out[:,:,:6]+=arm[:,None]
    metrics={}
    def measure(label,pred,idx):
        e=pred[idx,0]-true[idx,0]
        hands=torch.linalg.vector_norm(e[:,:6].reshape(-1,2,3),dim=2)*1000
        metrics[label]=dict(windows=len(idx),left_mm=float(hands[:,0].mean()),right_mm=float(hands[:,1].mean()),base=float(e[:,6:].norm(dim=1).mean()))
    measure('all',out,va)
    in_view=va[d['points'][va,9]>.5]
    measure('visible_left',out,in_view)
    matched=va[pair[va]]
    measure('overlap',out,matched)
    if name=='control':
        blend=out.clone();blend[:,0]=(out[:,0]+math.exp(-.2)*out[previous,3])/(1+math.exp(-.2))
        measure('ACT',blend,matched)
    info=dict(seed=seed,name=name,train=len(tr),dev=len(va),draw=hashlib.sha256(trseq.numpy().tobytes()).hexdigest(),metrics=metrics)
    if sampling:info['sampling']=sampling
    assert torch.isfinite(out).all()
    print(name,seed,metrics,flush=True)
    atomic(R/'results'/f'head-{name}-{seed}.json',json.dumps(info,indent=2))
    torch.save(dict(net=m.state_dict(),mu=mu,sd=sd,info=info),R/'models'/f'{name}-{seed}.pt')
if __name__=='__main__':run(int(sys.argv[1]))
