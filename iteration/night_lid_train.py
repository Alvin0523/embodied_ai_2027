"""Fixed train / calibration / validation / deployment-diagnostic split by scene."""
from pathlib import Path
import os,time,sys,torch,numpy as np,json,hashlib
from torch.nn import functional as F
from night_lid_net import Latch,reduce
from night_lid_data import D,read,allowed
DEST=D/'models'
ARCH=('appearance','temporal')

def batches(panel,check=False):
    out=[]
    for i,r in enumerate(panel):
        with np.load(D/'views'/f'{i:04d}.npz') as z:
            assert str(z['folder'])==r['folder']
            im=reduce(torch.from_numpy(z['im']))
            assert len(im)*4==r['frames']
        out.append(im)
        if check and i>=15:break
    return out

def per_clip(i,r,im):
    # Never use later frames as inputs. Avoid labelling near-threshold motion.
    xs=np.arange(len(im))
    t=xs*.08
    stable=r['stable']
    lo=r.get('lift')
    yes=xs[(t>=stable)&(t<=stable+9.)] if stable is not None else []
    hard=xs[(t>=((lo or 4.)-.8))&(t<(stable-1.16 if stable is not None else np.inf))]
    early=xs[(t>=.48)&(t<min(4.8,lo or 4.8))]
    def limited(ix,cap):
        return np.asarray(ix)[np.linspace(0,len(ix)-1,min(cap,len(ix)),dtype=int)]
    def pair(ix):
        j=torch.tensor(ix,dtype=torch.long)
        return torch.stack([im[j],im[(j-12).clamp_min(0)]],1)
    neg=np.unique(np.r_[limited(early,6),limited(hard,25)]).astype(int)
    return pair(neg),pair(limited(yes,25))

def train(panel,views,mode,epochs,debug=False):
    assert allowed(D)
    rng=621 if mode=='appearance' else 623
    torch.manual_seed(rng)
    m=Latch(mode)
    data=[per_clip(i,r,im) for i,(r,im) in enumerate(zip(panel,views)) if r['split']=='train']
    neg,pos=map(torch.cat,zip(*data))
    if not debug:assert len(data)==360
    print('training',mode,len(data),'n0=',len(neg),'n1=',len(pos),flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=.0013,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00010)
    for e in range(epochs):
        m.train()
        assert allowed(D)
        n=0
        stats=[]
        for idx in torch.randperm(len(neg)).split(96):
            b=len(idx)
            x=torch.cat([neg[idx],pos[torch.randint(len(pos),(b,))]],0).float()
            y=torch.cat([torch.zeros(b),torch.ones(b)])
            # No horizontal flip. Both observations receive identical camera augmentation.
            shift=torch.randint(-2,3,(2,)).tolist()
            x=torch.roll(x,shift,(2,3))
            x=x*(1+.070*torch.randn(len(x),1,1,1))+torch.randn(len(x),1,1,1)*6
            logits=m(x)
            loss=F.binary_cross_entropy_with_logits(logits,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            stats.append([loss.item(),float(((logits.detach()>0)!=y.bool()).float().mean())])
            if debug and len(stats)>1:break
        scheduler.step()
        print(mode,e+1,np.mean(stats,axis=0).round(4).tolist(),flush=True)
    m.eval()
    if not debug:
        path=DEST/(mode+'.pt')
        assert not path.exists()
        torch.save(dict(weights=m.state_dict(),arch=mode,rng=rng,epochs=epochs,
               panel=hashlib.sha256((D/'panel.json').read_bytes()).hexdigest(),train=360),path.with_suffix('.partial'))
        path.with_suffix('.partial').replace(path)
    return m
@torch.inference_mode()
def infer(models,views,debug=False):
    for j,im in enumerate(views):
        x=torch.stack([im,im[(torch.arange(len(im))-12).clamp_min(0)]],1)
        scores=torch.cat([torch.stack([m(b).sigmoid() for m in models],1) for b in x.split(256)])
        assert scores.shape==(len(im),len(models)) and torch.isfinite(scores).all()
        if not debug:
            np.save(DEST/f'prob-{j:04d}.npy',scores.numpy())
        if j%100==0:print('eval',j,flush=True)
        if debug and j>0:break

def main():
    debug=sys.argv[1:]==['--check']
    torch.set_num_threads(2 if debug else 5)
    torch.set_num_interop_threads(1)
    if not debug:assert int(os.environ['SLURM_CPUS_PER_TASK'])>=6
    DEST.mkdir(exist_ok=True)
    panel=read(D/'panel.json')
    sets={k:{q['scene'] for q in panel if q['split']==k} for k in ('train','cal','val','evening')}
    assert len(set.union(*sets.values()))==sum(len(x) for x in sets.values())
    views=batches(panel,debug)
    nets=[train(panel,views,kind,1 if debug else 12,debug) for kind in ARCH]
    infer(nets,views,debug)
    print('PASS',len(views),flush=True)
if __name__=='__main__':main()
