"""Compare wrist representations against raw training and development action labels."""
from generalist_data import manifest,D,ROOT
from generalist_trajectory_data import load,T
from geometry import mat
from generalist_codec import _orthonormal_rows
import torch,json

def rot6(two):return _orthonormal_rows(two.unflatten(-1,(2,2,3)))
def angle(R):
    return torch.rad2deg(torch.acos(((R.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1)))
def describe(v):
    return dict(count=len(v),mean=v.double().mean(0).tolist(),q=torch.quantile(v.float(),torch.tensor([.1,.5,.9,.99]),dim=0).tolist())
def main():
    torch.set_num_threads(2)
    report={}
    for split in ['train','dev']:
        values={};sx=0;ss=0;nt=0
        for r in manifest():
            if r['split']!=split:continue
            f=f"{int(r['episode']):03}.pt"
            d=load(D/f);fb=load(T/split/f)['feedback'][d['ix']]
            target=rot6(d['target'][:,:,6:18])
            reference=rot6(d['context'][:,6:18])
            prior=mat(fb[:,:14].reshape(-1,2,7)[:,:,3:])
            rel=reference[:,None].transpose(-1,-2)@target
            sample=rel[...,:2,:].flatten(-3).flatten(0,1).double()
            sx+=sample.sum(0);ss+=sample.square().sum(0);nt+=len(sample)
            move=(d['target'][:,3,:6]-d['target'][:,0,:6]).norm(dim=1)>.005
            c=angle(rel)
            p=angle(prior[:,None].transpose(-1,-2)@target)
            measurements=dict(fk_reset=c[d['ix']==0,0],fk_current=c[:,0],fk_prefix=c[:,:4].flatten(0,1),
                 fk_moving=c[move,:4].flatten(0,1),fk_last=c[:,15],
                 prev_moving=p[move&(d['ix']>0),:4].flatten(0,1),prev_current=p[d['ix']>0,0],
                 chunk_change=angle(target[:,0].transpose(-1,-2)@target[:,3]),
                 chunk_swing=angle(target[:,0].transpose(-1,-2)@target[:,15]))
            for k,v in measurements.items():values.setdefault(k,[]).append(v)
        rep={k:describe(torch.cat(v)) for k,v in values.items()}
        if split=='train':
            assert nt==165913*16
            mean=sx/nt;sd=((ss-sx.square()/nt)/(nt-1)).sqrt()
            rep['relative_mean']=mean.tolist();rep['relative_sd']=sd.tolist()
        report[split]=rep
        print(split,[(k,[round(q,3)for q in rep[k]['mean']]) for k in values])
    f=ROOT/'rotation.json';assert not f.exists()
    f.write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()
