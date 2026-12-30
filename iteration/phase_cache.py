"""Re-encode only the matched opening windows using the short instruction."""
from pathlib import Path
import zipfile,sys,os,numpy as np
from phase_prompt_test import OPEN,Whole,CAMS,J,joint_features
from phase_open_fit import P,subsets,torch,I
from inside_data import features,projection
def read_frames(path,key,ix):
    with zipfile.ZipFile(path) as z, z.open(key+'.npy') as f:
        shape,order,dtype=np.lib.format.read_array_header_1_0(f) if np.lib.format.read_magic(f)==(1,0) else np.lib.format.read_array_header_2_0(f)
        assert not order and dtype==np.uint8 and ix[-1]<shape[0]
        step=int(np.prod(shape[1:]))
        f.seek(f.tell()+int(ix[0])*step)
        x=np.frombuffer(f.read(int(ix[-1]-ix[0]+1)*step),dtype=dtype).reshape(-1,*shape[1:])
        return x[ix-ix[0]]
@torch.inference_mode()
def go(k,count):
    model=Whole();pr=projection().cuda()
    joint_features.task=OPEN
    d=torch.load(I/'cache.pt',weights_only=True,map_location='cpu')
    keep,_=subsets(d)
    ids=d['episode'][keep].unique().tolist()
    total=0
    for i,ep in enumerate(ids[k::count]):
        if any((p/'STOP').exists() for p in [P,P.parent,Path('out/joint-pilot')]):break
        dest=P/'encoded'/f'{ep:03d}.pt'
        if dest.exists():continue
        path=J/'frames'/f'{ep:03d}.npz'
        j=(keep&(d['episode']==ep)).nonzero().flatten()
        t=d['ix'][j].numpy()
        with np.load(path) as a:
            ix=np.searchsorted(a['ix'],t)
            assert np.array_equal(a['ix'][ix],t)
            raw=torch.tensor(a['raw'][ix])
            ims={key:read_frames(path,key,ix) for key in CAMS}
            if i==0:
                for c in CAMS:assert np.array_equal(ims[c],a[c][ix])
        outputs=[]
        for l in range(0,len(ix),6):
            r=model.build({key:v[l:l+6] for key,v in ims.items()},raw[l:l+6])
            outputs.append(features(r['vl'],r['image'],pr).cpu())
        v=torch.cat(outputs)
        assert v.shape==d['vis'][j].shape and torch.isfinite(v).all()
        if not i:
            r=model.build({key:v[:1] for key,v in ims.items()},raw[:1])
            one=features(r['vl'],r['image'],pr).cpu()
            similarity=float(torch.cosine_similarity(one,v[:1]))
            print('raw parity',similarity,flush=True)
            assert similarity>.98
        tmp=dest.with_suffix('.pending')
        torch.save(dict(ep=ep,t=d['ix'][j],j=j,vis=v,prompt=OPEN),tmp)
        tmp.replace(dest)
        total+=len(j)
        if i%10==0:print('episodes',i+1,'windows',total,flush=True)
    print('done',k,total,flush=True)
if __name__=='__main__':go(int(os.environ['SLURM_ARRAY_TASK_ID']),7)
