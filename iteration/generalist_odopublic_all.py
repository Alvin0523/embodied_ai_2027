"""Train-only public proprioception for V17, with held-out physics used only as checks.
No task geometry, object state, or expert labels are saved as network inputs.
"""
from generalist_codec_expand_sources import Dataset,ROOT,read,load,sha
from night_start import allowed
from generalist_codec_sync_data import published, emit
from generalist_odopublic_codec import sequence,bilateral,mat
from generalist_data import LAGS
import torch,os,sys,time,json
from pathlib import Path
import numpy as np
SOURCE=ROOT/'sync-v18'
DEST=ROOT/'public-v18'
PIN='b8d46827039316ee30169282d9be26c180265d5ad69e5cf04514db47381bd0b8'

def item(ds,rec):
    i=rec['episode']
    path=SOURCE/'train'/f'{i:03}.pt'
    assert sha(path)==rec['sha256'] and rec['action_hash']==ds.rows[i]['action_hash']
    v=load(path);ix=v['ix'].long()
    assert rec['split']==v['split']=='train' and len(ix)==rec['starts']
    raw,source=ds.raw(i)
    assert source==rec['source']
    q,p,r=[torch.from_numpy(raw[k]) for k in ('q','wrist','orientation')]
    values,rows,base,rot=sequence(q,p,r,ix)
    # The simulator root is compared after deriving all public features.
    # It is never used to fill values. Missing sensor rows are not fabricated.
    root=torch.from_numpy(raw['root'])[rows]
    err=float((base-root[:,None,:3]).abs().max())
    angle=float((rot-mat(root[:,None,3:])).abs().max())
    assert max(err,angle)<2.e-5 and torch.isfinite(values).all(),(i,err,angle)
    assert values.shape==(len(ix),50) and len(ix.unique())==len(ix)
    origin=values[:,4:10]
    assert torch.equal(origin,p[ix].flatten(1))
    out=DEST/'train'/f'{i:03}.pt'
    packet=dict(episode=i,action_hash=rec['action_hash'],split='train',ix=ix,features=values.float())
    if out.exists():
        prev=load(out)
        assert torch.equal(packet['features'],prev['features']) and torch.equal(ix,prev['ix']) and prev['action_hash']==packet['action_hash']
        digest=sha(out)
    else:digest=published(out,packet)
    return dict(episode=i,action_hash=rec['action_hash'],split='train',starts=len(ix),sha256=digest,
                position_error=err,orientation_error=angle,source_sha256=source['hdf5_sha256']),values

def live(f):
    with np.load(f,allow_pickle=False) as z:
        if 'q' in z:
            q,p,r=[torch.from_numpy(z[k]) for k in ('q','p','r')];truth=None
        else:
            q,p,r=[torch.from_numpy(z[k]) for k in ('joint_pos','eef_pos','eef_quat')]
            truth=torch.from_numpy(z['articulation/robot/root_pose'])
        base,rot=bilateral(q,p,r)
        print(f,'n',len(q),'start',base[0,0,:2].tolist(),'max disagreement xyz m, rotation',
              float((base[:,0]-base[:,1]).abs().max()),float((rot[:,0]-rot[:,1]).abs().max()))
        if truth is not None:print('Independent live truth',float((base-truth[:,None,:3]).abs().max()),float((rot-mat(truth[:,None,3:])).abs().max()))
def main():
    torch.set_num_threads(1)
    if len(sys.argv)>1:
        for f in sys.argv[1:]:live(f)
        return
    assert sha(SOURCE/'index.json')==PIN and allowed(ROOT.parent/'generalist')
    meta=read(SOURCE/'index.json')
    assert meta['split']=='train' and meta['count']==802 and meta['queries']==366173
    (DEST/'train').mkdir(parents=True,exist_ok=True)
    assert not (DEST/'index.json').exists()
    from generalist_codec_recover_snapshot import Overlay,PILOT,RECOVERY
    ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry']);records=[];values=[];t=time.time()
    for i,r in enumerate(meta['records']):
        if not i%32:
            assert allowed(ROOT.parent/'generalist')
            print(i,len(records),round(time.time()-t,1),flush=True)
        rec,x=item(ds,r)
        records.append(rec);values.append(x)
    allx=torch.cat(values)
    assert allx.shape==(366173,50)
    avg=allx.double().mean(0).float()
    std=allx.double().std(0).clamp_min(.01).float()
    assert torch.isfinite(std).all() and len({r['episode'] for r in records})==802
    stat=published(DEST/'stats.pt',dict(mean=avg,std=std,n=len(allx)))
    index=dict(split='train',version=18,episodes=802,queries=len(allx),lags=list(LAGS),source=PIN,stat=stat,
               peaks=[max(r[k] for r in records) for k in ('position_error','orientation_error')],
               codec=sha(Path(__file__).with_name('generalist_odopublic_codec.py')),records=records)
    emit(DEST/'index.json',index)
    print('PASS',index['peaks'],len(allx),flush=True)
if __name__=='__main__':main()
