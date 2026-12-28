"""Preprojection native visibility probe. No checkpoint fitted on any measured episode is read."""
import json,hashlib,time
from pathlib import Path
import numpy as np,torch
from torch.nn.functional import layer_norm
from generalist_trajectory_data import load,caches,D,J
from generalist_codec_audit import train_rows
from generalist_pose_codec import features
from geometry import fk
from night_start import allowed
BASE=Path('out/recheck/generalist-render')
ROOT=BASE/'observability-v1'
OPEN=BASE/'opening-v1'
LAGS=(-112,-80,-48,-32,-16,0,16,32,64)
VIEWS=('dense','edges','approach')
def read(p):return json.loads(p.read_text())
def emit(p,y):
    temp=p.with_suffix('.part')
    temp.write_text(json.dumps(y,allow_nan=False,default=lambda x:np.asarray(x).tolist(),indent=2)+'\n');temp.replace(p)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(i,r,vw):
    name=f'{i:03}.pt';path=OPEN/'train'/name
    assert sha(path)==r['sha256']
    z=load(path)
    assert z['episode']==i and z['measured'] and z['split']=='train' and z['action_hash']==r['action_hash']
    sources=[(J/name,D/name)]+[(p/'features'/name,p/'aligned-v1'/name)for _,p,ix in vw if i in ix and ix[i]['new_windows']]
    pairs=[(load(v),load(d))for v,d in sources]
    for v,d in pairs:
        assert torch.equal(v['ix'],d['ix'])and(d['episode']==i).all()and(v['episode']==i).all()and not d['dev'].any()
    target=torch.tensor(LAGS)+z['onset']
    ix,order=torch.sort(torch.cat([d['ix']for _,d in pairs]))
    assert ix[0]==0 and ix.diff().min()>0 and ix.diff().max()<=16
    take=torch.searchsorted(ix,target,right=True)-1
    actual=ix[take]
    assert (actual<=target).all()and(target-actual).max()<16 and actual.diff().min()>0 and z['pad_mask'][actual].all()
    ids,back=order[take].unique(return_inverse=True)
    pieces=[];context=[];offset=0
    for v,d in pairs:
        sel=ids[(ids>=offset)&(ids<offset+len(v['ix']))]-offset
        offset+=len(v['ix'])
        if not len(sel):continue
        u=v['vl'][sel];m=v['image'][sel].bool()
        assert (m.sum(1)==192).all()and torch.equal(v['raw'][sel],d['context'][sel,18:95])
        pieces.append(u[m].reshape(len(sel),3,8,8,2048).bfloat16())
        context.append(d['context'][sel])
    ctx=torch.cat(context)[back]
    q=ctx[:,18:95].clone()
    raw=torch.cat(pieces)[back]
    track=load(Path('out/recheck/generalist/tracks-v1/train')/name)
    assert track['action_hash']==r['action_hash']and track['split']=='train'
    prev=track['feedback'][actual]
    assert torch.equal(ctx[:,95:98],prev[:,16:19])
    prior=features(ctx,prev)
    w=fk(q)[:,0]
    assert abs(ctx[:,:6]-w[...,:3,3].flatten(1)).max()<1e-6
    # Public pad positions are derived from measured joints and authored FK only.
    # The bar center is a supervised target, never a readout input.
    with np.load(BASE/'intent/opening/tracks'/f'{i:03}.npz')as t:
        assert str(t['action_hash'])==r['action_hash']
        pad=torch.from_numpy(t['outer'][actual.numpy()])
        assert torch.allclose(torch.from_numpy(t['wrist'][actual.numpy()]),w[...,:3,3],atol=1.e-6)
    residual=z['pads'][actual]
    return raw,dict(episode=torch.full_like(actual,i),role=torch.full_like(actual,z['active']),
          lag=torch.tensor(LAGS),ix=actual,offset=actual-z['onset'],q=q,context=ctx,prior=prior,
          pad=pad,residual=residual,bar=pad-residual)
def cache():
    torch.set_num_threads(1)
    assert allowed(ROOT)
    ROOT.mkdir(exist_ok=True,parents=True)
    rows={int(r['episode']):r for r in train_rows()}
    dataset=[r for r in read(OPEN/'index.json')['records']if r['measured']]
    assert len(dataset)==len({r['action_hash']for r in dataset})==216
    vw=list(caches(VIEWS));start=time.monotonic()
    raw=torch.empty((len(dataset)*len(LAGS),3,8,8,2048),dtype=torch.bfloat16)
    rows_out=[]
    for j,r in enumerate(dataset):
        i=r['episode'];assert rows[i]['action_hash']==r['action_hash'] and rows[i]['split']=='train'
        features,meta=prepare(i,r,vw)
        raw[j*len(LAGS):(j+1)*len(LAGS)]=features
        rows_out.append(meta)
        if j%40==0:print('Cached',j,'elapsed',round(time.monotonic()-start,1),flush=True)
    record={k:torch.cat([b[k]for b in rows_out])for k in rows_out[0]}
    assert len(record['episode'].unique())==216
    for k,v in [('meta',record),('native',raw)]:
        path=ROOT/(k+'.pt');torch.save(v,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
    emit(ROOT/'index.json',dict(split='train',episodes=[r['episode']for r in dataset],action_hashes=[r['action_hash']for r in dataset],
           offsets=LAGS,source_sha=sha(Path(__file__)),width=2048,tokens=192,views=3,ready=True))
    print('Stored',len(raw),'visual samples in',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':cache()
