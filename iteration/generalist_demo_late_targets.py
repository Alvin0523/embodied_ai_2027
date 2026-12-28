"""Offline training targets only. Distances describe chamber planes, never simulation credit."""
from pathlib import Path
import sys, time, json, hashlib, itertools
import numpy as np
import torch
from scipy.spatial.transform import Rotation
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
from generalist_codec_intent import raw, index, ROOT, read, emit
from generalist_codec_open import fingers, GEO
OUT=ROOT.parent/'clearance-v1'
V2=ROOT.parent/'targets-v2/index.json'
ASSETS=Path('ecm2027_sim_track/robofinals/data/assets')
CHAMBER=ASSETS/'Scene/Chamber001/Chamber001.usd'
SPONGE=ASSETS/'roco_chamber_service/Sponge027/Sponge027.usd'
LEADS=(0,16,48,112,240)
CHANNELS=tuple(k+'_'+j for k in ('sponge','pads') for j in ('xmin','xmax','ymin','ymax','floor','lip'))
# Relative to the authored chamber root in metres. Interior aperture is narrower than the lower walls.
# Colliders 36,20,19,21; floor surface collider 2; lip height colliders 19,20,21,36.
PLANES=np.array([-.32459997,.32460004,-.31536883,.33383018,-.18142603,.16326299])
HALF=np.array([.0500025,.0250025,.0150025]) # Sponge027_Collider1
ORIGIN=np.asarray(GEO['origin'])
CORNERS=np.array(list(itertools.product([-1.,1.],repeat=3)))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(d,p):
    q=p.with_suffix('.partial');torch.save(d,q);q.replace(p)
def margin(lo,hi):
    return np.stack((lo[:,0]-PLANES[0],PLANES[1]-hi[:,0],lo[:,1]-PLANES[2],
                     PLANES[3]-hi[:,1],lo[:,2]-PLANES[4],lo[:,2]-PLANES[5]),axis=-1)
def extent(c,r,s):
    delta=np.sum(np.abs(r)*s[...,None,:],axis=-1)
    lo=c-delta;hi=c+delta
    pts=(CORNERS*s[...,None,:])@r[::113].swapaxes(-1,-2)+c[::113,...,None,:]
    assert np.max(abs(lo[::113]-pts.min(-2)))<1e-7 and np.max(abs(hi[::113]-pts.max(-2)))<1e-7
    return lo,hi
def separation(x,R,s,c,P,h):
    """Largest projected gap on the 15 box separating axes. Positive indicates separated boxes."""
    # [T, 2, 3, 3] rotations, each extending along columns.
    U=np.broadcast_to(R[:,None],P.shape)
    z=np.cross(U.transpose(0,1,3,2)[:,:,:,None],P.transpose(0,1,3,2)[:,:,None,:]).reshape(len(x),2,9,3)
    z/=np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-9)
    axes=np.concatenate((U.swapaxes(-1,-2),P.swapaxes(-1,-2),z),axis=2)
    center=np.abs((axes@(c-x[:,None])[:,:,:,None])[...,0])
    r1=(np.abs(axes@U)*s).sum(axis=-1)
    r2=(np.abs(axes@P)*h[None,:,None,:]).sum(axis=-1)
    return (center-r1-r2).max(axis=2)
def transform(r,events):
    ep=int(r['episode']);a,q,w,R,b,p,lid=raw(r);n=len(q)
    path=Path('pilot/original1/galbot_success.hdf5') if ep==1 else Path(f'out/recheck/generalist-train-original/{ep}/galbot_success.hdf5')
    with h5py.File(path,'r') as f:
        d=f['data/demo_0']
        for block in ('initial_state','states'):
            root=d[block+'/articulation/Chamber001_01/root_pose'][()]
            assert abs(root-np.r_[ORIGIN,[0,0,0,1]]).max()<1e-5
    assert (ep,n,r['offset'])==(events['episode'],events['frames'],events['source_offset'])
    c,P,h=fingers(q,w,R@np.diag([1.,-1.,-1.]))
    c,P,h=c[:,1]-ORIGIN,P[:,1],h[1]
    x=p[:,1,:3]-ORIGIN;Q=Rotation.from_quat(p[:,1,3:]).as_matrix()
    lo,hi=extent(x,Q,HALF)
    pl,ph=extent(c,P,h)
    gap=np.concatenate((margin(lo,hi),margin(pl.min(1),ph.max(1))),axis=-1)
    assert gap.shape==(n,12) and np.isfinite(gap).all()
    attributed=np.zeros(n,dtype=bool)
    for ev in events['events']:
        if ev['hand']==1 and ev['object']==1 and not ev['ambiguous']:
            attributed[ev['first']:min(ev['last']+1,ev['release'])]=True
    prior_closed=np.r_[False,a[:-1,15]<0]
    measured=(q[:,69]>.40)&(q[:,69]<1.665)
    close=attributed & prior_closed & measured
    sep=np.full((n,2),np.nan)
    if close.any():
        sep[close]=separation(x[close],Q[close],HALF,c[close],P[close],h)
    # Labels are a grip proxy: paired near-contact evidence during co-motion, no contact-force claim.
    support=close & (sep.max(1)<=.006)
    # Forecast horizon crosses a high carry. Excludes low wall strokes even when the box is inside.
    elevated=support & (gap[:,5]>=-HALF[0])
    invalid=np.r_[0,np.cumsum(~support)]
    high=np.r_[0,np.cumsum(elevated)]
    ix=np.arange(n)[:,None];t=ix+np.array(LEADS)[None,:]
    j=np.minimum(t,n-1)
    mask=(t<n)&(invalid[j+1]==invalid[ix])
    transfer=mask&(high[j+1]>high[ix])
    value=np.where(mask[:,:,None],gap[j],0.).astype('float32')
    for k,ahead in enumerate(LEADS):
        check=np.r_[np.lib.stride_tricks.sliding_window_view(support,ahead+1).all(axis=-1),np.zeros(ahead,bool)]
        assert np.array_equal(mask[:,k],check)
        np.testing.assert_allclose(value[check,k],gap[np.flatnonzero(check)+ahead],atol=1e-7)
    packet=dict(split='train',episode=ep,action_hash=r['action_hash'],leads=LEADS,channels=CHANNELS,
                clearance=torch.from_numpy(value),mask=torch.from_numpy(mask),transfer_mask=torch.from_numpy(transfer),
                support=torch.from_numpy(support))
    report=dict(attributed=int(attributed.sum()),measured=int(close.sum()),paired=int(support.sum()),
                sensitivity=[int((sep.max(1)<=v).sum()) for v in (.002,.004,.006,.008,.010)],
                counts=mask.sum(0).tolist(),transfer_counts=transfer.sum(0).tolist())
    return packet,report
def run(test=False):
    t0=time.time()
    torch.set_num_threads(1)
    refs={r['episode']:r for r in index()}
    rows=read(V2)['records']
    ev={e['episode']:e for e in read(ROOT/'events.json')['records']}
    assert set(refs)==set(ev)=={r['episode'] for r in rows} and len(rows)==216
    assert not (OUT/'index.json').exists() or test
    if not test:(OUT/'train').mkdir(exist_ok=True,parents=True)
    counts=torch.zeros(5,dtype=torch.long);transfer=counts.clone()
    total=torch.zeros(5,12,dtype=torch.float64);squares=total.clone()
    records=[]
    for i,r in enumerate(rows[:5] if test else rows):
        ep=r['episode'];ref=refs[ep]
        assert all(ref[k]==r[k] for k in ('action_hash','split','offset','frames','source_sha')) and r['split']=='train'
        packet,report=transform(r,ev[ep])
        if test:
            print(ep,report,flush=True);continue
        x=packet['clearance'].double()
        counts+=packet['mask'].sum(0);transfer+=packet['transfer_mask'].sum(0)
        total+=x.sum(0);squares+=x.square().sum(0)
        path=OUT/f'train/{ep:03d}.pt';save(packet,path)
        records.append({k:r[k] for k in ('episode','split','frames','offset','action_hash','source_sha')}|
             dict(v2_sha256=r['sha256'],sha256=sha(path),**report))
        if (i+1)%24==0:print(i+1,'episodes',counts.tolist(),transfer.tolist(),'elapsed',round(time.time()-t0,1),flush=True)
    if test:return
    assert (counts>0).all() and (transfer<=counts).all()
    mean=total/counts[:,None];std=(squares/counts[:,None]-mean.square()).clamp_min(1e-4).sqrt()
    stats=dict(mean=mean.float(),std=std.float(),count=counts,transfer_count=transfer,leads=LEADS,channels=CHANNELS)
    save(stats,OUT/'stats.pt')
    files=[Path(__file__),Path('iteration/generalist_codec_open.py'),Path('iteration/generalist_codec_intent.py'),
           V2,ROOT/'events.json',ROOT/'opening/authored.json',CHAMBER,SPONGE]
    emit(OUT/'index.json',dict(kind='clearance-v1',split='train',episodes=len(records),records=records,
        leads=LEADS,channels=CHANNELS,units='metres',stats_sha256=sha(OUT/'stats.pt'),
        stats_count=counts.tolist(),transfer_count=transfer.tolist(),sources={str(k):sha(k) for k in files},
        root_xyz=ORIGIN,planes_relative_to_root=PLANES,sponge_half=HALF,
        bounds='Authored aperture of chamber colliders 36,20,19,21. Floor 2. Sponge027 collider 1. Both distal right pads union. Absolute projected distances from OBB extrema. Positive means inside a given aperture plane or above a given horizontal plane. Lateral negatives below lip can be valid wipes. These are not collision costs.',
        mask='Every observation from t to t+h inclusive. Within an unambiguous right-hand sponge co-motion event, previous close, measured drive in (0.40,1.665) rad, each pad separated from sponge by <=6mm on every OBB separating axis. No force data. Masked-out locations are zero.',
        transfer_mask='Mask plus at least one observation in interval with sponge bottom no more than 50mm below lip or higher.',
        sensitivity_mm=[2,4,6,8,10],normalization='Population mean and std across support-masked rows at each horizon, minimum std 0.01m.'))
    print('published',OUT,counts.tolist(),transfer.tolist(),round(time.time()-t0,2))
if __name__=='__main__':run('--check' in sys.argv)

