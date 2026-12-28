"""Standalone offline TRAIN-only reset, support and approach audit, never imported by the policy.

Usage from project root: .train-env/bin/python -Bu iteration/generalist_codec_approach_audit.py
Writes JSON below out/recheck/generalist-codec. All lengths metres; angles degrees. Pose samples
are raw measured HDF5 at the observation time (initial_state plus states shifted by one tick).
The contact proxy is approximate collision box proximity. No measured normal forces are available.
"""
import collections
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_codec_recover_check import Overlay,PILOT
from generalist_codec_recover_snapshot import RECOVERY
from generalist_codec_expand_sources import h5py,sha
from generalist_codec_expand_labels import fingers,body_rot,wrist_rotation,distances,HINGE,GEO
from generalist_codec_bar import world_handles

INDEX=Path('out/recheck/generalist-render/bar-v18/index.json')
LOCK='0a35daa0d215fb1d9e2a930d286858cfbcf3c0afe396f3cd1f2e02c740994611'
OUT=Path('out/recheck/generalist-codec/approach-train-v18')
ART={'base':'articulation/robot','chamber':'articulation/Chamber001_01'}
RIGID={'old':'rigid_object/Chamber002','replacement':'rigid_object/Chamber002_01',
       'table':'rigid_object/Table291','sponge':'rigid_object/spongebody'}
def quant(v):
    v=np.asarray(v,dtype='d')
    assert len(v) and np.isfinite(v).all()
    return dict(n=len(v),**{k:x.tolist() for k,x in zip(('min','p10','median','p90','max'),np.percentile(v,[0,10,50,90,100],axis=0))},
                sd=v.std(axis=0).tolist(),mean=v.mean(axis=0).tolist())

def wrap(x):return (x+180.)%360.-180.
def yaw(R):return np.degrees(np.arctan2(R[...,1,0],R[...,0,0]))
def xyzyaw(p):return np.column_stack((p[:,:3],yaw(body_rot(p))))
def xy(t):return np.asarray(t)[...,:2]
def relative(root,fixture,angle,active):
    """Base position in the measured chamber frame, yaw error vs its +Y normal.
    Additional columns are chamber in base coordinates and bearing (+left), followed
    by selected bar center in base coordinates and bearing. Nothing is commanded.
    """
    B=body_rot(root);F=body_rot(fixture)
    signed=np.einsum('nji,nj->ni',F,root[:,:3]-fixture[:,:3])
    def target(pos):
        t=np.einsum('nji,nj->ni',B,pos-root[:,:3])
        return t[:,0],t[:,1],np.degrees(np.arctan2(t[:,1],t[:,0]))
    return np.column_stack((signed[:,:2],wrap(yaw(B)-yaw(F)-90),
        *target(fixture[:,:3]),*target(world_handles(fixture,angle)[:,active])))
def support(raw,row):
    # Search the entire available approach; independent of controller timing.
    h=row['active'];contact=row['contact'];onset=row['onset']
    assert h==contact['hand']==contact['bar'] and 1-h==contact['finger']
    ix=np.arange(onset+5);f=raw['fixture'][ix];F=body_rot(f)
    hinge=f[:,:3]+F@(HINGE-np.asarray(GEO['origin']))
    D=Rotation.from_euler('x',raw['angle'][ix,None]).as_matrix()@F.transpose(0,2,1)
    c,U,half=fingers(raw['q'][ix],raw['wrist'][ix],wrist_rotation(raw,ix))
    local=np.einsum('nij,nhfj->nhfi',D,c-hinge[:,None,None,:])
    dist=distances(local,D[:,None,None]@U,half,[GEO['lid'][k] for k in ('22','17')])
    gap=dist[:,h,1-h,h]
    assert abs(np.median(gap[onset:onset+5])-contact['separation'])<1.e-6
    valid=(raw['q'][ix]!=0).any(1)
    def at(tol):
        nearby=np.flatnonzero(valid & (gap<=tol))
        return int(nearby[0]) if len(nearby) else None
    first=at(.003)
    # Additional sustained contact estimate, allowing up to 6mm of box separation
    # until the last 1 cm lid-height crossing. Excludes distinct earlier brushes.
    last=np.flatnonzero((gap[:onset+1]>.006)|~valid[:onset+1])
    connected=np.flatnonzero(valid&(gap<=.003)&(ix<=onset)&(ix>(last[-1] if len(last) else -1)))
    return dict(first=first,first_1mm=at(.001),first_5mm=at(.005),supported=int(connected[0]) if len(connected) else None,
                onset_gap_m=float(np.median(gap[onset:onset+5])))

def record(ds,row):
    i=row['episode'];onset=row['onset'];stop=onset+5
    assert row['split']=='train' and row['missing_fixture']==0
    path,r,src=ds.source(i,verify=True)
    assert src==row['source'] and r['action_hash']==row['action_hash']
    off=src['source_offset'];assert off in (0,8,9)
    with h5py.File(path,'r') as f:
        d=f['data/demo_0']
        assert d.attrs['success']
        scene=json.loads(f['data'].attrs['env_args'])['scene_name']
        def states(k,n):
            name='states/'+k
            if name not in d:
                assert src['reduced'] and k==ART['chamber']+'/root_pose'
                mask=d[name+'_mask'][:n-1]
                assert mask.dtype==np.bool_ and mask.all()
                name+='_verified'
            return np.concatenate([d['initial_state/'+k][()],d[name][:n-1]])
        objects=ART.copy()
        if 'initial_state/rigid_object' in d:objects.update(RIGID)
        assert ('sponge' in objects)==(not src['reduced'])
        state={}
        for name,key in objects.items():
            q=states(key+'/root_pose',max(stop+off,51))
            assert q.shape==(max(stop+off,51),7)
            assert np.max(abs(np.linalg.norm(q[:,3:],axis=1)-1))<1e-4
            state[name]=q
        idx=np.array([0,off,25,50,onset+off])
        poses={k:xyzyaw(v[idx]).tolist()for k,v in state.items()}
        sl=slice(off,off+stop)
        raw=dict(fixture=state['chamber'][sl],root=state['base'][sl],
            angle=-states(ART['chamber']+'/joint_position',stop+off)[sl,0],q=d['obs/joint_pos'][sl],
            wrist=d['obs/eef_pos'][sl],orientation=d['obs/eef_quat'][sl])
    assert raw['angle'][onset]>np.arcsin(.01/.698)>=raw['angle'][onset-1]
    rec=dict(episode=i,batch=ds.rows[i]['batch'],offset=off,scene=scene,poses=poses,onset=onset,side=row['active'],
             style=row['style'] if row['style_valid'] else -1,track={},action_hash=row['action_hash'])
    if not row['active_valid']:return rec
    event=support(raw,row)
    rec['contact']=event
    track=relative(raw['root'],raw['fixture'],raw['angle'],row['active'])
    for key,j in dict(start=0,lift=onset,first=event['first'],supported=event['supported']).items():
        if j is None:continue
        rec['track'][key]=track[j].tolist()
        if key=='first':
            rec['first_world']=xyzyaw(raw['root'][[j]])[0].tolist()
            for lag in (100,50,25):
                if j>=lag:rec['track']['pre'+str(lag)]=track[j-lag].tolist()
    return rec

def summary(rows):
    poses={}
    for key in list(ART)+list(RIGID):
        x=np.asarray([r['poses'][key] for r in rows if key in r['poses']])
        poses[key]={k:quant(x[:,j]) for j,k in enumerate(('raw_reset','aligned_first','raw_half_second','raw_one_second','lift'))}
        poses[key]['reset_unique_xyzyaw']=len(np.unique(x[:,0],axis=0))
        d=x[:,4]-x[:,0];d[:,3]=wrap(d[:,3])
        poses[key]['reset_to_lift_delta']=quant(d)
        poses[key]['reset_to_lift_distance_xy']=quant(np.linalg.norm(d[:,:2],axis=1))
        poses[key]['batches']=dict(collections.Counter(r['batch'] for r in rows if key in r['poses']))
        if key=='sponge':
            poses[key]['reset_yaw_bins_45deg']=np.histogram(x[:,0,3],np.arange(-180.,181.,45.))[0].tolist()
    groups={}
    for k,select in [('left',lambda r:r['side']==0),('right',lambda r:r['side']==1),
                     ('right_style_1',lambda r:r['style']==1),('right_style_2',lambda r:r['style']==2)]:
        c=[r for r in rows if select(r)]
        z={};groups[k]=z
        z['side_count']=len(c)
        for case in ('first','first_1mm','first_5mm','supported'):
            valid=[r for r in c if r['contact'][case] is not None]
            z['ticks_to_lift_'+case]=quant([r['onset']-r['contact'][case] for r in valid])
        for stage in ('start','pre100','pre50','pre25','first','supported','lift'):
            good=[r for r in c if stage in r['track']]
            z[stage]=quant([r['track'][stage]for r in good])
        good=[r for r in c if 'first' in r['track']]
        z['first_world_xyzyaw']=quant([r['first_world'] for r in good])
        for stage in ('start','pre100','pre50','pre25'):
            d=np.array([np.subtract(r['track']['first'][:3],r['track'][stage][:3])for r in good if stage in r['track']])
            d[:,2]=wrap(d[:,2])
            z[stage+'_to_first_delta']=quant(d)
            z[stage+'_to_first_distance_xy']=quant(np.linalg.norm(xy(d),axis=1))
        z['first_tick']=quant([r['contact']['first'] for r in good])
        z['unique_actions']=len(set(r['action_hash']for r in good))
    return dict(episodes=len(rows),unique_actions=len(set(r['action_hash']for r in rows)),split='train',index_sha256=LOCK,
              scenes=dict(collections.Counter(r['scene'] for r in rows)),offsets=dict(collections.Counter(r['offset'] for r in rows)),
              pose_columns=['world_x_m','world_y_m','world_z_m','world_yaw_deg'],
              track_columns=['base_x_in_chamber_m','base_y_in_chamber_m','base_yaw_minus_chamber_positive_y_deg',
                             'chamber_forward_m','chamber_left_m','chamber_bearing_deg','bar_forward_m','bar_left_m','bar_bearing_deg'],
              caveat='First = first observed <=3 mm SAT separation of successful supporting finger and corresponding bar through onset +4. Geometric proxy only. Supported is the first such tick remaining <=6mm through onset. Time=50 Hz. Poses xyzyaw degrees, yaw wraps at 180. Aligned first may skip first eight or nine raw ticks. Missing rigid bodies never imputed.',
              poses=poses,groups=groups)
def main():
    if not __debug__:raise RuntimeError('checks required')
    assert sha(INDEX)==LOCK
    idx=json.loads(INDEX.read_text())
    ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
    assert idx['split']=='train' and sorted(ds.rows)==sorted(idx['episodes']) and len(idx['episodes'])==802
    assert all(r['split']=='train' and r['episode'] in ds.rows for r in idx['records'])
    rows=[];start=time.monotonic()
    for r in idx['records']:
        row=record(ds,r);rows.append(row)
        if len(rows)%100==0:print(len(rows),round(time.monotonic()-start,2),'s',flush=True)
    assert sorted(r['episode']for r in rows)==sorted(ds.rows)
    s=summary(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,data in [('episodes',rows),('summary',s)]:
        p=OUT/(name+'.json');txt=json.dumps(data,indent=2,allow_nan=False)+'\n'
        if p.exists():assert p.read_text()==txt,p
        else:
            stage=p.with_suffix('.tmp');stage.write_text(txt);stage.replace(p)
    for k,v in s['poses'].items():print(k,v['raw_reset']['n'],v['raw_reset']['min'],v['raw_reset']['max'])
    for k,v in s['groups'].items():print(k,v['first']['n'],v['first']['median'])
if __name__=='__main__':main()
