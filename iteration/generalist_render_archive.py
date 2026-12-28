"""Strict read-only archive mapping for batch 2 train episodes with offline measured labels."""
import os,time,json,hashlib,sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from generalist_render_measured import ROOT,read_state,train_rows
from night_generalist_render import emit,sha
from night_start import allowed
from generalist_codec_audit import train_rows
BASE=Path('out/recheck')
ORIG=BASE/'generalist-train-original'
INDEX=BASE/'generalist/train-archive-index.json'
REV='b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59'
def read(p):return json.loads(p.read_text())
def indexed():
    rows={int(r['episode']):r for r in train_rows() if r['batch']=='2'}
    assert len(rows)==215
    ix=read(INDEX)
    return rows,ix
def mode(v):
    yaw=Rotation.from_quat(v[3:]).as_euler('xyz',degrees=True)[2]
    return np.r_[v[:3],yaw]
def states(path,offset):
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    with h5py.File(path,'r') as f:
        d=f['data/demo_0']
        result={}
        for key,prefix in [('robot','articulation/robot'),('chamber','articulation/Chamber001_01'),('old_part','rigid_object/Chamber002'),('sponge','rigid_object/spongebody')]:
            pos=d['initial_state/'+prefix+'/root_pose'][0]
            frames=d['states/'+prefix+'/root_pose'][()]
            actual=frames[offset-1] if offset else pos
            assert np.isfinite(frames).all()
            moved=np.linalg.norm(frames[:,:2]-pos[:2],axis=1)
            orient=(Rotation.from_quat(pos[3:]).inv()*Rotation.from_quat(frames[:,3:])).magnitude()
            result[key]=dict(initial=mode(pos),retained=mode(actual),max_xy_m=float(moved.max()),max_rot_deg=float(np.rad2deg(orient.max())))
    return result
def process(i,row,record):
    assert row['split']=='train' and row['batch']=='2' and int(row['episode'])==i
    p=ORIG/str(i);src=read(p/'source.json')
    assert src['episode']==i and src['split']=='train' and src['action_hash']==row['action_hash']
    assert src['frames']==int(row['frames']) and src['revision']==REV
    assert record['sha256']==src['archive_sha256'] and record['path']==src['filename']
    assert src['filename'].startswith('Roco_ChamberTask/batch2/')
    orig=p/'galbot_success.hdf5';rec=src['files'][orig.name]
    dest=ROOT/f'{i:03}.pt';done=ROOT/'ready'/f'{i:03}.json'
    if done.exists():
        m=read(done)
        assert m['source_sha256']==rec['sha256'] and sha(dest)==m['sha256']
        return m
    assert orig.stat().st_size==rec['size'] and sha(orig)==rec['sha256']
    payload,report=read_state(orig,i)
    assert payload['episode']==i and payload['split']=='train' and payload['action_hash']==row['action_hash']
    assert report['retained']==int(row['frames']) and report['max_joint_error']<1.e-6
    geometry=states(orig,report['offset'])
    if dest.exists():
        existing=torch.load(dest,weights_only=True,map_location='cpu',mmap=True)
        assert set(existing)==set(payload)
        for key,value in payload.items():
            if torch.is_tensor(value):assert torch.equal(value,existing[key])
            else:assert value==existing[key]
    else:
        tmp=dest.with_suffix('.tmp')
        torch.save(payload,tmp);tmp.replace(dest)
        emit(dest.with_suffix('.json'),report)
    meta=dict(episode=i,split='train',frames=src['frames'],action_hash=row['action_hash'],source_sha256=rec['sha256'],
        source_offset=report['offset'],max_joint_error=report['max_joint_error'],sha256=sha(dest),
        geometry=geometry,moving_error_48mm=report['errors'][48]['moving_wrist'])
    emit(done,meta)
    return read(done)
def summary(recs):
    stats={}
    for k in ('robot','chamber','old_part','sponge'):
        items=[m['geometry'][k] for m in recs]
        initial=np.asarray([r['initial'] for r in items])
        retained=np.asarray([r['retained'] for r in items])
        stats[k]=dict(unique_initial=len(np.unique(initial.round(5),axis=0)),initial_min=initial.min(0),initial_max=initial.max(0),
                   retained_min=retained.min(0),retained_max=retained.max(0),
                   peak_xy_m=max(x['max_xy_m'] for x in items),peak_rot_deg=max(x['max_rot_deg'] for x in items))
    error=np.asarray([r['moving_error_48mm'] for r in recs if r['moving_error_48mm']])
    return dict(split='train',batch='2',rows=sum(r['frames']for r in recs),geometry=stats,
                episodes=len(recs),offsets=dict(Counter(r['source_offset'] for r in recs)),max_joint_error=max(r['max_joint_error']for r in recs),
                moving_wrist_48mm_per_episode_median=np.median(error,axis=0),
                label_format='NNN.pt world[N,3,11], mask[N,3], se2[N,3], leads=(4,16,48), action_hash, episode, split. No additional actor input. Geometry metadata contains initial xyz in metres and yaw in degrees.')
def main():
    assert sys.argv[1:] in (['--ready'],['--follow']) and __debug__
    torch.set_num_threads(1)
    rows,ix=indexed()
    (ROOT/'ready').mkdir(parents=True,exist_ok=True)
    results={};deadline=time.monotonic()+2400
    while time.monotonic()<deadline:
        before=len(results)
        for i,row in sorted(rows.items()):
            if i in results or not (ORIG/str(i)/'source.json').exists():continue
            assert allowed(ROOT)
            results[i]=process(i,row,ix[str(i)])
            if len(results)%10==0:print('Measured labels',len(results),i,flush=True)
        if results and (before!=len(results) or len(results)==len(rows)):
            recs=[results[k] for k in sorted(results)]
            status=summary(recs)
            emit(ROOT/'progress.json',status)
            print('Completed',len(recs),status['rows'],status['offsets'],flush=True)
            if len(results)==len(rows):
                emit(ROOT/'index.json',dict(source_index_sha=sha(INDEX),**status,records=recs))
                return
        if sys.argv[1:]!=['--follow']:return
        time.sleep(15)
    raise RuntimeError('Not all source markers have arrived')
if __name__=='__main__':main()
