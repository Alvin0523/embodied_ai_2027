"""Physical co-ordination at the first loaded transfer above the chamber. Retrospective only."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_demo_late_wire import ROOT,PROJECT,TRACK,emit
from generalist_demo_late_report import OUT
from generalist_codec_intent import index
sys.path.append(str(TRACK/'.venv/lib/python3.12/site-packages'))
import h5py
DEST=OUT/'clearance'
# Local collider half extents measured from Sponge027_Collider1 USD mesh.
HALF=np.array([.0500025,.0250025,.0150025])
def first(b):
    ix=np.flatnonzero(b)
    return None if not len(ix) else int(ix[0])
def vec(x):return (np.array(x).astype(float)*1000).round(3).tolist()
def pose_record(w,b,x,active,finger,ref,idx,meta):
    # Compare sequences at the same physical event rather than nominal tick.
    c=first(active)
    if c is None:return dict(**meta,valid=False,reason='no right close')
    picked=first((x[:,2]-x[0,2]>.015)&active)
    if picked is None:return dict(**meta,valid=False,reason='no loaded lift')
    opened=first(~active[picked:])
    bound=len(x) if opened is None else min(picked+opened,len(x))
    now=np.arange(len(x))
    across=first((x[:,0]<=ref[0]+.344)&(x[:,2]>1.19)&(now>=picked)&(now<bound))
    if across is None:return dict(**meta,valid=False,reason='no first high crossing')
    down=first((x[:,2]<=1.19)&(now>across)&(now<bound))
    if down is None:return dict(**meta,valid=False,reason='no closed-command descent')
    r=Rotation.from_quat(b[:,3:]);xyz=b[:,:3]
    def motion(i,j):
        delta_base=xyz[j]-xyz[i]
        delta_turn=(r[j]*r[i].inv()).apply(w[i]-xyz[i])-(w[i]-xyz[i])
        delta_arm=w[j]-w[i]-delta_base-delta_turn
        delta_grasp=(x[j,:3]-w[j])-(x[i,:3]-w[i])
        delta=x[j,:3]-x[i,:3]
        assert np.max(abs(delta-delta_base-delta_turn-delta_arm-delta_grasp))<1e-5
        return dict(ticks=j-i,base=vec(delta_base),turn=vec(delta_turn),arm=vec(delta_arm),grasp=vec(delta_grasp),
                wrist=vec(w[j]-w[i]),object=vec(delta))
    def point(i):
        extent=abs(Rotation.from_quat(x[i,3:]).as_matrix())@HALF
        center=x[i,:3]-ref
        near=center[1]+.347
        return dict(tick=int(idx+i),base=vec(b[i,:3]),wrist=vec(w[i]),object=vec(x[i,:3]),
            measured_finger=round(float(finger[i]),4),half_y_mm=round(float(extent[1])*1000,2),
            y_center_mm=round(float(near*1000),2),y_edge_mm=round(float((near-extent[1])*1000),2),
            x_center_mm=round(float((.344-abs(center[0]))*1000),2))
    return dict(**meta,valid=True,close_tick=int(idx+c),lift_tick=int(idx+picked),before=point(0),
            across=point(across),down=point(down),approach=motion(0,across),descent=motion(across,down),
            total=motion(0,down),prior=motion(max(across,down-48),down))
def expert(ep,path,start,epmeta):
    with h5py.File(path,'r') as h:
        d=h['data/demo_0'];s=d['states'];o=d['obs']
        ref=s['rigid_object/Chamber002/root_pose'][25,:3]
        lo=max(1,start);hi=min(len(o['actions']),lo+850)
        fields=lambda k:s[k][lo-1:hi-1]
        return pose_record(o['eef_pos'][lo:hi,1],fields('articulation/robot/root_pose'),
          fields('rigid_object/spongebody/root_pose'),o['actions'][lo:hi,15]<0,
          fields('articulation/robot/joint_position')[:,69],ref,lo,epmeta)
def training():
    records={r['episode']:r for r in index()}
    meta=json.loads(Path('out/recheck/generalist-render/intent/events.json').read_text())['records']
    assert len(meta)==216 and {r['episode'] for r in meta}==set(records)
    rows=[]
    for item in meta:
        ep=item['episode'];rec=records[ep]
        assert rec['split']=='train' and rec['offset']==item['source_offset']
        k=item['pick'][1]
        if k is None or k<0:
            rows.append(dict(episode=ep,valid=False,reason='no labelled sponge pickup'));continue
        event=item['events'][k]
        if event['object']!=1 or event['hand']!=1:
            rows.append(dict(episode=ep,valid=False,reason='no right sponge pickup'));continue
        src=Path('pilot/original1/galbot_success.hdf5') if ep==1 else Path('out/recheck/generalist-train-original')/str(ep)/'galbot_success.hdf5'
        meta=dict(episode=ep,split='train',layout=item['narrow_layout'])
        row=expert(ep,src,int(event['start'])+rec['offset']-35,meta)
        rows.append(row)
        if len(rows)%40==0:print('training sources checked',len(rows),flush=True)
    assert len(rows)==216
    return rows
def rollout(folder):
    row=json.loads((folder/'summary.json').read_text())
    assert row['assisted'] and not row['official'] and row['issued_equals_prefix']
    with np.load(folder/'physical.npz',allow_pickle=False) as d:
        return pose_record(d['eef_pos'][:,1],d['articulation/robot/root_pose'],
            d['rigid_object/spongebody/root_pose'],np.r_[False,d['issued'][:,15]<0],
            d['gripper_pos'][:,1],np.asarray(row['physical']['replacement_target_xyz']),0,
            dict(episode=row['episode'],split=row['split'],variant=row['variant'],job=folder.parent.name,index=folder.name))
def stats(rows):
    keep=[v for v in rows if v['valid']]
    vals=lambda get:np.round(np.percentile([get(v) for v in keep],[10,50,90],axis=0),2)
    out=dict(total=len(rows),usable=len(keep),positive_clearance=sum(r['down']['y_edge_mm']>0 for r in keep),
        edge_clearance_mm=vals(lambda r:r['down']['y_edge_mm']),center_clearance_mm=vals(lambda r:r['down']['y_center_mm']),
        finger=vals(lambda r:r['down']['measured_finger']))
    for stage in ('approach','descent','total','prior'):
        out[stage]={k:vals(lambda r:r[stage][k]) for k in ('ticks','base','turn','arm','grasp','wrist','object')}
    return out
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    trial=ROOT.parent/'night-generalist-handoff-pickup-v5-prior'/'95560'
    samples=[expert(541,ROOT.parent/'generalist-dev-original/541/galbot_success.hdf5',1200,dict(episode=541,split='dev',variant='expert')),
          rollout(trial/'0'),rollout(trial/'1')]
    emit(DEST/'matched.json',samples)
    for item in samples:print(item['variant'],item['down'],item['descent'],flush=True)
    tr=training();emit(DEST/'training.json',tr)
    overall=stats(tr);emit(DEST/'summary.json',overall)
    print('Total valid',overall['usable'],'positive',overall['positive_clearance'],'edge intervals mm',overall['edge_clearance_mm'])
    print('Descent relative displacement distributions',overall['descent'])
if __name__=='__main__':main()

