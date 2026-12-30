"""Offline calibration of approach goals from archived successful rollouts only."""
from pathlib import Path
import os,json,numpy as np,torch
from geometry import fk,mat
from collections import defaultdict
from confirm_watch import S,read,atomic
O=Path('out/recheck/night-alignment')
def kinematics(q,p,r):
    w=fk(torch.as_tensor(q))[:,0]
    rb=(mat(torch.as_tensor(r))*torch.tensor([1,-1,-1]))@w[...,:3,:3].transpose(-1,-2)
    xyz=torch.as_tensor(p)-(rb@w[...,:3,3:])[...,0]
    yaw=torch.atan2(rb[...,1,0],rb[...,0,0])
    assert (xyz[:,0]-xyz[:,1]).norm(dim=1).max()<.01 and (yaw[:,0]-yaw[:,1]).abs().max()<.017
    return torch.cat([xyz.mean(1)[:,:2],yaw.mean(1,keepdim=True)],1).numpy()

def archive():
    files=sorted(S.glob('guarded*/*/summary.json'))
    rows=[]
    skip={x['scene'] for x in read(O/'poses.json')}
    skip.update(r['scene'] for r in read(O.parent/'evening/extended/plan.json'))
    for path in files:
        if not (path.parent/'robot.npz').is_file():continue
        data=read(path)
        if data.get('approach') not in ('fusion2','motion0') or data.get('premature') or data.get('assisted'):continue
        label=data['scene_seed']
        if label in skip:continue
        stable=data['scores'].get('1b_lid_stable_open')
        close=data.get('first_close')
        lift=data['scores'].get('2_part_lifted_1cm')
        early=stable is not None and stable<=18
        good=bool(early and close is not None and lift and stable<=close/50<lift)
        with np.load(path.parent/'robot.npz') as z:
            assert z['stride']==4
            q,p,r=[z[k][:64] for k in ('q','p','r')]
        if len(q)!=64:continue
        pose=kinematics(q,p,r)
        rows.append(dict(scene=label,run=str(path.parent),stable=early,lift=good,pose=pose.tolist()))
    atomic(O/'archive.json',json.dumps(rows))
    return rows

def goal(rows):
    poses=defaultdict(list)
    for r in rows:
        if r['lift']:
            sec=read(Path(r['run'])/'summary.json')['scores']['1a_lid_lifted_1cm']
            stop=min(41, int(sec*50/4))
            if stop<5:continue
            poses[r['scene']].append(np.median(np.array(r['pose'])[stop-5:stop],0))
    assert len(poses)>=12
    per_scene=np.stack([np.median(v,0) for v in poses.values()])
    print('Strong outcomes',len(per_scene),'p10,25,50,75,90',np.round(np.percentile(per_scene,[10,25,50,75,90],axis=0),4))
    center=np.median(per_scene,0)
    spread=np.median(np.abs(per_scene-center),0)
    # Suppress yaw corrections on in-distribution starts.
    return dict(center=center.tolist(),spread=spread.tolist(),eligible_scenes=len(poses),
                episodes=len(rows),scenes=len({r['scene'] for r in rows}),observations='q + measured eef pose')
def check(rows,target):
    neutral=target['center'][2]
    print('Excluded evening cases, historical check with repeated starts')
    for lower,upper in [(0,85),(85,89),(89,93),(93,97),(97,180)]:
        pool=[r for r in rows if lower<=np.rad2deg(r['pose'][0][2])<upper]
        if pool:
            print('reset yaw',lower,upper,'scenes',len(set(r['scene'] for r in pool)), 'early stable',sum(r['stable'] for r in pool), 'ordered lifts',sum(r['lift'] for r in pool),'of',len(pool))
    z=np.array([r['pose'] for r in rows if r['lift']])
    print('median poses each 8',np.median(z[:,::8],axis=0).round(4))
    g=np.array(target['center'])
    for key in ['lift','stable','miss']:
        r=[np.asarray(row['pose'])[45] for row in rows if (row[key] if key!='miss' else not row['stable'])]
        print(key,'goal deviation at 180 ticks',np.percentile(np.abs(r-g),[25,50,75],axis=0).round(4))
if __name__=='__main__':
    torch.set_num_threads(1)
    rows=read(O/'archive.json') if (O/'archive.json').exists() else archive()
    target=goal(rows)
    check(rows,target)
    atomic(O/'goal.json',json.dumps(target,indent=2))
