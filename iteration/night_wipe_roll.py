"""Matched assisted test of the expert median wrist roll on the two 5962 pickups.

Keep the measured-tip controller and the requested approach axis fixed. Slowly
turn only about that axis above the seat. The pose and wrist checks are live.
Only the evaluator reads score events, after simulation.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from night_wipe import plan as original, fixture, read, evaluate, LIVE_STEPS
from night_wipe_policy import Lower

OUT=Path('out/recheck/night-roll')
FIT='3099bc9d33b59341b63b1ba35f9332e431edc39b6a08cc0d5155baf781a98700'
STEP=.024


def plan():
    return [dict(row,baseline=f'94267/{i}',fit_sha256=FIT,roll_step_rad=STEP)
            for i,row in enumerate(original()[:4])]


class Roll(Lower):
    def __init__(self,*args):
        super().__init__(*args)
        path=OUT/'fit.json'
        assert sha256(path.read_bytes()).hexdigest()==FIT
        fit=read(path)
        self.initial_rotation=Rotation.from_quat(self.prefix[-1,10:14])
        self.axes=self.initial_rotation.as_matrix()
        assert np.allclose(self.axes[:,0],fit['axis'],atol=2e-5)
        self.goal_angle=self.angle(fit['gripper_axis'])
        assert .1<abs(self.goal_angle)<1.25
        self.turn=0.
        self.roll=[]

    def angle(self,y):
        return float(np.arctan2(self.axes[:,2]@y,self.axes[:,1]@y))

    def advance(self,t,p,local,frame,target,sample):
        self.frame=frame
        return super().advance(t,p,local,frame,target,sample)

    def predict(self,obs):
        t=4*len(self.cmd)
        out=super().predict(obs)
        if t<self.cut:
            return out
        sample=self.gate.samples[-1]
        y=-self.frame.T@Rotation.from_quat(obs['eef_quat'][1]).as_matrix()[:,1]
        measured=self.angle(y)
        last=self.turn
        if (self.armed and self.halt is None and self.phase in ('center','lower')
            and sample['fresh'] and sample['aligned'] and .85<sample['angle']<1.665
            and self.log[-1][2][2]>self.floor+.105 and np.linalg.norm(self.log[-1][3])<.090):
            self.turn+=float(np.clip(self.goal_angle-self.turn,-STEP,STEP))
            quat=(self.initial_rotation*Rotation.from_rotvec([self.turn,0,0])).as_quat()
            out[:,10:14]=quat
            self.cmd[-1]=out.copy()
        self.roll.append([t,measured,last,self.turn])
        return out


def verify(w,cmd):
    assert np.array_equal(cmd[:w.cut],w.prefix) and np.isfinite(cmd).all()
    assert (cmd[w.cut:,15]<0).all() and (cmd[w.cut:,16:]==0).all()
    assert (cmd[w.cut:,:7]==cmd[w.cut-1,:7]).all() and (cmd[w.cut:,14:16]==cmd[w.cut-1,14:16]).all()
    assert np.max(np.abs(np.diff(cmd[w.cut-1:,7:10],axis=0)))<=w.rate+1e-6
    rot=Rotation.from_quat(cmd[w.cut-1:,10:14])
    assert (rot[:-1].inv()*rot[1:]).magnitude().max()<=STEP+1.e-6
    assert np.allclose(rot.as_matrix()[:,:,0],w.axes[:,0],atol=2.e-6)
    assert (w.initial_rotation.inv()*rot).magnitude().max()<=abs(w.goal_angle)+1.e-6
    if w.halt is not None:
        assert (cmd[w.halt:,7:14]==cmd[w.halt-1,7:14]).all()


def individual(w,result,steps):
    readings={r['tick']:r for r in w.gate.samples}
    end=min(t for t in (w.halt,w.lost,steps) if t is not None)
    held=[]
    for name,sec in result['scores'].items():
        tick=round(sec*50)
        center=tick//4*4
        if not (name.startswith('4b_wipe_') and result['valid'] and w.cut+25<=tick and center+24<end):
            continue
        window=[readings.get(t) for t in range(center-24,center+28,4)]
        if all(r and r['fresh'] and r['aligned'] and .85<r['angle']<1.665 for r in window):
            held.append(name)
    return held


def trial(index):
    from night_start import allowed
    if not __debug__ or not allowed(OUT):
        raise RuntimeError('Outside experiment window')
    from benchmark import run
    from heading_trace import Record
    from confirm_watch import atomic
    assert 0<=index<len(plan()) and read(OUT/'plan.json')==plan()
    spec=plan()[index]
    folder,r,s,prefix,first=fixture(original()[index])
    dst=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    w=Roll(prefix,first,s['next_grip'],spec['mode'])
    model=Record(w)
    limit=w.cut+LIVE_STEPS
    print('ASSISTED only',spec,w.cut,limit,w.goal_angle,flush=True)
    result=run(model,dst/'run',4,limit,rate=50,local_scene_seed=spec['scene'])
    steps=result['steps']
    model.save(dst/'robot.npz',4)
    cmd=np.concatenate(w.cmd)[:steps]
    np.savez(dst/'trace.npz',cmd=cmd)
    atomic(dst/'wrist-evidence.json',json.dumps(w.gate.samples))
    atomic(dst/'entry.json',json.dumps(w.log))
    atomic(dst/'orientation.json',json.dumps(w.attitude))
    atomic(dst/'roll.json',json.dumps(w.roll))
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    sent=np.array([e['values'] for e in events if e['type']=='action'])
    assert sent.shape==cmd.shape and np.allclose(sent,cmd,rtol=1e-5,atol=1.e-5)
    verify(w,cmd)
    metrics=evaluate(w,s,events,steps)
    held=individual(w,metrics,steps)
    summary=dict(assisted=True,trial=index,**spec,source=str(folder),cut=w.cut,steps=steps,limit=limit,
                 prefix_sha256=sha256(prefix.tobytes()).hexdigest(),next_grip=s['next_grip'],
                 armed=w.armed,fresh_handoff=w.armed,begin_descent=w.down,contact=w.touch,
                 lift=w.lift,cleared_at=w.clear,wall_start=w.wall,wall_proxy=w.wall_touch,
                 lost=w.lost,halt=w.halt,reason=w.reason,phase=w.phase,
                 axis_error_at_cut=w.attitude[0][1],min_axis_error=min(r[1] for r in w.attitude),
                 roll_target=w.goal_angle,roll_command=w.turn,roll_observed_final=w.roll[-1][1],
                 individual_held=held,**metrics)
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


def check():
    import cv2
    from unittest.mock import patch
    import night_wipe_check as old
    cv2.setNumThreads(1)
    assert __debug__ and read(OUT/'plan.json')==plan()
    with patch.object(old,'Lower',Roll),patch.object(old,'verify',verify):
        for i in (0,2):
            old.replay(original()[i:i+2])
            _,_,s,prefix,first=fixture(original()[i])
            w=Roll(prefix,first,s['next_grip'],'direct')
            print('Validated roll target',w.goal_angle)
            w.cmd=list(prefix.reshape(-1,4,20).copy())
            # Exercise a full turn with synthetic public observations. No simulator.
            w.armed=True
            w.floor=0.
            w.phase='lower'
            w.frame=np.eye(3)
            w.gate.samples=[dict(fresh=True,aligned=True,angle=1.5)]
            def fake(self,obs):
                out=self.cmd[-1].copy()
                out[:,16:]=0.
                self.cmd.append(out)
                self.log.append([None,None,[0,0,1],[0,0,0]])
                return out
            with patch.object(Lower,'predict',fake):
                for _ in range(65):
                    w.predict(dict(eef_quat=np.tile([0,0,0,1],(2,1))))
            assert abs(w.turn-w.goal_angle)<1.e-7
            verify(w,np.concatenate(w.cmd))
            r=dict(valid=True,scores={'4b_wipe_wall_x_pos':(w.cut+80)/50})
            w.gate.samples=[dict(fresh=True,aligned=True,angle=1.5,tick=t)
                            for t in range(w.cut,w.cut+120,4)]
            assert individual(w,r,w.cut+120)==list(r['scores'])
            w.gate.samples[20]['fresh']=False
            assert not individual(w,r,w.cut+120)
    print('Four assisted replay and synthetic checks passed')


if __name__=='__main__':
    if sys.argv[1:]==['--plan']:
        from confirm_watch import atomic
        OUT.mkdir(parents=True,exist_ok=True)
        if not (OUT/'job.id').exists():
            atomic(OUT/'plan.json',json.dumps(plan(),indent=2))
        assert read(OUT/'plan.json')==plan()
        print(json.dumps(plan(),indent=2))
    elif sys.argv[1:]==['--check']:
        check()
    elif not sys.argv[1:]:
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --plan, --check or a Slurm array')
