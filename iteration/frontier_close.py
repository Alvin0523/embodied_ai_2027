"""Assisted local diagnostic only. Does backing out let a supported lid settle?

Replay a verified opening. After the cut the base stays stopped and both
hands stay open. Withdraw the right hand before moving the supporting left
hand. Compare a bounded return along the earlier achieved poses with simple
outward disengagement. No replacement was installed in either fixture.
"""
import os
import sys
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from geometry import fk

ROOT = Path("out/recheck/frontier-close")
SOURCES = (
    ("guardedC35/11-88724",6917,388,51,"365b7871ae4602a9a47479b3dfae98761629d9d8539216765910b973047ee7fb"),
    ("guardedC66/0-92337",6002,672,112,"e28659e96449ff985b0aac317c85e352a97af4ee114f510430ec2034fd9e472e"),
)
STRIDE = 4
LIVE_STEPS = 800
STEP_M = .012
STEP_ROT = np.deg2rad(5.)


def source(index):
    if index not in range(4):
        raise IndexError(index)
    name,scene,cut,low,expected = SOURCES[index//2]
    folder = Path('out/approach-study/confirm')/name
    s = json.loads((folder/'summary.json').read_text())
    assert s['scene_seed']==scene and not s.get('assisted')
    assert 0 < s['scores']['1b_lid_stable_open'] < cut/50
    assert s['permit'] is None or s['permit']>=cut
    with np.load(folder/'trace.npz') as z:
        prefix = z['cmd'][:cut].astype('f')
    assert prefix.shape == (cut,20) and np.isfinite(prefix).all()
    assert sha256(prefix.tobytes()).hexdigest() == expected
    assert (prefix[:,14:16]>0).all() and (prefix[4*low:,16:]==0).all()
    return folder,scene,low,prefix


def observed(q):
    a = fk(torch.as_tensor(q).float())[:,0].numpy()
    return np.concatenate([a[:,:,:3,3], Rotation.from_matrix(
        a[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(len(a),2,4)],axis=-1)


def tip(w):
    return w[:3] - .21*Rotation.from_quat(w[3:]).as_matrix()[:,0]


def bounded(start,target):
    d = target[:3] - start[:3]
    p = start[:3]+d*min(1.,STEP_M/max(1e-8,np.linalg.norm(d)))
    r = Rotation.from_quat(start[3:])
    v = (r.inv()*Rotation.from_quat(target[3:])).as_rotvec()
    rot = r*Rotation.from_rotvec(v*min(1.,STEP_ROT/max(1e-8,np.linalg.norm(v))))
    return np.r_[p,rot.as_quat()]


class Return:
    def __init__(self,prefix,low,reverse):
        self.prefix = prefix
        self.cut = len(prefix)
        self.low = low
        self.reverse = reverse
        self.history = []
        self.cmd = []
        self.log = []
        self.phase = 'opening'
        self.right_at = self.clear_at = None
        self.good = 0
        self.motion = []

    def _begin(self,measured):
        self.phase = 'right'
        self.start = measured.copy()
        self.right_goal = measured[1].copy()
        self.right_goal[:3] += [-.16,-.035,.025]
        self.left_goal = measured[0].copy()
        self.left_goal[0] = max(.12, self.history[self.low][0]-.12)
        self.left_goal[1] += .055
        # Only measured left-arm poses from this very replay. Both fixtures
        # have a stationary base throughout this final portion of opening.
        self.waypoints = [a.copy() for a in self.history[self.low::2]]
        if self.reverse:
            self.left_goal[2:] = self.history[self.low][2:]

    def control(self,t,measured,grip):
        if t==self.cut:
            self._begin(measured)
        target = self.cmd[-1][-1].copy()
        target[14:16] = 1.
        target[16:] = 0.
        right = float(tip(self.start[1])[0]-tip(measured[1])[0])
        left = float(tip(self.start[0])[0]-tip(measured[0])[0])
        error = np.linalg.norm(target[:14].reshape(2,7)[:,:3]-measured[:,:3],axis=1)
        if (not np.isfinite(measured).all() or not np.isfinite(grip).all()
                or np.max(grip)>.45 or error.max()>.10):
            self.phase = 'blocked'
        if self.right_at is not None and right < .090:
            self.phase = 'blocked'
        if self.phase == 'right':
            self.good = self.good+1 if right>.12 and error[1]<.030 else 0
            if self.good>=3:
                self.right_at = t
                self.phase = 'reverse' if self.reverse else 'withdraw'
            elif t-self.cut>160:
                self.phase = 'blocked'
            elif error[1]<.060:
                target[7:14] = bounded(target[7:14],self.right_goal)
        elif self.phase in ('reverse','withdraw') and error[0]<.070:
            goal = self.waypoints[-1] if self.phase == 'reverse' else self.left_goal
            target[:7] = bounded(target[:7],goal)
            if np.linalg.norm(target[:3]-goal[:3])<.001 and abs(target[3:7]@goal[3:])>.999:
                if self.phase == 'reverse':
                    self.waypoints.pop()
                    if not self.waypoints:
                        self.phase = 'withdraw'
                elif left>.16 and error[0]<.035:
                    self.clear_at = t
                    self.phase = 'settle'
        self.motion.append(tip(measured[0]))
        self.log.append([t,self.phase,right,left,*error.tolist()])
        return np.tile(target,(4,1))

    def predict(self,obs):
        t = 4 * len(self.cmd)
        measured = observed(np.asarray(obs['joint_pos'])[None])[0]
        if t<self.cut:
            self.history.append(measured[0])
            out = self.prefix[t:t+4]
        else:
            out = self.control(t,measured,obs['gripper_pos'])
        assert out.shape==(4,20) and np.isfinite(out).all()
        self.cmd.append(out.copy())
        return out


def validate(issued,model):
    cut = model.cut
    assert np.array_equal(issued[:cut],model.prefix)
    assert (issued[cut:,16:]==0).all() and (issued[cut:,14:16]>0).all()
    stop = model.right_at or len(issued)
    assert (issued[cut:stop,:7]==issued[cut-1,:7]).all()
    pose = issued[cut-1:,:14].reshape(-1,2,7)
    assert np.linalg.norm(np.diff(pose[:,:,:3],axis=0),axis=2).max() <= STEP_M+1e-5
    for i in (0,1):
        rot = Rotation.from_quat(pose[:,i,3:])
        assert (rot[:-1].inv()*rot[1:]).magnitude().max() <= STEP_ROT+1e-5


def audit_return(issued, m, rows):
    """Evaluate measured separation and first closure only after simulation."""
    n = len(issued)
    tail = m.log[-100//STRIDE:]
    ticks = [v[0] for v in tail]
    assert ticks == list(range(n-100, n, STRIDE))
    right = min(v[2] for v in tail)
    left = min(v[3] for v in tail)
    clear = (all(v[1]=='settle' for v in tail) and right>.12 and left>.16)
    first_cmd = next((t for t in range(m.cut,n,STRIDE)
                      if not np.array_equal(issued[t,:7],issued[m.cut-1,:7])),None)
    first_motion = None
    if first_cmd is not None:
        ref = m.motion[(first_cmd-m.cut)//STRIDE]
        first_motion = next((v[0] for v,x in zip(m.log,m.motion)
                             if v[0]>first_cmd and np.linalg.norm(x-ref)>.015),None)
    closed = next((r[0] for r in rows if r[0]>m.cut and r[3]),None)
    timing = ('never' if closed is None else
              'before_left_command' if first_cmd is None or closed<=first_cmd else
              'before_confirmed_left_motion' if first_motion is None or closed<=first_motion
              else 'after_left_motion')
    return dict(withdrawn_two_seconds=clear,final_right_min_m=right,final_left_min_m=left,
                first_left_command_at=first_cmd,first_left_motion_at=first_motion,
                first_closed_still_at=closed,closure_timing=timing)


def trial(index):
    from heading_trace import Record
    from benchmark import run
    from confirm_watch import atomic
    from mv_schedule import pending
    from frontier_stage_audit import arm, report
    if not pending() or any((p/'STOP').exists() for p in (ROOT,ROOT.parent)):
        raise RuntimeError('Stopped or outside experiment window')
    folder,scene,low,prefix = source(index)
    cut = len(prefix)
    dst = ROOT / os.environ['SLURM_ARRAY_JOB_ID'] / str(index)
    dst.mkdir(parents=True,exist_ok=False)
    m = Return(prefix,low,index%2==0)
    policy = Record(m)
    method = 'reverse' if m.reverse else 'outward'
    print('ASSISTED open-lid diagnostic',scene,method,'cut',cut,flush=True)
    arm(dst,cut)
    result = run(policy,dst/'run',4,cut+LIVE_STEPS,rate=50,local_scene_seed=scene)
    policy.save(dst/'robot.npz',4)
    issued = np.concatenate(m.cmd)[:result['steps']]
    np.savez(dst/'trace.npz',cmd=issued)
    atomic(dst/'feedback.json',json.dumps(m.log,indent=2))
    physics = report(dst,cut,result['steps'])
    events = [json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    scores = {e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    sent = np.array([e['values'] for e in events if e['type']=='action'])
    assert sent.shape == issued.shape and np.allclose(sent,issued,rtol=1e-5,atol=1e-5)
    validate(issued,m)
    verified_start = bool(physics['open_through_prior_second'] and physics['open_at_cut']
                          and scores.get('1b_lid_stable_open',1e6) <= cut/50)
    audit = audit_return(issued,m,[json.loads(line) for line in
                                   (dst/'measurements.jsonl').read_text().splitlines()])
    returned = bool(verified_start and audit['withdrawn_two_seconds'] and physics['returned_closed_one_second'])
    summary = dict(trial=index,scene=scene,source=str(folder),method=method,assisted=True,
                   diagnostic_only=True,cut=cut,steps=result['steps'],physics=physics,
                   prefix_sha256=sha256(prefix.tobytes()).hexdigest(),scores=scores,
                   right_retracted_at=m.right_at,left_withdrawn_at=m.clear_at,last_phase=m.phase,
                   valid=verified_start,**audit,physical_return=returned,
                   returned_after_left_motion=returned and audit['closure_timing']=='after_left_motion')
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


def check():
    from frontier_stage_audit import span
    assert span([True,False,True,True]) == (2,2)
    assert os.access('pilot/frontier-measure.sh',os.X_OK)
    for index in range(4):
        folder,scene,low,prefix = source(index)
        cut = len(prefix)
        with np.load(folder/'robot.npz') as z:
            poses = observed(z['q'][:cut//4+1])
            grip = z['g'][cut//4]
        for prevent in (False,True):
            m = Return(prefix,low,index%2==0)
            m.history = list(poses[:-1,0])
            m.cmd = list(prefix.reshape(-1,4,20))
            measured = poses[-1].copy()
            for t in range(cut,cut+LIVE_STEPS,4):
                cmd = m.control(t,measured,grip)
                m.cmd.append(cmd)
                if not prevent:
                    measured = cmd[-1,:14].reshape(2,7).astype(float)
            validate(np.concatenate(m.cmd),m)
            if prevent:
                assert m.phase == 'blocked' and m.right_at is None
            else:
                assert m.phase == 'settle' and m.clear_at+100 < cut+LIVE_STEPS
                issued = np.concatenate(m.cmd)
                a = audit_return(issued,m,[[cut+1,0,0,True]])
                assert a['withdrawn_two_seconds'] and a['closure_timing']=='before_left_command'
                assert audit_return(issued,m,[[m.clear_at+4,0,0,True]])['closure_timing']=='after_left_motion'
                m.log[-2][3] = .10
                assert not audit_return(issued,m,[])['withdrawn_two_seconds']
                print(index,scene,cut,'ideal tracking only',m.right_at,m.clear_at)


if __name__ == '__main__':
    if sys.argv[1:] == ['--check']:
        check()
    elif not sys.argv[1:]:
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --check or a Slurm array')
