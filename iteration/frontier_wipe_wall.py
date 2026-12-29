"""Assisted wall contact after a recorded floor withdrawal. No simulator inputs.

Use the measured wrist pose at the successful inside-part close as the reference.
After a fresh grip check, try only the nearest face. Keep the base stopped.
The two conditions vary the upper bound on lateral tracking error.
"""
import os
import sys
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from geometry import fk, mat
from frontier_wipe import read, GripGate, ordered, ROOT, STRIDE, CAMS


def select(tag):
    folders = {f'w12-{i}': Path(f'out/wipe/assisted/w12-{i}-89752') for i in (0, 1)}
    folders.update({f'93077-{i}':ROOT/'93077'/str(i) for i in range(4)})
    folder = folders[tag]
    row = read(folder/'summary.json')
    s = read(Path(row['source'])/'summary.json')
    assert row['assisted'] and row['valid'] and row['lost'] is None and row['armed']
    if tag.startswith('93077-'):
        assert row['floor_with_retention'] and row['fresh_handoff']
    assert '4b_wipe_floor' in row['credited'] and row['scene'] == s['scene']
    assert row['withdraw_index'] is not None and row['withdraw_index'] >= row['contact_index']
    assert ordered(s, row['scores'], row['cut'])
    # Take the previously issued upward motion only until there is measured
    # clearance. The cut derives from a public control event, never score timing.
    cut = row['cut'] + (row['withdraw_index'] + 16) * STRIDE
    assert row['scores']['4b_wipe_floor'] < cut / 50 and cut < row['steps']
    assert not any(k.startswith('4b_wipe_wall') for k in row['scores'])
    with np.load(folder/'trace.npz') as z:
        prefix = z['cmd'][:cut].astype('f')
    with np.load(Path(row['source'])/'trace.npz') as z:
        assert np.array_equal(prefix[:row['cut']], z['cmd'][:row['cut']])
    assert prefix.shape == (cut,20) and np.isfinite(prefix).all()
    closed = prefix[:,15] < 0
    edges = np.flatnonzero(closed & ~np.r_[False,closed[:-1]])
    assert len(edges)==2 and edges[1] == s['next_grip'] and edges[0] % 4 == 0
    assert np.flatnonzero(~closed & np.r_[False,closed[:-1]]).tolist() == [s['release_tick']]
    return folder,row,s,prefix,int(edges[0])


def pose(obs):
    rot = mat(torch.tensor(obs['eef_quat'][1])).numpy()
    point = np.array(obs['eef_pos'][1]) - .21*rot[:,0]
    hand = fk(torch.tensor(obs['joint_pos'])[None])[0,0,1].numpy()
    world_from_base = (rot * [1.,-1.,-1.]) @ hand[:3,:3].T
    return point, hand[:3,3], world_from_base


class Wall:
    def __init__(self,prefix,first,close,index):
        assert index in (0,1)
        self.prefix = prefix
        self.cut = len(prefix)
        self.first = first
        self.gate = GripGate(close)
        self.cmd = []
        self.log = []
        self.floor = np.inf
        self.missing = self.pressure = self.deformation = self.still = 0
        self.phase = 'replay'
        self.armed = False
        self.lost = self.touch = self.retreat = None
        self.face = None
        with np.load('out/recheck/floor.npz') as f:
            self.rate = float(f['rate'])
        self.limit = self.rate * (2 if index == 0 else 3)

    def _begin(self,point,t):
        # World-aligned faces, estimated origin from the earlier interior grasp.
        d = point - self.origin
        axis = int(np.abs(d[:2]).argmax())
        self.normal = np.eye(3)[axis] * np.sign(d[axis])
        self.face = '4b_wipe_wall_' + 'xy'[axis] + ('_pos' if d[axis]>0 else '_neg')
        self.start = point.copy()
        self.start_load = self.gate.samples[-1]['angle']
        self.armed = bool(self.gate.retained() and .06 < point[2]-self.floor < .18
                          and .12 < abs(d[axis]) < .34)
        self.phase = 'advance' if self.armed else 'blocked'
        self.last = point.copy()
        print('Live assisted wall handoff', t, self.armed, self.face, d, point[2]-self.floor, flush=True)

    def predict(self,obs):
        t = len(self.cmd)*4
        self.gate.observe(t,obs)
        if t == self.first:
            self.origin = pose(obs)[0]
        if t < self.cut:
            if t >= self.cut - 88:
                self.floor = min(self.floor, float(pose(obs)[0][2]))
            out = self.prefix[t:t+4].copy()
        else:
            point,local,frame = pose(obs)
            if t == self.cut:
                self._begin(point,t)
            out = self.cmd[-1][-1:].repeat(4,axis=0)
            out[:,16:] = 0.
            reading = self.gate.samples[-1]
            if self.lost is None and reading['state'] == 'lost':
                self.lost = t
            load = abs(reading['angle'] - self.start_load)
            self.missing = 0 if reading['aligned'] else self.missing + 1
            if self.lost is not None or load > .085 or self.missing >= 4:
                self.phase = 'blocked'
            normal = self.normal
            dist = float((point-self.start) @ normal)
            lag = float((frame @ (out[0,7:10]-local)) @ normal)
            moved = float((point-self.last) @ normal)
            self.last = point.copy()
            if self.phase == 'advance':
                # The measured hand stops while the target is ahead of it.
                self.still = self.still+1 if lag > self.rate and moved < self.rate/5 else 0
                if self.still >= 2 or (load > .012 and lag > self.rate):
                    self.touch = t
                    self.phase = 'hold'
                elif dist > .15 or t-self.cut >= 60*4:
                    self.phase = 'withdraw'
            if self.phase == 'hold' and t-self.touch >= 12*4:
                self.phase = 'withdraw'
            if self.phase == 'withdraw':
                if self.retreat is None:
                    self.retreat = t
                if dist <= .01:
                    self.phase = 'finished'
            if self.phase in ('advance','hold','withdraw'):
                # Cartesian feedback only. Clamp lateral and vertical tracking
                # errors, keep orientation fixed, and retract before stopping.
                extension = min(self.limit, lag + self.rate/2, .16-dist)
                if self.phase == 'hold':
                    extension = min(self.limit, max(self.rate/2, lag))
                elif self.phase == 'withdraw':
                    extension = -min(self.limit, max(0.,dist))
                change = normal * extension
                change[2] = np.clip(self.start[2]-point[2],-self.rate,self.rate)
                desired = local + frame.T @ change
                # Do not push during unconfirmed contact or image dropout.
                if reading['aligned'] and load < .085 and np.isfinite(desired).all():
                    out[:,7:10] += np.clip(desired - out[0,7:10],-self.rate,self.rate)
            self.log.append([t,self.phase,dist,lag,moved,load,self.missing,point.tolist()])
        assert out.shape == (4,20) and np.isfinite(out).all()
        if t >= self.gate.close:
            assert (out[:,15]<0).all()
        self.cmd.append(out.copy())
        return out


def check(tag):
    folder,row,s,prefix,first = select(tag)
    with np.load(folder/'robot.npz') as z:
        p,r,q,g = [z[k] for k in ('p','r','q','g')]
    video = cv2.VideoCapture(str(next(folder.rglob('right_hand_camera_rgb.mp4'))))
    assert abs(video.get(5)-50)<.01
    close = s['next_grip']
    video.set(1,close-4)
    policies = [Wall(prefix,first,close,k) for k in (0,1)]
    for t in range(0,len(prefix)+8,4):
        j = t//4
        obs = dict(eef_pos=p[j],eef_quat=r[j],joint_pos=q[j],gripper_pos=g[j])
        if t >= close-4:
            ok,image = video.read()
            assert ok
            obs[CAMS[2]] = image[:,:,::-1].copy()
            for _ in range(3):
                video.grab()
        for w in policies:
            out = w.predict(obs)
            if t < len(prefix):
                assert np.array_equal(out,prefix[t:t+4])
            else:
                assert w.armed and (out[:,16:]==0).all()
                assert np.max(np.abs(out[:,7:10]-w.cmd[-2][-1,7:10])) <= w.rate+1e-6
    video.release()
    print('Verified public transfer',tag,row['scene'],len(prefix),sha256(prefix.tobytes()).hexdigest())


def run_trial(tag,index):
    from wipe_trial import Record, run, pending, atomic, W
    if not pending() or any((p/'STOP').exists() for p in (ROOT,ROOT.parent,W)):
        raise RuntimeError('Stopped or outside experiment window')
    folder,row,s,prefix,first = select(tag)
    dst = ROOT / os.environ['SLURM_ARRAY_JOB_ID'] / str(index)
    dst.mkdir(parents=True,exist_ok=False)
    w = Wall(prefix,first,s['next_grip'],index)
    policy = Record(w)
    limit = len(prefix)+420
    result = run(policy,dst/'run',4,limit,rate=50,local_scene_seed=row['scene'])
    policy.save(dst/'robot.npz',4)
    issued = np.concatenate(w.cmd)[:result['steps']]
    np.savez(dst/'trace.npz',cmd=issued)
    atomic(dst/'feedback.json',json.dumps(w.log,indent=2))
    atomic(dst/'wrist-evidence.json',json.dumps(w.gate.samples,indent=2))
    # Simulator events are solely for offline verification.
    events = [json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    attended = np.array([e['values'] for e in events if e['type']=='action'])
    assert attended.shape==issued.shape and np.allclose(attended,issued,rtol=1e-5,atol=1e-5)
    assert np.array_equal(issued[:w.cut],prefix)
    hits = {e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    valid = bool(w.armed and ordered(s,hits,row['cut']) and row['cut']/50+.5 <= hits.get('4b_wipe_floor',-1)<w.cut/50)
    credited = [k for k,t in hits.items() if valid and k.startswith('4b_wipe_wall')
                and t >= w.cut/50+.50 and (w.lost is None or t<w.lost/50)]
    retained = bool(valid and w.lost is None and result['steps']==limit and w.gate.retained())
    summary = dict(assisted=True,source=str(folder),trial=index,scene=row['scene'],cut=w.cut,limit=limit,
                   steps=result['steps'],prefix_sha256=sha256(prefix.tobytes()).hexdigest(),
                   armed=w.armed,valid=valid,face=w.face,tracking_limit=w.limit,phase=w.phase,
                   contact_proxy=w.touch,retreat=w.retreat,lost=w.lost,scores=hits,credited=credited,
                   retained_candidate=retained,wall_with_retention=retained and w.face in credited)
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    if len(sys.argv) == 3 and sys.argv[1] == '--check':
        check(sys.argv[2])
    elif len(sys.argv) == 2:
        run_trial(sys.argv[1],int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Specify a verified floor source or --check TAG')
