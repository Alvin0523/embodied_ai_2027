"""Offline checks of matched pairs on recorded observations and controlled faults."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import torch

from evening_wipe import fixture,plan
from evening_wipe_entry import Entry
from geometry import encode,fk
from frontier_wipe import read


def check():
    torch.set_num_threads(1)
    cap=torch.load('out/wipe/models/0.pt',map_location='cpu',weights_only=True)['cap']
    last=None
    for spec in plan():
        folder,s,prior,prefix=fixture(spec)
        if spec['mode']=='inset':
            assert np.array_equal(prefix,last)
        last=prefix
        cut=len(prefix)
        anchor=Entry(spec['mode'])
        z=np.load(folder/'robot.npz')
        def obs(j):
            return {k:z[name][j] for k,name in zip(('joint_pos','eef_pos','eef_quat','gripper_pos'),('q','p','r','g'))}
        closed=prefix[:,15]<0
        changes=np.flatnonzero(np.diff(np.r_[False,closed]))
        assert len(changes)==3 and changes[-1]==s['next_grip']
        for t in changes:
            anchor.observe(obs(t//4),prefix[t:t+4])
        assert anchor.grips==2
        sample=next(r for r in read(folder/'wrist-evidence.json') if r['tick']==cut)
        assert sample['state']=='held'
        anchor.gate=SimpleNamespace(samples=[sample])
        ob=obs(cut//4)
        ref=encode(torch.tensor(prefix[-1:]),None,'absolute6')[:,:18]
        def call(a):
            y=ref.clone()
            vel=torch.ones(1,3)
            a.correct(ob,ref,cap,y,vel)
            assert (vel==0).all() and torch.isfinite(y).all()
            return y
        y=call(anchor)
        assert anchor.halt is None and anchor.allowed is None
        assert (y[:,3:6]-ref[:,3:6]).abs().max()<=anchor.rate+1.e-6
        print(spec,cut,'public gap and tilt',anchor.tracking[-1][1:4])
        blocked=deepcopy(anchor)
        blocked.gate.samples[-1]['fresh']=False
        for i in range(4):
            assert torch.equal(call(blocked)[:,3:6],ref[:,3:6])
        assert blocked.halt and blocked.allowed is None
        centered=deepcopy(anchor)
        centered.first=centered.pose(ob)[0]
        centered.pivot.axis=fk(torch.tensor(ob['joint_pos'])[None])[0,0,1,:3,0].numpy()
        for i in range(3):
            centered.gate.samples[-1]['tick']+=4
            call(centered)
            assert bool(centered.allowed)==(i==2)
        z.close()


if __name__=='__main__':
    check()
