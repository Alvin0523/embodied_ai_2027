"""Development only. Join live opener through floor wiping without replay or a second backbone.
No scene ID, score, command recording or privileged state in the controller.
"""
from pathlib import Path
import json
import numpy as np
from frontier_wipe import GripGate, CAMS
from wipe_trial import Wipe, W, Net, projection, torch
from wipe_anchor import Anchor
from wipe_tilt import Pivot

def make_anchor(seed):
    spec=json.loads((W/'w12.json').read_text())[seed]
    assert spec['seed']==seed and spec['model']==0 and spec['ticks']==1320
    a=Anchor(spec['anchor'],seed,clearance=spec['clearance'],zone=spec['zone'])
    a.local_low=spec['local_low']
    a.pivot=Pivot(spec['zone'])
    a.dwell=spec['dwell']
    a.unload_enabled=spec['unload']
    a.min_samples=spec['min_samples']
    return a

class LiveWipe(Wipe):
    """Enter Wipe only at the instant of verified handoff. No prerecorded prefix."""
    def __init__(self,backbone,anchor,close,cmd,history):
        self.k=0
        self.close=close
        self.cut=len(cmd)*4
        self.cmd=cmd
        self.history=history
        assert len(history)==len(cmd) and self.cut>=self.close+124
        self.log=[]
        self.backbone=backbone
        self.proj=projection().cuda()
        self.models=[]
        self.failed=None
        self.armed=False
        self.miss=0
        self.boost=1.
        self.anchor=anchor
        for i in (0,1):
            z=torch.load(W/'models'/f'{i}.pt',weights_only=True,map_location='cpu')
            assert z['info']['mode']==0
            net=Net()
            net.load_state_dict(z['net'])
            self.models.append((net.cuda().eval(),z))

class Chain:
    def __init__(self,policy,seed=0):
        self.p=policy
        self.anchor=make_anchor(seed)
        self.cmd=[]
        self.history=[]
        self.early_anchor=None
        self.confirmed=False
        self.gate=None
        self.wipe=None
        self.prev=None
        self.block=None
        self.start=None
    def stop(self,t,why):
        if self.block is None:
            self.block=dict(tick=t,reason=why)
            print('Stop',self.block,flush=True)
        action=np.repeat(self.cmd[-1][-1:],4,axis=0)
        action[:,16:]=0.
        self.cmd.append(action)
        return action
    def predict(self,obs):
        t=len(self.cmd)*4
        p=self.p
        f=p.finish
        if self.block is not None:return self.stop(t,'paused')
        if self.gate is not None:
            self.gate.observe(t,obs)
            sample=self.gate.samples[-1]
            if sample['state']=='lost':return self.stop(t,'lost measured load')
            if self.wipe is None and t-f.close_tick>=124:
                if not (self.confirmed and f.allow_tick is not None and
                        p.release_tick<f.allow_tick<=f.close_tick and not f.seat.lost and
                        self.anchor.grips==2 and self.anchor.first is not None):
                    return self.stop(t,'missing prerequisite')
                if self.gate.retained():
                    self.start=t
                    self.wipe=LiveWipe(p.m,self.anchor,f.close_tick,self.cmd,self.history)
                    print('Live floor handoff',t,'from',f.close_tick,flush=True)
                elif t-f.close_tick>=156:
                    return self.stop(t,'no sustained raised grip')
        if self.wipe is not None:
            if t-self.start>=1320:return self.stop(t,'end of floor test')
            a=self.wipe.predict(obs)
            assert len(self.cmd)*4==t+4 and (a[:,15]<0).all()
            return a
        out=p.predict(obs)[:4].copy()
        assert out.shape==(4,20) and np.isfinite(out).all()
        self.history.append((float(obs['gripper_pos'][1]),float(obs['eef_pos'][1,2])))
        edge=bool(out[0,15]<0 and (not self.cmd or self.cmd[-1][-1,15]>=0))
        if edge and p.carry_tick is None:
            # The observed pose at the most recent old-part close is provisional.
            # Discard any failed attempt. Bind only after measured lift.
            self.anchor.first=None
            self.anchor.last=False
            self.anchor.grips=0
            self.early_anchor=t
            self.anchor.observe(obs,out)
        if p.carry_tick==t:
            self.confirmed=bool(p.grasp_tick==self.early_anchor and self.anchor.first is not None)
        if p.release_tick==t:
            assert out[0,15]>0
            self.anchor.observe(obs,out)
        if f.close_tick==t:
            assert edge and f.allow_tick is not None and p.release_tick<f.allow_tick<=t
            if not self.confirmed or f.seat.lost:return self.stop(t,'unverified carry or lost tray')
            self.anchor.observe(obs,out)
            self.gate=GripGate(t)
            self.gate.previous=self.prev
            self.gate.observe(t,obs)
        if p.release_tick is not None and f.close_tick is None:self.prev=obs[CAMS[2]].copy()
        self.cmd.append(out)
        return out
