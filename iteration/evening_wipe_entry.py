"""Pre-descent alignment over the chamber using only public measured poses."""
import json
from pathlib import Path
import numpy as np
import torch

from wipe_anchor import Anchor
from wipe_tilt import Pivot
from geometry import fk


class Entry(Anchor):
    def __init__(self,mode):
        cfg=json.loads(Path('out/wipe/w12.json').read_text())[0]
        super().__init__(cfg['anchor'],cfg['seed'],clearance=cfg['clearance'],zone=cfg['zone'])
        self.pivot=Pivot(cfg['zone'])
        self.local_low=self.dwell=self.unload_enabled=True
        self.min_samples=cfg['min_samples']
        assert mode in ('align','inset')
        self.inset=mode=='inset'
        self.allowed=self.halt=self.reason=None
        self.good=self.misses=self.stall=0
        self.tracking=[]

    def observe(self,obs,out):
        first=self.first is None
        super().observe(obs,out)
        if self.inset and first and self.first is not None:
            # Clamp only the near/front offset relative to the first interior
            # grasp. The reference 6361 transfer entered at about 9 cm.
            interior=self.pose(obs)[0]
            self.first[1]=max(self.first[1],interior[1]-.09)

    def stop(self,t,reason):
        if self.halt is None:
            self.halt,self.reason=t,reason

    def correct(self,obs,ref,cap,y,vel):
        sample=self.gate.samples[-1]
        t=sample['tick']
        super().correct(obs,ref,cap,y,vel)
        vel.zero_()
        row=self.log[-1]
        d=np.asarray(row[1:3],float)
        radius,tip_z=float(row[3]),float(row[4])
        hand=fk(torch.tensor(obs['joint_pos'])[None])[0,0,1].numpy()
        axis=hand[:3,0]
        tilt=float(np.arccos(np.clip(axis@self.pivot.axis,-1,1)))
        prior=ref[0,3:6].numpy()
        lag=hand[:3,3]-prior
        zlag=float(lag[2])
        load=abs(sample['angle']-self.start_load)
        visible=bool(sample['aligned'] and sample['fresh'] and .85<sample['angle']<1.665)
        self.misses=0 if visible else self.misses+1
        if self.misses>=4 or load>.085:
            self.stop(t,'lost alignment or load')
        if np.linalg.norm(lag)>.125 or not np.isfinite(hand).all():
            self.stop(t,'tracking')
        # Advance from above only after three consecutive consistent readings.
        if self.allowed is None:
            eligible=(visible and sample['state']=='held' and
                      radius<.032 and tilt<.22 and tip_z>self.high-.075)
            self.good=self.good+1 if eligible else 0
            if self.good>=3 and self.halt is None:
                self.allowed=t
                print('Measured clearance',t,radius,tilt,tip_z,flush=True)
            elif len(self.log)>=140:
                self.stop(t,'alignment timeout')
        elif not hasattr(self,'seat') and tip_z>self.low+.18:
            # A large tracking error well above the floor is a rim obstruction.
            self.stall=self.stall+1 if zlag>2.55*self.rate and radius>.042 else 0
            if self.stall>=3:
                self.stop(t,'rim lag')
        if self.halt is not None or not visible:
            y[:,3:6]=ref[:,3:6]
            y[:,12:18]=ref[:,12:18]
            self.orientation=ref[0,12:18].clone()
        elif self.allowed is None or (radius>.045 and tip_z>self.low+.18 and not hasattr(self,'seat')):
            # Use W12's pivot with explicit compensation at the tip, so a
            # change in angle cannot pull the pad below the edge prematurely.
            target=y[0,12:18].numpy().reshape(2,3)
            target_axis=np.r_[target[:,0],np.cross(*target)[0]]
            r0=ref[0,12:18].numpy().reshape(2,3)
            old_axis=np.r_[r0[:,0],np.cross(*r0)[0]]
            dz=self.high-.035-tip_z if self.allowed is None else 0.
            step=np.clip(np.r_[.14*d,.16*dz],-.75*self.rate,.75*self.rate)
            change=step+.21*(target_axis-old_axis)
            # Do not integrate unlimited commands against a stalled arm.
            desired=prior+np.clip(change,-self.rate,self.rate)
            bound=np.array([.070,.070,.035])
            desired=np.clip(desired,hand[:3,3]-bound,hand[:3,3]+bound)
            delta=np.clip(desired-prior,-self.rate,self.rate)
            y[:,3:6]=ref[:,3:6]+torch.as_tensor(delta,dtype=y.dtype)
        self.tracking.append([t,radius,tilt,tip_z,zlag,float(load),visible,self.allowed,self.halt])
