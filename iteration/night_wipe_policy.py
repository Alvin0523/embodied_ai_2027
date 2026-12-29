"""Progressive lowering above a measured interior location, then one side contact.

The same upright orientation command is retained. The measured arm can tilt at
height, so the controller tracks the measured tip as the arm comes back into
reach. Motion stops if pad alignment or finger load is lost.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from frontier_wipe import GripGate
from frontier_wipe_wall import pose


class Lower:
    def __init__(self,prefix,first,close,mode):
        assert mode in ('direct','inward')
        self.mode=mode
        self.prefix=prefix
        self.cut=len(prefix)
        self.first=first
        self.gate=GripGate(close)
        self.cmd=[]
        self.log=[]
        self.attitude=[]
        self.phase='replay'
        self.armed=False
        self.lost=self.halt=self.reason=None
        self.down=self.touch=self.lift=self.clear=self.wall=self.wall_touch=None
        self.missing=self.still=self.good=0
        with np.load('out/recheck/floor.npz') as z:
            self.offset=z['right'][:2]
            self.floor_local=float(z['right'][2])
            self.rate=float(z['rate'])
        assert .005<self.rate<.01

    def stop(self,t,reason):
        if self.halt is None:
            self.halt,self.reason=t,reason
        self.phase='stopped'

    def begin(self,t,p,local,frame,obs):
        self.last=p.copy()
        self.initial=p.copy()
        self.goal=self.origin[:2]+self.basis[:2,:2]@self.offset
        self.goal[1]=max(self.goal[1],self.origin[1]-.09)
        self.column=self.goal.copy()
        delta=self.goal-self.origin[:2]
        radius=np.linalg.norm(delta)
        if self.mode=='inward':
            self.column-=delta*min(.28,.055/max(.01,radius))
        self.floor=self.floor_local+float(obs['eef_pos'][1,2]-local[2])
        self.load=self.gate.samples[-1]['angle']
        self.armed=bool(self.gate.retained() and .10<radius<.34
                        and np.linalg.norm(p[:2]-self.goal)<.04
                        and .30<p[2]-self.floor<.55 and abs(frame[2,2]-1)<.02)
        self.phase='center'
        if not self.armed:
            self.stop(t,'handoff')
        print('Entry',self.armed,self.mode,p[:2]-self.goal,p[2]-self.floor,flush=True)

    def advance(self,t,p,local,frame,target,sample):
        # All distances are observed, relative to this particular grasp.
        lag=frame@(local-target)
        moved=p-self.last
        self.last=p.copy()
        delta=self.column-p[:2]
        radius=float(np.linalg.norm(delta))
        load=abs(sample['angle']-self.load)
        fresh=bool(sample['fresh'] and sample['aligned'] and .85<sample['angle']<1.665)
        self.missing=0 if fresh else self.missing+1
        if sample['state']=='lost' and self.lost is None:
            self.lost=t
        if self.missing>=4 or self.lost is not None or load>.085:
            self.stop(t,'grip')
        elif not np.isfinite(np.r_[p,local,frame.ravel(),load]).all() or np.linalg.norm(lag)>.125:
            self.stop(t,'tracking')
        if not fresh or self.halt is not None or self.phase=='finished':
            return target
        if self.phase=='center':
            self.good=self.good+1 if radius<.022 and sample['state']=='held' else 0
            if self.good>=2 or (self.mode=='direct' and radius<.035):
                self.phase='lower'
                self.down=t
                self.still=0
            elif t-self.cut>=208:
                self.stop(t,'centering timeout')
        change=np.zeros(3)
        rate=self.rate
        if self.phase in ('center','lower'):
            change[:2]=np.clip(.20*delta,-.8*rate,.8*rate)
            if self.phase=='center':
                change[2]=np.clip(.15*(self.initial[2]-p[2]),-rate,rate)
            else:
                # Tilt changes as the arm lowers. Respect measured clearance,
                # avoid integrating downward force if motion stops above floor.
                height=float(p[2]-self.floor)
                self.still=self.still+1 if lag[2]>.010 and moved[2]>-.0015 else 0
                if (self.still>=2 or (lag[2]>1.8*rate and load>.012)) and height<.115:
                    self.phase='seat'
                    self.touch=t
                    self.bottom=float(p[2])
                    self.seat=target.copy()
                    self.seat[2]+=max(0.,lag[2]-1.55*rate)
                elif self.still>=3 or (load>.040 and height>=.115):
                    self.phase='relieve'
                    self.relax=t
                    self.early=float(p[2])
                elif t-self.down>520 or height<-.025 or radius>.095:
                    self.stop(t,'lowering limit')
                elif radius<=.042:
                    # Keep lateral feedback active during descent and bound
                    # vertical tracking error to the same order as W12.
                    speed=rate if height<.18 else .74*rate
                    change[2]=-min(speed,max(0.,2.65*rate-lag[2]))
        if self.phase=='relieve':
            if p[2]>self.early+.060 or t-self.relax>=100:
                self.stop(t,'premature obstruction')
            else:
                change[:2]=0.
                change[2]=rate
        if self.phase=='seat':
            change=self.seat-target
            if t-self.touch>=getattr(self,'hold_limit',40):
                self.phase='lift'
                self.lift=t
        if self.phase=='lift':
            change[:2]=0.
            change[2]=np.clip(.24*(self.bottom+.105-p[2]),0.,rate)
            if p[2]-self.bottom>.080 and self.gate.retained():
                self.clear=t
                self.phase='settle'
            elif t-self.lift>156:
                self.stop(t,'no retained clearance')
        elif self.phase=='settle':
            if t-self.clear>=24 and self.gate.retained():
                self.phase='wall'
                self.wall=t
                self.depart=p.copy()
                self.still=0
                self.side_load=sample['angle']
        if self.phase in ('wall','dwell','exit'):
            # X+ was retained with the same face direction in prior 6361.
            dist=float(p[0]-self.depart[0])
            press=float(-lag[0])
            if self.phase=='wall':
                self.still=self.still+1 if press>rate and moved[0]<rate/5 else 0
                if self.still>=2 or (abs(sample['angle']-self.side_load)>.012 and press>rate):
                    self.wall_touch=t
                    self.phase='dwell'
                elif (dist>.18 or t-self.wall>280 or p[0]-self.origin[0]>.34):
                    self.phase='exit'
            if self.phase=='dwell' and t-self.wall_touch>=48:
                self.phase='exit'
            extra=min(2*rate,press+rate/2,.19-dist)
            if self.phase=='dwell':
                extra=min(2*rate,max(rate/2,press))
            if self.phase=='exit':
                extra=-min(2*rate,max(0.,dist))
                if dist<.012:
                    self.phase='finished'
                    return target
            world=np.array([extra,0.,np.clip(self.depart[2]-p[2],-rate,rate)])
            change=local+frame.T@world-target
        elif self.phase not in ('seat','lift','relieve'):
            change=frame.T@change
        if self.halt is not None:
            return target
        return target+np.clip(change,-rate,rate)

    def predict(self,obs):
        t=4*len(self.cmd)
        self.gate.observe(t,obs)
        if t==self.first:
            self.origin,_,self.basis=pose(obs)
        if t<self.cut:
            out=self.prefix[t:t+4].copy()
        else:
            p,local,frame=pose(obs)
            if t==self.cut:
                self.begin(t,p,local,frame,obs)
            out=np.tile(self.cmd[-1][-1],(4,1))
            out[:,16:]=0.
            sample=self.gate.samples[-1]
            target=out[0,7:10].copy()
            # Compare the actually achieved axis with the retained command.
            # This is a reach diagnostic. Progress depends on drift of the
            # measured tip and on grip evidence, never on exact tilt matching.
            measured=frame.T@(obs['eef_pos'][1]-p)/.21
            requested=Rotation.from_quat(out[0,10:14]).as_matrix()[:,0]
            self.attitude.append([t,float(np.arccos(np.clip(measured@requested,-1.,1.))),
                                  float(measured[2]),float(requested[2]),
                                  float(np.linalg.norm(p[:2]-self.column))])
            out[:,7:10]=self.advance(t,p,local,frame,target,sample)
            self.log.append([t,self.phase,p.tolist(),(local-target).tolist(),
                             sample['angle'],sample['aligned'],sample['state']])
        assert out.shape==(4,20) and np.isfinite(out).all()
        if t>=self.gate.close:
            assert (out[:,15]<0).all()
        self.cmd.append(out.copy())
        return out
