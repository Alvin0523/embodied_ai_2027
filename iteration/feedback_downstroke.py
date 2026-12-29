"""Short vertical contact adjustment derived from matched training wipes.

Uses only the live wrist, measured jaw state, retained-grip history, estimated
wall centre and previous command. The native pressure controller decides all
normal movement, contact timing, side selection, withdrawal and emergency stops.
"""
import numpy as np
import json,hashlib
from pathlib import Path
FILE=Path('out/recheck/field/contact-down-train-v1.json')
PIN='06fc84c84ae273a89877f99f592424a05269562ae5858cd7d130626d1d0f188a'

def prior():
    raw=FILE.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PIN
    a=json.loads(raw)
    assert a['split']=='train' and a['ticks']==24 and a['episodes']==18
    assert 0.<a['down_m']<=.004
    return float(a['down_m'])

def early_step(age,prior_m,used,actual,offset,depth,dz,load,lag,lift,reserve,dz_step):
    nums=[prior_m,used,actual,offset,depth,dz,load,lag,lift,reserve,dz_step]
    if not np.isfinite(nums).all():return None
    if not (4<=age<=24 and -.20<=offset<=-.08 and .238<depth<.296 and
            abs(dz)<.014 and .0015<lag<.0065 and abs(load)<.0035 and
            .003<lift<.023 and reserve>.003 and abs(dz_step)<.0016):return None
    if actual>prior_m+.0005 or actual<-.003 or not 0<=used<=prior_m+1.e-8:return None
    target=min(prior_m,float(age)*prior_m/16.)
    # Stop lowering a request as soon as the measured stroke or the command
    # budget has been delivered. Never chase the sponge below the guard.
    return max(0.,min(.00095,target-used,target-actual,lift-.003))

class Downstroke:
    after_reentry=False
    def advance(self,t,p,local,target,sample):
        before=self.phase
        last=self.last.copy()
        row=super().advance(t,p,local,target,sample)
        if not self.faces or self.faces[-1]['face']!='y_pos':return row
        f=self.faces[-1]
        if self.phase!='contact' or f.get('contact')is None or self.halt is not None:return row
        if self.after_reentry and not f.get('prior_press'):return row
        age=t-f['contact']
        if age==0:
            # Rejecting a moving hold does not grant a new stroke budget.
            # Count every delivered trim since the first tentative hold in
            # this approach. A new pass after full withdrawal is independent.
            continuing=(getattr(self,'motion_check',False) and f.get('free_ticks',0)>0
                        and not f.get('prior_press') and 'vertical' in f)
            if continuing:
                f['vertical'].setdefault('resumed',[]).append(t)
            else:
                self.pre_tip=float(p[2])
                self.stroke_used=0.
                f['vertical']=dict(want=self.stroke_prior,first=t,rows=[])
            return row
        if before!='contact' or 'vertical'not in f or age>28:return row
        rec=f['vertical']
        actual=self.pre_tip-float(p[2])
        rec.update(measured_down=actual,last=t)
        if age>24 or self.missing or not sample['fresh'] or not sample['aligned'] or sample['state']!='held' or not self.gate.retained():return row
        if f.get('load_transition')is not None or self.obs_joint is None:return row
        edge=min(.299-self.obs_joint,self.obs_joint+2.917)
        lag=self.frame@(target-local)
        depth=float((p[:2]-self.origin[:2])@self.normal)
        step=early_step(age,self.stroke_prior,self.stroke_used,actual,p[0]-self.origin[0],depth,
                    self.height-p[2],sample['angle']-self.side_load,lag[:2]@self.normal,lag[2],edge,p[2]-last[2])
        if step is None or (step==0. and self.stroke_used==0.):return row
        # Only trim upward compensation. Never override a pressure retreat
        # or a stronger downward command already emitted by the controller.
        move=self.frame@(row-target)
        if move[2]<0.:return row
        new=row+self.frame.T@np.r_[0.,0.,-step-move[2]]
        if not np.isfinite(new).all()or np.max(np.abs(new-target))>self.rate+1.e-8:return row
        self.stroke_used+=step
        rec['rows'].append(dict(t=t,age=age,trim=float(step),delivered=float(self.stroke_used),
            measured=actual,prior_move=float(move[2]),support=float(lag[2])))
        return new

def bind(wipe,*,retry_only=False):
    if getattr(wipe,'down_bound',False):return
    assert wipe.sides is None
    base=wipe.side_factory
    assert base.confirm_plateau
    class Matched(Downstroke,base):
        stroke_prior=prior()
        after_reentry=retry_only
    wipe.side_factory=Matched
    wipe.down_bound=True
