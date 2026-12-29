"""Same assisted starts as the replacement probe, with braking hysteresis.

Only pre-close approach commands are changed. The unchanged parent computes
the three-vote close gate, hold, lift and independent post-run evidence.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import frontier_replace as original
from frontier_replace import WORK, Z, LIFT

OUT=Path('out/recheck/frontier-retry')
ENTER=.026
LEAVE=.038
CENTER=.010
RAISED=Z+min(.18,LIFT*.3)


class Dock:
    def __init__(self):
        self.parked=False
        self.blocked=0

    def step(self,s):
        residual=np.asarray(s['tray'][:2])-WORK
        radius=float(np.linalg.norm(residual))
        aligned=s['xy']<=.048 and s['angle']<=.25
        if self.parked:
            # If the hand arrives outside the *original* allowed workspace,
            # require a deliberate new approach. Never relax the close gate.
            blocked=radius>ENTER and abs(s['z_error'])<.020
            self.blocked=self.blocked+1 if blocked else 0
            if radius>LEAVE or self.blocked>=6 or s['xy']>.065 or s['angle']>.35:
                self.parked=False
        elif radius<=ENTER and aligned:
            self.parked=True
            self.blocked=0
        if self.parked:
            return 'descend' if aligned else 'hold'
        if Z+s['z_error']>RAISED-.05 and CENTER<radius<=ENTER:
            return 'center'
        return s['phase']


class Retry(original.Probe):
    def __init__(self,prefix):
        super().__init__(prefix)
        self.dock=Dock()

    def live(self,obs):
        out=super().live(obs)
        if self.goal is None or self.failed or self.close is not None:
            return out
        s=self.log[-1]
        phase=self.dock.step(s)
        s['base_error_m']=float(np.linalg.norm(np.asarray(s['tray'][:2])-WORK))
        s['parked']=self.dock.parked
        if phase=='center':
            # While the wrist is still high and aligning, leave extra space
            # inside the nominal workspace for small drift after braking.
            residual=np.asarray(s['tray'][:2])-WORK
            vx,vy=np.clip(self.drive*residual,-.035,.035)
            out[16:]=[vx-vy,vx+vy,vx+vy,vx-vy]
            s['velocity']=[vx,vy]
        elif self.dock.parked:
            # Keep the base stationary and use the public measured wrist height.
            # Stop downward motion on lateral error or excessive tracking lag.
            s['velocity']=[0.,0.]
            out[16:]=0.
            prev=self.cmd[-1][-1,9]
            error=s['z_error']
            step=np.clip(-self.gain[2]*error,-self.limit[2],self.limit[2])
            if phase=='hold':
                step=0.
            elif step<0:
                step=max(step,min(0.,Z+error-prev-.025))
            out[9]=prev+step
        s['phase']=phase
        return out


def check(path):
    # Replay gate decisions on the saved public trace only. Future motion
    # after the first change cannot be predicted from these observations.
    rows=json.loads(path.read_text())
    dock=Dock()
    phases=[dock.step(s) for s in rows if s['phase'] in ('align','clear','descend')]
    def starts(seq):
        return sum(a=='descend' and (i==0 or seq[i-1]!='descend') for i,a in enumerate(seq))
    old=starts([s['phase'] for s in rows])
    new=starts(phases)
    print('Observed descent starts vs replayed decisions',path,old,new)
    if path.parent.name=='0':
        assert old>1 and new==1
    test=Dock()
    def sample(mm,z=.05):
        return dict(tray=(WORK+[0.,mm/1000]).tolist(),xy=.012,angle=.1,z_error=z,phase='clear')
    assert test.step(sample(25))=='descend'
    assert test.step(sample(27))=='descend'
    assert test.step(sample(39))!='descend'
    assert test.step(sample(27))!='descend'
    assert test.step(sample(24))=='descend'
    for _ in range(6):
        test.step(sample(27,.015))
    assert not test.parked


if __name__=='__main__':
    # Process-local binding reuses the exact original runner and prefix audit.
    original.Probe=Retry
    original.OUT=OUT
    if '--check' in sys.argv:
        for index in range(len(original.CASES)):
            original.preflight(index)
        for path in sorted(Path('out/recheck/frontier-replace/93144').glob('*/control.json')):
            check(path)
    else:
        original.run(int(os.environ['SLURM_ARRAY_TASK_ID']))

