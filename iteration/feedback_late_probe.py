"""Training-only connection of wipe, return and replacement skills.

The continuation receives fresh sensors and the grip memory produced by the
same observations. The 'after' diagnostic stops the wipe sequence after the
near wall to isolate downstream faults. Neither branch is a reset score.
"""
import numpy as np
from hybrid_later import Later

class Branch:
    def __init__(self):
        self.later=Later()
        self.failure=None
        self.started=False
        self.confirmed=False

    def observe(self,obs,chunk):
        self.later.observe(obs,chunk,first=self.later.first is None and chunk[0,15]<0)

    def stop(self,t,why):
        self.failure=dict(tick=t,reason=why)
        a=np.repeat(self.cmd[-1][-1:],4,axis=0)
        a[:,16:]=0.
        self.cmd.append(a.copy())
        self.history.append(self.history[-1])
        return a

    def subsequent(self,model,obs):
        if not self.started:
            self.wipe=model
            self.anchor,self.gate,self.cmd,self.history=model.anchor,model.gate,model.cmd,model.history
            self.confirmed=bool(self.later.memory.packed is not None and self.anchor.first is not None
                      and self.anchor.grips==2 and self.later.first is not None and self.gate.retained())
            self.started=True
        t=4*len(self.cmd)
        if not self.confirmed:return self.stop(t,'no observed original grip or tray memory')
        return self.later.predict(self,obs,t)

    def released(self):
        a=self.later.after
        return a is not None and a.release is not None

    def report(self):
        return dict(self.later.report(),started=self.started,failure=self.failure,confirmed=self.confirmed)
