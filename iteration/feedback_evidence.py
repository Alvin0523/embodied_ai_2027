"""Preserve corroborated camera evidence through a short withdrawal and validate from recorded releases."""
from pathlib import Path
from collections import deque,Counter
import json,numpy as np

class Pulse:
    def __init__(self):
        self.v=deque(maxlen=9)
        self.time=None
    def observe(self,t,scores,angle,valid,fresh,dz,rise,gap):
        consecutive=self.time is None or t==self.time+4
        self.time=t
        if not (valid and fresh and scores is not None and np.isfinite(scores).all() and angle<.45
                and np.isfinite([dz,rise,gap]).all() and 96<=t<=264 and gap<15.):
            self.v.clear()
            return False
        if not consecutive:self.v.clear()
        a=min(scores)
        self.v.append(bool(a>.75))
        # Same three views and margins as the instantaneous model approval.
        # Remember only while the tray stays in view and scores stay supported.
        if a<.50:
            self.v.clear()
            return False
        votes=0
        for value in self.v:
            votes=votes+1 if value else 0
            if votes>=4:break
        return bool(votes>=4 and dz>.018 and rise>0.)

def check(row):
    pulse=Pulse();votes=0;tick=None
    for e in row['trace']:
        on=pulse.observe(e['t'],e['belief'],e['angle'],e['valid'],e['fresh'],e['moved'],e['rise'] or 0.,e['disagreement'] if e['disagreement'] is not None else 999.)
        votes=votes+1 if (on or e['accepted']) and e['open']>=12 and e['delta']<6 else 0
        if votes==4:
            tick=row['release']+e['t'];break
    return ('hold' if tick is None else 'pass' if row['verified'] and row['pack']*50<=tick else 'unsafe'),tick
def main():
    rows=json.load(open('out/recheck/dock/seating/details-55.json'))
    print(Counter((r['verified'],r['new'],check(r)[0])for r in rows))
    for r in rows:
        a,t=check(r)
        if a!=r['new']:print(r['path'],r['new'],a,t)
if __name__=='__main__':main()
