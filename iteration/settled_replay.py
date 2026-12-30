"""Replay saved live appearance scores with compressed camera patches. Analysis only."""
from settled_lid import SettledEvidence,BASE,np
from confirm_watch import read,O,atomic
import json
def audit():
    dst=[]
    guard=SettledEvidence()
    for s in ['guarded','guarded2','guarded3','guarded4','guarded5']:
        for f in sorted((BASE/s).glob('*/summary.json')):
            r=read(f)
            motion=np.load(BASE/'motion-cache'/(s+'-'+f.parent.name+'.npy'))
            g=np.load(f.parent/'guard.npy')
            assert len(motion)==len(g)+1  # includes the terminal image after the final action
            guard=SettledEvidence()
            new=[guard.check(float(row[1]),patch)[1] for row,patch in zip(g,motion)]
            t=new.index(True)*4 if any(new) else None
            stable=r['scores'].get('1b_lid_stable_open')
            early=t is not None and (stable is None or t/50<stable)
            entry=dict(stage=s,k=r['k'],stable_s=stable,old=r['permit'],proposed=t,early=early,was_early=r['premature'])
            if t!=r['permit'] or early:print(entry)
            dst.append(entry)
    atomic(O/'GalBot-lid-motion-replay.json',json.dumps(dst,indent=2))
    print(len(dst),'replays',sum(r['was_early'] for r in dst),'early before',sum(r['early'] for r in dst),'early after',sum(r['proposed'] is not None for r in dst),'admitted')
    assert len(dst)==40 and not any(r['early'] for r in dst)
if __name__=='__main__':audit()
