"""Reconstruct three-camera pickup requests using recorded, compressed images."""
from pathlib import Path
import numpy as np,cv2,torch,json,sys
from mv_pick import CAMS,MultiPickup
from aim_policy import Aimed,Focused
from intent_replace import Proposal
from unittest.mock import patch
from confirm_watch import read,atomic
def audit(path):
    r=read(path/'summary.json')
    assert r['permission'] is not None
    q=np.load(path/'robot.npz')
    z=np.load(path/'trace.npz')
    gate=z['guard']
    assert np.array_equal(gate[:,0],4*np.arange(len(gate)))
    enabled=np.where(gate[:,2]>0)[0]
    first=max(0,int(enabled[0])-2)
    last=int(enabled[-1])+1
    clips={k:cv2.VideoCapture(str(next(path.rglob(k+'.mp4')))) for k in CAMS}
    for v in clips.values():
        assert abs(v.get(cv2.CAP_PROP_FPS)-50)<.01
        v.set(cv2.CAP_PROP_POS_FRAMES,4*first)
    with patch('aim_policy.Aimed',lambda k:Aimed(k,device='cpu')):
        m=Focused(MultiPickup(False,device='cpu'),'veto')
    p=Proposal()
    results=[]
    for j in range(first,last):
        obs=dict(joint_pos=q['q'][j],actions=q['prev'][j])
        for k,v in clips.items():
            ok,bgr=v.read()
            assert ok
            obs[k]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            for _ in range(3):v.grab()
        if not gate[j,2]:
            m.observe(obs);continue
        out=m.predict(obs)
        goal=p(obs,'old')
        a=m.log[-1]
        results.append(dict(tick=j*4,asked=a[4],allowed=a[5],view=a[1],
                 near=a[2],old=goal['probabilities'][0],predicted_distance_mm=1000*float(np.linalg.norm(goal['delta_m'])),
                 command_diff_mm=float(1000*np.linalg.norm(out[0,7:10]-z['cmd'][j*4,7:10]))))
    for v in clips.values():v.release()
    row=dict(note='Offline reconstruction using compressed cameras. No command changes.',ticks=len(results),
            ask=sum(x['asked'] for x in results),pass_gate=sum(x['allowed'] for x in results),
            old_top=sum(x['old']>.5 for x in results),
            median_diff_mm=float(np.median([x['command_diff_mm'] for x in results])),
            min_mm=min(x['predicted_distance_mm'] for x in results),max_view=max(x['view'] for x in results))
    print(row,flush=True)
    atomic(path/'pick-audit.json',json.dumps(dict(summary=row,trace=results),indent=2))
if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(1)
    audit(Path(sys.argv[1]))
