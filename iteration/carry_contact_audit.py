"""Count commands. This cannot infer forces or physical contact."""
from grip_validation import *
from progress_watch import O,atomic
import json,torch
def audit():
 d=torch.load('out/landing/combined.pt',weights_only=True,map_location='cpu',mmap=True)
 record={}
 for dev,name in [(False,'train'),(True,'validation')]:
    m=(d['dev']==dev)
    e=d['episode'][m]
    c=(d['target'][m,:,21]<0).any(1)
    record[name]=dict(episodes=len(e.unique()),any_left_close_in_opening_windows=len(e[c].unique()),during_lift_proxy=len(e[c&(d['up'][m]>0)].unique()))
 record['trials']=[]
 for s,k in [('guardedL01',1),('guardedL01',4),('guardedL03',5)]:
    r=done(s)[k];p=folder(r);z=np.load(p/'robot.npz');a=np.load(p/'trace.npz')['cmd'];t=round(r['scores']['1b_lid_stable_open']*50)
    record['trials'].append(dict(seed=r['scene_seed'],stable_tick=t,left_close_before_stable=int((a[:t,14]<0).sum()),max_left_joint_rad=float(z['g'][:t//4,0].max()),right_close_before_stable=int((a[:t,15]<0).sum()),lift_sec=r['scores']['2_part_lifted_1cm']))
 atomic(O/'GalBot-handle-check.json',json.dumps(record,indent=2))
 print(record)
if __name__=='__main__':audit()
