import os,json
from pathlib import Path
import numpy as np
from benchmark import run
from policy import Policy
from eval_galbot import ck
root=Path(os.environ['LID_ROOT'])/'contact-2'
i=int(os.environ['SLURM_ARRAY_TASK_ID'])
dest=root/('repeats-'+os.environ['SLURM_ARRAY_JOB_ID'])/str(i)
dest.mkdir(parents=True)
weights=root/'decoder.pt'
assert json.loads((root/'fit.json').read_text())['checkpoint']==ck
class LoggedPolicy(Policy):
    def predict(self,obs):
        a=super().predict(obs)
        trace.append(np.r_[np.asarray(obs['gripper_pos']).flatten(),a[0]])
        return a
policy=LoggedPolicy(weights,'cuda')
for prefix in (8,4,16):
    trace=[]
    path=dest/f'prefix-{prefix}'
    try:
        run(policy,path,prefix,1500,rate=50)
    finally:
        np.save(dest/f'grip-and-first-command-{prefix}.npy',np.asarray(trace))
