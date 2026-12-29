"""Pass-through logger for the public robot observations, never an input to control."""
import numpy as np
class Record:
    def __init__(self,policy):
        self.policy=policy
        self.rows=[]
    def predict(self,obs):
        self.rows.append(tuple(obs[k].copy() for k in ('joint_pos','eef_pos','eef_quat','gripper_pos','actions')))
        return self.policy.predict(obs)
    def save(self,path,stride):
        q,p,r,g,a=map(np.stack,zip(*self.rows))
        np.savez(path,q=q,p=p,r=r,g=g,prev=a,stride=stride)
