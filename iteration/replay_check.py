"""Diagnostic action replay only. Never a learned policy or competition entry."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from benchmark import run

class Demo:
    def __init__(self, ep):
        data=pd.read_parquet(Path('pilot/batch1_16/data/chunk-000')/f'file-{ep:03d}.parquet')
        self.actions=np.stack(data.action)
        self.states=np.stack(data['observation.state'])
        self.i=0
        self.log=[]

    def predict(self,obs):
        i=self.i
        state=np.asarray(obs['joint_pos']).reshape(77)
        self.log.append((i,float(np.mean(abs(state-self.states[i]))),*np.asarray(obs['eef_pos']).reshape(6),*np.asarray(obs['gripper_pos']).reshape(2)))
        self.i+=1
        return self.actions[i:i+1]

if __name__=='__main__':
    ep=int(sys.argv[1])
    dest=Path(sys.argv[2]).resolve()
    demo=Demo(ep)
    try:
        run(demo,dest,1,2250,rate=int(sys.argv[3]) if len(sys.argv)>3 else 30)
    finally:
        if demo.log:
            np.savetxt(dest/'state.csv',demo.log,delimiter=',',header='frame,joint_mae,lx,ly,lz,rx,ry,rz,lg,rg')
            print('Recorded diagnostic replay',ep,'frames',len(demo.log))
