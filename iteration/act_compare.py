from collections import deque
import os,json
from pathlib import Path
import numpy as np
from temporal_blend import blend
from benchmark import run
from policy import Policy
from eval_galbot import ck
root=Path(os.environ['LID_ROOT'])
i=int(os.environ['SLURM_ARRAY_TASK_ID'])
dest=root/('blend-'+os.environ['SLURM_ARRAY_JOB_ID'])/str(i)
dest.mkdir(parents=True)
class Agent(Policy):
    def predict(self,obs):
        a=super().predict(obs)
        self.history.append(a)
        b=blend(self.history,self.stride,self.decay)
        self.trace.append(np.stack((a[:self.stride],b[:self.stride])))
        return b
    def trial(self,folder,stride,decay,n):
        self.stride,self.decay=stride,decay
        self.history=deque(maxlen=16//stride)
        self.trace=[]
        result=run(self,folder,stride,n,rate=50)
        np.save(folder/'raw-vs-executed.npy',np.stack(self.trace))
        return result
if __name__=="__main__":
    for name,source,stride in [('opening',root/'contact-2',4),('parts',root/'after-77585/parts/v4',8)]:
        assert json.loads((source/'fit.json').read_text())['checkpoint']==ck
        agent=Agent(source/'decoder.pt','cuda')
        cases=[('baseline',None),('uniform',0.),('recent',.7),('older',-.3)]
        for tag,decay in cases[i%4:]+cases[:i%4]:
            agent.trial(dest/f'{name}-{tag}',stride,decay,1500 if name=='opening' else 3000)
        del agent
