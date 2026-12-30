"""Assisted pickup diagnostic only. No reference or scoring inputs to Robot."""
from ground_eval import *
CUT=428
class Fixture:
    def __init__(self,robot):
        self.actions=load(1)[1][:CUT]
        self.robot=robot
        self.i=0
    def predict(self,obs):
        if self.i<CUT:
            self.i+=4
            return self.actions[self.i-4:self.i]
        return self.robot.predict(obs)
kind=sys.argv[1]
seed=int(sys.argv[2])
torch.manual_seed(seed)
d=ROOT/'assisted'/f"{kind}-{seed}-{os.environ['SLURM_JOB_ID']}"
d.mkdir(parents=True)
m=Robot(kind,seed)
m.reset()
r=run(Fixture(m),d/'probe',4,2100,rate=50)
np.save(d/'trace.npy',np.stack(m.trace))
events=next(d.rglob('events.jsonl'))
hits={e['point']:e['sim_time_s'] for e in map(json.loads,events.open()) if e.get('type')=='score_point'}
t=CUT/50
stable=hits.get('1b_lid_stable_open',1e6)<=t
lift=hits.get('2_part_lifted_1cm',-1)
cmd=np.stack(m.trace)[:,-80:].reshape(-1,20)
result=dict(assisted=True,kind=kind,seed=seed,train_demo=1,cut=t,valid=stable and not 0<=lift<=t,
            hits=hits,attempted_close_ticks=int((cmd[:,15]<0).sum()),lift_after_switch=lift>t)
atomic(d/'assisted.json',result)
print(result)
