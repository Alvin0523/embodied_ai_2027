"""Direct simulation from each matched start without expert prefixes."""
import json,os
from approach_confirm import build_policy,run
from heading_trace import Record
from frontier_chain import Chain,np
from confirm_watch import atomic,read
from packing_slots import alive
from intent_tip import Tip,DIR as ROOT
class ObservedTip(Tip):
    def __init__(self):
        super().__init__('tcp')
        self.history=[]
    def __call__(self,wrists,body,y,probability,count):
        out=super().__call__(wrists,body,y,probability,count)
        if out is not y:
            self.history.append(dict(t=count,delta=(out[0,:6]-y[0,:6]).tolist(),hold=False))
        return out
def trial(i):
    assert __debug__ and alive() and not any((p/'STOP').exists() for p in [ROOT,ROOT.parent])
    spec=read(ROOT/'plan.json')[i]
    folder=ROOT/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
    folder.mkdir(parents=True)
    policy,step=build_policy('guardedC68',0,[dict(spec['reference'])])
    mode=spec['mode']
    head=None
    if mode!='reference':
        assert mode=="tcp"
        head=ObservedTip()
        policy.spatial.tip=head
    agent=Chain(policy)
    wrapped=Record(agent)
    result=run(wrapped,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
    wrapped.save(folder/'robot.npz',4)
    history=head.history if head is not None else []
    atomic(folder/'decisions.json',json.dumps(history))
    path=next(folder.rglob('events.jsonl'))
    hits={}
    commands=np.concatenate(agent.cmd)[:result['steps']]
    idx=0
    for line in path.open():
        e=json.loads(line)
        if e['type']=='score_point':hits[e['point']]=e['sim_time_s']
        if e['type']=='action':
            assert np.allclose(commands[idx],e['values'],atol=1e-5,rtol=1e-5)
            idx+=1
    assert idx==result['steps'] and (idx==spec['steps'] or result['complete'])
    np.savez(folder/'trace.npz',cmd=commands,guard=np.asarray(policy.guard_log))
    closed=commands[:,15]<0
    first=int(np.argmax(closed)) if closed.any() else None
    permission=next((t for t,_,v in policy.guard_log if v),None)
    stable=hits.get('1b_lid_stable_open')
    unsafe=any(t is not None and (stable is None or t/50<stable) for t in [permission,first])
    lifted=hits.get('2_part_lifted_1cm')
    valid=bool(None not in (stable,permission,first,lifted) and stable<=permission/50<=first/50<lifted)
    row=dict(scene=spec['scene'],mode=mode,assisted=False,development=True,
        checkpoint_step=step,transfer=policy.transfer,permission=permission,first_close=first,
        premature=unsafe,stable=stable,verified_lift=valid,carry=policy.carry_tick,release=policy.release_tick,
        corrections=len(history),holds=sum(q['hold'] for q in history),events=hits,**result)
    atomic(folder/'summary.json',json.dumps(row,indent=2))
    print(row,flush=True)
if __name__=='__main__':trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
