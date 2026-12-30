"""Compare both fitted lid controllers on identical dev examples. No test set."""
from phase_open_fit import I,P,Inside,subsets,torch,json
from progress_watch import O,atomic
import numpy as np
@torch.inference_mode()
def compare():
    data=torch.load(I/'cache.pt',weights_only=True)
    mask,cue=subsets(data)
    test=mask & data['dev']
    keep=test.nonzero().flatten()
    eps=data['episode'][keep]
    sel=data['phase'][keep]==1
    assert int(eps.unique().numel())==49
    result={};errors=[]
    for name in ('opening','short'):
        if name=='short':
            for eid in eps.unique().tolist():
                b=torch.load(P/'encoded'/f'{eid:03d}.pt',weights_only=True)
                assert (test[b['j']]).all()
                data['vis'][b['j']]=b['vis']
        z=torch.load(P/(name+'.pt'),weights_only=True)
        model=Inside();model.load_state_dict(z['net']);model.eval()
        x=torch.cat([data[k][keep] for k in ('vis','arm','body')],1)
        p,g,c=model(((x-z['mx'])/z['sx']).clamp(-5,5))
        delta=(p[:,0,:6]*z['sy'][:6]+z['my'][:6]-data['target'][keep,:4,:6].mean(1))
        err=delta.view(-1,2,3).norm(dim=-1)*1000
        left,right=err[sel].mean(0).tolist()
        assert abs(left/1000-z['info']['dev_lift_left_m'])<.0001
        errors.append(np.array([float(err[sel&(eps==e)].mean()) for e in eps[sel].unique()]))
        result[name]=dict(left_wrist_mm=left,right_wrist_mm=right,transition_error=float(((c[:,0]>0)!=cue[keep].bool()).float().mean()),mean_mm_equal_episode=float(errors[-1].mean()))
    diff=errors[1]-errors[0]
    report=dict(dev_episodes=49,examples=len(keep),near_lift=int(sel.sum()),near_lift_episodes=len(diff),short_better_episodes=int(sum(diff<0)),mean_change_mm=float(diff.mean()),metrics=result,scope='Teacher-forced wrist command error on development windows during estimated lid lift. These recordings contributed to checkpoint selection. Simulator performance is evaluated separately.')
    atomic(O/'GalBot-prompt-dev.json',json.dumps(report,indent=2));print(report)
if __name__=='__main__':compare()
