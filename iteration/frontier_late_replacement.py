"""Validate late grip timing on demonstration clips from the existing dev split.

No action execution. Use only recorded current and past inputs for prediction.
Upcoming commands label whether the gripper should change during a block.
"""
import json
import torch

from frontier_late_cache import R, O, split_ids, read
from recheck_late import Late

torch.set_num_threads(1)


def evaluate(tag, request, prev, targets, episode, stage, wrist, actual):
    """Report closed/open changes separately from holding the current command."""
    d=dict(model=tag)
    for i, detail in ((0,'first4'),(1,'second4'),(3,'fourth4')):
        forecast=request[:,i]
        real=targets[:,i]
        stats={}
        for direction, closing in [('close',True),('release',False)]:
            allowed=prev!=closing
            required=allowed & (real==closing)
            extra=allowed & (real!=closing)
            action=forecast==closing
            stats[direction]=dict(targets=int(required.sum()),hits=int((required&action).sum()),
                                  target_episodes=len(episode[required].unique()),
                                  false_changes=int((extra&action).sum()),holds=int(extra.sum()),
                                  episodes_with_false_change=len(episode[extra&action].unique()))
        d[detail]=stats
    switched=targets!=prev[:,None]
    same=targets==prev[:,None]
    d['all_blocks']=dict(changed_labels=int(switched.sum()),
                         correct_changes=int(((request==targets)&switched).sum()),
                         holds=int(same.sum()),false_changes=int(((request!=targets)&same).sum()))
    if wrist is not None:
        errors=(wrist-actual).reshape(-1,4,2,3).norm(dim=-1)*1000
        d['mean_mm']={}
        for j,name in enumerate(['reach','carry','after_release']):
            mask=stage==j
            v=errors[mask]
            d['mean_mm'][name]=dict(n=len(v),first4=v[:,0].mean(0).tolist(),full=v.mean((0,1)).tolist())
    return d


@torch.inference_mode()
def main():
    O.mkdir(exist_ok=True)
    parts=[torch.load(R/'tail'/f'{i:02}.pt',map_location='cpu',weights_only=True) for i in range(12)]
    a={k:torch.cat([d[k][d['dev']] for d in parts]) for k in parts[0]}
    train=set(torch.cat([d['ep'][~d['dev']] for d in parts]).tolist())
    assert len(train)==686 and train.isdisjoint(split_ids()) and set(a['ep'].tolist())==set(split_ids())
    x=a['x']
    prev=(x[:,-1]<0)
    y=a['y'].reshape(-1,4,4,23).mean(2)
    right=(y[:,:,22]<0)
    results=[]
    def store(tag, request, wrist):
        r=evaluate(tag,request,prev,right,a['ep'],a['stage'],wrist,y[:,:,:6])
        results.append(r)
        print(tag, r['first4'], r['all_blocks'])
        return r

    logits=[]
    wrists=[]
    hold=x[:,None,402:408].expand(-1,4,-1)
    store('hold',prev[:,None].expand(-1,4),hold)
    for k in range(4):
        ck=torch.load(R/f'models/late-{k}.pt',map_location='cpu',weights_only=True)
        net=Late()
        net.load_state_dict(ck['net'])
        net.eval()
        u,_=net(((x-ck['mx'])/ck['sx']).clamp(-5,5))
        pose=(u[:,:,:21]*ck['sy']+ck['my'])[:,:,:6]
        if ck['info']['relative']:
            pose+=hold
        logits.append(u[:,:,22])
        wrists.append(pose)
        out=store(f'late-{k}',u[:,:,22]>0,pose)
        ref=read(R/f'results/late-{k}.json')
        for key,r in out['mean_mm'].items():
            assert max(abs(i-j) for i,j in zip(r['full'],ref['metrics'][key.replace('after_release','postrelease')]['wrist_mm']))<.01
        assert out['all_blocks']['changed_labels']==ref['toggles']
        assert abs(out['all_blocks']['correct_changes']/ref['toggles']-ref['toggle_recall'])<1e-5

    for label, ids in [('relative',(2,3)),('all',(0,1,2,3))]:
        conf=torch.stack([logits[i] for i in ids])
        pose=torch.stack([wrists[i] for i in ids]).mean(0)
        # A changed command is sent only when all specified checkpoints agree.
        votes=conf>0
        changed=(votes!=prev[:,None]).all(0)
        store(f'{label}-unanimous',prev[:,None]^changed,pose)

    # Expose duplicated future actions in the sampled windows.
    steps=a['idx'][:,None]+torch.arange(1,17)
    changed=(a['y'][:,:,22]<0)!=prev[:,None]
    first=changed & ~torch.cat([torch.zeros_like(changed[:,:1]),changed[:,:-1]],1)
    distinct=set((e,int(t)) for e,t in zip(a['ep'][:,None].expand_as(steps)[first].tolist(),steps[first].tolist()))
    report=dict(rows=len(x),episodes=len(split_ids()),distinct_transitions_in_16_frame_targets=len(distinct),
                scope="Offline demonstration windows with weak replacement labels. "
                "Targets are the original four-frame average signs. Predict from public observations, "
                "past action and recent movement. Later blocks overlap across windows. "
                "Observed command changes do not prove contact, pickup or seating.",metrics=results)
    (O/'replacement.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
