"""Training-only count of first-four-command coverage of gripper changes.

An action may be supervised inside a 16-step prediction and still rarely occur
in its deployed four-command prefix. This diagnostic changes no extraction plan.
"""
from collections import Counter
import numpy as np
import torch
from generalist_dense import ROOT,load_plan,record,original,source,atomic,HORIZON

def window_counts(starts,edges):
    counts={}
    for name,prefix in [('prefix4',4),('prefix8',8),('all16',HORIZON)]:
        count=np.searchsorted(starts,edges,side='right')-np.searchsorted(starts,edges-prefix,side='right')
        counts[name]=int(np.count_nonzero(count))
    counts['onset']=int(np.isin(edges,starts).sum())
    counts['onset_minus_2']=int(np.isin(edges-2,starts).sum())
    return counts

def main():
    torch.set_num_threads(1)
    _,rows,recs,_=load_plan()
    summary={}
    recommended_rows=0
    per_episode=[]
    for i,r in rows.items():
        old=original(r)
        rec,add=record(r,old)
        assert rec==recs[i]
        _,a,_=source(r)
        signs=a[:,14:16].numpy()<0
        edges=np.diff(signs,axis=0)
        timeline=np.flatnonzero(edges.any(1))+1
        old_ix=old['ix'].numpy()
        dense=np.union1d(old_ix,add)
        proposed=np.unique((timeline[:,None]+np.asarray([-2,0])).ravel())
        proposed=proposed[(proposed>=0)&(proposed+HORIZON<=len(a))]
        delta=np.setdiff1d(proposed,dense)
        recommended_rows+=len(delta)
        starts={'original':old_ix,'dense':dense,'onset_augmented':np.union1d(dense,delta)}
        for arm in (0,1):
            side=['left','right'][arm]
            change=np.flatnonzero(edges[:,arm])+1
            for closure in (True,False):
                edges_of_type=change[signs[change,arm]==closure]
                side_event=side+('_close' if closure else '_open')
                if side_event not in summary:
                    summary[side_event]={key:Counter() for key in starts}
                for key,ix in starts.items():
                    summary[side_event][key].update(dict(total=len(edges_of_type),**window_counts(ix,edges_of_type)))
        per_episode.append(dict(episode=i,events=len(timeline),additional_starts=delta.tolist(),
                                dense=window_counts(dense,timeline)))
    obj=dict(episodes=len(rows),recommended_extra_starts=recommended_rows,
             witness='first four commands are at t, t+1, t+2, t+3 for a cached observation at t',
             counts=summary,train_only=True,per_episode=per_episode)
    atomic(ROOT/'grip-coverage.json',obj)
    print('Extra rows',recommended_rows,flush=True)
    for event,groups in summary.items():print(event,groups,flush=True)

if __name__=='__main__':main()
