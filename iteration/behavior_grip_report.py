"""List the 27 no-close trials, verifying actual command holds independently from video replay."""
from behavior_grip_audit import cases,D,O,save_file,read
import csv,io,json,numpy as np
from pathlib import Path
def publish():
    records=[];ctl=[];no=[];active=[];wait=[]
    for path,d in cases():
        tag=path.parent.name+'_'+path.name
        if tag.startswith('99863_'):continue
        if d['permission'] is None:
            wait.append((tag,d['scene']))
            continue
        f=D/(tag+'.json')
        data=read(f)
        r=data['summary']
        trace=np.array(data['trace'])
        rec=read(path/'recenter.json')
        v=next((x for x in rec if 'p_old' in x and 'kind' not in x),None)
        if r['observed']!=(v is not None):
            r['observed']=v is not None
            save_file(f,json.dumps(data))
        if r['closed'] is not None:
            ctl.append(r);active.append((trace,d));continue
        with np.load(path/'trace.npz') as z:g,c=z['guard'],z['cmd']
        idx=np.where(g[:,2]>0)[0];assert (np.diff(idx)==1).all()
        assert not (c[:,15]<0).any() and len(idx)==len(trace)
        end=4*(idx[-1]+1)
        if end<len(c):
            assert np.abs(c[end:,16:]).max()==0 and np.max(np.abs(c[end:,:16]-c[end-1,:16]))<1e-5
        note='Confirmed veto' if v else 'Likely veto' if r['request'] else 'No request seen'
        if v:assert r['request']>0
        records.append(dict(run=tag,scene=r['scene'],permission_sec=d['permission']/50,
          active_sec=round(.08*len(idx),2),frozen_sec=round((len(c)-end)/50,2),
          replay_requested=r['request'],replay_vetoed=r['rejected'],replay_passed=r['allowed'],
          live_closes=0,first_live_veto_evidence_s=round(float(g[idx[v['call']-1],0]/50),2) if v else '',
          diagnosis=note,source=str(path.resolve()),reconstruction=str(f.resolve())))
        no.append(trace)
    assert len(records)==27 and len(ctl)==49 and len(wait)==4
    out=io.StringIO();w=csv.DictWriter(out,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    save_file(O/'GalBot-grip-audit.csv',out.getvalue())
    lines=['# GalBot pickup audit · 29 December 2026','','The original 192 hybrid previews included one premature transition, which is excluded. Of the remaining 191, 80 reached stable opening. Four of the 80 never gained pickup permission, 49 commanded a close and 27 gained permission without closing. The newer alignment runs are separate.','',
      '## 27 runs with no right-gripper closure','','Active and frozen seconds come from the live permission and command logs. Active means the pickup controller could act. Frozen is the time the controller held both wrist commands and stopped the base after permission dropped. These two columns start with the first permission.','',
      'Request and rejection counts are approximate. The replay used compressed head and wrist videos, actual joint readings, previous actions and the original frozen models at 80 ms intervals. One request means a four-tick block with a close somewhere in it. Consecutive requests can describe a single attempted grasp.','',
      '| Run | Scene | Active s | Frozen s | Requests | Rejections | Evidence |',
      '|---|---:|---:|---:|---:|---:|---|']
    for x in records:
        lines.append(f"| [{x['run']}]({x['source']}/summary.json) | {x['scene']} | {x['active_sec']:.2f} | {x['frozen_sec']:.2f} | {x['replay_requested']} | {x['replay_vetoed']} | [{x['diagnosis']}]({x['reconstruction']}) |")
    lines+=['','A confirmed veto means the live correction log proves at least one rejected request. Entry into that correction requires a close proposal with an open output. Separate lateral centering events cannot prove a rejection. Likely veto is supported by replay alone. No request seen means no request in replay, without proof of absence in the original run.','',
      f"At the actual close block in 49 control runs, replay reproduced the request in {sum(r['end_req'] for r in ctl)}/49 and approval in {sum(r['end_ok'] for r in ctl)}/49. Replay produced one approval in 97736_17 despite no live close. Never use these reconstructions as ground truth for actuation.",'',
      'The four stable openings that never gained permission were '+', '.join(f'{j} (scene {s})' for j,s in wait)+'.','',
      '## Offline threshold comparison','','Only the recorded observations are scored. A proposed earlier closure would alter later observations. These counts do not estimate grasp success.','',
      '| Wrist threshold | No-close trials with any passing request | Controls passing at observed close | Controls with earlier passing request |',
      '|---:|---:|---:|---:|']
    def passes(t,k):return (t[:,1]>0)&(t[:,2]>=k)
    for k in [.5,.4,.3,.2,.1,0.]:
        a=sum(passes(t,k).any() for t in no)
        b=sum(passes(t,k)[-1] for t,d in active)
        c=sum(passes(t,k)[:-1].any() for t,d in active)
        lines.append(f'| {k:.2f} | {a}/27 | {b}/49 | {c}/49 |')
    lines+=['','## Recommended changes','',
      '1. Separate loss of visibility from lid closure. Keep the reach paused if the lid is uncertain. Check another view and require new evidence of stable opening before resuming. End a failed retry explicitly.',
      '2. Score grasp readiness from the head image, two wrist views, measured wrist movement, gripper state and recent observations. Distinguish the inside part from the replacement. Require an independent post-close retention check.',
      '3. Log the raw proposal, wrist score, permission and final action together at every decision. Report premature permission, false acceptance, missed closure and measured lifts on the same starts.',
      '','The [BEHAVIOR champion](https://arxiv.org/html/2612.35965v1#S4) describes checking physical outcomes and revising programs between trials. The separate [StageGuard study](https://arxiv.org/html/2609.20791v1) motivates a history-aware monitor. The GalBot-specific recovery and inputs above are proposed adaptations.','']
    save_file(O/'GalBot-grip-audit.md','\n'.join(lines))
    print(*lines[-13:-7],sep='\n');print(wait)
    print('Observed veto / replay only / no request',*[sum(x['diagnosis']==kind for x in records) for kind in ['Confirmed veto','Likely veto','No request seen']])
if __name__=='__main__':publish()
