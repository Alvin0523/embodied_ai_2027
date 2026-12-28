"""CPU-only causal preflight and after-action measurements for matched late probes.
Only recorded episode 541 development handoffs. Not an autonomous result.
"""
from functools import lru_cache
from pathlib import Path
import sys,numpy as np,torch
from generalist_audit_handoffs import (BASE,D,write,read,bundle,verify,PINS,record,sha,v4)
from generalist_audit_late_check import training
from generalist_audit_signed import onset
PLANS={
 'night-generalist-handoff-pickup-v10-motion':'e4e548fe08c260183815680da29959b5f85fe587ce3bb669cd52629f1ba3a905',
 'night-generalist-handoff-v10-motion':'947a0ff888b117baa62d7af4dab4ccd40e0404130280e79e82541dea68efee52'}
@lru_cache(maxsize=8)
def proof(path):return training(Path(path))
def drift(folder):
    z=bundle(folder/'trace.npz')
    q=z['q'];prior=z['prior'];t=4*np.arange(len(q))
    p,r,u,v=v4.bases(q,prior,np.zeros(len(q),bool))
    xyz=z['chunks'][:,3,:14].reshape(len(q),2,7)[...,:3]
    signed=(u-p).reshape(-1,2,3)
    change=xyz-u.reshape(-1,2,3)
    gap=np.linalg.norm(signed,axis=2)
    assert abs(xyz[:-1]-u[1:].reshape(-1,2,3)).max()<1e-6
    over=gap>.25
    proj=(change*signed).sum(2)/np.maximum(gap,.001)
    e=(xyz-p.reshape(-1,2,3))*1000
    return dict(start_gap_mm=np.round(1000*gap[0],1).tolist(),max_gap_mm=np.round(1000*gap.max(0),1).tolist(),
        signed_xyz_mm={str(int(t[j])+4):e[j].round(1).tolist()for j in range(len(t))if t[j]+4 in(120,240,360,600,len(t)*4)},
        sustained_250mm=onset(t,gap.max(1),.25),over_250mm_hand_queries=int(over.sum()),
        farther_outward_when_over=int((proj[over]>0).sum()))
def trial(root,pin):
    assert sha(root/'plan.json')==pin
    plan=read(root/'plan.json')
    pre=[];reviews=[]
    job=(root/'job.id').read_text().strip()if(root/'job.id').exists()else None
    if job:
        r=read(root/'dispatch.json')
        assert r['plan_hash']==pin and r['entry_hash']==PINS[r['script']]
    for j,s in enumerate(plan):
        assert s['episode']==541 and s['split']=='dev'and s['assisted']and not s['official']
        assert s['start']in(1200,1320,4048,4592)and s['module']=='generalist_spatial'
        assert all(sha(k)==h for k,h in {**s['files'],**s['inputs']}.items())
        env,hist,target,human=record(root,s)
        model=proof(s['checkpoint'])
        assert model['sha256']==s['sha256'] and model['name']==s['variant']
        pre.append(dict(index=j,variant=s['variant'],start=s['start'],model=s['sha256']))
        if job is None:continue
        folder=root/job/str(j)
        if not(folder/'summary.json').exists():continue
        a=verify(root,folder,s,env,hist,target,human,model)
        a['drift']=drift(folder)
        print(job,j,a['steps'],a['probe'],a['drift']['max_gap_mm'],a['drift']['sustained_250mm'])
        reviews.append(a)
    for start in set(x['start']for x in pre):
        assert len([x for x in pre if x['start']==start])==2
        current=[x for x in reviews if x['start']==start]
        if len(current)==2:
            a,b=current
            assert a['first_prior_sha']==b['first_prior_sha'] and a['initial_context_sha']==b['initial_context_sha']
            assert a['checkpoint']!=b['checkpoint']
            same={k:x['first']==b['images'][k]['first'] for k,x in a['images'].items()}
            a['paired_rgb_match']=same;b['paired_rgb_match']=same
    result=dict(assisted=True,official=False,plan_hash=pin,preflight=pre,job=job,rows=reviews,
              limitations=['Past context and previous command are demonstrator observations. No official or autonomous result.','Snapshot does not restore actuator or contact caches.','Forecast provenance is checked from the stored raw flow through action application.'])
    write('v10-handoff-'+root.name+'.json',result)
    print(root.name,job,'preflight',len(pre),'verified live',len(reviews))
if __name__=='__main__':
    torch.set_num_threads(1)
    assert all(sha('iteration/'+k+'.py')==h for k,h in PINS.items())
    for name,pin in PLANS.items():trial(BASE/name,pin)
