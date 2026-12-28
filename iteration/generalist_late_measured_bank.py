"""CPU-only materialization for the measured-origin handoff study. No deployment dependency."""
from generalist_late_data import *
from generalist_trajectory_data import files,T
from generalist_codec import encode
from generalist_codec_late_motion import motion
from generalist_codec_late import ORIGIN,Rotation,raw,index,LATE,save,emit
import time
STUDY=R/'night-generalist-load-handoff'
COHORT=R/'night-generalist-load-measured/handoff'
def corpus():
    meta=read(COHORT/'cohorts.json')
    assert meta['split']=='train' and meta['episodes']==802
    for p,h in meta['files'].items():assert sha(Path(p))==h
    c=load(COHORT/'cohorts.pt');assert c['split']=='train'
    pairs=torch.cat((c['pairs_held_entry'],c['pairs_retry']),0)
    assert pairs.shape==(107,2,8) and torch.equal(pairs[:,0,5:],pairs[:,1,5:])
    assert (pairs[:,0,3]==0).all() and (pairs[:,1,3]==1).all()
    assert (pairs[:80,:,6]==2).all() and (pairs[80:,:,6]==1).all()
    v=c['transfers']
    common=torch.unique(v[(v[:,8]==1)&(v[:,9]==1)&(v[:,2]>1),:2],dim=0)
    assert common.shape==(178,2)
    all_keys=torch.cat((pairs[:,:,:2].flatten(0,1),common))
    assert torch.unique(all_keys,dim=0).shape==(392,2)
    return pairs,common,all_keys
def attach(i,ticks,r):
    a,q,_,_,_,pose,_=raw(r);x=pose[:,1,:3]-ORIGIN
    Q=Rotation.from_quat(pose[:,1,3:]).as_matrix()
    c=load(CLEAR/'train'/f'{i:03}.pt')
    l=load(LATE/'train'/f'{i:03}.pt')
    assert c['action_hash']==l['action_hash']==r['action_hash'] and c['split']==l['split']=='train'
    t=ticks.numpy()
    vals=motion(x,Q,q[:,[65,69]],l['held'].numpy(),t)
    masks={k:torch.from_numpy(z)for k,z in zip(LOAD,vals,strict=True)}
    masks.update(clearance=c['clearance'][ticks],clearance_mask=c['mask'][ticks],transfer_mask=c['transfer_mask'][ticks])
    # Audit only, entirely separate from the policy batch. Observation t contains
    # the requested gripper action from t-1. Actual commands and physical joint
    # angles cannot substitute for one another under external contact.
    assert (t>=12).all()
    check=dict(prior=torch.from_numpy(a[t-1,14:16]),next_command=torch.from_numpy(a[t,14:16]),
          angle=torch.from_numpy(q[t][:,[65,69]]),prior_open_12=torch.from_numpy((a[t[:,None]-np.arange(1,13),14:16]>0).all(1)),
          supported=l['held'][ticks])
    return masks,check
def main():
    assert __debug__ and allowed(STUDY) and not (STUDY/'bank.json').exists()
    torch.set_num_threads(2);STUDY.mkdir(exist_ok=True,parents=True)
    pairs,common,all_keys=corpus();ids={i for i,t in all_keys.tolist()};assert len(ids)==24
    tr=[r for r in manifest()if r['split']=='train' and int(r['episode']) in ids]
    assert len(tr)==24
    refs={r['episode']:r for r in index()}
    assert ids<=set(refs)
    summary={};output={};audits={};start=time.time();total=0
    for r in tr:
        i=int(r['episode']);assert allowed(STUDY)
        times=all_keys[all_keys[:,0]==i,1].sort().values
        gt=load(T/'train'/f'{i:03}.pt')
        assert gt['action_hash']==refs[i]['action_hash']==r['action_hash'] and gt['split']=='train'
        masks,check=attach(i,times,refs[i]);seen=set()
        for _,p,a,name in files([r],['edges','approach','dense']):
            d=load(a);idx=d['ix']
            assert not d['dev'].any() and (d['episode']==i).all() and seen.isdisjoint(idx.tolist())
            seen.update(idx.tolist())
            j=torch.where(torch.isin(idx,times))[0];ix=idx[j]
            if not len(ix):continue
            which=torch.searchsorted(times,ix);assert torch.equal(times[which],ix)
            v=load(p)
            assert torch.equal(idx,v['ix']) and torch.equal(d['episode'],v['episode'])
            part={k:v[k][j]for k in ('vl','image','att','state')}
            part.update({k:d[k][j]for k in ('target','ix','episode','context','edge')})
            part.update(feedback=gt['feedback'][ix],valid=gt['mask'][ix],future=gt['world'][ix])
            assert set(part)==set(FIELDS)
            assert torch.equal(v['raw'][j],part['context'][:,18:95])
            assert torch.allclose(encode(v['y'][j]),part['target'],atol=1.e-6)
            assert torch.equal(part['feedback'][:,16:19],part['context'][:,95:98])
            assert torch.equal(part['feedback'][:,14:16],check['prior'][which])
            assert torch.equal(-part['target'][:,0,21:23],check['next_command'][which])
            assert torch.equal(part['context'][:,[83,87]],check['angle'][which])
            assert torch.isfinite(part['vl']).all() and (part['image'].sum(1)==192).all()
            part.update({k:v[which]for k,v in masks.items()})
            for k,w in part.items():output.setdefault(k,[]).append(w)
            for k,w in check.items():audits.setdefault(k,[]).append(w[which])
            total+=len(ix)
    out={k:torch.cat(v)for k,v in output.items()}
    audit={k:torch.cat(v)for k,v in audits.items()}
    assert total==392 and set(keys(out))==set(map(tuple,all_keys.tolist()))
    assert set(out)==set([*FIELDS,*LOAD,*GAPS]) and not set(audit).intersection(out)
    keys_out=torch.stack((out['episode'],out['ix']),1)
    p=STUDY/'starts.pt';q=STUDY/'grip-audit.pt'
    save(out,p)
    save(dict(split='train',keys=keys_out,**audit),q)
    assert all(torch.equal(load(p)[k],v)for k,v in out.items())
    passive=audit['prior_open_12']&(audit['angle']>.4)
    info=dict(split='train',queries=total,episodes=len(ids),shared=len(common),matched=len(pairs),held=80,retries=27,
         prior_requested_closed=(audit['prior']<0).sum(0),next_requested_closed=(audit['next_command']<0).sum(0),
         observed_finger_over_04=(audit['angle']>.4).sum(0),prior_open_12_observed_over_04=passive.sum(0),
         supported=audit['supported'].sum(0),files={str(path):sha(path)for path in [Path(__file__),
                CODE/'generalist_codec_late_motion.py',COHORT/'cohorts.pt',COHORT/'cohorts.json',p,q]})
    emit(STUDY/'bank.json',info)
    print('Verified distinct training starts and gripper signals',info,'elapsed',time.time()-start,flush=True)
CODE=Path('iteration')
if __name__=='__main__':main()

