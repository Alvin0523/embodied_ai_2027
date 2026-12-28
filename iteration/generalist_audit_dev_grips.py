"""Matched development-only query audit of V5 gripper feedback and disagreements.

All measurements use expert observations and causal preceding actions.
An offline prediction is never counted as a scored physical event.
"""
from pathlib import Path
import torch,numpy as np
from generalist_audit import BASE,D,read,write,digest
from generalist_audit_v2 import digest_file
from generalist_audit_v4 import CACHE,TRACK,unpack
from generalist_codec import encode,accepted
from ground_data import load

ROOT=BASE/'night-generalist-v5-dev'
def receipts():
    job=(ROOT/'job.id').read_text().strip()
    launch=read(ROOT/'dispatch.json')
    assert launch['script']=='night_generalist_devplus_v5'
    assert launch['entry_hash']==digest_file('iteration/night_generalist_devplus_v5.py')=='5dc272c430b4bbc7fd91ea95ca254767fb615377142c6abac1dea4d242030b2c'
    assert launch['plan_hash']==digest_file(ROOT/'plan.json')=='4186504336689c2c37bef376ed286bb1a3ba929e16799664e5c19fd456108910'
    plan=read(ROOT/'plan.json')
    proof=read(D/'balance-training-95297.json')['cards']
    assert job=='95608' and len(plan)==4
    summary=[]
    for i,spec in enumerate(plan):
        folder=ROOT/job/str(i)
        f=folder/'predictions.npz'
        s=read(folder/'summary.json')
        assert s['version']=='v5' and s['episodes']==49 and s['forwarded']==s['windows']==11495 and s['reused']==0
        assert s['allow_tf32']==False and s['name']==spec['name']
        assert s['checkpoint_sha256']==spec['sha256']==proof[str(i)]['checkpoints']['12']['sha256']
        assert digest_file(f)==s['predictions_sha256']
        with np.load(f,allow_pickle=False)as z:
            assert set(z.files)=={'code','target','episode','ix','kind'}
            if i==0:ref={k:z[k]for k in z.files if k!='code'}
            else:assert all(np.array_equal(z[k],v) for k,v in ref.items())
            x=z['code']
        assert np.isfinite(x).all() and x.shape==(11495,16,24)
        summary.append((s,x))
    return ref,summary
def check_teacher(ref,summary):
    ep,t,y=[ref[k]for k in ('episode','ix','target')]
    assert np.array_equal(np.bincount(ref['kind']),[9798,1589,108])
    assert len(set(zip(ep,t)))==len(ep)
    manifest={int(r['episode']):r for r in read(CACHE/'manifest.json') if r['split']=='dev'}
    assert set(ep)==set(manifest) and len(manifest)==49
    prev=np.empty((len(t),19),np.float32)
    stable=np.zeros(len(t),bool)
    adjacent={};count=[0,0]
    for i,row in manifest.items():
        ids=np.flatnonzero(ep==i)
        u=t[ids]
        _,a,q=load(i)
        assert digest(a)==row['action_hash']
        placed=unpack(TRACK/'dev'/f'{i:03d}.pt')
        assert placed['split']=='dev' and placed['action_hash']==row['action_hash']
        prev[ids]=placed['feedback'][u].numpy()
        assert np.all(prev[ids[u==0]]==0)
        ok=u>0
        actual=accepted(torch.from_numpy(a[u[ok]-1])).numpy()
        assert np.allclose(actual,prev[ids[ok]],rtol=0,atol=1.e-6)
        code=encode(torch.from_numpy(a[u[:,None]+np.arange(16)])).numpy()
        assert np.allclose(code,y[ids],rtol=0.,atol=1.e-6)
        grip=a[:,15]<0
        change=np.flatnonzero(grip[1:]!=grip[:-1])+1
        count[0]+=int(grip[change].sum());count[1]+=int((~grip[change]).sum())
        stable[ids]=(u>=12)&(np.searchsorted(change,u-12)==np.searchsorted(change,u+16))
        lookup={int(t[j]):int(j) for j in ids}
        adjacent.update({j:lookup[t[j]+4]for j in ids if t[j]+4 in lookup})
    assert (t==0).sum()==49
    assert all(digest(prev)==s['feedback_sha256'] for s,_ in summary)
    return prev,stable,np.array(list(adjacent.items())),count

def assess(ref,prev,steady,adj,pred):
    ep,t,k,y=[ref[z]for z in ('episode','ix','kind','target')]
    nonzero=t>0
    a=pred[:,:,22]>0;b=y[:,:,22]>0
    h=prev[:,15]<0
    g=np.column_stack((h,b[:,:3]))
    actual=(b[:,:4]!=g)&nonzero[:,None]
    prior=np.column_stack((h,a[:,:3]))
    seen=(a[:,:4]!=prior)&nonzero[:,None]
    results={}
    for name,down in [('close',True),('release',False)]:
        target=actual&(b[:,:4]==down)
        prediction=seen&(a[:,:4]==down)
        same=target&prediction
        event=target[:,0]
        frames=((a[:,:4]==down)&event[:,None]).any(1)
        lag=np.where(frames,(a[:,:4]==down).argmax(1),4)
        results[name]=dict(targets=int(target.sum()),predicted=int(prediction.sum()),exact=int(same.sum()),
             source_onsets=int(event.sum()),onset_hits_by_lag_0_1_2_3_missed=np.bincount(lag[event],minlength=5).tolist(),
             failed_to_change_in_first4=int(((target.any(1))&~(prediction.any(1))).sum()),
             steady_false=int((steady&(h!=down)&prediction.any(1)).sum()),steady_total=int((steady&(h!=down)).sum()))
    u,v=adj.T
    eligible=steady[u]&steady[v]
    conflicts=a[u,4:8]!=a[v,:4]
    results['overlap']=dict(n=len(u),conflict=int(conflicts.any(1).sum()),strict=int(eligible.sum()),
                            strict_conflict=int((eligible&conflicts.any(1)).sum()))
    both=(pred[:,:4,21:23]>0)!=(y[:,:4,21:23]>0)
    out={}
    for event,level in [('close',True),('release',False)]:
        mask=actual[:,0]&(b[:,0]==level)
        grp=np.searchsorted(np.unique(ep),ep[mask])
        n=np.bincount(grp,minlength=49)
        miss=np.bincount(grp,weights=(a[mask,:4]!=level).all(1),minlength=49)
        out[event+'_missed_by_four']=(miss,n)
    for name,mask in [('all',t>=0),('original',k==0),('edges',k==1),('approach',k==2),('steady',steady)]:
        grp=np.searchsorted(np.unique(ep),ep[mask])
        n=np.bincount(grp,minlength=49)*4
        errors=np.bincount(grp,weights=both[mask,:,1].sum(1),minlength=49)
        results[name]=dict(n=int(mask.sum()),right=int(errors.sum()),both=float(both[mask].mean()))
        out[name]=(errors,n)
    return results,out

def compare():
    ref,summary=receipts()
    prev,steady,adj,count=check_teacher(ref,summary)
    models={};counters=[]
    hold=ref['target'].copy()
    hold[:,:,21:23]=-prev[:,None,14:16]
    hold[ref['ix']==0,:,21:23]=-1.
    models['hold_previous'],_=assess(ref,prev,steady,adj,hold)
    for s,x in summary:
        record,counts=assess(ref,prev,steady,adj,x)
        assert abs(record['all']['both']-s['grip_error'])<1.e-8
        for key in ('original','edges','approach'):
            assert abs(record[key]['both']-s['cohorts'][key]['grip_error'])<1.e-8
        models[s['name']]=record;counters.append(counts)
    pairs={}
    bootstrap=np.random.default_rng(5608).integers(0,49,size=(5000,49))
    for label,i in [('prior',0),('measured',2)]:
        out={}
        for cohort in counters[i]:
            a,n=counters[i][cohort];b,m=counters[i+1][cohort]
            assert np.array_equal(n,m)
            e=b-a
            den=n[bootstrap].sum(1)
            valid=den>0
            sample=e[bootstrap].sum(1)[valid]/den[valid]
            out[cohort]=dict(eligible_episodes=int((n>0).sum()),draws=int(valid.sum()),delta_pp=float(100*e.sum()/n.sum()),ci_pp=np.percentile(sample*100,[2.5,97.5]).tolist())
        pairs[label]=out
    for k,x in models.items():print(k,x['close'],x['release'],x['overlap'])
    print('Estimated pp change',pairs)
    write('grip-dev-95608.json',dict(episodes=49,windows=11495,raw_transitions=count,models=models,pairs=pairs,
       caveat='Causal expert-conditioned forecasts only. One model-training seed. A switch is counted in each four-step prefix that covers it. Source-onset lists count only sampled windows beginning at a true switch. Strict means no right switch from t−12 through t+15. Confidence bounds resample 49 episodes in pairs, 5000 draws. Draws with no eligible observations in a subset are excluded. Negative delta means fewer right-sign errors or misses with overlap.'))
if __name__=='__main__':
    torch.set_num_threads(1)
    compare()
