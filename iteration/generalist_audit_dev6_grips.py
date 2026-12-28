"""V6-vs-control teacher-forced comparison, paired on development episodes only."""
from generalist_audit_dev_grips import BASE,D,read,write,digest_file,assess,check_teacher,torch,np
ROOT=BASE/'night-generalist-v6-dev'
def receipts():
    job=(ROOT/'job.id').read_text().strip()
    launch=read(ROOT/'dispatch.json')
    assert launch['script']=='night_generalist_devplus_v6'
    assert launch['entry_hash']==digest_file('iteration/night_generalist_devplus_v6.py')=='ea8fe32e1ef970daa73751e1e3a2e0ddbef8dfb57a82a13e6c83dae042fc12aa'
    assert launch['plan_hash']==digest_file(ROOT/'plan.json')=='c5e0fff660e16dfa67cb6ecef77ab24d3717cebedcbed713f0bd05168fd963ac'
    plan=read(ROOT/'plan.json')
    proof=read(D/'spatial-training-95432.json')['cards']
    assert job=='95733'and len(plan)==2
    summary=[]
    for i,spec in enumerate(plan):
        folder=ROOT/job/str(i)
        f=folder/'predictions.npz'
        s=read(folder/'summary.json')
        assert s['version']=='v6'and s['episodes']==49 and s['forwarded']==s['windows']==11495 and s['reused']==0
        assert s['allow_tf32']==False and s['name']==spec['name']
        assert s['checkpoint_sha256']==spec['sha256']==proof[str(i)]['checkpoints']['12']['sha256']
        assert digest_file(f)==s['predictions_sha256']
        assert digest_file(folder/'forecast.npz')==s['forecast_sha256']
        with np.load(f,allow_pickle=False)as z:
            assert set(z.files)=={'code','target','episode','ix','kind'}
            if i==0:ref={k:z[k]for k in z.files if k!='code'}
            else:assert all(np.array_equal(z[k],v) for k,v in ref.items())
            x=z['code']
        assert np.isfinite(x).all()and x.shape==(11495,16,24)
        summary.append((s,x))
    return ref,summary[::-1]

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
    for label,i in [('grounded_minus_control',0)]:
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
    write('grip-dev-95733.json',dict(episodes=49,windows=11495,raw_transitions=count,models=models,pairs=pairs,
       caveat='Causal expert-conditioned forecasts only. One model-training seed. A switch is counted in each four-step prefix that covers it. Source-onset lists count only sampled windows beginning at a true switch. Strict means no right switch from t−12 through t+15. Confidence bounds resample 49 episodes in pairs, 5000 draws. Draws with no eligible observations in a subset are excluded. Negative delta means fewer right-sign errors or misses with forecast supervision.'))
if __name__=='__main__':
    torch.set_num_threads(1)
    compare()
