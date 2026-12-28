"""Independent CPU audit of single-episode tuning versus preregistered reset comparison."""
from generalist_audit_fromzero import (BASE,D,read,write,sha,review,PINS,ENTRY,ROOT as INITIAL,PLAN as PRIOR,Path,torch,np,training,bundle,CAMS)
from generalist_audit_capacity import groups,ROOT as TRAIN,PLAN as TRAIN_HASH,ENTRY as FIT_HASH
from generalist_trajectory_data import load
ROOT=BASE/'night-generalist-handoff-fromzero-067'
PLAN='55585027a043570a402cc8633730503219156a9ddbe83bb9ca1cc4e27abec209'
def main():
    torch.set_num_threads(1)
    assert sha(INITIAL/'plan.json')==PRIOR
    assert sha(TRAIN/'plan.json')==TRAIN_HASH and sha('iteration/night_generalist_capacity.py')==FIT_HASH
    assert sha(ROOT/'plan.json')==read(ROOT/'dispatch.json')['plan_hash']==PLAN
    assert sha('iteration/night_generalist_fromzero.py')==read(ROOT/'dispatch.json')['entry_hash']==ENTRY
    assert all(sha('iteration/'+k+'.py')==v for k,v in PINS.items())
    job=(ROOT/'job.id').read_text().strip()
    assert job=='96140'and read(D/'capacity-parity-96132.json')['schedule_verified']
    plans=read(ROOT/'plan.json')
    fit,=read(TRAIN/'plan.json')
    model=TRAIN/'96132/0/epoch-1-shard-12.pt'
    z=load(model)
    assert z['spec']==fit and z['info']==read(model.parent/'summary.json')
    old=training(Path(fit['warm']))
    proof=dict(old,name=fit['name'],sha256=sha(model),episodes=1)
    assert all(proof[k]==fit[k]for k in ('prior_pos','prior_rot','frame','schema'))
    records=[]
    for i,(a,b)in enumerate(zip(plans,read(INITIAL/'plan.json'),strict=True)):
        assert Path(a['checkpoint'])==model
        for k in ('rng','steps','episode','split','start','rate','prefix','module','base'):assert a[k]==b[k]
        row=review(i,a,job,proof,root=ROOT)
        records.append(row)
        if not row.get('verified'):print('Pending',i);continue
        dst=ROOT/job/str(i)
        base=INITIAL/'96110'/str(i)
        p,q=[bundle(f/'trace.npz')for f in (dst,base)]
        assert np.array_equal(p['context'][0],q['context'][0])and not p['prior'][0].any()
        with np.load(dst/'rgb.npz')as x,np.load(base/'rgb.npz')as y:
            row['first_camera_vs_baseline_mae']={k:float(abs(x[k][0].astype(float)-y[k][0]).mean())for k in CAMS}
        after=TRAIN/'96132/0'/('after-control.npz'if i else 'after-fit.npz')
        label=bundle(after)
        assert np.array_equal(p['context'][0],label['context'][0])
        issued=p['chunks'][0]
        row['first_camera_cache_difference']=groups(issued[0],label['pred'][0,0])
        row['first16_camera_cache_difference']=groups(issued,label['pred'][0])
        t,li,ri=np.intersect1d(label['tick'],np.arange(0,1200,4),return_indices=True)
        mask=t<=160
        row['live_exact_matches_to_160']=groups(p['chunks'][ri[mask],:4],label['truth'][li[mask],:4])
        row['cached_exact_matches_to_160']=groups(label['pred'][li[mask],:4],label['truth'][li[mask],:4])
        c=row['comparison']
        print(i,c['hinge_live'],c['first_measured_10mm'],c['commanded_close'],row['first_camera_vs_baseline_mae'],row['first_camera_cache_difference']['L_R_mm'],row['live_exact_matches_to_160']['L_R_mm'])
    write('fromzero-'+job+'.json',dict(job=job,rows=records,official=False,limits='One action demonstration plus retained camera regularizer. No official credit. No teacher action used online. Comparing first raw images and t0 context does not reproduce hidden solver caches or remove batch-dependent numerical variation.'))
if __name__=='__main__':main()
