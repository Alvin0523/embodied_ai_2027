"""Compare the same restored 541 physical observations, including the public EEF models.
Only the first 780 replacement steps overlap. Reject any mismatch in the causal prefix.
"""
from generalist_demo_late_v13 import *
from generalist_demo_late_v13 import ROOT,OUT
from generalist_data import LAGS
P=ROOT/'night-generalist-handoff-precutlate'
BASE=ROOT/'night-generalist-handoff-pickup-v13-measured'
def check(path):
    job=(path/'job.id').read_text().strip()
    receipt=read(path/'dispatch.json')
    assert receipt['plan_hash']==sha(path/'plan.json')
    assert sha(Path('iteration',receipt['script']+'.py'))==receipt['entry_hash']
    rows=read(path/'plan.json')
    assert len(rows)==receipt['size']==4
    return job,rows

def compare():
    job,plan=check(P)
    old,prior=check(BASE)
    assert int(old)==96217
    results=[]
    for j,spec in enumerate(plan):
        f=P/job/str(j)
        if not (f/'summary.json').is_file():continue
        o=prior[spec['baseline_index']]
        baseline=BASE/old/str(spec['baseline_index'])
        old_summary=read(baseline/'summary.json')
        assert spec['matched_job']==int(old) and spec['split']=='dev' and spec['episode']==541
        assert all(o[k]==spec[k] for k in ('rate','prefix','episode','probe','start','split'))
        assert all(sha(Path(k))==v for k,v in spec['inputs'].items())
        n=spec['baseline_steps'];probe=spec['probe']
        assert n==o['steps']==(880 if probe=='sponge' else 780) and spec['steps']==880
        ident=f"541-{spec['start']}"
        prev=BASE/'input'/ident
        src=P/'input'/ident
        assert read(src/'source.json')['matched_snapshot_sha256']==sha(prev/'snapshot.hdf5')==sha(src/'snapshot.hdf5')
        x=read(f/'summary.json')
        rb=read(f/'readback.json')
        assert rb['passed'] and rb['restorations']==1 and x['assisted'] and not x['official']
        assert x['expert_steps_issued']==x['post_start_restorations']==0 and x['checkpoint_sha256']==spec['sha256']
        assert x['max_sensor_difference']<1.e-5 and x['max_context_difference']<1.e-5
        for k in ('trace.npz','physical.npz','readback.json'):
            assert sha(f/k)==x['hashes'][k] and sha(baseline/k)==old_summary['hashes'][k]
        d=dict(np.load(f/'physical.npz',allow_pickle=False));t=dict(np.load(f/'trace.npz',allow_pickle=False))
        b=dict(np.load(baseline/'physical.npz',allow_pickle=False))
        tr=dict(np.load(baseline/'trace.npz',allow_pickle=False))
        assert np.array_equal(t['chunks'][:,:4].reshape(-1,20),d['issued'])
        assert np.array_equal(t['prior'][1:],d['actions'][4:-1:4]) and np.array_equal(t['q'],d['joint_pos'][:-1:4])
        for k in ('q','prior','context'):
            assert np.max(abs(t[k][0]-tr[k][0]))<1.e-5
        for k in ('eef_pos','eef_quat','gripper_pos','joint_pos',BODY,xyzname(probe)):
            assert np.max(abs(d[k][0]-b[k][0]))<2.e-4
        ref=np.asarray(old_summary['physical']['replacement_target_xyz'])
        short={k:v[:n if k in ('issued','normalized') else n+1] for k,v in d.items()}
        assert len(short['issued'])==n and len(short['eef_quat'])==n+1
        a=analyze(short,ref,probe)
        row=dict(job=job,index=j,variant=spec['variant'],split='dev',episode=541,start=spec['start'],
                 source_steps=len(d['issued']),steps=n,assisted=True,official=False,
                 baseline=spec['baseline_index'],baseline_job=old,matched_prior=True,raw=x['hashes']['physical.npz'],
                 result=a,full=analyze(d,ref,probe) if n<880 else None)
        results.append(row)
        emit(OUT/f'{job}-{j}.json',row)
        print(job,j,probe,row['variant'],n,'close release',a['close'],a['release'],'co-motion',a['moving_together'],'entry',
              a.get('pad_proxy',{}).get('supported_entry'),'contacts',a.get('supported_pair_ticks'),'placed',a.get('placed'),
              'best distance',a['closest_to_goal_mm'],'mid',a['crossing'].get('mid'),flush=True)
    if results:emit(OUT/f'comparison-{job}.json',dict(rows=results,assisted=True,official=False))
if __name__=='__main__':compare()
