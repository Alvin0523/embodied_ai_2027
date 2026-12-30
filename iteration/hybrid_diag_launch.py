"""Finite single-GPU diagnostics from the retained policy's own approach. Never scored as reset."""
import json,os,sys,time,datetime,re,fcntl
from pathlib import Path
from hybrid_launch import alive,digest,available,queue,atomic,shell,read,stamp,D,LIMIT
BASE=Path("out/recheck/hybrid-diagnostics")
def enabled(root):
    return alive() and not (root/"STOP").exists() and not (BASE/"STOP").exists()
def main(name,variant,steps,source='97059',insertion=None):
    assert insertion in (None,'mount','balance','level','consensus','flat','unload','coupled','momentum')
    assert source in ('97059','97351','97736','99876','100816','100976')
    cut={'97059':1832,'97351':1388,'97736':1424,'99876':1448,'100816':1332,'100976':1344}[source]
    index='25' if source=='97736' else ('16' if source=='99876' else '0')
    assert __debug__ and re.fullmatch('[a-z0-9-]{2,40}',name)
    assert variant in ('after','tilt','light','deep','swing','flex','retain','steady','combined','corridor','edge','incline','reach','offset','tight','probe','soft','adaptive','pressure','wheel','hybrid','retry','prealign','w12','roll','roll_early','park','park_early')
    assert 1832<steps<=12500 and steps%4==0
    root=BASE/name
    root.mkdir(exist_ok=True,parents=True)
    minutes=18+steps//180
    with (D/'match-submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/'job.id').exists():return print('Already submitted',name,(root/'job.id').read_text())
        assert enabled(root) and available(queue())>=1 and time.time()+60*(minutes+1)<LIMIT
        paths=['iteration/'+p+'.py' for p in (
            'hybrid_diag_launch','hybrid_diag_wipe','hybrid_diag_wipe_audit','hybrid_benchmark',
            'hybrid_wipe','hybrid_wipe_v2','hybrid_wipe_v3','hybrid_launch','hybrid_budget','frontier_chain','frontier_wipe',
            'night_wipe_policy','night_wipe_faces','wipe_anchor','wipe_tilt','phase_sponge_hold',
            'joint_features','geometry','g1_world_codec','g1d6_codec')]
        paths+=['pilot/hybrid_diag.sh','iteration/kinematics.json','out/recheck/night-roll/fit.json','run_sim.sh','chamber_server.local.json']
        if variant.startswith('park'):paths+=['iteration/hybrid_floor_park.py','out/recheck/hybrid-sponge/floor-fit.json']
        if variant in ('tilt','light','deep','swing','flex','retain','steady','combined','corridor','edge','incline','reach','offset','tight','probe','soft','adaptive','pressure','wheel'):paths+=['iteration/feedback_wipe.py']
        if source in ('97736','100976'):paths+=['iteration/hybrid_seated.py']
        if variant in ('tilt','light','deep','swing','flex','retain','steady','combined','corridor','edge','incline','reach','offset','tight','probe','soft'):
            paths+=['pilot/wipe_audit.sh','iteration/feedback_wipe_observe.py']
        if variant in ('tilt','light','deep','swing','flex','retain','steady','combined','corridor','edge','incline'):paths+=['iteration/feedback_tilt.py','out/recheck/field/pad-pose-v1.json']
        if variant in ('after','tilt','light','deep','swing','flex','retain','steady','combined','corridor','edge','incline'):
            paths+=['iteration/feedback_late_probe.py']
            if insertion in ('unload','coupled','momentum'):paths+=['out/recheck/field/hinge-v1.json','iteration/feedback_hinge.py']
            if insertion:paths+=['iteration/feedback_insertion.py','out/recheck/field/install-offset-v1.json',
                                 'out/recheck/field/install-level-v1.json']
            paths+=['iteration/'+n+'.py' for n in ('hybrid_later','hybrid_after','hybrid_install','hybrid_seated',
                'frontier_replace','frontier_replace_fit','frontier_replace_retry','intent_replace',
                'intent_replace_contact','intent_replace_train','intent_replace_cache','rim_anchor','ground_data',
                'night_close_policy','night_close_fit','night_close_data','night_pose','tray_geometry')]
            paths+=['out/recheck/'+n for n in ('intent-install/profile.json','intent-contact/workspace.json',
                'intent-replace/goals.pt','night-close/route.json','night-close/side.pt','floor.npz','night-faces/fit.json')]
            paths+=['out/finish/'+n for n in ('head.json','occupied.npy','rim-drive.npz','marker.npz')]
        if variant in ('swing','flex','combined'):paths+=['iteration/feedback_turn.py','iteration/night_wipe_shift.py','out/recheck/field/entry-pose-v1.json']
        if variant in ('corridor','edge','incline'):paths+=['out/recheck/field/transfer-clearance-v1.json']
        paths+=['iteration/htx_jobs.py']
        pins={}
        for path in paths:
            dst=root/'source'/path
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(Path(path).read_bytes())
            if path=='pilot/wipe_audit.sh':dst.chmod(0o750)
            pins[path]=digest(dst)
        plan=dict(assisted=True,eligible_for_autonomous_metrics=False,source=source+'/'+index,branch_tick=cut,
                  steps=steps,variant=variant,insertion=insertion,sources=pins)
        atomic(root/'diagnostic_plan.json',json.dumps(plan,indent=2))
        pin=digest(root/'diagnostic_plan.json')
        assert available(queue())>=1 and enabled(root)
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--gres=gpu:1','--no-requeue',
            '--time='+str(minutes),'--deadline='+datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
            '-J','htx','-o',str(root/'%j.log'),'pilot/hybrid_diag.sh',name,pin).split(';')[0].strip()
        assert job.isdigit()
        atomic(root/'job.id',job)
        from htx_jobs import record
        record(job,'ecm-diag-'+name)
        with Path('log.md').open('a') as log:
            fcntl.flock(log,fcntl.LOCK_EX)
            log.write(f'\n### {stamp()} · Assisted wipe diagnostic {name}\n\nJob {job}, {variant}, insertion {insertion}, one GPU. First {cut:,} accepted actions from the hybrid policy run {source}/{index}, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan]({(root/"diagnostic_plan.json").resolve()})\n')
        print(stamp(),name,job)
def worker(name,pin):
    root=BASE/name
    job=os.environ['SLURM_JOB_ID']
    assert enabled(root) and (root/'job.id').read_text().strip()==job
    assert digest(root/'diagnostic_plan.json')==pin
    spec=read(root/'diagnostic_plan.json')
    assert spec['assisted'] and not spec['eligible_for_autonomous_metrics']
    assert Path(__file__).resolve()==(root/'source/iteration/hybrid_diag_launch.py').resolve()
    for p,v in spec['sources'].items():
        assert digest(root/'source'/p)==v,p
        if not p.startswith(('iteration/','pilot/')):assert digest(p)==v,p
    from hybrid_diag_wipe import choose_source,source_setup,execute
    choose_source(spec['source'].split('/')[0])
    prefix,seed=source_setup()
    if spec['variant'] in ('tilt','light','deep','swing','flex','retain','steady','combined','corridor','edge','incline','reach','offset','tight','probe','soft'):
        os.environ['PYTHON_BIN']=str((root/'source/pilot/wipe_audit.sh').resolve())
        os.environ['ECM_WIPE_AUDIT']=str((root/job/'0/measurement.jsonl').resolve())
    execute(prefix,seed,spec['variant'],root/job/'0',spec['steps'],spec.get('insertion'))
if __name__=='__main__':
    if sys.argv[1]=='--worker':worker(*sys.argv[2:])
    else:main(*sys.argv[1:3],int(sys.argv[3]),*sys.argv[4:])
