"""Training-only perturbations around diverse held-sponge approaches.

No participant is attached. Never interpret demonstration-assisted diagnostics
as scores. States are only used to initialize the simulator and audit outcomes.
"""
from pathlib import Path
import hashlib,sys,json,time
here=Path(__file__).resolve().parent
assert __debug__ and hashlib.sha256((here/'trial.json').read_bytes()).hexdigest()=='REPLACE_TRIAL_DIGEST'
for name,digest in {'feedback_expert_parity':'REPLACE_EXPERT_DIGEST',
                    'feedback_dense_select':'REPLACE_SELECTION_DIGEST'}.items():
    assert hashlib.sha256((here/(name+'.py')).read_bytes()).hexdigest()==digest
sys.path.insert(0,str(here))
from feedback_expert_parity import (
    BASE,DIR,factory,torch,np,load_eval_config,TARGETS,expected,current,gap,reset_at,in_y_contact,streak,write)
from feedback_dense_select import perturb,order,REVISION
import h5py

def read_demo(row):
    fname=BASE/row['source']
    assert fname==BASE/'out/recheck/generalist-train-original'/str(row['episode'])/'galbot_success.hdf5'
    assert hashlib.sha256(fname.read_bytes()).hexdigest()==row['sha256']
    with h5py.File(fname,'r')as f:
        d=f['data/demo_0']
        cmd=d['actions'][()]
        n=row['frames']
        assert cmd.shape==(n,20) and np.isfinite(cmd).all()
        initial={}
        def visit(k,v):
            if isinstance(v,h5py.Dataset):initial[k]=v[()]
        d['initial_state'].visititems(visit)
        assert len(initial)==16
        refs={k:np.concatenate([x,d['states/'+k][()]],axis=0)for k,x in initial.items()}
        assert all(len(v)==n+1 and np.isfinite(v).all() for v in refs.values())
        public={k:d['obs/'+k][()]for k in ('eef_pos','eef_quat','actions')}
        assert np.array_equal(public['actions'][1:],cmd[:-1])
        target={k:d['joint_targets/joint_'+k+'_target'][()].reshape(n,4,77)[:,-1].copy()for k in TARGETS}
        return refs,public,target,torch.from_numpy(cmd)

def execute(app,data,spec,arm,repeat):
    x,u,_,cmd=data
    e=app.unwrapped
    cut,entry,stop=map(spec.__getitem__,('cut','entry','stop'))
    center=x['rigid_object/Chamber002/root_pose'][25,:3]
    block=perturb(cmd[cut:stop].numpy(),spec,arm)
    controls=torch.from_numpy(block)
    obs,initial=reset_at(app,data,cut,True)
    record=dict(episode=spec['episode'],repeat=repeat,arm=arm,cut=cut,entry=entry,stop=stop,
                readback=initial,valid=False,grip=False,success=False,longest=0)
    if not initial['strict']:
        record['reject']='readback'
        return record
    warm=[]
    trial=[]
    reference=expected(x,u,cut)
    for t in range(cut,stop):
        state,_,end,timeout,_=app.step(controls[t-cut:t-cut+1].clone())
        if end.any() or timeout.any():raise RuntimeError('unexpected episode reset')
        live=current(e,state['policy'])
        (warm if t<entry-16 else trial).append(live)
    assert len(warm)==entry-cut-16 and len(trial)==96
    # The first decision changes the command at entry-15. Observe the complete
    # untouched prefix first, with no measured contact in its first 12 steps.
    pre=[gap(expected(x,u,t),r)for t,r in enumerate(warm,cut+1)]
    def held(r):
        return bool(.85<r['g']<1.665 and np.linalg.norm(r['offset']-reference['offset'])<.035)
    valid=bool(all(held(r)for r in warm) and not any(r['hit']for r in warm[:12]))
    before=warm[-1]
    contacts=[in_y_contact(r,center) for r in trial[16:]]
    grip=all(held(r)for r in trial)
    rel=gap(expected(x,u,entry-16),before)
    # Track the physical outcome even when a reset fails a diagnostic.
    record.update(valid=valid,grip=grip,success=bool(valid and grip and streak(contacts)>=25),
                  free_hits=sum(bool(r['hit'])for r in warm[:12]),before=rel,
                  before_sponge=before['x'].tolist(),before_wrist=before['w'].tolist(),
                  before_grip=before['g'],peak_free_rel_mm=float(max(v['rel_mm']for v in pre)),
                  longest=streak(contacts),hits=sum(contacts),contact=''.join(str(int(v))for v in contacts),
                  approach_grip=all(held(r)for r in warm),
                  trace=[[*(r['w'].tolist()),*(r['x'].tolist()),float(r['g']),int(r['hit'])]for r in trial])
    return record

def main():
    spec=json.loads((DIR/'trial.json').read_text())
    assert DIR==here and spec['category']=='assisted_dense_train' and spec['revision']==REVISION
    assert spec['split']=='train' and len(spec['cases'])==16
    assert len({r['sha256']for r in spec['cases']})==16
    assert all(r['episode']!=103 for r in spec['cases'])
    cfg=load_eval_config(str(DIR/'local-scene.json'))
    app=factory.make_env(cfg,factory.app_launcher_args)
    report=dict(purpose='assisted training interventions only',source=spec,rows=[],completed=False)
    try:
        e=app.unwrapped
        assert e.num_envs==1 and abs(e.step_dt-.02)<1e-8 and e.action_manager.total_action_dim==19
        assert 'pairwise_contact__spongebody__chamber'in e.scene.sensors
        app.reset()
        start=time.monotonic()
        for iteration,r in enumerate(spec['cases']):
            data=read_demo(r)
            for repeat in range(2):
                for arm in order(r['episode'],repeat):
                    row=execute(app,data,r,arm,repeat)
                    row['elapsed']=time.monotonic()-start
                    report['rows'].append(row)
                    write(report)
                    print('held trial',iteration,r['episode'],repeat,arm,'valid',row['valid'],
                          'held',row['grip'],'longest',row['longest'],'elapsed',round(row['elapsed'],1),flush=True)
            del data
        assert len(report['rows'])==64
        report['completed']=True
        write(report)
        print('finished',len(report['rows']),flush=True)
    finally:
        app.close()
        factory.simulation_app.close()

if __name__=='__main__':main()
