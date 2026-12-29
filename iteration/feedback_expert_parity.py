"""Assisted diagnostic of training demonstration 103 in a participant-format scene.

No participant or task scorer is connected. Control inputs come from the training
dataset and must never be counted as a policy. All times are 50 Hz action rows.
"""
from pathlib import Path
import hashlib,json,time,sys
here=Path(__file__).resolve().parent
helper=here/'feedback_physics_parity.py'
assert hashlib.sha256(helper.read_bytes()).hexdigest()=='REPLACE_HELPER_SHA256'
sys.path.insert(0,str(here))
from feedback_physics_parity import (
    BASE,DIR,SPAN,factory,torch,np,as_torch,load_eval_config,TARGETS,CAMS,reading,maximum,angle,compare_run)
import h5py

def write(report):
    stage=DIR/'evidence.tmp'
    stage.write_text(json.dumps(report,indent=2,allow_nan=False))
    stage.replace(DIR/'evidence.json')

def arrays(d):
    # State[t-1] is recorded AFTER action[t-1]. Obs[t] is recorded BEFORE action[t].
    values={}
    def visit(k,v):
        if isinstance(v,h5py.Dataset):values[k]=v[()]
    d['initial_state'].visititems(visit)
    assert len(values)==16
    refs={k:np.concatenate((x,d['states/'+k][()]),axis=0)for k,x in values.items()}
    assert all(len(v)==4813 and np.isfinite(v).all()for v in refs.values())
    public={k:d['obs/'+k][()]for k in ('eef_pos','eef_quat','actions')}
    assert np.array_equal(public['actions'][1:],d['actions'][:-1])
    target={k:d['joint_targets/joint_'+k+'_target'][()].reshape(-1,4,77)[:,-1].copy()for k in TARGETS}
    return refs,public,target,torch.from_numpy(d['actions'][()])

def expected(x,u,t):
    s=x['rigid_object/spongebody/root_pose'][t]
    w=u['eef_pos'][t,1]
    a=u['eef_quat'][t,1]
    # Right drive angle is q69. Legacy gripper_pos[1] mirrored another joint.
    g=float(x['articulation/robot/joint_position'][t,69])
    v=a[:3];d=s[:3]-w
    offset=d+2*np.cross(v,np.cross(v,d)-float(a[3])*d)
    return dict(x=s[:3],r=s[3:7],w=w,a=a,g=g,offset=offset,hit=False)

def current(e,obs):
    row=reading(e,obs)
    row['g']=float(as_torch(e.scene.articulations['robot'].data.joint_pos)[0,69])
    return row

def gap(a,b):
    return dict(wrist_mm=float(1000*np.linalg.norm(a['w']-b['w'])),
                sponge_mm=float(1000*np.linalg.norm(a['x']-b['x'])),
                rel_mm=float(1000*np.linalg.norm(a['offset']-b['offset'])),
                jaw_error=abs(a['g']-b['g']),bound_deg=angle(a['r'],b['r'])+angle(a['a'],b['a']))

def reset_at(app,data,t,augmented):
    e=app.unwrapped
    x,u,drives,cmd=data
    ref={}
    for k,v in x.items():
        family,name,field=k.split('/')
        ref.setdefault(family,{}).setdefault(name,{})[field]=torch.as_tensor(v[t:t+1].copy(),device=e.device)
    app.reset_to(ref,env_ids=None,is_relative=False)
    residual={}
    if augmented:
        am=e.action_manager
        term=am.get_term('base_velocity_action')
        assert t>=2
        for i in (t-2,t-1):
            with term.adapt_full_action(cmd[i:i+1].clone())as a:
                am.process_action(a)
                residual['input'+str(i-t)]=maximum(a,as_torch(am.action))
        asset=e.scene.articulations['robot']
        ids=torch.arange(1,device=e.device,dtype=torch.int32)
        for key,arr in drives.items():
            vals=torch.as_tensor(arr[t-1:t].copy(),device=e.device)
            setter=getattr(asset,'set_joint_'+TARGETS[key]+'_target_index')
            setter(target=vals.clone(),env_ids=ids)
        e.scene.write_data_to_sim()
        for key,arr in drives.items():
            vals=torch.as_tensor(arr[t-1:t].copy(),device=e.device)
            residual['drive_'+key]=maximum(vals,as_torch(getattr(asset.data,'joint_'+key+'_target')))
    e.sim.forward()
    e.sim.render()
    for sensor in e.scene.sensors.values():sensor.update(e.step_dt,force_recompute=True)
    obs=e.observation_manager.compute(update_history=False)['policy']
    live=e.scene.get_state(is_relative=False)
    for k,v in x.items():
        family,name,field=k.split('/')
        a=torch.as_tensor(v[t:t+1],device=e.device)
        b=as_torch(live[family][name][field]).detach().clone()
        if field=='root_pose'and float((a[:,3:]*b[:,3:]).sum())<0:b[:,3:]*=-1
        residual[k]=maximum(a,b)
    dx=gap(expected(x,u,t),current(e,obs))
    span={k:int(as_torch(obs[k]).max())-int(as_torch(obs[k]).min())for k in CAMS}
    def bound(k):
        if k.startswith(('drive','input')):return 2.e-6
        return .002 if 'vel'in k else .0002
    bad={k:v for k,v in residual.items() if v>bound(k)}
    ok=not bad and min(span.values())>16 and dx['wrist_mm']<.5 and dx['bound_deg']<.10
    return obs,dict(strict=bool(ok),failed=bad,errors=residual,span=span,initial_delta=dx)

def main():
    spec=json.loads((DIR/'trial.json').read_text())
    assert spec['split']=='train'and spec['span']==SPAN and spec['category']=='assisted_expert_parity'
    file=BASE/spec['source']
    assert file==BASE/'out/recheck/generalist-train-original/103/galbot_success.hdf5'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==spec['sha256']
    with h5py.File(file)as f:
        data=arrays(f['data/demo_0'])
    x,u,_,cmd=data
    cfg=load_eval_config(str(DIR/'local-scene.json'))
    app=factory.make_env(cfg,factory.app_launcher_args)
    report=dict(purpose='assisted expert calibration only',source=spec,cases=[],continuous=[])
    try:
        e=app.unwrapped
        assert e.num_envs==1 and abs(e.step_dt-.02)<1e-8 and e.action_manager.total_action_dim==19
        assert 'pairwise_contact__spongebody__chamber'in e.scene.sensors
        def step(t):
            obs,_,end,timeout,_=app.step(cmd[t:t+1].clone())
            if end.any() or timeout.any():raise RuntimeError('unexpected episode reset')
            return obs['policy']
        app.reset()
        start=time.monotonic()
        for repeat in range(3):
            for at in spec['cuts']:
                for augmented in ([True,False]if repeat==0 else [True]):
                    obs,initial=reset_at(app,data,at,augmented)
                    reference=[expected(x,u,i)for i in range(at+1,at+SPAN+1)]
                    live=[current(e,step(i))for i in range(at,at+SPAN)]
                    errors=[gap(a,b) for a,b in zip(reference,live)]
                    peak={k:max(row[k] for row in errors)for k in errors[0]}
                    held=all(.85<r['g']<1.665 and np.linalg.norm(r['offset']-reference[0]['offset'])<.035 for r in live)
                    stable=initial['strict'] and held and peak['rel_mm']<=3 and peak['wrist_mm']<=4 and peak['sponge_mm']<=4 and peak['bound_deg']<=2 and peak['jaw_error']<.03
                    hits=''.join('1'if r['hit']else'0'for r in live)
                    row=dict(at=at,repeat=repeat,augmented=augmented,initial=initial,held=bool(held),drift_pass=bool(stable),
                             elapsed=time.monotonic()-start,peak=peak,contact_bits=hits,
                             steps={i:errors[i-1]for i in [1,4,16,48]})
                    report['cases'].append(row)
                    write(report)
                    print('cut',at,repeat,augmented,'initial',initial['strict'],'held',held,
                          'drift',stable,'hits',hits.count('1'),'peak',peak,flush=True)
        # Contact labels are not in the archive. Kinematics alone cannot certify a reset.
        obs,initial=reset_at(app,data,0,False)
        report['begin']=initial
        write(report)
        start=time.monotonic()
        refz=float(x['rigid_object/spongebody/root_pose'][0,2])
        for t in range(3136):
            obs=step(t)
            n=t+1
            if n not in (1,50,300,600,900,1200,1250,1307,1350,1396,1444,1489,1537,2000,2500,2976,3024,3088,3136):continue
            live=current(e,obs)
            dx=gap(expected(x,u,n),live)
            rise=float(live['x'][2])-refz
            held=bool(.85<live['g']<1.665 and np.linalg.norm(live['offset'])<.365 and rise>.035)
            report['continuous'].append(dict(step=n,rise=rise,held=held,g=live['g'],gap=dx,
                                             elapsed=time.monotonic()-start))
            write(report)
            print('prefix',n,'held',held,'rise',round(rise,4),'gap_mm',round(dx['sponge_mm'],4),flush=True)
            if n==1396 and not held:
                report['halt']='uninterrupted raw prefix did not retain the sponge'
                break
        report['completed']=True
        write(report)
        print('done',len(report['cases']),sum(x['drift_pass']for x in report['cases']),flush=True)
    finally:
        app.close()
        factory.simulation_app.close()
if __name__=='__main__':main()
