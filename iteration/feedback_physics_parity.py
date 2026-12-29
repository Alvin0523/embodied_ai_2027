"""Assisted local physics parity only. No policy inference, score, labels or intervention.

An accepted 20-channel action stream drives an isolated unmodified development
scene. The forward comparison is against a live uninterrupted continuation.
Training is disallowed on this development trace. Never import from a participant.
"""
import os,json,hashlib
from pathlib import Path
BASE=Path(os.environ['GALBOT_TRAIN_ROOT']).resolve()
DIR=Path(os.environ['GALBOT_CONTACT_PARITY']).resolve()
assert DIR.parent==BASE/'out/recheck/contact-parity' and __debug__
os.environ['ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA']='0.1'
from robofinals.applications.eval.entrypoints import env_server as factory
from robofinals.distributed.eval_config import load_eval_config
from robofinals.utils.isaac_data_compat import as_torch
import numpy as np
import torch

TARGETS={'pos':'position','vel':'velocity','effort':'effort'}
CAMS=('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb')
EPS=.0002
SPAN=48

def arr(v):return as_torch(v).detach().clone()
def tree(data):
    if isinstance(data,dict):return {k:tree(v)for k,v in data.items()}
    return arr(data)
def source(env):return tree(env.scene.get_state(is_relative=True))
def drives(env):
    return {k:{key:arr(getattr(a.data,'joint_'+key+'_target'))for key in TARGETS}
            for k,a in env.scene.articulations.items() if getattr(a,'num_joints',0)>0}
def maximum(a,b):
    assert a.shape==b.shape and torch.isfinite(b).all()
    return float((a-b).abs().max()) if a.numel() else 0.

def acquire(env,obs,previous):
    am=env.action_manager
    term=am.get_term('base_velocity_action')
    assert 'robot' in env.scene.articulations
    return dict(state=source(env),drives=drives(env),last=previous.clone(),action=arr(am.action),prev=arr(am.prev_action),
                raw=arr(term.raw_actions),processed=arr(term.processed_actions),public=tree(obs))

def restore(app,record,augment):
    e=app.unwrapped
    app.reset_to(tree(record['state']),env_ids=None,is_relative=True)
    if augment:
        am=e.action_manager
        term=am.get_term('base_velocity_action')
        am.action.copy_(record['prev'])
        with term.adapt_full_action(record['last'].clone()) as normalized:
            am.process_action(normalized)
        # Restore every drive, including the implicit gripper targets.
        ids=torch.arange(e.num_envs,device=e.device,dtype=torch.int32)
        for name,targets in record['drives'].items():
            a=e.scene.articulations[name]
            for key,v in targets.items():
                setter=getattr(a,'set_joint_'+TARGETS[key]+'_target_index')
                setter(target=v.clone(),env_ids=ids)
        e.scene.write_data_to_sim()
    e.sim.forward()
    e.sim.render()
    for sensor in e.scene.sensors.values():
        sensor.update(e.step_dt,force_recompute=True)
    return e.observation_manager.compute(update_history=False)['policy']

def check(env,initial,obs):
    actual=acquire(env,obs,initial['last'])
    result={}
    for channel in ('action','prev','raw','processed'):
        result[channel]=maximum(initial[channel],actual[channel])
    result['targets']=max(maximum(v,actual['drives'][name][k]) for name,targets in initial['drives'].items()
                        for k,v in targets.items())
    for kind,objects in initial['state'].items():
        for name,fields in objects.items():
            for k,v in fields.items():
                y=actual['state'][kind][name][k]
                if k=='root_pose':
                    sign=torch.where((v[:,3:7]*y[:,3:7]).sum(-1,keepdim=True)<0,-1.,1.)
                    y[:,3:7]*=sign
                result[k]=max(result.get(k,0.),maximum(v,y))
    for k in ('joint_pos','joint_vel','eef_pos','eef_quat','gripper_pos','actions'):
        a=initial['public'][k];b=actual['public'][k]
        if k=='eef_quat':b*=torch.where((a*b).sum(-1,keepdim=True)<0,-1.,1.)
        result['public_'+k]=maximum(a,b)
    images={}
    for k in CAMS:
        a=initial['public'][k];b=actual['public'][k]
        assert a.shape==b.shape and b.ndim==4
        images[k]=dict(span=int(b.max())-int(b.min()),mae=float((a.float()-b.float()).abs().mean()))
    def bound(k):
        if k in ('action','prev','raw','processed','targets','public_actions'):return 2.e-6
        return .002 if 'vel'in k else EPS
    bad=[k for k,v in result.items()if v>bound(k)]
    return dict(residuals=result,images=images,failed=bad,strict=not bad and all(a['span']>16 for a in images.values()))

def reading(e,obs):
    from robofinals.utils.object_utils import check_declared_contact_sensor
    sponge=as_torch(e.scene.get_state(is_relative=True)['rigid_object']['spongebody']['root_pose'])[0].cpu().numpy().copy()
    contact=bool(check_declared_contact_sensor(e,('spongebody','chamber'))[0])
    def hand(k):return as_torch(obs[k])[0,1].detach().cpu().numpy().copy()
    wrist,rot=hand('eef_pos'),hand('eef_quat')
    # The participant wrist quaternions use xyzw order.
    u=rot[:3];delta=sponge[:3]-wrist
    offset=delta+2*np.cross(u,np.cross(u,delta)-float(rot[3])*delta)
    return dict(x=sponge[:3],r=sponge[3:7],w=wrist,a=rot,offset=offset,g=float(hand('gripper_pos')),hit=contact)
def angle(a,b):
    a=a.astype(float);b=b.astype(float)
    x=abs(a@b)/(np.linalg.norm(a)*np.linalg.norm(b))
    return float(2*np.arccos(np.clip(x,0.,1.))*180./np.pi)
def compare_run(uninterrupted,resumed):
    assert len(uninterrupted)==len(resumed)==SPAN
    points=[]
    for a,b in zip(uninterrupted,resumed):
        points.append(dict(rel_mm=float(np.linalg.norm(a['offset']-b['offset'])*1e3),
            sponge_mm=float(np.linalg.norm(a['x']-b['x'])*1e3),
            wrist_mm=float(np.linalg.norm(a['w']-b['w'])*1e3),
            # Bound wrist-relative angular drift by the sum of two rotations.
            bound_deg=angle(a['r'],b['r'])+angle(a['a'],b['a']),
            jaw_error=abs(a['g']-b['g']),retained=bool(.85<b['g']<1.665 and
                np.linalg.norm(b['offset']-uninterrupted[0]['offset'])<.035)))
    peak={key:max(r[key]for r in points)for key in points[0]if key!='retained'}
    hit=lambda z:next((i+1 for i,v in enumerate(z)if v['hit']),None)
    x=hit(uninterrupted);y=hit(resumed)
    contact_ok=(x==y or x is not None and y is not None and abs(x-y)<=4)
    passed=all(r['retained'] for r in points) and peak['rel_mm']<=3. and peak['bound_deg']<=2. and peak['jaw_error']<.030 and contact_ok
    def bits(rows):return ''.join('1' if z['hit'] else '0' for z in rows)
    def drift(s,t):
        spans=[j for j,c in enumerate(t) if c=='1']
        return max([min([abs(i-j)for j in spans],default=SPAN)for i,c in enumerate(s) if c=='1'],default=0)
    before,after=bits(uninterrupted),bits(resumed)
    delta=max(drift(before,after),drift(after,before))
    gaps=sum(a!=b for a,b in zip(before,after))
    retained=all(.85<a['g']<1.665 and np.linalg.norm(a['offset']-uninterrupted[0]['offset'])<.035 for a in uninterrupted)
    return dict(steps={i:points[i-1]for i in [1,4,16,48]},peak=peak,reference_hit=x,restored_hit=y,
                contact_divergences=gaps,matched=bool(passed),reference_bits=before,restored_bits=after,
                symmetric_shift=delta,reference_retained=bool(retained),
                sustained_match=delta<=4 and gaps<=4 and abs(before.count('1')-after.count('1'))<=4)

def admit(tick,stats,r):
    # The sensor only names a pair. Contact here does not identify a wall.
    # Reject a lost reference grasp, a non-contact reference in a loaded
    # case, or a brief coincident first touch followed by a different dwell.
    n={1232:0,1984:8,2040:1,2244:8}[tick]
    count=r['reference_bits'].count('1')
    eligible=r['reference_retained'] and (count>=n if n else not count)
    absolute=r['peak']['sponge_mm']<=4. and r['peak']['wrist_mm']<=4.
    oks=stats['strict'] and eligible and r['matched'] and r['sustained_match'] and absolute
    return dict(eligible=bool(eligible),admitted=bool(oks))

def write(report):
    tmp=DIR/'evidence.tmp'
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
    tmp.replace(DIR/'evidence.json')
def main():
    cfg=load_eval_config(str(DIR/'local-scene.json'))
    spec=json.loads((DIR/'trial.json').read_text())
    file=DIR/'commands.npy'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==spec['sha256']
    cmd=torch.from_numpy(np.load(file,allow_pickle=False))
    cuts=spec['cuts']
    assert cmd.shape==(max(cuts)+SPAN,20) and torch.isfinite(cmd).all()
    app=factory.make_env(cfg,factory.app_launcher_args)
    try:
        e=app.unwrapped
        assert e.num_envs==1 and abs(e.step_dt-.02)<1.e-8 and e.action_manager.total_action_dim==19
        assert 'pairwise_contact__spongebody__chamber' in e.scene.sensors
        obs=app.reset()[0]['policy']
        initial=reading(e,obs)
        refs={t:[] for t in cuts};records={}
        rpt=dict(purpose='development physics parity only',source=spec,held={},cases=[])
        def step(t):
            obs,_,end,timeout,_=app.step(cmd[t:t+1].clone())
            assert not end.any()and not timeout.any()
            return obs['policy']
        for t in range(len(cmd)):
            if t in cuts:
                records[t]=acquire(e,obs,cmd[t-1:t])
                rec=records[t]
                assert 'robot'in rec['drives']
                a=reading(e,obs)
                h=float(a['x'][2]-initial['x'][2])
                held=bool(.85<a['g']<1.665 and .115<np.linalg.norm(a['offset'])<.365)
                rpt['held'][t]=dict(jaw=a['g'],offset=a['offset'].tolist(),rise=h,valid=held)
                write(rpt)
                print('cut',t,held,a['g'],h,a['offset'],flush=True)
                if t==cuts[0]and(not held or h<.035):
                    rpt['halt']='initial grasp did not reproduce'
                    write(rpt)
                    return
            obs=step(t)
            for k in cuts:
                if k<=t<k+SPAN:refs[k].append(reading(e,obs))
            if (t+1)%250==0:print('uninterrupted',t+1,flush=True)
        for repeat in range(3):
            for t in cuts:
                if not rpt['held'][t]['valid']:continue
                for augment in ([False,True]if repeat%2==0 else[True,False]):
                    obs=restore(app,records[t],augment)
                    stats=check(e,records[t],obs)
                    branch=[reading(e,step(i)) for i in range(t,t+SPAN)]
                    result=compare_run(refs[t],branch)
                    result.update(repeat=repeat,augmented=augment,tick=t,initial=stats,**admit(t,stats,result))
                    rpt['cases'].append(result)
                    write(rpt)
                    print('branch',repeat,t,augment,stats['failed'],result['peak'],result['matched'],flush=True)
        best=[r for r in rpt['cases'] if r['augmented']]
        rpt['all_augmented_match']=len(best)==3*len(cuts) and all(r['admitted'] for r in best)
        write(rpt)
        print('parity done',len(rpt['cases']),rpt['all_augmented_match'],flush=True)
    finally:
        app.close()
        factory.simulation_app.close()
if __name__=='__main__':main()
