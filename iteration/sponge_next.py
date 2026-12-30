"""Assisted continuation after a recorded release with the live camera interlock."""
from finish_policy import Specialist,ROOT,CAMS,np,torch
from seat_guard import Seated
from sponge_follow import Sponge
from heading_trace import Record
from benchmark import run
from confirm_watch import read,atomic,S
from sponge_audit import evidence
from mv_schedule import pending
from pathlib import Path
import json,os,sys
def raise_for_view(a,previous,released,angle):
    if angle>=.45 or previous[15]<=0:return a
    high=float(released[9])+.21
    z=float(previous[9])
    if z>=high or z<float(released[9])+.06:return a
    out=a.copy()
    out[:,7:14]=previous[7:14]
    out[:,9]=min(z+.005,high)
    out[:,16:]=0.
    return out

class After:
    def __init__(self,commands,release,use_servo):
        self.release=release
        self.clear_view=False
        self.prefix=commands[:release+4]
        self.cmd=[]
        self.policy=Specialist(3)
        self.policy.seat=Seated()
        self.policy.sponge=Sponge(True,True)
        self.policy.sponge.corrections=[]
        if use_servo:
            self.policy.sponge.servo=np.load(ROOT/'sponge-servo.npz')['fit']
    @torch.inference_mode()
    def predict(self,obs):
        t=len(self.cmd)*4
        if t<len(self.prefix):a=self.prefix[t:t+4].copy()
        else:
            q=torch.tensor(obs['joint_pos']).float()[None]
            prev=torch.from_numpy(self.cmd[-1][-1:]).float()
            a=self.policy.post(obs,q,prev,t,self.release).numpy()[:4].copy()
            if self.policy.allow_tick is None:
                assert (a[:,15]>0).all()
                if self.clear_view and self.policy.opened>=12 and t-self.release>=100:
                    # After the initial learned withdrawal, try a higher observation.
                    # Hold the base and XY position. Never lower a wrist or override
                    # a successful visual confirmation. Use only measured finger state
                    # and wrist commands. No simulator score or object state.
                    a=raise_for_view(a,self.cmd[-1][-1],self.prefix[-1],float(obs['gripper_pos'][1]))
        assert np.isfinite(a).all()
        self.cmd.append(a)
        return a
def trial(i,sources):
    assert pending()
    spec=read(ROOT/(sources+'.json'))[i]
    src=Path(spec['src'])
    r=read(src/'summary.json')
    seed=r.get('scene_seed',r.get('scene'))
    release=r['release_tick']
    assert release and release%4==0 and r['scores']['3_part_in_box_stable']>=release/50
    with np.load(src/'trace.npz') as z:commands=z['cmd'].astype('f')
    assert (commands[release:release+4,15]>0).all() and commands[release-1,15]<0
    folder=ROOT/'assisted'/f"{sources}-{i}-{os.environ['SLURM_JOB_ID']}"
    folder.mkdir(parents=True)
    m=After(commands,release,spec['servo'])
    if spec.get('clear_view'):
        assert sources=='a12'
        m.clear_view=True
    if spec.get('angle_seed'):
        from sponge_wrist_axis import WristCorrection
        assert sources=='a11'
        m.policy.sponge.wrist_angle=WristCorrection(spec['angle_seed'])
    if spec.get('rotated_hint'):
        assert sources in ('a8','a9')
        m.policy.seat=Seated(rotated_hint=True)
    if spec.get('axis'):
        from sponge_axis import Axis
        assert sources=='a9'
        m.policy.sponge.axis=Axis()
    policy=Record(m)
    steps=release+1040
    res=run(policy,folder/'run',4,steps,rate=50,local_scene_seed=seed)
    policy.save(folder/'robot.npz',4)
    events=[json.loads(v) for v in next(folder.rglob('events.jsonl')).read_text().splitlines()]
    hits={e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    sent=np.array([e['values'] for e in events if e['type']=='action'])
    cmd=np.concatenate(m.cmd)[:res['steps']]
    assert np.allclose(sent,cmd,rtol=1e-5,atol=1e-5)
    p=m.policy
    permit=p.allow_tick;close=p.close_tick
    box=hits.get('3_part_in_box_stable')
    valid=box is not None and release/50<=box and hits.get('1b_lid_stable_open',1e6)<hits.get('2_part_lifted_1cm',-1)<release/50
    if close is not None:assert permit is not None and permit>=release+104 and close>=permit
    assert (cmd[release:close,15]>0).all()
    np.savez(folder/'trace.npz',cmd=cmd,post=np.array(p.log))
    for name,v in [('seat-evidence',p.seat.log),('approach-sponge',p.sponge.history),('sponge-control',p.sponge.log),('corrections',p.sponge.corrections)]:
        np.save(folder/(name+'.npy'),np.asarray(v))
    result=dict(assisted=True,scene=seed,ep=spec['name'],source=spec['src'],cut=release+4,release_tick=release,trial=i,
            steps=res['steps'],pair=3,post_pair=3,permit=permit,next_grip=close,plausible_start=bool(valid),
            scores=hits,lost=False,early=permit is not None and (box is None or permit/50<box),
            sponge_method='wrist-servo' if spec['servo'] else 'aligned-central',corrections=len(p.sponge.corrections))
    if sources=='a12':
        result['clear_view']=bool(spec.get('clear_view'))
        if m.clear_view:result['sponge_method']+=' + higher view'
    if spec.get('rotated_hint'):
        result['sponge_method']+=' + rotated'
    if spec.get('axis'):result['sponge_method']+=' + axis'
    if spec.get('angle_seed'):
        hist=m.policy.sponge.wrist_angle.log
        np.save(folder/'wrist-angle.npy',np.array(hist))
        result.update(angle_seed=spec['angle_seed'],angle_updates=sum(a[-1] for a in hist),sponge_method='wrist-angle')
    result['sponge_evidence']=evidence(result,folder)
    atomic(folder/'summary.json',json.dumps(result,indent=2))
    print(result,flush=True)
if __name__=='__main__':trial(int(os.environ['SLURM_ARRAY_TASK_ID']),sys.argv[1])
