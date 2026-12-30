"""Assisted placement diagnostics. No results from this harness enter autonomous totals."""
from finish_policy import Specialist,torch,CAMS,np,Release,decode,wheels,ROOT
from finish_data import phases,load,record
from front_data import state,odom
from carry_data import arm_state
from benchmark import run
from heading_trace import Record
import json,os,sys
class Probe:
    def __init__(self,a,cut,g,pair):
        self.prefix=torch.from_numpy(a[:cut]).float()
        self.g=g;self.cmd=[]
        self.gate=Release()
        self.policy=Specialist(pair)
        self.release=None
        self.history=[]
    @torch.inference_mode()
    def predict(self,obs):
        t=4*len(self.cmd)
        raw=torch.tensor(obs['joint_pos']).float()[None]
        arm=arm_state(raw)[0,3:6].numpy()
        angle=float(obs['gripper_pos'][1])
        self.history.append([t,angle,*arm])
        if hasattr(self,'rim') and t>=self.g:self.rim.observe(raw[0].numpy(),angle)
        if t<len(self.prefix):
            out=self.prefix[t:t+4]
            if t>=self.g:self.gate.peak=max(self.gate.peak or float(arm[2]),float(arm[2]))
        elif self.release is None:
            a=torch.cat(self.cmd)[self.g:]
            b=state(odom(a),torch.tensor([len(a)]))
            y,flag,drop,grab,view=self.policy.infer(obs,raw,a[-1:])
            vel=torch.where(flag[:,2:]>0,0.,y[:,18:21]).clamp(-2.,2.)
            grip=torch.where(flag[:,:2]>0,-1.,1.)
            prob=max(drop,float((-flag[0,1]).sigmoid()))
            if hasattr(self,'align'):
                prob=self.align.correct(obs[CAMS[0]],a,y,vel,prob,arm)
            if hasattr(self,'rim'):
                prob=self.rim.correct(obs[CAMS[0]],raw[0].numpy(),a,y,vel,prob)
            ready=self.gate.update(angle,arm,[t,prob,*b[0,:3].tolist(),*vel[0].tolist(),*y[0,3:6].tolist()])
            grip[:,1]=1. if ready else -1.
            if ready:
                self.release=t
                print('Assisted release',t,flush=True)
            out=decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0)
        else:
            if hasattr(self,'post_model'):self.policy=self.post_model
            out=self.policy.post(obs,raw,self.cmd[-1][-1:],t,self.release)
        assert torch.isfinite(out).all()
        self.cmd.append(out[:4].clone())
        return out.numpy()
def trial(i,batch):
    scene=None
    if batch=='a1':
        ep=[1,68,377,1][i%4]
        assert record(ep)['split']=='train'
        _,a,_=load(ep)
        g,r,u,v=phases(a)
        cut=4*((r-(24 if i%4==3 else 60))//4)
        assert g<cut<r
    elif batch in ('a2','a3','a4','a5','a6'):
        # Assisted replay of commands from two earlier learned pickups. All new
        # actions beyond the cut are predicted solely from public observations.
        if i%4<2 or batch=='a6':
            ep='demo68_then_learned_wrist'
            _,prefix,_=load(68)
            prior=np.load('out/contact-policy/results/alltrain-wrist-27-68-84121/trace.npz')['cmd']
            a=np.concatenate([prefix[:640],prior])
            g=660;cut=880 if i%4==0 else 836
        else:
            from grip_validation import done,folder
            rec=done('guardedC10')[7]
            ep='C10-7';scene=rec['scene_seed']
            a=np.load(folder(rec)/'trace.npz')['cmd']
            g=rec['grasp_tick'];cut=1168 if i%4==2 else 1100
        if batch in ('a3','a4','a5','a6'):cut=836 if i%4<2 else 956
        if batch=='a5' and i%4==2:
            rec=done('guardedC16')[0]
            ep='C16-0';scene=rec['scene_seed']
            a=np.load(folder(rec)/'trace.npz')['cmd']
            g=rec['grasp_tick'];cut=1084
        if batch=='a6':cut=836
        assert np.all(a[g:cut,15]<0)
    else:raise ValueError(batch)
    pair=1 if i<4 else 3
    if batch in ('a4','a5','a6'):pair=3
    m=Probe(a,cut,g,pair)
    if batch=='a4':
        from rim_policy import Rim,RimRelease
        m.rim=Rim(i%2==1,i>=4)
        m.gate=RimRelease()
        m.policy.enable_next=False
    if batch=='a6':
        from rim_policy import Rim,RimRelease
        from seat_guard import Seated
        from sponge_follow import Sponge
        m.gate=RimRelease()
        m.rim=Rim(i%2==1,False)
        m.post_pair=3
        m.post_model=m.policy
        m.post_model.seat=Seated()
        m.post_model.enable_next=True
        m.post_model.sponge=Sponge(i%4<2,i<4)
    if batch=='a5':
        from rim_follow import VisualFinish,RimRelease,Rim
        from seat_guard import Seated
        m.gate=RimRelease()
        m.rim=VisualFinish(True,False) if i%4==2 else Rim(i%4!=0,i%4==3)
        m.post_pair=3 if i<4 else 1
        m.post_model=m.policy if m.post_pair==3 else Specialist(m.post_pair)
        m.post_model.seat=Seated()
        m.post_model.enable_next=True
    if batch=='a3':
        from tray_target import Feedback
        m.align=Feedback('fit' if i%2==0 else 'grasp')
        m.policy.enable_next=False
    folder=ROOT/'assisted'/f'{batch}-{i}-{os.environ["SLURM_JOB_ID"]}'
    folder.mkdir(parents=True)
    p=Record(m)
    res=run(p,folder/'run',4,cut+(820 if batch in ('a5','a6') else 480),rate=50,local_scene_seed=scene)
    p.save(folder/'robot.npz',4)
    events=list(map(json.loads,next(folder.rglob('events.jsonl')).open()))
    scores={e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    cmd=torch.cat(m.cmd).numpy()[:res['steps']]
    sent=np.array([e['values'] for e in events if e['type']=='action'])
    assert np.allclose(sent,cmd,rtol=1e-5,atol=1e-5)
    h=np.array(m.history)
    np.savez(folder/'trace.npz',cmd=cmd,history=h,gate=np.array(m.gate.log),post=np.array(m.policy.log))
    valid=all(scores.get(k,1e6)<cut/50 for k in ('1b_lid_stable_open','2_part_lifted_1cm')) and all(.85<q<1.665 for q in h[cut//4-2:cut//4+1,1])
    allow=m.policy.allow_tick
    close=m.policy.close_tick
    assert close is None or (m.release is not None and m.release<allow<=close)
    result=dict(assisted=True,scene=scene,ep=ep,cut=cut,pair=pair,trial=i,plausible_start=bool(valid),scores=scores,release_tick=m.release,permit=allow,next_grip=close,early=allow is not None and scores.get('3_part_in_box_stable',1e6)>allow/50,lost=m.gate.dropped)
    if hasattr(m,'align'):
        np.save(folder/'alignment.npy',np.asarray(m.align.log))
        result.update(rotation=m.align.rotation)
    if hasattr(m,'rim'):
        np.save(folder/'rim.npy',np.asarray(m.rim.log))
        result.update(rotation=m.rim.rotation,observations=len(m.rim.log))
    if hasattr(m,'post_model'):
        np.save(folder/'seat-evidence.npy',np.asarray(m.post_model.seat.log))
        result.update(post_pair=m.post_pair,steps=res['steps'])
        if hasattr(m.post_model,'sponge'):
            np.save(folder/'approach-sponge.npy',np.asarray(m.post_model.sponge.history))
            np.save(folder/'sponge-control.npy',np.asarray(m.post_model.sponge.log))
            result.update(sponge_method=m.post_model.sponge.variant)
        if allow is not None:
            assert m.release is not None and allow>=m.release+104
            assert np.all(cmd[m.release:allow,15]>0)
        if close is not None:assert np.all(cmd[m.release:close,15]>0)
    print(result)
    (folder/'summary.tmp').write_text(json.dumps(result,indent=2))
    (folder/'summary.tmp').replace(folder/'summary.json')
if __name__=='__main__':trial(int(os.environ['SLURM_ARRAY_TASK_ID']),sys.argv[1])
