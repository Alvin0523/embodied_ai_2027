"""High-grip wrist stall recovery using measured tip and base, before making contact."""
import json
from pathlib import Path
from hybrid_wipe import _measured,_fresh,np
from night_wipe_shift import drive
from scipy.spatial.transform import Rotation

FIT=Path('out/recheck/field/entry-pose-v1.json')

def drive_step(forward,desired,distance,xy,tilt):
    # Keep the sponge approximately fixed over the chamber. Only return to
    # the demonstrated band if the arm is over-extended along the heading.
    if abs(xy)>.022 or tilt>.46 or distance>.049:return 0.
    error=min(float(forward-desired),.047-float(distance))
    return float(np.clip(1.85*error,0.,.036)) if error>.004 else 0.

def install(agent,mode):
    fit=json.loads(FIT.read_text())
    assert fit['split']=='train' and fit['qualifying']==323
    ref=fit['forward_m'][1]
    assert .4<ref<.53 and mode in ('swing','flex')
    nominal=agent.target.copy()
    old=agent._turn
    agent.stall=0
    agent.initial_root=None
    agent.turn_feedback=[]
    agent.motor_shift=0.
    def step(obs,prev,sample):
        # The existing grip, clearance and tracking tests are inviolable.
        # Request a small correction only after continued physical lag.
        cmd=old(obs,prev,sample)
        if not agent.turning or agent.failed is not None or not agent.shaft_log:return cmd
        check=agent.shaft_log[-1]
        tip,wrist,root,frame=_measured(obs)
        if agent.initial_root is None:agent.initial_root=root.copy()
        separation=float(np.linalg.norm(root[:2]-agent.initial_root[:2]))
        xy=float(np.linalg.norm(tip[1,:2]-agent.center))
        obs_roll=frame.T@(Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.])
        error=float(np.arctan2(obs_roll[:,2]@nominal,obs_roll[:,1]@nominal))
        loaded=_fresh(sample) and agent.gate.retained() and abs(sample['angle']-agent.start_load)<.030
        upright=tip[1,2]-agent.pressure.floor>.19 and np.linalg.norm(tip[1]-tip[0])>.27
        settled=abs(check['remaining'])<.025 and not check['stable']
        agent.stall=agent.stall+1 if loaded and upright and settled else 0
        if agent.stall<6 or agent.steady:return cmd
        fwd=float((frame.T@(tip[1]-root))[0])
        speed=drive_step(fwd,ref,separation,xy,check['tilt'])
        if mode=='flex':
            speed=0.
            # Servo on actual gripper roll, up to 0.10 rad of motor bias.
            # The original target is still used by the alignment test.
            if abs(error)>.16 and xy<.014 and check['lag']<.42:
                delta=np.clip(.085*error,-.012,.012)
                agent.motor_shift=float(np.clip(agent.motor_shift+delta,-.10,.10))
            if agent.motor_shift:
                desired=Rotation.from_quat(prev[10:14])
                approach=np.arctan2(desired.as_matrix()[:,2]@nominal,desired.as_matrix()[:,1]@nominal)
                increment=float(np.clip(approach+agent.motor_shift,-.024,.024))
                cmd[10:14]=(desired*Rotation.from_rotvec([increment,0.,0.])).as_quat()
        if speed>0:
            cmd[16:]=drive([speed,0.])
            # Compensate the measured-base-frame demand over this four-tick chunk.
            cmd[7]-=speed*(4/50)
            limit=agent.pressure.rate
            cmd[7]=np.clip(cmd[7],prev[7]-limit,prev[7]+limit)
        row=dict(t=agent.diag,velocity=speed,motion=separation,tip_error=xy,
                 extension=fwd,bias=agent.motor_shift,roll_error=error)
        agent.turn_feedback.append(row)
        check['recovery']=row
        return cmd
    agent._turn=step
    return agent
