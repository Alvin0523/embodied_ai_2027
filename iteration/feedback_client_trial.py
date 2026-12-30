"""Time and audit the unchanged participant session on a local server.

This wrapper supplies no environment ID, score or action prefix to Hybrid.
Metrics and stopping rules belong to the development harness only.
"""
from pathlib import Path
import time,json,sys
import numpy as np
import torch

def exercise(spec,folder,run):
    resources=set()
    base=str(Path.cwd())+'/'
    def audit(event,args):
        if event!='open' or not isinstance(args[0],str):return
        s=args[0].removeprefix(base)
        if s.startswith(('out/','iteration/','pilot/','.cache/hub/')) and not s.endswith(('.py','.pyc')) and not s.startswith('out/recheck/hybrid/'):
            resources.add(s)
    sys.addaudithook(audit)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from galbot_client.hybrid_backend import Hybrid, Profile
    from galbot_client.client import Session
    from heading_trace import Record
    class Metrics:
        def __init__(self):
            self.times=[]
            self.history=Record(None)
            self.commands=[]
            self.agent=None
        def predict(self,obs,states):
            if len(states)!=1:raise ValueError("single-robot test expected")
            self.history.rows.append(tuple(obs[k][0].copy()for k in
                ('joint_pos','eef_pos','eef_quat','gripper_pos','actions')))
            started=time.monotonic()
            out=self.backend.predict(obs,states)
            self.times.append(time.monotonic()-started)
            self.commands.append(out[0].copy())
            self.agent=states[0]['agent']
            if 'learn_draw'in spec and self.agent.wipe is not None:
                from feedback_lateral_choice import bind
                bind(self.agent.wipe,draw=spec['learn_draw'])
            elif 'probe_weights'in spec and self.agent.wipe is not None:
                from feedback_lateral_choice import bind
                bind(self.agent.wipe,weights=spec['probe_weights'])
            elif spec.get('check_fingers',False) and self.agent.wipe is not None:
                from feedback_fingers import bind
                bind(self.agent.wipe)
            elif spec.get('demo_descent',False) and self.agent.wipe is not None:
                from feedback_downstroke import bind
                bind(self.agent.wipe)
            return out
        def wire_session(self,initial):
            return Session(self,initial,prefix=4,wire_dim=20)
        def preview_reason(self,n):
            if 'learn_draw'in spec:
                sides=getattr(getattr(self.agent,'wipe',None),'sides',None)
                if (sides is not None and sides.faces and sides.faces[-1]['face']=='y_pos'
                       and sides.faces[-1].get('clear') is not None):
                    return 'last wall withdrawal recorded'
            stage=self.agent.block
            if stage is not None and n>=stage['tick']+48:return 'blocked'
            if n>=2700 and self.agent.p.carry_tick is None:return 'no measured carry'
    opts=Profile(wall=spec['wallctl'],lift=spec['lift_mode'],insertion=spec['insertion'],
                 turn=spec['turn'],park=spec['park'],approach_planner=spec.get('approach_planner'),
                 return_margin=spec.get('return_margin',False),hand_guard=spec.get('hand_guard',False),
                 verify_trend=spec.get('verify_trend',False),verify_again=spec.get('verify_again',False),release_guard=spec.get('release_guard'),
                 late_verification=spec.get('late_verification',False),
                 positive_entry=spec.get('positive_entry',False),
                 reach_forecast=spec.get('reach_forecast',False),
                 transport_forecast=spec.get('transport_forecast',False),brake_margin=spec.get('brake_margin',False),
                 **{k:spec[k] for k in ('surface_checks','wrist_response','early_descent','review_slide','settle_retry','inward_reach','withdraw_progress','seat_rebound','verify_unload','finger_clearance','retry_after_pressure','free_roll','calibrated_retry','settle_entry','supported_clearance','post_release','soft_mount','shift_approach','grip_alignment','glide','preshape','landing','touch_feedback','expert_descent','placement_envelope','opening_damping','focus_lid','shear_check','final_support','wall_pivot') if k in spec})
    assert spec['rng']==3982 and spec.get('late') and spec.get('ring')
    m=Metrics()
    start=time.monotonic()
    m.backend=Hybrid(opts,seed=3982)
    startup=time.monotonic()-start
    assert Path(sys.modules['galbot_client.hybrid_backend'].__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])
    try:
        result=run(m,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
    finally:
        paths=sorted({str(Path(m.__file__).name)for m in list(sys.modules.values())if isinstance(getattr(m,'__file__',None),str) and '/iteration/' in m.__file__})
        (folder/'instrumentation.json').write_text(json.dumps(dict(modules=paths,opened=sorted(resources)),indent=2))
    m.history.save(folder/'robot.npz',4)
    commands=np.concatenate(m.commands)[:result['steps']]
    result.update(client='galbot_client.Session',inference_seed=3982,
        wire_dim=20,load_seconds=startup,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        calls=len(m.times),milliseconds_p50_p95_p99_max=np.percentile(np.asarray(m.times)*1e3,[50,95,99,100]).tolist())
    print('participant',result,flush=True)
    return m.agent,result,commands
