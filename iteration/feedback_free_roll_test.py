"""Single-threaded, CPU-only causal screen. No simulator and no profile edits.

Pass the project root and optionally the path to the candidate module.
Only three upper-bound guards use the physical controller response. The
alternative's arm response is a kinematic projection, not a trajectory label.
"""
from pathlib import Path
import os,sys,json,importlib.util
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from types import SimpleNamespace as S
import numpy as np
from scipy.spatial.transform import Rotation as R
W=Path(__file__).resolve().parent
P=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path.cwd()
file=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else W/'feedback_press_retry.py'
os.chdir(P)
sys.path.insert(0,str(P/'iteration'))
from hybrid_wipe import _measured
from feedback_reach_lookahead import Lookahead,RIGHT
# Compare the inactive path to the frozen pitch experiment.
def prior_module():
    root=P/'out/recheck/hybrid/whole-pivot/source/iteration'
    spec=importlib.util.spec_from_file_location('previous_press',root/'feedback_press_retry.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
original=prior_module()
spec=importlib.util.spec_from_file_location('review_candidate',file)
candidate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
model=Lookahead(json.loads((P/'iteration/kinematics.json').read_text()),[0,0,1],[0,0],.01)
H=P/'out/recheck/hybrid'

def data(path):
    d=H/path
    h=json.loads((d/'handoff.json').read_text())
    with np.load(d/'robot.npz')as z:
        points={k:z[k]for k in ('q','p','r','g')}
    with np.load(d/'trace.npz')as z:cmd=z['cmd']
    def obs(t):
        i=t//4
        return dict(joint_pos=points['q'][i],eef_pos=points['p'][i],
                    eef_quat=points['r'][i],gripper_pos=points['g'][i])
    def first(k):
        return next(r['tick']for r in h['wiped']if r['phase']==k)
    return S(g={a['tick']:a for a in h['gate']},obs=obs,cmd=cmd,h=h,
             wall=first('wall'),b=first('dwell'),ex=first('exit'),
             seat=first('seat'),lower=first('center'))

def setup(d,module=candidate,enable=True,pitch=False,stale=None):
    point=lambda t:_measured(d.obs(t))[0][1]
    p=S(depart=point(d.wall),side_load=d.g[d.wall]['angle'],load=d.g[d.lower]['angle'],
        origin=np.asarray(d.h['seat_reference']['center']),bottom=point(d.seat)[2],
        halt=None,wall_touch=None,wall=d.wall,age=0,phase='wall')
    w=S(pressure=p,gate=S(),failed=None,sides=None,done=False,near=S(total=0.),
        departure=S(since=0,history=[0.]),_stage=lambda _:None)
    f=module.Again(pitch_retry=True); f.protect_retry=True; f.finger_clearance=pitch
    if enable:f.free_roll=True
    for t in range(d.wall,min(d.ex+112,len(d.cmd)),4):
        if t not in d.g:break
        past=[d.g.get(i,{})for i in range(t-20,t+1,4)]
        w.gate.retained=lambda:all(s.get('fresh') and s['aligned']and s['state']=='held'for s in past)
        w.diag=t;p.age=t+4;p.wall_touch=d.b if t>=d.b else None
        p.phase='exit'if t>=d.ex else ('dwell'if t>=d.b else 'wall')
        w.near.total=next((r['bias']for r in reversed(d.h.get('near',[]))
                              if r['t']<=t and 'bias'in r),0.)
        sample=d.g[t]if t-d.b!=stale else dict(d.g[t],fresh=False)
        prev=d.cmd[t-1].copy();fallback=d.cmd[t].copy()
        out=f.apply(w,d.obs(t),prev,fallback,sample)
        if f.started is not None or f.closed:
            return w,f,t,out
        np.testing.assert_array_equal(out,fallback)
    return w,f,None,None

def step(q,cmd):
    return model._step(q,*model.fk(q),cmd[7:10],R.from_quat(cmd[10:14]).as_matrix())

def first_turn(d):
    w,f,t,out=setup(d)
    assert t==2548 and f.flag and f.light and f.free_pitch.shaft_roll
    np.testing.assert_array_equal(out,d.cmd[t-1])
    for t in range(t+4,2569,4):
        w.diag=t;w.pressure.age=t+4
        prior=d.cmd[t-1].copy()
        np.testing.assert_array_equal(prior,out)
        retreat=prior.copy();retreat[7]-=.005
        out=f.apply(w,d.obs(t),prior,retreat,d.g[t])
        if f.spent:break
    assert t==2568 and f.spent==.02 and f.log[-1]['action']=='free_roll'
    return w,f,t,out

def forecast(d,fault=None):
    w,f,t,out=first_turn(d)
    stall=d.obs(t); prior=d.cmd[t-1]; q=stall['joint_pos'].astype(float)
    pose,_=model.fk(q)
    R0=R.from_quat(stall['eef_quat'][1]).as_matrix()
    frame=(R0*[1.,-1.,-1.])@pose[:3,:3].T
    root=stall['eef_pos'][1]-frame@pose[:3,3]
    bias=np.zeros_like(q)
    bias[RIGHT]=np.median([d.obs(j+4)['joint_pos']-step(d.obs(j)['joint_pos'].astype(float),
                d.cmd[j+3])for j in range(t-20,t,4)],0)[RIGHT]
    init=R.from_quat(prior[10:14])
    for i in range(1,14):
        np.testing.assert_array_equal(out[:10],prior[:10])
        np.testing.assert_array_equal(out[14:],prior[14:])
        axis=R.from_quat(out[10:14]).as_matrix()[:,0]
        np.testing.assert_allclose(axis,init.as_matrix()[:,0],atol=4.e-7)
        delta=(R.from_quat(prior[10:14]).inv()*R.from_quat(out[10:14])).as_rotvec()
        assert np.linalg.norm(delta[1:])<1.e-6 and -1.e-6<delta[0]<.020001
        assert f.spent<=.09000001
        prior=out
        q=step(q,prior)+bias
        m,_=model.fk(q)
        obs={k:v.copy()for k,v in stall.items()};obs['joint_pos']=q.astype('f')
        obs['eef_pos'][1]=root+frame@m[:3,3]
        obs['eef_quat'][1]=R.from_matrix(frame@m[:3,:3]*[1,-1,-1]).as_quat()
        event=dict(d.g[t],tick=t+4*i)
        w.diag=event['tick'];w.pressure.age=w.diag+4
        if fault=='tracking':obs=stall
        if fault=='motion':obs['eef_pos'][1,0]+=.005
        if fault=='loss':event['state']='lost'
        if fault=='missing':event['fresh']=False
        if fault=='stale':event['tick']-=4
        if fault=='skip':event['tick']+=4;w.diag+=4
        if fault=='angle':prior=prior.copy();prior[10:14]=(init*R.from_rotvec([.25,0,0])).as_quat()
        if fault=='load':event['angle']+=.010
        if fault=='drive':prior=prior.copy();prior[16]=.1
        if fault=='opening':prior=prior.copy();prior[15]=1.
        retreat=prior.copy();retreat[7]-=.005
        out=f.apply(w,obs,prior,retreat,event)
        if f.closed:break
    assert f.closed and f.rearmed==(fault is None),(fault,f.log[-2:])
    if fault:
        assert out is retreat and w.pressure.phase=='exit'
        return
    assert f.log[-1]['action']=='rearm' and np.isclose(f.spent,.09)
    assert f.log[-2]['ready']==3 and f.log[-2]['measured']>.50
    assert w.pressure.phase=='settle' and w.pressure.wall_touch is None and w.pressure.wall is None
    assert w.near.keep_unloaded_pose and not w.departure.history
    # A second loaded pass cannot trigger another turn or reuse contact.
    w.pressure.phase='wall'
    assert f.apply(w,obs,prior,retreat,event)is retreat and not f.rearmed
    w.pressure.phase='exit'
    assert f.apply(w,obs,prior,retreat,event)is retreat
    print('Projected unloaded rearm',f.log[-3:])

def main():
    d=data('whole-pivot/103697/0')
    for pitch in (False,True):
        a=setup(d,original,False,pitch)
        b=setup(d,candidate,False,pitch)
        assert a[1].log==b[1].log and a[2]==b[2]
        np.testing.assert_array_equal(a[3],b[3])
    assert setup(d,stale=44)[2] is None
    for path in ('whole-verified/102702/14','whole-sensing/102510/9','whole-contact/103210/10'):
        _,f,t,_=setup(data(path))
        assert t is not None and f.free_pitch.shaft_roll and f.flag and f.light
        print('first unloaded opportunity',path,t)
    for path in ('whole-verified/102702/17','whole-support/102642/12',
                  'whole-support/102642/16','whole-pivot/103697/1'):
        assert setup(data(path))[2] is None,path
    # Existing pitch remains available at high heading if separately enabled.
    _,f,t,_=setup(data('whole-verified/102702/17'),pitch=True)
    assert t is not None and f.free_pitch and not f.free_pitch.shaft_roll
    for fault in (None,'motion','tracking','loss','missing','stale','skip','angle','load','drive','opening'):
        forecast(d,fault)
    print('OK: original behaviour, historical starts, no stale or repeated turn, motion and safety vetoes')
if __name__=='__main__':main()
