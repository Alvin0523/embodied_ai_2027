"""Compare the lateral limiter to the unchanged command on the same recorded states."""
from wipe_anchor import Anchor, torch, np
from wipe_tilt import Pivot
from geometry import encode
from wipe_next import W,read,atomic,json
def pair(key):
    p=next((W/'assisted').glob(key+'-*'))
    return read(p/'summary.json'),np.load(p/'trace.npz')['cmd'],np.load(p/'robot.npz')
xy=[]
for name in ('w12-0','w12-1'):
    v,cmd,z=pair(name)
    assert v['lost'] is None and '4b_wipe_floor' in v['credited']
    c=v['cut']
    xy.extend(np.linalg.norm(np.diff(cmd[c-4:c+64:4,7:9],axis=0),axis=1))
limit=float(np.median(xy))
assert .001<=limit<=.006
audit=[]
for key in ['w12-0','w12-1','w13-0','w13-1']:
    v,cmd,z=pair(key)
    c=v['cut']
    ctrl=Anchor('onpolicy',v['seed'],clearance=v['clearance'],zone=v['zone'])
    ctrl.pivot=Pivot(v['zone']);ctrl.local_low=True
    trace=[]
    for t in range(0,c+64,4):
        obs=dict(joint_pos=z['q'][t//4],eef_pos=z['p'][t//4],eef_quat=z['r'][t//4],gripper_pos=z['g'][t//4])
        ctrl.observe(obs,cmd[t:t+4])
        if t<c:continue
        ref=encode(torch.tensor(cmd[t-1:t]),None,'absolute6')[:,:18]
        outputs=[]
        for cap in [None,limit]:
            ctrl.transport_limit=cap
            y=ref.repeat(4,1);vel=torch.ones(4,3)*.008
            ctrl.correct(obs,ref,torch.ones(18)*.04,y,vel)
            assert ctrl.log[-1][3]>.19
            outputs.append((y,vel))
        (original,motion),(bounded,newmotion)=outputs
        assert torch.equal(motion,newmotion) and torch.equal(original[:,5:],bounded[:,5:]) and torch.equal(original[:,:3],bounded[:,:3])
        a,b=[float((r[0,3:5]-ref[0,3:5]).norm()) for r in [original,bounded]]
        assert abs(b-min(limit,a))<1e-6
        trace.append([a,b])
    j=c//4
    delta=z['p'][j+16,1]-z['p'][j,1]
    audit.append(dict(key=key,actual_xy_mm=float(np.linalg.norm(delta[:2])*1000),actual_z_mm=float(delta[2]*1000),bounded_steps=sum(a>limit for a,b in trace)))
print(limit,audit)
atomic(W/'transport-limit.json',json.dumps(dict(cap_m=limit,checks=audit),indent=2))
