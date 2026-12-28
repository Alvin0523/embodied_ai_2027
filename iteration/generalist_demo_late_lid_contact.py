"""Posthoc matching of actual lid motion and distal pad geometry. Approximate, no force sensor."""
from generalist_demo_late_targets import *
from generalist_codec_open import HINGE
from generalist_codec_intent import runs
def check(src):
    f=src/'physical.npz';summary=read(src/'summary.json')
    assert sha(f)==summary['hashes']['physical.npz'] and summary['probe']=='closure'
    p=np.load(f);theta=p['articulation/Chamber001_01/joint_position'][:,0];n=len(theta)
    drift=np.rad2deg(theta-theta[0])
    w=p['eef_pos'];R=Rotation.from_quat(p['eef_quat'].reshape(-1,4)).as_matrix().reshape(n,2,3,3)
    c,P,h=fingers(p['joint_pos'],w,R@np.diag([1.,-1.,-1.]))
    inv=Rotation.from_euler('x',-theta[:,None]).as_matrix()
    cl=np.einsum('tij,thfj->thfi',inv,c-HINGE);Pl=inv[:,None,None]@P
    eye=np.broadcast_to(np.eye(3),inv.shape)
    names=list(GEO['lid']);dist=[]
    for k in names:
        box=np.asarray(GEO['lid'][k]);x=np.broadcast_to(box.mean(0),(n,3));s=np.ptp(box,axis=0)/2
        dist.append(np.stack([separation(x,eye,s,cl[:,hand],Pl[:,hand],h[hand]) for hand in [0,1]],axis=1))
    d=np.stack(dist,-1)*1000
    a=d.min((2,3));touch=a.min(-1)<=5
    motion=np.abs(np.diff(np.rad2deg(theta)))
    l=np.argmin(d[:,0].min(1),axis=1)
    timings=[(int(i),int(j),np.unique(np.array(names)[l[i:j]]).tolist()) for i,j in runs(touch)]
    print('Case',src.name,summary['episode'],'initial wrist distances (mm)',a[0].round(1),'min',a.min(0).round(2),
          'intervals',timings, 'initial angular speed',np.rad2deg(p['articulation/Chamber001_01/joint_velocity'][0,0]))
    print('tick, angle_deg, Δ° vs initial, L pad min, R pad min, closest collider, measured L q, L grip cmd, L wrist Δ (mm)')
    rows=[]
    for i in range(n):
        row=[i,*np.round([np.rad2deg(theta[i]),drift[i],*a[i],int(names[l[i]]),p['gripper_pos'][i,0],p['issued'][min(i,n-2),14],*1e3*(w[i,0]-w[0,0])],3)]
        if i in [0,1,2,3,4,5,6,7,8,9,10,12,15,17,20,25,30,40,50,70,100,120,140,160,175,180,220,350,400]:print(' '.join(map(str,row)))
        rows.append(row)
    emit(ROOT.parent.parent/'generalist-demo/late'/src.parent.name/(src.name+'-lid-contact.json'),
         dict(physical_sha=summary['hashes']['physical.npz'],episode=summary['episode'],timings=timings,
              initial_hinge_speed_dps=np.rad2deg(p['articulation/Chamber001_01/joint_velocity'][0,0]),columns='tick, angle_deg, Δ° vs initial, L gap mm, R gap mm, closest L collider, measured L q, L grip cmd, L wrist Δxyz mm',
              note='Distal pad OBB distance to authored lid and handle approximations. Largest projected SAT gap ≤5mm, no contact-force data or proof of causation.',rows=rows))
for task,job,cases in [('closure400',95660,[0,1]),('v4',95498,[5,7])]:
    for case in cases:
        src=ROOT.parent.parent/f'night-generalist-handoff-{task}/{job}/{case}'
        if (src/'summary.json').exists():check(src)

