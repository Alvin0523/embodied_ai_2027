"""Offline kinematic screening of learned pad poses using public observations."""
import numpy as np,json
from pathlib import Path
from scipy.spatial.transform import Rotation
from hybrid_floor_ik import Probe,IDX,OFF,LO,HI
from g1_world_codec import observe
from feedback_tilt import pair
D=Path('out/recheck')
F=json.loads((D/'field/pad-pose-v1.json').read_text())['faces']

def source(label):
    root=next((D/'hybrid-diagnostics'/label).glob('*/0'))
    assert json.loads((root/'diagnostic.json').read_text())['usable_diagnostic']
    prior=json.loads((root/'diagnostic_control.json').read_text())
    robot=np.load(root/'diagnostic_robot.npz')
    # Use only the original controller's public estimate of chamber center.
    ref=np.array(prior['face_log'][0]['target_tip'])+np.array([-.1844,.155])
    f=prior['face_log']
    # Identify the closest public pose to the end of the preceding withdrawal.
    tip=robot['p'][:,1]-.21*Rotation.from_quat(robot['r'][:,1]).as_matrix()[:,:,0]
    a=np.flatnonzero((tip[:,1]<ref[1]-.25)&(tip[:,0]>ref[0]+.075)&(tip[:,2]<1.070)&(np.arange(len(tip))>650))
    i=a[-1]+18
    _,B=observe(robot['q'][i],robot['p'][i],robot['r'][i])
    cmd=np.load(root/'diagnostic_commands.npz')['cmd'][i*4]
    return robot['q'][i],B,ref,tip[i],Rotation.from_quat(cmd[10:14]).as_matrix()

def run(src,selection=(1,1),twists=(0.,0.),dx=(0.,0.),height=(0.,0.)):
    q,B,origin,start,prev=src
    p=Probe(q)
    local,rotation,*_=p.fk(p.prior)
    frame=B[:3,:3].copy()
    stats=[]
    for j,(key,n) in enumerate((('x_neg',np.array([-1.,0.])),('y_pos',np.array([0.,1.])))):
        tan=abs(n[::-1])
        f=np.array(F[key]['q'])
        row=f[1]
        center=origin-tan*max(.152 if j else .113,row[1])
        root=np.r_[origin+row[5:7],B[2,3]]
        root[1]=min(root[1],origin[1]-.52)
        root[0]+=dx[j]
        inward=f[selection[j],3]
        h=row[2]+height[j]
        v=-inward*n+np.clip(row[4],-.12,.12)*tan
        axis=frame.T@np.r_[v,np.sqrt(1-v@v)]
        target=pair(prev[:,0],prev[:,0],axis,4.)[3].as_matrix()@prev
        target=target@Rotation.from_rotvec([twists[j],0.,0.]).as_matrix()
        delta=Rotation.from_matrix(target@rotation.T).as_rotvec()
        # Solve intermediate and final poses with finite per-step joint bounds.
        loc=frame.T@(np.r_[center+.155*n,h]-root)
        errors=[]
        for u in np.linspace(0,1,17)[1:]:
            errors.append(p.solve((1-u)*local+u*loc,Rotation.from_rotvec(delta*u).as_matrix()@rotation))
        before=len(errors)
        for radius in np.linspace(.155,.30,14):
            local=frame.T@(np.r_[center+n*radius,h]-root)
            errors.append(p.solve(local,target))
        error=np.array(errors)
        stats.append([error[:before,0].max()*1000,error[-4:,0].max()*1000,
                    np.degrees(error[-4:,1].max()),error[-4:,2].max()])
        for radius in np.linspace(.30,.18,8):
            local=frame.T@(np.r_[center+n*radius,h]-root)
            p.solve(local,target)
        rotation=prev=target
    return np.array(stats)

if __name__=='__main__':
    a=source('wall-tight-c')
    for x in (0,1,2):
        for y in (0,1,2):
            print(x,y,run(a,(x,y)).round(2).tolist(),flush=True)
