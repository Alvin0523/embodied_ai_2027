"""Check the exact observation-to-velocity transform against public archived trials."""
import numpy as np
from pathlib import Path
from night_pose import measured, Assist, WHEELS
from confirm_watch import read
from types import SimpleNamespace

def run():
    root=Path('out/recheck/night-alignment')
    rows=read(root/'poses.json')
    active=0
    changed=0
    for row in rows:
        p=Path(row['folder'])
        with np.load(p/'robot.npz') as z:q,x,r=(z[k] for k in ('q','p','r'))
        a=np.load(p/'trace.npz')['cmd']
        cases=[Assist(mode) for mode in ('plain','yaw','approach','xy')]
        for i in range(50):
            obs=dict(joint_pos=q[i],eef_pos=x[i],eef_quat=r[i])
            raw=a[i*4:i*4+16].copy()
            frozen=raw.copy()
            pose=measured(obs)
            np.testing.assert_allclose(pose,np.asarray(row['root'][i])[[0,1,3]],atol=2e-5)
            z,y,b,h=[m.act(obs,raw,4*i,row['transfer'] is not None and 4*i>=row['transfer']) for m in cases]
            assert np.array_equal(z,frozen) and np.array_equal(raw,frozen)
            assert np.array_equal(y[:,:16],raw[:,:16]) and np.array_equal(b[:,:16],raw[:,:16])
            dy=(y[:4,16:]-raw[:4,16:])@WHEELS/4
            dp=(b[:4,16:]-raw[:4,16:])@WHEELS/4
            assert np.abs(dy[:,:2]).max()<1e-6 and np.abs(dy[:,2]).max()<=.140001
            np.testing.assert_allclose(dy[:,2],dp[:,2],atol=1.e-6)
            assert np.linalg.norm(dp[:,:2],axis=1).max()<=.145001
            dh=(h[:4,16:]-raw[:4,16:])@WHEELS/4
            assert np.abs(dh[:,2]).max()<1e-6
            np.testing.assert_allclose(dh[:,:2],dp[:,:2],atol=1e-6)
            if i>=40:assert np.array_equal(b,raw)
            if i==0 and not np.array_equal(y,raw):active+=1
            if not np.array_equal(b,y):changed+=1
    assert active>0 and changed>0
    assert measured(dict(obs,eef_quat=np.zeros((2,4)))) is None
    assert measured(dict(obs,eef_pos=x[0]+np.array([[0,.02,0],[0,0,0]]))) is None
    assert measured(dict(obs,joint_pos=q[0]*np.nan)) is None
    print('Checked',len(rows),'traces,',active,'yaw interventions and',changed,'proposed translation updates on archived inputs. No simulated gains inferred.')
if __name__=='__main__':run()
