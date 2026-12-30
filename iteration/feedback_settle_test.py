import numpy as np
from scipy.spatial.transform import Rotation as R
from types import SimpleNamespace as S
import feedback_settle as pad
from feedback_wipe import shallow,install

def check():
    for case in [('y_neg',.237,.0025,.0024,.004,.0025),('y_pos',.236,.00073,.00054,.005,.00135)]:
        assert shallow(*case)
    for case in [('x_neg',.236,.00073,.00054,.005,.00135),('y_pos',.257,.00073,.00054,.005,.00135),
                 ('y_neg',.223,.00021,.00014,.005,.00135),('y_neg',.228,.002,.002,.0085,.0014),
                 ('y_neg',.228,.002,.002,.004,.0045)]:
        assert not shallow(*case)
    for v in ('pad','sense','combine','withdraw'):
        a=install(S(_command=lambda *args:None),v)
        assert hasattr(a,'flat_pad')==(v in ('pad','combine'))
        assert hasattr(a,'floor_response')==(v=='combine')
        assert bool(getattr(a.side_factory,'sense_y',False))==(v in ('sense','combine'))
    def orient(az):
        return np.stack(([0.,0.,1.],[np.cos(az),np.sin(az),0.],[-np.sin(az),np.cos(az),0.]),axis=1)
    q=np.zeros(67)
    q[62]=-.735
    assert pad.roll_step(q,orient(.448),orient(.45),0)==.015
    assert pad.roll_step(q,orient(.42),orient(.64),0)==0.
    assert pad.roll_step(q,orient(.42),orient(.54),.09)==0.
    assert pad.roll_step(q,orient(.52),orient(.56),0)==0.
    from feedback_contact_control import trim,lift_grace,request_room
    assert .071<trim(306,.04)<.081 and trim(300,.08)<trim(300,.04)
    assert trim(350,.005)==.047 and trim(280,.0)==.082
    assert request_room(-2.88,np.array([-.46,.05]),np.array([.18,.15]),
                        np.array([.55,.1,.85]),300,.01,True) is None
    ok=[(t,1.+t*.0001)for t in range(0,81,4)]
    assert lift_grace(1.018,ok) and not lift_grace(1.05,ok)
    assert not lift_grace(1.018,ok[:-1]) and not lift_grace(1.008,[(t,1.) for t,_ in ok])
    q[54]=-2.91
    assert pad.roll_step(q,orient(.455),orient(.467),.09,True)==.026
    assert pad.roll_step(q,orient(.455),orient(.467),.156,True)==0.
    q[54]=0.
    b=install(S(_command=lambda *args:None),'margin')
    assert b.flat_pad.adaptive and b.side_factory.adaptive
    control=pad.Pad()
    old=pad._measured
    try:
        pad._measured=lambda obs: (np.array([[.1,-.4,1.5],[.35,0.,1.12]]),np.zeros(3),np.zeros(3),np.eye(3))
        p=S(phase='settle',halt=None,clear=36,age=40,wall=None,load=1.4,bottom=1.02,column=np.array([.35,0.]))
        w=S(pressure=p,sides=None,failed=None,done=False,gate=S(retained=lambda:True),diag=2416)
        sample=dict(fresh=True,aligned=True,state='held',angle=1.4)
        obs=dict(eef_quat=np.stack([R.from_matrix(orient(.45)).as_quat()]*2),joint_pos=q)
        a=np.zeros(20)
        a[10:14]=R.from_matrix(orient(.45)*[1.,-1.,-1.]).as_quat()
        v=control.update(w,obs,a,a.copy(),sample)
        rot=R.from_quat(v[10:14]).as_matrix()*[1.,-1.,-1.]
        assert abs(pad.heading(rot)-.465)<1.e-5
        assert np.allclose(rot[:,0],orient(.45)[:,0]) and np.array_equal(a[:10],v[:10])
        p.phase='wall'
        assert np.array_equal(control.update(w,obs,a,a.copy(),sample),a)
    finally:pad._measured=old
    print('Free-space pad alignment and shallow contact checks passed')
if __name__=='__main__':check()
