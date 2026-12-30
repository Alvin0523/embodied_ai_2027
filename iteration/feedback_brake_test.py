"""Check sight-line margin before stopping at the final learned pose."""
import numpy as np

def test():
    from night_close_policy import Approach,can_brake
    from types import SimpleNamespace as S
    landmark=[.55,-.10]
    tol=[.05,.08453]
    for y in (-.188535,-.184,-.18):
        assert not can_brake([.54,y],[.55,-.13],landmark,tol)
    for y in (-.16,-.15,-.138):
        assert can_brake([.54,y],[.55,-.13],landmark,tol)
    assert can_brake([.54,-.189],[.55,-.181],landmark,tol)
    assert not can_brake([.54,np.nan],[.55,-.13],landmark,tol)
    def simulate(y,margin):
        a=S(fit=dict(landmark=landmark,tolerance=tol),k=24,anchor=np.array([.55,y,.82]),
            route=np.zeros((25,3)),compliant=True,brake_margin=margin,hold=0,vprev=np.zeros(3))
        a.route[24,1]=-.024
        arrival=[]
        a.change=lambda s,t:arrival.append(s)
        poses=[]
        at=np.zeros(3)
        for i in range(32):
            row=np.zeros(20)
            Approach.drive(a,row,at,i*4)
            assert np.max(abs(row[16:]))<=1.
            poses.append(at.copy())
            if arrival:break
            at+=a.vprev*.08
        assert arrival==['view']
        return np.array(poses)
    assert len(simulate(-.188535,False))==4
    moved=simulate(-.188535,True)
    assert len(moved)>4 and -.188535-moved[-1,1]>-.17653
    np.testing.assert_array_equal(simulate(-.13,False),simulate(-.13,True))
    print('Stopped inside the Y window. Nominal approach unchanged and side-view gate retained.')
if __name__=='__main__':test()
