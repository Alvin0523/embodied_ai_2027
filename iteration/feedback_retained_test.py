"""Dropout, image freshness and projection tests for the optional retention check."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from feedback_retained import ObservedGrip,corroborate,CAMS
from tray_geometry import transform,camera,arms,pixels

def run():
    d=Path("out/recheck/hybrid/wall-protected/101306/0")
    h=json.loads((d/'handoff.json').read_text())
    q=np.load(d/'robot.npz')['q'][h['sides'][-1]['approach']//4]
    w=transform(q,arms[1])
    u,v=np.rint(pixels(camera(q),w[:3,3]-.283*w[:3,0])).astype(int)
    im=np.zeros((480,640,3),np.uint8)
    assert not corroborate(q,im)
    im[v-6:v+6,u-6:u+6]=[0,140,138]
    assert corroborate(q,im)
    assert not corroborate(q,np.roll(im,80,axis=1))
    def case(shift=0,load=1.16,head=True,fresh=True,good=True):
        g=ObservedGrip(4)
        for i in range(32):
            a=im.copy()
            b=im.copy()
            a[0,0]=i if head or i<18 else 17
            b[0,0]=i if fresh or i<18 else 17
            if shift and i>=18:a=np.roll(a,shift,axis=1)
            obs={CAMS[0]:a,CAMS[2]:b,'joint_pos':q,'gripper_pos':[0,1.16 if i<18 else load],
                 'eef_pos':np.array([[0.,0.,0.],[0.,0.,.78 if i<3 else .98]])}
            # Aligned when y>39.9, weak projected overlap when y=38.
            blob=np.array([55.,42. if i<18 and good else 38.,998.])
            with patch('feedback_retained.green',return_value=blob):
                g.observe(i*4,obs)
        return [v['tick'] for v in g.samples if v['two_views']]
    assert case()==list(range(72,120,4)),case()
    for params in [dict(shift=80),dict(load=.60),dict(head=False),dict(fresh=False),dict(good=False),dict(load=1.21)]:
        assert not case(**params),params
    print('ok projection, strict acquisition, 12-update support cap, stale views, angle change, unloaded, shifted pad')

if __name__=='__main__':run()
