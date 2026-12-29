"""Observe the released part using synchronized head and right wrist images."""
from pathlib import Path
import numpy as np
import cv2
from tray_geometry import camera,transform,pixels,arms
OFF=np.load('out/finish/rim-fit.npz')['offset']
G=np.linspace(-.245,.245,128,dtype='f')
GRID=np.stack(np.meshgrid(G,-G),axis=-1)
def grasp_position(q,b):
    t=b@transform(q,arms[1])
    return t[:3,3]+t[:3,:3]@OFF

def view(rgb,wrist,q,b,reference):
    """Look at the release neighborhood, keeping its scale and orientation fixed."""
    center=grasp_position(q,b)
    c=b@camera(q)
    grid=np.dstack((GRID+reference[:2],np.full((128,128),.82)))
    proj=pixels(c,grid).astype('f')
    ortho=cv2.remap(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA),proj,None,cv2.INTER_LINEAR)
    hand=cv2.resize(wrist,(128,96),interpolation=cv2.INTER_AREA)
    return ortho,hand,center-reference
