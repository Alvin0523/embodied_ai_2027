"""Causal sparse 3D memory of the chamber and measured sponge grasp.

This is a small experiment motivated by SERF, not its neural mapper. Inputs
are observed TCP poses and finger angle. No object ID or state is required.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import json
from pathlib import Path
FIT=Path('out/recheck/field/spatial-pad-v1.json')

def pack(p,r,g):
    return np.concatenate((p,r.reshape(-1,9),np.asarray(g).reshape(-1,1)),axis=1)

def unpack(a):
    return a[:,:3],a[:,3:12].reshape(-1,3,3),a[:,12:13]

def points(a):
    p,r,g=unpack(a)
    return p-.21*r[:,:,0],r,g

def hand_frame(r,x):
    return np.einsum('nji,nj->ni',r,x)

def features(history,origin,mode):
    cur=history[0]
    point,r,g=points(cur)
    grip=(g-1.15)*20.
    a=[r.reshape(-1,9),grip,r[:,2]*grip]
    if mode=='current':return np.column_stack(a)
    # The fixed chamber anchor, measured once at the first interior grasp,
    # persists through the carry and handoff. Express it in both frames.
    d=point-origin
    a.extend([d*3.,hand_frame(r,d)*3.,np.square(d)*8.])
    if mode=='scene':return np.column_stack(a)
    # 3D points at pickup, at the end of closure, and at lift-off encode
    # where the material has moved in the jaw. Transport them with the hand.
    p0,q0,_=points(history[1])
    world_pad=p0-.07*q0[:,:,0]
    a.extend([q0.reshape(-1,9), (p0-origin)*3., (p0[:,2:]-1.)*10.])
    for other in history[2:4]:
        p,q,w=points(other)
        attach=hand_frame(q,world_pad-p)
        swept=hand_frame(q,point-p)
        a.extend([(p-p0)*10.,attach*10.,swept*2.,(w-1.15)*15.,(w-g)*20.,
                  (q-q0).reshape(-1,9),hand_frame(r,q[:,:,0])])
    if mode=='grasp':return np.column_stack(a)
    assert mode=='spatial'
    # A short track of the moving hand point in addition to the long memory.
    for other in history[4:]:
        p,q,w=points(other)
        a.extend([hand_frame(r,p-point)*10.,hand_frame(r,q[:,:,0]),(w-g)*20.])
    return np.column_stack(a)

def project(a,reg):
    x=np.clip((a-np.asarray(reg['mean']))/np.asarray(reg['std']),-4.,4.)
    return x@np.asarray(reg['w'])+np.asarray(reg['bias'])
