"""Inspect authored static robot/chamber assets without initializing any simulator."""
from pxr import Usd,UsdGeom
import numpy as np,sys
scene='ecm2027_sim_track/robofinals/data/assets/Scene/scene04_1.usd'
stage=Usd.Stage.Open(scene if len(sys.argv)==1 else sys.argv[1])
bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
def bounds(prim):
    if prim.GetTypeName()=="Mesh":
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        m=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        xyz=points@m[:3,:3]+m[3,:3]
        return np.array([xyz.min(0),xyz.max(0)])
    box=bbox.ComputeWorldBound(prim).ComputeAlignedRange()
    return np.array([box.GetMin(),box.GetMax()])
for x in stage.Traverse():
    p=str(x.GetPath())
    if (len(sys.argv)==1 and not p.startswith('/World/Chamber001_01')) or (len(sys.argv)>1 and not any(k in p.lower() for k in ('grip','finger','wrist','effector'))):continue
    if any(k in p for k in ('Looks','Materials','mtl','material','shader','texture','Mesh_0')):continue
    if 'Joint' in x.GetTypeName():
        print(p,x.GetTypeName(),{a.GetName():a.Get()for a in x.GetAttributes()if a.GetName() in ('physics:axis','physics:localPos0','physics:localPos1','physics:localRot0','physics:localRot1')})
    elif x.GetTypeName()in ('Cube','Mesh','Xform','Cylinder','Capsule'):
        b=bounds(x);print(p,x.GetTypeName(),'center',b.mean(0).round(5),'dim',(b[1]-b[0]).round(5))
