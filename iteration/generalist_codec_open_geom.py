"""Read authored hinge geometry and finger-local collision pieces. No physics or rendering."""
from pathlib import Path
from pxr import Usd,UsdGeom
import numpy as np, json
from generalist_codec_intent import ROOT,emit
from scipy.spatial.transform import Rotation
BASE=Path('ecm2027_sim_track/robofinals/data/assets')
OUT=ROOT/'opening'
def mat(x):return np.asarray(UsdGeom.Xformable(x).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
def bounds(x,F):
    pts=np.asarray(UsdGeom.Mesh(x).GetPointsAttr().Get())
    T=np.linalg.inv(F)@mat(x)
    v=pts@T[:3,:3].T+T[:3,3]
    return np.stack([v.min(0),v.max(0)])
def load():
    sc=Usd.Stage.Open(str(BASE/'Scene/scene04_1.usd'))
    path='/World/Chamber001_01/'
    hinge=mat(sc.GetPrimAtPath(path+'Chamber001_Lid001'))
    shell=mat(sc.GetPrimAtPath(path+'Chamber001'))
    print('hinge',hinge[:3,3],shell[:3,3])
    geom=dict(hinge=hinge[:3,3],origin=shell[:3,3])
    for key,name in [('fixed','Chamber001'),('lid','Chamber001_Lid001')]:
        geo={int(x.GetName().split('_Collider')[-1]):bounds(x,hinge) for x in sc.GetPrimAtPath(path+name+'/Collisions').GetChildren() if x.GetTypeName()=='Mesh'}
        geom[key]=geo
    st=Usd.Stage.Open(str(BASE/'galbot_one_golf_description/usd/galbot_one_golf.usda'))
    root='/galbot_one_golf/'
    for hand in ('left','right'):
        for side in ('l','r'):
            key=hand+'_gripper_'+side
            def relative(name):
                j=st.GetPrimAtPath(root+'joints/'+key+'_'+name+'_joint')
                assert j.GetAttribute('physics:axis').Get()=='Z'
                def T(i):
                    p=j.GetAttribute(f'physics:localPos{i}').Get()
                    r=j.GetAttribute(f'physics:localRot{i}').Get()
                    R=Rotation.from_quat([*r.GetImaginary(),r.GetReal()]).as_matrix()
                    M=np.eye(4);M[:3,:3]=R;M[:3,3]=np.asarray(p)
                    return M
                return T(0),np.linalg.inv(T(1))
            H,G=relative('inner_knuckle')
            A,B=relative('finger')
            link=st.GetPrimAtPath(root+key+'_finger_link')
            boxes=[bounds(x,mat(link)) for x in st.GetPrimAtPath(root+key+'_finger_link/collisions').GetChildren() if x.GetTypeName()=='Mesh']
            geom[key]=dict(transforms=[H,G,A,B],pieces=boxes)
            base=H@G@A@B
            print(key,base.round(4)[:3,:],np.array(boxes).round(4))
    emit(OUT/'authored.json',geom)
if __name__=='__main__':load()
