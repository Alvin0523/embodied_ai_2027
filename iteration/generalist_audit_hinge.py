"""Posthoc edge tracking and nominal object clearance for model-only previews.
Estimated angles from projected camera edges are proxies, not true simulator state.
"""
from pathlib import Path
import numpy as np,cv2,torch,sys
from scipy.spatial.transform import Rotation
from generalist_audit_reach import pose,distances,GEO,HINGE
from generalist_audit import D,BASE,read,write
from generalist_audit_v2 import npz
from generalist_render_alignment import camera
from geometry import fk
def geom(z):
    q=z['q'];w=z['p'].astype(float)
    r=Rotation.from_quat(z['r'].reshape(-1,4)).as_matrix().reshape(len(q),2,3,3)
    c,U,h=pose(q,w,r)
    u=fk(torch.from_numpy(q))[:,0].numpy().astype(float)
    R=(r*np.array([1.,-1.,-1.]))@u[...,:3,:3].swapaxes(-1,-2)
    b=w-(R@u[...,:3,3:])[...,0]
    assert np.max(abs(b[:,0]-b[:,1]))<5.e-5
    T=np.tile(np.eye(4),(len(q),1,1))
    T[:,:3,:3]=R[:,0];T[:,:3,3]=b[:,0]
    cam=T@np.stack([camera(x)for x in q])
    return c,U,h,cam
def project(x,T):
    w=(x-T[:3,3])@T[:3,:3]
    return w[...,:2]/np.maximum(w[...,2:3],.001)*198.967169+[320,240]
def score(img,T,edges):
    uv=project(edges,T)
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    samples=cv2.remap(g,uv.reshape(-1,uv.shape[-2],2).astype('f'),None,cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE).reshape(uv.shape[:-1]).astype(float)
    valid=((uv[...,:1]>3)&(uv[...,:1]<637)&(uv[...,1:]>3)&(uv[...,1:]<477)).all((1,3))
    change=np.maximum(abs(samples[:,1]-samples[:,0]),abs(samples[:,2]-samples[:,1]))
    strength=np.minimum(100,change)*valid
    return strength.mean(1)
def track(folder,z):
    c,U,h,cam=geom(z)
    t=z['tick']
    assert (t==np.arange(len(t))*4).all()
    # Conservative outer envelopes, extending up to 15 mm below the authored plane.
    parts=[[[-.143,-.585,.746],[.162,-.279,.774]],[[-.061,-.438,.754],[.081,-.426,.824]],
        [[-.675,-.402,.974],[-.369,-.096,1.01]],[[-.594,-.256,.974],[-.451,-.242,1.059]]]
    gap=distances(c+HINGE,U,h,parts)
    for hnd in (0,1):
        for j in range(4):
            i,pad=np.unravel_index(gap[:,hnd,:,j].argmin(),gap[:,hnd,:,j].shape)
            print(folder.name,hnd,j,'nearest',t[i],pad,(gap[i,hnd,pad,j]*1.e3).round(1),'center',(c[i,hnd,pad]+HINGE).round(3))
    A=np.arange(0,90.2,.5)
    span=np.linspace(-.296,.296,41)
    points=np.stack([span,np.full_like(span,-.698),np.zeros_like(span)],1)
    offsets=np.deg2rad(A[:,None]+np.array([-1.2,0.,1.2]))
    R=Rotation.from_euler('x',-offsets.reshape(-1,1)).as_matrix().reshape(len(A),3,3,3)
    projections=points@R.swapaxes(-2,-1)+HINGE
    sides=np.stack([np.full_like(span,.35),np.linspace(-.63,-.05,len(span)),np.zeros_like(span)],1)
    secondary=[(sides*np.array([sgn,1,1]))@R.swapaxes(-2,-1)+HINGE for sgn in (-1,1)]
    path=next(folder.glob('run/episodes/*/*/*/first_person_camera_rgb.mp4'))
    cap=cv2.VideoCapture(str(path))
    curves=[];sponge=[];profiles=[]
    for k in range(len(t)*4):
        success,img=cap.read()
        if k%4:continue
        assert success
        m0,m1,m2=[score(img,cam[k//4],s)for s in (projections,*secondary)]
        profiles.append([m0,m1,m2])
        curves.append(m0)
        mask=cv2.inRange(img,np.array([165,176,95]),np.array([255,255,227]))
        b,g,r=img.astype(float).transpose(2,0,1)
        mask=((mask>0)&(r>110)&((g-r)>17)&((b-r)>12)&(g>=b-5)).astype('uint8')
        num,_,stats,xy=cv2.connectedComponentsWithStats(mask)
        if num>1 and stats[1:,-1].max()>60:
            i=1+stats[1:,-1].argmax()
            uv=xy[i];T=cam[k//4];ray=T[:3,:3]@np.r_[(uv-[320,240])/198.967169,1.]
            xyz=T[:3,3]+(.765-T[2,3])/ray[2]*ray
            sponge.append([k,*xyz[:2],int(stats[i,-1])])
    cap.release()
    curves=np.array(curves)
    # The stationary chamber lip projects onto the same pixels as the
    # closed lid at all times. The observed stable opening 5523 visibly
    # keeps the left hand against the front edge. Resolve ambiguous peaks
    # after manual verification in head frames using a +/- 10 degree band
    # around the polar angle of this hand. This is NOT independent proof
    # of continued support or exact contact. Raw peak curves are saved.
    cost=curves.copy()
    if folder.parts[-3:] == ('95794','0','1'):
        left=c[:,0].mean(1)
        guide=np.rad2deg(np.arctan2(left[:,2],-left[:,1]))
        cost-=np.where(t[:,None]>=252,2*np.maximum(abs(A[None]-guide[:,None])-10.,0.)**2,0.)
    prev=np.zeros_like(curves,dtype=int)
    jump=abs(A[:,None]-A[None,:])
    penalty=.42*jump+.8*np.clip(jump-5,0,None)**2
    for k in range(1,len(curves)):
        value=cost[k-1][None]-penalty
        prev[k]=value.argmax(1)
        cost[k]+=value.max(1)
    idx=[int(cost[-1].argmax())]
    for k in range(len(t)-1,0,-1):idx.append(prev[k,idx[-1]])
    idx=np.array(idx[::-1])
    observed=A[idx]
    strength=curves[np.arange(len(t)),idx]
    inv=Rotation.from_euler('x',np.deg2rad(observed[:,None])).as_matrix()
    lid=distances(np.einsum('tij,thfj->thfi',inv,c),inv[:,None,None]@U,h,list(GEO['lid'].values()))
    near=lid.min((2,3))
    sample=np.array([0,80,152,172,176,188,204,220,236,252,264,280,284,304,320,360,400,480,540,560,600,640,696,720,772,800,880,960,1040,1120,1196])//4
    for k in sample:
        jj=np.array([list(GEO['lid'])[i]for i in lid[k].min(1).argmin(-1)])
        print(t[k],observed[k],round(strength[k],1),'delta',np.round(near[k]*1000,1),jj)
    job=folder.parts[-3]
    out=D/f'hinge-{job}-{folder.name}.npz'
    np.savez(out,t=t,gap=gap,c=c,U=U,h=h,cam=cam,profiles=profiles,curves=curves,observed=observed,strength=strength,
             lid=lid,keys=list(GEO['lid']),sponge=sponge)
    report=dict(scene=read(folder/'summary.json')['scene'],method='Camera lip projection and measured public wrist poses. The stationary chamber lip aliases a closed lid. On visually verified 95794/0/1 only, after tick 252 the camera search uses a 10 degree band around the measured left pad direction from hinge. This is a manual post-run ambiguity check, not independent proof of continued left support or exact contact. Angles are estimates. A 1 degree error at the front edge can shift the contact estimate by 12 mm. Physical scene traces and force sensors unavailable.',estimated_angle_deg={str(t[i]):float(observed[i])for i in sample},
        min_distal_to_nominal_boxes_mm=np.round(gap.min((0,1,2))*1000,1).tolist(),
        boxes=['outside disc','outside handle','interior disc','interior handle'])
    write('hinge-'+job+'-'+folder.name+'.json',report)
if __name__=='__main__':
    torch.set_num_threads(1)
    for key in sys.argv[1:] or ['1','0']:
        folder=BASE/'night-generalist-v8-opening-0/95794/0'/key
        track(folder,npz(folder,'robot'))

