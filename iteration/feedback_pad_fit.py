"""Estimate expert orientation and base position jointly at the four chamber faces.
One training vote per loaded demonstration for each local face region visited.
These are geometric proxies. Fit never uses simulator contact flags.
"""
from pathlib import Path
import numpy as np
import json
from feedback_field_fit import D
d=np.load('out/recheck/field/loaded-pad.npz')
X=d['x'];L=d['episodes']
def quant(x):return np.round(np.percentile(x,[15,50,85],axis=0).T,3)
def get(i):
 k,l=L[i,4:6].astype(int)
 return X[k:k+l]
def pose(x):
 axis=x[:,14:17];tip=x[:,11:14]-.21*axis
 return tip,axis,x[:,20:22]
C=np.median(L[:,6:8],axis=0)
normals=[[-1,0],[1,0],[0,-1],[0,1]]
def panels(n):
 n=np.array(n);tangent=np.abs(n[::-1]);vs=[]
 for i in range(len(L)):
  x=get(i)
  tip,axis,root=pose(x)
  depth=(tip[:,:2]-C)@n
  side=(tip[:,:2]-C)@tangent
  low=(x[:,1]>.88)&(x[:,1]<1.665)&(tip[:,2]<1.1)&(tip[:,2]>.86)&(np.abs(side)<.25)
  ix=np.where(low&(depth>.25)&(depth<.36))[0]
  if len(ix)<8:continue
  t=ix[depth[ix].argmax()]
  ix=ix[(abs(ix-t)<=12)&(depth[ix]>depth[t]-.020)]
  if len(ix)<5:continue
  sel=np.c_[depth,side,tip[:,2],axis[:,:2]@n,axis[:,:2]@tangent,axis[:,2],root,x[:,22:24],x[:,36:38]@n,x[:,36:38]@tangent,x[:,38],x[:,1]]
  vs.append(np.r_[np.median(sel[ix],axis=0),i,t])
 return np.array(vs)

def main():
    summary={}
    for name,n in zip(['x_neg','x_pos','y_neg','y_pos'],normals):
        a=panels(n)
        forward=(a[:,9]>.90)&(a[:,7]<-.67)
        # Work in the portion of the empirical distribution accessible from
        # the present side of the table and with a medium grip width.
        b=a[forward&(a[:,13]<1.28)&(a[:,13]>1.03)]
        assert len(b)>25
        w=np.stack([b[:,0],np.abs(b[:,1]),b[:,2],-b[:,10],b[:,11],
                    b[:,6]-C[0],b[:,7]-C[1],b[:,13]],axis=1)
        vals=np.percentile(w,[20,50,80],axis=0)
        summary[name]=dict(total=len(a),forward=int(forward.sum()),kept=len(b),
                           q=vals.tolist())
        print(name,len(a),int(forward.sum()),len(b),vals[1].round(3))
    report=dict(kind='train',qualified=len(L),inputs=int(len(X)),centering='first grip median',
             fields=['depth','tangent_abs','tip_z','axis_inward','axis_tangent','base_dx','base_dy','grip'],
             quantiles=[20,50,80],faces=summary)
    (D/'pad-pose-v1.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
