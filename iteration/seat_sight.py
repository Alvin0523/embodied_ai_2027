"""Approximate tray visibility from public wrist configuration, fixed-base release only.
This is a diagnostic of camera coverage, not a measure of part pose or placement.
"""
from seat_views import S,st,ROOT,read,atomic,O,cv2,np,stamp,json,Path
from tray_geometry import transform,arms,Rot
def wrist(q):
    mount=np.diag([-1.,1.,-1.,1.]);mount[0,3]=-.10926
    cam=np.eye(4)
    cam[:3,3]=[.07089459,.01108464,.04753568]
    cam[:3,:3]=Rot.from_quat([-.586028699,.383971458,-.398136165,.592135017]).as_matrix()
    return transform(q,arms[1])@mount@cam
def project(cam,xyz,f):
    p=(xyz-cam[:3,3])@cam[:3,:3]
    return p[...,:2]/p[...,2:]*f+112,p[...,2]
def main():
    rows=[];views=[]
    for r in read(ROOT/'index.json'):
        if not r['ready']:continue
        k=r['key'];c,i=k.split('-')
        p=next((S/st(int(c[1:]))).glob(i+'-*/summary.json'))
        center=np.load(p.parent/'rim.npy')[-1,1:3]
        t=read(p)['release_tick']+100
        with np.load(p.parent/'robot.npz') as obs:cam=wrist(obs['q'][t//4])
        with np.load(ROOT/(k+'.npz')) as a:
            raw=a['wrist'][a['tick']==100][0]
        target=np.r_[center,.815]
        d=(target-cam[:3,3]);ang=np.degrees(np.arccos(np.clip(d@cam[:3,2]/np.linalg.norm(d),-1.,1.)))
        row=dict(key=k,scene=r['seed'],deg=float(ang))
        a=np.linspace(0.,np.pi*2,100)
        cir=target+.13*np.array([np.cos(a),np.sin(a),np.zeros_like(a)]).T
        stack=[]
        for f in [113.12,202.]:
            xy,z=project(cam,target,f)
            border=float(min(*xy,*(224-xy))) if z>.03 else -999.
            row[str(f)]=round(border,2)
            img=raw.copy()
            pts,zz=project(cam,cir,f)
            if min(zz)>.03:cv2.polylines(img,[pts.astype('int32')],True,(45,162,237),1,cv2.LINE_AA)
            if border>0:cv2.drawMarker(img,tuple(xy.round().astype(int)),(10,70,235),cv2.MARKER_CROSS,16,2)
            stack.append(img)
        rows.append(row)
        if k in ('C29-6','C53-4','C54-10','C54-6','C55-7'):
            label=np.full((30,448,3),27,np.uint8)
            cv2.putText(label,k+'    '+str(r['seed'])+'      '+str(round(ang,1))+' deg from axis',(5,21),0,.59,(240,240,240),1,cv2.LINE_AA)
            views.append(np.vstack([label,np.hstack(stack)]))
    top=np.full((34,448,3),27,np.uint8)
    for j,label in enumerate(['Scaled width','Center crop']):
        cv2.putText(top,label,(j*224+9,24),0,.61,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(O/'GalBot-wrist-sight.jpg'),np.vstack([top]+views))
    for f in ['113.12','202.0']:
        print('camera',f,'within frame',sum(row[f]>=0 for row in rows),'margin >=32px',sum(row[f]>=32 for row in rows))
    print('degrees',np.percentile([row['deg'] for row in rows],[0,25,50,75,100]))
    atomic(O/'GalBot-wrist-sight.json',json.dumps(rows,indent=2))
if __name__=='__main__':main()
