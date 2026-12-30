"""Kinematic endpoint screen only. Never applies actions or queries simulator state."""
from seat_sight import wrist,project,ROOT,read,atomic,O,np,stamp,json,Path,S,st,transform,arms
from scipy.optimize import least_squares
from tray_geometry import default,camera
idx=np.array([x[0] for x in arms[1][-7:]])
lo,hi=np.radians([[-172.13,-92.13,-167.13,-107.13,-167.13,-42.13,-88.13],[172.13,92.13,167.13,147.13,167.13,47.13,88.13]])
def trace(cam,target,rad):
    # Four centimetres of planar error, two centimetres of height uncertainty.
    t=np.linspace(0,2*np.pi,16,endpoint=False)
    ring=target+rad*np.array([np.cos(t),np.sin(t),np.zeros_like(t)]).T
    obj=np.vstack([ring+[0,0,h] for h in [-.02,0,.02]])
    extent=[]
    for f in [113.12,202.0]:
        xy,z=project(cam,obj,f)
        extent.append(float(np.minimum(xy,224-xy).min()) if z.min()>.03 else -999.)
    return extent
def propose(q,target,offset=None):
    p=transform(q,arms[1])[:3,3];goal=p.copy();goal[2]=max(goal[2]+.035,1.18)
    if offset is not None:goal=p+np.asarray(offset)
    vals=q[idx]+np.array(default)[idx]
    def make(d):
        vec=q.copy().astype('d');vec[idx]+=d
        return vec
    def objective(d):
        v=make(d);cam=wrist(v);ctr=transform(v,arms[1])[:3,3]
        dr=(target-cam[:3,3])@cam[:3,:3]
        return np.r_[dr[:2]/max(.07,dr[2])+[0,.10],(ctr-goal)*[2.4,2.4,7],d*.10]
    bounds=np.maximum(lo-vals,-.50),np.minimum(hi-vals,.50)
    v=least_squares(objective,np.clip(np.zeros(7),*bounds),bounds=bounds,max_nfev=45,ftol=1e-6)
    assert np.all(vals+v.x>=lo-1e-4) and np.all(vals+v.x<=hi+1e-4)
    new=make(v.x)
    return new,v.x,transform(new,arms[1])[:3,3]-p
def main():
    rows=[]
    for r in read(ROOT/'index.json'):
        if not r['ready']:continue
        k=r['key'];c,i=k.split('-');p=next((S/st(int(c[1:]))).glob(i+'-*/summary.json'))
        center=np.load(p.parent/'rim.npy')[-1,1:3];t=read(p)['release_tick']+100
        with np.load(p.parent/'robot.npz') as obs:q=obs['q'][t//4].astype('d')
        target=np.r_[center,.815];new,d,shift=propose(q,target)
        row=dict(key=k,seed=r['seed'],deltas=d.tolist(),shift=shift.tolist(),original=trace(wrist(q),target,.04),proposed=trace(wrist(new),target,.04))
        rows.append(row)
    for name in ['original','proposed']:
        line=np.array([r[name] for r in rows]);print(name,'coverage',np.sum(line>=16,axis=0),'both',sum(np.all(line>=16,axis=1)))
    print('median shift cm',np.median(np.linalg.norm([r['shift'] for r in rows],axis=1))*100,'num lower',sum(r['shift'][2]<0 for r in rows))
    for r in rows:
        if r['key'] in ['C53-4','C54-10']:print(r['key'],r['proposed'],r['shift'])
    atomic(O/'GalBot-seat-relook.json',json.dumps(rows,indent=2))
if __name__=='__main__':main()
