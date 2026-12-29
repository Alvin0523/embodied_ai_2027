"""Relocalize the release tray with stable head-camera evidence when the wrist obstructs it."""
from collections import deque
from g1_world_codec import observe
from rim_anchor import aligned,match
from tray_geometry import camera,pixels,plane,border,world,locate,rectify,cv2,np
from ground_data import CAMS

# Grid scale matches the occupied-tray training template. Patches are always
# reprojected using the current camera, including while the wheels are moving.
def patch(im,c,point):
    grid=np.arange(-40,41)/300.
    g=np.stack(np.meshgrid(grid,-grid),axis=2)+point[:2]
    uv=pixels(c,np.dstack([g,np.full(g.shape[:2],point[2])])).astype('f')
    if not np.isfinite(uv).all() or np.min(uv)<0 or (uv>=[639,479]).any():return
    a=cv2.remap(im,uv,None,cv2.INTER_LINEAR).mean(2).astype('f')
    a=np.clip(a,120,245)
    a=cv2.GaussianBlur(a,(3,3),1)-cv2.GaussianBlur(a,(15,15),4)
    return np.clip(a,-22.,22.)

class Reproject:
    def __init__(self,tracker,z):
        self.tracker=tracker
        self.z=z
        self.samples=deque(maxlen=15)
        self.ttl=0
        self.last=None
        self.lock=None
        self.support=0
        self.audit=[]
        self.B=None
        self.fresh=False
    def observe(self,obs):
        _,self.B=observe(obs['joint_pos'],obs['eef_pos'],obs['eef_quat'])
        cur=obs[CAMS[0]][::8,::8].copy()
        self.fresh=bool(np.ptp(cur)>0 and self.last is not None and not np.array_equal(cur,self.last))
        self.last=cur
    def sense(self,im,local,c):
        top=rectify(im,local)
        view=aligned(top)
        if view is None:return None
        o,u,v,a=view
        x,y,score=match(a,self.tracker.anchor.template)
        if not 15<x<275 or score<.30:return None
        def project(coord):
            return plane(c,pixels(local,np.r_[world(coord),.79]),self.z)
        pose=project(o+u*x+v*62)
        alternate=project(o+u*(x-230)+v*y)
        rim=locate(top)
        if rim is not None and rim[2]>=2 and rim[3] is not None:
            p=plane(c,pixels(local,np.r_[rim[0],.79]),self.z)
            if np.linalg.norm(p-pose)>.055:return None
        return pose,alternate,score
    def update(self,rgb,q):
        local=camera(q)
        c=self.B@local
        im=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
        hit=self.sense(im,local,c) if self.fresh else None
        self.ttl=max(0,self.ttl-1)
        if not self.ttl:self.samples.clear()
        if hit is not None and hit[2]>.54 and np.isfinite(np.r_[hit[0],hit[1]]).all():
            self.samples.append(hit)
            self.ttl=8
            if len(self.samples)>=4:
                pts=np.array([s[0]for s in self.samples])
                center=np.median(pts,axis=0)
                ok=np.linalg.norm(pts-center,axis=1)<.014
                if ok.sum()>=4 and ok[-1] and ok.mean()>=.65:
                    mark=np.r_[hit[1],self.z]
                    template=patch(im,c,mark)
                    if template is not None and template.std()>=2.:
                        if self.lock is None or np.linalg.norm(self.lock[0]-center)<.025:
                            self.lock=(center,mark,template)
        corr=-1.;dist=1.;aligned=False
        if self.lock is not None and self.fresh:
            center,mark,template=self.lock
            new=patch(im,c,mark)
            if new is not None and new.std()>2.:
                corr=float(cv2.matchTemplate(new,template[5:-5,5:-5],cv2.TM_CCOEFF_NORMED).max())
            if hit is not None:dist=np.linalg.norm(hit[0]-center)
            conflict=hit is not None and hit[2]>.60 and dist>.050
            aligned=not conflict and (corr>.57 or (dist<.015 and corr>.22))
        self.support=self.support+1 if aligned else 0
        target=None
        if self.support>=3:
            pt=self.B[:3,:3].T@(np.r_[self.lock[0],self.z]-self.B[:3,3])
            if np.isfinite(pt).all() and .11<pt[0]<.83 and -.85<pt[1]<-.09:
                target=pt[:2]
        self.audit.append(dict(observed=hit[0] if hit else None,
            match=hit[2] if hit else 0.,corr=corr,distance=dist,
            present=self.fresh,used=target is not None,center=self.lock[0] if self.lock else None))
        return target

class Mapped:
    """Expose direct or geometrically supported matches to VisualFinish."""
    def __init__(self,previous,primary):
        from feedback_turn import FIT
        import json
        info=json.loads(FIT.read_text())
        assert info['split']=='train' and info['drop_episodes']==365
        self.sensor=Reproject(previous,info['target_plane_m'])
        self.previous=previous
        self.primary=primary
        self.log=[]
        self.active=False
    def __getattr__(self,k):return getattr(self.previous,k)
    def update(self,rgb,q):
        raw=self.previous.update(rgb,q)
        saved=list(self.previous.log[-1])
        enhanced=self.sensor.update(rgb,q)
        audit=self.sensor.audit[-1]
        # A fallback is allowed only with corroboration from new images.
        # Once switched, do not oscillate between contradictory solutions.
        if enhanced is not None and (self.primary or raw is None):
            self.active=True
        if self.active and enhanced is not None:
            confidence=max(audit['corr'],audit['match']if audit['distance']<.015 else 0.)
            self.log.append([0,1,int(audit['distance']<.015),0,1,*enhanced,float(confidence)])
            audit.update(direct=raw,source='reprojected')
            return enhanced
        if self.active and enhanced is None:
            if self.sensor.lock is not None and raw is not None:
                b=self.sensor.B
                pt=b[:2,:2]@raw+b[:2,3]
                if not np.isfinite(pt).all() or np.linalg.norm(pt-self.sensor.lock[0])>.030:raw=None
        if raw is None:saved[4]=0
        self.log.append(saved)
        audit.update(direct=raw,source='direct' if raw is not None else 'none')
        return raw

def install(policy,primary):
    p=policy.rim
    m=p.tracker=Mapped(p.tracker,primary)
    previous=policy.pack
    def pack(obs,raw,arm):
        m.sensor.observe(obs)
        return previous(obs,raw,arm)
    policy.pack=pack
    return m
