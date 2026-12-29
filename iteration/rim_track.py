"""Look for the packing box, using the occupied tray as a second visual reference."""
from rim_anchor import OtherTray,locate,rectify,camera,cv2,np
from collections import deque
class Tracker:
    def __init__(self):
        self.anchor=OtherTray()
        self.frames=deque(maxlen=5)
        self.log=[]
    def update(self,rgb,q):
        im=rectify(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA),camera(q))
        rim=locate(im)
        other=self.anchor.locate(im)
        good=bool(rim is not None and rim[3] is not None and rim[2]>=2.)
        alt=bool(other is not None and other[1]>.37)
        agreed=bool(good and alt and np.linalg.norm(rim[0]-other[0])<.06)
        conflict=bool(good and alt and not agreed)
        center=rim[0] if good else other[0] if alt else None
        if conflict or (center is not None and not (.12<center[0]<.8 and -.85<center[1]<-.1)):center=None
        if center is None:self.frames.clear()
        else:self.frames.append((center,good,agreed))
        locked=False
        if len(self.frames)==self.frames.maxlen:
            pts=np.array([t[0] for t in self.frames])
            locked=bool(np.max(np.linalg.norm(pts-np.median(pts,axis=0),axis=1))<.065)
        self.log.append([int(good),int(alt),int(agreed),int(conflict),int(locked),
                         *(center if center is not None else [0.,0.]),other[1] if other else 0.])
        return center if locked else None
