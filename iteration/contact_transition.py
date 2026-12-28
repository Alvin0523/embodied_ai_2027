"""Visual conditions for passing from coordinated approach to raising the lid."""
from lid_guard import BASE,cv2,np
import json
FILE=BASE/'contact-alignment-v1.npz'
def thumb(img):
    z=cv2.resize(img,(32,24),interpolation=cv2.INTER_AREA).mean(2).astype('f')
    z=z[7:19,5:27].ravel()
    z-=z.mean()
    return z/max(np.linalg.norm(z),1.)
def samples(f):
    cap=cv2.VideoCapture(str(next(f.parent.rglob('first_person_camera_rgb.mp4'))))
    buf=[]
    for t in range(0,261):
        assert cap.grab()
        if t%4==0:buf.append(thumb(cap.retrieve()[1]))
    cap.release()
    return np.stack(buf)
if __name__=='__main__':
    cv2.setNumThreads(1)
    rows=[]
    for stage in ['lidonly','lidmean','lidhold','guarded']:
        for f in sorted((BASE/stage).glob('*/summary.json')):
            r=json.loads(f.read_text());a=samples(f)
            rows.append((stage,r['k'],r['transfer'],'1b_lid_stable_open' in r['scores'],a))
    templates=np.stack([a[t//4] for s,k,t,good,a in rows if s!='guarded' and good and 150<=t<=168])
    np.savez(FILE,prototypes=templates)
    for s,k,t,good,a in rows:
        sim=(a@templates.T).max(-1)
        y=np.lib.stride_tricks.sliding_window_view(sim,3).mean(1)
        print(s,k,t,int(good),np.round(max(y[:32]),2),np.round(max(y[32:42]),2),
              [int((np.flatnonzero(y>v)[0]+2)*4) if (y>v).any() else None for v in (.72,.76,.8,.84,.88,.92)],flush=True)

class Aligned:
    """Secondary visual signal for approaches the learned readiness head misses."""
    def __init__(self):
        with np.load(FILE) as z:self.bank=z['prototypes']
        self.scores=[]

    def ready(self,image,signal):
        self.scores.append(float((self.bank@thumb(image)).max()))
        return ((signal and min(self.scores[-2:])>.85) or
                (len(self.scores)>=6 and min(self.scores[-6:])>.885))

class PeakAligned(Aligned):
    """Handoff near a brief visual match before the robot rolls past the chamber."""
    def ready(self,image,signal):
        super().ready(image,False)
        z=self.scores
        if len(z)<3:return False
        match=min(z[-3:])>.895
        sustained=len(z)>=6 and min(z[-6:])>.885
        return sustained or (match and (signal or z[-1]<z[-2]))
