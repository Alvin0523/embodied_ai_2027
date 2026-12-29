"""Public camera and measured finger evidence for a separate next-grip interlock."""
from seat_check import np,cv2,crop,deque,F
yy,xx=np.ogrid[-63:64,-63:64]
middle=(xx**2+yy**2)<25**2
class Seated:
    def __init__(self,rotated_hint=False):
        self.rotated_hint=rotated_hint
        self.history=deque(maxlen=16)
        self.log=[]
    def update(self,rgb,q,angle,elapsed):
        patch=crop(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA),q,rotated_hint=self.rotated_hint)
        return self.vote(patch,angle,elapsed)
    def vote(self,patch,angle,elapsed):
        # Verify a stationary, dark, high-contrast handle near the box center.
        # Counterexamples include a reflective empty tray and a disc on its edge.
        if patch is None or angle>.45 or elapsed<20:
            self.history.clear()
            return False
        g=patch[0].mean(2).astype('f')
        edge=np.mean(np.abs(g-cv2.GaussianBlur(g,(11,11),3))[middle])
        dark=np.mean(g[middle]<100)
        dev=np.std(g[middle])
        if self.history and elapsed-self.history[-1][0]!=4:self.history.clear()
        self.history.append((elapsed,edge,dark,dev,*patch[1]))
        v=np.array(self.history)
        displacement=np.linalg.norm(v[:,4:6]-np.median(v[:,4:6],axis=0),axis=1).max()
        e,d,s=np.median(v[:,1:4],axis=0)
        valid=bool(len(v)==16 and elapsed>=92 and displacement<.025 and e>15 and d>.12 and s>53)
        self.log.append([elapsed,e,d,s,displacement,float(valid)])
        return valid

def review():
    results=[]
    for f in sorted((F/'seat-traces').glob('*.npz')):
        z=np.load(f);m=Seated();first=None
        for im,row in zip(z['im'],z['key']):
            ok=m.vote((im,row[2:4],row[-1]),row[1],row[0])
            if ok and first is None:first=(row[0]+z['tick'])/50
        ok=bool(z['box']>0 and first is not None and first>=float(z['box']))
        results.append((f.stem,float(z['box']),first,ok))
        if first or float(z['box'])>0:print(f.stem,'box',z['box'],'first',first,'ok',ok)
    print('all',len(results),'misses',sum(box>0 and not ok for _,box,_,ok in results),'false or early',sum(first is not None and not ok for _,_,first,ok in results))
    assert not any(first is not None and not ok for _,_,first,ok in results)
if __name__=='__main__':review()
