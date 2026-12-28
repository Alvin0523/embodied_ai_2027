"""Use two sets of training images as an independent pre-contact cue."""
from demo_alignment import FILE as ENTRY
from demo_reach import FILE as REACH
from contact_transition import Aligned,BASE,thumb,np,samples,cv2,json
def nearest(a,f):
    return np.partition(a@f.T,-3,axis=-1)[...,-3:].mean(-1)
def backup(arrive,reach):
    # The first match is often only an approach. Require sustained visual
    # agreement and a subsequent view resembling the beginning of a reach.
    return (len(arrive)>=21 and max(arrive[-21:-16])>.85 and
            min(arrive[-6:])>.73 and min(reach[-3:])>.78 and
            (reach[-1]>=arrive[-1] or min(reach[-4:])>.84))
class Arrival(Aligned):
    def __init__(self):
        super().__init__()
        with np.load(ENTRY) as z:self.entry=z['prototypes']
        with np.load(REACH) as z:self.reach=z['prototypes']
        self.a=[];self.b=[];self.fallback=False
    def ready(self,image,signal):
        normal=super().ready(image,signal)
        z=thumb(image)
        self.a.append(float(nearest(z,self.entry)))
        self.b.append(float(nearest(z,self.reach)))
        self.fallback=not normal and backup(self.a,self.b)
        return normal or self.fallback
if __name__=='__main__':
    cv2.setNumThreads(1)
    import sys
    m=Arrival()
    for stage in sys.argv[1:]:
        for f in sorted((BASE/stage).glob('*/summary.json')):
            r=json.loads(f.read_text())
            a=samples(f)
            x,y=nearest(a,m.entry),nearest(a,m.reach)
            t=next((j*4 for j in range(len(x)) if backup(x[:j+1],y[:j+1])),None)
            print(stage,r['k'],r['transfer'],t,' '.join('%.2f,%.2f'%(x[i],y[i]) for i in [35,40,45]) if stage=='guarded7' else '',flush=True)
