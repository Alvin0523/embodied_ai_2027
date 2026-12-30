"""Filter the long axis of a rectangular target, whose sign is ambiguous."""
import numpy as np
class Axis:
    def __init__(self):self.last=None
    def update(self,views):
        q=np.asarray([v[1] for v in views])
        # A line and its opposite represent the same orientation. A regular
        # median near -90 / +90 degrees can incorrectly point at 0 degrees.
        base=q[0] if self.last is None else self.last
        delta=np.median((q-base+np.pi/2)%np.pi-np.pi/2)
        self.last=float(np.clip(base+np.clip(delta,-.10,.10),-np.pi/2,np.pi/2))
        return self.last
def check():
    a=Axis()
    def window(q):return [(None,v) for v in np.radians(q)]
    assert abs(abs(a.update(window([89,-89,88,-88])))-np.pi/2)<.01
    assert np.isclose(Axis().update(window([3,5,6,8])),np.radians(5.5))
    from active_progress import D,O,read,atomic
    from sponge_follow import detect,cv2
    from collections import deque
    import json
    cv2.setNumThreads(1)
    output=[]
    for f in sorted((D.parent/'assisted').glob('a7-*/summary.json')):
        r=read(f);t=r.get('permit')
        if t is None:continue
        clip=cv2.VideoCapture(str(next(f.parent.rglob('first_person_camera_rgb.mp4'))))
        clip.set(1,t)
        views=deque(maxlen=4);a=Axis();yaw=[];missing=0
        with np.load(f.parent/'robot.npz') as z:q=z['q']
        for i in range(t,min(r.get('next_grip') or r['steps'],len(q)*4)):
            if not clip.grab():break
            if i%4:continue
            pt=detect(clip.retrieve()[1][:,:,::-1],q[i//4],views[-1][0] if views else None)
            if pt is None:
                missing+=1
                if missing>7:views.clear()
                continue
            missing=0;views.append(pt)
            if len(views)>=3:yaw.append((np.median([v[1] for v in views]),a.update(views)))
        clip.release()
        if len(yaw)<2:continue
        jumps=np.degrees(abs(np.diff(yaw,axis=0)))
        row=dict(trial=f.parent.name,frames=len(yaw),peak_step_deg=jumps.max(0).round(2).tolist(),steps_above_35deg=(jumps>35).sum(0).tolist(),max_abs_filtered_deg=float(np.abs(np.degrees(np.asarray(yaw)[:,1])).max()))
        print(row,flush=True);output.append(row)
    atomic(O/'GalBot-axis-check.json',json.dumps(output,indent=2))
if __name__=='__main__':check()
