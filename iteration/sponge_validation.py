"""Replay only public observations around dev close. Test whether the grip condition can be reached."""
from sponge_follow import *
from types import SimpleNamespace
def run():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    eligible=[]
    for p in sorted((F/'sponge-grip').glob('???.npz')):
        with np.load(p) as z:
            if not z['dev']:continue
            im=z['im'];q=z['raw'];a=z['cmd']
        with np.load(F/'cache'/p.name) as d:
            i=np.flatnonzero(d['ix']==d['u'])[0]
            wrist=d['images'][i,1]
        obs={CAMS[0]:im,CAMS[2]:wrist,'gripper_pos':[0.,0.]}
        obj=Sponge(True,True)
        m=SimpleNamespace(close_tick=None,close=0)
        raw=torch.tensor(q[None]).float();prev=torch.tensor(a[None]).float()
        for j in range(3):
            u=obj.act(m,obs,raw,prev,j*4,torch.zeros(4,21),torch.zeros(4,3))
            assert u.shape==(16,20) and torch.isfinite(u).all() and (u[:,15]>0).all()
        if not obj.history:eligible.append([0]*5);continue
        row=obj.history[-1]
        x,y,A=row[12:15];on=abs(x-obj.screen[1,0])<10 and abs(y-obj.screen[1,1])<10 and A>.60*obj.screen[0,2]
        error=np.linalg.norm(np.array(row[1:3])-row[4:6])
        eligible.append([1,int(on),int(error<.048 and abs(row[6]-obj.z)<.04),int(np.linalg.norm(row[10:12])<.04),row[-1]])
    print('dev examples',len(eligible),'detected, wrist visible, aligned, stopped, all',np.sum(eligible,axis=0))
if __name__=='__main__':run()
