from aim_policy import *
from grip_validation import done,folder
def check():
    cv2.setNumThreads(1)
    cases=[(5,2),(10,7),(11,5),(10,4),(7,2),(8,4)]
    X=[];pic=[]
    for s,k in cases:
        r=done(f'guardedC{s:02d}')[k];f=folder(r)
        t=r['first_close']//4
        idx=np.arange(t-10,t+5)
        z=np.load(f/'robot.npz')
        X.append(state(*[torch.from_numpy(v).float() for v in (z['q'][idx],z['prev'][idx],z['prev'][idx-2])]))
        c=cv2.VideoCapture(str(next(f.rglob('right_hand_camera_rgb.mp4'))))
        c.set(1,4*(idx[0]-2))
        frames=[]
        for j in range(4*(len(idx)+2)):
            if not c.grab():break
            if j%4==0:frames.append(cv2.resize(c.retrieve()[1],(96,96),interpolation=cv2.INTER_AREA)[:,:,::-1])
        c.release()
        pic.extend([np.stack([a,b]) for a,b in zip(frames,frames[2:])])
    x=torch.cat(X);img=torch.from_numpy(np.stack(pic))
    for i in (1,3):
        p=Aimed(i,'cpu')
        y,f,u=p.eval_batch(x,img)
        print('pair',i)
        for j,case in enumerate(cases):
            b=slice(j*15+5,j*15+12)
            print(case,'grip',np.round(f[b,0,1].sigmoid().numpy(),2),'goal',np.round(u[b,3].sigmoid().numpy(),2) if i==3 else '', 'reach',np.round(y[b,0,3:6].mean(0).numpy(),2))
    print('done')
if __name__=='__main__':check()
