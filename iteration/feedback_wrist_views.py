"""TRAIN-only multistage wrist views from still-loaded and released sponge grips."""
from pathlib import Path
import json,numpy as np,cv2
from feedback_field_data import S,sha,D
from feedback_pad_fit import X,L,C
from sponge_motion import green
cv2.setNumThreads(1)
def sample_at(k):
    ep,i,u,v,offset,length=L[k,:6].astype(int)
    x=X[offset:offset+length]
    tip=x[:,11:14]-.21*x[:,14:17]
    body=tip[:,:2]-C
    low=(tip[:,2]>.87)&(tip[:,2]<1.11)&(x[:,1]>1.)&(x[:,1]<1.65)
    sides=np.abs(body).max(1)
    valid=(np.abs(body)<.350).all(1)
    req=[]
    # Index the same recorded video row as the public robot observation.
    high=(tip[:,2]>1.22)&(x[:,0]>96)&(x[:,1]>1.)&(x[:,1]<1.65)
    if high.any():req.append((int(np.flatnonzero(high)[0]),'carry'))
    z=low&valid&(sides<.225)
    if z.any():req.append((int(np.where(z,tip[:,2],np.inf).argmin()),'floor'))
    for j,label in enumerate(('x_pos','x_neg','y_pos','y_neg')):
        d=body[:,j//2]*(-1 if j%2 else 1)
        z=low&valid&(d>.240)&(abs(body[:,1-j//2])<.230)
        if z.any():req.append((int(np.where(z,d,-np.inf).argmax()),label))
    return [(int(u+x[j,0]),s,float(x[j,1]))for j,s in req]
def main():
    idx=S/'train-index.json'
    assert sha(idx)=='a586806325e21eb47759b8e3e5ffba767d8868d691dd13b2b8e1a311a1a72299'
    meta=json.load(open(idx))['records']
    assert all(v['split']=='train'for v in meta)and len(L)==800
    loc=D/'wrist-contact-v1'
    loc.mkdir(exist_ok=True)
    for k in range(len(L)):
        ep,i,u,v=L[k,:4].astype(int)
        assert meta[i]['source_episode']==ep
        tag=loc/f'{i:04d}.json'
        if tag.is_file():continue
        wanted=sample_at(k)
        for off in (-35,48,110):
            before=u+off if off<0 else v+off
            if before in range(meta[i]['frames']):wanted.append((before,'before'if off<0 else 'released',None))
        path=S/f'videos/chunk-000/observation.images.right_hand_camera_rgb/episode_{i:06d}.mp4'
        r=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        assert r.isOpened() and int(r.get(cv2.CAP_PROP_FRAME_COUNT))==meta[i]['frames'],i
        rows=[]
        for t,label,angle in sorted(wanted):
            r.set(cv2.CAP_PROP_POS_FRAMES,t)
            ok,bgr=r.read()
            assert ok and abs(r.get(cv2.CAP_PROP_POS_FRAMES)-t-1)<.1
            detection=green(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            rows.append([label,angle,None if detection is None else detection.tolist()])
        r.release()
        tmp=tag.with_suffix('.part')
        tmp.write_text(json.dumps(rows));tmp.replace(tag)
        if (k+1)%60==0:print(k+1,flush=True)
    print('TRAIN captures complete',len(L))
if __name__=='__main__':main()
