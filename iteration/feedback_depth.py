"""Offline camera and geometry comparison on recorded GalBot development presses.
The estimator is never a source of task state. Score is used as a post-run label.
"""
from pathlib import Path
import os,time,json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
import torch
from transformers import AutoImageProcessor,AutoModelForDepthEstimation
torch.set_num_threads(2)
cv2.setNumThreads(1)
D=Path('out/recheck/field')
H=Path('out/recheck/hybrid')
SHA='5426e4f0f36572d16453bbda7a8389317b1bef99'
home=Path('.cache/hub/models--depth-anything--Depth-Anything-V2-Small-hf/snapshots')/SHA
@torch.inference_mode()
def predict(im):
    # Preserve input aspect ratio and use the model's native transformer pitch.
    pix=processor(images=im,return_tensors='pt')['pixel_values']
    raw=model(pixel_values=pix).predicted_depth
    return raw[0].cpu().numpy()

def start():
    global model,processor
    print('loading',SHA,(home/'model.safetensors').stat().st_size,flush=True)
    processor=AutoImageProcessor.from_pretrained(home,local_files_only=True)
    model=AutoModelForDepthEstimation.from_pretrained(home,local_files_only=True,use_safetensors=True).eval()
    print(type(model).__name__,'estimation',model.config.depth_estimation_type)
def frames(path,ii):
    reader=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert reader.isOpened()
    # Frames represent camera images recorded with the actions.
    fps=reader.get(cv2.CAP_PROP_FPS)
    assert abs(fps-50)<.01,fps
    n=-1
    try:
        for idx in ii:
            if n==-1 or idx-n>220:
                reader.set(cv2.CAP_PROP_POS_FRAMES,int(idx));n=idx-1
            while n+1<idx:assert reader.grab();n+=1
            ok,im=reader.read();n+=1
            assert ok and n==idx
            yield cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    finally:reader.release()

from tray_geometry import camera,arms,transform,pixels
DEST=D/'depth-wall-v1'
def cases():
    for summary in sorted(H.glob('*/*/*/summary.json'),key=lambda p:int(p.parent.parent.name)if p.parent.parent.name.isdigit()else -1,reverse=True):
        d=summary.parent
        s=json.load(open(summary))
        if (s.get('assisted') or not s.get('verified_sponge') or s.get('premature') or s.get('unsupported')
            or s.get('dock_ticks') or '4b_wipe_wall_x_pos' not in s.get('points',{}) or not (d/'robot.npz').is_file()):continue
        if not (d/'handoff.json').is_file():continue
        h=json.load(open(d/'handoff.json'))
        ticks={v['phase']:int(v['tick'])for v in h.get('wiped',[]) if isinstance(v,dict)}
        if not set(('wall','dwell','exit'))<=ticks.keys() or ticks['exit']-ticks['dwell']<40:continue
        if ticks['dwell']-ticks['wall']<12:continue
        vid=next(d.glob('run/episodes/*/*/episode_000000/first_person_camera_rgb.mp4'),None)
        if not vid or not vid.stat().st_size:continue
        yield (d,s,vid,ticks['dwell'])
def observable(z,i,bgr,pred):
    # Localize only the turquoise material near the projected right finger.
    q=z['q'][i];w=transform(q,arms[1]);c=camera(q)
    disp=w[:3,3]-.28*w[:3,0]
    uv=pixels(c,disp)
    u,v=np.rint(uv).astype(int)
    gray=np.mean(bgr,axis=-1)
    yy,xx=np.ogrid[:480,:640]
    region=(xx-u)**2+(yy-v)**2<34**2
    r,g,b=bgr.astype('f').transpose(2,0,1)
    visible=region&(g-r>20)&(b-r>15)&(g>65)&(abs(g-b)<69)
    y,x=np.where(visible)
    seen=len(x)>=10
    if seen:
        cx,cy=np.median(x),np.median(y)
        cov=np.cov(x,y)
        lam,U=np.linalg.eigh(cov)
        axis=U[:,-1]
        texture=[2*axis[0]*axis[1],axis[0]**2-axis[1]**2,np.log1p(len(x)),np.sqrt(lam[-1])]
    else:
        cx,cy=uv
        texture=[0.,0.,0.,0.]
    optical=(disp-c[:3,3])@c[:3,2]
    a=R.from_quat(z['r'][i,1]).as_matrix()
    # Keep measured hand orientation and aperture separate from image features.
    geo=np.r_[a[:,0],a[:,1],z['g'][i,1],z['p'][i,1,2],optical]
    visual=np.r_[float(seen),(np.array([cx,cy])-uv)*optical/198.967,texture]
    p=cv2.resize(pred,(640,480),interpolation=cv2.INTER_LINEAR)
    lo,hi=np.percentile(p,[5,95])
    scale=max(hi-lo,.001)
    center=(xx-cx)**2+(yy-cy)**2<8**2
    depth=float(np.median(p[visible if seen else center]))
    band=abs(yy-cy)<10
    # Local relative range to either side of the pad, including the wall.
    dep=np.r_[depth,(depth-lo)/scale, np.std(p[center])/scale,
              [(np.median(p[band&(xx>cx+k-6)&(xx<cx+k+6)])-depth)/scale for k in (-30,20,35)]]
    assert np.isfinite(np.r_[geo,visual,dep]).all()
    return dict(pose=geo.tolist(),rgb=visual.tolist(),depth=dep.tolist(),
                projected=uv.tolist(),center=[float(cx),float(cy)])
def main():
    DEST.mkdir(exist_ok=True)
    jobs=list(cases())
    print('trials',len(jobs),'starts',sorted(set(s['scene']for _,s,_,_ in jobs)))
    start()
    for d,s,vid,t in jobs:
        ident=d.parent.name+'_'+d.name
        dest=DEST/(ident+'.json')
        if dest.exists():continue
        ii=t+np.array([-12,4,20,36])
        z=np.load(d/'robot.npz')
        # Score and scene enter only this offline evaluation record.
        assert (ii%4==0).all()
        samples=[]
        for tick,im in zip(ii,frames(vid,ii),strict=True):
            v=observable(z,tick//4,im,predict(im))
            samples.append(v)
        assert len(samples)==4
        z.close()
        row=dict(job=ident,start=s['scene'],ticks=ii.tolist(),samples=samples,
                 label=int(s['points']['4b_wipe_wall_x_pos']),model=SHA)
        tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(row));tmp.replace(dest)
        print(ident,s['scene'],row['label'],int(sum(v['rgb'][0]for v in samples)),flush=True)
if __name__=='__main__':main()
