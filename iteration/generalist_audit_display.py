"""Independent visual approach reference from the chamber's black front indicator."""
from pathlib import Path
import numpy as np,cv2,av,torch
from generalist_audit import D,read,write
from generalist_audit_camera import geom,model_rows,npz
from ground_data import load

T=np.array([120,160,200,240,280])
cv2.setNumThreads(1)
def candidates(im,level):
    # The fixed black display is a wide, solid dark rectangle.
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    binary=cv2.morphologyEx((gray<level).astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    found=[]
    for contour in contours:
        area=cv2.contourArea(contour)
        if area<450:continue
        (x,y),(w,h),a=cv2.minAreaRect(contour)
        if h>w:w,h,a=h,w,a-90.
        if not 55<w<380 or h<=16 or not 1.9<w/h<6.7 or abs(a)>38:continue
        if not 70<x<570 or not 175<y<465 or area/(w*h)<.70:continue
        if np.min(contour[:,:,1])<=0 or np.max(contour[:,:,1])>=479:continue
        found.append((x,y,w,h,a))
    return np.array(found).reshape(-1,5)
def display(im):
    a=np.concatenate([candidates(im,t)for t in range(29,94,5)])
    if len(a)<2:return np.full(5,np.nan)
    stable=[]
    for p in a:
        same=(np.linalg.norm(a[:,:2]-p[:2],axis=1)<5)&(abs(a[:,2]-p[2])<.10*p[2])&(abs(a[:,4]-p[4])<7)
        if same.sum()<2:continue
        stable.append(np.median(a[same],axis=0))
    if not stable:return np.full(5,np.nan)
    values=np.array(stable)
    center=np.median(values,0)
    if np.linalg.norm(values[:,:2]-center[:2],axis=1).max()>8:return np.full(5,np.nan)
    return center

def collect(folder,episode):
    if episode>=0:
        path,_,q=load(int(episode))
        p=next((path/'videos/observation.images.first_person_camera_rgb').rglob('*.mp4'))
        sample=q[T]
    else:
        p=next((folder/'run/episodes').rglob('first_person_camera_rgb.mp4'))
        z=npz(folder,'robot')
        idx=np.searchsorted(z['tick'],T)
        assert np.array_equal(z['tick'][idx],T)
        sample=z['q'][idx]
    with av.open(str(p))as src:
        src.streams.video[0].thread_count=1
        vals=[]
        stream=src.streams.video[0]
        fps=30 if episode>=0 else 50
        src.seek(int(T[0]/(fps*stream.time_base)),stream=stream,backward=True)
        for f in src.decode(video=0):
            j=round(f.pts*stream.time_base*fps)
            if j in T:
                im=f.to_ndarray(format='bgr24')
                assert im.shape==(480,640,3)
                vals.append(display(im))
            if j>=T[-1]:break
    assert len(vals)==len(T)
    w,uv,R=geom(sample)
    return np.array(vals),uv

def metrics(box,uv):
    centers=box[:,:2]
    width=box[:,2]
    gap=uv-centers[:,None]
    normalized=gap/width[:,None,None]
    return dict(box=box,uv=uv,delta=gap,relative=normalized)
def basic(records):
    all_box=np.array([r['box']for r in records])
    return dict(n=len(records),visible=np.isfinite(all_box[:,:,0]).sum(0).tolist(),
        median=np.nanmedian(all_box,axis=0).round(2).tolist())
def cleaned(data):
    if isinstance(data,(list,np.ndarray)):return [cleaned(r)for r in data]
    if isinstance(data,dict):return {k:cleaned(v)for k,v in data.items()}
    if np.issubdtype(type(data),np.floating):return round(float(data),3) if np.isfinite(data) else None
    return data
def main():
    torch.set_num_threads(1)
    with np.load(D/'camera-reference.npz')as z:labels=z['labels']
    # One of every four matched training starts, all matched development starts.
    cache=D/'camera-display-reference-v2.npz'
    if cache.exists():
        with np.load(cache)as z:items=z['items'];arr=z['arr'];xy=z['xy']
    else:
        items=np.vstack([labels[labels[:,1]==0][::4],labels[labels[:,1]==1]])
        arr,xy=[np.array(d)for d in zip(*(collect(None,i)for i,_,_ in items))]
        np.savez(cache,items=items,arr=arr,xy=xy)
    demos=[metrics(box,uv)for box,uv in zip(arr,xy)]
    train=[v for v,row in zip(demos,items) if not row[1]]
    dev=[v for v,row in zip(demos,items) if row[1]]
    print('train',basic(train),'dev',basic(dev),flush=True)
    trials=[]
    for r in model_rows():
        if r['scene'] not in (7458,5213):continue
        p=Path(r['folder'])
        view=metrics(*collect(p,-1))
        print(r['variant'],r['scene'],np.round(view['box'][:,:3]).tolist())
        trials.append(dict(variant=r['variant'],scene=r['scene'],**view))
    write('camera-display.json',cleaned(dict(ticks=T.tolist(),train=basic(train),dev=basic(dev),
        reference=[dict(episode=int(row[0]),dev=bool(row[1]),**v)for v,row in zip(demos,items)],trials=trials)))
def report():
    d=read(D/'camera-display.json')
    j=d['ticks'].index(160)
    groups={'Train subset':[x for x in d['reference'] if not x['dev']],
            'Development':[x for x in d['reference'] if x['dev']]}
    for key in ('trajectory-2519','prior-2519','measured-2519'):
        groups[key]=[x for x in d['trials'] if x['variant']==key and x['scene'] in (7458,5213)]
    summary={}
    lines=['# Chamber alignment at tick 160','',
       'The first two rows show four matching development demonstrations. The next three rows show V3 trajectory, V4 prior and V4 measured on the two nominal starts, 7458 and 5213. Yellow marks the fixed front display. The green and red crosses are the model’s projected left and right wrist control origins. They sit behind the fingertips. The images are half resolution and every measurement below uses native 640 × 480 pixels.','',
       '![Four demonstration views and six evaluations](camera-160.jpg)','',
       '| Group | Seen | Display center XY | Width | Left origin minus center XY | Right origin minus center XY |',
       '| --- | --- | --- | ---: | --- | --- |']
    def xy(v):return ', '.join(str(round(float(x))) for x in v)
    for group,rows in groups.items():
        b=np.array([x['box'][j]for x in rows],float)
        ok=np.isfinite(b).all(1)
        pos=np.array([x['delta'][j]for x in rows],float)[ok]
        mark=np.median(b[ok,:3],0)
        offsets=np.median(pos,0)
        lines.append(' | '.join(['| '+group,f'{int(ok.sum())}/{len(ok)}',xy(mark[:2]),str(round(mark[2])),
                                  xy(offsets[0]),xy(offsets[1])+' |']))
        summary[group]=dict(visible=int(ok.sum()),n=len(ok),median_panel=mark.tolist(),median_wrist_offsets=offsets.tolist(),
                            width_interval=np.percentile(b[ok,2],[10,90]).tolist())
    lines+=['','The control landmark is the black display below the lid. The detector searches for one rectangular dark region with consistent center, scale and tilt across intensity thresholds. The four development and six evaluation matches were checked visually. Rows with missing or ambiguous landmarks do not contribute to medians. The training subset uses one in four exact-reset examples, and its visible cases may be biased by illumination and occlusion. The displayed panel size reflects camera position and orientation. It does not give a fixed correction to travel distance.',
           '','The [full trajectory audit](camera-wrists.md) compares every measured pose against all 131 matching training starts, independent of this display detector.']
    write('camera-160.json',summary)
    (D/'camera-160.md').write_text('\n'.join(lines)+'\n')

def montage():
    from ground_data import record
    d=read(D/'camera-display.json')
    j=d['ticks'].index(160)
    demos=[r for r in d['reference'] if r['dev']]
    panels=[next(x for x in d['trials'] if x['variant']==variant and x['scene']==scene)
             for variant in ('trajectory-2519','prior-2519','measured-2519') for scene in (7458,5213)]
    live=list(model_rows())
    images=[]
    for row in demos+panels:
        if 'episode' in row:
            meta=record(row['episode'])
            assert meta['split']=='dev'
            p=next((Path(meta['path'])/'videos/observation.images.first_person_camera_rgb').rglob('*.mp4'))
            fps=30
        else:
            r=next(item for item in live if all(item[k]==row[k]for k in ('variant','scene')))
            p=next((Path(r['folder'])/'run/episodes').rglob('first_person_camera_rgb.mp4'))
            fps=50
        with av.open(str(p))as src:
            t=src.streams.video[0]
            t.thread_count=1
            src.seek(int(160/(fps*t.time_base)),stream=t,backward=True)
            for f in src.decode(video=0):
                if round(f.pts*t.time_base*fps)!=160:continue
                im=f.to_ndarray(format='bgr24')
                x,y,w,h,a=row['box'][j]
                cv2.polylines(im,[cv2.boxPoints(((x,y),(w,h),a)).astype('i')],True,(30,220,255),2)
                for k,(u,v) in enumerate(row['uv'][j]):
                    cv2.drawMarker(im,(int(u),int(v)),[(0,255,0),(0,0,255)][k],cv2.MARKER_CROSS,27,3)
                images.append(cv2.resize(im,(320,240)))
                break
    assert len(images)==10
    assert cv2.imwrite(str(D/'camera-160.jpg'),np.vstack([np.hstack(images[k:k+2])for k in range(0,len(images),2)]))
if __name__=='__main__':
    import sys
    if '--report' not in sys.argv:main()
    if '--montage' in sys.argv:montage()
    report()
