"""Tail camera crops. Opening/closure labels are weak demonstration phase proxies."""
from finish_data import read_frames
from ground_data import load,CAMS,Path,np,cv2
from recheck_dagger import torch,R,sys
def prepare(k):
    cv2.setNumThreads(1)
    d=torch.load(R/'tail'/f'{k:02}.pt',map_location='cpu',weights_only=True)
    out=[]
    for ep in d['ep'].unique().tolist():
        if (R/'STOP').exists():return
        root,a,s=load(ep);p=next((root/'videos'/('observation.images.'+CAMS[0])).rglob('*.mp4'))
        ix=len(a)-np.array([390,330,270,190,110,45,4])
        rgb=read_frames(p,ix)
        # Grayscale in the same geometry as public head RGB. No commands, clocks or scene ids.
        g=np.stack([cv2.resize(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY),(64,48),interpolation=cv2.INTER_AREA) for img in rgb])
        out.append((ep,bool(d['dev'][d['ep']==ep][0]),g))
    e,dev,im=map(np.stack,zip(*out))
    np.savez(R/'lid'/f'{k:02}.npz',episode=e,dev=dev,im=im)
    print(k,len(e),int(dev.sum()),flush=True)
if __name__=='__main__':prepare(int(sys.argv[1]))
