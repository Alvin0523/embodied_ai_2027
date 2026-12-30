"""Offline audit only. The saved actions are authoritative. Camera reconstructions are approximate."""
import json,time
from pathlib import Path
import torch,numpy as np,cv2
from mv_pick import CAMS, MultiPickup,command
from aim_policy import Aimed
from aim_data import state
from generalist_report import O, save_file
H=Path('out/recheck/hybrid')
D=Path('out/recheck/dock/ask')
D.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text())
def cases():
    folders=[*H.glob('panel-*/*/*/summary.json'),H/'dock-v3/99863/0/summary.json']
    for f in sorted(folders,key=lambda f:(int(f.parent.parent.name),int(f.parent.name))):
        d=read(f)
        if d['stable'] is None or d['premature'] or d['unsupported']:continue
        yield f.parent,d
def clips(p,ix):
    all_ix=np.unique(np.r_[ix,ix-2])
    assert min(all_ix)>0
    images=np.empty((len(all_ix),3,72,72,3),np.uint8)
    wrist=np.empty((len(all_ix),96,96,3),np.uint8)
    for c,k in enumerate(CAMS):
        file=next((p/'run').rglob(k+'.mp4'))
        v=cv2.VideoCapture(str(file),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]) if hasattr(cv2,'CAP_PROP_N_THREADS') else cv2.VideoCapture(str(file))
        assert v.isOpened() and abs(v.get(cv2.CAP_PROP_FPS)-50)<.01
        start=4*int(all_ix[0]);v.set(cv2.CAP_PROP_POS_FRAMES,start)
        for a,j in enumerate(all_ix):
            for _ in range(int(j)*4-start):assert v.grab()
            ok,bgr=v.read()
            start=int(j)*4+1
            assert ok and int(v.get(cv2.CAP_PROP_POS_FRAMES))==start
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            images[a,c]=cv2.resize(rgb,(72,72),interpolation=cv2.INTER_AREA)
            if c==2:wrist[a]=cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA)
        v.release()
    old,now=np.searchsorted(all_ix,np.stack((ix-2,ix)))
    return np.concatenate([images[old],images[now]],-1),np.stack([wrist[old],wrist[now]],1)

@torch.inference_mode()
def one(p,d,m,a):
    tag=p.parent.name+'_'+p.name
    ret=dict(job=tag,scene=d['scene'],stable=d['stable'],permission=d['permission'],closed=d['first_close'])
    if d['permission'] is None:return ret
    with np.load(p/'robot.npz') as z:q,prev=z['q'],z['prev']
    with np.load(p/'trace.npz') as z:g,cmd=z['guard'],z['cmd']
    assert g[0,0]==d.get('dock_ticks',0) and np.all(np.diff(g[:,0])==4)
    ix=g[g[:,2]>0,0].astype(int)//4
    if d['first_close'] is not None:ix=ix[ix<=d['first_close']//4]
    assert len(ix)>0 and int(ix[0])*4==d['permission']
    if d['first_close'] is None:assert not (cmd[:,15]<0).any()
    if d['first_close'] is not None:assert int(ix[-1])==d['first_close']//4
    rec=read(p/'recenter.json')
    direct=next((r for r in rec if 'p_old' in r and 'kind' not in r),None)
    ret.update(total=len(g)-int(ix[0])+d.get('dock_ticks',0)//4,enabled=len(ix),longest=max(map(len,np.split(ix,np.where(np.diff(ix)>1)[0]+1))),observed=direct is not None)
    im,w=clips(p,ix)
    x=state(*[torch.as_tensor(u,dtype=torch.float32) for u in (q[ix],prev[ix],prev[ix-2])])
    trace=[]
    for j in range(0,len(x),64):
        sub=slice(j,j+64)
        xx=x[sub]
        pics=torch.from_numpy(im[sub])
        out=torch.stack([net.targets(net(pics,xx)[0],xx) for net in m.models]).mean(0)
        action=command(out).numpy()
        _,_,aux=a.eval_batch(xx,torch.from_numpy(w[sub]))
        score=aux[:,3].sigmoid().numpy()
        asked=(action[:,:4,15]<0).any(axis=1)
        diff=np.linalg.norm(action[:,0,7:10]-cmd[ix[sub]*4,7:10],axis=1)*1000
        for t,req,view,mm in zip(ix[sub],asked,score,diff):
            trace.append([int(t*4),int(req),float(view),float(mm)])
    tr=np.asarray(trace); req=tr[:,1]>0;ok=tr[:,2]>=.5
    ret.update(request=int(req.sum()),rejected=int((req&~ok).sum()),allowed=int((req&ok).sum()),
        view_at_ask=float(tr[req,2].max()) if req.any() else None,
        median_mm=float(np.median(tr[:,3])),end_ok=bool((req&ok)[-1]),end_req=bool(req[-1]))
    save_file(D/(tag+'.json'),json.dumps(dict(summary=ret,fields=['tick','ask','wrist','command_diff_mm'],trace=trace)))
    return ret
if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(2)
    m=MultiPickup(False,device='cpu');a=Aimed(3,device='cpu')
    for p,d in sorted(cases(),key=lambda t:t[1]['first_close'] is not None):
        tag=p.parent.name+'_'+p.name
        if (D/(tag+'.json')).exists():continue
        row=one(p,d,m,a)
        print(tag,row['scene'],row.get('request'),row.get('allowed'),round(row.get('median_mm',0),2),flush=True)
