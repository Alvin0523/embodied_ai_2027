"""Offline only. Evaluate additional settled-lid templates with held-out runs."""
import numpy as np,cv2,json
from pathlib import Path
from lid_guard import BASE,load_frames
from progress_watch import atomic,O
D=Path('out/finish/lid')
def views(f):
    name=D/(f.parent.parent.name+'-'+f.parent.name+'.npy')
    if not name.exists():
        c=cv2.VideoCapture(str(next(f.parent.rglob('first_person_camera_rgb.mp4'))))
        from lid_guard import visual
        rows=[]
        for i in range(int(c.get(cv2.CAP_PROP_FRAME_COUNT))):
            if not c.grab():break
            if i%4==0:rows.append(visual(c.retrieve()[1]))
        c.release()
        np.save(name,np.stack(rows))
    return np.load(name)
def main():
    cv2.setNumThreads(1);D.mkdir(exist_ok=True,parents=True)
    bank=[]
    for n in range(5,9):
        for f in sorted((BASE/f'guardedC{n:02d}').glob('*/summary.json')):
            r=json.loads(f.read_text())
            if '1b_lid_stable_open' not in r['scores']:continue
            t=int(np.ceil(r['scores']['1b_lid_stable_open']*12.5))
            end=r['permit']//4 if r['permit'] is not None else t+90
            a=views(f)[t:min(t+90,end):6]
            if len(a):bank.extend(a)
    bank=np.stack(bank)
    print('training templates',bank.shape)
    np.save(D/'prototypes.npy',bank)
    out=[]
    for ss in ['guardedL03','guardedC04']+[f'guardedC{n:02d}' for n in range(9,14)]:
        for f in sorted((BASE/ss).glob('*/summary.json')):
            r=json.loads(f.read_text())
            if r['transfer'] is None:continue
            old=np.load(f.parent/'guard.npy')[:,1];h=np.load(f.parent/'lid-motion.npy')
            a=views(f)
            end=min(len(a),len(h),len(old))
            new=np.maximum((a[:end]@bank.T).max(1),old[:end])
            if len(new)<36:continue
            w=np.lib.stride_tricks.sliding_window_view(new,36)
            valid=(h[35:end,1]>=16)&(h[35:end,2]==0)&(np.arange(35,end)*4>=r['transfer'])
            idx=np.flatnonzero(valid&(w.min(1)>.74)&(w.mean(1)>.81))
            added=(int(idx[0])+35)*4 if len(idx) else None
            oldt=r['permit'] if not r['premature'] else None
            early=added is not None and added/50<r['scores'].get('1b_lid_stable_open',1e6)
            out.append(dict(stage=ss,k=r['k'],old=oldt,new=added,early=early,stable='1b_lid_stable_open' in r['scores']))
        print(ss,len(out),'extra permits',sum(v['new'] is not None and v['old'] is None and v['stable'] for v in out),'early',sum(v['early'] for v in out))
    atomic(O/'GalBot-additional-lid.json',json.dumps(out,indent=2))
if __name__=='__main__':main()
