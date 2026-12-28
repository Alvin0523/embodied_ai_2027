"""Frame retrieval for the approach handover. The bank stores no demonstration actions."""
from contact_transition import thumb,cv2,BASE,np,samples,json
from pathlib import Path
FILE=BASE/'training-views-v1.npz'
REACH=BASE/'training-views-v2.npz'
def build(reach=False):
    feats=[];rows=[]
    for f in sorted(Path('out/grounded/views').glob('*.npz')):
        if json.loads((Path('out/galbot-live/validated')/f.name.replace('npz','json')).read_text())['split']!='train':continue
        with np.load(f) as d:
            t=d['ix'];y=d['y'][:,0]
            wheels=y[:,16:]
            base=wheels@np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]])/4
            xy=np.cumsum(base[:,:2]*np.diff(t,append=t[-1])[:,None]/50,axis=0)
            # Label examples of reaching the chamber after the sideways drive.
            pre=(t<d['bounds'][1])&(t<d['bounds'][2])&(y[:,15]>0)
            pose=((xy[:,1]>.74)&(np.max(y[:,[0,7]],axis=1)>.43)) if reach else xy[:,1]>.64
            onset=np.flatnonzero(pre&pose&(np.linalg.norm(base,axis=1)<.18)&
                                 (np.min(y[:,[2,9]],axis=1)>1.13)&(np.max(y[:,[2,9]],axis=1)<1.31))
            if not len(onset):continue
            i=int(onset[0])
            feats.append(thumb(d['images'][i,0]))
            rows.append([int(f.stem),int(t[i])])
    print('Arrival examples',len(rows),np.percentile(np.array(rows)[:,1],[5,50,95]))
    assert len(rows)>(65 if reach else 100)
    np.savez(REACH if reach else FILE,prototypes=np.stack(feats),source=np.array(rows))

if __name__=='__main__':
    build()
    build(True)
