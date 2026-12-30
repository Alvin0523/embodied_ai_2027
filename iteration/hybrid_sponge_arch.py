from hybrid_sponge_box import *
from hybrid_sponge_texture import run
import hybrid_sponge_box as module
def more():
    paths=[D.parent/'hybrid/restore-a/97059'/str(k)/'summary.json'for k in (0,2,3)]+[D.parent/'hybrid/guided-a/97167/1/summary.json']
    module.other=OtherTray()
    for k,p in enumerate(paths):
        r=json.loads(p.read_text())
        archived(dict(path=str(p),tick=r['release'],idx=55+k))
        fn=D/'box'/('%03d.npz'%(55+k))
        if not fn.is_file():continue
        key,x=run(fn)
        print(key,len(x),np.round(np.median(x[-16:],axis=0),3))
if __name__=='__main__':more()
