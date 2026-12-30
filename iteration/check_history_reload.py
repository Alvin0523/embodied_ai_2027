"""Confirm both history adapters reload against held-out observations before the live comparison."""
from history_eval import HistoryPolicy,torch
from pathlib import Path
from progress_watch import atomic,read,O
import gc,json
S=Path('out/approach-study/confirm')
def check():
    rows=[]
    for k in (0,2):
        p,=sorted((S/'hfit').glob(f'{k}-*/0-*.json'),key=lambda f:read(f)['step'])[:1]
        z=read(p)
        ref=[read(q) for q in (S/'fit').glob(f'{k}-*/0-*.json') if read(q)['step']==z['step']]
        assert len(ref)==1 and ref[0]['draw_hash']==z['draw_hash']
        m=HistoryPolicy(0,z['step'],checkpoint_dir=p.parent)
        assert torch.isfinite(m.ad.W).all() and m.ad.W.detach().abs().max()>0
        m.check()
        assert len(m.mem.buf)==0 and not m.trace
        rows.append(dict(seed=z['continuation_seed'],updates=z['step'],episodes=z['episodes'],matched_order=True,passed=True))
        print('PASS',rows[-1],flush=True)
        del m
        gc.collect();torch.cuda.empty_cache()
    atomic(O/'GalBot-history-reload.json',json.dumps(rows,indent=2))
if __name__=='__main__':check()
