"""Collect early public native inputs from the training subset for style identification only."""
from generalist_codec_intent_probe import collect,load,torch,layouts
import sys
sys.path.append("ecm2027_sim_track/.venv/lib/python3.12/site-packages")
from generalist_codec_open import *
TICKS=(0,24,48,96,128,-80,-48,-16)
def main():
    torch.set_num_threads(1)
    events=read(ROOT/'events.json')['records']
    train=index();info=read(OUT/'clearance.json')['rows']
    rows=[];start=time.monotonic()
    for j,(r,v,meta) in enumerate(zip(train,events,info)):
        assert v['episode']==r['episode']==meta['episode']
        candidates=[t if t>=0 else meta['onset']+t for t in TICKS]
        assert min(candidates)==0
        indices=torch.tensor(candidates)[:,None]
        d=collect(v,r,indices,[[v['events'][v['pick'][0]]]]*len(TICKS))
        q0=torch.from_numpy(np.load(OUT/'raw'/f"{r['episode']:03}.npz")['q0'])
        rows.append(dict(episode=d['episode'],vl=d['vl'][:,0,0].clone(),prop=d['prop'][:,0].clone(),
             actual=d['actual'][:,0],zero=q0.abs().max()==0,q0=q0))
        if j%40==0:print('Opening inputs',j,'elapsed',round(time.monotonic()-start,1),flush=True)
    out={k:torch.stack([r[k]for r in rows])for k in rows[0]}
    out['layout']=torch.from_numpy(layouts(out))
    assert out['zero'].sum()==131 and torch.all(out['actual'][:,0]==0)
    dest=OUT/'native.pt';torch.save(out,dest.with_suffix('.tmp'));dest.with_suffix('.tmp').replace(dest)
    print('Locked',len(rows))
if __name__=='__main__':main()
