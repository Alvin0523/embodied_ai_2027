"""Fit three velocity moments on the existing 802-episode training cache only."""
import os
from pathlib import Path
import torch
from generalist_codec_audit import train_rows,save
from generalist_codec import wheel_commands,wheel_coordinates
from generalist_body import warp,unwarp
G=Path('out/recheck/generalist')
TARGET=G/'tracks-v1'/'body.pt'
def main():
    torch.set_num_threads(1)
    rows=train_rows()
    values=[]
    for r in rows:
        i=int(r['episode'])
        d=torch.load(G/'aligned-v1'/f'{i:03}.pt',mmap=True,map_location='cpu',weights_only=True)
        assert not d['dev'].any() and (d['episode']==i).all()
        values.append(d['target'][:,:,[18,19,20,23]])
    coords=torch.cat(values).reshape(-1,4)
    assert coords.shape==(165913*16,4)
    v=coords[:,:3].contiguous()
    p=warp(v)
    stats=dict(mu=p.mean(0),sd=p.std(0))
    assert all(t.shape==(3,) and t.dtype==torch.float32 and torch.isfinite(t).all() for t in stats.values())
    normalized=(p-stats['mu'])/stats['sd']
    restored=unwarp(normalized*stats['sd']+stats['mu'])
    cmd=wheel_commands(coords)
    generated=wheel_commands(torch.cat([restored,coords[:,3:]],1))
    errors=dict(body=float((v-restored).abs().max()),wheel=float((cmd-generated).abs().max()),
                projected_body=float((wheel_coordinates(generated)[:,:3]-v).abs().max()))
    assert max(errors.values())<2.e-6 and torch.isfinite(generated).all()
    test=torch.linspace(-10,10,200001,dtype=torch.float64)
    assert (warp(test).diff()>0).all() and float((unwarp(warp(test))-test).abs().max())<1.e-10
    tiny=torch.tensor([0.,1.e-18,-1.e-18,1.e-12,-1.e-12,1.e-7,-1.e-7])
    assert torch.allclose(unwarp(warp(tiny)),tiny,atol=0,rtol=1.e-6)
    if not TARGET.exists():
        tmp=TARGET.with_suffix('.partial')
        torch.save(stats,tmp)
        os.link(tmp,TARGET)
        tmp.unlink()
    loaded=torch.load(TARGET,weights_only=True,map_location='cpu')
    assert set(loaded)=={'mu','sd'} and all(torch.equal(loaded[k],v) for k,v in stats.items())
    report=dict(episodes=len(values),windows=len(coords)//16,rows=len(coords),errors=errors,**stats)
    save('body-roundtrip.json',report)
    print('PASS',report)
if __name__=='__main__':main()
