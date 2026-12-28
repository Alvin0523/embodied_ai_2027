"""Build exact full-width centered-kernel inputs for V6 4x4 pooling and 8x8 raw patches."""
from generalist_codec_observe_cache import *
def main():
    torch.set_num_threads(1)
    t=time.monotonic()
    assert read(ROOT/'index.json')['ready']
    raw=load(ROOT/'native.pt');N=len(raw)
    for spatial in (4,8):
        dest=ROOT/f'gram-{spatial}.pt'
        if dest.exists():continue
        arrays={}
        for i,name in enumerate(('head','left','right')):
            x=raw[:,i].float()
            if spatial==4:x=x.reshape(N,4,2,4,2,2048).mean((2,4))
            unit=layer_norm(x,(2048,)).flatten(1)
            del x
            arrays[name]=(unit@unit.T).double()/unit.shape[1]
            assert arrays[name].isfinite().all() and (arrays[name].diag()-.999).abs().max()<.012
            del unit
            print('Gram',name,spatial,'elapsed',round(time.monotonic()-t,1),flush=True)
        torch.save(arrays,dest.with_suffix('.tmp'));dest.with_suffix('.tmp').replace(dest)
if __name__=='__main__':main()
