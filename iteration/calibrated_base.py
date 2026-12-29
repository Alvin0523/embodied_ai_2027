"""Causal command-based correction for the approach policy's estimate of past travel."""
from front_data import D,base,state,odom,torch,json

def calibrated(v,w):
    # [t] uses only commands [0,t). Do not extrapolate the correction beyond the fit interval.
    yaw=torch.cat([v.new_zeros(1),(v[:,2]/50).cumsum(0)])[:-1]
    c,s=yaw.cos(),yaw.sin()
    x,y,z=v.unbind(1)
    u=torch.stack([c*x-s*y,s*x+c*y,z],1)
    integral=torch.cat([v.new_zeros(1,6),torch.cat([u,v.abs()],1).cumsum(0)/50],0)
    prev=torch.cat([v.new_zeros(4,3),u],0).unfold(0,4,1).mean(-1)
    idx=torch.arange(len(integral)).clamp_max(200)
    correction=torch.cat([integral,prev],1)[idx]@w
    return integral[:,:3]+correction

def corrected_inputs(d):
    w=torch.tensor(json.loads((D/'motion-v1.json').read_text())['weights'],dtype=torch.float32)
    assert w.shape==(9,3) and torch.isfinite(w).all()
    result=torch.empty_like(d['body'])
    for eid in d['episode'].unique():
        j=torch.where(d['episode']==eid)[0]
        ix=d['ix'][j].long()
        assert torch.equal(ix,torch.arange(len(ix))*12)
        v=d['target'][j,:12,18:21].reshape(-1,3)
        # Each cached window overlaps the next one by four commands.
        assert torch.equal(d['target'][j[:-1],12:,18:21],d['target'][j[1:],:4,18:21])
        torch.testing.assert_close(state(calibrated(v,0*w),ix),d['body'][j],atol=2e-5,rtol=1e-5)
        pos=calibrated(v,w)
        if int(eid)%20==0:
            for t in (0,12,72,156,216):
                if t<len(v):
                    torch.testing.assert_close(calibrated(v[:t],w)[-1],pos[t],atol=2e-6,rtol=1e-5)
        result[j]=state(pos,ix)
    assert torch.isfinite(result).all()
    print('Reconstructed causal motion context for',len(d['episode'].unique()),'demonstrations',flush=True)
    return result,w
