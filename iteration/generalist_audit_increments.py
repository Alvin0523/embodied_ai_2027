"""Training-only coordinate statistics for wrist increments and first-target offsets."""
import torch,numpy as np
from generalist_audit import write,read
from generalist_audit_draws import CACHE,unpack

def stats(x):
    z=x.reshape(-1,6).double()
    mm=z.reshape(len(z),2,3).norm(dim=2)*1000
    return dict(n=len(z),mean_mm=(z.mean(0)*1000).tolist(),sd_mm=(z.std(0)*1000).tolist(),
        magnitude_mm_p50_90_99=torch.quantile(mm,torch.tensor([.5,.9,.99],dtype=z.dtype),dim=0).tolist(),
        near_zero=(mm<.01).double().mean(0).tolist())

def main():
    torch.set_num_threads(1)
    labels=[]
    peak=0.
    for r in read(CACHE/'manifest.json'):
        if r['split']!='train':continue
        i=int(r['episode'])
        d=unpack(CACHE/f'{i:03}.pt')
        assert not d['dev'].any() and (d['episode']==i).all()
        ref=d['target'][:,:,:6]
        anchor=d['context'][:,None,:6]
        change=torch.diff(ref,dim=1,prepend=anchor)
        restored=torch.cumsum(change,dim=1)+anchor
        peak=max(peak,float(abs(restored-ref).max()))
        labels.append(change)
    z=torch.cat(labels)
    assert z.shape==(165913,16,6) and peak<5.e-7
    data=dict(samples=len(z),round_trip_max=peak,first=stats(z[:,0]),later=stats(z[:,1:]),common=stats(z),
        all_horizon_displacements=stats(z.cumsum(1)))
    write('increment-statistics.json',data)
    print('peak',peak)
    for name in ('first','later','common','all_horizon_displacements'):
        m=data[name]
        print(name,'sd',np.round(m['sd_mm'],3),'p50/90',np.round(m['magnitude_mm_p50_90_99'][:2],3).tolist(),
              'below 0.01 mm',np.round(m['near_zero'],4))

if __name__=='__main__':main()

