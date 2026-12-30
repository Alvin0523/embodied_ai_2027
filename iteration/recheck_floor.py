"""Learn two off-center working locations and a descent-rate limit from demonstrations."""
from recheck_anchor import *
from pathlib import Path
R=Path('out/recheck')
def speed(ep):
    with np.load(f'out/finish/cache/{ep:03d}.npz') as z:u,v=int(z['u']),int(z['v'])
    assert record(int(ep))['split']=='train'
    _,a,_=load(int(ep));p=a[u:v,9]
    dz=p[:-4]-p[4:]
    m=(p[:-4]<1.45)&(p[:-4]>1.02)&(dz>.001)
    return np.quantile(dz[m],.50) if m.sum()>6 else np.nan
def main():
    a=np.load(R/'envelope.npz')
    e=a['arr_0'];d=a['arr_4'];low=a['arr_5'];tr=a['arr_1']==0
    mask=tr&(abs(d[:,0])<.30)&(abs(d[:,1])<.29)
    with ThreadPoolExecutor(4) as ex:rate=np.nanmedian(list(ex.map(speed,e[mask])))
    placements={}
    for key,s in [('left',1),('right',-1)]:
        select=mask&(s*d[:,1]>.10)&(np.linalg.norm(d[:,:2],axis=1)>.185)
        assert sum(select)>50
        placements[key]=np.r_[np.median(d[select,:2],0),np.median(low[select,2])]
        print(key,sum(select),placements[key],flush=True)
    print('demonstration four-tick descent',rate,flush=True)
    assert np.isfinite(rate)
    np.savez(R/'floor.npz',**placements,rate=rate)
if __name__=='__main__':main()
