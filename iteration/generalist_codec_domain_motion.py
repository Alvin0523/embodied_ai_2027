"""Check whether real demonstration motion covers alternate base origins. Offline, no controls."""
import json,csv,math,time
from pathlib import Path
import torch,numpy as np
ROOT=Path('out/recheck/generalist-codec')
TRACKS=Path('out/recheck/generalist/tracks-v1')
J=Path('out/joint-pilot/features')
def read(p):
    return torch.load(p,map_location='cpu',weights_only=True,mmap=True)
def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,default=lambda a:np.asarray(a).tolist(),indent=2,allow_nan=False)+'\n')
def integrate(v):
    angle=np.r_[0.,(v[:,2]/50.).cumsum()]
    a=angle[:-1]+.375*v[:,2]/50.
    dx=(v[:,0]*np.cos(a)-v[:,1]*np.sin(a))/50.
    dy=(v[:,1]*np.cos(a)+v[:,0]*np.sin(a))/50.
    return np.stack([np.r_[0.,dx.cumsum()],np.r_[0.,dy.cumsum()],angle],axis=1)
def queries():
    scene=json.loads((ROOT/'domain-scene.json').read_text())['per_seed']
    live={}
    for key,data in scene.items():
        x,y,yaw=data['measured_base_xy_yaw_deg']['median']
        live[key]=np.array([y+.85,.4-x,np.deg2rad(yaw-90.)])
    return live
def labels(ep,split):
    assert split in ('train','dev')
    d=read(TRACKS/split/f'{ep:03}.pt')
    assert d['episode']==ep and d['split']==split
    v=d['feedback'].numpy()
    y=integrate(v[1:,16:].astype('d'))
    closures=np.flatnonzero(np.diff(np.r_[False,v[1:,15]<0,False])).reshape(-1,2)
    g=next(int(c) for c,e in closures if e-c>=30)
    return y,g
def roots(split):
    assert split in ('train','dev')
    return set(int(r['episode']) for r in json.load(open('out/recheck/night-generalist-approach/'+('train' if split=='train' else 'evaluation-only')+'/index.json'))['episodes'])
def mode(e,zero):return 'matched' if e in zero else 'other'
def main():
    torch.set_num_threads(1)
    live=queries()
    zero=roots('train')
    rows=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split']=='train']
    assert len(zero)==131 and len(rows)==802
    out={};detail={};joint={}
    for r in rows:
        e=int(r['episode'])
        y,g=labels(e,'train')
        for cutoff in ['160','first_close','all']:
            z=y[:{'160':161,'first_close':g,'all':len(y)}[cutoff]]
            cohort=mode(e,zero)+'_'+cutoff
            detail.setdefault(cohort,[]).append([z.min(0),z.max(0)])
            for seed,q in live.items():
                err=z-q
                d=np.linalg.norm(err[:,:2],axis=1)
                yaw=abs(np.rad2deg(err[:,2]))
                best=d.argmin()
                valid=yaw<=2.
                j=valid&(d<=.04)
                joint.setdefault((cohort,seed),[]).append([e,d[best],best,yaw[best],d[valid].min() if valid.any() else 10.,j.sum(),yaw.min()])
    for (cohort,seed),vals in joint.items():
        z=np.array(vals)
        extremes=np.array(detail[cohort])
        b=z[z[:,1].argmin()]
        key=cohort+'_'+seed
        out[key]=dict(episodes=len(z),best_xy=b,nearest_xy_quantiles=np.quantile(z[:,1],[.0,.05,.5,.95]),within4cm=int((z[:,1]<.04).sum()),
            within4cm_and2deg_eps=int((z[:,4]<.04).sum()),within4cm_and2deg_ticks=int(z[:,5].sum()),
            min_xy_within2deg=np.min(z[:,4]),minmax=[extremes[:,0].min(0),extremes[:,1].max(0)])
        print(key,'xy min mm',int(b[1]*1000),'best ep, tick',int(b[0]),int(b[2]),'close eps',out[key]['within4cm_and2deg_eps'],'minmax',np.round(out[key]['minmax'],2).tolist(),flush=True)
    save('domain-motion.json',dict(live=live,summary=out,note='Offline body SE(2) integrated at 50 Hz from accepted training commands, x forward m, y left m, yaw rad. Origins assume the nominal demonstration anchor. Matched rows have all-zero joints and no visual template shift. Other rows use each first retained frame as an approximate reset and have a missing-prefix bias. Integration drift and uncertain initial offset are not captured. Live targets derive only from the two prior archived measured root poses.'))
if __name__=='__main__':main()
