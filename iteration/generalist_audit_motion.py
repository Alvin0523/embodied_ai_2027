"""Independent public-state and command timing signatures. This module never emits an action."""
from pathlib import Path
import sys,torch,numpy as np,hashlib
from generalist_audit import BASE,D,read,write,require
from geometry import fk,mat
from ground_data import load,velocity
from collections import Counter

BANDS=[(0,160),(160,350),(350,550),(550,750),(750,1250),(1250,1800)]
def positions(q):
    return fk(torch.from_numpy(q))[:,0,:,:3,3].numpy()

def fingerprint(a,p,t):
    n=len(a)
    v=velocity(a)
    z=a[:,:14].reshape(n,2,7)[:,:,:3]
    mask=t>0
    e=1000*np.linalg.norm(p-z[np.maximum(t-1,0)],axis=2)
    d={}
    def first(label,x,ticks):
        hit=np.flatnonzero(x)
        if len(hit):d[label]=int(ticks[hit[0]])
    for j,h in enumerate(('left','right')):
        first(h+'_close',a[:,14+j]<0,np.arange(n))
        first(h+'_move',np.linalg.norm(p[:,j]-p[0,j],axis=1)>.10,t)
        first(h+'_rise',p[:,j,2]-p[0,j,2]>.10,t)
        first(h+'_high',p[:,j,2]>1.26,t)
        first(h+'_reach',p[:,j,0]-p[0,j,0]>.10,t)
    k=min(n,650)
    for j,h in enumerate(('left','right')):
        u=t<k
        d[h+'_max_z_650']=float(p[u,j,2].max())
        d[h+'_max_dz_650']=float(p[u,j,2].max()-p[0,j,2])
        d[h+'_max_x_650']=float(p[u,j,0].max())
        d[h+'_max_dx_650']=float(p[u,j,0].max()-p[0,j,0])
        d[h+'_peak_z_tick_650']=int(t[u][p[u,j,2].argmax()])
    d['first_peak_hand_650']=int(d['left_peak_z_tick_650']>d['right_peak_z_tick_650'])
    for l,r in BANDS:
        if r>n:continue
        band=v[l:r]
        s=f'{l}_{r}'
        d[s+'_speed']=float(np.linalg.norm(band[:,:2],axis=1).mean())
        d[s+'_turn']=float(np.abs(band[:,2]).mean())
        d[s+'_yaw_deg']=float(np.rad2deg(band[:,2].sum())/50)
        d[s+'_forward']=float(band[:,0].sum()/50)
        d[s+'_lateral']=float(band[:,1].sum()/50)
        u=(t>=l)&(t<r)&mask
        for j,h in enumerate(('left','right')):
            d[s+'_'+h+'_lag_mm']=float(np.median(e[u,j]))
            d[s+'_'+h+'_lag90_mm']=float(np.quantile(e[u,j],.90))
            d[s+'_'+h+'_x']=float(np.median(p[u,j,0]))
            d[s+'_'+h+'_y']=float(np.median(p[u,j,1]))
            d[s+'_'+h+'_z']=float(np.median(p[u,j,2]))
    return {k:round(v,5) for k,v in d.items()}


def train():
    if (D/'motion-zero.json').exists() and (D/'motion-train.json').exists():return read(D/'motion-train.json')
    rows=[]
    zeros=[]
    for r in read(BASE/'generalist/aligned-v1/manifest.json'):
        if r['split']!='train':continue
        i=int(r['episode'])
        _,a,q=load(i)
        require(hashlib.sha256(a.tobytes()).hexdigest()==r['action_hash'],'mismatched actions')
        a=a[:1800]
        t=np.arange(0,len(a),4)
        rows.append(fingerprint(a,positions(q[t]),t))
        if not q[0].any():zeros.append(rows[-1])
    assert len(rows)==802
    assert len(zeros)==131
    write('motion-zero.json',quantiles(zeros))
    data=quantiles(rows)
    write('motion-train.json',data)
    return data

def quantiles(rows):
    data={}
    for key in sorted(set().union(*(r.keys() for r in rows))):
        v=[r[key] for r in rows if key in r]
        data[key]=dict(n=len(v),p10_50_90=np.round(np.percentile(v,[10,50,90]),5).tolist())
    return data

def achieved(z):
    t=z['tick']
    a=fk(torch.from_numpy(z['q']))[:,0].numpy()
    rot=mat(torch.from_numpy(z['r'])).numpy()*np.array([1,-1,-1])
    base=rot@a[...,:3,:3].swapaxes(-2,-1)
    pos=z['p']-(base@a[...,:3,3:])[...,0]
    dp=np.linalg.norm(pos[:,1]-pos[:,0],axis=-1)
    yaw=np.unwrap(np.arctan2(base[...,1,0],base[...,0,0]),axis=0)
    dy=np.abs(np.rad2deg(np.angle(np.exp(1j*(yaw[:,0]-yaw[:,1])))))
    require(dp.max()<.01 and dy.max()<1,'measured wrists disagree')
    xy=((pos.mean(1)-pos[0].mean(0))@base[0,0])[:,:2]
    dyaw=np.rad2deg(yaw-yaw[0]).mean(1)
    metrics=dict(max_disagreement_mm=round(float(dp.max()*1e3),3),
                 max_disagreement_deg=round(float(dy.max()),4),reset_yaw=round(float(np.rad2deg(yaw[0,0])),3))
    for tick in (40,80,160,250,350,550,750,1250,1796):
        i=np.searchsorted(t,tick)
        if i==len(t):continue
        metrics[str(t[i])]=np.round(np.r_[xy[i],dyaw[i]],4).tolist()
    return metrics

def main():
    torch.set_num_threads(1)
    trainref=train()
    if len(sys.argv)==1:
        print({k:trainref[k] for k in ['0_160_speed','0_160_turn','left_rise','right_rise','right_close']})
    for tag in sys.argv[1:]:
        jid=(BASE/tag/'job.id').read_text().strip()
        entry=read(D/f'{tag}-{jid}.json')
        output={}
        for row in entry['rows']:
            if not row['source_reviewed']:continue
            root=Path(row['folder'])
            z=np.load(root/'robot.npz')
            a=np.load(root/'trace.npz')['cmd']
            metrics=fingerprint(a,positions(z['q']),z['tick'])
            pose=achieved(z)
            output[str(row['index'])]=dict(scene=row['scene'],variant=row['variant'],score=row['score'],
                metrics=metrics,measured_root=pose)
            print(jid,row['index'],row['scene'],row['variant'],row['score'],metrics['0_160_speed'],
               pose.get('160'),metrics.get('left_rise'),metrics.get('right_rise'),metrics.get('right_close'))
        write(f'motion-{jid}.json',output)

if __name__=='__main__':main()
