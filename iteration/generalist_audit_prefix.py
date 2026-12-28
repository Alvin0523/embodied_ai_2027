"""Assess dispersion across training starts and repeated nominal closed-loop behavior.
Purely diagnostic comparisons of issued commands and recorded human control styles.
"""
import numpy as np,torch
from pathlib import Path
from generalist_audit import BASE,D,read,write,digest
from ground_data import load,velocity
from generalist_audit_fromzero import ROOT
def first(x):
    i=np.flatnonzero(x)
    return int(i[0])if i.size else 1200
def summary(a):
    p=a[:,[0,1,2,7,8,9]].reshape(len(a),2,3)
    b=velocity(a);norm=np.linalg.norm(b[:,:2],axis=1)
    rotation=np.cumsum(b[:,2])*.02
    forward=first(b[:,0]<-.1)
    lateral=first(abs(b[:,1])>.1)
    rise=first(p[:,1,2]>p[0,1,2]+.10)
    return dict(right_rise=rise,reverse=forward,lateral=lateral,rise_minus_reverse=rise-forward,
         drive_mm=(b[:120,:2].sum(0)*20).round(2).tolist(),right_32_mm=(p[32,1]*1000).round(2).tolist())
def compare(x,y):
    x=x.reshape(-1,1200,20);y=y.reshape(-1,1200,20)
    def hand(a):return a[:,:,:14].reshape(len(a),1200,2,7)[:,:,:,:3]
    err=np.linalg.norm(hand(x)-hand(y),axis=-1)*1000
    b=np.stack([velocity(a)for a in x])-np.stack([velocity(a)for a in y])
    b=np.linalg.norm(b,axis=-1)
    return {str(t):np.column_stack([err[:,:t].mean(1),b[:,:t].mean(1)])for t in [4,16,32,64,120,160,300]}
def dist(x):return np.round(np.percentile(x,[0,10,50,90,100],axis=0),3).tolist()
def main():
    torch.set_num_threads(1)
    cache=D/'reset-prefix-diagnostic.npz'
    rows=read(BASE/'night-generalist-approach/train/index.json')['episodes']
    assert len(rows)==131 and all(r['split']=='train'for r in rows)
    A=[];ids=[]
    for r in rows:
        e=r['episode'];_,a,q=load(e)
        assert digest(a)==r['action_hash'] and not q[0].any()
        A.append(a[:1200]);ids.append(e)
    A=np.stack(A);ids=np.asarray(ids)
    live=[];expert=[]
    for i,e in enumerate((67,541)):
        d=ROOT/'96110'/str(i)
        assert read(d/'summary.json')['episode']==e and not read(d/'summary.json')['official']
        live.append(np.load(d/'physical.npz')['issued'])
        expert.append(load(e)[1][:1200])
    mode=[summary(a)for a in A]
    labels=read(BASE/'generalist-render/intent/opening/styles.json')['cases']
    style={r['episode']:r['style']for r in labels}
    def values(k):return np.array([r[k]for r in mode])
    delay=values('rise_minus_reverse')
    bucket=np.where(delay>25,1,np.where(delay< -25,-1,0))
    strata={}
    for k in (-1,0,1):
        mask=bucket==k
        if not mask.any():continue
        strata[str(k)]=dict(count=int(mask.sum()),styles=np.bincount([style[e]for e in ids[mask]],minlength=3).tolist(),
                           onset=dist(values('right_rise')[mask]),depth=dist(values('drive_mm')[mask]),
                           hand32=dist(values('right_32_mm')[mask]))
    between=compare(*live);democompare=compare(*expert)
    distance=[]
    for v in live:
        ref=compare(A,v)
        segment={}
        for k,m in ref.items():
            keep=[int(np.argmin(m[:,j]))for j in range(3)]
            segment[k]=dict(errors_pctl=dist(m),closest_episode=ids[keep].tolist())
        distance.append(segment)
    output=dict(method='All 131 train starts with exact zero q. Right rise first command above initial +100 mm. Reverse first body vx <−.1 m/s. Strata = −1 arm first by >25 ticks, 1 base first by >25, else 0. Error units are left and right wrist mm and mixed planar/yaw command error norm. Descriptive only. Starts share the same base pose and robot configuration and may admit multiple human motions.',
        train={k:dist(values(k))for k in ('right_rise','reverse','lateral','rise_minus_reverse','drive_mm','right_32_mm')},
        strata=strata,expert=[summary(a)for a in expert],live=[summary(a)for a in live],
        live_difference={k:v[0].tolist()for k,v in between.items()},expert_difference={k:v[0].tolist()for k,v in democompare.items()},
        nearest_train=distance)
    print(output['expert'],output['live']);print(output['live_difference']['120'],output['expert_difference']['120']);print({k:v['count']for k,v in strata.items()})
    write('reset-prefix-diagnostic.json',output)
if __name__=='__main__':main()
