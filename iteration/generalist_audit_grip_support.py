"""Replanning conflicts and continuous gripper feedback support. Diagnostics only."""
from pathlib import Path
import numpy as np,torch
from generalist_audit import BASE,D,read,write
from generalist_audit_v2 import npz
from generalist_audit_v4 import CACHE,TRACK,unpack
from generalist_audit_bursts import runs
def train():
    path=D/'grip-support-training.json'
    if path.exists():return read(path)
    n=0;episodes=0
    for row in read(CACHE/'manifest.json'):
        if row['split']!='train':continue
        rec=unpack(TRACK/'train'/("%03d.pt"%int(row['episode'])))
        assert rec['split']=='train' and rec['action_hash']==row['action_hash']
        y=rec['feedback'][:,14:16]
        assert not y[0].count_nonzero() and (y[1:].abs()==1).all()
        n+=len(y)-1;episodes+=1
    assert episodes==802
    result=dict(episodes=episodes,non_reset=n,grip_nonbinary=0)
    write(path.name,result)
    return result
def sample(folder,arm):
    raw=npz(folder,'flow')
    z=npz(folder,'robot')
    cmd=npz(folder,'trace')['cmd']
    axis=14+arm
    now=raw['code'][:,:,axis+7]
    t=z['tick']
    assert np.array_equal(t,np.arange(0,len(cmd),4))
    assert np.array_equal(-now[:,:4].flatten(),cmd[:,axis])
    assert np.array_equal(z['prev'],raw['prior']) and not z['prev'][0].any()
    assert np.array_equal(z['prev'][1:,axis],cmd[3:-1:4,axis])
    x=-z['prev'][1:,axis].astype(float)
    prior=now[:-1,4:8]
    latest=now[1:,:4]
    error=abs(latest-prior)
    diff=(latest>0)!=(prior>0)
    changed=(latest>0)!=(np.column_stack((x,latest[:,:3]))>0)
    first=np.flatnonzero(cmd[:,axis]<0)
    metrics={}
    for name,k in [('all',t[1:]>0),('early',t[1:]<350),('pre_close',t[1:]<=(first[0]if len(first)else t[-1])),
                   ('after_close',t[1:]>(first[0]if len(first)else t[-1]))]:
        if not k.any():continue
        v=x[k]
        metrics[name]=dict(n_queries=len(v),n_predictions=4*len(v),
               outside_point2=int((np.abs(abs(v)-1)>.2).sum()),near_zero=int((np.abs(v)<.5).sum()),
               weak_closure=int(((v>0)&(v<.5)).sum()),
               median_gap=round(float(np.median(abs(abs(v)-1))),4),
               mean_difference=round(float(error[k].mean()),4),disagreed=int(diff[k].sum()),
               query_with_disagreement=int(diff[k].any(1).sum()),
               switches=int(changed[k].sum()),contradicted=int((changed[k]&diff[k]).sum()))
    edges=np.flatnonzero(np.diff((cmd[:,axis]<0).astype('i')))+1
    event=[]
    for e in edges[:8]:
        j=np.searchsorted(t,e,side='right')-1
        ref=slice(max(0,j-3),j+1)
        event.append(dict(tick=int(e),closed=bool(cmd[e,axis]<0),
                accepted=z['prev'][ref,axis].astype(float).round(4).tolist(),
                jaw=z['g'][ref,arm].astype(float).round(4).tolist(),
                previous_forecast=float(now[j-1,e-t[j-1]]) if j else None,
                command=float(-cmd[e,axis])))
    return dict(metrics=metrics,first_switches=event)
def main():
    torch.set_num_threads(1)
    z=read(D/'stages.json')
    data=[]
    for version,study in z['stages'].items():
        if version in ('V1','V2','V3'):continue
        for r in study['rows']:
            path,=BASE.glob('night-generalist-*/'+str(r['run'])+'/'+str(r['index']))
            if r['prefix']!=4:continue
            a,b=sample(path,0),sample(path,1)
            data.append(dict(version=version,variant=r['variant'],scene=r['scene'],path=str(path),left=a,right=b))
            print(version,r['variant'],r['scene'],b['metrics']['all'])
    write('grip-support.json',dict(training=train(),rows=data,
       note='Excludes all reset queries. Signed predictions are positive for closure. The outside and near-zero bands are descriptive. A contradiction is an executed sign switch that disagreed with the forecast of that same timestamp four ticks earlier. No output values were modified.'))
if __name__=='__main__':main()
