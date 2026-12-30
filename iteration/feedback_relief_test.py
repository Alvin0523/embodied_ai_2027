from feedback_contact_control import supported
import numpy as np
from hybrid_launch import plan_for
for key in ('wall-relief','wall-bridge'):
    s=plan_for(key)
    assert s[0]['scene']==5213 and s[0]['wallctl']==key.split('-')[1]
data=np.array([[t,.26,.012,1.1,.004,.003,1]for t in range(0,32,4)])
assert supported(data)
for i,x in enumerate([42,.242,.03,1.2,.0001,.017,0]):
    a=data.copy();a[5,i]=x
    assert not supported(a)
print('relief support and seven exclusions passed')
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import numpy as np,json
def data():
 for d in sorted(Path('out/recheck/hybrid').glob('*/*/*/summary.json')):
    if not d.parent.parent.name.isdigit()or int(d.parent.parent.name)<100999:continue
    s=json.load(open(d))
    h=json.load(open(d.parent/'handoff.json'))
    if not h.get('sides') or h["sides"][-1]['face']!='y_pos':continue
    f=h['sides'][-1]
    if f['contact'] is None or f['retreat'] is None:continue
    start=[o['tick']for o in h['wiped']if o['phase']=='sides_contact'][-1]
    end=start+f['retreat']-f['contact']
    if end-start<32:continue
    w=np.load(d.parent/'robot.npz')
    if f['reason'] not in ('dwell','pressure limit'):continue
    t0=start+f['approach']-f['contact']
    sl=slice(start//4,end//4+1)
    q=w['q'][sl]
    p=w['p'][sl,1]-.21*R.from_quat(w['r'][sl,1]).as_matrix()[:,:,0]
    prev=w['prev'][sl,7:10]
    from g1_world_codec import observe
    _,B=observe(q,w['p'][sl],w['r'][sl])
    lag=((B[:,:3,:3]@prev[:,:,None]).squeeze(-1)+B[:,:3,3]-w['p'][sl,1])
    a=np.abs(w['g'][sl,1]-w['g'][t0//4,1])
    hit=s['events'].get('4b_wipe_wall_y_pos')
    xy=p[:,:2]-p[-1,:2]
    history=np.c_[np.arange(start,end+1,4),xy[:,1]+f['depth'],xy[:,0],p[:,2],lag[:,1],a,np.ones(len(p))]
    yield s,hit,d,f,start,end,history
from feedback_contact_control import supported
from collections import Counter
cases=list(data())
for bar in [.004]:
    count=Counter()
    for s,hit,d,f,start,end,h in cases:
        reached=False
        for i in range(8,len(h)):
            if (h[i,5]>=bar or h[i,4]>=.0085 or h[i,0]-start>=56) and supported(h[i-7:i+1]):
                reached=True
                break
        wait=int(h[i,0])-start
        evt=round(50*hit)-start if hit else 999
        count[(f['reason'],reached,evt<=wait)]+=1
        if f['reason']=='pressure limit':print(s['scene'],d.parent.parent.name,evt,wait,end-start,'trigger' if reached else 'skip',round(float(h[i,5]),5))
    print(bar,count)
