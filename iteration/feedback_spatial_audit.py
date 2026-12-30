"""Offline test of pad localization versus the independently recorded +X credit.

Outcome and measured actions remain outside the policy. A held-out trajectory
is used once per trial, without making a claim about generalization across starts.
"""
from feedback_spatial import *
H=Path('out/recheck/hybrid')
def check(folder,regs):
    s=json.load(open(folder/'summary.json'))
    if s.get('assisted') or s.get('unsupported') or s.get('premature') or not s.get('verified_sponge'):return
    if s.get('dock_ticks') or s.get('first_close') is None or '4b_wipe_wall_x_pos' not in s.get('points',{}):return
    calls=json.load(open(folder/'handoff.json'))
    events=calls['wiped']
    ticks={v['phase']:v['tick'] for v in events}
    stops=[q['tick']for q in events if q['phase'].startswith('sides_')or q['phase']=='withdrawn']
    if 'wall' not in ticks or 'dwell' not in ticks or not stops:return
    z=np.load(folder/'robot.npz')
    close=s['sponge_close']//4
    poses=z['p'][:,1];grip=z['g'][:,1]
    rot=Rotation.from_quat(z['r'][:,1]).as_matrix()
    a=pack(poses,rot,grip)
    rows=np.arange(ticks['wall']//4,min(stops[0]//4,len(a)))
    k=round(s['first_close']/4)
    anchor=poses[k]-.26*rot[k,:,0]
    center=(calls.get('seat_reference')or{}).get('center',anchor)
    h=[a[rows-j]for j in (0,16//4,40//4)]
    bag=h[:1]+[np.repeat(a[[close+j]],len(rows),0)for j in (0,7,20)]+h[1:]
    pt,r,g=points(bag[0])
    v={}
    for mode,params in regs.items():
        pred=pt+np.einsum('nij,nj->ni',r,project(features(bag,np.broadcast_to(anchor,pt.shape),mode),params))
        v[mode]=pred[:,0]-center[0]
    v['tip']=pt[:,0]-center[0]
    v['fixed']=v['tip']-.0717*r[:,0,0]
    def depth(x):return round(1000*max(np.convolve(x,np.ones(7)/7,'valid')))
    return dict(job=folder.parent.name+'_'+folder.name,start=s['scene'],hit=int(s['points']['4b_wipe_wall_x_pos']),
                jaw=round(float(np.median(grip[rows])),3),axis=round(float(np.median(r[:,0,0])),3),
                dwell=ticks.get('exit',stops[0])-ticks['dwell'],**{k:depth(vv)for k,vv in v.items()})

def collect():
    rows=[]
    regs=json.loads(FIT.read_text())['models']
    for name in ('join-*','guide-*','field-*','lift-*','mix-*','relief-*','finish-*','panel20-*','spatial-*','client-*'):
        for path in sorted(H.glob(name+'/*/*/summary.json')):
            try:r=check(path.parent,regs)
            except Exception as e:print('skip',path,e);continue
            if r:rows.append(r)
    if not rows:return
    print(*rows[0].keys())
    for row in rows:print(*row.values())
    for k in ('tip','fixed','current','scene','grasp','spatial'):
        neg=np.array([s[k]for s in rows if not s['hit']])
        pos=np.array([s[k]for s in rows if s['hit']])
        if len(neg)*len(pos)==0:continue
        print(k,len(neg),len(pos),np.round(np.median(neg),1),np.round(np.median(pos),1),
              round(np.mean((pos[:,None]>neg)+.5*(pos[:,None]==neg)),3))
    with Path('out/recheck/field/spatial-audit.json').open('w')as f:json.dump(rows,f,indent=2)
if __name__=='__main__':collect()
