"""Look-ahead intent at authentic releases and at opposing mid-transit positions, using only current and earlier observations."""
from generalist_codec_intent_probe import *
import sys
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
from generalist_codec_intent import OBJECTS
def release_query(row,r):
    e=row['episode'];n=r['frames'];sl=slice(r['offset'],r['offset']+n)
    old=row['events'][row['arrival'][0]]
    sponge=row['events'][row['pick'][1]]
    replacement=row['events'][row['pick'][2]]
    last_sponge=next(z for z in row['events'][::-1] if z['object']==1 and not z['ambiguous'] and z['start']<replacement['start'])
    following=[next(q for q in row['events'] if not q['ambiguous'] and q['start']>z['start'])for z in (old,last_sponge,sponge)]
    # Include the repeated sponge event only for the first-sponge challenge.
    seq=[old,last_sponge,sponge]
    poses=[]
    path=Path('pilot/original1/galbot_success.hdf5') if e==1 else Path(f'out/recheck/generalist-train-original/{e}/galbot_success.hdf5')
    with h5py.File(path) as f:
        d=f['data/demo_0']
        for k in (0,2,1):
            key='rigid_object/'+OBJECTS[k]+'/root_pose'
            poses.append(np.vstack((d['initial_state/'+key][()],d['states/'+key][()]))[sl,0])
    firsts=[];ticks=[]
    for k,x in zip([0,2,1],poses):
        events=[q for q in row['events'] if q['object']==k and not q['ambiguous']]
        # Spatially matched mid-carry point nearest world x=0, irrespective of direction.
        def point(z):
            t=np.arange(z['first'],z['last']+1)
            best=t[np.argmin(abs(x[t]))]
            return abs(x[best]),best
        event=min(events,key=point)
        firsts.append(event)
        ticks.append(int(point(event)[1]))
    targets=[[z['release']+offset for z in seq] for offset in (-48,-16,16,48)]+[ticks]
    assert min(min(z) for z in targets)>0 and max(max(z) for z in targets)<n
    aud=collect(row,r,torch.tensor(targets),[seq]*4+[firsts])
    aud['release']=torch.tensor([z['release'] for z in seq])
    aud['first']=torch.tensor([z['first'] for z in seq])
    aud['destination']=torch.tensor([z['object'] for z in following])
    aud['next']=torch.tensor([z['start'] for z in following])
    aud['release_xyz']=torch.tensor([z['goal_xyz'] for z in seq])
    aud['carry_x']=torch.tensor([x[t] for t,x in zip(aud['actual'][-1],poses)])
    aud['carry_after']=torch.tensor([q['first'] for q in firsts])<=aud['actual'][-1]
    return aud
def main():
    torch.set_num_threads(1)
    source=read(ROOT/'events.json')['records'];records=index()
    assert len(source)==216
    rows=[];start=time.monotonic()
    for j,(row,r) in enumerate(zip(source,records)):
        rows.append(release_query(row,r))
        if j%30==0:print('Releases train episode',j,'elapsed',round(time.monotonic()-start,1),flush=True)
    arrays={k:torch.stack([m[k]for m in rows])for k in rows[0]}
    assert arrays['vl'].shape==(216,len(CASES),3,len(LAGS),3,2,2,2048)
    assert len(arrays['episode'].unique())==216
    path=ROOT/'release.pt'
    torch.save(arrays,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
    print('Ready',arrays['eligible'].all(2).sum(0),np.unique(arrays['destination'].numpy(),return_counts=True,axis=0),flush=True)
if __name__=='__main__':main()
