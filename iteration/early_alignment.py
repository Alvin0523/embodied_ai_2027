"""Compare commanded approach paths in the reset frame. Does not measure achieved orientation."""
from opening_pose_check import *
def route(a):
    v=a[:160,16:]@np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]])/4
    yaw=np.r_[0,np.cumsum(v[:,2])/50]
    c,s=np.cos(yaw[:-1]),np.sin(yaw[:-1])
    xy=np.cumsum(np.stack([v[:,0]*c-v[:,1]*s,v[:,1]*c+v[:,0]*s],1)/50,0)
    return np.column_stack((xy,np.rad2deg(yaw[1:])))[[39,79,119,159]]
if __name__=='__main__':
    demos=[]
    for r in csv.DictReader(open('out/anchor-check/manifest.csv')):
        if r['split']!='train':continue
        k=int(r['episode'])
        p=Path(json.load(open(f'out/galbot-live/validated/{k:03d}.json'))['path'])
        a=np.stack(pq.read_table(next((p/'data').rglob('*.parquet')),columns=['action'])['action'].slice(0,160).to_numpy())
        demos.append(route(a))
    demos=np.stack(demos)
    stats=np.percentile(demos,[5,50,95],axis=0)
    runs={str(i):route(np.load(next(Path('out/approach-study/confirm/screen').glob(f'{i}-*/trace.npz')))['cmd']) for i in [4,7]}
    print('train',len(demos),np.round(stats,3),'runs',runs)
    print('count at least as much sideways at tick 40 and 80',[(k,(demos[:,:2,1]>=v[:2,1]).sum(0)) for k,v in runs.items()])
    atomic(O/'GalBot-approach-commands.json',json.dumps(dict(note='Forward and left in metres, yaw in degrees. Command integrals relative to the initial heading at 50 Hz. Not measured positions.',ticks=[40,80,120,160],train=len(demos),percentiles_5_50_95=stats.tolist(),screen={k:r.tolist() for k,r in runs.items()}),indent=2))
