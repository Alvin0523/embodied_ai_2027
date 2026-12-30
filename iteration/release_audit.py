"""Check whether simulated releases agree with the demonstration wrist orientations."""
from active_progress import *
from tray_geometry import np,transform,arms
def run():
    groups={}
    # Use the same visible rim condition as for the assisted tracker calibration.
    with np.load(D.parent/'rim-data.npz') as d:
        for name,b in [('train',False),('dev',True)]:
            v=d['w'][(d['dev']==b)&d['guided']&(d['conf']>2),2,:3]
            groups[name]=dict(n=len(v),wrist_z_row_percentiles=np.percentile(v,[10,50,90],axis=0).tolist())
    cases=[]
    for i in [29,30,31,32,33,34,42]:
        for k,v in done(st(i)).items():
            if v.get('release_tick') is None:continue
            p=next(x.parent for x in (S/st(i)).glob(str(k)+'-*/summary.json') if read(x)==v)
            with np.load(p/'robot.npz') as z:
                q=z['q'][v['release_tick']//int(z['stride'])]
                rot=transform(q,arms[1])[:3,:3]
            a=np.load(p/'rim.npy')[-1]
            cases.append(dict(trial=f'C{i}-{k}',seed=v['scene_seed'],stable=placed(v),wrist_z_row=rot[2].tolist(),
               center_error_mm=float(1000*a[14]),height_error_mm=float(1000*a[15])))
    atomic(O/'GalBot-release-audit.json',json.dumps(dict(time=stamp(),groups=groups,sim=cases),indent=2))
    for b in (True,False):
        rows=[v for v in cases if v['stable']==b]
        print(b,len(rows),np.round([v['center_error_mm'] for v in rows],1))
    print(groups['train']['n'],groups['dev']['n'])
if __name__=='__main__':run()
