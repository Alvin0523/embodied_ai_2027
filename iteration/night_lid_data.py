"""Cache only pre-transition public imagery with offline event annotations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,av,cv2,numpy as np,hashlib,os
from night_start import allowed
D=Path('out/recheck/night-lid-data')
HIST=Path('out/approach-study/confirm')
EVENING=D.parent/'evening'
def read(f):return json.loads(f.read_text())
def plan():
    existing=[]
    exclude=set()
    for name in ['pickup','compare','generalize','repeat','extended','cross']:
        d=EVENING/name
        manifest=read(d/'plan.json')
        exclude.update(row['scene'] for row in manifest)
        cid=(d/'job.id').read_text().strip()
        existing.extend(sorted((d/cid).glob('*/summary.json')))
    exclude.update([9534,5623,2107,3135,3541,7621])
    paths=sorted(HIST.glob('guardedC*/*/summary.json'))
    out=[]
    for p in paths+existing:
        r=read(p)
        if r.get('assisted'):continue
        historical=HIST in p.parents
        seed=r['scene_seed'] if historical else r['scene']
        if historical and seed in exclude:continue
        k=int(hashlib.sha256(('lid-v2-'+str(seed)).encode()).hexdigest()[:8],16)%10
        split=('train' if k<7 else ('cal' if k==7 else 'val')) if historical else 'evening'
        hits=r['scores'] if historical else r['events']
        permit=r['permit'] if historical else r['permission']
        n=min(r['steps'],(permit+4 if permit is not None else r['steps']))
        lift=hits.get('1a_lid_lifted_1cm')
        t=hits.get('1b_lid_stable_open')
        out.append(dict(folder=str(p.parent),scene=seed,frames=n,stable=t,lift=lift,permit=permit,
                transfer=r.get('transfer'),split=split,steps=r['steps'],original=r.get('approach')))
    assert len(out)>370 and all(z['frames']%4==0 for z in out)
    for s in ['train','cal','val','evening']:
        sub=[z for z in out if z['split']==s]
        seeds={z['scene'] for z in sub}
        assert sub and not seeds.intersection(z['scene'] for z in out if z['split']!=s)
        print(s,len(sub),len(seeds),'stable',sum(z['stable'] is not None for z in sub),'early',sum(z['permit'] is not None and (z['stable'] is None or z['permit']/50<z['stable']) for z in sub))
    return out

def view(rgb):
    mini=cv2.resize(rgb,(96,72),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(mini,cv2.COLOR_RGB2GRAY)

def process(pair):
    i,r=pair
    if not allowed(D):raise RuntimeError('Stopped')
    src=Path(r['folder'])
    output=D/'views'/f'{i:04d}.npz'
    if output.exists():
        with np.load(output) as z:
            assert str(z['folder'])==r['folder'] and z['im'].shape==(r['frames']//4,72,96)
        return True
    cv2.setNumThreads(1)
    frames=[]
    check=read(src/'run/local-scene.json')
    assert check['seed']==r['scene']
    with av.open(str(next(src.rglob('first_person_camera_rgb.mp4')))) as video:
        v=video.streams.video[0]
        v.thread_count=1
        assert v.average_rate==50 and v.start_time==0
        for t,f in enumerate(video.decode(video=0)):
            if t>=r['frames']:break
            if t%4==0:
                assert abs(float(f.pts*v.time_base)*50-t)<.001,(i,t)
                frames.append(view(f.to_ndarray(format='rgb24')))
    assert len(frames)==r['frames']//4,(i,len(frames),r['frames'])
    temp=output.with_suffix('.tmp.npz')
    np.savez(temp,im=np.stack(frames),folder=r['folder'])
    temp.replace(output)
    return True
def job(pair):
    try:return process(pair)
    except Exception as e:return str((pair[0],repr(e)))
def main():
    (D/'views').mkdir(parents=True,exist_ok=True)
    path=D/'panel.json'
    if sys.argv[1:]==['--plan']:
        assert not path.exists()
        path.write_text(json.dumps(plan(),indent=2))
    rows=read(path)
    if sys.argv[1:]==['--plan']:
        for i in [0,len(rows)//2,len(rows)-1]:print(i,process((i,rows[i])))
        return
    assert not sys.argv[1:] and int(os.environ['SLURM_CPUS_PER_TASK'])>=6
    failed=[]
    with ProcessPoolExecutor(6) as pool:
        for i,status in enumerate(pool.map(job,enumerate(rows))):
            if status is not True:
                failed.append(status)
                print('Excluded',status,flush=True)
            if i%30==0:print('Views',i,len(rows),flush=True)
    (D/'finished.json').write_text(json.dumps(dict(total=len(rows),errors=failed),indent=2))
    assert not failed
    print('Ready',len(rows))
if __name__=='__main__':main()
