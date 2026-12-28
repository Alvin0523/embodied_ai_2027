"""Run a prerecorded command file with the stock local scorer and a read-only diagnostic."""
from pathlib import Path
import numpy as np,os,sys,json
from confirm_watch import read,atomic,S
from mv_schedule import pending
ROOT=Path('out/recheck/packing-loop')
A13=Path('out/recheck/seat-pilot')
class Fixed:
    def __init__(self,cmd):
        self.cmd=cmd
        self.index=0
    def predict(self,obs):
        self.index+=4
        return self.cmd[self.index-4:self.index]
def metrics(f,t):
    a=np.array([json.loads(l) for l in f.read_text().splitlines()],dtype='d')
    assert len(a)>40 and np.allclose(a[:,1],.02) and np.all(np.diff(a[:,0])==1)
    a=a[a[:,0]>=t+1]
    assert len(a)>=50
    hold=longest=0.
    for step,dt,dx,dy,dz,speed,ready,inside in a:
        hold=hold+dt if ready and inside and speed<=.05 else 0.
        longest=max(hold,longest)
    b=a[-50:]
    return dict(samples=len(a),hold=round(longest,3),ready=bool(b[:,6].all()),inside=bool(b[:,7].all()),
        xy_mm=round(float(b[:,2:4].min()*1000),2),z_mm=round(float(b[:,4].min()*1000),2),
        z_max_mm=round(float(b[:,4].max()*1000),2),v_max_mm=round(float(b[:,5].max()*1000),2),
        v_median_mm=round(float(np.median(b[:,5])*1000),2),moving=int((b[:,5]>.05).sum()))
def recorded(k):
    c,i=k.split('-')
    src=next((S/('guarded'+c)).glob(i+'-*/summary.json'))
    r=read(src);t=r['release_tick']
    if k in ('C53-4','C55-7','C54-10','C54-6'):
        with np.load(next(A13.glob(k+'-*/views.npz'))) as a:cmd=a['cmds'].copy()
    else:
        with np.load(src.parent/'trace.npz') as a:cmd=a['cmd'][:t+240].copy()
    return src,r,t,cmd
def run_one(spec,folder):
    from benchmark import run
    k=spec['key'];src,r,t,cmd=recorded(k)
    if spec.get('cover_permit') and r.get('sponge_permit') is not None:
        end=max(t+240,int(r['sponge_permit'])+72)
        with np.load(src.parent/'trace.npz') as a:cmd=a['cmd'][:end].copy()
    if spec.get('mode','audit')!='audit':
        from packing_variants import adjust
        old_length=len(cmd)
        cmd=adjust(src,r,t,cmd,spec['mode'])
        t+=len(cmd)-old_length
    assert len(cmd)%4==0 and np.isfinite(cmd).all()
    name=folder/(str(os.environ['SLURM_ARRAY_TASK_ID'])+'-'+os.environ['SLURM_JOB_ID'])
    name.mkdir(parents=True)
    path=name/'packing.jsonl'
    os.environ.update(PYTHON_BIN=str(Path('pilot/packing-eval-python.sh').resolve()),PACK_EVAL_BEGIN=str(t-40),PACK_EVAL_TRACE=str(path.resolve()))
    # Only the command stream is passed to Fixed. Measure after run() closes the simulator.
    res=run(Fixed(cmd),name/'run',4,len(cmd),rate=50,local_scene_seed=int(r['scene_seed']))
    logs=[json.loads(l) for l in next(name.rglob('events.jsonl')).read_text().splitlines()]
    sent=np.asarray([e['values'] for e in logs if e['type']=='action'])
    assert sent.shape==cmd.shape and np.allclose(sent,cmd,rtol=1e-5,atol=1e-5)
    hits={e['point']:e['sim_time_s'] for e in logs if e['type']=='score_point'}
    lab='3_part_in_box_stable';valid=hits.get(lab,-1)>=t/50
    m=metrics(path,t)
    summary=dict(spec,seed=r['scene_seed'],release=t/50,score=res['score'],placement=valid,
         credit=hits.get(lab),original=r['scores'].get(lab,-1)>=r['release_tick']/50,**m)
    atomic(name/'result.json',json.dumps(summary,indent=2))
    print(summary,flush=True)
if __name__=='__main__':
    assert pending()
    folder=ROOT/sys.argv[1]
    run_one(read(folder/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])],folder)
