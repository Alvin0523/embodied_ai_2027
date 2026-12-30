"""Evaluate the motion-weighted opener and continued fits. No splitting within an episode."""
from joint_eval import Joint, run, Fixture
from joint_model import *
from joint_motion import row
T=Path('out/transfer')
def check(k,group):
    if group=='screen':
        i=k%4
        path=T/'models'/str(i)
        step=json.loads((path/'ready.json').read_text())['step']
        assert all(json.loads((T/'models'/str(x)/'ready.json').read_text())['draw_hash']==json.loads((T/'models'/str(x^1)/'ready.json').read_text())['draw_hash'] for x in (0,2))
        ep=None if k<4 else 68
    else:
        assert group=='reference'
        ep=[1,68,377][k]
        path=Path('out/joint-drive/models');step=3000;i=-1
    m=Joint(0,step,checkpoint_dir=path)
    m.check()
    dest=T/'results'/f"{group}-{k}-{os.environ['SLURM_JOB_ID']}"
    dest.mkdir()
    client=m;cut=0;limit=1700
    if ep is not None:
        assert record(ep)['split']=='train'
        _,a,_=load(ep);cut=(mark(a)[2]-8)//4*4
        client=Fixture(m,a[:cut]); limit=cut+552
    res=run(client,dest/'run',4,limit,rate=50)
    cmd,raw,pose=map(np.array,zip(*m.trace))
    cmd=cmd.reshape(-1,20)[:res['steps']-cut]
    raw=raw.reshape(-1,6)[:len(cmd)]
    assert len(cmd)==res['steps']-cut and len(cmd)>=550
    np.savez(dest/'trace.npz',cmd=cmd,raw=raw,pose=pose)
    hits={e['point']:e['sim_time_s'] for e in map(json.loads,next(dest.rglob('episode_000000/events.jsonl')).open()) if e.get('type')=='score_point'}
    t=cut/50
    valid=ep is None or hits.get('1b_lid_stable_open',1e6)<=t<hits.get('2_part_lifted_1cm',1e6)
    lift=max(0,round((hits.get('2_part_lifted_1cm',-1)-t)*50))
    limited=int((np.abs(cmd[:,[0,1,2,7,8,9]]-raw)>1e-5).any(1).sum())
    detail=dict(group=group,k=k,model=i,step=step,assisted_demo=ep,cut=cut,valid=valid,steps=res['steps'],complete=res['complete'],scores=hits,close_ticks=int((cmd[:,15]<0).sum()),before_lift=int((cmd[:lift,15]<0).sum()),limited=limited,metrics=row(cmd))
    atomic(dest/'summary.json',detail);print(detail,flush=True)
if __name__=='__main__':check(int(sys.argv[1]),sys.argv[2])
