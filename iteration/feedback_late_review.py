"""Review late evidence on a recorded public stream. Compressed views are approximate."""
import json
from pathlib import Path
from feedback_seat_live import MultiSeat,torch,np,CAMS
from feedback_seat_cache import video,cv2
from g1_world_codec import observe
from feedback_views import view
from feedback_verifier import observation
from confirm_watch import atomic

def replay(folder):
    s=json.loads((folder/'summary.json').read_text())
    assert not s['assisted'] and s['sponge_permit'] is None
    t0=s['release']
    h=json.loads((folder/'handoff.json').read_text())
    recorded={r['elapsed']:r for r in h['seat_multiview']}
    assert t0%4==0 and t0==s['policy_release_tick']
    g=MultiSeat(None,True)
    g.watch=True
    streams=[video(folder,t0,k)for k in ('first_person','right_hand')]
    rows=[]
    with np.load(folder/'robot.npz')as z:
        points={k:z[k] for k in ('q','p','r','g')}
    for t in range(1101):
        if not all(c.grab() for c in streams):break
        if t%4:continue
        j=(t0+t)//4
        obs=dict(joint_pos=points['q'][j],eef_pos=points['p'][j],eef_quat=points['r'][j],gripper_pos=points['g'][j])
        a,b=[cv2.cvtColor(c.retrieve()[1],cv2.COLOR_BGR2RGB)for c in streams]
        obs[CAMS[0]]=a
        obs[CAMS[2]]=b
        # Continue collecting fresh views after the usual observation cutoff.
        g.ticks=min(g.ticks,119)
        g.observe(obs)
        if g.belief is None:continue
        rows.append(dict(t=t,estimated=g.belief,recorded=recorded[t].get('scores'),fresh=g.fresh))
    for c in streams:c.release()
    diff=np.array([np.asarray(r['estimated'])-r['recorded'] for r in rows if r['recorded']])
    print('recorded vs decoded mean abs',np.abs(diff).mean(0))
    a=[r for r in rows if r['t']>=480]
    print('later estimated range',np.min([v['estimated']for v in a],axis=0),np.max([v['estimated']for v in a],axis=0))
    for key,rule in [('unanimous',lambda a,b,c:min(a,b,c)>.75),('old_threshold',lambda a,b,c:a>.25 and b>.75),('support',lambda a,b,c:a>.72 and b>.4 and c>.92)]:
        for label,eligible in (('recorded',[r for r in rows if r['recorded']]),('estimated',a)):
            longest=streak=0;first=None
            for row in eligible:
                streak=streak+1 if rule(*row[label]) else 0
                if streak==6 and first is None:first=row['t']
                longest=max(longest,streak)
            print(key,label,'streak',longest,'first six',first)
    atomic(Path('out/recheck/dock/late-recheck.json'),json.dumps(rows,indent=1))
if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    replay(Path('out/recheck/hybrid/whole-client/101426/19'))
