"""Offline paired experiment report. Metadata and metrics are never policy inputs."""
import re, json
import numpy as np
from confirm_watch import S,O,read,done,stable,lift,atomic,stamp
from grip_validation import candidate,folder
def audit(stages):
    report=[]
    for stage in stages:
        for k,r in sorted(done(stage).items()):
            d=folder(r)
            p=np.load(d/'robot.npz')['p'][0,0]
            seed=r.get('scene_seed',42)
            matches=re.findall(r'Environment seed\s*:\s*(\d+)',(d/'run/server.log').read_text(errors='replace'))
            assert matches and int(matches[-1])==seed,(d,matches,seed)
            h=r['heading']
            m=np.load(d/'lid-motion.npy')
            g=np.load(d/'guard.npy')
            mask=g[:,2]>0
            a=np.load(d/'trace.npz')['cmd']
            close=a[:,15]<0
            starts=np.flatnonzero(close & ~np.r_[False,close[:-1]])
            assert mask[starts//4].all()
            if r['permit'] is not None:
                i=r['permit']//4
                assert i>=35 and m[i,1]>=3 and m[i,2]==0 and min(g[i-35:i+1,1])>.69
            report.append(dict(stage=stage,k=k,seed=seed,opening=r['approach'],start_yaw=round(h['reset_yaw_deg'],4),wrist_xyz=np.round(p.astype(float),5).tolist(),turn=h['steps']['160'][2],transfer=r['transfer'],retrieval_used=r.get('retrieval_used',False),lid_lift='1a_lid_lifted_1cm' in r['scores'],stable=stable(r),unlock=r['permit'],early=r['premature'],first_close=r['first_close'],lift=lift(r),review=candidate(r)))
    for seed in set(x['seed'] for x in report):
        pair=[x for x in report if x['seed']==seed]
        if seed!=42 and len(pair)==2:assert set(x['opening'] for x in pair) in ({'aligned','intent'},{'intent','retrieve'},{'intent','direct'},{'direct','calibrated'})
        z=np.array([[x['start_yaw']]+x['wrist_xyz'] for x in pair])
        assert np.ptp(z,axis=0).max()<.002,(seed,z)
    return report

def report(stages=('guarded6','guarded7','guarded8')):
    rows=audit(stages)
    unique={}
    for r in rows:
        if r['seed']!=42:unique[r['seed']]=tuple([r['start_yaw']]+r['wrist_xyz'])
    assert len(set(unique.values()))==len(unique)
    atomic(O/'GalBot-hand-targets.json',json.dumps(rows,indent=2))
    out=['# Do predicted hand targets help the robot lift the lid?',stamp()+' · Local GalBot simulator · 24 seconds per trial',
    'Both versions use the same GR00T visual features, handover criteria, right-wrist pickup policy and lid check. Each uses the same 20,640 training windows from 802 demonstrations, 1,142 windows from 49 development demonstrations, 19 epochs and training seed 225. No right-gripper close commands appear in the opening targets.',
    'The new model predicts both hand targets 12, 24 and 36 control ticks ahead in the current base frame. Only demonstration labels before peak opening contribute to the extra loss. During rollout the model predicts those targets from the cameras, joint state and recent movement. It cannot read future frames or scoring events.',
    '## Simulator results',
    '| Starts | Opener | Runs | Lid lifted | Stable lid | Enabled | Early | Part moved 1 cm | Grip and wrist checks |\n|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for fixed in (True,False):
        for mode,label in [('aligned','Original'),('intent','With hand targets')]:
            a=[x for x in rows if x['opening']==mode and (x['seed']==42)==fixed]
            if not a:continue
            counts=[sum(bool(x[k]) for x in a) for k in ['lid_lift','stable','unlock','early','lift','review']]
            group='Repeated seed 42' if fixed else 'Matched positions'
            out[-1]+='\n| '+group+' | '+label+' | '+str(len(a))+' | '+' | '.join(map(str,counts))+' |'
            print(group,label,len(a),counts)
    out+=['A part can move without being held. The final column requires a grip command before the lift, continued grip for at least a second through timeout, and a measured wrist rise above 10 cm. These candidates still need camera review.',
          '## Matched starts','The simulator log supplies the seed. The starting heading and wrist coordinates come from the observed robot, independently of the seed. Right-hand pickup remains disabled until the head camera sees both an open chamber and low lid motion.',
          '| Seed | Start yaw | Initial left wrist XYZ in metres | Original | With hand targets |\n|---:|---:|---|---|---|']
    def outcome(r):
        if not r:return 'Pending'
        if r['early']:return 'Early unlock'
        if r['transfer'] is None:return 'No handover, lid rose' if r['stable'] else 'No handover'
        if r['review']:return 'Check grasp on video'
        if r['lift']:return 'Part moved'
        if r['unlock'] is not None:return 'Pickup enabled'
        if r['stable']:return 'Opened, pickup locked'
        if r['lid_lift']:return 'Partial lid lift'
        return 'No lift'
    for seed in sorted(set(x['seed'] for x in rows if x['seed']!=42)):
        pair={r['opening']:r for r in rows if r['seed']==seed}
        first=next(iter(pair.values()))
        out[-1]+=f"\n| {seed} | {first['start_yaw']:.2f}° | {first['wrist_xyz']} | {outcome(pair.get('aligned'))} | {outcome(pair.get('intent'))} |"
    for mode in ['aligned','intent']:
        a=[x for x in rows if x['seed']!=42 and x['opening']==mode]
        n=sum(x['transfer'] is not None for x in a)
        valid=sum(x['transfer'] is not None and x['stable'] for x in a)
        out.append(f"{'Original' if mode=='aligned' else 'With hand targets'} · the opening controller took over on {n}/{len(a)} matched trials. {valid} reached stable opening with a handover. A lid can rise under the approach controller alone.")
    links=[f'[Batch {s[7:]} video](GalBot-{s}-all.mp4)' for s in stages if (O/('GalBot-'+s+'-all.mp4')).is_file()]
    out.append(' · '.join(links+['[Trial data](GalBot-hand-targets.json)','[Live monitor](GalBot-lab.html)']))
    atomic(O/'GalBot-hand-targets.md','\n\n'.join(out)+'\n')
    return rows
if __name__=='__main__':report()
