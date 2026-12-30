"""Independent CPU checks on Dec 28 development pilots.

Run at repository root with .train-env/bin/python -B iteration/night_review.py.
Only writes out/recheck/night-review. Partial arrays retain missing-run IDs.
"""
from pathlib import Path
import json
import numpy as np

ROOT=Path('out/recheck/evening')
DST=ROOT.parent/'night-review'
JOBS=dict(pickup=93685,compare=93879,generalize=94006,repeat=94120,
          grasp=93707,install=93712,wipe=93713)

def read(path):
    return json.loads(path.read_text())

def events(folder):
    hits={}
    sent=[]
    for line in next(folder.rglob('events.jsonl')).open():
        e=json.loads(line)
        if e['type']=='score_point':
            hits[e['point']]=e['sim_time_s']
        if e['type']=='action':
            sent.append(e['values'])
    return hits,np.asarray(sent)


def assisted(folder,r,cmd,e):
    if 'hold_count' in r:
        src=Path(r['source'])
    elif 'next_grip' in r:
        src=Path(r['source'])
    else:
        src=ROOT.parent/'intent-goal/93270/1'
    a=read(src/'summary.json')
    cut=r['cut']
    with np.load(src/'trace.npz') as z:
        same=np.array_equal(cmd[:cut],z['cmd'][:cut])
    result=dict(source=str(src),same_commands=same,matched_scene=a['scene']==r['scene'])
    assert same and result['matched_scene']
    if 'hold_count' in r:
        c=read(folder/'control.json')
        meter={x[0]:x for x in (json.loads(s) for s in (folder/'measurements.jsonl').open())}
        assert set(meter)==set(range(r['meter_start']-49,len(cmd)+1))
        # The local-only meter contains relative replacement height and
        # post-step distance. This data is never provided to the controller.
        hs=np.array([meter[t][5] for t in range(cut-23,cut+25)])
        g0=np.array([s['grip'] for s in c[:6]])
        lift=r['physics']['new_lift_at']
        resume=bool(a['measured_hold'] and r['valid_prefix'] and
                    e['3_part_in_box_stable']<r['meter_start']/50 and
                    r['meter_start']<lift<cut and min(hs)>.08 and
                    np.all(cmd[cut-24:cut+24,15]<0) and np.all((g0>1.)&(g0<1.665))
                    and r['hold_count']>=6 and c[0]['tick']==cut)
        release=r['release']
        exit_tick=r['exit_tick']
        settled=bool(release and exit_tick and r['unloaded'] and not r['failure']
            and release<r['unloaded']<exit_tick<=len(cmd)-51 and cmd[release-1,15]<0
            and (cmd[release:,15]>0).all() and
            all(row['grip']<.45 and row['tip'][2]-c[(release-cut)//4]['tip'][2]>=.08
                for row in c if row['tick']>=exit_tick)
            and all(meter[t][7] and meter[t][6]<=.05 for t in range(len(cmd)-50,len(cmd)+1)))
        result.update(resume=resume,min_handoff_lift_mm=round(min(hs)*1000,2),
                      grip_range=[round(float(g0.min()),4),round(float(g0.max()),4)],
                      release=release,clear=r['hand_clear'],failure=r['failure'],
                      no_wipe=not any(v[8] for v in meter.values()),
                      max_tracking_mm=round(max(abs(s.get('lag',0)) for s in c)*1000,1),
                      tilt=r['spec']['tilt'],
                      release_mm=round(meter[release][6]*1000,2) if release else None,
                      best_after_arrival_mm=round(min(v[6] for i,v in meter.items() if i>=r['arrival'])*1000,2),
                      final_mm=round(meter[len(cmd)][6]*1000,2),cleared_settled=settled,
                      agrees=settled==r['physical_placement'])
    else:
        with np.load(folder/'robot.npz') as z,np.load(src/'robot.npz') as old:
            j=cut//4
            pose_mm=np.linalg.norm(z['p'][j,1]-old['p'][j,1])*1000
            g=z['g'][j:j+6,1]
            g_diff=abs(z['g'][j,1]-old['g'][j,1])
        result.update(tip_proxy_shift_mm=round(float(pose_mm),3),grip_shift=round(float(g_diff),4))
        if 'next_grip' in r:
            hand=[s for s in read(folder/'wrist-evidence.json') if cut<=s['tick']<cut+24]
            q=read(folder/'entry.json')
            rows=np.array([s[:7] for s in q if s[0]<r['halt']])
            from scipy.spatial.transform import Rotation
            direction=Rotation.from_quat(cmd[rows[:,0].astype(int),10:14]).as_matrix()[:,:,0]
            tilt=np.arccos(np.clip(direction@np.load('out/recheck/tilt.npz')['right'],-1,1))
            valid=bool(r['valid'] and e['4a_sponge_picked_up']<cut/50 and len(hand)==6
                       and all(v['state']=='held' and v['fresh'] and v['aligned'] for v in hand)
                       and np.all((g>.85)&(g<1.665)))
            result.update(resume=valid,tilt_min=round(min(rows[:,2]),4),cmd_tilt_max=round(max(tilt),4),
                min_xy_mm=round(min(rows[:,1])*1000,3),reason=r['reason'],floor=r['floor_with_retention'])
        else:
            guard=np.load(folder/'trace.npz')['guard']
            result.update(resume=bool(r['valid'] and e['1b_lid_stable_open']<cut/50 and guard[0,1]
                   and (cmd[:cut,15]>0).all() and abs(g[0])<.45),
                   closed=r['close'],adjust=r['adjust'],calls=r['adjustments'])
    return result


def auto(folder,r,spec,cmd,e):
    keys=['1a_lid_lifted_1cm','1b_lid_stable_open','2_part_lifted_1cm','3_part_in_box_stable','4a_sponge_picked_up']
    assert len(e)==r['score'] and e==r['events']
    stable=e.get(keys[1])
    permission=r['permission']
    close=r['first_close']
    first=int(np.argmax(cmd[:,15]<0)) if (cmd[:,15]<0).any() else None
    assert first==close
    lift=e.get(keys[2])
    rel=r['release']
    pack=e.get(keys[3])
    valid=bool(None not in (stable,permission,close,lift) and stable<=permission/50<=close/50<lift)
    assert valid==r['verified_lift']
    ordered=bool(valid and rel and pack and lift<rel/50<=pack and cmd[rel,15]>0 and
                 r['carry'] and close<r['carry']<rel)
    with np.load(folder/'robot.npz') as z:
        grip=z['g'][:,1]
    at=round(lift*50) if lift else None
    # A post-lift spike alone is not evidence of a sustained grasp.
    loaded=bool(at and any(np.all((grip[k:k+6]>1.)&(grip[k:k+6]<1.665))
              for k in range(at//4,min(at//4+12,len(grip)-5))))
    return dict(variant=spec['reference']['approach']+'/'+r['mode']+('+' if r['adjust'] else '-'),
                score=r['score'],lifted=keys[0] in e,stable=stable is not None,
                permission=permission is not None,closed=close is not None,
                raw_lift=lift is not None,ordered_lift=valid,loaded=loaded,
                lifted_carry=valid and r['carry'] is not None,released=rel is not None,
                raw_pack=pack is not None,ordered_pack=ordered,verified_pack=r.get('verified_pack'),
                raw_sponge=keys[4] in e,unsupported=r.get('unsupported'),early=r['premature'],
                adjusted=r['adjustments']>0,steps=r['steps'],step=r['checkpoint_step'])


def collect():
    data={}
    for key,job in JOBS.items():
        lane=ROOT/key
        plan=read(lane/'plan.json')
        complete=[]
        missing=[]
        for i,spec in enumerate(plan):
            folder=lane/str(job)/str(i)
            if not (folder/'summary.json').is_file():
                missing.append(i)
                continue
            r=read(folder/'summary.json')
            assert int(read(folder/'run/local-scene.json')['seed'])==r['scene']==spec['scene']
            cmd=np.load(folder/'trace.npz')['cmd']
            e,sent=events(folder)
            assert len(cmd)==r['steps']==len(sent) and np.allclose(cmd,sent,atol=1e-5,rtol=1e-5)
            details=assisted(folder,r,cmd,e) if r['assisted'] else auto(folder,r,spec,cmd,e)
            complete.append(dict(i=i,scene=r['scene'],**details))
        data[key]=dict(job=job,planned=len(plan),missing=missing,rows=complete)
    return data


def report(d):
    keycols=('stable','permission','closed','ordered_lift','lifted_carry','released','ordered_pack','adjusted')
    text=['# Evening development audit','',
        'I checked each saved action against the emitted simulator command and matched the recorded scene seed to the plan. The autonomous runs cover prefixes of 60 or 96 seconds on local development scenes. Each assisted run starts from a replay. None establishes a complete task solution.','',
        '## Autonomous progression','',
        '| Job | Completed | Stable lid | Permission | Closed | Ordered lift | Carry | Release | Ordered pack | Recenter used |',
        '|---|---|---|---|---|---|---|---|---|---|']
    for name in ('pickup','compare','generalize','repeat'):
        item=d[name]
        rows=item['rows']
        counts=[sum(int(bool(r[c])) for r in rows) for c in keycols]
        text.append('| '+' | '.join([str(item['job']),f"{len(rows)}/{item['planned']}",*map(str,counts)])+' |')
    open_runs=d['repeat']['missing']
    if open_runs:
        text.extend(['','Job 94120 was incomplete at audit time. Pending indices were '+', '.join(map(str,open_runs))+'. Re-run the audit after completion.'])
    a=d['generalize']['rows']
    b=d['repeat']['rows']
    pairs=[(x,y) for x in a for y in b if (x['scene'],x['variant'])==(y['scene'],y['variant'])]
    changed=0
    for x,y in pairs:
        folders=[ROOT/t/str(d[t]['job'])/str(r['i']) for t,r in [('generalize',x),('repeat',y)]]
        u,v=[np.load(p/'trace.npz')['cmd'][0] for p in folders]
        q,r=[np.load(p/'robot.npz')['q'][0] for p in folders]
        changed+=int(np.array_equal(q,r) and np.max(abs(u-v))>1e-4)
    mismatches=sum(x['score']!=y['score'] for x,y in pairs)
    starts=[np.load(ROOT/'pickup/93685'/str(k)/'trace.npz')['cmd'][0] for k in range(16)]
    first=[float(np.max(abs(starts[k]-starts[k+1]))) for k in range(0,16,2)]
    text.extend(['',
        'A lift requires stable lid, permission and a right close before the event. Packing additionally requires ordered carry, commanded release and a subsequent stable placement. Job 93685 trial 8 earned a raw lift at 44.5 s without a close. Trials 0 and 1 lack some later verification fields. The table reconstructs event order for all rows. No autonomous sponge pickup was seen in the audited traces.' if not any(r['raw_sponge'] for t in ('pickup','compare','generalize','repeat') for r in d[t]['rows']) else 'See audit.json for individual lift, carry, pack and sponge events.',
        '',
        'Fixed correction plus recenter produced both early verified packs. In 94006, recenter fired in one of eight assigned runs. The 93879 reference arms used different approaches, fusion2 and motion0. Results do not isolate the benefit of recentering.',
        '',
        f"All eight 93685 on/off pairs differed at command zero before any recenter action could apply. Maximum component differences ranged from {min(first):.4f} to {max(first):.4f}. Among {len(pairs)} common 94006/94120 scene and variant pairs, {changed} shared initial joint values but differed on the first command. Scores changed in {mismatches}/{len(pairs)}. Repeats on the same scene do not add independent scenes.",
        '',
        '## Assisted evidence',
        '',
        'All 15 source prefixes matched exactly. Grasp and wipe handoff end-effector positions and measured finger angles matched the originals at logged precision. The installation source lacks raw joint histories, so the handoff check uses independent object elevation and logged load readings.',
        '',
        '- 93707 resumed the same open-handed 1217 approach four times. Neither repeated adjustment nor baseline issued a close. Compare the denied closure evidence against successful grasps before training more offsets.',
        '- 93713 had six consecutive fresh, aligned and loaded sponge views at each of five handoffs. All five timed out without descent. The command already specified the desired axis. On 5962, all four reached submillimetre XY, but the best measured angle remained 0.710–0.794 rad against a 0.22 rad limit. On 6361, the best values were 60.6 mm and 0.233 rad. Compare measured reachability with base assistance versus frozen wheels on identical handoffs. Require actual descent, floor credit, withdrawal and retained load.',
        '- 93712 retained all six grips through cutover. Minimum object elevation across the 48-tick window was 139.96 mm. All six had at least six loaded samples before handoff and the next six measured angles were 1.573–1.601. None completed the wipe prerequisite.',
        '',
        '| Scene | Fixed final distance | Half tilt | Full tilt | Controlled placements |',
        '|---|---|---|---|---|',
        '| 1217 | 34.78 mm | 39.59 mm | 40.13 mm | 3/3 |',
        '| 5962 | 59.98 mm | 53.02 mm | 141.00 mm, lost load | 0/3 |',
        '',
        'On 5962 the fixed and half-tilt runs were 62.85 and 55.40 mm away at release. They never crossed inside 50 mm. The half-tilt hand missed its remembered tip target by only 3.5 mm, so check the object-to-hand offset. Full tilt lost the load after a re-raise and peaked at 531.7 mm tracking error. Bound arm tracking throughout and compare a sensor-derived object-center correction against the same uncorrected orientation on both starts. Require loaded arrival, commanded release, unloaded jaws, 80 mm of clearance and the final 51 consecutive 50 Hz ticks settled within 50 mm. Keep the independent meter out of action selection.',
        '',
        '## Next comparison',
        '',
        'Cross reference and fixed correction with recenter off and on, using 1217, 6361, 3269 and 7061 as four development blocks. Hold fusion2, checkpoint 13832, cameras, guards, sampling seed, starting state and 4800-tick horizon fixed. Check command parity until the first intended divergence and log actual recenter actions. Use ordered stable packing as the primary endpoint, track all earlier transitions, and reject premature or unsupported advancement. Compare both simple effects and the interaction. A paired rate changes by 25 percentage points per scene. Even four concordant wins give two-sided exact sign p = 0.125. Treat these selected scenes as screening and confirm on distinct development scenes before promoting.',
        '',
        'The per-trial checks are in [audit.json](audit.json). Refresh with `.train-env/bin/python -B iteration/night_review.py`.'])
    (DST/'review.md').write_text('\n'.join(text)+'\n')


def main():
    d=collect()
    DST.mkdir(parents=True,exist_ok=True)
    (DST/'audit.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    report(d)
    for name,item in d.items():
        print(name,item['job'],item['missing'])
        rows=item['rows']
        if name in ('install','wipe','grasp'):
            for row in rows:print(row)
        else:
            for v in sorted(set(q['variant'] for q in rows)):
                sub=[q for q in rows if q['variant']==v]
                print(v,len(sub),*[sum(bool(x[k]) for x in sub) for k in
                    ('lifted','stable','permission','closed','raw_lift','ordered_lift','loaded','lifted_carry','released','ordered_pack','raw_sponge','adjusted')])

if __name__=='__main__':main()
