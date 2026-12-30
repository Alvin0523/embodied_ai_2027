"""Reconcile night rollouts without touching trials, workers or policies.

Run from the root using .train-env/bin/python -B iteration/night_review_panels.py
Only finished summaries are read. Every changed snapshot is retained atomically.
"""
import hashlib, json, os, fcntl, datetime, collections
from pathlib import Path
import numpy as np

BASE=Path('out/recheck')
DST=BASE/'night-review'
LANES=('night-chain','night-chain-angle','night-style-live','night-pose',
       'night-handoff','night-handoff-angle')
CAMS=['first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb']
OBS={'q':'joint_pos','p':'eef_pos','r':'eef_quat','g':'gripper_pos','prev':'actions'}
EVENTS=['1a_lid_lifted_1cm','1b_lid_stable_open','2_part_lifted_1cm',
        '3_part_in_box_stable','4a_sponge_picked_up','4b_wipe_floor']
MATRIX=np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]])
STEPS=('raised','stable','authorized','close','lift','release','pack','permit','sponge_close','sponge','floor')


def read(path):
    return json.loads(path.read_text())


def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else np.ascontiguousarray(x).tobytes()).hexdigest()


def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(data)
    tmp.replace(path)


def native(x):
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x))


def dump(x):
    return json.dumps(x,indent=2,default=native,allow_nan=False,sort_keys=True)+'\n'


def required(value,reason):
    if not value:
        raise ValueError(reason)


def first(x):
    return int(np.argmax(x)) if np.any(x) else None


def scores(folder,trial,cmd):
    # Simulator action events are indexed from 1. Policy commands are indexed from 0.
    run=folder/'run'
    path,=run.glob('episodes/*/env_0000/episode_000000/events.jsonl')
    manifest=read(path.parent/'manifest.json')
    n=len(cmd)
    required(manifest['recorded_steps']==n and not manifest['video_errors'],'video manifest')
    required(abs(manifest['step_seconds']-.02)<1e-7,'time base')
    result=read(run/'result.json')
    required(result=={k:trial[k] for k in result},'benchmark result')
    hits={}
    requests=[]
    actual=[]
    for row in path.open():
        event=json.loads(row)
        if event['type']=='action':
            requests.append(event['values'])
            actual.append(event.get('applied_values'))
            required(event['step']==len(requests) and abs(50*event['sim_time_s']-len(requests))<1e-3,
                  'action clock')
        if event['type']=='score_point':
            k=event['point']
            required(k not in hits and abs(event['sim_time_s']*50-len(requests))<1e-3,'scorer clock')
            hits[k]=event['sim_time_s']
        required(event['type']!='simulator_error','simulator error')
    requested=np.asarray(requests,dtype=np.float32)
    applied=np.asarray(actual,dtype=np.float32)
    required(requested.shape==applied.shape==cmd.shape==(n,20),'actions missing')
    required(np.isfinite(cmd).all() and np.array_equal(cmd,requested),'sent trace mismatch')
    required(np.isfinite(applied).all() and np.allclose(requested,applied,atol=1e-6,rtol=0),'applied mismatch')
    required(hits==trial['events'],'event summary mismatch')
    data=read(path.parent/'score.json')
    metric=read(run/'metrics.json')['chamber_process']
    for other in [data,metric]:
        required(trial['score']==other['process_score']==len(hits),'point total')
        required(trial['points']==other['points'] and
                 {k for k,v in other['points'].items() if v}==set(hits),'point names')
    required(result['steps']==metric['episode_steps']==n and result['rate']==50 and result['prefix']==4,
             'incorrect horizon')
    return {k:int(round(v*50)) for k,v in hits.items()},requested,path.parent,float(np.max(np.abs(applied-requested)))


def frame_hashes(folder,camera,ts):
    """Compressed video is secondary evidence. Hashes are not the raw policy bytes."""
    import av
    seq=sorted({j for t in ts if t is not None for j in [t-4,t] if j>=0})
    hashes={}
    if not seq:return hashes
    with av.open(str(folder/(camera+'.mp4'))) as container:
        stream=container.streams.video[0]
        required(stream.average_rate==50 and stream.start_time==0,'camera clock')
        stream.thread_count=1
        cursor=-1000
        seen=None
        for t in seq:
            if t-cursor>220:
                container.seek(round((t/50)/stream.time_base),stream=stream,backward=True)
                seen=container.decode(video=0)
            for frame in seen:
                cursor=round(float(frame.pts*stream.time_base)*50)
                if cursor<t:continue
                required(cursor==t,'lost video timestamp')
                hashes[str(t)]=sha(frame.to_ndarray(format='rgb24'))[:24]
                break
            required(str(t) in hashes,'missing video frame')
    return hashes


def camera(folder,movie,robot,ticks,flags):
    raw={}
    for tag,path in [('reset','initial.json'),('cut','handoff.json')]:
        if not (folder/path).exists():continue
        data=read(folder/path)
        if not data['observations']:continue
        obs=data['observations']
        t=0 if tag=='reset' else ticks['cut']
        for label,k in OBS.items():
            required(obs[k]['sha256']==sha(robot[label][t//4]),'sensor digest '+tag+' '+k)
        raw[tag]={c:obs[c]['sha256'] for c in CAMS}
        if tag=='reset':
            raw['first_command']=data['command']['sha256']
    required('reset' in raw,'missing reset hashes')
    if 'cut' in raw:
        raw['repeated_reset_at_cut']=[c for c in CAMS if raw['cut'][c]==raw['reset'][c]]
        if raw['repeated_reset_at_cut']:flags.append('reset camera repeated at cut')
    if (folder/'fingerprint.json').exists():
        seq=read(folder/'fingerprint.json')
        required(len(seq)==min(41,len(robot['q'])),'fingerprint count')
        for j,e in enumerate(seq):
            required(e['tick']==4*j and e['hashes'][3:]==[sha(robot[k][j])[:24] for k in ['q','p','r']],
                      'fingerprint state')
        required(seq[0]['hashes'][:3]==[raw['reset'][c][:24] for c in CAMS],'raw reset hash')
        raw['first_41']=[e['hashes'][:3] for e in seq]
        raw['repeated_pairs']=[sum(v['hashes'][j]==u['hashes'][j] for u,v in zip(seq,seq[1:])) for j in range(3)]
    keys=('permission','close','carry','release','permit','cut')
    compressed=frame_hashes(movie,CAMS[0],[ticks.get(k) for k in keys])
    raw['decoded_head']={}
    for k in keys:
        t=ticks.get(k)
        if t is not None and t>=4:
            fresh=compressed[str(t)]!=compressed[str(t-4)]
            if not fresh:flags.append('unchanged compressed head '+k)
            raw['decoded_head'][k]=dict(t=t,changed_4=fresh,hash=compressed[str(t)])
    return raw


def before(folder,spec,trial,applied,robot,hits,raw):
    source=Path(spec['source'])
    cut=spec['cut']
    pick=spec['close']
    required(trial['source']==spec['source'] and trial['cut']==cut and trial['source_close']==pick,
             'handoff specification')
    required(read(source/'run/local-scene.json')['seed']==trial['scene'],'wrong replay scene')
    original=read(source/'summary.json')
    required(not original['assisted'] and original['carry']==cut,'nested replay')
    with np.load(source/'trace.npz') as z:
        required(sha(z['cmd'][:cut])==spec['prefix_sha256'],'source prefix drift')
        same=np.array_equal(z['cmd'][:cut],applied[:cut])
    close_ok=bool(pick<cut and np.all(applied[:pick,15]>0) and np.all(applied[pick:cut,15]<0))
    with np.load(source/'robot.npz') as z:
        i=cut//4
        required({k:sha(z[k][i]) for k in ['p','r','g']}==spec['pose_sha256'],'pose source drift')
        u,v=z['r'][i,1].astype(float),robot['r'][i,1].astype(float)
        angle=2*np.arccos(np.clip(abs(u@v)/(np.linalg.norm(u)*np.linalg.norm(v)),0,1))
        d=np.linalg.norm(z['p'][i,1]-robot['p'][i,1])
        grip=robot['g'][i,1]
        dg=abs(grip-z['g'][i,1])
    phys=bool(hits.get(EVENTS[1],cut)<=pick<hits.get(EVENTS[2],cut)<cut)
    required(same==trial['matched_commands'] and phys==trial['physics_before_cut'],'reported prefix')
    status=bool(same and close_ok and phys and d<=.012 and angle<=.08 and dg<=.035 and 1.<grip<1.66
                and trial['first_live_tick']==cut and 'cut' in raw and not raw['repeated_reset_at_cut']
                and trial.get('assessment') and trial['assessment']['fresh'])
    prefix_points=[k for k,t in hits.items() if t<=cut]
    return dict(cut=cut,valid=status,source=str(source),prefix_points=prefix_points,
                live_points=[k for k,t in hits.items() if t>cut],distance_mm=float(1000*d),
                angle_rad=float(angle),gripper_delta=float(dg),exact=same)


def gate(folder,guard,ticks,flags):
    # Distinguish a permitted close from a permission asserted on some unrelated earlier tick.
    by_tick={int(t):bool(ok) for t,score,ok in guard}
    required(np.array_equal(guard[:,0],4*np.arange(len(guard))) and np.isfinite(guard).all(),
             'guard samples')
    checks={}
    if (folder/'model.json').exists() or (folder/'lid.json').exists():
        is_model=(folder/'model.json').exists()
        logs=read(folder/('model.json' if is_model else 'lid.json'))
        audit=logs['guard' if is_model else 'audit']
        settled=logs['settled' if is_model else 'log']
        required(len(audit)==len(guard)==len(settled),'per-view evidence length')
        required(np.allclose(guard[:,1],np.max(np.array(audit)[:,:2],1),atol=1e-5),'guard scores')
        for key in ['permission','close','grasp']:
            t=ticks[key]
            if t is None:continue
            i=t//4
            checks[key]=dict(active=bool(audit[i][2] or audit[i][3]),repeat=settled[i][2],
                              quiet=settled[i][1],delta=settled[i][0])
            if not checks[key]['active']:flags.append('gate inactive at '+key)
            if checks[key]['repeat']:flags.append('repeated lid patch at '+key)
    return by_tick,checks


def motion(folder,spec,r,cmd):
    lane=folder.parents[1].name
    if lane=='night-pose':
        changes=[]
        for e in read(folder/'decisions.json'):
            t=e['t']
            delta=np.asarray(e['applied'])
            required(0<=t<160 and t%4==0,'late pose adjustment')
            desired=np.asarray(e['original'])+MATRIX@delta
            required(np.allclose(cmd[t:t+4,16:],desired,atol=1.e-6,rtol=0),'pose adjustment mismatch')
            if np.linalg.norm(delta)>1.e-7:changes.append(t)
        earliest=min(changes,default=None)
        required(earliest==r['first_steer'] and len(changes)==r['corrections'],'pose change counter')
        return earliest
    if lane=='night-style-live':
        for item in spec['weights']:
            required(sha(Path(item['path']).read_bytes())==item['sha256'],'weights drifted')
        return 0
    actions=read(folder/'interventions.json')
    change=min((x['tick'] for x in actions),default=None)
    required(change==r['first_change'] and len(actions)==r['changes'],'event counter')
    if change is not None and lane.endswith('-angle'):
        required(change>r['release'],'visual change before release')
    return change


def audit(folder,spec):
    lane=folder.parents[1].name
    r=read(folder/'summary.json')
    assisted=lane.startswith('night-handoff')
    flags=[]
    required(assisted==r['assisted']==bool(spec.get('assisted',False)),'wrong cohort')
    required(r['scene']==spec['scene']==read(folder/'run/local-scene.json')['seed'],'wrong scene')
    required(r['steps']==spec['steps'] or r['complete'],'missing steps')
    required(r['mode']==spec['mode'] and spec.get('variant')==r.get('variant') and r['checkpoint_step']==13832,
             'intervention identity')
    variant=r.get('variant',r['mode'])
    with np.load(folder/'trace.npz') as trace:
        cmd=trace['cmd']
        guard=trace['guard']
        seat=trace['seat'] if 'seat' in trace.files else None
        drop=trace['drop'] if 'drop' in trace.files else None
        disc=trace['disc'] if 'disc' in trace.files else None
    with np.load(folder/'robot.npz') as z:
        required(int(z['stride'])==4,'state stride')
        obs={k:z[k] for k in OBS}
    required(all(len(x)==len(cmd)//4 and np.isfinite(x).all() for x in obs.values()),'bad robot trace')
    hits,a,movie,max_applied_delta=scores(folder,r,cmd)
    required(read(movie.parents[1]/'run.json')['environment_config']['seed']==r['scene'],'executed seed')
    changed=motion(folder,spec,r,a)
    jaw=obs['g'][:,1]
    closed=a[:,15]<0
    edges=np.flatnonzero(closed&~np.r_[False,closed[:-1]]).tolist()
    opened=np.flatnonzero(~closed&np.r_[False,closed[:-1]]).tolist()
    first_close=edges[0] if edges else None
    permission=next((int(t) for t,_,v in guard if v),None)
    raised,lid,lift,pack,pickup,floor=[hits.get(k) for k in EVENTS]
    required(first_close==r['first_close'] and permission==r['permission'] and
             lid==(round(r['stable']*50) if r['stable'] is not None else None),'reported open/close')
    carry=r['carry']
    grasp=max((t for t in edges if carry is not None and t<carry),default=None)
    release=next((t for t in opened if carry is not None and t>carry),None)
    post=[t for t in edges if release is not None and t>release]
    sponge=post[0] if post else None
    permit=r.get('permit')
    wipe=r.get('floor_start')
    required(grasp==r.get('grasp') and release==r['release'] and sponge==r.get('sponge_close'),
             'carry/release grip edge mismatch')
    ticks=dict(permission=permission,close=first_close,grasp=grasp,carry=carry,release=release,
               permit=permit,sponge_close=sponge,cut=r.get('cut'),wipe=wipe)
    raw=camera(folder,movie,obs,ticks,flags)
    required(sha(a[0])==raw['first_command'],'first action hash')
    allow,gate_checks=gate(folder,guard,ticks,flags)
    replay=before(folder,spec,r,a,obs,hits,raw) if assisted else None
    if assisted:
        required(replay['valid']==r['valid_prefix'],'assisted validity mismatch')
    eligible=not assisted or replay['valid']
    premature=any(t is not None and (lid is None or t<lid) for t in (permission,first_close))
    required(premature==r['premature'],'premature label')
    refused=[t for t in edges if (release is None or t<release) and not allow.get(t,False)]
    if refused:flags.append('part closed without current permission')
    if premature:flags.append('early permission or grip')
    ok=bool(eligible and raised is not None and lid is not None and raised<=lid)
    auth=bool(ok and permission is not None and permission>=lid and not premature)
    close=bool(auth and first_close is not None and first_close>=permission and not refused)
    loaded=None
    rise=None
    if grasp is not None:
        from tray_geometry import transform,arms
        rise=transform(obs['q'][carry//4],arms[1])[2,3]-transform(obs['q'][grasp//4],arms[1])[2,3]
        g=jaw[carry//4-2:carry//4+1]
        loaded=bool(len(g)==3 and np.all((g>1)&(g<1.66)) and rise>.08 and
                    carry-grasp>=32 and np.all(closed[grasp:carry]))
    seen=bool(close and loaded and lift is not None and grasp<lift<=carry)
    if seen!=bool(r['verified_lift']):flags.append('lift differs from causal carry check')
    unloaded=None
    lost=None
    supported_release=False
    if release is not None:
        g=jaw[carry//4:release//4+1]
        bad=(g<.85)|(g>1.665)
        lost=bool(len(g)>=3 and np.any(bad[2:]&bad[1:-1]&bad[:-2]))
        last=sponge or len(a)
        fresh=abs(jaw[release//4+1:last//4])<.45
        k=first(fresh[2:]&fresh[1:-1]&fresh[:-2]) if len(fresh)>=3 else None
        if k is not None:unloaded=release+(k+3)*4
        supported_release=bool(seen and not lost and not bad[-1] and unloaded is not None and
                               np.all(closed[grasp:release]) and np.all(a[release:last,15]>0))
        if drop is not None:
            end=drop[-1]
            required(end[0]==release and abs(end[1]-jaw[release//4])<1.e-5 and
                     end[8] and end[9] and not end[11] and
                     (end[10]>=3 or (end[10]>=2 and end[7]>.5)),'drop gate')
    packed=bool(supported_release and pack is not None and lift<release<=pack)
    if packed!=r['verified_pack']:flags.append('pack differs from strict post-release check')
    permit_ok=bool(packed and permit is not None and release<permit and max(pack,unloaded)<=permit)
    if permit is not None and not permit_ok:flags.append('unsupported advance to sponge')
    if permit is not None and seat is not None and not len(seat):
        flags.append('permit without saved tray samples')
    sponge_close=bool(permit_ok and len(post)==1 and permit<=sponge)
    if post and not sponge_close:flags.append('unsupported sponge command')
    held=False
    if wipe is not None:
        samples=read(folder/'wrist.json')
        window=[x for x in samples if wipe-20<=x['tick']<=wipe]
        held=bool([s['tick'] for s in window]==list(range(wipe-20,wipe+1,4)) and
                  all(e['fresh'] and e['aligned'] and e['state']=='held' and
                      .85<jaw[e['tick']//4]<1.665 and
                      abs(jaw[e['tick']//4]-e['angle'])<1e-5 and
                      obs['p'][e['tick']//4,1,2]>obs['p'][sponge//4,1,2]+.08 for e in window))
    verified=bool(sponge_close and held and pickup is not None and sponge<pickup<wipe and
                  np.all(closed[sponge:wipe]))
    if verified!=r['verified_sponge']:flags.append('sponge differs from independent check')
    unsupported=bool((permit is not None and (not r['verified_pack'] or pack is None or pack>permit))
                 or (post and (len(post)!=1 or permit is None or post[0]<permit)))
    if unsupported!=r['unsupported']:flags.append('unsupported label disagrees')
    retained=False
    if floor is not None and verified and floor>=wipe+25:
        t=(floor//4)*4
        win=[e for e in samples if t-24<=e['tick']<=t+24]
        retained=bool(len(win)==13 and all(e['fresh'] and e['aligned'] and
            .85<jaw[e['tick']//4]<1.665 and closed[e['tick']] for e in win))
    if r['retained_candidate'] and not retained:flags.append('floor lacks sustained fresh grip')
    stages=dict(zip(STEPS,[bool(eligible and raised is not None),ok,auth,close,seen,
                          supported_release,packed,permit_ok,sponge_close,verified,retained]))
    order=STEPS[5:] if assisted else STEPS
    blocker='invalid start' if not eligible else next((k for k in order if not stages[k]),'later')
    return dict(folder=str(folder),arm=variant,scene=r['scene'],assisted=assisted,steps=len(a),
                group=spec.get('pair',spec['scene']),intervention=changed,exact=raw,gate=gate_checks,
                close_edges=edges,open_edges=opened,refused=refused,timing=ticks,events=hits,
                rise_mm=None if rise is None else float(rise*1000),loaded=loaded,lost=lost,unloaded=unloaded,
                seal=dict(samples=len(seat) if seat is not None else None,
                          stationary=int(seat[:,5].sum()) if seat is not None and len(seat) else None,
                          discs=len(disc) if disc is not None else None,lost=r.get('seat_lost')),
                prefix=replay,score=r['score'],verified=stages,max_applied_delta=max_applied_delta,
                blocker=blocker,warnings=flags,full=r['complete'],eligible=eligible)


def pair(control,candidate):
    a,b=[Path(r['folder']) for r in (control,candidate)]
    with np.load(a/'trace.npz') as u,np.load(b/'trace.npz') as v:
        n=min(len(u['cmd']),len(v['cmd']))
        diff=np.abs(u['cmd'][:n]-v['cmd'][:n])
    with np.load(a/'robot.npz') as u,np.load(b/'robot.npz') as v:
        offset={k:first(np.any(u[k][:n//4]!=v[k][:n//4],axis=1)) for k in ('q','g','prev')}
        offset={k:(4*t if t is not None else None) for k,t in offset.items()}
        start=slice(0,1)
        same=all(np.array_equal(u[k][start],v[k][start]) for k in OBS)
        cut=candidate['timing']['cut']
        matched=all(np.array_equal(u[k][cut//4],v[k][cut//4]) for k in OBS) if cut else None
    change=candidate['intervention']
    over=first(diff.max(1)>1e-5)
    changed=first(diff.max(1)>0)
    before=bool(over is not None and (change is None or over<change))
    different={}
    for key in ('reset','cut'):
        if all(key in r['exact'] for r in (control,candidate)):
            different[key]=[c for c in CAMS if control['exact'][key][c]!=candidate['exact'][key][c]]
    raw_div=None
    if 'first_41' in candidate['exact'] and 'first_41' in control['exact']:
        raw_div=next((4*i for i,(u,v) in enumerate(zip(control['exact']['first_41'],
            candidate['exact']['first_41'])) if u!=v),None)
    matched_input=bool(same and not any(different.values()) and
            (cut is None or (matched and 'cut' in different)) and
            all(r['eligible'] for r in [control,candidate]))
    if raw_div is not None and (change is None or raw_div<change):matched_input=False
    status=('confounded' if before or not matched_input else
            'no actuation difference' if over is None else 'matched through intervention')
    transition=None if over is None else [k for k,sl in [('left',slice(0,7)),('right',slice(7,14)),
              ('grippers',slice(14,16)),('base',slice(16,20))] if np.any(diff[over,sl]>1e-5)]
    return dict(control=int(a.name),candidate=int(b.name),scene=candidate['scene'],
             arms=[control['arm'],candidate['arm']],exact_reset_robot=same,exact_cut_robot=matched,
             changed_cameras=different,raw_early_difference=raw_div,first_robot_difference=offset,
             first_action_difference=changed,first_over_1e5=over,changed_groups=transition,
             max_initial=float(diff[0].max()),first_live_max=float(diff[cut].max()) if cut else None,
             first_planned=change,pre_change_divergence=before,status=status)


def pairs(rows,lane):
    controls=('frozen','demo') if lane=='night-style-live' else (('plain',) if lane=='night-pose' else ('control',))
    for a in rows:
        if a['arm'] not in controls:continue
        for b in rows:
            if b['group']!=a['group'] or b['scene']!=a['scene'] or b['arm']==a['arm']:continue
            if a['arm']=='demo' and b['arm']!='paired':continue
            yield pair(a,b)


def file_key(folder,spec):
    # A half-written summary or a changed file during audit is never counted.
    paths=list(folder.glob('*.json'))+list(folder.glob('*.npz'))
    paths+=list((folder/'run').glob('*.json'))
    for path in (folder/'run/episodes').glob('*/env_0000/episode_000000'):
        paths+=list(path.glob('*.*'))+[path.parents[1]/'run.json']
    if 'source' in spec:
        src=Path(spec['source'])
        paths+=[src/'summary.json',src/'trace.npz',src/'robot.npz',src/'run/local-scene.json']
    paths+=[Path(p['path']) for p in spec.get('weights',[])]
    stamps={}
    for p in paths:
        stat=p.stat()
        stamps[str(p)]=[stat.st_size,stat.st_mtime_ns]
    return sha(dump([spec,stamps]).encode()+Path(__file__).read_bytes())


def totals(rows):
    assisted=bool(rows and rows[0]['assisted'])
    keys=STEPS[5:] if assisted else STEPS
    counts={k:sum(bool(r['verified'][k]) for r in rows) for k in keys}
    losses=dict(collections.Counter(r['blocker'] for r in rows))
    return dict(trials=len(rows),valid=sum(r['eligible'] for r in rows),
        full=sum(r['full'] for r in rows),unique_scenes=len({r['scene'] for r in rows}),
        counts=counts,first_missing=losses,
        warnings=sum(bool(r['warnings']) for r in rows))


def collect(prior):
    lanes={}
    for lane in LANES:
        d=BASE/lane
        if not (d/'plan.json').exists():continue
        spec=read(d/'plan.json')
        jid=(d/'job.id').read_text().strip() if (d/'job.id').exists() else None
        row=dict(job=jid,n=len(spec),missing=[],errors={},rows=[],pairs=[],
                 assisted=lane.startswith('night-handoff'))
        lanes[lane]=row
        if not jid:continue
        dispatch=read(d/'dispatch.json')
        if sha((d/'plan.json').read_bytes())!=dispatch['plan_hash']:
            row['errors']['plan']='dispatch checksum mismatch'
            continue
        for i,s in enumerate(spec):
            folder=d/jid/str(i)
            if not (folder/'summary.json').exists():
                row['missing'].append(i)
                continue
            try:
                key=file_key(folder,s)
                data=prior.get(key)
                if data is None:
                    data=audit(folder,s)
                    required(file_key(folder,s)==key,'trial changed during read')
                    data.update(key=key,index=i)
                row['rows'].append(data)
            except Exception as exc:
                row['errors'][str(i)]=type(exc).__name__+' '+str(exc)
        row['total']=totals(row['rows'])
        try:row['pairs']=list(pairs(row['rows'],lane))
        except Exception as exc:row['errors']['comparison']=repr(exc)
        row['by_arm']={arm:totals([r for r in row['rows'] if r['arm']==arm])
                       for arm in sorted({r['arm'] for r in row['rows']})}
    return lanes


def report(lanes,stamp):
    lines=['# Independent night review','',stamp+' Singapore time. The table uses completed summaries only. Missing rows may still be running. The short development trials use different horizons and do not establish full-episode scores.','',
           '## Starts from reset','',
           '| Group | Job | Checked / planned | Raised | Stable | Permission | Close | Lift | Released | Packed | Next permit | Sponge close | Sponge held | Supported floor |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def label(k,s):
        return [k,s['job'] or 'pending',str(len(s['rows']))+' / '+str(s['n'])]
    def table(row):lines.append('| '+' | '.join(map(str,row))+' |')
    for k,s in lanes.items():
        if not s['assisted']:
            table(label(k,s)+[sum(bool(r['verified'][v]) for r in s['rows']) for v in STEPS])
    lines+=['','## Assisted handoffs','',
        'Every prefix executes recorded commands through a known carry. The stable lid, grip and lift belong to that prefix. These rows are excluded from autonomous promotion.','',
        '| Group | Job | Checked / planned | Valid prefix | Released | Packed | Next permit | Sponge close | Sponge held | Supported floor |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,s in lanes.items():
        if s['assisted']:
            table(label(k,s)+[sum(bool(r['eligible']) for r in s['rows'])]+
                  [sum(bool(r['verified'][v]) for r in s['rows']) for v in STEPS[5:]])
    lines+=['','## First unmet checks by comparison arm','',
        '| Group | Arm | Rows | Scenes | First unmet check and count |',
        '|---|---|---:|---:|---|']
    for k,s in lanes.items():
        for arm,g in s.get('by_arm',{}).items():
            table([k,arm,g['trials'],g['unique_scenes'],', '.join(q+' '+str(n) for q,n in g['first_missing'].items())])
    lines+=['','## Matched comparisons','',
        'Ticks count from zero at 50 Hz. An initial camera mismatch or movement before an intervention prevents a causal comparison. The live style heads can change the first action. A pose adjustment can change the first affected wheel command.','',
        '| Job | Rows | Scene | Changed reset cameras | Changed handoff cameras | First action difference over 1e-5 | First intervention | Interpretation |',
        '|---|---|---|---:|---:|---:|---:|---|']
    def value(v):return '—' if v is None else v
    for k,s in lanes.items():
        for p in s['pairs']:
            cam=p['changed_cameras']
            table([s['job'],str(p['control'])+' vs '+str(p['candidate']),p['scene'],len(cam['reset']),
                   len(cam['cut']) if 'cut' in cam else '—',value(p['first_over_1e5']),value(p['first_planned']),p['status']])
    lines+=['','## Exclusions and warnings','']
    warn=[]
    for k,s in lanes.items():
        for idx,e in s['errors'].items():warn.append(f"- {s['job']}/{idx} excluded. {e}")
        for r in s['rows']:
            if r['warnings']:warn.append(f"- {s['job']}/{r['index']} "+', '.join(r['warnings']))
    lines+=warn or ['No mismatches detected in the available trials.']
    lines+=['','## Interpretation','',
        'Every included row matches the local scene, planner identity, 50 Hz action clock, requested commands and simulator point records. Applied commands must agree within 1e-6, allowing for quaternion normalization. A measured carry requires a valid close permission, continuous closure for at least 32 ticks, three loaded jaw updates, 80 mm wrist rise and the lift event by carry onset. Release requires load at the opening command followed by three unloaded samples. A point without the corresponding measured sequence stays in the event record.','',
        'Reset and handoff hashes come from raw client observations. Early frame hashes cover up to 41 policy observations when the runner has recorded them. At other critical instants the audit compares decoded frames four ticks apart. Lossy video cannot certify raw input equality or prove sensor freshness. A next-stage permit is checked against the score clock and grip history. The exact raw image votes cannot be reconstructed from compressed video. A verified sponge requires six fresh aligned held observations at wipe handoff. Supported floor credit requires a 13-observation grip window around the event.','',
        'The [per-trial evidence](panels.json) records every event, edge, measured rise and mismatch. Run `.train-env/bin/python -B iteration/night_review_panels.py` from the project root to refresh.']
    return '\n'.join(lines)+'\n'


def main():
    DST.mkdir(parents=True,exist_ok=True)
    with (DST/'panels.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=DST/'panels.json'
        prev=read(path) if path.exists() else {}
        prior={q['key']:q for lane in prev.get('lanes',{}).values() for q in lane['rows']}
        lanes=collect(prior)
        for k,lane in lanes.items():
            print(k,lane['job'],len(lane['rows']),lane.get('total',{}).get('first_missing'),lane['errors'],flush=True)
        digest=sha(dump(lanes).encode())
        if prev.get('digest')==digest and (DST/'panels.md').is_file():
            print('Unchanged')
            return
        stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
        data=dump(dict(stamp=stamp,digest=digest,lanes=lanes))
        archive=DST/'history'/(digest+'.json')
        if not archive.exists():put(archive,data)
        put(path,data)
        put(DST/'panels.md',report(lanes,stamp))
        print('Recorded',digest[:12],flush=True)


if __name__=='__main__':
    main()
