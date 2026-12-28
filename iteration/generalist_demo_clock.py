"""Training-only timing and cache audit using measured right-jaw releases.

Live references are pre-existing development traces with an independently
recorded simulation time step. No policy is run and no actions are generated.
A reclose is evidence of a command pattern, not ground-truth failure.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pyarrow.parquet as pq
import torch

OUT=Path('out/recheck/generalist-demo')
ROOT=Path('out/recheck')
META=Path('out/galbot-live/validated')
FEATURES=Path('out/joint-pilot/features')


def read(f):
    return json.loads(f.read_text())


def quant(x):
    return np.round(np.percentile(x,[10,50,90]),7).tolist() if len(x) else []


def episodes():
    rows=[r for p in sorted(META.glob('???.json')) if (r:=read(p))['split']=='train']
    assert len(rows)==802
    return rows


def command_edges(a):
    return np.flatnonzero(np.diff(np.r_[False,a[:,15]<0,False])).reshape(-1,2)


def releases(a,g,stride):
    # A known close followed by an open pulse with no new close for 12
    # control rows. Require a steady measured jaw before reversal. Do not
    # select on the measured post-command speed.
    result=[]
    for s,e in command_edges(a):
        if e-s<16 or e+12>=len(a) or e%stride or (a[e:e+12,15]<0).any():
            continue
        samples=g[np.arange(e-4,e+9,stride)//stride]
        q=samples[4//stride]
        if q<.96 or abs(float(samples[0]-q))>.05:
            continue
        response=(q-samples[8//stride])/4
        start=None
        if stride==1:
            idx=np.flatnonzero(q-samples[4:]>.03)
            if len(idx): start=int(idx[0])
        result.append(dict(tick=int(e),jaw=float(q),per_step=float(response),onset=start))
    return result


def calibration():
    paths=[ROOT/'night-wipe/94267/1',ROOT/'night-wipe/94267/4']
    for base in ['evening/grasp/93707','evening/pickup/93685','evening/install/93712',
                 'evening/compare/93879','evening/extended/94294']:
        paths.extend(sorted((ROOT/base).glob('[0-9]*'))[:20])
    found={}
    for d in paths:
        if not (d/'robot.npz').is_file() or not (d/'trace.npz').is_file():continue
        manifests=list((d/'run').glob('episodes/*/env_0000/episode_000000/manifest.json'))
        if len(manifests)!=1:continue
        manifest=read(manifests[0])
        assert abs(manifest['step_seconds']-.02)<1.e-7
        with np.load(d/'robot.npz') as z:
            if 'q' not in z or 'stride' not in z:continue
            q=z['q']
            stride=int(z['stride'])
        with np.load(d/'trace.npz') as z:
            if 'cmd' not in z:continue
            a=z['cmd']
        if len(a)!=len(q)*stride or stride not in (1,2,4): continue
        assert manifest['recorded_steps']==len(a)
        for r in releases(a,q[:,69],stride):
            t=r['tick']
            key=hashlib.sha256(a[:t+1].tobytes()).hexdigest()
            found.setdefault(key,dict(source=str(d),**r))
        if len(found)>=16:break
    assert len(found)>=2
    return list(found.values())


def windows(a,ix,ep):
    # Include every train episode, also the 31 without an old finish label.
    pairs=command_edges(a)
    first=next(((s,e) for s,e in pairs if e-s>=30),None)
    release=first[1] if first is not None else len(a)
    after=np.array([k for k in pairs.flatten() if release<k<len(a)],int)
    ref=Path('out/finish/cache')/f'{ep:03}.npz'
    v=None
    if ref.exists():
        with np.load(ref) as z:
            assert not bool(z['dev']) and int(z['r'])==release
            v=int(z['v'])
    # Right jaw brief close <=60 rows, followed by an opening and another
    # close within 150 rows. Late version restricts to after first placement.
    retry=[]
    masks={k:np.zeros(len(ix),bool) for k in ('retry','retry_edges','after_wipe','late_edges','all_recent')}
    def crossing(k):
        return (ix<k)&(ix+15>=k)
    for k in after:
        masks['late_edges']|=crossing(k)
        masks['all_recent']|=(ix>=k-12)&(ix<=k+12)
    for (s,e),(n,_) in zip(pairs,pairs[1:]):
        if s<=release or not (0<e-s<=60 and 0<n-e<=150):
            continue
        seen=[int(crossing(k).sum()) for k in (s,e,n)]
        masks['retry']|=(ix>=s-12)&(ix<=n+12)
        masks['retry_edges']|=crossing(s)|crossing(e)|crossing(n)
        late=bool(v is not None and s>=v)
        if late:
            masks['after_wipe']|=crossing(s)|crossing(e)|crossing(n)
        retry.append(dict(start=int(s),open=int(e),retry=int(n),edge_windows=seen,after_wipe_label=late))
    return dict(windows=len(ix),right_late_events=len(after),
                covered_right_late_events=sum(bool(crossing(k).any()) for k in after),
                post_release_start_windows=int((ix>release).sum()),
                post_wipe_start_windows=int((ix>=v).sum()) if v is not None else 0,
                has_wipe_proxy=v is not None,
                **{k+'_windows':int(q.sum()) for k,q in masks.items()},retries=retry)


def inspect(r):
    ep=int(r['episode'])
    file=next((Path(r['path'])/'data').rglob('*.parquet'))
    data=pq.read_table(file,columns=['observation.state','action','frame_index','timestamp'],use_threads=False)
    state=data['observation.state'].combine_chunks().values.to_numpy().reshape(-1,77)
    a=data['action'].combine_chunks().values.to_numpy().reshape(-1,20)
    assert len(a)==len(state)==r['frames'] and r['fps']==30
    idx=data['frame_index'].to_numpy()
    assert np.array_equal(idx,np.arange(len(a)))
    err=float(np.abs(data['timestamp'].to_numpy().astype(float)*30-idx).max())
    item=torch.load(FEATURES/f'{ep:03d}.pt',weights_only=True,map_location='cpu',mmap=True)
    ix=item['ix'].numpy()
    assert np.array_equal(state[ix],item['raw'].numpy())
    assert np.array_equal(a[ix[:,None]+np.arange(16)],item['y'].numpy())
    assert np.array_equal(a[np.maximum(ix-1,0)],item['prev'].numpy())
    assert ix[0]==0 and np.min(np.diff(ix))>0
    rows=releases(a,state[:,69],1)
    return dict(episode=ep,frames=len(a),media_frame_error=err,release_events=rows,**windows(a,ix,ep))


def main():
    torch.set_num_threads(1)
    rows=episodes()
    control=calibration()
    actual=np.array([r['per_step'] for r in control])
    speed=float(np.median(actual)*50)
    print('Calibration',len(control),quant(actual),speed,flush=True)
    records=[]
    for j,r in enumerate(rows):
        records.append(inspect(r))
        if j%100==99:print('Train records',j+1,flush=True)
    releases=[r for x in records for r in x['release_events']]
    rates=np.array([np.median([r['per_step'] for r in x['release_events']]) for x in records if x['release_events']])
    onset=[r['onset'] for r in releases if r['onset'] is not None]
    rng=np.random.default_rng(349)
    estimates=np.median(rng.choice(actual,(2000,len(actual))),axis=1)*50/np.median(rng.choice(rates,(2000,len(rates))),axis=1)
    keys=[k for k in records[0] if k.endswith('windows') or k.endswith('late_events')]
    coverage={k:sum(x[k] for x in records) for k in keys}
    count=[r for x in records for r in x['retries']]
    coverage.update(retry_events=len(count),retry_episodes=sum(bool(x['retries']) for x in records),
        retries_with_all_edges=sum(all(x['edge_windows']) for x in count),
        after_wipe_retry_episodes=sum(bool(x['after_wipe_windows']) for x in records),
        after_wipe_retry_events=sum(x['after_wipe_label'] for x in count),
        episodes_with_late_transition_windows=sum(bool(x['late_edges_windows']) for x in records),
        episodes_with_post_wipe_windows=sum(bool(x['post_wipe_start_windows']) for x in records))
    summary=dict(train_episodes=len(records),rows=sum(r['frames'] for r in records),
        worst_parquet_clock_error_frames=max(r['media_frame_error'] for r in records),
        calibrated_releases=len(control),live_per_tick_rad_p10_p50_p90=quant(actual),
        train_releases=len(releases),contributing_episodes=len(rates),per_episode_rad_p10_p50_p90=quant(rates),
        measured_release_onset_rows_p10_p50_p90=quant(onset),first_row_response=sum(t==1 for t in onset),
        effective_rate_hz=float(speed/np.median(rates)),bootstrap_interval=np.percentile(estimates,[2.5,97.5]).tolist(),
        closer_to_50_than_30=int((np.abs(rates-speed/50)<np.abs(rates-speed/30)).sum()),
        expected_rad_per_row_at_30=speed/30,expected_rad_per_row_at_50=speed/50,
        coverage=coverage)
    print(json.dumps(summary),flush=True)
    result=dict(summary=summary,notes=[
        'Control step duration comes from each 50 Hz run manifest. Compare right-jaw angular movement during the first four open rows from a loaded steady close. Each train episode contributes one median. Bootstrap resamples observations and calibration events, conditional on identical jaw dynamics.',
        'Parquet time refers to encoded 30 fps media. No resampling is needed between action rows and matching camera indices. Camera PTS and video count checks are separate.',
        'Late = after release of the first right closure of duration at least 30 rows. A retry is a subsequent close lasting 1–60 rows, release and reclose within 150 rows. The optional post-wipe label is the end of the earlier sustained grip heuristic. None establishes success or failure.',
        'An edge window spans the command transition inside its 16 target frames. A nearby window starts within 12 frames either side of a retry interval. Overlapping windows are counted once per category.',
        'The stored previous command uses the current action on row zero. Any decoder must use the real reset prior on that row. The legacy feedback adapter zeroes its reset delta.'],
        references=control,records=records)
    (OUT/'physical-clock.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
