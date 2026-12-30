"""Read-only evidence checks on historical template sources and new shifted wiping starts."""
from pathlib import Path
import hashlib,json
import numpy as np

BASE=Path('out/recheck')
DST=BASE/'night-review'
H=Path('out/approach-study/confirm')


def read(p):
    return json.loads(p.read_text())


def save(name,info):
    DST.mkdir(exist_ok=True,parents=True)
    file=DST/name
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    tmp.replace(file)


def banks():
    out={}
    for which,names in [('original',['lidonly','lidmean','lidhold']),
                        ('additional',['guardedC%02d'%k for k in range(5,9)])]:
        sources=[]
        frames=[]
        for stage in names:
            for f in sorted((H/stage).glob('*/summary.json')):
                meta=read(f)
                t=meta['scores'].get('1b_lid_stable_open')
                if t is None:continue
                if which=='original':
                    data=np.load(f.parent/'head-features-v1.npy')[round(t*12.5)+1::3]
                else:
                    start=int(np.ceil(t*12.5))
                    end=meta['permit']//4 if meta['permit'] is not None else start+90
                    path=Path('out/finish/lid')/(stage+'-'+f.parent.name+'.npy')
                    data=np.load(path)[start:min(start+90,end):6]
                if not len(data):continue
                seed=read(next((f.parent/'run/episodes').glob('*/run.json')))['environment_config']['seed']
                assert seed==meta.get('scene_seed',seed)
                frames.extend(data)
                sources.append(dict(folder=str(f.parent),scene=seed,count=len(data)))
        target=(np.load(H/'lid-evidence-v1.npz')['prototypes'] if which=='original'
                else np.load('out/finish/lid/prototypes.npy'))
        assert np.array_equal(target,np.stack(frames))
        out[which]=dict(source=sources,scenes=sorted({x['scene'] for x in sources}),
                        templates=len(frames),sha256=hashlib.sha256(target.tobytes()).hexdigest())
    rows=read(BASE/'night-lid-data/panel.json')
    assert len({r['folder'] for r in rows})==len(rows)
    seeds=set(out['original']['scenes']+out['additional']['scenes'])
    paths={r['folder'] for item in out.values() for r in item['source']}
    split={}
    for i,r in enumerate(rows):
        assert split.setdefault(r['scene'],r['split'])==r['split']
    quality={}
    for name in sorted(set(split.values())):
        examples=[r for r in rows if r['split']==name]
        quality[name]=dict(n=len(examples),seeds=len({r['scene'] for r in examples}),
            same_seed=sum(r['scene'] in seeds for r in examples),
            exact=[r['folder'] for r in examples if r['folder'] in paths],
            no_stable_sample=[r['folder'] for r in examples if r['stable'] is not None and
                             r['stable']*50>r['frames']-4],
            filtered=[i for i,r in enumerate(rows) if r['split']==name and r['scene'] not in seeds])
    out.update(exclude_for_old_bank=sorted(seeds),panel=quality)
    print({k:v['scenes'] for k,v in out.items() if 'scenes' in v})
    save('bank-sources.json',out)


def shift(d):
    from scipy.spatial.transform import Rotation
    from phase_advance import aligned,green
    import cv2,av
    cv2.setNumThreads(1)
    s=read(d/'summary.json')
    cut=s['cut']
    source=Path(s['source'])
    assert s['assisted'] and read(source/'summary.json')['scene']==s['scene']
    cmd=np.load(d/'trace.npz')['cmd']
    assert np.array_equal(np.load(source/'trace.npz')['cmd'][:cut],cmd[:cut])
    assert hashlib.sha256(cmd[:cut].tobytes()).hexdigest()==s['prefix_sha256']
    assert (cmd[s['next_grip']:,15]<0).all()
    log=next(d.rglob('events.jsonl'))
    events=[json.loads(x) for x in log.open()]
    actions=[e for e in events if e['type']=='action']
    points={e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    assert points==s['scores']
    for k in ['values','applied_values']:
        assert np.allclose(np.array([e[k] for e in actions]),cmd,rtol=0,atol=1e-6)
    score=read(log.parent/'score.json')
    assert {k for k,v in score['points'].items() if v}==set(points)
    assert s['next_grip']<points['4a_sponge_picked_up']*50<cut
    with np.load(d/'robot.npz') as z:
        p,r,g=[z[k] for k in ('p','r','g')]
    with np.load(source/'robot.npz') as z:
        shift=float(np.linalg.norm(p[cut//4,1]-z['p'][cut//4,1]))
    tip=p[:,1]-.21*Rotation.from_quat(r[:,1]).as_matrix()[:,:,0]
    screen=np.load('out/finish/sponge-motion.npz')['screen']
    evidence={x['tick']:x for x in read(d/'wrist-evidence.json')}
    support={}
    prev=None
    with av.open(str(log.parent/'right_hand_camera_rgb.mp4')) as v:
        stream=v.streams.video[0]
        stream.thread_count=1
        v.seek(round((cut-28)/50/stream.time_base),stream=stream,backward=True)
        for f in v.decode(video=0):
            t=round(f.pts*stream.time_base*50)
            if t<cut-28 or t%4 or t>=len(cmd):continue
            img=f.to_ndarray(format='rgb24')
            fresh=prev is not None and not np.array_equal(prev,img)
            prev=img
            assert abs(evidence[t]['angle']-g[t//4,1])<1.e-5
            support[t]=bool(fresh and aligned(green(img),screen) and .85<g[t//4,1]<1.665 and
                            evidence[t]['fresh'] and evidence[t]['aligned'])
    assert len(support)==7+len(cmd[cut:])//4
    valid=all(support[t] for t in range(cut-20,cut+1,4)) and shift<.0005
    intervals={}
    for name,t in points.items():
        if t*50<=cut:continue
        center=round(50*t)//4*4
        win=range(center-24,center+25,4)
        samples=sum(support.get(t,False) for t in win)
        intervals[name]=dict(time=t,support=samples,low_jaw=float(min(g[t//4,1] for t in win)),
                             high_jaw=float(max(g[t//4,1] for t in win)))
    result=dict(source=str(source),trial=str(d),cut=cut,match_mm=shift*1000,eligible=valid,
                prefix_points=sum(t*50<=cut for t in points.values()),post=intervals,
                retained=sum(support[t] for t in range(cut,len(cmd),4)),total=len(cmd[cut:])//4)
    if s.get('cleared_at') is not None and s.get('lift') is not None:
        a,b=s['lift'],s['cleared_at']
        rise=1000*float(tip[b//4,2]-tip[a//4,2])
        result.update(rise_mm=rise,withdrawn_before_wall=bool(b<(s.get('wall_start') or len(cmd))
                and rise>=70 and all(support.get(t,False) for t in range(a,b+24,4))),
                clear_tick=b,wall_start=s.get('wall_start'))
    return result


if __name__=='__main__':
    banks()
    for f in sorted((BASE/'night-shift/94411').glob('*/summary.json')):
        record=shift(f.parent)
        print(record,flush=True)
        save('shift-94411-'+f.parent.name+'.json',record)
