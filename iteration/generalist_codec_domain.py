"""Per-view statistics of unmodified, decoded, zero-joint reset observations."""
from pathlib import Path
import csv,json,sys,re
import av,numpy as np
from generalist_approach import records,read_first,J,CAMS
from generalist_codec_audit import save,ROOT
BASE=Path('out/recheck')
EXAMPLE=BASE/'night-generalist-trial-a/94740/1'
FLOOR=np.s_[145:191,500:622]
SKY=np.s_[12:80,80:560]
TABLE=np.s_[255:285,265:361]

def demo(ep):
    path=J.parent/'frames'/f'{ep:03}.npz'
    return {k:read_first(path,k,2) for k in CAMS}
def archive(path):
    frames={}
    with np.load(path/'robot.npz') as d:
        assert not d['q'][0].any() and not d['prev'][0].any()
    for k in CAMS:
        mp4,=(path/'run'/'episodes').rglob(k+'.mp4')
        images=[]
        with av.open(str(mp4)) as f:
            st=f.streams.video[0];st.thread_count=1
            for t,frame in enumerate(f.decode(video=0)):
                if t in (0,12):
                    assert abs(float(frame.pts*st.time_base)*50.-t)<.1
                    images.append(frame.to_ndarray(format='rgb24'))
                if t==12:break
        assert len(images)==2
        frames[k]=np.stack(images)
    return frames
def capture(key,x):
    assert x[CAMS[0]].shape==(2,480,640,3) and all(x[k].shape==(2,224,224,3) for k in CAMS[1:])
    h=x[CAMS[0]][0]
    out=dict(key=key,cameras={})
    for name in CAMS:
        f=x[name][0]
        out['cameras'][name]=dict(rgb=f.mean((0,1)),sd=f.std((0,1)),intensity=float(f.mean()))
    for label,slice_ in [('floor',FLOOR),('sky',SKY),('table',TABLE)]:
        region=h[slice_]
        out[label]=dict(median=np.median(region,axis=(0,1)),mean=region.mean((0,1)),intensity=float(np.median(region.mean(2))),
                        later=float(np.median(x[CAMS[0]][1][slice_].mean(2))))
    return out

def calibrate(paths):
    assert next(r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['episode']=='1')['split']=='train'
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    with h5py.File('pilot/original1/galbot_success.hdf5','r') as f:
        h5=json.loads(f['data'].attrs['env_args'])
    checks=[]
    for path in paths:
        config=json.loads((path/'run/local-scene.json').read_text())
        assert config['enable_full_local_scene'] and config['layout'].endswith('/Scene/scene04_1.usd')
        log=(path/'run/server.log').read_text()
        for key,v in h5['camera_cfg'].items():
            c=v['camera_cfg'];name=c['prim_path'].split('/')[-1]
            ix=log.index(name+',') if name+',' in log else log.index(name)
            row=log[ix:ix+1550]
            table={'update_period':c['update_period'],'pos':tuple(c['offset']['pos']),'rot':tuple(c['offset']['rot']),
               'width':c['width'],'height':c['height']}
            table.update({k:c['spawn'][k] for k in ('focal_length','horizontal_aperture','vertical_aperture','horizontal_aperture_offset','vertical_aperture_offset')})
            for label,value in table.items():
                assert label+'='+str(value) in row,(str(path),name,label,value)
        checks.append(str(path))
    return dict(representative_hdf5='pilot/original1/galbot_success.hdf5',h5_full_scene=h5['enable_full_local_scene'],
                h5_scene=h5['scene_name'],live_full_scene=True,compared_runs=len(checks),calibration_mismatch=0)
def main():
    items=[];frames=[]
    def add(key,x,group):
        row=capture(key,x)
        row['group']=group
        items.append(row)
        frames.append({k:x[k][0].copy() for k in CAMS})
    for split in ['train','dev']:
        for i in records(split):add(i,demo(i),split)
    paths=[];hashes=[]
    for p in sorted(BASE.glob('night-generalist-*/[0-9]*/[0-9]*/robot.npz')):
        path=p.parent
        if not (path/'summary.json').exists():continue
        info=json.loads((path/'summary.json').read_text())
        if info.get('scene') not in (6361,5523):continue
        if not (path/'run'/'episodes').is_dir():continue
        z=np.load(path/'trace.npz')
        if 'frames' not in z:continue
        hashes.append(tuple(z['frames'][0].tolist()))
        paths.append(path)
        add(str(path),archive(path),str(info['scene']))
    assert EXAMPLE in paths
    calib=calibrate(paths)
    values=np.sort([v['floor']['intensity'] for v in items if v['group']=='train'])
    gap=int(np.argmax(np.diff(values)))
    boundary=values[gap:gap+2].mean()
    for v in items:v['bright']=v['floor']['intensity']>boundary
    summary={}
    for group in ('train','dev','6361','5523'):
        rows=[v for v in items if v['group']==group]
        def stats(a):return np.quantile(np.array(a),[0,.5,1],axis=0)
        summary[group]=dict(n=len(rows),bright=sum(r['bright'] for r in rows),dark=sum(not r['bright'] for r in rows),
            switched=sum(r['bright']!=(r['floor']['later']>boundary) for r in rows),
            floor=stats([r['floor']['intensity'] for r in rows]),sky=stats([r['sky']['intensity'] for r in rows]),
            table=stats([r['table']['intensity'] for r in rows]),
            rgb={k:stats([r['cameras'][k]['rgb'] for r in rows]) for k in CAMS},
            intensity={k:stats([r['cameras'][k]['intensity'] for r in rows]) for k in CAMS})
        print(group,{k:v for k,v in summary[group].items() if k!='rgb'},flush=True)
    compare={}
    for key in [541,67,str(EXAMPLE),str(EXAMPLE.parent/'2')]:
        idx=next(i for i,r in enumerate(items) if r['key']==key)
        frame=frames[idx]
        vals={}
        for cam in CAMS:
            f=frame[cam].astype('f')
            scores=[]
            for j,r in enumerate(items):
                if r['group']!='train' or j==idx:continue
                diff=float(np.abs(f-frames[j][cam]).mean())
                scores.append((diff,r['key'],j))
            first=min(scores)
            near=frames[first[2]][cam]
            # Compare corresponding channel distances, never alter the recorded frames.
            dist=np.array([[np.abs(f[:,:,k]-near[:,:,m]).mean() for m in range(3)] for k in range(3)])
            vals[cam]=dict(nearest=first[1],mae=first[0],channel_distance=dist)
            if cam!=CAMS[0]:
                other=CAMS[2] if cam==CAMS[1] else CAMS[1]
                vals[cam]['best_other_camera_mae']=min(float(np.abs(f-frames[j][other]).mean()) for j in range(131))
        compare[str(key)]=vals
        print('NN',key,[(k,x['nearest'],round(x['mae'],2)) for k,x in vals.items()],flush=True)
    save('domain.json',dict(groups=summary,records=items,comparisons=compare,calibration=calib,
            floor_split=float(boundary),largest_gap=values[gap:gap+2],unique_live_hashes=len(set(hashes)),live_count=len(hashes),
            note='Unmodified first decoded RGB frame. Compressed live recorder frames are a proxy for policy RGB. Floor median uses rows [145,191) and columns [500,622), segregated by the largest intensity gap among 131 train resets.'))
if __name__=='__main__':main()
