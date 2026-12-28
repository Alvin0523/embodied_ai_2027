"""Clock and image identity tests for the original and cached three-camera data."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import zipfile
import av
import numpy as np

from generalist_demo_clock import episodes,OUT

CAMS=('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb')


def samples(path,key,indices):
    # np.savez stores uncompressed NPY members. Seek to the chosen RGB row
    # in the member, avoiding a full multi-hundred-megabyte file read.
    with zipfile.ZipFile(path) as z:
        member=z.getinfo(key+'.npy')
        assert member.compress_type==zipfile.ZIP_STORED
    with path.open('rb') as stream:
        stream.seek(member.header_offset)
        header=stream.read(30)
        assert header[:4]==b'PK\x03\x04'
        name,extra=struct.unpack_from('<HH',header,26)
        stream.seek(name+extra,1)
        assert np.lib.format.read_magic(stream)==(1,0)
        shape,order,dtype=np.lib.format.read_array_header_1_0(stream)
        offset=stream.tell()
        assert len(shape)==4 and shape[-1]==3 and not order and dtype==np.uint8
        count=int(np.prod(shape[1:]))
        out=[]
        for index in indices:
            stream.seek(offset+int(index)*count)
            out.append(np.frombuffer(stream.read(count),dtype).reshape(shape[1:]))
    return out


def inspect(job):
    r,check=job
    ep=int(r['episode'])
    cache=Path('out/joint-pilot/frames')/f'{ep:03d}.npz'
    n=0
    probed=[]
    if check:
        with np.load(cache) as z:
            ix=z['ix']
        selected=np.array([0,len(ix)//2,len(ix)-1])
    for key in CAMS:
        path=Path(r['path'])/'videos'/('observation.images.'+key)/'chunk-000'/'file-000.mp4'
        with av.open(str(path)) as v:
            s=v.streams.video[0]
            assert s.frames==int(r['frames']) and s.average_rate==30 and s.start_time==0,(ep,key,s.frames,r['frames'])
            assert abs(float(s.time_base*s.duration)*30-s.frames)<.001
            assert (s.width,s.height)==((640,480) if key==CAMS[0] else (224,224))
            n+=1
            if check:
                s.thread_count=1
                rgb=samples(cache,key,selected)
                for t,expected in zip(ix[selected],rgb):
                    t=int(t)
                    v.seek(int(t/(30*s.time_base)),stream=s,backward=True)
                    for frame in v.decode(video=0):
                        pos=frame.pts*s.time_base*30
                        if pos<t:continue
                        assert pos==t and np.array_equal(frame.to_ndarray(format='rgb24'),expected),(ep,key,t,pos)
                        probed.append([key,t])
                        break
                    else:
                        raise ValueError((ep,key,t))
    return dict(ep=ep,streams=n,probed=probed)


def main():
    rows=episodes()
    selected=set(np.linspace(0,len(rows)-1,24).round().astype(int))
    work=[(r,i in selected or int(r['episode'])==349) for i,r in enumerate(rows)]
    results=[]
    with ThreadPoolExecutor(4) as workers:
        for i,result in enumerate(workers.map(inspect,work)):
            results.append(result)
            if i%100==99:
                print('Checked media',i+1,flush=True)
    summary=dict(episodes=len(results),streams=sum(r['streams'] for r in results),frames_per_camera=sum(r['frames'] for r in rows),
           probed_episodes=sum(bool(r['probed']) for r in results),exact_cached_images=sum(len(r['probed']) for r in results))
    print(summary,flush=True)
    (OUT/'media-clock.json').write_text(json.dumps(dict(summary=summary,sampled=[r for r in results if r['probed']],
        scope='All training stream headers and frame counts. Exact source PTS and cached RGB equality at the first, middle and last cached rows in a deterministic sample of episodes for each camera. No conclusion about latent capture-to-state subframe delay.'),indent=2))


if __name__=='__main__':
    main()
