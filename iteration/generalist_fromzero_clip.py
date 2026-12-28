"""Frame-count synchronized expert vs autonomous first-person comparison."""
from pathlib import Path
import json,subprocess,re,sys
from generalist_report import O,read
from generalist_clip import read_probe
def compare(b,ep=541,seconds=32):
    model=read(b/'summary.json')
    import numpy as np,hashlib
    assert model['study']=='reset-parity' and model['episode']==ep and model['policy_decoding_error']<1.e-5
    assert not model['expert_steps_issued'] and model['initial_state_only'] and not model['official']
    assert max(read(b/'readback.json')['max_abs_error'].values())<2.e-4
    meta=read(Path('out/galbot-live/validated')/f'{ep:03}.json')
    assert meta['split'] in ('train','dev') and meta['fps']==30
    ref,=(Path(meta['path'])/'videos/observation.images.first_person_camera_rgb').rglob('*.mp4')
    test=b/'rgb.npz'
    with test.open('rb') as u:assert hashlib.file_digest(u,'sha256').hexdigest()==model['hashes'][test.name]
    n=min(int(seconds)*50,meta['frames'],model['steps']);n-=n%4
    with np.load(test,allow_pickle=False) as u:
        rgb=u['first_person_camera_rgb'][:n//4]
        assert rgb.shape==(n//4,480,640,3) and rgb.dtype==np.uint8
        assert np.array_equal(u['ticks'][:n//4],np.arange(0,n,4))
    files=[ref,test];streams=[read_probe(ref)]
    assert int(streams[0]['nb_frames'])==meta['frames'] and streams[0]['avg_frame_rate']=='30/1'
    name=f'GalBot-exact-start-{ep}-{b.parent.name}-{b.name}'
    out=O/(name+'.mp4');temp=out.with_suffix('.partial.mp4')
    cmd=['ffmpeg','-loglevel','error','-y','-threads','2','-i',str(ref),'-f','rawvideo','-pix_fmt','rgb24','-s','640x480','-r','25','-i','pipe:0']
    filt=f"[0:v]trim=end_frame={n},select='not(mod(n,4))',settb=1/25,setpts=N,setsar=1[a];[1:v]format=yuv420p,settb=1/25,setpts=N,setsar=1[b];"
    filt+='[a][b]hstack=inputs=2:shortest=1,pad=1304:616:12:83:color=0x101c2b,'
    lab='drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:'
    variant=model['name'].split('-',2)[2]
    assert re.fullmatch('[a-zA-Z0-9-]+',variant)
    label={'dev':'held-out','train':'training'}[meta['split']]
    texts=[(18,12,23,'white',f'Same initial robot and objects   /   {n/50:g} s at 2× speed   /   {label} example {ep}'),
           (18,49,20,'0x92dfd0','Expert demonstration'),
           (658,49,20,'0x92dfd0',f'GR00T   ·   {variant}'),
           (18,578,18,'0xd8e6ed','Synchronized by control step   ·   rendering can differ'),
           (658,578,18,'0xd8e6ed','Model only after reset   ·   diagnostic, no official points')]
    for x,y,size,color,text in texts:filt+=lab+f"text='{text}':x={x}:y={y}:fontsize={size}:fontcolor={color},"
    filt=filt[:-1]+'[v]'
    cmd+=['-filter_complex_threads','1','-filter_complex',filt,'-map','[v]','-an','-r','25','-frames:v',str(n//4),'-threads','3','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-preset','veryfast','-movflags','+faststart',str(temp)]
    subprocess.run(cmd,input=rgb.tobytes(),check=True,timeout=180)
    video=read_probe(temp)
    assert int(video['nb_frames'])==n//4 and abs(float(video['duration'])-n/100)<.05
    temp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(dict(sources=list(map(str,files)),source_streams=streams,
        reference_split=meta['split'],experiment=str(b),model_summary=model,video=video,source_frames=n,
        timing='One row per input frame, sampled every fourth frame, played at 25 fps. Initial physical state matched. Rendering and contact caches can differ.'),indent=2))
    print(out,flush=True)
if __name__=='__main__':compare(Path(sys.argv[1]),*map(int,sys.argv[2:]))
