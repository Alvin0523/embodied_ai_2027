"""Frame-count synchronized expert vs autonomous first-person comparison."""
from pathlib import Path
import json,subprocess,re,sys
from generalist_report import O,read
from generalist_clip import read_probe
def compare(b,ep=541,seconds=32):
    model=read(b/'summary.json')
    assert model['controller']=='model-only' and not model['assisted']
    assert model['max_command_difference']<1.e-5 and model['rate']==50
    meta=read(Path('out/galbot-live/validated')/f'{ep:03}.json')
    assert meta['split']=='dev' and meta['fps']==30
    ref,=(Path(meta['path'])/'videos/observation.images.first_person_camera_rgb').rglob('*.mp4')
    test,=b.rglob('first_person_camera_rgb.mp4')
    n=min(int(seconds)*50,meta['frames'],model['steps'])
    n-=n%4
    assert n>0
    files=[ref,test]
    streams=[read_probe(p)for p in files]
    assert [p['avg_frame_rate']for p in streams]==['30/1','50/1']
    assert all((o['width'],o['height'])==(640,480) for o in streams)
    assert int(streams[0]['nb_frames'])==meta['frames']
    key='-'.join(b.parts[-3:] if (b.parent/'scene-0.log').exists() else b.parts[-2:])
    name=f'GalBot-demo-{ep}-vs-{key}-{n}'
    out=O/(name+'.mp4')
    temp=out.with_suffix('.partial.mp4')
    cmd=['ffmpeg','-loglevel','error','-y','-nostdin']
    for p in files:cmd+=['-threads','2','-i',str(p)]
    # Each camera frame corresponds to one 50 Hz control row. The stored
    # demonstration MP4 declares 30 fps. Align the frames by ordinal instead.
    filt=''.join(f"[{i}:v]trim=end_frame={n},select='not(mod(n,4))',settb=1/25,setpts=N,setsar=1[{key}];" for i,key in enumerate('ab'))
    filt+='[a][b]hstack=inputs=2:shortest=1,pad=1304:616:12:83:color=0x101c2b,'
    lab='drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:'
    variant=model['variant']
    assert re.fullmatch('[a-zA-Z0-9-]+',variant)
    texts=[(18,12,23,'white',f'First {n/50:g} seconds   /   2× playback   /   different scene layouts'),
           (18,49,20,'0x92dfd0',f'Expert recording   ·   held-out example {ep}'),
           (658,49,20,'0x92dfd0',f'GR00T   ·   {variant}   ·   start {model["scene"]}'),
           (18,578,18,'0xd8e6ed','Dataset   /   50 control rows per simulated second'),
           (658,578,18,'0xd8e6ed',f'Model only   /   {model["score"]} of 13 points in {model["steps"]/50:g} s preview')]
    for x,y,size,color,text in texts:filt+=lab+f"text='{text}':x={x}:y={y}:fontsize={size}:fontcolor={color},"
    filt=filt[:-1]+'[v]'
    cmd+=['-filter_complex_threads','1','-filter_complex',filt,'-map','[v]','-an','-r','25','-frames:v',str(n//4),'-threads','3','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-preset','veryfast','-movflags','+faststart',str(temp)]
    subprocess.run(cmd,check=True,timeout=180)
    video=read_probe(temp)
    assert int(video['nb_frames'])==n//4 and abs(float(video['duration'])-n/100)<.05
    temp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(dict(sources=list(map(str,files)),source_streams=streams,
        reference_split=meta['split'],experiment=str(b),model_summary=model,video=video,source_frames=n,
        timing='One row per input frame, sampled every fourth frame, played at 25 fps. Different scene layouts.'),indent=2))
    print(out,flush=True)
if __name__=='__main__':compare(Path(sys.argv[1]),*map(int,sys.argv[2:]))
