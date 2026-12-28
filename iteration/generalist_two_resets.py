"""Frame-aligned, independent GR00T scene comparison at 2x playback."""
from pathlib import Path
import json,subprocess,re,sys
from generalist_report import O,read
from generalist_clip import read_probe
def compare(b,seconds=24):
    folders=[b/'0',b/'1']
    models=[read(q/'summary.json') for q in folders]
    assert len(set(m['variant']for m in models))==1
    assert len(set(m['scene']for m in models))==2
    files=[]
    for q,m in zip(folders,models):
        assert m['controller']=='model-only' and not m['assisted']
        assert m['max_command_difference']<1.e-5 and m['rate']==50
        test,=q.rglob('first_person_camera_rgb.mp4')
        files.append(test)
    n=min([int(seconds)*50]+[m['steps']for m in models])
    n-=n%4
    assert n>0
    streams=[read_probe(p)for p in files]
    for p,t in zip(files,streams):
        if 'nb_frames' not in t:
            t['nb_frames']=int(subprocess.check_output(['ffprobe','-loglevel','error','-threads','1','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(p)],timeout=90))
    print('Source frame counts',[s['nb_frames']for s in streams],flush=True)
    n=min([n]+[int(s['nb_frames'])for s in streams])
    n-=n%4
    assert n>0
    assert all(t['avg_frame_rate']=='50/1' and (t['width'],t['height'])==(640,480) and int(t['nb_frames'])>=n for t in streams)
    name=f'GalBot-two-starts-{b.parent.name}-{b.name}-{n}'
    out=O/(name+'.mp4')
    temp=out.with_suffix('.partial.mp4')
    cmd=['ffmpeg','-loglevel','error','-y','-nostdin']
    for p in files:cmd+=['-threads','2','-i',str(p)]
    filt=''.join(f"[{i}:v]trim=end_frame={n},select='not(mod(n,4))',settb=1/25,setpts=N,setsar=1[{key}];" for i,key in enumerate('ab'))
    filt+='[a][b]hstack=inputs=2:shortest=1,pad=1304:616:12:83:color=0x101c2b,'
    lab='drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:'
    variant=models[0]['variant']
    assert re.fullmatch('[a-zA-Z0-9-]+',variant)
    texts=[(18,12,22,'white',f'GR00T  /  {variant}     ·     two resets     /     {n/50:g} s each at 2× speed')]
    for i,m in enumerate(models):
        at=m['events'].get('1b_lid_stable_open')
        desc='Stable lid at '+str(at)+' s' if at is not None and at<n/50 else 'No stable opening in clip'
        texts.append((18+640*i,48,21,'0x92dfd0',f'Start {m["scene"]}     /     {desc}'))
        texts.append((18+640*i,577,18,'0xd8e6ed',f'Model only    /    {m["score"]} of 13 points in {m["steps"]/50:g} s preview'))
    for x,y,size,color,text in texts:filt+=lab+f"text='{text}':x={x}:y={y}:fontsize={size}:fontcolor={color},"
    filt=filt[:-1]+'[v]'
    cmd+=['-filter_complex_threads','1','-filter_complex',filt,'-map','[v]','-an','-r','25','-frames:v',str(n//4),'-threads','3','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-preset','veryfast','-movflags','+faststart',str(temp)]
    subprocess.run(cmd,check=True,timeout=180)
    video=read_probe(temp)
    assert int(video['nb_frames'])==n//4 and abs(float(video['duration'])-n/100)<.05
    temp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(dict(sources=list(map(str,files)),source_streams=streams,
        experiment=str(b),model_summary=models,video=video,source_frames=n,timing='Aligned by control index at 50 Hz, sample one in four, output 25 fps. Both are model-only previews.'),indent=2))
    print(out,flush=True)
if __name__=='__main__':compare(Path(sys.argv[1]),*map(int,sys.argv[2:]))
