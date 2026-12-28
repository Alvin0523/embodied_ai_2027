"""Cut a time-synchronized side-by-side development clip from two complete video sources."""
from pathlib import Path
import json,subprocess,re,sys
from generalist_report import O,read
def pair(a,b,seconds=24.0,start=0.):
    data=[read(p/'summary.json') for p in (a,b)]
    assert all(not r['assisted'] and r['controller']=='model-only' and r['max_command_difference']<1.e-5 for r in data)
    assert data[0]['scene']==data[1]['scene'] and data[0]['rate']==data[1]['rate']==50
    paths=[next(p.rglob('first_person_camera_rgb.mp4')) for p in (a,b)]
    for p in paths:
        spec=read_probe(p)
        assert spec['avg_frame_rate']=='50/1' and (spec['width'],spec['height'])==(640,480)
    seconds=min(seconds,min(r['steps'] for r in data)/50-start)
    assert 0<seconds<=120 and start>=0
    name=f'GalBot-policy-{a.parent.name}-{a.name}-vs-{b.parent.name}-{b.name}-{int(start*50)}'
    out=O/(name+'.mp4')
    cmd=['ffmpeg','-y','-hide_banner','-loglevel','error','-nostdin']
    for p in paths:
        cmd+=['-threads','1','-ss',str(start),'-t',str(seconds),'-i',str(p)]
    lab='drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:'
    filt='[0:v]setpts=(PTS-STARTPTS)/2,fps=25[a];[1:v]setpts=(PTS-STARTPTS)/2,fps=25[b];'
    filt+='[a][b]hstack=inputs=2:shortest=1,pad=1304:610:12:82:color=0x111d28,'
    filt+=lab+f"text='GR00T   /   from reset     ·     scene {data[0]['scene']}     ·     2x     ·     {start:.0f} to {start+seconds:.0f} s':x=18:y=13:fontsize=23:fontcolor=white,"
    for i,r in enumerate(data):
        variant=r['variant']
        assert re.fullmatch('[a-zA-Z0-9-]+',variant)
        title='Original GR00T    /    16 demonstrations' if variant=='groot-16demo-1000' else f"{variant}    /    802 demos"
        label=f"Trial score   {r['score']}/13   ·   {r['steps']/50:.0f}s "+('episode' if r['complete'] else 'preview')
        x=18+640*i
        filt+=lab+f"text='{title}':x={x}:y=49:fontsize=19:fontcolor=0x9edbe7,"
        filt+=lab+f"text='{label}':x={x}:y=576:fontsize=18:fontcolor=0xd8e6ed,"
    filt=filt[:-1]+'[v]'
    tmp=out.with_suffix('.part.mp4')
    cmd+=['-filter_complex_threads','1','-filter_complex',filt,'-map','[v]','-an','-threads','3','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-preset','veryfast','-movflags','+faststart',str(tmp)]
    subprocess.run(cmd,check=True,timeout=145)
    info=read_probe(tmp)
    assert info['avg_frame_rate']=='25/1' and abs(float(info['duration'])-seconds/2)<.12
    tmp.replace(out)
    evidence=dict(paths=list(map(str,paths)),time_start=start,seconds_of_simulation=seconds,speed=2,verification=info,
                  trials=[{k:r.get(k) for k in ('scene','variant','events','steps','score','premature','max_command_difference')} for r in data])
    out.with_suffix('.json').write_text(json.dumps(evidence,indent=2))
    print(out,flush=True)
def read_probe(p):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,duration,avg_frame_rate,codec_name,nb_frames','-of','json',str(p)]))['streams'][0]
if __name__=='__main__':pair(Path(sys.argv[1]),Path(sys.argv[2]),*map(float,sys.argv[3:]))

