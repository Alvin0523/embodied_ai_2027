"""Encode only live commands after an assisted handoff, with synchronized public cameras."""
import subprocess,json
from pathlib import Path
from confirm_watch import O,read
def clip(folder):
    s=read(folder/'summary.json')
    assert s['assisted'] and s['valid'] and s['steps']==s['limit']
    name=O/f"GalBot-live-wipe-{folder.parent.name}-{folder.name}.mp4"
    if name.exists():return name
    cut=s['cut']
    n=s['steps']-cut
    assert n>50
    face=next((q for q in s['credited'] if q.startswith('4b_wipe_')),None)
    banner='Assisted start   /   live control   /   scene '+str(s['scene'])+'   /   2x'
    if face:result=face[8:].replace('_',' ').capitalize()+' credited'
    elif s['lost'] is not None:result='Grip lost'
    else:result='No new wipe point'
    at=(s['scores'][face]*50-cut)/100 if face else ((s['lost'] or s['steps']-95)-cut)/100
    cap='Retained grip' if s['retained_candidate'] else 'Retention unconfirmed'
    if s['lost'] is not None:cap='Grip lost'
    def text(msg,x,y,size,color,when='1'):
        return f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{msg}':fontsize={size}:fontcolor={color}:x={x}:y={y}:enable='{when}'"
    out=name.with_suffix('.part.mp4')
    cmd=['ffmpeg','-nostdin','-y','-loglevel','error']
    for k in ['first_person','right_hand']:
        p=next((folder/'run').rglob(k+'_camera_rgb.mp4'))
        cmd+=['-threads','2','-i',str(p)]
    base=f'trim=start_frame={cut}:end_frame={s["steps"]},settb=1/50,setpts=N/2,fps=25,setsar=1'
    f=[f'[0:v]{base},pad=1040:590:12:60:color=0x0b1722[h]',
       f'[1:v]{base},scale=352:352:flags=lanczos[r]',
       '[h][r]overlay=670:98:shortest=1,'+','.join([
        text(banner,16,18,22,'0xE5F2FF'),
        text('Right wrist',670,64,18,'0xACC5DE'),
        text('Robot view',14,554,17,'0xACC5DE'),
        text(result,668,473,21,'0x76E1BA' if face else '0xFFBC8D',f'gte(t,{at:.4f})'),
        text(cap,668,511,18,'0xE4EBF6',f'gte(t,{max(0,n/100-1.4):.4f})')])+'[o]']
    cmd+=['-filter_complex_threads','2','-filter_complex',';'.join(f),'-map','[o]','-an','-threads','3','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    subprocess.run(cmd,check=True,timeout=120)
    d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(out)]))
    assert abs(d-n/100)<.20,(d,n)
    out.replace(name)
    return name
if __name__=='__main__':
    import sys
    print(clip(Path(sys.argv[1])))
