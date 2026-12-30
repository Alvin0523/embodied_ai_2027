"""Create labelled clips from recorded head and wrist cameras after scoring has finished."""
from wipe_status import *
from mv_report import note
from mv_schedule import pending
import fcntl,time,traceback,subprocess
def render(p):
    v=read(p/'summary.json');key=v['batch']+'-'+str(v['trial'])
    dst=O/f'GalBot-{key}.mp4'
    cut=v['cut'];start=cut-132;end=v['steps']-6
    if dst.exists():return
    assert v['assisted'] and end>cut
    draws=[];inputs=[];filters=[]
    for i,camera in enumerate(('first_person','right_hand')):
        f=next(p.rglob(camera+'_camera_rgb.mp4'))
        inputs+=['-threads','1','-i',str(f)]
        dim='816:612' if not i else '412:412'
        filters.append(f'[{i}:v]trim=start_frame={start}:end_frame={end},settb=1/50,setpts=N/2,fps=25,scale={dim},setsar=1[x{i}]')
    def label(msg,x,y,n=21,col='white',when='1'):
        draws.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{msg}':x={x}:y={y}:fontsize={n}:fontcolor={col}:enable='{when}'")
    gold='0xFFD188';mint='0x83E1CE'
    since=(cut-start)/100
    label('ASSISTED    /    '+key.upper()+'    /    2x',20,24,24,gold)
    label('Recorded sponge grip',490,24,23,gold,f'lt(t,{since})')
    title=('Relative' if not v['model'] else 'Absolute')+' wipe controller'
    label(title if v['valid'] else 'Unverified handoff',490,24,23,mint if v['valid'] else gold,f'gte(t,{since})')
    label('RIGHT WRIST',852,103,17)
    if v['lost'] is not None:
        label('Load check failed',852,575,20,gold,f'gte(t,{(v["lost"]-start)/100})')
    label('Simulator contact credits',852,621,18)
    n=0
    for point in sorted(v['credited'],key=lambda k:v['scores'][k]):
        n+=1
        label(point.replace('4b_wipe_','').replace('_',' '),852+(n-1)%3*134,657+30*((n-1)//3),17,mint,f'gte(t,{(v["scores"][point]*50-start)/100})')
    if not n:label('None',852,657,18,gold)
    label('Scene '+str(v['scene'])+'    /    Start from recorded actions    /    Live motion after grip check',20,716,19)
    filters+=['[x0]pad=1280:768:12:80:color=0x0E1C2A[canvas]','[canvas][x1]overlay=850:145:shortest=1,'+','.join(draws)+'[v]']
    tmp=dst.with_suffix('.partial.mp4')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','3','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=130)
    sec=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
    assert abs(sec-(end-start)/100)<.15
    tmp.replace(dst);print('saved',dst,flush=True)
    note('wipe-video-'+key,f'{key} started from {Path(v["source"]).name}. Valid raised sponge at handoff {v["valid"]}. Lost grip check at tick {v["lost"]}. Credited surfaces after live control began and before any loss {len(v["credited"])}/5. [Recorded cameras]({dst})')
if __name__=='__main__':
    lock=open(W/'report.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending() and not (W/'STOP').exists():
        for p in sorted((W/'assisted').glob('w*-*/summary.json')):
            try:render(p.parent)
            except Exception:traceback.print_exc()
        time.sleep(20)
