"""Sensor evidence for an assisted handoff. Timeline in source frames at 50 Hz."""
from pathlib import Path
from confirm_watch import O,read
import subprocess
def build(path):
    r=read(path/'summary.json')
    assert r['valid'] and r['hold_candidate'] and r['mode']=='paired'
    cut=r['cut']/50
    start=0
    end=min(r['hold_tick']+142,r['steps']-6)
    assert r['scores']['1b_lid_stable_open']<=cut<=r['first_close']/50
    inputs=[];filters=[]
    for i,cam in enumerate(('first_person','left_hand','right_hand')):
        inputs+=['-threads','1','-i',str(next(path.rglob(cam+'_camera_rgb.mp4')))]
        size='864:648' if i==0 else '300:300'
        filters.append(f'[{i}:v]trim=start_frame={start}:end_frame={end},settb=1/50,setpts=N,fps=25,scale={size},setsar=1[x{i}]')
    filters+=['[x0]pad=1200:788:12:75:color=0x0A1826[a]','[a][x1]overlay=888:98:shortest=1[b]','[b][x2]overlay=888:422:shortest=1[c]']
    draw=[]
    def txt(message,x,y,sz,color='0xEDF6FB',when='1'):
        draw.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{message}':x={x}:y={y}:fontsize={sz}:fontcolor={color}:enable='{when}'")
    gold='0xF8D07B';mint='0x75E6CA'
    txt('ASSISTED TEST    /    2963',20,24,21,gold)
    txt('Recorded approach and lid opening',418,20,26,gold,f'lt(t,{cut})')
    txt('Live three-camera pickup policy',418,20,26,mint,f'gte(t,{cut})')
    txt('LEFT WRIST',889,74,16)
    txt('RIGHT WRIST',889,399,16)
    txt('1x',1133,23,21)
    txt('Recorded commands through 9.12 s',20,741,20,'0xBDC9DB')
    a=r['scores']['1b_lid_stable_open'];b=r['first_close']/50;c=r['hold_tick']/50
    txt('Lid stable',758,741,20,mint,f'gte(t,{a})*lt(t,{b})')
    txt('Right gripper closing',758,741,20,gold,f'gte(t,{b})*lt(t,{c})')
    txt('Part lifted and held',758,741,20,mint,f'gte(t,{c})')
    filters.append('[c]'+','.join(draw)+'[out]')
    dest=O/'GalBot-live-pickup-2963.mp4';tmp=dest.with_suffix('.working.mp4')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=90)
    duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)],text=True))
    assert abs(duration-end/50)<.08
    tmp.replace(dest)
    print(dest,duration,flush=True)
if __name__=='__main__':build(Path('out/finish/multiview/replay/02-88013'))
