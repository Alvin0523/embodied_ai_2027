"""Render the real sensors and offline milestones. Label assisted trials throughout."""
import sys,subprocess,json
from pathlib import Path
from progress_watch import O
from sponge_audit import evidence
def video(f,name):
    r=json.loads((f/'summary.json').read_text())
    assist=bool(r.get('assisted'))
    cut=r.get('cut',r.get('carry_tick'))
    assert cut and r.get('release_tick') is not None
    release=r['release_tick']
    box=r['scores'].get('3_part_in_box_stable')
    sponge=r['scores'].get('4a_sponge_picked_up')
    start=max(0,min(cut-72,release-140))
    last=min(release+460,r.get('steps',cut+480)-2)
    close=r.get('next_grip',r.get('sponge_close'))
    if sponge is not None or close is not None:
        last=r['steps']-2
    duration=(last-start)/50
    if duration>12:start=last-600
    def seconds(t):return (t-start)/50
    args=['ffmpeg','-nostdin','-loglevel','error','-y']
    filters=[]
    for i,cam in enumerate(['first_person','right_hand']):
        file=next(f.rglob(cam+'_camera_rgb.mp4'))
        args+=['-threads','2','-i',str(file)]
        size=['800:600','400:400'][i]
        filters.append(f'[{i}:v]trim=start_frame={start}:end_frame={last},settb=1/50,setpts=N,scale={size},setsar=1[v{i}]')
    filters+=['[v0]pad=1200:720:0:64:color=0x0E1D2F[base]','[base][v1]overlay=800:138:shortest=1[z]']
    draw=[]
    def text(s,x,y,size=22,color='white',when='1'):
        draw.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{s}':fontsize={size}:fontcolor={color}:x={x}:y={y}:enable='{when}'")
    mint='0x70EFCB';gold='0xF6CF84'
    text('Assisted start    /    placement test' if assist else 'Autonomous from reset    /    placement test',20,18,25,gold if assist else mint)
    text('HEAD CAMERA',20,682,16);text('RIGHT WRIST',821,95,18)
    text('Recorded pickup' if assist else 'Pickup policy',819,574,24,gold,f'lt(t,{seconds(cut)})')
    hybrid='observations' in r or bool(r.get('rim_control'))
    text('Camera + wrist feedback' if hybrid else 'Learned placement',819,574,24,'white',f'gte(t,{seconds(cut)})*lt(t,{seconds(release)})')
    if close is not None:
        text('Release commanded',819,574,24,gold,f'gte(t,{seconds(release)})*lt(t,{seconds(close)})')
        text('Right grip commanded',819,574,24,gold,f'gte(t,{seconds(close)})')
    else:
        text('Release commanded',819,574,24,gold,f'gte(t,{seconds(release)})')
    if box is not None:
        text('Stable in box',822,614,22,mint,f'gte(t,{box-start/50})')
    if sponge is not None:
        text('1 cm sponge event',904,18,22,gold,f'gte(t,{sponge-start/50})')
        reason=evidence(r,f)
        text('Review    /    '+reason,808,666,17,gold,f'gte(t,{sponge-start/50})')
    elif r.get('next_grip',r.get('sponge_close')) is not None:
        t=r.get('next_grip',r.get('sponge_close'));text('Next grip command',890,18,22,gold,f'gte(t,{seconds(t)})')
    text('Recorded commands until handoff    /    1x' if assist else ('Learned + visual feedback    /    1x' if hybrid else 'Learned control    /    1x'),260,682,17,'0xC0D2E4')
    filters+=['[z]'+','.join(draw)+',fps=25[v]']
    tmp=O/(name+'.pending.mp4')
    args+=['-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-preset','veryfast','-threads','3','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    subprocess.run(args,check=True,timeout=100)
    subprocess.run(['ffprobe','-v','error','-show_entries','stream=duration,nb_frames','-of','compact',str(tmp)],check=True)
    tmp.replace(O/(name+'.mp4'))
if __name__=='__main__':video(Path(sys.argv[1]),sys.argv[2])
