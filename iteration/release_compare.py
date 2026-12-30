"""A side-by-side pair, aligned at release, from actual head camera recordings."""
from confirm_watch import S,read,O
from pathlib import Path
import subprocess
left=next((S/'guardedC26').glob('4-*/summary.json'))
right=next(Path('out/finish/assisted').glob('a5-2-*/summary.json'))
rows=[read(f) for f in [left,right]]
assert rows[0]['scene_seed']==rows[1]['scene']==3989
assert not rows[0]['premature'] and rows[1]['assisted'] and rows[1]['plausible_start']
assert '3_part_in_box_stable' not in rows[0]['scores'] and '3_part_in_box_stable' in rows[1]['scores']
args=['ffmpeg','-loglevel','error','-nostdin','-y'];flt=[]
for i,f in enumerate([left,right]):
    path=next(f.parent.rglob('first_person_camera_rgb.mp4'))
    args+=['-threads','2','-i',str(path)]
    tick=rows[i]['release_tick']
    flt.append(f'[{i}:v]trim=start_frame={tick-450}:end_frame={tick+150},settb=1/50,setpts=N,setsar=1[cam{i}]')
flt.append('[cam0][cam1]hstack=inputs=2:shortest=1,pad=1280:680:0:116:color=0x0D1926[sc]')
draw=[]
def title(s,x,y,size=21,color='0xF2F5F8',on=0,off=13,bold=False):
    weight='-Bold' if bold else ''
    draw.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans{weight}.ttf:text='{s}':expansion=none:fontsize={size}:x={x}:y={y}:fontcolor={color}:enable='gte(t,{on})*lt(t,{off})'")
mint='0x76E4C5';gold='0xFFCE78';muted='0xAEBDD0'
title('GalBot   /   Packing the original part',22,16,27,bold=True)
title('Same starting scene    •    1× playback',839,21,20,muted)
title('C26.4     Autonomous from reset',22,73,24,mint,bold=True)
title('A5.2     Assisted start',664,73,24,gold,bold=True)
draw.append('drawbox=x=639:y=65:w=2:h=598:color=0x40546B:t=fill')
draw.append('drawbox=x=0:y=56:w=1280:h=1:color=0x40546B:t=fill')
for j,r in enumerate(rows):
    x=22+642*j
    segment=9+(r.get('cut') or r['carry_tick'])/50-r['release_tick']/50
    mark=9+r['scores'].get('3_part_in_box_stable',r['release_tick']/50+1.3)-r['release_tick']/50
    title('Recorded pickup commands' if j else 'Live pickup policy',x,614,22,gold if j else mint,0,segment,True)
    title('Live carry and camera alignment' if not j else 'Live camera alignment',x,614,22,'white',segment,9,True)
    title('Gripper opens',x,614,22,gold,9,mark,True)
    title('Stable placement scored' if j else 'No stable placement score',x,614,22,mint if j else gold,mark,13,True)
    title('Recorded commands end at handoff' if j else 'No recorded commands',x,649,17,muted)
flt.append('[sc]'+','.join(draw)+',fps=25[v]')
tmp=O/'GalBot-packing-comparison.pending.mp4'
args+=['-filter_complex_threads','2','-filter_complex',';'.join(flt),'-map','[v]','-an','-c:v','libx264','-threads','3','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
subprocess.run(args,check=True,timeout=90)
subprocess.run(['ffprobe','-v','error','-show_entries','stream=duration,nb_frames','-of','csv=p=0',str(tmp)],check=True)
tmp.replace(O/'GalBot-packing-comparison.mp4')
