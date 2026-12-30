"""Show the assisted grip crossover in the four recorded wrist views, no policy edits."""
import json, subprocess
from pathlib import Path
from progress_watch import O
folder=Path("out/recheck/phase-advance/92912")
args=[]; lines=[]
for j,i in enumerate([2,3,4,5]):
    root=folder/str(i)
    s=json.loads((root/'summary.json').read_text())
    assert s['assisted'] and s['plausible_start'] and not s['early']
    assert s['retained_candidate']==(i in [3,4])
    start=55.4 if i in [2,3] else 24.90
    args+=['-threads','1','-ss',str(start),'-t','10.0','-i',str(next(root.rglob('right_hand_camera_rgb.mp4')))]
    name=str(s['scene'])+'   /   '+('Original' if i%2==0 else 'New descent')
    outcome='Hold candidate' if s['retained_candidate'] else 'No stable hold'
    color='85F0C2' if s['retained_candidate'] else 'FED58A'
    font='drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    lines.append(f"[{j}:v]fps=25,scale=394:394,setsar=1,pad=404:440:5:41:color=0x112433,{font}:text='{name}':fontcolor=white:fontsize=17:x=8:y=12,{font}:text='{outcome}':fontcolor=0x{color}:fontsize=15:x=w-tw-9:y=13[v{j}]")
lines.append("[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|404_0|0_440|404_440:shortest=1,pad=808:924:0:44:color=0x0A1821,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='Assisted sponge pickup    /    Right wrist    /    Matched starts    /    1x':fontsize=19:fontcolor=white:x=12:y=10[out]")
dest=O/'GalBot-assisted-92912.mp4'
tmp=dest.with_suffix('.render.mp4')
subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-filter_complex_threads','1',*args,'-filter_complex',';'.join(lines),'-map','[out]','-an','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-threads','2','-movflags','+faststart',str(tmp)],check=True)
duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
assert abs(duration-10)<.08
tmp.replace(dest)
subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-ss','8.5','-i',str(dest),'-frames:v','1',str(dest.with_suffix('.jpg'))],check=True)
print(dest,duration)
