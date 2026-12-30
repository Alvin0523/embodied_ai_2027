"""Selected successes on a common simulated clock. Freeze each camera after its clip."""
import subprocess
from pathlib import Path
from confirm_watch import O,read,S
from active_progress import placed
from mv_report import note
items=[(29,6,6361),(31,5,6841),(31,7,6427),(32,9,7087)]
args=[];chain=[];dur=19.1
font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def txt(s,x,y,size,c='white',when='1'):
    return f"drawtext=fontfile={font}:text='{s}':x={x}:y={y}:fontsize={size}:fontcolor={c}:enable='{when}'"
for i,(n,k,seed) in enumerate(items):
    r=read(next((S/f'guardedC{n}').glob(f'{k}-*/summary.json')))
    assert placed(r) and r['scene_seed']==seed
    f=O/(f'GalBot-autonomous-C{n}-{k}-{seed}.mp4' if n!=29 else 'GalBot-autonomous-6361.mp4')
    proof=read(f.with_suffix('.json'))
    assert proof['scores']==r['scores'] and proof['early'] is False
    args+=['-threads','1','-i',str(f)]
    d=[txt('Start  '+str(seed),13,12,19,'0xCCDEED')]
    marks=[(0,'Approach and open'),(r['scores']['1b_lid_stable_open'],'Lid stable'),(proof['permit'],'Reach inside'),(proof['first_close'],'Closing'),(proof['carry_tick'],'Carry'),(proof['release_tick'],'Release'),(r['scores']['3_part_in_box_stable'],'Stable in box')]
    for (a,action),(b,_) in zip(marks,marks[1:]+[(2*dur+1,'')]):
        d.append(txt(action,'w-tw-14',11,20,'0x80F2D0' if action=='Stable in box' else '0xFFD478',f'gte(t,{a/2})*lt(t,{b/2})'))
    chain.append(f'[{i}:v]crop=864:648:12:84,scale=536:402,fps=25,tpad=stop_mode=clone:stop_duration=12,trim=duration={dur},setpts=PTS-STARTPTS,pad=548:452:6:44:color=0x102335,'+','.join(d)+f'[r{i}]')
chain+=['[r0][r1][r2][r3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=1,pad=1096:1006:0:61:color=0x091725,'+txt('GalBot    /    Four successful runs from reset',18,14,25)+','+txt('2x speed','w-tw-17',17,21,'0x80F2D0')+','+txt('Selected successes     /     Shared simulation clock     /     Final frames held after placement',19,975,17,'0xCCDDEC')+'[v]']
target=O/'GalBot-four-placements.mp4'
tmp=target.with_suffix('.tmp.mp4')
subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*args,'-filter_complex_threads','3','-filter_complex',';'.join(chain),'-map','[v]','-an','-c:v','libx264','-threads','4','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=100)
length=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)],text=True))
assert abs(length-dur)<.1
tmp.replace(target)
note('four-clips',f'[Four selected autonomous placements]({target}) on one simulation clock, 2x speed. Verified the inside pickup and box point on starts 6361, 6841, 6427 and 7087. C31–32 together had 3 placements in 32 autonomous runs, with zero early permissions. The earlier 6361 example was C29. The four clips are selected successes across multiple controllers.')
