from wipe_next import *
import numpy as np
p=next((S/st(51)).glob('7-*/summary.json')).parent
r=read(p/'summary.json')
assert r['scene_seed']==4638 and r['sponge_permit'] is None and placed(r) and not r.get('assisted')
cmd=np.load(p/'trace.npz')['cmd'];grip=np.load(p/'robot.npz')['g'][:,1]
change=np.flatnonzero(np.diff(cmd[:,15]<0))+1
assert change.tolist()==[992,1294,1740,2096] and r['grasp_tick']==1740 and r['release_tick']==2096
assert min(grip[1100//4:1240//4])>1.665 and max(grip[1880//4:2080//4])<1.665 and min(grip[1880//4:2080//4])>.85
assert r['scores']['3_part_in_box_stable']==43.04
start,end=870,2350
args=[];filters=[]
for i,cam in enumerate(['first_person','right_hand']):
    args+=['-threads','1','-i',str(next(p.rglob(cam+'_camera_rgb.mp4')))]
    size='816:612' if not i else '412:412'
    filters.append(f'[{i}:v]trim=start_frame={start}:end_frame={end},settb=1/50,setpts=N/2,fps=25,scale={size},setsar=1[v{i}]')
draw=[]
def text_label(title,x,y,sz,col='EDF6FB',when='1'):
    draw.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{title}':x={x}:y={y}:fontsize={sz}:fontcolor=0x{col}:enable='{when}'")
text_label('AUTONOMOUS    /    4638    /    2x',20,24,23,'87E8CC')
text_label('RIGHT WRIST',850,100,18)
text_label('Clip begins 17.40 s after reset    /    Spatial opener and paired pickup    /    No replay',18,720,21)
steps=[(start,'Approaching the inside part'),(992,'First close'),(1060,'Empty grip'),(1294,'Reopening and trying again'),(1740,'Second close'),(1852,'Carrying the part'),(2096,'Released into the box'),(2152,'Stable in box')]
for (tick,title),(stop,_) in zip(steps,steps[1:]+[(end,'')]):
    text_label(title,542,22,29,'87E8CC' if tick in [1852,2152] else 'FFD38A',f'gte(t,{(tick-start)/100})*lt(t,{(stop-start)/100})')
text_label('Camera check still waiting',850,600,23,'FFD38A',f'gte(t,{(2152-start)/100})')
filters+=['[v0]pad=1280:770:12:80:color=0x0E1C2A[b]','[b][v1]overlay=850:145:shortest=1,'+','.join(draw)+'[out]']
dst=O/'GalBot-recovery-4638.mp4';tmp=dst.with_suffix('.partial.mp4')
subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*args,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-threads','3','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=120)
sec=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
assert abs(sec-(end-start)/100)<.15
tmp.replace(dst)
note('c51-recover','The single-grip video check correctly rejected C51-7 as a single grasp. The trace has two closures. I checked the recovery separately. On fresh scene 4638 the first close at 19.84 s lifted briefly and came back empty. It opened at 25.88 s, closed again at 34.80 s, carried under load at 37.04 s and released at 41.92 s. Stable box at 43.04 s. No next permission before 58 s. [Recovery footage]('+str(dst)+')')
print(sec,dst)
