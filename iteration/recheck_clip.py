"""Render a matched autonomous example. Display the real score time only after credit."""
from mv_frontier import *
a,b=done(st(49))[0],done(st(49))[8]
assert a['scene_seed']==b['scene_seed']==3459 and b['scores']['1b_lid_stable_open']==11.88
assert not a['scores'] and b['permit'] is None
inputs=[]
for k in [0,8]:
    f=next((S/st(49)).glob(str(k)+'-*/run/**/first_person_camera_rgb.mp4'))
    inputs+=['-threads','2','-i',str(f)]
font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def label(t,x,y,size,c='white',when='1'):
    return f"drawtext=fontfile={font}:text='{t}':fontsize={size}:fontcolor={c}:x={x}:y={y}:enable='{when}'"
filt=['[0:v]trim=end_frame=820,setpts=PTS/2,fps=25[a]','[1:v]trim=end_frame=820,setpts=PTS/2,fps=25[b]']
draw=[label('AUTONOMOUS    /    Matched start 3459    /    2x playback',25,17,22,'0xADBBCE'),
      label('Aligned opener',25,60,28),label('Future hand targets',667,60,28,'0x8FEADB'),
      label('No scored lift',25,611,22,'0xFFCB94'),label('Lift credited',667,611,22,'0xFFCB94','between(t,1.79,5.939)'),
      label('Stable open at 11.88 s',667,611,22,'0x8FEADB','gte(t,5.94)'),
      label('Neither controller authorized pickup. Left-handle grip is unverified.',25,658,22,'0xADBBCE')]
filt+=['[a][b]hstack=inputs=2,pad=1280:704:0:106:color=0x101B2B,drawbox=x=639:y=106:w=2:h=480:color=0x101B2B:t=fill,'+','.join(draw)+'[out]']
target=O/'GalBot-C49-hand-3459.mp4'
tmp=target.with_suffix('.tmp.mp4')
subprocess.run(['ffmpeg','-y','-nostdin','-loglevel','error',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filt),'-map','[out]','-an','-c:v','libx264','-crf','18','-threads','3','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True)
sec=float(subprocess.check_output(['ffprobe','-loglevel','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
assert abs(sec-8.2)<.10
tmp.replace(target)
print(target,sec)
