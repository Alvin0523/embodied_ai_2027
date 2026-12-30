"""Render the full 58 seconds of two fully autonomous previews for 6841."""
from wipe_next import *
import numpy as np
from recheck_rendering import inspect
stage=st(53)
p=[next((S/stage).glob(f'{k}-*/summary.json')) for k in (4,12)]
a,b=map(read,p)
assert a['scene_seed']==b['scene_seed']==6841
assert a['aim']=='mv-direct' and b['aim']=='mv-paired'
assert a['approach']==b['approach']=='fusion2' and not any(v.get('assisted') for v in (a,b))
assert placed(a) and safe([a,b]) and a['scores']['3_part_in_box_stable']==24.34
assert all('1b_lid_stable_open' in v['scores'] for v in (a,b))
views=[inspect(f) for f in p]
assert views[0]['robot']==views[1]['robot']
for f in p:
 v=read(f)
 print({k:v[k] for k in ('aim','permit','first_close','release_tick','scores','sponge_permit','sponge_close')})
print(views)
inputs=[];filters=[];draw=[]
def label(msg,x,y,sz,col='EAF5FF',when='1'):
    draw.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{msg}':x={x}:y={y}:fontsize={sz}:fontcolor=0x{col}:enable='{when}'")
mint='92EAD0';muted='B5CBDC';sand='FFD68B'
label('GALBOT     /     SCENE 6841     /     AUTONOMOUS FROM RESET     /     3x',24,17,19,muted)
for i,(r,f) in enumerate(zip([a,b],p)):
    x=640*i
    label(('Direct pickup','INTACT-style pickup')[i],x+24,51,29)
    for j,cam in enumerate(('first_person','right_hand')):
        n=2*i+j
        inputs+=['-threads','1','-i',str(next(f.parent.rglob(cam+'_camera_rgb.mp4')))]
        dim='640:480' if not j else '224:224'
        filters.append(f'[{n}:v]trim=end_frame=2895,settb=1/50,setpts=N/3,fps=25,scale={dim},setsar=1[v{n}]')
    label('RIGHT WRIST',x+16,591,15,muted)
    def seconds(key):return None if r[key] is None else r[key]/50
    times=[('Lid settled',r['scores']['1b_lid_stable_open']),('Pickup allowed',seconds('permit')),('First close',seconds('first_close')),('Carry began',seconds('carry_tick')),('Box stable',r['scores'].get('3_part_in_box_stable'))]
    for idx,(name,val) in enumerate(times):
        y=613+idx*42
        label(name,x+260,y,21,muted)
        if val is None:
            label('—',x+505,y,21,sand)
        else:
            label('—',x+505,y,21,muted,f'lt(t,{val/3})')
            label(f'{val:.2f} s',x+505,y,21,mint,f'gte(t,{val/3})')
label('Same starting joints and spatial opener    /    Camera views can vary    /    58 s previews',16,853,21,muted)
filters+=['[v0][v2]hstack=inputs=2,pad=1280:900:0:98:color=0x0F1F30[frame]','[frame][v1]overlay=16:616:shortest=1[a]','[a][v3]overlay=656:616:shortest=1,drawbox=x=638:y=44:w=4:h=800:color=0x293D51:t=fill,'+','.join(draw)+'[out]']
dst=O/'GalBot-pickup-6841.mp4';tmp=dst.with_suffix('.partial.mp4')
subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-y',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-threads','3','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=120)
sec=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
assert abs(sec-19.3)<.13
tmp.replace(dst)
print(dst,sec)
