"""Matched video using the two actual camera recordings at the same simulation time."""
from grip_validation import folder,candidate
from confirm_watch import O,done,read
import numpy as np, subprocess,sys
stage,k=sys.argv[1],int(sys.argv[2])
r=done(stage)[k]
ref=next(x for x in done('guardedL00').values() if x['scene_seed']==r['scene_seed'])
a,b=folder(ref),folder(r)
assert r['steps']==ref['steps']==1200 and candidate(r)
assert abs(ref['heading']['reset_yaw_deg']-r['heading']['reset_yaw_deg'])<.002
np.testing.assert_allclose(np.load(a/'robot.npz')['p'][0],np.load(b/'robot.npz')['p'][0],atol=.0001)
seed=r['scene_seed']
cmd=['ffmpeg','-hide_banner','-loglevel','error','-y']
g=[]
for i,(path,cam) in enumerate([(a,'first_person'),(b,'first_person'),(b,'left_hand'),(b,'right_hand')]):
    cmd+=['-threads','1','-i',str(next(path.rglob(cam+'_camera_rgb.mp4')))]
    size='640:480' if i<2 else '240:240'
    g.append(f'[{i}:v]trim=end_frame=1200,settb=1/50,setpts=N,fps=50,scale={size},setsar=1[v{i}]')
g+=['[v2][v3]vstack=inputs=2[w]','[v0][v1][w]hstack=inputs=3:shortest=1,pad=1520:632:0:92:color=0x102339[s]']
font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
d=[]
def txt(title,x,y,size=20,color='white',cond='1'):
    d.append(f"drawtext=fontfile={font}:text='{title}':x={x}:y={y}:fontsize={size}:fontcolor={color}:enable='{cond}'")
teal='0x82E4CD';light='0xAFCEE1'
txt('GalBot   /   Same starting pose   /   Seed '+str(seed),18,14,24)
txt('24 seconds in simulation   /   2x speed',1030,16,20,light)
txt('Earlier controller',18,58,22,light);txt('Spatial controller',656,58,22,teal);txt('Wrist cameras',1293,58,20,teal)
for i,title in enumerate(['LEFT','RIGHT']):
    y=102+240*i
    d.append(f'drawbox=x=1290:y={y}:w=83:h=29:color=0x102339@0.86:t=fill')
    txt(title,1300,y+5,16)
stable=r['scores']['1b_lid_stable_open'];permit=r['permit']/50;close=r['first_close']/50;lift=r['scores']['2_part_lifted_1cm']
assert stable<=permit<=close<=lift and not r['premature']
for i,(t,v) in enumerate([(stable,'Lid stable'),(permit,'Pickup enabled'),(close,'Grip command'),(lift,'Part lifted 1 cm')]):
    txt(f'{v}   {t:.2f} s',17+i*378,592,20,teal,f'gte(t,{t})')
d.extend(['drawbox=x=638:y=92:w=4:h=480:color=0x102339:t=fill','drawbox=x=1278:y=92:w=4:h=480:color=0x102339:t=fill'])
g.append('[s]'+','.join(d)+',settb=1/50,setpts=PTS/2,fps=25[out]')
dest=O/f'GalBot-comparison-{seed}.mp4'
cmd+=['-filter_complex_threads','3','-filter_complex',';'.join(g),'-map','[out]','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
subprocess.run(cmd,check=True)
subprocess.run(['ffprobe','-v','error','-show_entries','stream=nb_frames,duration,width,height',str(dest)],check=True)
subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(dest),'-vf',"select='eq(n,42)+eq(n,99)+eq(n,174)+eq(n,289)',scale=912:380,tile=1x4",'-frames:v','1',str(O.parent/'work'/f'compare-{seed}.jpg')],check=True)
