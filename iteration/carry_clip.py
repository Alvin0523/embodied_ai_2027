import json,sys,subprocess,numpy as np
from confirm_watch import S,O,read
stage,k,end,filename=sys.argv[1:5]
speed=int(sys.argv[5])
assert speed in (1,2)
f=next((S/stage).glob(k+'-*/summary.json'))
r=read(f)
end=min(int(end),r['steps'])
t=r['permit']
assert not r['premature']
if t is None:t=end
e=r['scores'].get('1b_lid_stable_open',end/50)
g=np.load(f.parent/'guard.npy')
cmd=np.load(f.parent/'trace.npz')['cmd']
assert (t==end or 50*e<=t) and (cmd[:t,15]>0).all()
videos=[next(f.parent.rglob(c+'_camera_rgb.mp4')) for c in ('first_person','left_hand','right_hand')]
args=['ffmpeg','-loglevel','error','-y']
filters=[]
for j,v in enumerate(videos):
    args+=['-threads','2','-i',str(v)]
    size='768:576' if j==0 else '288:288'
    filters.append(f'[{j}:v]trim=end_frame={end},settb=1/50,setpts=N,fps=50,scale={size},setsar=1[c{j}]')
filters.extend(['[c1][c2]vstack=inputs=2[w]','[c0][w]hstack=inputs=2:shortest=1,pad=1056:674:0:54:color=0x0E1D2F[z]'])
font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
draw=[]
def label(txt,x,y,size=22,col='white',condition="1"):
    draw.append(f"drawtext=fontfile={font}:text='{txt}':fontsize={size}:fontcolor={col}:x={x}:y={y}:enable='{condition}'")
label('GalBot   /   '+r['approach']+'   /   Seed '+str(r['scene_seed']),18,16,22)
label(f'{speed}x   /   sim time',540,18,18,'0xCDD7E2')
draw.append('drawbox=x=774:y=60:w=134:h=28:c=0x0E1D2F@0.82:t=fill')
draw.append('drawbox=x=774:y=348:w=144:h=28:c=0x0E1D2F@0.82:t=fill')
label('LEFT WRIST',784,66,15)
label('RIGHT WRIST',784,354,15)
label('Pickup locked',787,16,22,'0xF6CF84',f'lt(t,{t/50})')
carry=(r.get('carry_tick') or end)/50
release=(r.get('release_tick') or end)/50
box=r['scores'].get('3_part_in_box_stable',end/50)
label('Carry controller',787,16,21,'0x70EFCB',f'gte(t,{carry})*lt(t,{release})*lt(t,{box})')
label('Release command',787,16,21,'0xF6CF84',f'gte(t,{release})*lt(t,{box})')
label('Stable in box',787,16,21,'0x70EFCB',f'gte(t,{box})')
idx=np.flatnonzero(np.diff(g[:,2],prepend=0,append=0))
for i,j in idx.reshape(-1,2):
    label('Pickup enabled',787,16,22,'0x70EFCB',f'gte(t,{i*.08})*lt(t,{j*.08})')
    if j<len(g) and j*.08<carry:label('Holding position' if cmd[j*4,15]<0 else 'Pickup paused',787,16,22,'0x70EFCB',f'gte(t,{j*.08})*lt(t,{min(carry,next((h*.08 for h in idx if h>j),end/50))})')
points=[(e,'Lid stable',18),(t/50,'Pickup enabled',272)]
if r['first_close'] is not None:points.append((r['first_close']/50,'Grip command',545))
if '2_part_lifted_1cm' in r['scores']:points.append((r['scores']['2_part_lifted_1cm'],'Part up 1 cm',805))
for sec,txt,x in points:
    if sec<end/50:label(f'{txt}   {sec:.2f} s',x,645,18,'0x74EDD5',f'gte(t,{sec})')
draw.append(f"drawbox=x=0:y=631:w=1056:h=3:c=0x2F465B:t=fill")
filters.append('[z]'+','.join(draw)+f',settb=1/50,setpts=PTS/{speed},fps=25[v]')
out=O/(filename+'.pending.mp4')
args+=['-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-preset','veryfast','-crf','17','-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
subprocess.run(args,check=True)
subprocess.run(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames,duration',str(out)],check=True)

out.replace(O/(filename+'.mp4'))
