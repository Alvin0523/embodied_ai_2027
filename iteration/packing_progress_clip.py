"""Align the last two correct autonomous transitions on the first sponge-approach command."""
from wipe_next import S,st,O,read,note
import subprocess
args=[];filters=[]
for i,(n,k) in enumerate([(60,5),(62,1)]):
    root=next((S/st(n)).glob(f'{k}-*/summary.json'))
    v=read(root);start=v['sponge_permit']/50.-5.
    release=v['release_tick']/50.-start;credit=v['scores']['3_part_in_box_stable']-start
    assert 0<release<credit<5 and not v['premature_sponge'] and v['sponge_close'] is None and not v.get('assisted')
    for cam in ['first_person','right_hand']:
        args+=['-threads','1','-ss',str(start),'-t','10.48','-i',str(next(root.parent.rglob(cam+'_camera_rgb.mp4')))]
    filters+=[f'[{2*i}:v]fps=25,scale=640:480,setsar=1[h{i}]',f'[{2*i+1}:v]fps=25,scale=480:480,setsar=1[w{i}]']
    line=[f'[h{i}][w{i}]hstack,pad=1144:548:12:56:color=0x101E2A']
    def txt(msg,x,col='F3F8FB',enable='1'):
        line.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{msg}':x={x}:y=17:fontsize=20:fontcolor=0x{col}:enable='{enable}'")
    txt('Autonomous   '+str(v['scene_seed']),16)
    txt('Carrying part',265,'CCDDEE',f'lt(t,{release})')
    txt('Release command',265,'FCD778',f'between(t,{release},{credit})')
    txt('Packing point earned',265,'86EFB1',f'gte(t,{credit})')
    txt('Head',567,'B8C8D7');txt('Right wrist',669,'B8C8D7')
    txt('Sponge approach',890,'FCD778','between(t,5,9.46)')
    txt('No gripper close',890,'FCD778','gt(t,9.46)')
    filters+=[','.join(line)+f'[row{i}]']
filters+=['[row0][row1]vstack=shortest=1[out]']
dest=O/'GalBot-sponge-approaches.mp4';tmp=dest.with_suffix('.partial.mp4')
subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*args,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=120)
duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
assert 10.4<=duration<=10.52
tmp.replace(dest)
note('sponge-paired-clip',f'[C60-5 and C62-1 synchronized on the first sponge approach]({dest}). Both ran from reset, earned the packing point, and began to approach the sponge. Neither closed the gripper on it during the preview. Camera footage at normal speed with simulator event labels.')
print(duration,dest)
