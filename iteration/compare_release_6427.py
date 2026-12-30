"""Two autonomous 6427 placements with a shared time relative to the release."""
from active_progress import *
import subprocess
def compare():
    inputs=[];filters=[]
    for i,(stage,k) in enumerate([(st(31),7),(st(42),1)]):
        r=done(stage)[k]
        assert r['scene_seed']==6427 and r['carry_tick'] and r['release_tick'] and placed(r)==(i==0)
        p=next(p.parent for p in (S/stage).glob(str(k)+'-*/summary.json') if read(p)==r)
        for j,cam in enumerate(['first_person','right_hand']):
            f=next(p.rglob(cam+'_camera_rgb.mp4'))
            inputs+=['-threads','1','-i',str(f)]
            t=r['release_tick']
            size='624:468' if not j else '260:260'
            filters.append(f'[{2*i+j}:v]trim=start_frame={t-150}:end_frame={t+250},settb=1/50,setpts=N,fps=25,scale={size},setsar=1[v{i}{j}]')
    filters+=['[v00]pad=1280:866:8:82:color=0x0c1926[a]','[a][v10]overlay=648:82:shortest=1[b]','[b][v01]overlay=190:570:shortest=1[c]','[c][v11]overlay=830:570:shortest=1[d]']
    def label(s,x,y,n,col='white',at='1'):
        return f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{s}':x={x}:y={y}:fontsize={n}:fontcolor={col}:enable='{at}'"
    mint='0x75e6ca';gold='0xffd185'
    draw=[label('6427    /    C31-7',20,24,22,mint),label('6427    /    C42-1',661,24,22,gold),
          label('Both autonomous    /    1x',452,840,18),label('RIGHT WRIST',20,584,16),label('RIGHT WRIST',660,584,16)]
    for x in (322,963):
        draw += [label('Approach',x,25,22,'white','lt(t,3)'),label('Release',x,25,22,gold,'between(t,3,4.08)')]
    draw+=[label('Stable in box',322,25,22,mint,'gte(t,4.10)'),label('No stable box score',963,25,22,gold,'gte(t,4.10)')]
    filters.append('[d]'+','.join(draw)+'[out]')
    dest=O/'GalBot-release-compare-6427.mp4'
    tmp=dest.with_suffix('.pending.mp4')
    subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-threads','3','-crf','17','-an','-movflags','+faststart',str(tmp)],check=True,timeout=90)
    sec=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
    assert abs(sec-8)<.1
    tmp.replace(dest);print(dest,sec)
    note('release-6427',f'Compared two runs from reset at 6427 aligned on the right gripper release. C31-7 reached the stable box event. C42-1 lifted and released but the disc appears tilted across the rim. The sponge gate stayed closed. Test part alignment relative to the tray, including tilt at release, before changing sponge behavior. [Simultaneous replay of both runs]({dest})')
if __name__=='__main__':compare()
