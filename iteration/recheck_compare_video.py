"""Two selected autonomous placement successes from different starts at 2x."""
from wipe_next import O,read,note
import subprocess
def clip():
    args=[];filters=[]
    for i,(name,opener) in enumerate([('C50-4-3190','Motion history'),('C44-0-9479','Spatial grounding')]):
        stem=O/('GalBot-autonomous-'+name)
        p=read(stem.with_suffix('.json'))
        assert not (p['early'] or p['lost']) and p['sponge_permit'] is None
        s=p['scores'];stable=s['1b_lid_stable_open'];up=s['2_part_lifted_1cm'];box=s['3_part_in_box_stable']
        times=[0,stable,p['first_close'],up,p['release_tick'],box,60]
        assert times==sorted(times) and stable<=p['permit']<=p['first_close']
        args+=['-threads','2','-i',str(stem.with_suffix('.mp4'))]
        steps=[f'[{i}:v]crop=864:648:12:84,scale=712:534,setsar=1,pad=736:666:12:62:color=0x0C1D2A']
        def label(t,x,y,size,col='F0F6FB',when='1'):
            steps.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{t}':x={x}:y={y}:fontsize={size}:fontcolor=0x{col}:enable='{when}'")
        label(str(p['seed'])+'    /    '+opener,15,15,28)
        titles=['Opening','Lid stable','Closing gripper','Part lifted','Released','Stable in box']
        for n,title in enumerate(titles):
            mention=title+('' if n==0 else f'    /    {times[n]:.2f} s')
            label(mention,15,614,27,'8DE3C3' if n in (1,5) else 'FFD38A',f'gte(t,{times[n]/2})*lt(t,{times[n+1]/2})')
        filters.append(','.join(steps)+f'[c{i}]')
    filters+=["[c0][c1]hstack=inputs=2:shortest=1,pad=1472:742:0:76:color=0x08131E,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='Autonomous placement    /    Two selected runs from reset':x=16:y=20:fontsize=31:fontcolor=0xEAF3FD,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='2x':x=1402:y=20:fontsize=31:fontcolor=0x8DE3C3[v]"]
    target=O/'GalBot-two-placements.mp4'
    tmp=target.with_suffix('.pending.mp4')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*args,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=100)
    duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
    assert 12.0<=duration<=12.2
    tmp.replace(target)
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-threads','1','-ss','11.8','-i',str(target),'-filter_threads','1','-vf','scale=1000:-2','-frames:v','1','-threads','1',str(target.with_suffix('.jpg'))],check=True)
    note('double-clip','[Two autonomous placements]('+str(target)+') side by side from reset at twice normal speed. Times are simulator events, except the two command labels for gripper close and release. Different initial scenes. These are selected examples, unsuitable for comparing rates.')
    print(target,duration)
if __name__=='__main__':clip()
