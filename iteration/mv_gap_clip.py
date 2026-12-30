"""Align simulated handoff footage by the first pickup permission, not by the reset."""
from confirm_watch import read,O,S
from mv_schedule import D
from mv_report import note
import numpy as np,subprocess
def video():
    left=next((D/'replay').glob('02-*/summary.json'))
    right=next((S/'guardedC29').glob('4-*/summary.json'))
    L,R=map(read,(left,right))
    assert L['seed']==R['scene_seed']==2963 and L['mode']=='paired' and R['aim']=='mv-paired'
    assert L['hold_candidate'] and not L['early'] and not R['premature'] and R['first_close'] is None
    g=np.load(right.parent/'guard.npy')[:,2]
    end=(np.flatnonzero(g)[-1]+1)*4
    assert (np.diff(g)<0).sum()==1 and R['permit']<end
    inputs=[];filters=[];gold='0xFCD085';mint='0x7FE6C5'
    def title(s,y,fs,color='white',when='1'):
        return f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{s}':x=(w-tw)/2:y={y}:fontsize={fs}:fontcolor={color}:enable='{when}'"
    for i,(r,path) in enumerate(((L,left),(R,right))):
        start=r['permit']-100
        assert 0<=start<start+500<r['steps']
        for k,cam in enumerate(('first_person','right_hand')):
            inputs+=['-threads','1','-i',str(next(path.parent.rglob(cam+'_camera_rgb.mp4')))]
            size='600:450' if not k else '286:286'
            filters.append(f'[{2*i+k}:v]trim=start_frame={start}:end_frame={start+500},settb=1/50,setpts=N,fps=25,scale={size},setsar=1[z{i}{k}]')
        text=[title(['Recorded approach','Autonomous from reset'][i],22,26,[mint,gold][i]),title('Right wrist',561,16,'0xC3D6E7')]
        text.append(title(['Replaying opening','Checking lid'][i],64,21,gold,'lt(t,2)'))
        t=((end if i else L['first_close'])-start)/50
        text.append(title('Pickup enabled',64,21,mint,f'gte(t,2)*lt(t,{t})'))
        if i:text.append(title('Permission revoked    /    hand paused',64,21,gold,f'gte(t,{t})'))
        else:
            ht=(L['hold_tick']-start)/50
            text.extend([title('Closing gripper',64,21,mint,f'gte(t,{t})*lt(t,{ht})'),title('Holding the part',64,21,mint,f'gte(t,{ht})')])
        filters.append(f'[z{i}0]pad=616:882:8:103:color=0x0D1D2C[b{i}]')
        filters.append(f'[b{i}][z{i}1]overlay=165:586:shortest=1,'+','.join(text)+f'[o{i}]')
    filters.append('[o0][o1]hstack=inputs=2:shortest=1,pad=1232:934:0:0:color=0x0D1D2C,'+title('Start 2963    /    Same future-prediction policy    /    Pickup enabled at 2 s in both clips    /    1x',896,20,'0xD3DFEF')+'[out]')
    path=O/'GalBot-handoff-2963.mp4'
    tmp=path.with_suffix('.tmp.mp4')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-threads','3','-crf','18','-movflags','+faststart',str(tmp)],check=True,timeout=100)
    assert 9.9<=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)],text=True))<=10.1
    tmp.replace(path)
    note('gap','C29 trials 4, 5, 8 and 9 finished without closure. Two lid openings failed to settle and one settled without pickup permission. In trial 4 the paired pickup policy started at 17.04 s, then lost permission at 20.40 s with zero wheel commands during the reach and no wrist-camera veto. The right hand paused beside the part. The assisted run on the same scene held it. [Compare both handoffs]('+str(path)+')')
if __name__=='__main__':video()
