"""Produce a continuous video starting at reset only after auditing the controller and score."""
from confirm_watch import read,atomic,S,O
from carry_report import audit
from mv_report import note
from pathlib import Path
import cv2,numpy as np,subprocess,sys,json
def build(f,folder):
    r=read(f/'summary.json')
    assert r['stage'].startswith('guardedC') and r['aim']=='mv-paired'
    seed=r['scene_seed']
    ident=f"{r['stage'][-3:]}-{r['k']}-{seed}"
    proof=audit(r)
    assert not r.get('assisted') and not proof['early'] and not proof['lost']
    s=r['scores']
    stable=s['1b_lid_stable_open'];up=s['2_part_lifted_1cm'];box=s['3_part_in_box_stable']
    gate,close,release=proof['permit'],proof['first_close'],proof['release_tick']
    assert stable<=gate<=close<up<release<box
    assert r['carry_tick'] is not None and r['grasp_tick']==r['first_close']
    with np.load(f/'trace.npz') as z:
        grip=z['cmd'][:,15]<0
        assert np.array_equal(np.flatnonzero(grip),np.arange(r['first_close'],r['release_tick']))
    print(proof,flush=True)
    duration=min((r["steps"]-10)/50,box+3.)
    inputs=[];filters=[];rows=[]
    cv2.setNumThreads(1)
    for i,cam in enumerate(['first_person','left_hand','right_hand']):
        file=next(f.rglob(cam+'_camera_rgb.mp4'))
        cap=cv2.VideoCapture(str(file));frames=[]
        assert cap.get(7)>duration*50
        for t in (0,3.7,4.3,6,10,stable,gate,close,up+.6,release-.12,box,box+2.3):
            cap.set(1,round(t*50));ok,bgr=cap.read();assert ok
            im=cv2.resize(bgr,(227,177))
            cv2.putText(im,f'{t:.2f}',(6,20),0,.5,(0,153,255),1,cv2.LINE_AA)
            frames.append(im)
        cap.release()
        rows.extend([np.hstack(frames[:6]),np.hstack(frames[6:])])
        inputs+=['-threads','1','-i',str(file)]
        size='864:648' if i==0 else '300:300'
        filters.append(f'[{i}:v]trim=start_frame=0:end_frame={round(duration*50)},settb=1/50,setpts=N/2,fps=25,scale={size},setsar=1[x{i}]')
    cv2.imwrite(str(folder/(ident+'.jpg')),np.vstack([rows[i] for i in (0,2,4,1,3,5)]))
    filters+=['[x0]pad=1200:802:12:84:color=0x091725[a]','[a][x1]overlay=888:107:shortest=1[b]','[b][x2]overlay=888:431:shortest=1[c]']
    draw=[]
    def txt(message,x,y,sz,color='0xEDF6FB',when='1'):
        draw.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:fix_bounds=1:text='{message}':x={x}:y={y}:fontsize={sz}:fontcolor={color}:enable='{when}'")
    gold='0xF8D07B';mint='0x75E6CA'
    txt(f'AUTONOMOUS    /    {seed}',20,28,21,mint)
    txt('LEFT WRIST',889,83,16);txt('RIGHT WRIST',889,408,16)
    txt('2x',1133,29,22)
    txt('GalBot    /    Future prediction for pickup    /    Visual feedback for placement',20,754,20,'0xC6D5E7')
    steps=[(0,'Approach and open the lid'),(stable,'Lid stable'),(gate,'Pickup enabled'),(close,'Right gripper closing'),(up,'Part lifted'),(proof['carry_tick'],'Carrying to the box'),(release,'Release commanded'),(box,'Stable in the box')]
    for (start,title),(end,_) in zip(steps,steps[1:]+[(duration+1,'')]):
        txt(title,413,23,28,mint if start in [stable,box] else gold,f'gte(t,{start/2})*lt(t,{end/2})')
    filters+=['[c]'+','.join(draw)+'[v]']
    final=O/f'GalBot-autonomous-{ident}.mp4';tmp=final.with_suffix('.tmp.mp4')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','3','-preset','veryfast','-crf','17','-movflags','+faststart',str(tmp)],timeout=110,check=True)
    actual=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)],text=True))
    assert abs(actual-duration/2)<.1
    tmp.replace(final)
    atomic(O/f'GalBot-autonomous-{ident}.json',json.dumps(proof,indent=2))
    note(ident,f'{ident} reached stable placement from reset using the multiview future predictor, camera checks and the carry controller with rim feedback. Lid stable at {stable:.2f} s, pickup allowed at {gate:.2f} s, close at {close:.2f} s, part raised at {up:.2f} s, release at {release:.2f} s and stable box event at {box:.2f} s. The single right closure lasted to release. No sponge phase in this test. [Continuous video at 2x]({final})')
if __name__=='__main__':build(Path(sys.argv[2]),Path(sys.argv[1]))
