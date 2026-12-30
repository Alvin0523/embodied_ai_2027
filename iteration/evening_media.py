"""Copy append-only decisions and publish short verified excerpts of the best new resets."""
from pathlib import Path
import json,time,fcntl,subprocess,traceback
from evening_budget import BASE,deadline,alive
from evening_next import STAGES,job,records
from confirm_watch import atomic,O,read
from mv_report import note
def mirror():
    src=Path('log.md').read_bytes()
    path=O.parent/'log.md'
    old=path.read_bytes()
    if src.startswith(old) and len(src)>len(old):
        with path.open('ab') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            if path.stat().st_size==len(old):f.write(src[len(old):])
    elif not src.startswith(old) and not old.startswith(src):
        print('Local log diverged, preserving both copies',flush=True)
def clip(path,row):
    t=row['events'].get('3_part_in_box_stable') if row.get('verified_pack') else row['events']['2_part_lifted_1cm']
    start=max(0,t-7)
    stop=min(row['steps']/50,t+6)
    out=O/f'GalBot-evening-{path.parent.name}-{path.name}.mp4'
    if out.exists():return out
    tmp=out.with_suffix('.part.mp4')
    cmd=['ffmpeg','-nostdin','-hide_banner','-v','error','-y']
    for cam in ('first_person','right_hand'):
        cmd+=['-threads','1','-ss',str(start),'-t',str(stop-start),'-i',str(next(path.rglob(cam+'_camera_rgb.mp4')))]
    canvas="[0:v]pad=1040:560:12:64:color=0x101b26[h];[1:v]scale=352:352[w];[h][w]overlay=668:65:shortest=1,"
    font='drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    title=f"Autonomous preview    /    scene {row['scene']}    /    {row['mode']}    /    1x"
    outcome="Stable packing" if row.get('verified_pack') else "Old part lifted"
    canvas+=f"{font}:text='{title}':fontsize=22:fontcolor=white:x=16:y=19,{font}:text='Right wrist':fontsize=19:fontcolor=0xbed7e8:x=670:y=433,{font}:text='{outcome}':fontsize=22:fontcolor=0x85e9bc:x=670:y=485:enable='gte(t,{t-start})'[o]"
    cmd+=['-filter_complex_threads','1','-filter_complex',canvas,'-map','[o]','-an','-r','25','-threads','2','-c:v','libx264','-crf','18','-preset','veryfast','-movflags','+faststart','-pix_fmt','yuv420p',str(tmp)]
    subprocess.run(cmd,check=True,timeout=130)
    duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
    assert abs(duration-(stop-start))<.25
    tmp.replace(out)
    return out
def update():
    picks=[]
    for name in ('pickup','compare','generalize','repeat','extended'):
        for i,r in records(name):
            if r['verified_lift'] and not r['premature'] and not r.get('unsupported'):
                picks.append((r['score'],name,i,r))
    if not picks:return
    score,name,i,r=max(picks,key=lambda t:t[0])
    path=BASE/name/job(BASE/name)/str(i)
    media=clip(path,r)
    atomic(O/'GalBot-evening-clip.json',json.dumps(dict(path=str(media),source=str(path),score=score,scene=r['scene'])))
    note('evening-clip-'+media.stem,f"From-reset development preview, scene {r['scene']}, {score}/13 at {r['steps']} ticks. [Video]({media}).")
if __name__=='__main__':
    with (BASE/'media.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<deadline+300:
            for f in (mirror,update):
                try:f()
                except Exception:traceback.print_exc()
            if (BASE/'STOP').exists():break
            time.sleep(35)
