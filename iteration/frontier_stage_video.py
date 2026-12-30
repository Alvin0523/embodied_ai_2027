"""Short clips of isolated live actions. All recorded prefix frames omitted."""
from pathlib import Path
import subprocess
from confirm_watch import O,read
def make(stage,path):
    meta=read(path)
    assert stage in ('replace','close') and meta['assisted']
    valid=meta['valid_prefix'] if stage=='replace' else meta['valid']
    if not valid:return 'Invalid start'
    begin,end=meta['cut'],meta['steps']
    name=O/f'GalBot-{stage}-{path.parent.parent.name}-{path.parent.name}.mp4'
    if name.is_file():return '[Video]('+name.name+')'
    tmp=name.with_suffix('.temp.mp4')
    task='Replacement pickup' if stage=='replace' else 'Lid return'
    side='right' if stage=='replace' else 'left'
    title=f"{task}    /    scene {meta['scene']}    /    2x"
    cmd=['ffmpeg','-nostdin','-y','-loglevel','error']
    for cam in ('first_person',side+'_hand'):
        p=next((path.parent/'run').rglob(cam+'_camera_rgb.mp4'))
        cmd+=['-threads','2','-i',str(p)]
    base=f'trim=start_frame={begin}:end_frame={end},settb=1/50,setpts=N/2,fps=25,setsar=1'
    font='drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    filters=[f'[0:v]{base},pad=1040:604:12:60:color=0x0b1722[h]',f'[1:v]{base},scale=352:352:flags=lanczos[r]',
       f"[h][r]overlay=670:110:shortest=1,{font}:text='{title}':fontsize=22:fontcolor=white:x=16:y=18,"
       f"{font}:text='{side.capitalize()} wrist':fontsize=18:fontcolor=0xACC5DE:x=670:y=74,"
       f"{font}:text='Assisted start    /    early stages skipped    /    diagnostic only':fontsize=20:fontcolor=0xF7CA8B:x=18:y=560[o]"]
    cmd+=['-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[o]','-an','-threads','3','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    subprocess.run(cmd,check=True,timeout=120)
    d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
    assert abs(d-(end-begin)/100)<.2
    tmp.replace(name)
    return '[Video]('+name.name+')'
