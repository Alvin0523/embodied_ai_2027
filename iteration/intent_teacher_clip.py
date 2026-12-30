"""Synchronize the one verified rescue by incoming command, before the intervention."""
from pathlib import Path
import subprocess
from confirm_watch import O,read
from packing_replay import ROOT
def make():
    a,b=(ROOT/'A17'/k for k in ('4-90907','5-90909'))
    x,y=[read(p/'result.json') for p in (a,b)]
    assert x['key']==y['key']=='C37-0' and x['seed']==y['seed'] and not x['placement'] and y['placement']
    dest=O/'GalBot-correction-C37.mp4'
    if dest.is_file():return
    cmd=['ffmpeg','-nostdin','-loglevel','error','-y']
    filters=[]
    font='drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    for i,p in enumerate([a,b]):
        for cam in ('first_person','right_hand'):
            cmd+=['-threads','1','-i',str(next(p.rglob(cam+'_camera_rgb.mp4')))]
        base='trim=start_frame=1584:end_frame=1934,settb=1/50,setpts=(PTS-STARTPTS)*1.4,fps=25,setsar=1'
        title='Original release' if not i else 'Corrected release'
        desc='Release immediately' if not i else 'Shift 5.2 mm and wait 0.48 s'
        result='No placement point' if not i else 'Stable placement confirmed'
        color='0xFFD0A0' if not i else '0x79F2C7'
        filters+=[f'[{i*2}:v]{base},pad=656:836:8:104:color=0x0C1825[h{i}]',
            f'[{i*2+1}:v]{base},scale=216:216[r{i}]',
            f"[h{i}][r{i}]overlay=8:598:shortest=1,{font}:text='{title}':fontsize=29:fontcolor={color}:x=20:y=16,"
            f"{font}:text='{desc}':fontsize=20:fontcolor=white:x=20:y=63,"
            f"{font}:text='Right wrist at left':fontsize=18:fontcolor=0xC3D1DD:x=245:y=619,"
            f"{font}:text='Assisted replay    /    scene 9829':fontsize=18:fontcolor=0xC3D1DD:x=245:y=660,"
            f"{font}:text='{result}':fontsize=23:fontcolor={color}:x=245:y=736:enable='gte(t,5.69)'[v{i}]"]
    filters+=['[v0][v1]hstack=inputs=2[out]']
    tmp=dest.with_suffix('.part.mp4')
    cmd+=['-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-an','-threads','2','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    subprocess.run(cmd,timeout=150,check=True)
    duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
    assert 9.6<duration<10
    tmp.replace(dest)
    print(dest,duration)
if __name__=='__main__':make()
