"""Short after-handoff diagnostic. Render only verified results, preserve failed attempts."""
from mv_frontier import *
R=Path('out/recheck/pickup')
def render():
    frames=[];inputs=[]
    for j,k in enumerate((0,1,3,2)):
        p=next(R.glob(f'{k:02}-*/verified.json'));r=read(p)
        assert r['assisted'] and not r['early'] and r['valid'] and r['steps']==r['cut']+1080
        assert r['mode']==['direct','paired'][j%2] and r['seed']==[9141,8074][j//2]
        f=next(p.parent.rglob('first_person_camera_rgb.mp4'))
        inputs+=['-threads','1','-i',str(f)]
        frames.append((r,f))
    assert all(frames[i][0]['prefix_sha256']==frames[i+1][0]['prefix_sha256'] for i in (0,2))
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    def label(t,x,y,size,c='white',when='1'):
        return f"drawtext=fontfile={font}:text='{t}':fontsize={size}:fontcolor={c}:x={x}:y={y}:enable='{when}'"
    filt=[];txt=[label('ASSISTED PICKUP     /     Same recorded openings     /     3x',26,22,21,'0x9BB8D4'),
                 label('Direct action training',26,60,25),label('Paired future training',564,60,25,'0x81E5C8')]
    for j,(r,f) in enumerate(frames):
        cut=r['cut']
        filt.append(f'[{j}:v]trim=start_frame={cut}:end_frame={cut+1080},settb=1/150,setpts=(PTS-STARTPTS)/3,fps=25,scale=512:384,setsar=1[v{j}]')
        x=24+536*(j%2);y=108+436*(j//2)
        txt.append(label('Start '+str(r['seed']),x,y+396,19,'0xB5CBE0'))
        t=r['first_close'];close=(t-cut)/150. if t is not None else 8.
        if t is not None:txt.append(label('Grip commanded',x+201,y+396,19,'0xF1CE80',f'between(t,{close:.3f},5.94)'))
        txt.append(label('Retained to end' if r['retained'] else 'No retained lift',x+201,y+396,19,'0x81E5C8' if r['retained'] else '0xF6BA84','gte(t,5.95)'))
    filt+=['[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|536_0|0_436|536_436:fill=0x101B2B,pad=1096:1000:24:108:color=0x101B2B,'+','.join(txt)+'[out]']
    target=O/'GalBot-pickup-recheck.mp4';tmp=target.with_suffix('.tmp.mp4')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filt),'-map','[out]','-an','-threads','3','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True)
    sec=float(subprocess.check_output(['ffprobe','-loglevel','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
    assert abs(sec-7.2)<.1
    tmp.replace(target)
    print(stamp(),sec,target)
if __name__=='__main__':render()
