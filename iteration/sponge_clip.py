"""Show the actual post-release observations, including the end of the hold."""
from active_progress import *
import numpy as np,cv2,subprocess
def render(p,folder):
    r=read(p/'summary.json');k=r['trial']
    group=p.name.split('-')[0]
    assert group in ('a7','a8','a9','a10','a11')
    assert r['assisted'] and r['steps']>r['release_tick']+200
    end=r['steps']-6
    start=r['release_tick']-30
    close=r['next_grip']
    if close is None:return
    v=evidence(r,p)
    dd=[start,r['permit'],close-4,close+24,close+84,close+170,end-20]
    dd=[max(0,min(t,end-4)) for t in dd]
    with np.load(p/'robot.npz') as z:
        a=z['g'][:,1];zv=z['p'][:,1,2]
        print(k,v,'angle',a[np.array(dd)//4].round(3),'heights',zv[np.array(dd)//4].round(3),flush=True)
    inputs=[];filters=[];pictures=[];cv2.setNumThreads(1)
    for i,cam in enumerate(['first_person','right_hand']):
        f=next(p.rglob(cam+'_camera_rgb.mp4'))
        c=cv2.VideoCapture(str(f));pics=[]
        for t in dd:
            c.set(1,int(t));ok,b=c.read();assert ok
            b=cv2.resize(b,(202,160));cv2.putText(b,str(round(t/50,2)),(5,18),0,.46,(0,159,255),1);pics.append(b)
        pictures.append(np.hstack(pics));c.release()
        inputs+=['-threads','1','-i',str(f)]
        sz='816:612' if i==0 else '412:412'
        filters.append(f'[{i}:v]trim=start_frame={start}:end_frame={end},settb=1/50,setpts=N/2,fps=25,scale={sz},setsar=1[v{i}]')
    cv2.imwrite(str(folder/f'sponge-{group}-{k}.jpg'),np.vstack(pictures))
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    def label(t,x,y,n=22,color='white',when='1'):
        return f"drawtext=fontfile={font}:text='{t}':x={x}:y={y}:fontsize={n}:fontcolor={color}:enable='{when}'"
    mint='0x83E1CE';gold='0xFFD188'
    title=[label('ASSISTED    /    '+str(r.get('scene'))+'    /    2x',20,24,24,gold),label('RIGHT WRIST',852,101,17),label('Recorded through release',425,24,23,gold,f'lt(t,{(r["cut"]-start)/100})'),label('Live post-release control',425,24,23,mint,f'gte(t,{(r["cut"]-start)/100})')]
    box=r['scores'].get('3_part_in_box_stable')
    title+=[label('Stable in box',851,588,22,mint,f'gte(t,{(box*50-start)/100})')] if box else []
    title+=[label('Sponge close requested',851,628,21,gold,f'gte(t,{(close-start)/100})')]
    title+=[label('Sponge check    /    '+v,20,716,21,mint if v=='hold candidate' else gold)]
    filters+=['[v0]pad=1280:768:12:80:color=0x0E1C2A[b]','[b][v1]overlay=850:145:shortest=1,'+','.join(title)+',pad=1280:768[out]']
    path=O/f'GalBot-sponge-{group}-{k}.mp4';tmp=path.with_suffix('.pending.mp4')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-threads','3','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=100)
    sec=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)],text=True));assert abs(sec-(end-start)/100)<.15
    tmp.replace(path)
    note('sponge-clip-'+(group+'-' if group!='a7' else '')+str(k),f'{group.upper()}-{k} used {r["sponge_method"]} after a recorded release on scene {r["scene"]}. The sensor check gave {v}. [Head and wrist clip]({path})')
if __name__=='__main__':render(Path(sys.argv[1]),Path(sys.argv[2]))
