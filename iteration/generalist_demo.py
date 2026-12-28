"""Extract an original training sequence. No policy, rollout or synthetic video."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import subprocess

import av
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import pyarrow.parquet as pq
import torch

from geometry import fk
from ground_data import load,record,velocity

OUT=Path('out/recheck/generalist-demo')
INDEX=349
A,B=860,2060
NAME='GalBot-train-349-sponge'
FPS=30


def probe(path):
    p=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-of','json',
        '-show_entries','stream=codec_name,width,height,avg_frame_rate,start_time,duration,nb_frames',str(path)])
    return json.loads(p)['streams'][0]


def decode(path):
    with av.open(str(path)) as src:
        stream=src.streams.video[0]
        stream.thread_count=2
        src.seek(int(A/FPS/stream.time_base),stream=stream,backward=True)
        expected=A
        for frame in src.decode(video=0):
            seconds=frame.pts*stream.time_base
            ix=round(seconds*FPS)
            if ix<A: continue
            if ix>=B: break
            assert ix==expected and abs(seconds*FPS-ix)<1.e-6
            expected+=1
            if (ix-A)%2==0:
                yield ix,frame.to_image()
        assert expected==B


def save():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    meta=record(INDEX)
    assert meta['split']=='train' and meta['fps']==FPS
    root,a,q=load(INDEX)
    parquet=next((root/'data').rglob('*.parquet'))
    times=pq.read_table(parquet,columns=['timestamp','frame_index'])
    ix=times.column('frame_index').to_numpy()
    stamp=times.column('timestamp').to_numpy()
    assert np.array_equal(ix,np.arange(len(a))) and len(a)==len(q)==meta['frames']
    drift=float(np.max(abs(stamp-ix/FPS)))
    assert drift<.00002 and a.shape[1]==20 and q.shape[1]==77
    sources=[next((root/'videos'/('observation.images.'+k+'_camera_rgb')).rglob('*.mp4'))
             for k in ('first_person','right_hand')]
    streams=[probe(src) for src in sources]
    for src,x in zip(sources,streams):
        assert x['avg_frame_rate']=='30/1' and int(x['nb_frames'])==len(a) and float(x['start_time'])==0
        x['path']=str(src)
        x['sha256']=sha256(src.read_bytes()).hexdigest()
    w=fk(torch.tensor(q))[:,0].numpy()
    tip=w[:,:,:3,3]-.21*w[:,:,:3,0]
    right=tip[:,1]
    vel=velocity(a)
    jaw=q[:,69]
    edges=np.flatnonzero(np.diff(np.r_[False,a[:,15]<0]))
    assert edges[(edges>=A)&(edges<B)].tolist()==[943,977,1046]
    close=1046
    loaded=close+int(np.flatnonzero(jaw[close:B]>1.1)[0])
    carried=close+int(np.flatnonzero(right[close:B,2]>right[close,2]+.1)[0])
    move=close+int(np.flatnonzero(np.linalg.norm(vel[close:B,:2],axis=1)>.025)[0])
    highest=close+int(np.argmax(right[close:B,2]))
    OUT.mkdir(parents=True,exist_ok=True)
    table=OUT/(NAME+'.csv')
    with table.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame','source_s','clip_s','shown_at_2x','tip_left_x_m','tip_left_y_m','tip_left_z_m',
            'tip_right_x_m','tip_right_y_m','tip_right_z_m','right_jaw_rad','right_gripper_command',
            'base_forward_command','base_left_command','base_yaw_command'])
        for i in range(A,B):
            writer.writerow([i,round(float(stamp[i]),6),round((i-A)/60,6),int((i-A)%2==0),
                *np.round(tip[i].flatten().astype(float),6),round(float(jaw[i]),6),int(a[i,15]),
                *np.round(vel[i].astype(float),6)])
    ranges={}
    for key,l,u in [('approach_and_reclose',860,1082),('transfer',1082,1250),
                    ('floor_strokes',1280,1520),('side_strokes',1640,1840),('far_side',1910,2060)]:
        ranges[key]=dict(start=l,end_exclusive=u,shown_s=[(l-A)/60,(u-A)/60],
            tip_min_m=right[l:u].min(axis=0).tolist(),tip_max_m=right[l:u].max(axis=0).tolist(),
            median_tip_z_m=float(np.median(right[l:u,2])),command_motion_frames=int((np.linalg.norm(vel[l:u,:2],axis=1)>.025).sum()),
            measured_jaw_range_rad=[float(jaw[l:u].min()),float(jaw[l:u].max())])
    print('Action and measured frames',edges,loaded,carried,move,highest,float(right[highest,2]))
    print('Windows',ranges,flush=True)
    output=OUT/(NAME+'.mp4')
    temp=OUT/(NAME+'.draft.mp4')
    W,H=1200,748
    cmd=['ffmpeg','-hide_banner','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r','30','-i','pipe:0','-an','-c:v','libx264','-crf','17',
         '-threads','3','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    fonts={}
    def font(size,bold=False):
        key=(size,bold)
        if key not in fonts:
            suffix='-Bold' if bold else ''
            fonts[key]=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+suffix+'.ttf',size)
        return fonts[key]
    bg=Image.new('RGB',(W,H),'#0b1524')
    d=ImageDraw.Draw(bg)
    d.rounded_rectangle([24,16,234,52],radius=8,fill='#17483f')
    d.text((36,21),'TRAINING DEMO',font=font(21,True),fill='#a0f4d7')
    d.text((254,16),'Episode 349    /    Sponge pickup and wiping',font=font(25,True),fill='#fafcff')
    d.text((1176,18),'2× playback',font=font(22,True),fill='#9dbfe3',anchor='ra')
    d.text((24,68),'HEAD CAMERA',font=font(17,True),fill='#a7c4e5')
    d.text((696,68),'RIGHT WRIST',font=font(17,True),fill='#a7c4e5')
    d.line([24,590,1176,590],fill='#2d425a',width=2)
    d.text((24,607),'RIGHT GRIPPER TARGET',font=font(15,True),fill='#9fbad8')
    d.text((267,607),'MEASURED JAW',font=font(15,True),fill='#9fbad8')
    d.text((500,607),'RIGHT TIP HEIGHT IN BASE FRAME',font=font(15,True),fill='#9fbad8')
    d.text((24,701),'Tip height estimated from recorded joints. The chart shows the full 40 s segment.',font=font(17),fill='#a7c4e5')
    def location(i):
        return (int(826+348*(i-A)/(B-A)),int(681-72*np.clip((right[i,2]-.75)/.76,0,1)))
    points=[location(i) for i in range(A,B)]
    d.line(points,fill='#3e526b',width=3)
    count=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        for (i,head),(j,hand) in zip(*(decode(x) for x in sources),strict=True):
            assert i==j==A+2*count
            frame=bg.copy()
            frame.paste(head,(24,97))
            frame.paste(hand.resize((480,480),Image.Resampling.LANCZOS),(696,97))
            pen=ImageDraw.Draw(frame)
            pen.text((1176,68),f'Source frame {i}    /    {stamp[i]:.2f} s',font=font(16),fill='#eee',anchor='ra')
            pen.text((24,640),'Close' if a[i,15]<0 else 'Open',font=font(27,True),fill='#e4eef9')
            pen.text((267,640),f'{jaw[i]:.2f} rad' if jaw[i]>.001 else '0.00 rad',font=font(27,True),fill='#e4eef9')
            pen.text((500,640),f'{right[i,2]:.3f} m',font=font(27,True),fill='#a0f4d7')
            x,y=location(i)
            if i>A:
                pen.line(points[:i-A+1],fill='#55d7ba',width=3)
            pen.ellipse([x-5,y-5,x+5,y+5],fill='#fff')
            pen.text((1176,701),f'{count/30:.1f} / 20.0 s',font=font(18,True),fill='#d6e7fa',anchor='ra')
            pen.rectangle([0,H-5,int(W*(count+1)/600),H-1],fill='#55d7ba')
            ff.stdin.write(frame.tobytes())
            count+=1
        ff.stdin.close()
        assert ff.wait()==0
    video=probe(temp)
    assert count==int(video['nb_frames'])==600 and abs(float(video['duration'])-20)<.001
    temp.replace(output)
    result=dict(source_dataset='sgeaichallenge/ecm2027_sim_data',episode=meta,source_files=streams,
        parquet=str(parquet),parquet_sha256=sha256(parquet.read_bytes()).hexdigest(),
        data_columns=['timestamp','frame_index','observation.state','action'],max_parquet_timestamp_error_s=drift,
        source_start=A,source_end_exclusive=B,source_fps=FPS,playback_multiplier=2,clip_frames=count,
        frame_mapping='Source frame = 860 + 2 * output frame. Both input stream PTS verified frame by frame.',
        video=video,trajectory=table.name,annotation='Visual interval descriptions are approximate. No simulator contact or scoring labels are present.',
        right_gripper_command_edges=[943,977,1046],sustained_close=close,first_jaw_above_1_1=loaded,
        first_100mm_lift=carried,first_base_translation_command_above_0_025=move,
        highest_frame=highest,highest_right_tip_m=float(right[highest,2]),visual_windows=ranges,
        measurement='Measured joint state, forward kinematics in the moving robot base, 210 mm tip offset on local negative X. Right jaw is state 69. Last four action channels are decoded wheel commands. No world odometry or contact force is inferred.')
    (OUT/(NAME+'.json')).write_text(json.dumps(result,indent=2))
    print(output,video,flush=True)


if __name__=='__main__':
    save()
