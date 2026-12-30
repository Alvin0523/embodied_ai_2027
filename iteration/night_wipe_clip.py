"""Verify video timestamps and individual retained face events after assisted rollouts."""
import json
from pathlib import Path
import subprocess
import sys

import av
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from night_wipe import OUT, read


def probe(path):
    result = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_frames,duration,avg_frame_rate,start_time,codec_name',
        '-of','json',str(path)])
    return json.loads(result)['streams'][0]


def facts(src):
    s=read(src/'summary.json')
    assert s['assisted'] and s['valid'] and s['fresh_handoff']
    scores={}
    count=0
    for line in next(src.rglob('events.jsonl')).open():
        e=json.loads(line)
        if e['type']=='score_point':
            scores[e['point']]=float(e['sim_time_s'])
        elif e['type']=='action':
            count+=1
    assert scores==s['scores'] and count==s['steps']
    q=read(src/'wrist-evidence.json')
    cmd=np.load(src/'trace.npz')['cmd']
    assert len(cmd)==count
    readings={r['tick']:r for r in q}
    assert (cmd[s['next_grip']:,15]<0).all()
    def observed(t):
        r=readings[t]
        return bool(r['fresh'] and r['aligned'] and .85<r['angle']<1.665)
    end=min(t for t in (s['steps'],s['halt'],s['lost']) if t is not None)
    independent={}
    for name in ('floor','wall_x_pos','wall_x_neg','wall_y_pos','wall_y_neg'):
        sec=scores.get('4b_wipe_'+name)
        tick=round(sec*50) if sec is not None else None
        if tick is None:
            independent[name]=dict(event=False,credited_while_held=False)
            continue
        assert abs(tick/50-sec)<.001
        sample=tick//4*4
        window=range(sample-24,sample+28,4)
        aligned=sum(t in readings and observed(t) for t in window)
        supported=bool(s['cut']+25<=tick<end and sample+24<end and aligned==len(window))
        independent[name]=dict(event=True,event_s=sec,event_tick=tick,window=[sample-24,sample+24],
            observations=len(window),supported=aligned,credited_while_held=supported)
    return s,independent,readings


def decoded(path,start,end):
    with av.open(str(path)) as video:
        stream=video.streams.video[0]
        stream.thread_count=2
        video.seek(int(start/50/stream.time_base),stream=stream,backward=True)
        want=start
        for frame in video.decode(video=0):
            t=round(frame.pts*stream.time_base*50)
            if t<start: continue
            if t>=end: break
            assert t==want,(t,want)
            want+=1
            if (t-start)%2==0:
                yield t,frame.to_image()
        assert want==end


def render(index,dst):
    src=OUT/'94267'/str(index)
    s,facts_by_face,readings=facts(src)
    start=s['cut']
    end=min(start+700,s['steps'])
    assert end-start==700
    out=dst/f'GalBot-night-wipe-94267-{index}.mp4'
    tmp=out.with_suffix('.draft.mp4')
    sources=[next(src.rglob(c+'_camera_rgb.mp4')) for c in ('first_person','right_hand')]
    probes=[probe(f) for f in sources]
    for p in probes:
        assert p['avg_frame_rate']=='50/1' and float(p['start_time'])==0
        assert abs(float(p['duration'])*50-s['steps']-1)<.01
    phases={r[0]:r[1] for r in read(src/'entry.json')}
    names={'lower':'Lowering','center':'Centering','seat':'Contact check','relieve':'Backing off',
        'lift':'Lifting','settle':'Checking grip','wall':'Approaching X+ wall','dwell':'Wall contact check',
        'exit':'Withdrawing','finished':'Holding position','stopped':'Stopped'}
    fonts={}
    def font(size,weight=''):
        key=(size,weight)
        if key not in fonts:
            fonts[key]=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+weight+'.ttf',size)
        return fonts[key]
    W,H=1200,700
    base=Image.new('RGB',(W,H),'#0c1522')
    d=ImageDraw.Draw(base)
    d.rounded_rectangle([24,18,236,55],radius=8,fill='#723f0b')
    d.text((37,25),'ASSISTED START',fill='#ffe2b3',font=font(20,'-Bold'))
    d.text((255,18),f"GalBot  /  Sponge wipe     •     Scene {s['scene']}",fill='#f4f8ff',font=font(28,'-Bold'))
    d.text((26,71),'HEAD CAMERA',fill='#95b3d3',font=font(17,'-Bold'))
    d.text((696,71),'RIGHT WRIST',fill='#95b3d3',font=font(17,'-Bold'))
    d.text((662,73),'Recorded approach  •  Live control from clip start',anchor='ra',fill='#99b1ce',font=font(15))
    d.line([24,592,1176,592],fill='#24364c',width=2)
    cmd=['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r','25','-i','pipe:0','-an','-c:v','libx264','-crf','17',
         '-threads','3','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    count=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for (t,a),(u,b) in zip(*(decoded(f,start,end) for f in sources),strict=True):
            assert t==u==start+count*2
            t0=t//4*4
            frame=base.copy()
            frame.paste(a,(24,101))
            frame.paste(b.resize((480,480),Image.Resampling.LANCZOS),(696,101))
            draw=ImageDraw.Draw(frame)
            draw.text((1176,23),f'{t/50:.2f} s  /  1×',anchor='ra',fill='#cbd9ea',font=font(22,'-Bold'))
            draw.text((24,610),names[phases[t0]],fill='#ffffff',font=font(24,'-Bold'))
            sample=readings[t0]
            grip=(sample['fresh'] and sample['aligned'] and .85<sample['angle']<1.665)
            text='Wrist aligned' if grip else 'Grip uncertain'
            draw.text((24,648),f"{text}   ·   Jaw angle {sample['angle']:.2f} rad",fill='#acd4de',font=font(18))
            for x,face,label in [(540,'floor','Floor'),(858,'wall_x_pos','X+ wall')]:
                rec=facts_by_face[face]
                seen=rec['event'] and t>=rec['event_tick']
                value='Credited' if seen else 'No credit yet'
                fill='#104d46' if seen else '#203147'
                draw.rounded_rectangle([x,610,x+307,671],radius=10,fill=fill)
                draw.text((x+15,629),f'{label}   ·   {value}',fill='#a3fff1' if seen else '#d3dfed',font=font(19,'-Bold'))
            draw.rectangle([0,H-5,int(W*(count+1)/350),H-1],fill='#55ccbd')
            proc.stdin.write(frame.tobytes())
            count+=1
        proc.stdin.close()
        assert proc.wait()==0
    p=probe(tmp)
    assert int(p['nb_frames'])==count==350 and p['avg_frame_rate']=='25/1'
    assert abs(float(p['duration'])-14.)<.001
    evidence=dict(trial=index,scene=s['scene'],mode=s['mode'],assisted=True,autonomous=False,
        source=str(src.resolve()),source_start_tick=start,source_end_exclusive_tick=end,
        source_step_s=.02,actual_playback_speed=1,inputs=probes,video=p,
        independent_credit=facts_by_face,strict_floor_with_retention=s['floor_with_retention'],
        strict_floor_then_wall_with_retention=s['wall_with_retention'],
        grip_retained_at_end=s['retained_candidate'],
        support_criterion='A simulator event within live control, with fresh aligned wrist and measured load for all 13 updates around it before any halt or loss.')
    for f in facts_by_face.values():
        if f['event']:
            f['clip_offset_s']=(f['event_tick']-start)/50
            assert 0<=f['clip_offset_s']<14.
    tmp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(evidence,indent=2))
    print(out,p,facts_by_face,flush=True)


if __name__=='__main__':
    render(int(sys.argv[1]),Path(sys.argv[2]))
