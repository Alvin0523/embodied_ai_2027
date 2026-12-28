"""Compose actual timestamp-matched camera observations into a diagnostic video."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from generalist_demo_late_wire import ROOT,sha,emit
from generalist_demo_late_report import OUT,analyze
FONTS=Path('/usr/share/fonts/truetype/dejavu')
def font(n,b=False):
    return ImageFont.truetype(str(FONTS/('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')),n)
def compose(job,index,folder,seconds=None,study=ROOT.name):
    src=ROOT.parent/study/job/index
    (OUT/job).mkdir(exist_ok=True,parents=True)
    summary=json.loads((src/'summary.json').read_text())
    assert sha(src/'rgb.npz')==summary['hashes']['rgb.npz']
    if 'handoff' in summary:
        assert summary['assisted'] and not summary['official'] and summary['readback']['passed'] and summary['issued_equals_prefix']
        assert summary['hashes']['physical.npz']==sha(src/'physical.npz')
        meta=summary
    else:meta=analyze(src)
    ep=meta['episode'];start=meta['start']
    dev=meta['split']=='dev'
    sponge=meta['probe'] in ('sponge','carry')
    with np.load(src/'rgb.npz',allow_pickle=False) as f:
        t=f['ticks'];head=f['first_person_camera_rgb'];wrist=f['left_hand_camera_rgb' if meta['probe']=='closure' else 'right_hand_camera_rgb']
    assert np.array_equal(t,np.arange(0,meta['steps'],4))
    if seconds is not None:
        assert 0<seconds<=meta['steps']/50 and float(seconds*50/4).is_integer()
        t=t[t<seconds*50]
    shown_steps=len(t)*4
    with np.load(src/'physical.npz',allow_pickle=False) as f:d=dict(f)
    key='spongebody' if sponge else 'Chamber002_01'
    xyz=d['rigid_object/'+key+'/root_pose'][:,:3]
    up=(xyz[:,2]-xyz[0,2])*1e3
    hinge=np.abs(np.rad2deg(d['articulation/Chamber001_01/joint_position'][:,0]))
    side='left' if meta['probe']=='closure' else 'right'
    q=d['gripper_pos'][:,0 if side=='left' else 1]
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'GalBot-restored-{job}-{index}.mp4'
    tmp=dest.with_suffix('.partial.mp4')
    assert not dest.exists() and not tmp.exists()
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-vcodec','rawvideo',
         '-pix_fmt','rgb24','-s','1280x810','-r','25/2','-i','-','-vf','fps=25','-an','-c:v','libx264',
         '-threads','3','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    title={'sponge':'Sponge pickup and wiping','carry':'Carry from a restored grasp',
        'replacement':'Replacement and lid closure','closure':'Lid return after placement'}[meta['probe']]
    accent='#85e5ca';muted='#b0c2d1';white='#f5f8fa';amber='#f7c067'
    ground=Image.new('RGB',(1280,810),'#0b1620')
    draw=ImageDraw.Draw(ground)
    policy_label='GR00T V4' if meta['variant'] in ('prior-2519','measured-2519') else 'GR00T'
    draw.text((26,17),policy_label+'    /    '+title,fill=white,font=font(29,True))
    draw.rounded_rectangle((886,16,1252,60),10,fill='#443422')
    draw.text((1069,38),'RESTORED START   /   LOCAL TEST',font=font(17,True),fill=amber,anchor='mm')
    split='Development' if dev else 'Training'
    draw.text((27,63),f"{split} episode {ep}     /     Start {start}     /     {meta['variant']}     /     Live simulation at 1x",font=font(20),fill=muted)
    draw.text((28,110),'HEAD CAMERA',font=font(17,True),fill=accent)
    draw.text((764,110),side.upper()+' WRIST',font=font(17,True),fill=accent)
    draw.rounded_rectangle((763,644,1252,687),7,fill='#172a37')
    draw.line((28,706,1252,706),fill='#34505f',width=2)
    notice='One learned policy from this state onward. This trial does not count toward an end-to-end score.'
    if meta['probe']=='carry':
        notice='The test starts with the sponge already held. Contact solver and actuator state could not be restored.'
    if meta['probe']=='closure':
        notice='The test starts with the replacement already seated. This trial measures lid return only.'
    draw.text((28,755),notice,fill=muted,font=font(20))
    small=font(19);bold=font(19,True)
    try:
        for i,k in enumerate(t):
            frame=ground.copy()
            frame.paste(Image.fromarray(head[i]).resize((720,540),Image.Resampling.LANCZOS),(28,145))
            frame.paste(Image.fromarray(wrist[i]).resize((490,490),Image.Resampling.LANCZOS),(763,145))
            draw=ImageDraw.Draw(frame)
            draw.text((780,654),f'Measured {side} gripper',font=small,fill=muted)
            draw.text((1235,654),f'{q[k]:.2f} rad',font=bold,fill=white,anchor='ra')
            draw.line((28,706,28+round(1224*k/shown_steps),706),fill=accent,width=4)
            draw.text((28,718),f'{k/50:05.2f} s',font=bold,fill=white)
            name='Sponge' if sponge else 'Replacement'
            draw.text((180,718),f'{name} height change   {up[k]:+.0f} mm',font=bold,fill=white)
            draw.text((670,718),f'Hinge   {hinge[k]:.1f}°',font=bold,fill=white)
            if sponge:
                label={1:'yes',0:'no',-1:'unavailable'}[int(d['pair_contact'][k])]
                draw.text((1252,718),f'Sponge–chamber contact   {label}',font=small,fill=white,anchor='ra')
            else:
                error=np.linalg.norm(xyz[k]-np.asarray(summary['physical']['replacement_target_xyz']))*1000.
                draw.text((1252,718),f'Placement error   {error:.0f} mm',font=small,fill=white,anchor='ra')
            if i in (0,len(t)//2):frame.save(OUT/job/f'{index}-video-frame-{i}.jpg',quality=90)
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        assert proc.wait(timeout=90)==0
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'stream=codec_name,pix_fmt,r_frame_rate,nb_frames,width,height,duration','-of','json',str(tmp)]))['streams'][0]
    assert probe['codec_name']=='h264' and probe['pix_fmt']=='yuv420p' and int(probe['nb_frames'])==2*len(t)
    assert abs(float(probe['duration'])-shown_steps/50)<.01
    tmp.replace(dest)
    emit(OUT/job/f'{index}-video.json',dict(video=str(dest),probe=probe,sha256=sha(dest),
        source_sha256=summary['hashes'],origin=meta,source_ticks=t,
        timing='Each panel and measurement uses the same live simulator observation before action k. 50 Hz, sample every 4 ticks, encoded at 25 fps with each source frame twice.'))
    print(dest,probe,flush=True)
if __name__=='__main__':compose(sys.argv[1],sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 and sys.argv[4]!='all' else None,sys.argv[5] if len(sys.argv)>5 else ROOT.name)

