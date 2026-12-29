"""Review clip for a randomized pilot. Uses only recorded cameras and post-run labels."""
from pathlib import Path
import sys,subprocess as sp
from feedback_residual_report import training,group,H,read,O,LABEL,json

def movie(pair):
    rows=training()
    a,b=next(p for p in group(rows)if p[0]['pair']==pair)
    assert a['scene']==b['scene']and a['status']==b['status']=='decision'
    output=O/f"GalBot-RL-pair-{a['scene']}.mp4"
    parts=[]
    manifest=[]
    cmd=['ffmpeg','-hide_banner','-nostdin','-v','error','-y']
    navy='0x101c2b';mint='0x83f6d2';gold='0xffd891';gray='0xbacbdb';white='0xf4f9ff'
    def label(value,x,y,n=18,color=white,when=''):
        return f",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{value}':x={x}:y={y}:fontsize={n}:fontcolor={color}"+when
    before=max((r['touch']-r['tick'])/50 for r in (a,b))+1.
    duration=before+3.6
    for i,r in enumerate((a,b)):
        job,k=r['key'].split('_')
        directory=H/('rl-wall-a'if pair<12 else'rl-wall-b')/job/k
        s=read(directory/'summary.json')
        assert r['assigned']==i and s['learning_draw']==i and s['training_only']
        assert not(s['assisted']or s['premature']or s['unsupported'])
        e,=directory.glob('run/episodes/*/env_0000/episode_000000/events.jsonl')
        start=(r['touch']/50)-before
        stop=s['steps']/50
        hand_at=r['tick']/50-start
        hit=s['events'].get(LABEL)
        assert start>0 and 0<=hand_at<=before
        fps=50
        for v in ['first_person','right_hand']:
            video=e.parent/(v+'_camera_rgb.mp4')
            spec=sp.check_output(['ffprobe','-v','error','-show_entries','stream=avg_frame_rate,duration','-of','json',video])
            meta=json.loads(spec)['streams'][0]
            assert meta['avg_frame_rate']=='50/1'and abs(float(meta['duration'])-stop)<.04
            cmd+=['-threads','1','-ss',f'{start:.4f}','-t',f'{duration:.4f}','-i',video]
        c=mint if i else gold
        panel=f'[{2*i}:v]setpts=PTS-STARTPTS,scale=560:420,pad=592:784:16:86:color={navy},tpad=stop_mode=clone:stop_duration=6[a{i}];[{2*i+1}:v]setpts=PTS-STARTPTS,scale=216:216,tpad=stop_mode=clone:stop_duration=6[b{i}];[a{i}][b{i}]overlay=16:522:shortest=1'
        panel+=label('A    Original approach'if i==0 else'B    Sideways correction',16,12,23,c)
        panel+=label(f"Training pair   /   start {r['scene']}   /   +Y wall",16,49,17,gray)
        panel+=label('Right wrist',16,749,15,gray)
        panel+=label(f"Target shift    {r['delivered_mm']:.1f} mm",252,528,19,white,":enable='gte(t,"+str(hand_at)+")'")
        panel+=label('Tip travel to contact',252,566,17,gray,":enable='gte(t,"+str(before)+")'")
        panel+=label(f"{r['dx_mm']:+.1f} mm in X",252,593,24,c,":enable='gte(t,"+str(before)+")'")
        panel+=label('Approaching',252,644,20,gray,":enable='lt(t,"+str(before)+")'")
        if hit is not None:
            assert before-.4<hit-start<duration
            panel+=label('Wall credited',252,644,20,mint,":enable='gte(t,"+str(hit-start)+")'")
        if r['clear']:
            panel+=label('Clear withdrawal',252,680,19,mint,":enable='gte(t,"+str(stop-start)+")'")
        if hit is None:panel+=label('Wall missed',252,644,20,gold,":enable='gte(t,"+str(stop-start)+")'")
        panel+=label('Contact aligned   /   1x',252,749,15,gray)
        parts.append(panel+f',fps=25,trim=duration={duration:.3f},setpts=PTS-STARTPTS,setsar=1[p{i}]')
        manifest.append(dict(source=str(e),crop=start,duration=duration,contact=before,
                   decision=hand_at,event=hit,stop=stop,record=r))
    tmp=output.with_suffix('.tmp.mp4')
    cmd+=['-filter_complex_threads','1','-filter_complex',';'.join(parts)+';[p0][p1]hstack=inputs=2[o]','-map','[o]',
            '-an','-threads','3','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-preset','veryfast','-movflags','+faststart',tmp]
    sp.run(cmd,check=True,timeout=100)
    seconds=float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',tmp]))
    assert abs(seconds-duration)<.1
    tmp.replace(output)
    output.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
    print(output,seconds,before)
if __name__=='__main__':movie(int(sys.argv[1]))
