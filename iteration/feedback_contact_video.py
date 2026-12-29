"""Post-run camera comparison. All times come from the recorded score log."""
from pathlib import Path
import sys,json,subprocess as sp
from generalist_report import O
def export():
    base=Path('out/recheck/hybrid')
    out=O/'GalBot-4150-wall-comparison.mp4'
    ids=['whole-client/101426/0','reserve-margin/101502/0','release-both/101598/1']
    cmd=['ffmpeg','-hide_banner','-v','error','-nostdin','-y']
    manifest=[]
    navy='0x0d1926';mint='0x64e1bf';white='0xecf3f9';dim='0xb7c7d8'
    def label(s,x,y,n=20,c=white,cond=''):
        return f",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{s}':x={x}:y={y}:fontsize={n}:fontcolor={c}"+cond
    panels=[]
    for f,title in [('4b_wipe_wall_x_pos','Wall +X'),('4b_wipe_wall_y_pos','Wall +Y')]:
        for idx in ids:
            d=base/str(idx)
            s=json.loads((d/'summary.json').read_text())
            assert not (s['assisted'] or s['unsupported'] or s['premature']) and s['verified_sponge'] and s['rate']==50
            e=next((d/'run').glob('episodes/*/env_0000/episode_000000/events.jsonl'))
            h={}
            for row in e.open():
                obj=json.loads(row)
                if obj['type']=='score_point':h[obj['point']]=obj['sim_time_s']
            assert s['events']==h and len(h)==s['score'] and s['scene']==4150
            clip=json.loads((d/'handoff.json').read_text())
            phase='exit' if title=='Wall +X' else 'sides_retreat'
            stamp=next(row[0]for row in reversed(clip['wipe'])if row[1]==phase)
            groups=[t[0]for t in clip['wipe'] if t[1]==phase and stamp-t[0]<=240]
            while stamp-4 in groups:stamp-=4
            at=stamp/50.
            begin=at-5.12
            hit=h.get(f)
            if hit is not None:assert begin<hit<at+.22
            assert 0<begin and at+.8<s['steps']/50
            adj=clip['sides'][-1].get('correction',[0.,0.])[0]
            ang=sum(v.get('roll',0.)for v in clip.get('settle_roll',[]))
            manifest.append(dict(source_event=f,source=str(d.resolve()),scene=s['scene'],surface=f,clip_start=begin,
                event_time=hit,score=s['score'],extra_body_x=adj,roll_radians=ang,alignment=phase))
            k=len(panels)
            for v in ['first_person','right_hand']:
                cmd+=['-threads','1','-ss',str(begin),'-t','6.34','-i',e.parent/(v+'_camera_rgb.mp4')]
            canvas=f'[{2*k}:v]setpts=PTS-STARTPTS,scale=416:312,pad=432:608:8:54:color={navy},tpad=stop_mode=clone:stop_duration=2[head{k}];[{2*k+1}:v]setpts=PTS-STARTPTS,scale=164:164,tpad=stop_mode=clone:stop_duration=2[wrist{k}];[head{k}][wrist{k}]overlay=8:382:shortest=1'
            canvas+=label('Start 4150',10,15,22)+label(title,294,15,22)
            tag=['Earlier client','Pilot A','Pilot B'][k%3]
            canvas+=label(tag,190,384,18,dim)+label(f'Final score   {s["score"]}/13',190,415,20)
            stat=f'Roll target   {ang*57.2958:.1f}°' if title=='Wall +X' else f'Extra target   {abs(adj*1000):.0f} mm'
            canvas+=label(stat,190,457,16,white)
            if hit is None:
                canvas+=label('No credit',190,504,19,'0xffb788',":enable='gte(t,5.12)'")
            else:
                canvas+=label('Contact scored',190,504,19,mint,f":enable='gte(t,{hit-begin})'")
            canvas+=label('Right wrist',8,556,14,dim)+label('GalBot   /   wall exit aligned     ·     1x',8,582,15,dim)
            panels.append(canvas+f',fps=25,trim=duration=6.08,setpts=PTS-STARTPTS,setsar=1[p{k}]')
    filt=';'.join(panels)+';[p0][p1][p2]hstack=inputs=3[a];[p3][p4][p5]hstack=inputs=3[b];[a][b]concat=n=2:v=1:a=0[o]'
    temp=out.with_suffix('.part.mp4')
    cmd+=['-filter_complex_threads','1','-filter_complex',filt,'-map','[o]','-an','-threads','3','-c:v','libx264','-pix_fmt','yuv420p','-crf','17','-preset','veryfast','-movflags','+faststart',temp]
    sp.run(cmd,check=True,timeout=120)
    seconds=float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',temp]))
    assert abs(seconds-12.16)<.1,seconds
    temp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
    print(out,seconds)
if __name__=='__main__':export()
