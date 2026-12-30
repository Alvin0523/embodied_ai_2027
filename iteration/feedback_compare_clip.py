"""Post-run camera comparison. All times come from the recorded score log."""
from pathlib import Path
import sys,json,subprocess as sp
from generalist_report import O
def export(group,job,ids):
    base=Path('out/recheck/hybrid')/group/job
    out=O/f'GalBot-{job}-three-wipes.mp4'
    cmd=['ffmpeg','-hide_banner','-v','error','-nostdin','-y']
    manifest=[]
    navy='0x0d1926';mint='0x64e1bf';white='0xecf3f9';dim='0xb7c7d8'
    def label(s,x,y,n=20,c=white,cond=''):
        return f",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{s}':x={x}:y={y}:fontsize={n}:fontcolor={c}"+cond
    panels=[]
    for f in ['x_pos','y_pos']:
        for idx in ids:
            d=base/str(idx)
            s=json.loads((d/'summary.json').read_text())
            assert not (s['assisted'] or s['unsupported'] or s['premature']) and s['verified_sponge'] and s['rate']==50
            e=next((d/'run').glob('episodes/*/env_0000/episode_000000/events.jsonl'))
            h={}
            for row in e.open():
                obj=json.loads(row)
                if obj['type']=='score_point':h[obj['point']]=obj['sim_time_s']
            assert s['events']==h and len(h)==s['score'] and sum(k.startswith('4b_')for k in h)==5
            hit=h['4b_wipe_wall_'+f]
            end=s['steps']/50
            assert hit>5 and hit<end-.5
            manifest.append(dict(source=str(d.resolve()),scene=s['scene'],surface=f,clip_start=hit-5,event_time=hit,score=s['score']))
            k=len(panels)
            for v in ['first_person','right_hand']:
                cmd+=['-threads','1','-ss',str(hit-5),'-t','7.4','-i',e.parent/(v+'_camera_rgb.mp4')]
            canvas=f'[{2*k}:v]setpts=PTS-STARTPTS,scale=416:312,pad=432:608:8:54:color={navy},tpad=stop_mode=clone:stop_duration=2[head{k}];[{2*k+1}:v]setpts=PTS-STARTPTS,scale=168:168,tpad=stop_mode=clone:stop_duration=2[wrist{k}];[head{k}][wrist{k}]overlay=8:382:shortest=1'
            canvas+=label(f"Start {s['scene']}",10,15,23)+label('Wall +X' if f=='x_pos' else 'Wall +Y',300,18,19,dim)
            canvas+=label('Right wrist',190,390,16,dim)+label(f'Final score   {s["score"]}/13',190,422,19)
            canvas+=label('Contact scored',190,473,19,mint,":enable='gte(t,5)'")+label(f'{hit:.2f} sim seconds',190,504,16,dim,":enable='gte(t,5)'")
            canvas+=label('GalBot  /  Hybrid     ·     event aligned     ·     1x',10,575,15,dim)
            panels.append(canvas+f',fps=25,trim=duration=6.3,setpts=PTS-STARTPTS,setsar=1[p{k}]')
    filt=';'.join(panels)+';[p0][p1][p2]hstack=inputs=3[a];[p3][p4][p5]hstack=inputs=3[b];[a][b]concat=n=2:v=1:a=0[o]'
    temp=out.with_suffix('.part.mp4')
    cmd+=['-filter_complex_threads','1','-filter_complex',filt,'-map','[o]','-an','-threads','3','-c:v','libx264','-pix_fmt','yuv420p','-crf','17','-preset','veryfast','-movflags','+faststart',temp]
    sp.run(cmd,check=True,timeout=120)
    seconds=float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',temp]))
    assert abs(seconds-12.6)<.1,seconds
    temp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
    print(out,seconds)
if __name__=='__main__':export(sys.argv[1],sys.argv[2],[0,1,2])
