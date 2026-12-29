"""Compare old and new test footage starting at each scored sponge lift."""
from pathlib import Path
import json,subprocess as sp
from generalist_report import O
def main():
    data=json.loads((O/'GalBot-integrated.json').read_text())
    out=O/'GalBot-101426-matched.mp4'
    cmd=['ffmpeg','-hide_banner','-v','error','-nostdin','-y']
    navy='0x091725';mint='0x73e1ca';white='0xf4f8fc';dim='0xc4d2e1';gold='0xffd28a'
    def label(s,x,y,n=18,c=white,cond=''):
        return f",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{s}':x={x}:y={y}:fontsize={n}:fontcolor={c}"+cond
    panels=[]
    for row in data['rows'][:2]:
        for key in ['previous','current']:
            r=row[key]
            assert not r['flags']
            d=Path(r['summary']).parent
            src,=d.glob('run/episodes/*/env_0000/episode_000000/first_person_camera_rgb.mp4')
            hit=r['events']['4a_sponge_picked_up']
            start=hit-1.
            stop=(r['steps']/50-start)/4.
            k=len(panels)
            cmd+=['-threads','1','-ss',str(start),'-i',src]
            canvas=f'[{k}:v]setpts=(PTS-STARTPTS)/4,fps=25,scale=512:384,pad=536:482:12:51:color={navy},tpad=stop_mode=clone:stop_duration=19'
            name='Previous' if key=='previous' else 'New hybrid'
            canvas+=label(f"{name}   /   {row['start']}",12,15,21,dim if key=='previous' else mint)
            canvas+=label(f"Final   {r['score']}/13",385,16,19)
            events=sorted((v,n) for n,v in r['events'].items() if n.startswith('4'))
            assert events[0][1]=='4a_sponge_picked_up'
            timeline=[(0.,'Lifting sponge',4)]+[((t-start)/4.,name,i+5) for i,(t,name) in enumerate(events)]
            for i,(t,n,pts) in enumerate(timeline):
                until=timeline[i+1][0] if i+1<len(timeline) else stop
                action={'4a_sponge_picked_up':'Sponge lifted','4b_wipe_floor':'Floor credited','4b_wipe_wall_y_neg':'Wall -Y credited','4b_wipe_wall_x_neg':'Wall -X credited'}.get(n,n)
                canvas+=label(f'{pts}/13     {action}',13,448,18,mint if pts>=6 else dim,f":enable='gte(t,{t})*lt(t,{until})'")
            end='Carry stalled' if 'transport' in r['reason'] else 'Lateral drift' if 'drift' in r['reason'] else 'Run ended'
            canvas+=label(f'{r["score"]}/13     {end}   /   final frame',13,448,18,gold,f":enable='gte(t,{stop})'")
            panels.append(canvas+f',trim=duration=17.9,setpts=PTS-STARTPTS,setsar=1[p{k}]')
    filt=';'.join(panels)+';[p0][p1][p2][p3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,pad=1072:1024:0:60:color='+navy
    filt+=label('GalBot    /    Same starts, aligned at sponge lift',12,18,23)
    filt+=label('4x    ·    simulation',856,20,18,dim)+'[o]'
    temp=out.with_suffix('.part.mp4')
    cmd+=['-filter_complex_threads','2','-filter_complex',filt,'-map','[o]','-an','-threads','3','-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-preset','veryfast','-movflags','+faststart',temp]
    sp.run(cmd,check=True,timeout=300)
    seconds=float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',temp]))
    assert abs(seconds-17.9)<.1,seconds
    temp.replace(out)
    print(out,seconds)
if __name__=='__main__':main()
