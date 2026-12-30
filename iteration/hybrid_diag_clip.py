"""Render explicitly assisted continuations. Never include the preset actions."""
from pathlib import Path
import json,sys,subprocess as sp
from generalist_report import O,read
def render(path,speed=3,lo=0.,hi=None):
    d=Path(path)
    s=read(d/'diagnostic.json')
    assert s['assisted'] and s['usable_diagnostic'] and not s['eligible_for_autonomous_metrics']
    assert lo>=s['branch_tick']/50.
    end=s['accepted_steps']/50.
    hi=end if hi is None else min(hi,end)
    assert 0<=lo<hi and speed in (1,2,3,4,5)
    ev=next((d/'run').glob('episodes/*/env_0000/episode_000000/events.jsonl'))
    hits={}; n=0
    for line in ev.open():
        r=json.loads(line)
        if r['type']=='action':n+=1
        if r['type']=='score_point':hits[r['point']]=r['sim_time_s']
    assert n==s['accepted_steps']
    clean={x['contact']:x for x in s['offline_contacts'] if x['complete_support']}
    assert all(hits[k]==x['simulator_seconds'] for k,x in clean.items())
    out=O/f"GalBot-assisted-{d.parent.name}-{d.name}-{int(lo*50)}-{int(hi*50)}-{speed}x.mp4"
    temp=out.with_suffix('.part.mp4')
    cmd=['ffmpeg','-nostdin','-hide_banner','-v','error','-y']
    for view in ('first_person','right_hand','left_hand'):
        v=ev.parent/(view+'_camera_rgb.mp4')
        duration=float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',v]))
        assert abs(duration-end)<.08
        cmd+=['-threads','1','-ss',str(lo),'-t',str(hi-lo),'-i',v]
    labels={'4b_wipe_wall_x_neg':'Wall -X contact','4b_wipe_wall_x_pos':'Wall +X contact',
            '4b_wipe_wall_y_neg':'Wall -Y contact','4b_wipe_wall_y_pos':'Wall +Y contact','4b_wipe_floor':'Floor contact'}
    bg='0x0c1721';ink='0xe8f0f4';teal='0x63e2be';gray='0x9eb5c6'
    canvas=f'[0:v]pad=928:630:12:72:color={bg}[h];[1:v]scale=224:224[r];[2:v]scale=224:224[l];[h][l]overlay=682:72:shortest=1[p];[p][r]overlay=682:328:shortest=1'
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    def title(t,x,y,n,c,conds=''):
        return f",drawtext=fontfile={font}:text='{t}':fontsize={n}:fontcolor={c}:x={x}:y={y}"+conds
    canvas+=title('Assisted wipe test',13,21,25,'0xffc678')
    canvas+=title(f"Live control after {s['branch_tick']/50:.2f} s    ·    {speed}x",292,25,18,ink)
    canvas+=title('Left wrist',687,47,15,ink)+title('Right wrist',687,303,15,ink)
    ordered=[(s['branch_tick']/50.,'Live sponge control')]+[(hits[k],labels[k]+' verified') for k in sorted(clean,key=hits.get)]
    post=read(d/'diagnostic_control.json').get('downstream')
    if post and post.get('started'):
        import numpy as np
        actions=np.load(d/'diagnostic_commands.npz')['cmd']
        close=actions[:,15]<0
        events=np.flatnonzero(close!=np.r_[False,close[:-1]])
        origin=int(max(t for t in events if t<s['branch_tick']))
        for key,label in [('sponge_release','Sponge release command'),('replacement_grasp','New part grasp command')]:
            if post.get(key) is None:continue
            t=int(post[key])+origin
            if t in events:ordered.append((t/50.,label))
        for key,label in [('5a_new_part_lifted_1cm','New part lift verified'),('5b_new_part_placed_stable','New part seated'),('6_lid_closed_stable','Lid closed')]:
            if key in hits:ordered.append((hits[key],label))
        ordered.sort()
    for i,(start,label) in enumerate(ordered):
        stop=ordered[i+1][0] if i+1<len(ordered) else end+.05
        if stop<=lo or start>=hi:continue
        active=f":enable='gte(t,{max(0,start-lo)})*lt(t,{stop-lo})'"
        canvas+=title(label,16,579,23,teal,active)
        canvas+=title(f"{start:.2f} s",471,581,20,gray,active)
    canvas+=title('Training only',687,581,18,'0xffc678')
    canvas+=f',setpts=PTS/{speed},fps=25[o]'
    cmd+=['-filter_complex_threads','1','-filter_complex',canvas,'-map','[o]','-an','-threads','3','-c:v','libx264','-preset','veryfast','-crf','18','-movflags','+faststart','-pix_fmt','yuv420p',temp]
    sp.run(cmd,check=True,timeout=210)
    duration=float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',temp]))
    assert abs(duration-(hi-lo)/speed)<.12
    temp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(dict(source=str(d.resolve()),lo=lo,hi=hi,speed=speed,video_seconds=duration,summary=s),indent=2))
    print(out)
if __name__=='__main__':
    render(sys.argv[1],int(sys.argv[2]),*map(float,sys.argv[3:]))
