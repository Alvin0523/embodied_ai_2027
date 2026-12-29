"""Render the official aligned head and wrist recordings with post-run times."""
from pathlib import Path
import json,sys,subprocess as sp
from generalist_report import O,read
def render(path,speed=3,lo=0.,hi=None):
    d=Path(path)
    s=read(d/'summary.json')
    native=s.get('controller')=='model-only'
    packed='archive_sha256'in s
    if packed:
        from feedback_package_report import ledger,BASE
        part,index=s['name'].split('-')
        assert d.resolve()==(BASE/s['tag']/s['name']).resolve()
        audit=ledger(s['tag'],part)[int(index)]
        assert audit['status']=='verified' and audit['score']==s['score']
        assert s['steps']==s['raw_steps'] and s['events']==s['raw_events']
        s.update(scene=s['seed'],family='packaged',rate=50)
    else:
        assert not s['assisted'] and s['rate']==50
    if native:
        assert s['max_command_difference']<1e-5 and s['prompts']==1 and s['variant'].startswith('galbot-')
    else:assert s['family']in ('hybrid','packaged','finger_pilot','shaft_pilot','vertical_pilot','recovery_pilot','contact_validation')
    end=s['steps']/50.
    hi=end if hi is None else min(hi,end)
    assert 0<=lo<hi and speed in (1,2,3,4,5)
    ev=next((d if packed else d/'run').glob('episodes/*/env_0000/episode_000000/events.jsonl'))
    hits={}; n=0
    for line in ev.open():
        r=json.loads(line)
        if r['type']=='action':n+=1
        if r['type']=='score_point':hits[r['point']]=r['sim_time_s']
    assert hits==s['events'] and len(hits)==s['score'] and n==s['steps']
    out=O/f"GalBot-hybrid-{d.parent.name}-{d.name}-{int(lo*50)}-{int(hi*50)}-{speed}x.mp4"
    if packed:
        out=O/f"GalBot-{s['tag']}-{s['name']}-{s['seed']}-{int(lo*50)}-{int(hi*50)}-{speed}x.mp4"
    if native:
        out=O/f"GalBot-GR00T-{d.parents[1].name}-{d.parent.name}-{d.name}-{int(lo*50)}-{int(hi*50)}-{speed}x.mp4"
    temp=out.with_suffix('.part.mp4')
    cmd=['ffmpeg','-nostdin','-hide_banner','-v','error','-y']
    for view in ('first_person','right_hand','left_hand'):
        v=ev.parent/(view+'_camera_rgb.mp4')
        duration=float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',v]))
        assert abs(duration-end)<.08
        cmd+=['-threads','1','-ss',str(lo),'-t',str(hi-lo),'-i',v]
    names=['Lid lifted','Lid stable','Old part lifted','Part packed','Sponge picked up','Wall -X','Wall +X','Wall -Y','Wall +Y','Floor','Replacement lifted','Replacement seated','Lid closed']
    keys=['1a_lid_lifted_1cm','1b_lid_stable_open','2_part_lifted_1cm','3_part_in_box_stable',
          '4a_sponge_picked_up','4b_wipe_wall_x_neg','4b_wipe_wall_x_pos','4b_wipe_wall_y_neg',
          '4b_wipe_wall_y_pos','4b_wipe_floor','5a_new_part_lifted_1cm','5b_new_part_placed_stable',
          '6_lid_closed_stable']
    assert len(keys)==len(names) and set(hits)<=set(keys)
    labels=dict(zip(keys,names))
    bg='0x0c1721';ink='0xe8f0f4';teal='0x63e2be';gray='0x9eb5c6'
    canvas=f'[0:v]pad=928:630:12:72:color={bg}[h];[1:v]scale=224:224[r];[2:v]scale=224:224[l];[h][l]overlay=682:72:shortest=1[p];[p][r]overlay=682:328:shortest=1'
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    def title(t,x,y,n,c,conds=''):
        return f",drawtext=fontfile={font}:text='{t}':fontsize={n}:fontcolor={c}:x={x}:y={y}"+conds
    canvas+=title('GR00T   /   model only' if native else f"GalBot   /   {s['tag']}" if packed else 'GalBot   /   Hybrid',13,21,21 if native or packed else 25,ink)
    canvas+=title(f"Start {s['scene']}    ·    {speed}x    ·    {hi-lo:.1f} s {'episode' if s['complete'] else 'preview'}",291,25,19,gray)
    canvas+=title('Left wrist',687,47,15,ink)+title('Right wrist',687,303,15,ink)
    # The simulator awards the final point at termination, after the last
    # exposure. Keep the actual final frame visible to show that event.
    hold=1.6 if hi==end and s['complete'] and len(hits)==13 else 0.
    if hold:canvas+=f',tpad=stop_mode=clone:stop_duration={hold*speed}'
    ordered=[(0.,'Approach')]+[(t,labels[k]) for k,t in sorted(hits.items(),key=lambda item:item[1])]
    for i,(start,label) in enumerate(ordered):
        stop=ordered[i+1][0] if i+1<len(ordered) else end+.05+hold*speed
        if stop<=lo or start>=hi+hold*speed:continue
        active=f":enable='gte(t,{max(0,start-lo)})*lt(t,{stop-lo})'"
        canvas+=title(f"{i} / 13    {label}",16,579,23,teal,active)
        canvas+=title(f"{start:.2f} s",471,581,20,gray,active)
    canvas+=title('From reset' if lo==0 else 'Excerpt',687,581,18,ink,f":enable='lt(t,{hi-lo})'" if hold else '')
    if hold:canvas+=title('Final result',687,581,18,ink,f":enable='gte(t,{hi-lo})'")
    canvas+=f',setpts=PTS/{speed},fps=25[o]'
    cmd+=['-filter_complex_threads','1','-filter_complex',canvas,'-map','[o]','-an','-threads','3','-c:v','libx264','-preset','veryfast','-crf','18','-movflags','+faststart','-pix_fmt','yuv420p',temp]
    sp.run(cmd,check=True,timeout=210)
    duration=float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',temp]))
    assert abs(duration-(hi-lo)/speed-hold)<.12
    temp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(dict(source=str(d.resolve()),lo=lo,hi=hi,speed=speed,video_seconds=duration,final_hold_seconds=hold,summary=s),indent=2))
    print(out)
if __name__=='__main__':
    render(sys.argv[1],int(sys.argv[2]),*map(float,sys.argv[3:]))
