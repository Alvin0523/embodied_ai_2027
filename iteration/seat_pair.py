"""Pair RGB recordings at the release command. No synthesized frames or policy changes."""
from wipe_next import read,atomic,note,O,st,S,Path,queue,stamp,alive,time
import subprocess,sys
P=Path('out/recheck/seat-pilot')
def render(pair,assisted,side=False):
    base=Path("out/recheck/seat-side") if side else P
    duration=13.0 if side else 8.2
    args=[];filters=[]
    for i,k in enumerate(pair):
        c,j=k.split('-')
        if assisted:
            p=next(base.glob(k+'-*/result.json'));r=read(p);t=r['release'];scene=r['seed'];ok=r['actual']
        else:
            p=next((S/st(int(c[1:]))).glob(j+'-*/summary.json'));r=read(p);t=r['release_tick']/50.;scene=r['scene_seed'];ok=r['scores'].get('3_part_in_box_stable',-1)>t
        for cam in ['first_person','right_hand']:
            file=next(p.parent.rglob(cam+'_camera_rgb.mp4'))
            args.extend(['-threads','1','-ss',str(t-1.6),'-t',str(duration),'-i',str(file)])
        filters.extend([f'[{2*i}:v]fps=25,scale=640:480,setsar=1[h{i}]',f'[{2*i+1}:v]fps=25,scale=480:480,setsar=1[w{i}]'])
        line=[f'[h{i}][w{i}]hstack,pad=1144:548:12:56:color=0x101E2A']
        def text(msg,x,size,color,when='1'):
            line.append(f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{msg}':x={x}:y=16:fontsize={size}:fontcolor=0x{color}:enable='{when}'")
        text(('Assisted' if assisted else 'Autonomous')+'   '+str(scene),14,21,'F3F8FB')
        text('Confirmed placement' if ok else 'No placement credit',265,21,'85E7AF' if ok else 'FFB08C')
        text('Head',566,19,'BBBBCC')
        text('Right wrist',670,19,'BBBBCC')
        text('Approach',850,21,'D8E3F0','lt(t,1.6)')
        text('Release command',850,21,'FCD778','between(t,1.6,2.28)')
        text('Withdrawing',850,21,'D8E3F0','gt(t,2.28)*lt(t,3.6)')
        text('Inspect tray' if assisted else 'Waiting for check',850,21,'D8E3F0','gte(t,3.6)*lt(t,8.4)' if side else 'gte(t,3.6)')
        if side:text('Second angle',850,21,'FCD778','gte(t,8.4)')
        filters.append(','.join(line)+f'[row{i}]')
    filters.append('[row0][row1]vstack=shortest=1[out]')
    dest=O/('GalBot-'+(('A14-' if side else 'A13-')+pair[0] if assisted else 'placement-and-miss')+'.mp4')
    tmp=dest.with_suffix('.pending.mp4')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y',*args,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=120)
    actual_duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)]))
    assert abs(actual_duration-duration)<=.1,actual_duration
    tmp.replace(dest)
    note(('side-clip-' if side else 'view-clip-')+pair[0]+str(assisted),f'[Release comparison]({dest}) for {pair}, synchronized at gripper opening. Recorded simulator views at 1x. Assisted camera study = {assisted}. Labels describe each whole rollout.')
    return dest
def follow(side=False):
    base=Path('out/recheck/seat-side') if side else P
    pairs=[('C54-10','C54-6'),('C53-4','C55-7')]
    job=(base/'job.id').read_text().strip()
    while alive():
        msg=['# A13 camera videos','',stamp()+' · [Images and status](GalBot-inspection.md) · [Original comparison](GalBot-placement-and-miss.mp4)','',
             'These are assisted view checks. Replay ends two seconds after the release command. The robot then keeps its fingers open and aims the wrist camera at the estimated tray center. The labels describe the full replay.']
        if side:msg=['# A14 two-angle inspection videos','',stamp()+' · [Trial results](GalBot-side-views.md) · [First view only](GalBot-inspection-clips.md)','','These are assisted tests with recorded commands until two seconds after release. At 8.4 seconds in each video the robot starts its move toward a second viewing angle. Placements are labeled by simulator credit in that replay.']
        count=0
        for pair in pairs:
            path=O/(('GalBot-A14-' if side else 'GalBot-A13-')+pair[0]+'.mp4')
            if not path.exists() and all(next(base.glob(k+'-*/result.json'),None) for k in pair):render(pair,True,side)
            if path.exists():
                msg.extend(['',f'[{pair[0]} and {pair[1]}]({path.name})']);count+=1
            else:msg.extend(['',pair[0]+' and '+pair[1]+' are pending.'])
        atomic(O/('GalBot-side-clips.md' if side else 'GalBot-inspection-clips.md'),'\n'.join(msg)+'\n')
        if count==2:return
        if not any(j[0].split('_')[0]==job for j in queue()):
            if len(list(base.glob('*/result.json')))==4:continue
            return
        time.sleep(22)
if __name__=='__main__':
    if sys.argv[1] in ('follow','side'):follow(sys.argv[1]=='side')
    else:print(render(('C54-10','C54-6'),False))
