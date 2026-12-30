"""Publish private, local status tables and short, labelled autonomous clips."""
from sponge_audit import annotate,candidate
from confirm_watch import S,O,stamp,queue,deadline,stopped,read
from pathlib import Path
import datetime as dt,os,sys,subprocess,fcntl,time,json,traceback
F=Path('out/finish')
BASE='GalBot-hourly'
zone=dt.timezone(dt.timedelta(hours=8))
def atomic(p,data):
    tmp=p.with_name('.'+p.name+'.tmp')
    tmp.write_bytes(data if isinstance(data,bytes) else data.encode())
    tmp.replace(p)
def load_rows():
    trials={}
    for p in sorted(S.glob('guardedC[0-9][0-9]/*/summary.json')):
        r=read(p)
        if 'carry_pair' not in r or r.get('assisted') or (r['steps']!=r['limit'] and not r['complete']):continue
        annotate(r,p.parent)
        r['ts']=p.stat().st_mtime
        r['batch']=r['stage'][-3:]
        trials[r['batch'],r['k']]=r
    return list(trials.values())
def packed(v):
    t=v.get('release_tick')
    return t is not None and not v.get('premature') and not v.get('grip_lost') and v['scores'].get('3_part_in_box_stable',-1)>=t/50
def stats(a):
    return [len(a),sum('1b_lid_stable_open' in r['scores'] for r in a),sum(r.get('carry_tick') is not None for r in a),sum(bool(r.get('grip_lost')) for r in a),sum(r.get('release_tick') is not None for r in a),sum(packed(r) for r in a),sum(packed(r) and candidate(r) for r in a)]
def clip(a,now):
    options=[]
    for v in a:
        if v['batch']<'C14' or v.get('premature') or v.get('premature_sponge') or v.get('carry_tick') is None:continue
        p=O/("GalBot-"+v['stage']+'-'+str(v['k'])+'.mp4')
        if p.exists():
            rank=(packed(v) and candidate(v),packed(v),v.get('release_tick') is not None,not v.get('grip_lost'),v['ts']>now-3600,v['ts'])
            options.append((rank,p,v))
    if not options:return 'No autonomous carry clip available',None
    rank,p,v=max(options,key=lambda item:item[0])
    ident=f"{v['batch']}-{v['k']}"
    out=O/(BASE+'.mp4')
    key=F/'hourly-video.key'
    if not out.exists() or not key.exists() or key.read_text()!=p.name:
        focus=(v.get('release_tick') or v['carry_tick'])/100
        start=max(0.,min(focus-1.4,v['steps']/100-5.))
        tmp=O/(BASE+'.working.mp4')
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-threads','2','-ss',str(start),'-i',str(p),'-t','10','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True,timeout=50)
        duration=float(subprocess.check_output(['ffprobe','-v','error','-of','csv=p=0','-show_entries','format=duration',str(tmp)],text=True))
        assert 0<duration<=10.1
        tmp.replace(out);atomic(key,p.name)
    outcome='sponge hold candidate' if rank[0] else 'stable placement' if packed(v) else 'detected loss' if v.get('grip_lost') else 'release without box point' if v.get('release_tick') else 'carry without release'
    return f"{ident}   /   {outcome}   /   {'recent' if v['ts']>now-3600 else 'earlier footage'}   /   2x",p.name
def render(rows,header,activity,caption):
    filters=[]
    def txt(s,x,y,sz=23,col='E6EFF5',b=False):
        font='/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf'
        text=str(s).replace(':',r'\:').replace("'","")
        filters.append(f"drawtext=fontfile={font}:text='{text}':x={x}:y={y}:fontsize={sz}:fontcolor=0x{col}:expansion=none")
    txt('GalBot   /   From reset',32,23,31,'F3F8FD',True);txt(header,818,30,21,'9BC1D5')
    txt(activity,33,81,22,'80E5C9',True)
    xs=[32,303,410,535,657,772,922,1057]
    for i,row in enumerate(rows):
        y=134+i*52
        filters.append(f'drawbox=x=28:y={y-12}:w=1100:h=1:color=0x304859:t=fill')
        for x,cell in zip(xs,row):txt(cell,x,y,20 if not i else 24,'A4BDCF' if not i else 'E8F1F8',bool(i==1))
    txt('Clip     '+caption,32,356,21,'FFD394',True)
    txt('Lid = stable opening. Carry = controller handoff. Packed = stable box score after release.',32,401,19,'B1C8DC')
    tmp=O/(BASE+'.tmp.png')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-f','lavfi','-i','color=c=0x0F1D2A:s=1160x442','-vf',','.join(filters),'-frames:v','1','-threads','1',str(tmp)],check=True,timeout=20)
    tmp.replace(O/(BASE+'.png'))
def update():
    now=time.time();a=load_rows()
    jobs=[j for j in queue() if j[1].startswith(('ct-check-guardedC','ct-shared-start','wipe-','tray-','aim-train','carry-fit'))]
    running=sum(j[-1] for j in jobs if j[2]=='RUNNING')
    waiting=sum(j[2]=='PENDING' for j in jobs)
    names=sorted({j[1].replace('ct-check-guarded','') for j in jobs})
    batch=max(a,key=lambda v:v['ts'])['batch']
    scope=[v for v in a if v['batch']>='C14']
    recent=[v for v in a if now-3600<v['ts']<=now]
    rows=[['Autonomous','Trials','Lid','Carry','Lost','Release','Packed','Hold?'],
          ['Last 60 minutes',*stats(recent)],[batch+' results',*stats([v for v in a if v['batch']==batch])],['Since C14',*stats(scope)]]
    cap,source=clip(a,now)
    state=', '.join(names) if names else ('Study complete' if (Path('out/carry')/'FINISHED').exists() else 'Between jobs or paused')
    if stopped() or any((d/'STOP').exists() for d in (F,Path('out/carry'))):state='Stop or deadline reached'
    status=f'{state}     /     {running} GalBot GPUs running     /     {waiting} tasks pending'
    header=stamp(); render(rows,header,status,cap)
    obj=dict(updated=header,unix_time=now,activity=status,table=rows,clip=cap,source=source,early_permits_last_hour=sum(bool(v.get('premature') or v.get('premature_sponge')) for v in recent))
    assisted={}
    for f in sorted((F/'assisted').glob('a[0-9]*-*/summary.json')):
        v=annotate(read(f),f.parent)
        if not v.get('plausible_start'):continue
        label=f.parent.name.split('-')[0].upper()
        assisted.setdefault(label,[]).append(v)
    obj['assisted']={k:[len(w),sum(packed(v) for v in w),sum(v.get('permit') is not None for v in w),sum(v.get('next_grip') is not None for v in w),sum(packed(v) and candidate(v) for v in w),sum(bool(v.get('early')) for v in w)] for k,w in assisted.items()}
    obj['assisted_sponge_points']={k:sum('4a_sponge_picked_up' in v['scores'] for v in w) for k,w in assisted.items()}
    report=O/'GalBot-multiview.json'
    if report.exists():
        item=read(report)
        obj['multiview']=dict(updated=item['updated'],completed=len(item['records']),early=item['early'],matched=item['matched'])
    from wipe_status import wipe_status
    wipe_md,obj['wiping']=wipe_status()
    atomic(O/(BASE+'.json'),json.dumps(obj,indent=2))
    md=['# GalBot progress · '+header,'',status,'']
    md+=['[Pickup comparison](GalBot-intent-reset.md) · [Matched assisted starts](GalBot-shared-start.md) · [Side by side](GalBot-pickup-6841.mp4) · [Floor withdrawal](GalBot-w12-0.mp4)','']
    for i,row in enumerate(rows):
        md.append('| '+' | '.join(map(str,row))+' |')
        if i==0:md.append('|'+'---|'*len(row))
    md+=['','Only completed autonomous previews count. Lost means a detected slip. Packed requires the simulator box event after release. Last hour and since C14 may overlap.','']
    md+=[f"Early pickup or sponge permissions in the last hour across autonomous trials were {obj['early_permits_last_hour']}.",'','| Assisted | Valid starts | Packed | Next permit | Next close | Hold candidate | Early |','|---|---|---|---|---|---|---|']
    for name,counts in sorted(obj['assisted'].items(),key=lambda item:int(item[0][1:]))[-3:]:
        md.append('| '+name+' | '+' | '.join(map(str,counts))+' |')
    md+=['','Hold candidates require a box point, permission, closure, sponge point and six raised, loaded gripper readings. Check the video for retention. Raw sponge points alone only require a 1 cm rise.','', 'Raw assisted sponge points by batch are '+', '.join(k+' '+str(n) for k,n in obj['assisted_sponge_points'].items())+'.','', 'Assisted trials repeat recorded commands until handoff. Shared starts are counted as repeated tests. These results are excluded from the autonomous table.','']
    md+=wipe_md
    if 'multiview' in obj:
        mv=obj['multiview']
        md+=[f"## Matched pickup checks · {mv['updated']}","",
            f"{mv['completed']}/21 assisted checks complete. The table counts only starts where all three trials passed the handoff checks. Early permissions across all completed checks were {mv['early']}.","",
            "| Assisted method | Starts | Permission | Close | 1 cm | Hold candidate |","|---|---:|---:|---:|---:|---:|"]
        for name,title in [('wrist','Existing wrist'),('direct','Three cameras'),('paired','Future prediction')]:
            md.append('| '+title+' | '+' | '.join(map(str,mv['matched'][name]))+' |')
        md+=['', 'These checks replay the approach and lid opening. The part must rise after closure and remain in a raised, loaded hand for eight readings. The camera view needs separate review.','',
             f'[All matched pickup trials]({O}/GalBot-multiview.md)','']
        if (O/'GalBot-pickup-2963.mp4').exists():
            md+=[f'[Watch start 2963 with all three methods]({O}/GalBot-pickup-2963.mp4)','']
    if (O/'GalBot-sponge-audit.mp4').exists():md+=[f'[A6 assisted trial showing a sponge score without a hold]({O}/GalBot-sponge-audit.mp4)','']
    if (O/'GalBot-release-a5-2.mp4').exists():md+=[f'[Assisted placement clip from C16 trial 0]({O}/GalBot-release-a5-2.mp4)','']
    if source:md+=[f'[{cap}]({O/source})','',f'![Autonomous clip]({O}/{BASE}.mp4)','']
    md+=[f'[Trial records]({O}/GalBot-tray.html) · [Decision log]({O.parent}/log.md)']
    atomic(O/(BASE+'.md'),'\n'.join(md)+'\n')
    at=dt.datetime.fromtimestamp(now,zone)
    directory=O/'hourly';directory.mkdir(exist_ok=True)
    name=at.strftime('%Y%m%d-%H')
    if at.minute in (28,29,30) or '--once' in sys.argv:
        atomic(directory/(name+'.json'),json.dumps(obj,indent=2))
        atomic(directory/(name+'.png'),(O/(BASE+'.png')).read_bytes())
    print(header,status,rows[1],cap,flush=True)
if __name__=='__main__':
    lock=open(F/'hourly.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:update()
        except Exception:
            traceback.print_exc()
            if '--once' in sys.argv:raise
        if '--once' in sys.argv or stopped() or any((d/'STOP').exists() for d in (F,Path('out/carry'))):break
        time.sleep(55)
