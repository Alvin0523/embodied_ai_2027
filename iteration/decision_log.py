"""Append run evidence to the human decision log, never modify completed entries."""
from confirm_watch import S,O,deadline,stamp,read,stopped
from pathlib import Path
import fcntl,time,datetime as dt,json,hashlib,os,sys,traceback,re
F=Path('out/finish')
LOG=Path('log.md')
DEST=O.parent/'log.md'
ZONE=dt.timezone(dt.timedelta(hours=8))
def when(ts):return dt.datetime.fromtimestamp(ts,ZONE).strftime('%d %b %H:%M SGT')
def link(p,title=None):return f'[{title or p.name}]({p.absolute()})'
def sec(t):return '—' if t is None else f'{t/50:.2f}'
def shown(v):return '—' if v is None else str(v)
def rows(files):
    a={}
    for p in sorted(files):
        if not p.is_file():continue
        v=read(p)
        if 'scores' not in v:continue
        a[v.get('k',v.get('trial'))]=(p,v)
    return [(k,*v) for k,v in sorted(a.items())]
def metrics(a):
    z=[r for k,p,r in a]
    counts=[len(z),sum('1b_lid_stable_open' in v['scores'] for v in z),sum(v.get('permit') is not None for v in z),
        sum(v.get('first_close') is not None for v in z),sum('2_part_lifted_1cm' in v['scores'] for v in z),
        sum(v.get('carry_tick') is not None for v in z),sum(v.get('release_tick') is not None for v in z),
        sum('3_part_in_box_stable' in v['scores'] for v in z),sum('4a_sponge_picked_up' in v['scores'] for v in z),
        sum(bool(v.get('premature') or v.get('premature_sponge')) for v in z)]
    return counts
def details(a,assisted):
    out=['| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for k,p,v in a:
        t=v['scores']
        tags=[]
        if assisted:
            model='F'+str(v['pair'])+' '+v.get('rotation','')
            tags.append('plausible start' if v['plausible_start'] else 'invalid start')
        else:
            model=' '.join(str(q) for q in [v.get('aim',v.get('pickup')),('E' if v.get('event_study') else 'C')+str(v.get('carry_pair')),('F'+str(v['finish_pair']) if 'finish_pair' in v else ''),'extra views' if v.get('extra_lid') else ''] if q)
            if v.get('first_close') is None and '2_part_lifted_1cm' in t:tags.append('lift without close')
            if v.get('aim_vetoes'):tags.append('vetoes '+str(v['aim_vetoes']))
        if v.get('pickup_correction'):model+=' + pickup correction'
        if v.get('rim_control'):model+=' + '+v.get('rotation','rim')
        if 'post_pair' in v:model+=' / post F'+str(v['post_pair'])
        if 'sponge_method' in v:model+=' / '+v['sponge_method']
        if v.get('grip_lost') or v.get('lost'):tags.append('loss detected')
        if v.get('premature') or v.get('premature_sponge') or v.get('early'):tags.append('early permit')
        if v.get('release_tick') is not None and '3_part_in_box_stable' not in t:tags.append('no box point')
        cols=[link(p,str(k)),v.get('ep',v.get('scene_seed')),model,t.get('1b_lid_stable_open'),t.get('2_part_lifted_1cm'),sec(v.get('cut',v.get('carry_tick'))),sec(v.get('release_tick')),t.get('3_part_in_box_stable'),sec(v.get('permit') if assisted else v.get('sponge_permit')),sec(v.get('next_grip',v.get('sponge_close'))),t.get('4a_sponge_picked_up'),', '.join(tags) or '—']
        out.append('| '+' | '.join(map(shown,cols))+' |')
    return '\n'.join(out)
def entries():
    items=[]
    def add(ts,key,title,text):items.append((ts,key,'### '+when(ts)+' · '+title+'\n\n'+text))
    for marker in list(S.glob('*.id'))+list(F.glob('*.id'))+[F/'aim/fit.id']:
        if not marker.is_file():continue
        name=marker.name[:-3]
        if marker.parent==F/'aim':name='aim-fit'
        task=marker.read_text().strip()
        stage=name.split('.')[0]
        assist=marker.parent==F and re.fullmatch(r'a\d+',stage)
        title=('Assisted ' if assist else '')+name
        if marker.parent==S:
            cfg=S/(stage+'.json')
            conf=read(cfg) if cfg.exists() else []
            note=link(cfg,'Configuration') if cfg.exists() else link(marker,'Job record')
            note+=' · '+link(S/stage,'Output directory') if (S/stage).is_dir() else ''
            if conf and isinstance(conf,list) and isinstance(conf[0],dict) and stage.startswith('guardedC'):
                note+=' · '+str(len(conf))+' trial settings'
                variants=sorted(set(r.get('aim','') for r in conf))
                if variants!=['']:note+=' · '+', '.join(variants)
                if 'enable_next' in conf[0]:note+=' · Next grasp '+('enabled' if conf[0]['enable_next'] else 'disabled')
        else:note=link(marker,'Job record')+' · '+link(F/'logs','Logs')
        add(marker.stat().st_mtime,'job-'+str(task),title+' submitted',f'Slurm {task} · {note}')
        if '.retry' in name:continue
        if assist:
            a=rows((F/'assisted').glob(stage+'-*/summary.json'))
            if len(a)!=8:continue
            z=[r for k,p,r in a];valid=[r for r in z if r['plausible_start']]
            nbox=sum(v.get('release_tick') is not None and '3_part_in_box_stable' in v['scores'] and v['scores']['3_part_in_box_stable']>=v['release_tick']/50 for v in valid)
            msg=f"{len(valid)}/8 plausible starts, {sum(v['release_tick'] is not None for v in valid)} release commands on plausible starts, {nbox} stable box events after release, {sum(r['early'] for r in z)} early next permits. Excluded from autonomous totals."
            if nbox:msg+=' Review the video and compare from reset before promotion.'
            elif valid:msg+=' Keep placement unverified.'
            else:msg+=' The initializations cannot evaluate placement.'
            add(max(p.stat().st_mtime for k,p,r in a),'summary-'+stage,title+' finished',msg+'\n\n'+details(a,True))
        elif marker.parent==S and conf:
            a=rows((S/stage).glob('*/summary.json'))
            if len(a)!=len(conf):continue
            count=metrics(a)
            msg=' | '.join(f'{name} {n}' for name,n in zip(['Trials','Stable lid','Pickup permit','Right close','1 cm','Carry','Release','Box point','Sponge point','Early permits'],count))
            if count[-1]:msg+='\n\nReview early admission before promoting this controller.'
            if stage.startswith('guardedC') and stage>='guardedC11':msg+='\n\n'+details(a,False)
            add(max(p.stat().st_mtime for k,p,r in a),'summary-'+stage,stage+' results',msg)
    for name in ('GalBot-release-*.mp4','GalBot-guardedC*.mp4'):
        for p in O.glob(name):
            if '.pending.' in p.name or p.stem.endswith('all'):continue
            add(p.stat().st_mtime,'video-'+p.stem,'Camera evidence',link(p)+' · '+('Assisted start' if 'release-a' in p.name else 'Autonomous preview'))
    for p in [F/'logs/campaign.log',F/'logs/lid-next.log',F/'logs/progress.log',F/'logs/second.log',O/'GalBot-alerts.txt']:
        if not p.exists():continue
        for line in p.read_text(errors='replace').splitlines():
            if not ('SGT' in line and ('outcomes' in line or 'paired comparison' in line or 'Paused' in line or 'Inspect' in line or p.name=='GalBot-alerts.txt')):continue
            digest=hashlib.sha256(line.encode()).hexdigest()[:20]
            ts=p.stat().st_mtime
            try:ts=dt.datetime.strptime('2026 '+line.split(' SGT')[0],'%Y %d %b %H:%M').replace(tzinfo=ZONE).timestamp()
            except ValueError:pass
            add(ts,'monitor-'+digest,'Supervisor record',line)
    return sorted(items)
def update():
    original=LOG.read_text()
    keys=set(re.findall(r'<!-- entry ([^ ]+) -->',original))
    additions=[]
    for ts,key,body in entries():
        if key not in keys:
            additions.append('\n<!-- entry '+key+' -->\n'+body+'\n')
            keys.add(key)
    if additions:
        with LOG.open('a') as f:
            f.write(''.join(additions));f.flush();os.fsync(f.fileno())
    data=LOG.read_bytes()
    if not DEST.exists() or DEST.read_bytes()!=data:
        if DEST.exists() and not data.startswith(DEST.read_bytes()):
            raise RuntimeError('Workspace log has independent edits. Preserve both copies.')
        tmp=DEST.with_suffix('.md.pending');tmp.write_bytes(data);tmp.replace(DEST)
    if additions:print(stamp(),'appended',len(additions),'entries',flush=True)
if __name__=='__main__':
    lock=open(F/'decision-log.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:update()
        except Exception:
            traceback.print_exc()
            if '--once' in sys.argv:raise
        if '--once' in sys.argv or stopped() or (F/'STOP').exists() or (Path('out/carry')/'STOP').exists():break
        if (Path('out/carry')/'FINISHED').exists() and (S/'guardedC25.id').exists():
            time.sleep(40);update();break
        time.sleep(25)
