"""Bounded local controller for the training-objective experiment and matched repeats."""
from progress_watch import O,atomic,read,summaries
from pathlib import Path
import time,os,subprocess,fcntl,json,datetime,traceback,re
D=Path('out/joint-drive')
J=Path('out/joint-pilot')
deadline=float(Path('out/galbot-live/deadline').read_text())
def stopped():
    return any((p/'STOP').exists() for p in (D,J,Path('out/contact-policy'),Path('out/feedback'))) or time.time()>=deadline
def write(p,d):
    atomic(p,json.dumps(d,indent=2,allow_nan=False))
def queue():
    cmd=['squeue','-u',os.environ['USER'],'-h','-o','%i|%j|%T|%b|%R']
    return [s.split('|') for s in subprocess.check_output(cmd,timeout=25,text=True).splitlines() if s]
def stable(r):return '1b_lid_stable_open' in r['scores']
def lift(r):return '1a_lid_lifted_1cm' in r['scores']
def pick(r):return '2_part_lifted_1cm' in r['scores']
def ref(r,smooth=None):return dict(i=r['i'],step=r['step'],smooth=r['smooth'] if smooth is None else smooth)
def key(r):return (r['i'],r['step'],r['smooth'])
def rank(r):
    m=r['metrics']
    return (stable(r),stable(r) and pick(r),lift(r),-abs(m['speed_first_7']-.2664),-m['boundary_p50_mm'])
def decide(rows):
    tests=[r for r in rows if r['stage']=='test']
    if len(tests)!=8 or len(set(r['k'] for r in tests))!=8:return 'pending',[], 'Waiting for all eight motion trials'
    def usable(rs):
        return sorted([r for r in rs if r['limited']==0 and r['metrics'] and r['sim_steps']>=1700],key=rank,reverse=True)
    clean=usable(tests)
    pool=clean
    if not any(stable(r) for r in clean):
        # The four commands at each replan should be continuous with previous targets.
        # Compare existing temporal ensembling only in runs with a measured boundary jump.
        def jumps(r):
            m=r['metrics']
            return m['boundary_p50_mm']>max(5.2,2*m['within_p50_mm']) and m['speed_first_7']>.03
        cases=[r for r in clean if jumps(r)][:2]
        if not cases:return 'review',[],'No unclipped stable opening or qualifying boundary jump. Discuss approach control.'
        overlap=[r for r in rows if r['stage']=='overlap']
        plans=[ref(r,s) for _ in range(2) for r in cases for s in (False,True)]
        if len(overlap)<len(plans):return 'overlap',plans,'Check whether overlapping chunks reduce wrist jumps and improve opening'
        pool=usable(overlap)
    winners=[]
    for r in pool:
        if stable(r) and key(r) not in [key(x) for x in winners]:winners.append(r)
    if not winners:return 'review',[],'No repeatable candidate after wrist and base checks. Discuss visual approach control.'
    winners=winners[:2]
    repeat=[r for r in rows if r['stage']=='repeat']
    plans=[ref(r) for _ in range(4) for r in winners]
    if len(repeat)<len(plans):return 'repeat',plans,'Confirm each qualifying opener on four additional resets'
    verified=[]
    for w in winners:
        attempts=[r for r in repeat if key(r)==key(w)]
        n=sum(stable(r) for r in usable(attempts))
        if len(attempts)==4 and n>=2 and not any(r['limited'] for r in attempts):verified.append((n,w))
    if not verified:return 'review',[],'Stable opening did not repeat reliably. Retain the incumbent and discuss the approach.'
    best=max(verified,key=lambda a:(a[0],rank(a[1])))[1]
    full=[r for r in rows if r['stage']=='full']
    if not full:return 'full',[ref(best)],'Run a full episode with the repeatable opener'
    return 'review',[],'Review the full episode and first failed stage' if full[0]['complete'] else 'Full episode incomplete. Inspect simulator logs.'
def submit(stage,plans,free):
    assert stage in ('overlap','repeat','full') and 0<len(plans)<=8 and 1<=free<=8
    if stopped() or (D/(stage+'.id')).exists():return
    mins=180 if stage=='full' else 25
    if deadline-time.time()<mins*60+120:return
    write(D/(stage+'.json'),plans)
    stamp=datetime.datetime.fromtimestamp(deadline).strftime('%Y-%m-%dT%H:%M:%S')
    cmd=['sbatch','--parsable','-p','raus','-c','8','--mem=82G','--time='+str(mins),'--deadline='+stamp,'--gres=gpu:1',
        f'--array=0-{len(plans)-1}%{min(free,len(plans))}','-J','ct-drive-'+stage,'-o',str(D/'logs'/(stage+'-%A-%a.log')),'pilot/drive-eval.sh',stage]
    # Do not retry a submission with ambiguous scheduler acknowledgement.
    marker=D/(stage+'.id')
    with marker.open('x') as f:f.write('submitting')
    jid=subprocess.check_output(cmd,timeout=30,text=True).strip().split(';')[0]
    assert jid.isdigit()
    atomic(marker,jid)
    print(time.ctime(),'queued',stage,jid,flush=True)
def loop():
    q=queue()
    rows=summaries(D)
    step,plans,note=decide(rows)
    active=[j for j in q if j[1].startswith('ct-drive-')]
    other=sum(int(g.split(':')[-1]) for _,name,state,gres,_ in q if not name.startswith('ct-drive-') and state in ('RUNNING','CONFIGURING','COMPLETING') for g in gres.split(',') if 'gpu' in g and g.split(':')[-1].isnumeric())
    free=max(0,8-other)
    busy=any(name.startswith('ct-') and 'gpu' in gres for _,name,state,gres,_ in q)
    for num,name,status,gres,_ in active:
        if status!='PENDING' or name=='ct-drive-fit' or free==0: continue
        group=name[len('ct-drive-'):]
        match=re.search(r'%(\d+)',num)
        if match and num.split('_')[0]==(D/(group+'.id')).read_text().strip():
            n=8 if group=='test' else len(read(D/(group+'.json')))
            cap=min(free,n)
            if int(match[1])!=cap:
                subprocess.run(['scontrol','update','JobId='+num.split('_')[0],'ArrayTaskThrottle='+str(cap)],timeout=20,check=True)
    if plans and not busy and free and not stopped():
        submit(step,plans,free)
    if step=='pending' and not active:note='Inspect missing motion trials before progression'
    if plans and (D/(step+'.id')).exists() and not busy and time.time()-(D/(step+'.id')).stat().st_mtime>90:note='Inspect missing '+step+' results before progression'
    info=dict(stage=step,note=note,results=rows,running=sum(s=='RUNNING' for _,_,s,_,_ in active),models=len(list((D/'models').glob('*.json'))),time=time.time())
    write(D/'status.json',info)
    write(O/'GalBot-drive.json',info)
    print(time.ctime(),step,note,len(rows),flush=True)
    return step=='review' and not busy
if __name__=='__main__':
    lock=open(D/'watch.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not stopped():
        try:
            if loop():break
        except Exception:traceback.print_exc()
        time.sleep(15)
