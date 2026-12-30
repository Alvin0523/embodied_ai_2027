"""One persistent, bounded GalBot supervisor. Workers never submit jobs."""
import json,subprocess,time,fcntl,os,datetime,collections,sys,traceback,random,shutil
from pathlib import Path
R=Path('out/galbot-live')
J=R/'jobs'
def read(p,default=None):
    return json.loads(p.read_text()) if p.exists() else default
def save(p,d):
    tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(d,indent=1))
    tmp.replace(p)
def stamp():return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
def queue():
    raw=subprocess.check_output(['squeue','-r','-h','-u',os.environ['USER'],'-o','%i|%j|%T|%b|%R|%D'],text=True,timeout=30)
    q={}
    for line in raw.splitlines():
        jid,name,state,gres,reason,nodes=line.split('|')
        if 'gpu' not in gres or 'JobHeld' in reason:continue
        count=sum(int(x.split(':')[-1]) for x in gres.split(',') if 'gpu' in x)*int(nodes)
        q[name if name.startswith('ecml-') else jid]=[jid,name,state,count,reason]
    return q
def stats(results):
    return dict(n=len(results),stable=sum(int(x['points']['1b_lid_stable_open']) for x in results),
        lift=sum(int(x['points']['2_part_lifted_1cm']) for x in results),
        close=sum(int(x['close']) for x in results),points=sum(x['score'] for x in results),
        moving=round(sum(x['motion'] or 0 for x in results)/max(1,len(results)),3))
def rank(s):
    return tuple(s[k]/s['n'] for k in ['lift','stable','points','close'])+(-abs(s['moving']-.3475),)
def adapt(old,feedback,seed):
    d=dict(grip=1.5,brake=1.2,drive=.8,edge=3.,approach=1.)
    if old:d.update({k:old[k] for k in d})
    rng=random.Random(seed)
    if feedback:
        if feedback['close']*2<feedback['n']:d['edge']*=1.4;d['grip']*=1.25
        if feedback['moving']>.7:d['brake']*=1.3;d['drive']*=1.15
        elif feedback['moving']<.12:d['brake']*=.65
        if feedback['stable']*2>=feedback['n']:d['approach']*=.7
    return {k:round(min(8 if k=='edge' else 3,max(.35,x*rng.uniform(.85,1.15))),3) for k,x in d.items()}
def schedule(configs,done,active,records,available,seed):
    running=[configs[x] for x in active]
    busy={i for cfg in running for i in cfg.get('ids',[])}
    counts=collections.Counter(i for cfg in configs.values() for i in cfg.get('ids',[]))
    missing=sorted(i for i,m in records.items() if m['split']!='test' and i>=64 and i not in available|busy and counts[i]<3 and m['fps']==30)
    grouped=collections.defaultdict(list)
    for name,report in done.items():
        if configs[name]['kind'] in ('fit','confirm'):grouped[report['source']].extend(report['results'])
    scores={k:stats(v) for k,v in grouped.items()}
    ranked=sorted(scores,key=lambda k:rank(scores[k]),reverse=True)
    def tried(stage,k):
        return sum(c['kind']==stage and c.get('source')==k for c in configs.values())
    def complete(stage,k):
        return any(v.get('source')==k and configs[j]['kind']==stage for j,v in done.items())
    def free(stage,k):
        return not complete(stage,k) and tried(stage,k)<2 and not any(c.get('source')==k for c in running)
    for key,c in configs.items():
        if c['kind']=='fit' and key not in done and key not in active and (J/key/'recovered.json').exists() and not any(v.get('resume_from')==key for v in configs.values()):
            return {**{k:v for k,v in c.items() if k!='wait_for'},'resume_from':key}
    if missing and sum(c['kind']=='extract' for c in running)<4 and (len(missing)>=3 or len(records)>=895):
        return dict(kind='extract',ids=missing[:6])
    for k in ranked:
        s=scores[k]
        if complete('confirm',k) and (s['lift'] or s['stable']>=3) and free('full',k):
            return dict(kind='full',source=k,trials=1,ticks=45000)
        if (s['lift'] or s['stable']>=1) and free('confirm',k):
            return dict(kind='confirm',source=k,trials=4,ticks=3750)
    # Use prior episodes only as training supervision. Simulator flags select candidates offline.
    train=sorted(i for i in available if records[i]['split']=='train')
    dev=sorted(i for i in available if records[i]['split']=='dev')
    if len(train)<48 or len(dev)<8:return None
    top=ranked[0] if ranked else None
    last=[k for k in configs if configs[k]['kind']=='fit']
    if not ranked and len(last)>=4 and any(k in active for k in last):return None
    if not ranked and len(last)>=12:return None
    # Avoid filling the queue with near-identical retraining while outcomes are pending.
    if len([c for c in running if c['kind']=='fit'])>=4:return None
    if len(last)>=4 and len(train)<=len(configs[last[-1]]['train']) and all(j in active for j in last[-2:]):return None
    if seed%5==0:top=None
    return dict(kind='fit',train=train,dev=dev,seed=seed,trials=3,ticks=3000,steps=min(16000,4000+len(train)*18),
        parent=top,**adapt(configs.get(top),scores.get(top),seed))
def submit(name,cfg,seconds):
    dest=J/name;dest.mkdir()
    save(dest/'config.json',cfg)
    limit=min(180 if cfg['kind']=='full' else 100,max(1,int(seconds//60)))
    cmd=['sbatch','--parsable','-p','raus','--gres=gpu:1','-c','10','--mem=84G','--time='+str(limit),
         '--deadline='+datetime.datetime.fromtimestamp(float((R/'deadline').read_text())).strftime('%Y-%m-%dT%H:%M:%S'),
         '-J','ecml-'+name,'-o',str(dest.resolve()/'worker.log'),'pilot/live.slurm',str(dest)]
    if 'wait_for' in cfg:
        cmd.insert(1,'--dependency=afterany:'+cfg['wait_for'])
    try:
        res=subprocess.check_output(cmd,timeout=45,text=True,stderr=subprocess.STDOUT).strip()
        jid=res.splitlines()[-1].split(';')[0]
        assert jid.isdigit(),res
        save(dest/'submitted.json',dict(id=jid,time=time.time()))
        print(stamp(),name,cfg['kind'],'job',jid,flush=True)
    except subprocess.CalledProcessError as e:
        print('Slurm submission failed',str(e.output)[:300],flush=True)
        save(dest/'rejected.json',dict(reason=str(e.output)[:300]))
        raise
def cycle():
    q=queue()
    remaining=float((R/'deadline').read_text())-time.time()
    records={int(p.stem):read(p) for p in (R/'validated').glob('*.json')}
    available={i for i in records if i<56 or (R/f'features/{i:02}.pt').is_file()}
    configs={p.parent.name:read(p) for p in sorted(J.glob('*/config.json'))}
    done={name:read(J/name/'done.json') for name in configs if (J/name/'done.json').exists()}
    active=[name for name in configs if 'ecml-'+name in q or (name not in done and time.time()-(J/name/'config.json').stat().st_mtime<150)]
    failures=[name for name in configs if name not in done and name not in active]
    outcomes={k:stats(v['results']) for k,v in done.items() if 'results' in v}
    full={k:v['results'][0]['score'] for k,v in done.items() if configs[k]['kind']=='full' and v['results'][0]['complete']}
    fitted=sorted([k for k in outcomes if configs[k]['kind']=='fit'],key=lambda k:rank(outcomes[k]),reverse=True)
    olddir=Path(Path('pilot/lid-root').read_text().strip())/'blend-80430'
    old=[read(p) for p in olddir.glob('*/*/result.json') if p.stat().st_size]
    running=sum(x[3] for x in q.values() if x[2]=='RUNNING' and (x[1].startswith('ecml-') or x[0].startswith('80430_')))
    own=sum(x[3] for x in q.values() if x[1].startswith('ecml-') or x[0].startswith('80430_'))
    other=sum(x[3] for x in q.values() if x[2]!='PENDING' and not x[1].startswith('ecml-') and not x[0].startswith('80430_'))
    overlap=sum(1 for name in active if configs[name].get('wait_for') in q and 'ecml-'+name in q)
    idle=max(0,8-own-other+overlap)
    reason='Active'
    if (R/'STOP').exists():reason='Stopped by operator'
    elif remaining<3600:reason='Finishing within 72-hour budget'
    elif max(full.values(),default=0)>=13:reason='Full score achieved. Review before continuing.'
    elif shutil.disk_usage(R).free<100*1024**3:reason='Storage low'
    elif len(failures)>=4 and len(set(failures[-4:])&set(list(configs)[-4:]))==4:reason='Four consecutive failed jobs. Inspect worker logs.'
    elif len(configs)>=300:reason='300 job limit reached'
    if reason=='Active' and not fitted and len([c for c in configs.values() if c['kind']=='fit'])>=12 and not any(configs[k]['kind']=='fit' for k in active):
        reason='Evaluation blocked after repeated failures. Review worker logs.'
    report=dict(checked=stamp(),status=reason,remaining_hours=round(remaining/3600,2),
        running_gpus=running,reserved_including_pending=own-overlap,other_gpu_use=other,validated=len(records),features=len(available),
        earlier_trials=len(old),earlier_stable=sum(a['points']['1b_lid_stable_open'] for a in old),
        workers={x[1]:x[2] for x in q.values() if x[1].startswith('ecml-')},finished=len(done),failures=failures,
        leading_previews={k:outcomes[k] for k in fitted[:3]},full_scores=full)
    save(R/'status.json',report)
    from live_status import publish
    publish(report)
    print(stamp(),reason,'GPUs',running,'validated',len(records),'features',len(available),'completed',len(done),'failed',len(failures),'best full',max(full.values(),default='—'),flush=True)
    if reason!='Active':return
    # Check the loader lock and restart interrupted transfers. Do not interrupt a live writer.
    with (R/'data.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:
            if len(records)<900 and time.time()-(R/'data.log').stat().st_mtime>600:
                subprocess.Popen(['bash','pilot/live-data.sh'],close_fds=True)
    if not configs and '80430_0' in q and '80430_1' in q:
        # Reserve two handoffs on distinct already allocated slots.
        for dep in ('80430_0','80430_1'):
            number=len(configs)+1
            subset=available if number==1 else set(records)
            if number==2:
                cfg=schedule(configs,done,active,{i:v for i,v in records.items() if i<56},available,3000+number)
            else:
                cfg=schedule(configs,done,active,records,available,3000+number)
            if not cfg:break
            cfg['wait_for']=dep
            name=f'{number:04}'
            submit(name,cfg,remaining)
            configs[name]=cfg;active.append(name)
        return
    for _ in range(idle):
        number=len(configs)+1
        cfg=schedule(configs,done,active,records,available,3000+number)
        if not cfg:break
        name=f'{number:04}'
        submit(name,cfg,remaining)
        configs[name]=cfg;active.append(name)
if __name__=='__main__':
    lock=(R/'supervisor.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while time.time()<float((R/'deadline').read_text()) and not (R/'STOP').exists():
        try:cycle()
        except Exception:traceback.print_exc()
        time.sleep(45)
    if (R/'status.json').exists():
        from live_status import publish
        report=read(R/'status.json')
        report.update(checked=stamp(),status='Stopped by operator' if (R/'STOP').exists() else '72-hour window ended')
        save(R/'status.json',report)
        publish(report)
