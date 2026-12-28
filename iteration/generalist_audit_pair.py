"""Independent offline pair ledger, execution overlap, scene and elapsed-time checks."""
from pathlib import Path
from datetime import datetime
import re,sys,math,subprocess
import torch
from generalist_audit import BASE,D,LID,read,write,require
from generalist_audit_v2 import digest_file
import generalist_audit_v3 as v3
import generalist_audit_v4 as v4
import generalist_audit_v6 as v6
import generalist_audit_v7 as v7

SCHEMA={
  'night_generalist_pair7':(v7,'761879079dd30df9815f9447ad8124be82d4bac749785e3c763741277bf2653c'),
  'night_generalist_pair6':(v6,'c54bf9ea0055035327ed55e7e59e99613870113fd95d65c7b32ca17245e3df6b'),
  'night_generalist_pair3':(v3,'fe5b902b69a2a3a6c056fecd40810439cb4e14d162cb00ca058870124bc80034'),
  'night_generalist_pair4':(v4,'9b31ce6be696bbe2fa4fd26b33020f0ffe6cdbc2c26c100f01d02f4d4b7598a6')}
PARALLEL='iteration/generalist_parallel.py'
RUNNER='3c78b79392f9a0d9fa64b0f9682939ef265d964e8da4bb139efe4e7427f7dd14'
ROLLUP=('scene','variant','score','first_close','stable','steps','complete','max_command_difference')

def pins(script):
    schema,entry=SCHEMA[script]
    require(digest_file('iteration/'+script+'.py')==entry and digest_file(PARALLEL)==RUNNER,
            'paired evaluator or process isolation changed')
    for src,h in schema.PINS.items():require(digest_file(src)==h,'unreviewed source '+src)
    return schema

def validate_pair(cases):
    require(len(cases)==2 and cases[0]['scene']!=cases[1]['scene'],'pair must have two scenes')
    for key in ('sha256','variant','prefix','rate','steps','checkpoint','files','base'):
        require(cases[0][key]==cases[1][key],'two different settings '+key)

def timing(stamps,elapsed,rate,total):
    require(len(stamps)==2 and [x['side'] for x in stamps]==[0,1],'timing order')
    for key in ('pid','port'):
        require(all(type(x[key])==int and x[key]>0 for x in stamps) and
                stamps[0][key]!=stamps[1][key],'reused '+key)
    require(all(x['port']<65536 and math.isfinite(x['start']) and math.isfinite(x['end'])
            and x['end']>x['start']>=0 for x in stamps),'invalid worker metadata')
    a,b=[[x[key] for x in stamps]for key in ('start','end')]
    span=max(b)-min(a)
    shared=min(b)-max(a)
    require(0<shared<=span<=elapsed and math.isfinite(elapsed),'workers not concurrent')
    require(math.isclose(rate,total/elapsed,rel_tol=1.e-10),'reported aggregate rate')
    return dict(seconds=elapsed,overlap=shared,overlap_ratio=shared/span,steps_per_s=rate,steps=total,
                worker_seconds=[x['end']-x['start'] for x in stamps])

def check(root,folder,row,schema):
    cases=row['cases']
    validate_pair(cases)
    require(row['kind']=='pair','not paired')
    report=read(folder/'summary.json')
    require(report['study']=='pair' and len(report['cases'])==2,'wrong aggregate')
    launches=re.findall(r'^Isolated simulation (\d+) (\S+) (\d+) (\S+)',
                 (root/'logs'/(folder.parent.name+'-'+folder.name+'.log')).read_text(errors='replace'),re.M)
    require(len(launches)==2,'missing process log')
    rows=[]
    stamps=[]
    envs=[]
    for side,spec in enumerate(cases):
        f=folder/str(side)
        single=read(f/'summary.json')
        require({k:single[k] for k in ROLLUP}==report['cases'][side],'summary drift')
        stamp=read(f/'timing.json')
        require(stamp==report['timing'][side],'pair timing mismatch')
        stamps.append(stamp)
        pid,variant,scene,log=launches[side]
        require((int(pid),variant,int(scene))==(stamp['pid'],spec['variant'],spec['scene']),
                'launch and receipt differ')
        require(Path(log).resolve()==(folder/f'scene-{side}.log').resolve(),'shared worker log')
        content=Path(log).read_text(errors='replace')
        require('Starting '+str((f/'run').resolve()) in content,'worker ran another scenario')
        server=(f/'run/server.log').read_text(errors='replace')
        ports=re.findall(r'\[grpc_policy\] listening on 127\.0\.0\.1:(\d+)',server)
        require(ports==[str(stamp['port'])],'port differs from simulator')
        run,=(f/'run/episodes').glob('*/run.json')
        r=read(run)
        require(Path(r['config_file']).resolve()==(f/'run/local-scene.json').resolve(),'wrong environment path')
        require(str(run.parent.resolve()) in server,'unrelated recording folder')
        envs.append({k:v for k,v in read(f/'run/local-scene.json').items() if k!='seed'})
        item=schema.verify(f,spec)
        item.update(index=folder.name+'/'+str(side),mode='paired',worker=stamp)
        rows.append(item)
    require(envs[0]==envs[1],'inconsistent environment settings')
    require(rows[0]['folder']!=rows[1]['folder'],'shared recordings')
    if rows[0]['steps']==rows[1]['steps']:
        require(rows[0]['ledger']['query_digest']==rows[1]['ledger']['query_digest'],'different query schedules')
    for key in ('issued_sha256','context_sha256','first_rgb'):
        require(rows[0]['ledger'][key]!=rows[1]['ledger'][key],'identical ledgers '+key)
    total=sum(r['steps'] for r in rows)
    stats=timing(stamps,report['elapsed'],report['steps_per_s'],total)
    return rows,stats


def run(tag):
    require(tag.startswith('night-generalist-') and Path(tag).name==tag,'invalid lane')
    root=BASE/tag
    job=(root/'job.id').read_text().strip()
    receipt=read(root/'dispatch.json')
    script=receipt['script']
    schema=pins(script)
    require(receipt['entry_hash']==SCHEMA[script][1] and digest_file(root/'plan.json')==receipt['plan_hash'],
            'unreviewed launch')
    rows=[]
    failed={}
    pending=[]
    rates={}
    for i,row in enumerate(read(root/'plan.json')):
        folder=root/job/str(i)
        validate_pair(row['cases'])
        if not (folder/'summary.json').exists():
            pending.extend([f'{i}/0',f'{i}/1'])
            continue
        try:
            two,stats=check(root,folder,row,schema)
            rows.extend(two)
            rates[str(i)]=stats
            print(job,i,stats,[(r['scene'],r['variant'],r['score'],r['outcome']['first_close']) for r in two])
        except Exception as exc:
            for j in range(2):failed[f'{i}/{j}']=type(exc).__name__+' '+str(exc)
    print('pending',pending,'excluded',failed)
    write(f'{tag}-{job}.json',dict(job=job,lane=tag,rows=rows,pending=pending,failed=failed,script=script,
        pair_rates=rates,qualified_full=[r['index']for r in rows if r['complete']],
        stable_without_early_close=[r['index']for r in rows if LID in r['events'] and not r['outcome']['premature']]))
    require(not failed,'unreconciled paired data')

def accounting(jobs):
    require(all(j.isdigit() for j in jobs),'invalid job identifier')
    text=subprocess.check_output(['sacct','-j',','.join(jobs),'-X','-n','--parsable2',
        '--format=JobID,ElapsedRaw,State,Start,End,NodeList,AllocTRES'],text=True,timeout=30)
    result={}
    for line in text.splitlines():
        item,elapsed,status,first,last,host,tres=line.split('|')
        if status!='COMPLETED':continue
        n=int(elapsed)
        require(n>0 and int((datetime.fromisoformat(last)-datetime.fromisoformat(first)).total_seconds())==n,
                'accounting clock disagreement')
        require('gres/gpu=1' in tres.split(','),'not a single GPU')
        result[item]=dict(seconds=n,host=host,start=first,end=last,resources=tres)
    return result

def compare(single,double):
    def get(tag):
        require(tag.startswith('night-generalist-') and Path(tag).name==tag,'bad tag')
        job=(BASE/tag/'job.id').read_text().strip()
        return read(D/f'{tag}-{job}.json')
    solo,pair=get(single),get(double)
    require(solo['script'] in ('night_generalist_trajectory_eval','night_generalist_pose_eval') and
            pair['script'] in SCHEMA,'not a single vs pair comparison')
    acct=accounting([solo['job'],pair['job']])
    results={}
    for card in pair['pair_rates']:
        test=[r for r in pair['rows'] if r['index'].split('/')[0]==card]
        ref=[r for r in solo['rows'] if r['scene'] in {t['scene']for t in test}]
        require(len(test)==2 and len(ref)==2,'need one solo per paired scene')
        ref.sort(key=lambda r:r['scene'])
        test.sort(key=lambda r:r['scene'])
        for a,b in zip(ref,test):
            for k in ('scene','rate','prefix','steps'):
                require(a[k]==b[k],k+' differs')
            require(a['ledger']['reset_robot_sha256']==b['ledger']['reset_robot_sha256'],'different reset')
        singles=[acct[solo['job']+'_'+str(r['index'])]for r in ref]
        target=acct[pair['job']+'_'+card]
        sum_single=sum(x['seconds']for x in singles)
        n=sum(r['steps'] for r in ref)
        evidence=dict(solo=singles,pair=target,scenes=[t['scene']for t in test],
            same_host=all(r['host']==target['host']for r in singles),
            same_resources=all(r['resources']==target['resources']for r in singles),
            same_model=all(a['ledger']['checkpoint']['sha256']==b['ledger']['checkpoint']['sha256']for a,b in zip(ref,test)),
            single_rate=n/sum_single,paired_rate=n/target['seconds'],observed_ratio=sum_single/target['seconds'])
        results[card]=evidence
        print(evidence)
    write(f"throughput-{solo['job']}-{pair['job']}.json",results)

def tests():
    for script in SCHEMA:pins(script)
    stamps=[dict(side=i,pid=303+i,port=20000+i,start=2+i,end=6+i) for i in range(2)]
    assert timing(stamps,6,600,3600)['overlap']==3
    rejected=0
    for key,bad in [('side',0),('pid',303),('port',20000),('start',6),('end',3),('port',65536)]:
        try:timing([stamps[0],dict(stamps[1],**{key:bad})],6,600,3600)
        except ValueError:rejected+=1
    for elapsed,rate in [(4,900),(6,300)]:
        try:timing(stamps,elapsed,rate,3600)
        except ValueError:rejected+=1
    assert rejected==8
    print('Pair launchers pinned, rejected eight invalid timing or process cases')

if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='--compare':compare(*sys.argv[2:])
    else:
        for arg in sys.argv[1:]:
            if arg=='--check':tests()
            else:run(arg)

