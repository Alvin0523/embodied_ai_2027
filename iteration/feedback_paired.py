"""Paired dev-set comparison through the actual participant Session."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timedelta,timezone
import json,hashlib,statistics,sys
from generalist_report import O
from confirm_watch import atomic
from feedback_leaderboard import H,read,compare
FACES=('floor','wall_x_pos','wall_y_neg','wall_x_neg','wall_y_pos')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def check(home,i,job,c,participant):
    f=home/job/str(i)/'summary.json'
    if not f.exists():
        return 'started' if (f.parent/'run').exists() else 'pending'
    s=read(f)
    assert s['scene']==c['scene'] and not s['assisted'] and c['rng']==3982
    assert s['rate']==50 and len(s['points'])==13 and s['steps']<=c['steps']
    if participant:
        assert s['client']=='galbot_client.Session' and s['wire_dim']==20 and s['inference_seed']==3982
    file,=f.parent.glob('run/episodes/*/env_0000/episode_000000/events.jsonl')
    with file.open()as stream:
        events=[json.loads(z)for z in stream if 'score_point' in z]
    events=[e for e in events if e['type']=='score_point']
    assert s['score']==sum(s['points'].values())==len(events)==len(set(e['point']for e in events))
    assert {e['point']for e in events}=={k for k,v in s['points'].items() if v}
    times=[float(x['sim_time_s'])for x in events]
    assert times==sorted(times) and all(0<=t<=s['steps']/50+.02 for t in times)
    if s['score']==13:assert s['terminated'] and s['complete'] and not s['truncated']
    return dict(score=s['score'],flags=[k for k in ('unsupported','premature')if s[k]],
              events={x['point']:float(x['sim_time_s'])for x in events},
              full_time=times[-1] if len(events)==13 else None,
              faces=[bool(s['points']['4b_wipe_'+f]) for f in FACES],label=job+'_'+str(i),
              reason=(s.get('blocked')or{}).get('reason') or ('complete' if s['score']==13 else 'window ended'),
              steps=s['steps'],p95=(s.get('milliseconds_p50_p95_p99_max')or[0,0])[1],
              mib=s.get('peak_mib',0),summary=str(f.resolve()))

def report(tag='whole-client',sha='ba75ad6275f5b0d648bca8d88d176b2cc575fd6e7f7ba7ed99e6c44092ad7f47',out='GalBot-integrated'):
    fixed={}
    for suffix in 'abcd':
        home=H/('panel20-lock'+suffix)
        job=(home/'job.id').read_text().strip()
        assert read(home/'source-reference.json')['job']==101104
        for i,c in enumerate(read(home/'plan.json')):
            assert c['scene'] not in fixed and c['rng']==3982
            fixed[c['scene']]=check(home,i,job,c,False)
    assert sum(v['score']for v in fixed.values())==153 and len(fixed)==20
    prior='GalBot-20-starts'
    prior_description='original 153-point configuration'
    if tag!='whole-client':
        client=H/'whole-client'
        earlier=client/'sources.json'
        assert digest(earlier)=='ba75ad6275f5b0d648bca8d88d176b2cc575fd6e7f7ba7ed99e6c44092ad7f47'
        assert all(digest(client/'source'/k)==v for k,v in read(earlier).items())
        controls=read(client/'plan.json')
        assert controls==read(client/'source'/client/'plan.json')
        assert len(controls)==20 and sorted(r['scene']for r in controls)==sorted(fixed)
        assert len({json.dumps({k:v for k,v in r.items() if k!='scene'},sort_keys=True)for r in controls})==1
        assert (client/'job.id').read_text().strip()=='101426'
        fixed={r['scene']:check(client,i,'101426',r,True)for i,r in enumerate(controls)}
        assert sum(v['score']for v in fixed.values())==170 and not any(v['flags']for v in fixed.values())
        prior='GalBot-integrated'
        prior_description='participant 101426 (170 points over all 20 starts)'
    if tag not in ('whole-client','whole-next'):
        client=H/'whole-next'
        earlier=client/'sources.json'
        assert digest(earlier)=='1286c65ea7e4a5abd6235fc088044fc227286f82bfb4a4bfa8485d982d1dc1f7'
        assert all(digest(client/'source'/k)==v for k,v in read(earlier).items())
        controls=read(client/'plan.json')
        assert controls==read(client/'source'/client/'plan.json')
        assert len(controls)==20 and sorted(r['scene']for r in controls)==sorted(fixed)
        assert len({json.dumps({k:v for k,v in r.items()if k!='scene'},sort_keys=True)for r in controls})==1
        assert (client/'job.id').read_text().strip()=='101674'
        fixed={r['scene']:check(client,i,'101674',r,True)for i,r in enumerate(controls)}
        assert sum(v['score']for v in fixed.values())==205 and not any(v['flags']for v in fixed.values())
        prior='GalBot-coordinated'
        prior_description='participant 101674 (205 points over all 20 starts)'
    home=H/tag
    pin=home/'sources.json'
    assert digest(pin)==sha and all(digest(home/'source'/k)==v for k,v in read(pin).items())
    plan=read(home/'plan.json')
    assert len(plan)==20 and sorted(c['scene']for c in plan)==sorted(fixed)
    assert plan==read(home/'source'/home/'plan.json')
    assert len({json.dumps({k:v for k,v in c.items() if k!='scene'},sort_keys=True) for c in plan})==1
    job=(home/'job.id').read_text().strip()
    combined=[]
    audit=[]
    for i,c in enumerate(plan):
        assert c['interface']=='participant' and c['rng']==3982
        new=check(home,i,job,c,True)
        if tag=='whole-support' and i==7 and job=='102642':
            from feedback_development_restart import RESUME, PIN, check_interruption, retry_meta
            assert sha==PIN and new=='started' and check_interruption()==c
            new='gRPC timeout, retry pending'
            if (RESUME/'attempt.json').exists():
                second=retry_meta()
                new=check(RESUME,i,second,c,True)
                if isinstance(new,str):
                    new=f'gRPC timeout, retry {second} {new}'
                else:
                    new.update(rerun_of=job+'_'+str(i),prior_error='gRPC timeout after five points')
        old=fixed[c['scene']]
        audit.append(dict(start=c['scene'],previous=old,current=new))
        if type(new)==str:
            combined.append(f"| {job}_{i} | {c['scene']} | {old['score']} | — | — | — | {new} |")
        else:
            flags=', '.join(new['flags'])
            hits=' '.join('✓'if f else '·' for f in new['faces'])
            label=f"[{new['label']}]({new['summary']})"
            why=flags or new['reason']
            if 'rerun_of' in new:
                why+=' · retry of '+new['rerun_of']+' after gRPC timeout'
            combined.append(f"| {label} | {c['scene']} | {old['score']} | {new['score']} | {new['score']-old['score']:+} | {hits} | {why} |")
    seen=[p for p in audit if type(p['current'])==dict]
    n=len(seen)
    raw=sum(p['current']['score']for p in seen)
    missed=sum(bool(p['current']['flags'])for p in seen)
    previous=sum(p['previous']['score']for p in seen)
    card=[f'# Participant client · {job}','',f"{datetime.now(timezone(timedelta(hours=8))):%d %b %H:%M SGT} · {n}/20 finished · {missed} sequencing flags.",
          '',f"**{raw}/{13*n}** in finished runs, compared with **{previous}/{13*n}** on the same starts." if n else 'Waiting for the first verified run.']
    if n:
        completed=[p['current']['full_time']for p in seen if p['current']['full_time'] is not None]
        wins=sum(x['current']['score']>x['previous']['score'] for x in seen)
        losses=sum(x['current']['score']<x['previous']['score'] for x in seen)
        card.extend(['',f'{wins} better · {n-wins-losses} tied · {losses} worse. All five surfaces in {sum(all(x["current"]["faces"])for x in seen)} starts. Completed in {len(completed)}.',
            '',f'Peak allocated CUDA memory {max(x["current"]["mib"]for x in seen)/1024:.2f} GiB. Slowest run by p95 inference latency {max(x["current"]["p95"]for x in seen):.1f} ms.'])
        if n==20 and not missed:
            avg=statistics.mean(completed) if completed else float('inf')
            card.extend(['',f'The local score would fall around position {compare(raw,avg)} on the [30 December public table](https://nrp.gov.sg/SGEAIchallenge/leaderboard/) checked at 00.56 SGT. Official hidden starts can differ.'])
        else:card.extend(['','A final comparison requires all 20 starts and no unresolved sequence flags.'])
        card+=['','| Milestone | Previous | Current | Change |','|---|---:|---:|---:|']
        for label,token in [('Lid open','1b_'),('Old part up','2_'),('Old part packed','3_'),('Sponge up','4a_'),
           ('Floor','4b_wipe_floor'),('Wall +X','4b_wipe_wall_x_pos'),('Wall −Y','4b_wipe_wall_y_neg'),
           ('Wall −X','4b_wipe_wall_x_neg'),('Wall +Y','4b_wipe_wall_y_pos'),('All five','all'),
           ('New part up','5a_'),('Replacement seated','5b_'),('Lid closed','6_')]:
            def hits(side):
                return sum(all(p[side]['faces'])if token=='all' else any(e.startswith(token) for e in p[side]['events']) for p in seen)
            a,b=hits('previous'),hits('current')
            card.append(f'| {label} | {a}/{n} | {b}/{n} | {b-a:+} |')
    card+=['',f'The reference is the {prior_description}. The hybrid changes several controllers. Individual effects need matched tests. The starts are known development cases. Every point is checked against the event log. A dot marks a missed surface.','',
          '| Trial | Start | Prior | New | Change | Floor +X −Y −X +Y | Result |','|---|---:|---:|---:|---:|---|---|',*combined,'',
          f'[Code inventory]({pin.resolve()}) · [Full paired data]({out}.json) · [Previous 20]({prior}.md) · [Log](../log.md)','']
    atomic(O/(out+'.json'),json.dumps(dict(sources=sha,job=job,rows=audit),indent=2))
    atomic(O/(out+'.md'),'\n'.join(card))
    print(*card[2:9:2],sep='\n')
if __name__=='__main__':report(*sys.argv[1:])
