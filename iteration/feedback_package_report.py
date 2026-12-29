"""Verify first-episode results for both packaged participants, including incomplete jobs."""
import json,sys,hashlib,subprocess
from pathlib import Path
from feedback_pack_panel import ROOT,BASE,paths,plan,read,digest,cases,REGISTER
from feedback_image_trial import event_summary
from feedback_paired import O,FACES,atomic
from confirm_watch import stamp

def configuration(d,expected):
    file,=d.glob('episodes/*/run.json')
    r=read(file)
    assert r['num_envs']==1 and abs(float(r['step_seconds'])-.02)<1.e-8
    env=r['environment_config']
    assert env['seed']==expected['seed'] and env['execute_mode']=='eval'
    assert env['task']=='ChamberServiceTask' and env['robot']=='Galbot-Mobile'
    assert env['replay_cfgs']['add_camera_to_observation'] and env['enable_full_local_scene']
    assert Path(env['layout']).resolve()==(d/'data/assets/Scene/scene04_1.usd').resolve()
    assert Path(r['config_file']).resolve()==(d/'local-scene.json').resolve()
    env['layout']=digest(Path(env['layout']))
    assert env['layout']==read(d/'layout-origin.json')['sha256']
    return env

def ledger(tag,part):
    root=paths(tag,part)
    rows=[dict(status='unsubmitted')for _ in cases(part)]
    if not (root/'job.id').is_file():return rows
    job=(root/'job.id').read_text().strip()
    assert job.isdigit()
    pin=read(root/'pin.json')
    control=read(ROOT/(part+'-reference.json'))
    assert all(pin[k]==v for k,v in control.items())
    assert all(digest(root/'source'/k)==v for k,v in pin['source'].items())
    assert digest(root/'tests.json')==pin['tests']
    tests=read(root/'tests.json')
    assert plan(tag,part)==tests
    calls=subprocess.run(['sacct','-X','-n','-P','-j',job,'--format=JobID%65,State%36'],text=True,capture_output=True,timeout=20)
    states={l.split('|')[0]:l.split('|')[1] for l in calls.stdout.splitlines()if '|'in l}
    for i,item in enumerate(tests):
        task=job+'_'+str(i)
        d=BASE/tag/item['name']
        f=d/'summary.json'
        status=states.get(task,'pending').lower()
        row=rows[i]=dict(status=status,task=task)
        if not f.is_file():
            if status.startswith('completed'):row.update(status='missing result')
            continue
        assert read(d/'check.json')==item
        summary=read(f)
        for k,v in item.items():assert summary[k]==v
        env=configuration(d,item)
        assert pin['evaluator']['layout']==env['layout']
        actual=event_summary(d)
        assert all(summary[k]==v for k,v in actual.items())
        row.update(actual,status='verified',source=str(f.resolve()),reason=summary['reason'],
                   layout=env['layout'],config=hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest())
    return rows


def describe(row):
    if row['status']!='verified':return row['status']
    marks=''.join('✓'if '4b_wipe_'+name in row['events']else '·'for name in FACES)
    return f"[{row['score']}/13]({row['source']})  {marks}  {row['reason']}"

def publish(part='matched',tags=('r06','r07')):
    ids=cases(part)
    rows={tag:ledger(tag,part)for tag in tags}
    paired=[];lines=[]
    for i in range(len(ids)):
        a,b=[rows[k][i]for k in tags]
        delta='—'
        if all(x['status']=='verified'for x in (a,b)):
            assert a['config']==b['config']
            paired.append((a['score'],b['score']))
            delta=f"{b['score']-a['score']:+d}"
        lines.append(f"| {i+1} | {describe(a)} | {describe(b)} | {delta} |")
    assert len(tags)==2 and all(len(f)==3 and f.startswith('r') and f[1:].isdigit() for f in tags)
    out='GalBot-package-'+part+('' if tags==('r06','r07')else '-'+tags[0]+'-'+tags[1])
    n=len(paired)
    a,b=(sum(x[j]for x in paired)for j in (0,1))
    tally=[f"{tag} has {sum(x['status']=='verified'for x in rows[tag])}/{len(ids)} verified." for tag in tags]
    msg=f"{n} matched pairs. " + (f"{a}/{13*n} → {b}/{13*n}." if n else "Awaiting the first pair.")
    card=['# Offline package comparison','',stamp()+' · '+' '.join(tally),'',msg,'',
          'Each row is a fresh local start. The two clients get the same environment settings, with a separate process for every trial. The client uses its packaged Python dependencies and host GPU driver over local gRPC. Container permissions and network isolation are outside this test.',
          '','The marks are floor, +X, −Y, −X and +Y. The paired total includes only runs with matching environment settings. Interrupted trials retain their actual points. A missing or failed job stays visible. Each result was checked against the raw first episode, its step count and the simulator score.',
          '',f'| Pair | {tags[0]} | {tags[1]} | Change |','|---:|---|---|---:|',*lines,'',
          'A local limit of 14,500 steps, 1,400 repeats of the preceding action or 2,600 seconds of wall time applies to both versions. These are diagnostic runs. Separate starts are reserved for the final candidate.',
          '',f'[Full record]({out}.json) · [Development comparison](GalBot-coordinated.md) · [Log](../log.md)','']
    atomic(O/(out+'.json'),json.dumps(dict(results=rows,registration=REGISTER,paired=paired),indent=1))
    atomic(O/(out+'.md'),'\n'.join(card))
    print(*card[2:5:2],sep='\n')
    print(*lines[:2],sep='\n')
if __name__=='__main__':publish()
