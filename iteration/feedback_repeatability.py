"""From-reset development rollouts of the frozen first complete candidate."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter
import json
from generalist_report import O
from confirm_watch import atomic
H=Path('out/recheck/hybrid')
def read(p):return json.loads(p.read_text())
def group(name):
    return [name]if name!='panel20' else ['panel20-lock'+s for s in 'abcd']
def collect(tag):
    rows=[]
    for n in group(tag):
        home=H/n
        if not (home/'job.id').exists():continue
        if n not in ('client-final','finish-fast'):
            pin=read(home/'source-reference.json')
            assert pin['job']==101104 and pin['shared_rng']==3982
        job=(home/'job.id').read_text().strip()
        for i,c in enumerate(read(home/'plan.json')):
            assert c['insertion']=='momentum' and c['wallctl']=='corridor' and c['lift_mode']=='pose'
            key=job+'_'+str(i)
            path=home/job/str(i)/'summary.json'
            base=[key,str(c['scene']),str(c['rng'])]
            if not path.is_file():
                status='started' if (path.parent/'run').exists() else 'queued'
                rows.append(base+['—','—','—',status])
                continue
            s=read(path)
            assert not s['assisted'] and s['scene']==c['scene']
            approved=not (s['unsupported'] or s['premature'])
            credit=sum(v for k,v in s['points'].items() if k.startswith('4b_'))
            label='normal finish' if s['terminated'] else (s.get('blocked') or {}).get('reason')or s.get('early_stop')or 'window ended'
            if s['truncated']:label='time limit'
            base[0]=f'[{key}]({path.resolve()})'
            rows.append(base+[str(s['score'])if approved else 'excluded',str(credit),'yes'if s['points']['5b_new_part_placed_stable']else 'no',label])
    return rows

def main():
    now=datetime.now(timezone(timedelta(hours=8))).strftime('%d %b %H:%M SGT')
    msg=['# GalBot · first full run and repeatability','',now,'',
         '[13/13 full run at 5×](GalBot-hybrid-101104-0-0-8178-5x.mp4) · [Closure at 1×](GalBot-hybrid-101104-0-7500-8178-1x.mp4) · [Evidence](GalBot-101104-0-evidence.json) · [Decision log](../log.md)','',
         'The hybrid uses learned policies, geometric feedback and explicit transition checks. Every row starts from reset. A preview ends early at a blocked stage or a time window. Only normal termination with all 13 points counts as success. These are development starts, including familiar ones.','']
    for name,title in [('finish-fast','Original comparison'),('finish-repeat','Same-start repeats'),('panel20','Registered 20-start panel'),('client-final','Participant client checks')]:
        rows=collect(name)
        if not rows:continue
        done=[r for r in rows if r[3]!='—']
        passed=sum(r[3]=='13' and r[-1]=='normal finish'for r in done)
        summary=f'{title} · {len(done)}/{len(rows)} assessed · {passed} complete successes'
        print(summary)
        msg.extend(['## '+summary,'','| Job | Start | RNG | Points /13 | Surfaces /5 | Installed | End |','|---|---:|---:|---:|---:|---|---|'])
        for r in rows:msg.append('| '+' | '.join(r)+' |')
        msg.append('')
    atomic(O/'GalBot-repeatability.md','\n'.join(msg)+'\n')
if __name__=='__main__':main()
