"""Reconcile one snapshot of the independent audit. CPU only, no job changes."""
import sys,torch
from generalist_audit import BASE,D,write,read,require
from generalist_audit_v2 import digest_file
import generalist_audit_v2 as v2
import generalist_audit_v3 as v3
import generalist_audit_v4 as v4
import generalist_audit_v6 as v6
import generalist_audit_v7 as v7
import generalist_audit_pair as pair
import generalist_audit_stages as stages

def audit(tag):
    root=BASE/tag
    job=(root/'job.id').read_text().strip()
    script=read(root/'dispatch.json')['script']
    expected=read(root/'plan.json')
    path=D/f'{tag}-{job}.json'
    complete=sum((root/job/str(i)/'summary.json').is_file() for i in range(len(expected)))
    target=complete*(2 if script in pair.SCHEMA else 1)
    if path.is_file() and '--force' not in sys.argv:
        prior=read(path)
        if len(prior['rows'])==target and not prior['failed']:return
    if script in pair.SCHEMA:
        pair.run(tag)
    else:
        module={v2.SCRIPT:v2,v3.SCRIPT:v3,v4.SCRIPT:v4,v6.SCRIPT:v6,v7.SCRIPT:v7}[script]
        for src,h in module.PINS.items():require(digest_file(src)==h,'changed source '+src)
        module.run(tag)
    require(not read(path)['failed'],'failed independent audit '+tag)

def main():
    torch.set_num_threads(1)
    names=set()
    for prefix in ('trial','v3','v4','v5','v6','v7','v8'):
        names.update(path.parent.name for path in BASE.glob('night-generalist-'+prefix+'-*/job.id'))
    scripts={v2.SCRIPT,v3.SCRIPT,v4.SCRIPT,v6.SCRIPT,v7.SCRIPT,*pair.SCHEMA}
    names={t for t in names if read(BASE/t/'dispatch.json')['script'] in scripts}
    for tag in sorted(names):audit(tag)
    if '--training' in sys.argv:
        for module in (v3,v4):
            for src,h in module.PINS.items():require(digest_file(src)==h,'unreviewed '+src)
            module.checkpoints()
        if (BASE/'night-generalist-balance/job.id').exists():
            import generalist_audit_v5 as v5
            v5.checkpoints()
        if (BASE/'night-generalist-spatial/job.id').exists():v6.checkpoints()
        if (BASE/'night-generalist-transport/job.id').exists():v7.checkpoints()
        if (BASE/'night-generalist-open/job.id').exists():
            import generalist_audit_v8 as v8
            v8.checkpoints()
    if '--compare' in sys.argv:
        for tag in sorted(names):
            job=(BASE/tag/'job.id').read_text().strip()
            panel=read(D/f'{tag}-{job}.json')
            if not panel.get('pair_rates') or set(r['scene'] for r in panel['rows'])!={6361,5523}:continue
            past=D/f'throughput-95015-{job}.json'
            if not past.exists() or set(read(past))!=set(panel['pair_rates']):
                try:pair.compare('night-generalist-v3-a',tag)
                except KeyError:print('Waiting for final job allocation times',job)
                except ValueError as e:print('Pair throughput comparison unavailable',job,str(e))
    from generalist_audit_resetcases import reconcile
    reconcile()
    report=stages.summarize()
    write('stages.json',report)
    stages.render(report)

if __name__=='__main__':main()
