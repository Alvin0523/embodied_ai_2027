"""Monitor the closed set of visual appearance repeats without changing the selected policies."""
from recheck_rendering import *
from collections import defaultdict
def update():
    inspect_all()
    samples=read(O/'GalBot-render-audit.json')
    options=[r for r in samples if (r['batch']=='C49' and r['k']%8<4) or r['batch']=='C52']
    count=sum(v['batch']=='C52' for v in options)
    order=lambda v:(v['batch'],v['k']%8)
    keys=['aligned','intent']
    grouped=defaultdict(lambda:[[],[]])
    for r in sorted(options,key=order):
        if r['background']=='other':continue
        grouped[r['seed'],r['robot'],r['background']][keys.index(r['name'])].append(r)
    matched=[(x,y) for k,(a,b) in sorted(grouped.items()) for x,y in zip(a,b)]
    assert all(x['seed']==y['seed'] and x['background']==y['background'] for x,y in matched)
    def scores(q):return [len(q),*[sum(v[field] for v in q) for field in ['stable','permit','placed']]]
    txt=['# Future hand forecasts after checking camera appearance','',stamp()+f' · {count}/16 added trials complete · [Appearance audit](GalBot-render-audit.md) · [Plan](GalBot-final-plan.md)','',
    'We kept the original four positions and repeated both policies twice on each position. The first trial and the two repeats at each position are dependent. The full table keeps every run. The matched subset groups by scene, initial joint and wrist state, previous action, and the appearance of a floor strip in the first three sampled frames. It then pairs the first available aligned run with the first available forecast run, and so on. No selection on outcome. Lighting and camera differences may remain.','',
    '| Runs | Approach | Attempts | Stable | Allowed | Packed |','|---|---|---:|---:|---:|---:|']
    for scope,subset in [('Original',[r for r in options if r['batch']=='C49']),('Repeat 1',[r for r in options if r['batch']=='C52' and r['k']%8<4]),('Repeat 2',[r for r in options if r['batch']=='C52' and r['k']%8>=4]),('All',options),('Appearance matched',[v for pair in matched for v in pair])]:
        for key,title in zip(keys,['Aligned','Hand forecast']):
            txt.append('| '+' | '.join(map(str,[scope,title,*scores([v for v in subset if v['name']==key])]))+' |')
    txt+=['','## Same initial state and appearance group','','| Seed | Floor | Aligned run | Forecast run | Stable · aligned / forecast | Permission · aligned / forecast |','|---|---|---|---|---|---|']
    for x,y in matched:
        txt.append(f"| {x['seed']} | {x['background']} | {x['batch']}-{x['k']} | {y['batch']}-{y['k']} | {x['stable']} / {y['stable']} | {x['permit']} / {y['permit']} |")
    txt+=['','This local auxiliary head predicts base-relative hand positions at three time offsets. The experiment cannot assess the full [SuperSONIC system](https://nvlabs.github.io/SuperSONIC/).','']
    atomic(O/'GalBot-hands-final.md','\n'.join(txt))
    if count==16:
        note('c52-check',f'Finished 16 C52 hand tests. Combined C49 and C52 by attempts, stable lids, permission and placement. Aligned {scores([v for v in options if v["name"]==keys[0]])}. Forecast {scores([v for v in options if v["name"]==keys[1]])}. Same appearance groups {scores([x for x,y in matched])} vs {scores([y for x,y in matched])}. Four distinct starts only. [Video appearance comparison]('+str(O/'GalBot-hands-final.md')+')')
    return count
if __name__=='__main__':
    lock=open(D/'recheck-render.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending():
        try:
            if update()==16:break
            if not active(queue(),st(52)):
                if len(done(st(52)))==16:continue
                alert('c52-stopped','C52 incomplete. Check outcomes and worker logs.');break
        except Exception:traceback.print_exc()
        time.sleep(29)
