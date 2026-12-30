"""Separate the from-reset comparison from assisted pickup trials."""
from confirm_watch import done,read,stamp,atomic,O,S,alert,active,queue
from mv_schedule import pending,D
from mv_report import note
import fcntl,time,traceback

stage='guardedC29'
names={'veto':'Existing wrist','mv-direct':'Three cameras','mv-paired':'Future prediction'}
specs=read(S/(stage+'.json'))
seeds=sorted(set(v['scene_seed'] for v in specs))
assert len(seeds)==4 and len(specs)==12
assert len({(v['scene_seed'],v['aim']) for v in specs})==12

def metrics(r):
    hits=r['scores']
    rel=r['release_tick']
    packed=(not r['premature'] and rel is not None and hits.get('3_part_in_box_stable',-1)>=rel/50)
    return [int(x) for x in ('1b_lid_stable_open' in hits, r['permit'] is not None, r['premature'],
            r['first_close'] is not None,'2_part_lifted_1cm' in hits,r['carry_tick'] is not None,
            bool(r.get('grip_lost')),rel is not None,packed)]

def publish():
    rows=done(stage)
    for k,r in rows.items():
        assert r['scene_seed']==specs[k]['scene_seed'] and r['aim']==specs[k]['aim']
    shared=[s for s in seeds if sum(v['scene_seed']==s for v in rows.values())==3]
    out=[f'# GalBot C29 from reset · {stamp()}','',f'{len(rows)}/12 trials complete. All methods have finished on {len(shared)}/4 starts. Each trial runs its own approach and opening.','',
         'A 1 cm rise can come from a bump. Carry is a controller estimate. Packed requires a stable box event after a release and no early permission.','']
    def table(label,pairs):
        out.extend([f'## {label}','','| Method | Runs | Lid stable | Allowed | Early | Close | 1 cm | Carry | Slip | Release | Packed |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for name,batch in pairs:
            nums=[len(batch)]+[sum(c) for c in zip(*map(metrics,batch))] if batch else ['—']*10
            out.append('| '+' | '.join(map(str,[name,*nums]))+' |')
        out.append('')
    table('Completed trials, including unmatched starts',[(label,[v for v in rows.values() if v['aim']==m]) for m,label in names.items()])
    if shared:table('Matched starts only',[(label,[v for v in rows.values() if v['aim']==m and v['scene_seed'] in shared]) for m,label in names.items()])
    table('Each start',[(str(v['scene_seed'])+' · '+names[v['aim']],[rows[i]] if i in rows else []) for i,v in sorted(enumerate(specs),key=lambda x:x[1]['scene_seed'])])
    out.append(f'[Assisted results]({O}/GalBot-multiview.md) · [Trial videos]({O}/GalBot-tray.html)')
    path=O/'GalBot-transfer.md'
    atomic(path,'\n'.join(out)+'\n')
    print(stamp(),len(rows),shared,flush=True)
    if len(rows)==12:
        lines=[]
        for m,label in names.items():
            sums=list(map(sum,zip(*(metrics(r) for r in rows.values() if r['aim']==m))))
            lines.append(f'{label} had {sums[0]}/4 stable openings, {sums[2]} early permissions, {sums[5]} carry starts, {sums[7]} releases and {sums[8]} confirmed placements.')
        note('transfer','C29 from reset finished. '+' '.join(lines)+f' [Breakdown by start]({path})')
        return True
    if not active(queue(),stage):
        alert('mv-incomplete','C29 is short of 12 results. Check the missing trial numbers.');return True
    return False

if __name__=='__main__':
    lock=open(D/'transfer-report.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending():
        try:
            if publish():break
        except Exception:
            traceback.print_exc()
            alert('mv-transfer-report','Check multiview/logs/transfer-report.log')
        time.sleep(20)
