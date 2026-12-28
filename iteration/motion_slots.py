"""Limit launchable workers on the shared account, including outside GPU arrays."""
from mv_matched import *
from slot_chains import lanes
import time,traceback
managed={'88541':('guardedC33','88532'),'88566':('a7','88541'),'88542':('guardedC34','88566')}
for job in ids('guardedC42'):
    managed[job]=('guardedC42','none')
if (D.parent/'a8.id').exists():
    managed[(D.parent/'a8.id').read_text().strip()]=('a8','none')
if (D.parent/'a9.id').exists():
    managed[(D.parent/'a9.id').read_text().strip()]=('a9','none')
def held(j):
    return j[2]=='PENDING' and ('JobHeldUser' in j[4] or 'requeued in held state' in j[4])
def paused(name):
    if name=='guardedC42':
        return any(r.get('premature_sponge') or r.get('premature') for r in done(name).values())
    if name in ('a8','a9'):
        return any(read(p).get('early') for p in (D.parent/'assisted').glob(name+'-*/summary.json')) or (name=='a9' and paused('a8'))
    return False

def blocks(j):
    # An early signal keeps remaining trials of that variant on hold.
    # Other independent placement controls can still be evaluated.
    job=j[0].split('_')[0]
    if job not in managed or not held(j):return True
    name=managed[job][0]
    if not paused(name):return True
    alert(name+'-early-stop','Paused '+name+' after an early permission. Check the video before any further use of this controller.')
    return False

def ready(name,i):
    if name=='a9':
        return not paused(name) and (i<2 or len(list((D.parent/'assisted').glob('a8-*/summary.json')))==2)
    if name in ('a8','guardedC42'):return not paused(name)
    if name=='a7':
        return all(k in done('guardedC33') for k in (i,i+8))
    if name=='guardedC34':return any((D.parent/'assisted').glob(f'a7-{i}-*/summary.json'))
    return all(k in done('guardedC32') for k in (i,i+8))
def handle():
    jobs=queue()
    inside=[j for j in jobs if j[0].split('_')[0] in managed]
    if not any(blocks(j) for j in inside):return True
    other=[j for j in jobs if j not in inside]
    use=sum(j[-1] for j in inside if not held(j))
    left=lanes(other)-use
    if left<=0:return False
    candidates=[]
    for j in inside:
        if not held(j):continue
        array,idx=j[0].split('_');i=int(idx)
        label,pre=managed[array]
        if any(v[0]==f'{pre}_{idx}' for v in jobs) or not ready(label,i):continue
        assert j[1]==('tray-sponge-'+label if label in ('a7','a8','a9') else 'ct-check-'+label)
        # Prioritize one pair of sponge checks as soon as the prefix is available.
        priority=(-1 if label=='a8' or (label=='guardedC42' and i<2) else 0 if label=='a7' or (label=='a9' and i<2) else 1 if label=='guardedC33' or (label=='guardedC42' and i<4) else 2 if label=='a9' else 2 if label=='guardedC42' else 3)
        candidates.append((priority,i%4,j[0]))
    for _,_,ident in sorted(candidates)[:left]:
        shell('scontrol','release',ident)
        print(stamp(),'released',ident,flush=True)
    return False
if __name__=='__main__':
    lock=open(D/'slot-watcher.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending():
        try:
            if handle():break
        except Exception:
            traceback.print_exc();alert('slot-motion','Check logs/slot-watcher.log')
        time.sleep(6)
