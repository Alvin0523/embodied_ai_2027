"""Adjust only these dependent GalBot arrays to the remaining account capacity."""
from pathlib import Path
import os, subprocess, time, re, fcntl, traceback
j=Path('out/joint-pilot')
targets={ (j/(k+'.id')).read_text().strip():v for k,v in [('first','ct-native-first'),('final','ct-native-final'),('extend-features','ct-wholecache')]}
assert all(i.isdigit() for i in targets)
def poll():
    q=subprocess.check_output(['squeue','-u',os.environ['USER'],'-h','-o','%i|%j|%T|%b'],timeout=20,text=True)
    other=0
    stages={}
    first,final,cache=targets
    previous=0
    queued=False
    for row in q.splitlines():
        num,name,status,gres=row.split('|')
        p=num.split('_')[0]
        if targets.get(p)==name:
            if p==first:
                if status=='PENDING':queued=True
                else:previous+=1
            match=re.search('%([0-9]+)',num)
            if match: stages[p]=int(match[1])
            elif status=='PENDING' and p not in stages:
                detail=subprocess.run(['scontrol','show','job',num],capture_output=True,text=True,timeout=15).stdout
                limit=re.search('ArrayTaskThrottle=([0-9]+)',detail)
                if limit: stages[p]=int(limit[1])
        elif status in ('RUNNING','CONFIGURING','COMPLETING'):
            other+=sum(int(g.split(':')[-1]) for g in gres.split(',') if 'gpu' in g and g.split(':')[-1].isnumeric())
    # Only overlap checkpoints once all first-wave tasks have started.
    if other>=8:return True
    for p,now in stages.items():
        cap=8-other
        if p==final:
            if queued:continue
            cap-=previous
            if cap<=0:continue
        if now==cap:continue
        print(time.ctime(),'array',p,'slots',now,'->',cap,'other GPUs',other,flush=True)
        subprocess.run(['scontrol','update','JobId='+p,'ArrayTaskThrottle='+str(cap)],timeout=20,check=True)
    if (not queued and 0<previous<8-other and final in stages and not (j/'rolling').exists()
        and len(list((j/'results').glob('*/summary.json')))>=1 and len(list((j/'models').glob('*.pt')))==8):
        # Each later task still waits for the corresponding earlier trial to pass.
        subprocess.run(['scontrol','update','JobId='+final,'Dependency=aftercorr:'+first],check=True,timeout=20)
        (j/'rolling').write_text(time.ctime())
        print('Paired checkpoint scheduling enabled',flush=True)
    return any(x in q for x in targets.values())
if __name__=='__main__':
    lock=open(j/'capacity.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while time.time()<float(Path('out/galbot-live/deadline').read_text()) and not (j/'STOP').exists():
        try:
            if not poll():break
        except Exception:traceback.print_exc()
        time.sleep(12)
