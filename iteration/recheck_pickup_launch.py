from mv_frontier import *
from concurrent.futures import ThreadPoolExecutor
from mv_report import retained
R=Path('out/recheck')
def launch_one(k):
    wid=(Path('out/wipe')/'w5.id').read_text().strip()
    parent=f'{wid}_{k+2}'
    while pending():
        rows=[j for j in queue() if j[0]==parent]
        if not rows:return
        j=rows[0];assert j[1]=='wipe-live-w5' and j[-1]==1
        if j[2]=='RUNNING':break
        time.sleep(7)
    if not pending():return
    line=shell('scontrol','show','job','-o',parent)
    ident=line.split('JobId=')[1].split()[0]
    assert ident.isdigit() and 'JobName=wipe-live-w5 ' in line and 'JobState=RUNNING ' in line
    print(stamp(),k,parent,ident,flush=True)
    with open(R/'logs'/f'pickup-{k}.log','a') as out:
        process=subprocess.run(['srun','--jobid='+ident,'--overlap','-n1','-c3','--mem=32G','--gres=gpu:1','--time=00:12:00','bash','pilot/recheck-pickup.sh',str(k)],stdout=out,stderr=subprocess.STDOUT)
    print(stamp(),k,process.returncode,flush=True)
    p=R/'pickup'/f'{k:02}-{ident}'
    if not (p/'summary.json').exists():return
    v=read(p/'summary.json');v['retained']=retained(v,p)
    atomic(p/'verified.json',json.dumps(v,indent=2))
    note('pickup-verify-'+str(k),f"Assisted repeat {k} on {v['seed']} with {v['mode']}. Valid start {v['valid']}, retained {v['retained']}, early {v['early']}.")
if __name__=='__main__':
    lock=open(R/'pickup.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    note('assisted-recheck','To avoid drawing conclusions on pickup when the opener fails, separately compare direct and paired models after matched, recorded lid openings. Select the two earliest valid permissions in C38–41, before looking at a difference between pickup methods. Two prefixes, one from each opener, 1080 live ticks per controller. These are assisted rechecks in existing W5 slots.')
    with ThreadPoolExecutor(4) as ex:list(ex.map(launch_one,range(4)))
