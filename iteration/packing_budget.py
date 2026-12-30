"""Only manage pending launches of the GalBot A15 diagnostic we submitted. Never interrupt a running trial."""
from packing_slots import *
def control(job):
    held=ROOT/'deferred.json'
    mine=set(read(held)) if held.exists() else set()
    while alive():
        jobs=queue()
        here=[j for j in jobs if j[0].startswith(job+'_') and j[1]=='pack-A15']
        rest=[j for j in jobs if j not in here]
        if not here:return
        n=capacity(rest)
        for k,name,state,age,why,gpu in here:
            if state!='PENDING':continue
            if n<1 and 'JobHeldUser' not in why and 'JobHeldAdmin' not in why:
                shell('scontrol','hold',k);mine.add(k);print(stamp(),'deferred',k,flush=True)
            elif n>0 and 'JobHeldUser' in why and k in mine:
                shell('scontrol','release',k);mine.discard(k);print(stamp(),'resumed',k,flush=True)
        atomic(held,json.dumps(sorted(mine)))
        time.sleep(15)
if __name__=='__main__':
    assert (ROOT/'A15/job.id').read_text().strip()=='90721'
    control('90721')
