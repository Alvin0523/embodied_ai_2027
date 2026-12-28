"""Count Slurm aftercorr children as substitutes for the same active parent index."""
import re
from shared_slots import available
from confirm_watch import shell
def lanes(group):
    by_id={j[0]:j for j in group}
    held=lambda j:'JobHeldUser' in j[4] or 'requeued in held state' in j[4]
    parents=set();subs=set()
    for j in group:
        if j[2]!='PENDING' or 'Dependency' not in j[4] or '_' not in j[0] or held(j):continue
        try:s=shell('scontrol','show','job','-o',j[0])
        except Exception:continue
        match=re.search(r'\bDependency=aftercorr:(\d+)(?:_\*)?\(unfulfilled\)(?: |$)',s)
        if not match:continue
        parent=match[1]+'_'+j[0].split('_')[-1]
        p=by_id.get(parent)
        if p is None or held(p) or p[-1]<j[-1] or parent in parents:continue
        parents.add(parent);subs.add(j[0])
    if not subs:return available(group)
    # Reserve each parent lane even where the parent throttle is lower.
    return max(0,8-sum(v[-1] for v in group if not held(v) and v[0] not in subs))
