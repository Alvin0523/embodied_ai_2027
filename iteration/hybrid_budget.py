"""Shared ten-GPU limit for manually launched hybrid simulations and GR00T checks."""
from collections import defaultdict
from shared_slots import throttle
from confirm_watch import queue,shell
import os,re

def serial_parents():
    result={}
    try:
        lines=shell('squeue','-h','-r','-u',os.environ['USER'],'-o','%i|%T|%E')
        for line in lines.splitlines():
            job,state,condition=line.strip().split('|')
            m=re.fullmatch(r'after(?:ok|any):([0-9]+(?:_(?:\*|[0-9]+))?)\(unfulfilled\)',condition)
            if state=='PENDING' and m:result[job]=m[1]
    except Exception:
        # Unknown dependencies must reserve their own slots.
        return {}
    return result

def available(jobs,lookup=throttle,dependencies=serial_parents):
    groups=defaultdict(list)
    for j in jobs:
        if j[2]=='PENDING' and 'JobHeldUser' in j[4]:continue
        groups[j[0].split('_')[0]].append(j)
    charged={}
    for array,items in groups.items():
        cap=None
        if len(items)>1 and all(j[0].startswith(array+'_') for j in items):
            pending=next((j for j in items if j[2]=='PENDING'),None)
            if pending:cap=lookup(array,pending[0])
        sizes=sorted([j[-1] for j in items],reverse=True)
        count=max(sum(j[2]!='PENDING' for j in items),cap or len(items))
        charged[array]=sum(sizes[:count])
    usage=sum(charged.values())
    # Each discount forms an edge of a disjoint chain. All child tasks
    # normally wait for the entire predecessor. A fully running array
    # with no queued siblings already reserves each member separately.
    pending={k:v for k,v in groups.items() if all(
        j[2]=='PENDING' and j[4].strip('()')=='Dependency' for j in v)}
    if pending:
        parents=dependencies()
        used=set()
        individuals=set()
        def reaches_active(child,parent):
            """Allow a backwards ID only for an unbroken, acyclic wait on live work."""
            seen={child}
            while parent in pending:
                if parent in seen:return False
                seen.add(parent)
                refs={parents.get(j[0]) for j in pending[parent]}
                if len(refs)!=1:return False
                ref=refs.pop()
                if not ref or not re.fullmatch(r'[0-9]+(?:_\*)?',ref):return False
                parent=ref.split('_')[0]
                if parent not in groups:return False
                ids=[j[0] for j in groups[parent]]
                if ref.endswith('_*'):
                    if not all(i.startswith(parent+'_') for i in ids):return False
                elif ids!=[parent]:return False
            # A live throttled array may have sibling elements waiting for
            # their turn. The full array remains reserved by charged[parent].
            return (parent not in seen and any(j[2]=='RUNNING' for j in groups[parent])
                    and all(j[2]=='RUNNING' or (j[2]=='PENDING' and
                        j[4].strip('()')=='JobArrayTaskLimit') for j in groups[parent]))
        for child,jobs in pending.items():
            refs={parents.get(j[0]) for j in jobs}
            if len(refs)!=1:continue
            ref=refs.pop()
            if not ref or not re.fullmatch(r'[0-9]+(?:_(?:\*|[0-9]+))?',ref):continue
            parent=ref.split('_')[0]
            if parent in used or parent not in groups or not child.isdigit() or child==parent:continue
            members=groups[parent]
            # An inserted intermediate job may have a newer ID than the
            # queued sibling waiting on it. Verify the entire ancestry.
            if int(child)<int(parent) and not reaches_active(child,parent):continue
            if any(j[2] not in ('PENDING','RUNNING') for j in members):continue
            if '_' in ref and not ref.endswith('_*'):
                # A parent slot cannot be reused by another pending
                # sibling. Only give one successor the specific slot.
                if not all(j[2]=='RUNNING' for j in members):continue
                if ref in individuals:continue
                width=sum(j[-1] for j in members if j[0]==ref)
                if not width or charged[child]!=width:continue
                individuals.add(ref)
                usage-=width
                continue
            if ref.endswith('_*'):
                if any(j[0] in individuals for j in members):continue
                if not all(j[0].startswith(parent+'_') for j in members):continue
            elif len(members)!=1 or members[0][0]!=parent:continue
            if not charged[parent] or charged[parent]!=charged[child]:continue
            used.add(parent)
            usage-=charged[child]
    return max(0,10-usage)
