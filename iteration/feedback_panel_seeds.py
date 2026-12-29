"""Pre-register independent local test resets without reading robot observations or scores.

A fixed tag, the published source inventory and the integer reset domain determine
the order. Exclude starts in our assessment plans. The server alone receives a seed.
"""
import hashlib,json,fcntl
from pathlib import Path
from hybrid_launch import H,D
from confirm_watch import atomic,stamp

ROOT=H.parent/'pack-panel'
ANCHOR='1286c65ea7e4a5abd6235fc088044fc227286f82bfb4a4bfa8485d982d1dc1f7'
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def known():
    seen=set()
    paths=set()
    for pattern in ('*/*/plan.json','*/*/*/plan.json','hybrid-release/*/*/check.json'):
        paths.update(H.parent.glob(pattern))
    def walk(x):
        if isinstance(x,list):
            for part in x:walk(part)
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ('scene','seed','scene_seed','reset_seed','local_scene_seed') and type(v)is int:
                    seen.add(v)
                if isinstance(v,(list,dict)):walk(v)
    for p in sorted(paths):
        if ROOT in p.parents:continue
        walk(json.loads(p.read_text()))
    return sorted(v for v in seen if 0<=v<=10000),len(paths)

def groups(used):
    rank=lambda i:hashlib.sha256(f'GalBot independent package check {ANCHOR} {i}'.encode()).hexdigest()
    ids=sorted(set(range(10001)).difference(used),key=rank)
    assert len(ids)>30
    return dict(matched=ids[:10],reserved=ids[10:30])

def register():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (D/'match-submit.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert digest(H/'whole-next/sources.json')==ANCHOR
        file=ROOT/'seeds.json'
        if not file.exists():
            used,n=known()
            data=dict(local_only=True,source=ANCHOR,prior=used,inputs=n,cases=groups(used))
            assert len(used)>20
            atomic(file,json.dumps(data,sort_keys=True,indent=2))
            with Path('log.md').open('a')as log:
                fcntl.flock(log,fcntl.LOCK_EX)
                log.write(f'\n### {stamp()} · Independent package evaluation\n\nRegistered ten paired local server starts and twenty further reserved starts before viewing results. Sorted the 0–10000 reset range by SHA-256 using the fixed 101674 manifest as salt and excluded {len(used)} values in {n} existing experiment plans and package tests. Registration hash {digest(file)}. These are disjoint from recorded evaluation plans, not guaranteed disjoint from every demonstration or organizer case. No policy receives a seed. The first ten assess both offline clients. Keep the last twenty separate from tuning.\n')
        a=json.loads(file.read_text())
        assert a['cases']==groups(a['prior']) and a['source']==ANCHOR
        print(digest(file),len(a['prior']),a['inputs'],{k:len(v)for k,v in a['cases'].items()})
if __name__=='__main__':register()
