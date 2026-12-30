"""Frozen supplementary verifier on separate TRAIN-seeded and learned assisted releases.

Frames are held apart from the 64 development cases used to study our live
handoffs. Multiple assisted runs sometimes share the same approach, so report
counts by distinct source and do not equate them to fresh autonomous trials.
"""
import hashlib
from hybrid_confirm_check import *


def rows():
    from generalist_codec_approach_audit import INDEX,LOCK,sha
    assert sha(INDEX)==LOCK
    train={r['episode']for r in json.loads(INDEX.read_text())['records']if r['split']=='train'}
    previous={v['path']for v in json.loads((D/'confirm-replay.json').read_text())}
    assert len(train)==802
    for p in sorted(Path('out/finish/assisted').glob('*/summary.json')):
        m=json.loads(p.read_text())
        source=m.get('ep')
        allowed=source in train or (source=='demo68_then_learned_wrist' and 68 in train)
        allowed=allowed or source in {'C10-7','C16-0','guardedC31-5','guardedC29-6','guardedC50-4',
                                       'guardedC31-7','guardedC32-9','guardedC53-4','guardedC54-10'}
        if not (m.get('assisted') and allowed and m.get('release_tick')):continue
        if not p.with_name('robot.npz').exists() or not next(p.parent.rglob('first_person_camera_rgb.mp4'),None):continue
        assert str(p)not in previous and m['release_tick']%4==0
        yield dict(path=str(p),tick=m['release_tick'],episode=m['ep'],pack=m['scores'].get('3_part_in_box_stable'))
    p=Path('out/recheck/phase-full/92907/summary.json')
    m=json.loads(p.read_text())
    if str(p)not in previous:
        yield dict(path=str(p),tick=m['release'],episode=None,pack=m['scores'].get('3_part_in_box_stable'))


def check(row):
    result=sim(row)
    return dict(**result,episode=row['episode'])


def main():
    cv2.setNumThreads(1)
    assert hashlib.sha256(Path('iteration/hybrid_confirm.py').read_bytes()).hexdigest()=='9e5274abb91e468904f885d02c41e00deef8470f809a3d890abca600929f70df'
    trials=list(rows())
    print('available',len(trials),len(set(r['episode']for r in trials)))
    with ThreadPoolExecutor(max_workers=3)as pool:
        results=[]
        for r in pool.map(check,trials):
            results.append(r)
            if r['votes'] or 'unsupported' in r['outcomes']:
                print(r['path'],r['pack'],r['permit'],r['outcomes'],flush=True)
    (D/'confirm-external.json').write_text(json.dumps(results,indent=2))
    for k in [0,1,2]:
        print(k,Counter((bool(r['pack']),r['outcomes'][k])for r in results))


if __name__=='__main__':main()
