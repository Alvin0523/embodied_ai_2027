"""Apply release-motion check to every eligible training record, stratified by source."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

from generalist_demo_alignment import one,episodes,OUT


def inspect(r):
    result=one(r)
    if result is None or result['measured_onset'] is None:return
    result['batch']=Path(r['path']).parent.name
    return result


def stats(rows):
    return dict(usable=len(rows),
                measured_onsets=dict(Counter(r['measured_onset'] for r in rows)),
                optical_onsets=[dict(Counter(r['image_onsets'][k] for r in rows)) for k in range(3)],
                image_minus_measured=[dict(Counter(r['image_onsets'][k]-r['measured_onset'] for r in rows)) for k in range(3)])


def main():
    train=episodes()
    rows=[]
    with ThreadPoolExecutor(4) as workers:
        for j,x in enumerate(workers.map(inspect,train)):
            if x is not None:
                rows.append(x)
            if j%200==199:print('Processed',j+1,flush=True)
    summary=dict(training=len(train),all=stats(rows),
                 batch={k:dict(episodes=sum(Path(r['path']).parent.name==k for r in train),
                               **stats([r for r in rows if r['batch']==k]))
                        for k in sorted({r['batch'] for r in rows})})
    print(summary,flush=True)
    result=dict(notes='Same region, eligibility and thresholds as wrist-alignment.json, now all train sources. Optical onset is an empirical marker. Camera timing for the other views is not established by this test.',
                summary=summary,rows=rows)
    (OUT/'batch-wrist-alignment.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
