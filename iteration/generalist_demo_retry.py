"""Coverage of complete command retries and context lengths in existing train windows."""
import json
from pathlib import Path
import numpy as np
import torch

from generalist_demo_clock import OUT,FEATURES,read


def main():
    report=read(OUT/'physical-clock.json')
    events=[]
    for r in report['records']:
        if not r['retries']: continue
        d=torch.load(FEATURES/f"{r['episode']:03d}.pt",mmap=True,map_location='cpu',weights_only=True)
        ix=d['ix'].numpy()
        for e in r['retries']:
            a,b,c=e['start'],e['open'],e['retry']
            recent=np.flatnonzero(ix<=c)
            earliest=np.flatnonzero(ix<a)
            full=((ix<a)&(ix+15>=c))
            episodes=ix[(ix>=a-12)&(ix<=c+12)]
            events.append(dict(episode=r['episode'],start=a,retry=c,span=c-a,interval=b-a,
                           complete_targets=int(full.sum()),prior_context_rows=int(ix[recent[-1]]-ix[earliest[-1]]),
                           context_count=int(recent[-1]-earliest[-1]+1),
                           max_start_gap=int(np.max(np.diff(episodes))),after_wipe=e['after_wipe_label']))
    durations=[e['span'] for e in events]
    summary=dict(events=len(events),span_p10_p50_p90=np.percentile(durations,[10,50,90]).tolist(),
            fit_in_one_full_target=sum(e['complete_targets']>0 for e in events),
            targets_covering_whole_sequence=sum(e['complete_targets'] for e in events),
            context_count_p10_p50_p90=np.percentile([e['context_count'] for e in events],[10,50,90]).tolist(),
            longest_gap_p10_p50_p90=np.percentile([e['max_start_gap'] for e in events],[10,50,90]).tolist(),
            events_with_no_continuous_target_coverage=sum(e['max_start_gap']>16 for e in events))
    print(summary,flush=True)
    (OUT/'retry-spans.json').write_text(json.dumps(dict(summary=summary,
        definition='A complete target contains the row preceding the first close plus all three command edges through the retry. Gaps measured between consecutive cached starts within [start-12,retry+12]. Irregular spacing is expected. Individual edge coverage does not imply continuous observation history.',
        events=events),indent=2))


if __name__=='__main__':
    main()
