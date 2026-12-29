"""Score the immutable 20 development starts and print an official-scale comparison."""
from pathlib import Path
from collections import Counter
import json
from generalist_report import O
from confirm_watch import atomic
H=Path('out/recheck/hybrid')
def read(p):return json.loads(p.read_text())
# Compact snapshot of the 30 Dec 00.56 SGT published table, with no team identifiers.
BOARD=[[260,22.2],[260,25.6],[260,27.2],[260,29.5],[260,32.1],[260,32.6],[260,36],[260,47.4],[260,48.9],[260,50.5],[260,52.1],[260,61.2],[260,64.3],[260,66.2],[260,68.7],[260,70.3],[260,78.1],[260,81.3],[260,83.1],[260,86.2],[260,91.2],[260,92.4],[260,93.6],[260,94.5],[260,95.1],[260,97.3],[260,98.2],[260,100.8],[260,117.7],[260,119.9],[260,125.3],[260,125.6],[260,155.3],[260,178.1],[260,194.4],[260,208.3],[260,222],[260,285.1],[260,438.7],[259,68.3],[258,36.3],[257,151.9],[256,59.5],[256,83.7],[256,85.3],[256,92],[256,92],[256,97.1],[256,101.9],[256,136.9],[255,75.7],[255,514.5],[254,98.9],[254,117.6],[253,108.3],[252,70.2],[252,85.9],[252,99.8],[252,104.6],[251,65.6],[251,106.9],[250,113.5],[248,77],[248,93.6],[248,299.1],[246,110.6],[245,131],[244,378.6],[238,93.3],[238,124.1],[237,161.7],[233,75],[233,122.3],[233,168],[231,82.8],[230,144],[224,124.8],[222,175],[211,102.2],[210,152.7],[210,207.9],[204,85.4],[203,84.9],[194,59.1],[189,116],[187,164.3],[170,141.4],[165,142.9],[158,105.8],[158,151.1],[156,94.8],[155,524.7],[145,154.5],[143,None],[138,148.6],[137,None],[137,None],[125,None],[124,295.6],[121,None],[106,None],[98,None],[96,None],[82,None],[76,None],[74,None],[64,None],[60,None],[51,148.5],[38,None],[36,None],[33,None],[29,None],[29,None],[25,None],[24,None],[19,None],[17,None],[12,None],[10,None],[9,None],[5,None],[3,None],[2,None],[0,None],[0,None]]
def compare(points,sec):
    return 1+sum(s>points or (s==points and t is not None and t<sec) for s,t in BOARD)
def main():
    assert len(BOARD)==126 and BOARD[49]==[256,136.9]
    rows=[]
    counts=Counter()
    times=[]
    for n in 'abcd':
        home=H/('panel20-lock'+n)
        pin=read(home/'source-reference.json')
        assert pin['job']==101104 and pin['shared_rng']==3982
        job=(home/'job.id').read_text().strip()
        for i,c in enumerate(read(home/'plan.json')):
            assert c['insertion']=='momentum' and c['wallctl']=='corridor' and c['lift_mode']=='pose' and c['rng']==3982
            path=home/job/str(i)/'summary.json'
            s=read(path)
            assert not any(s[k] for k in ('assisted','unsupported','premature'))and s['scene']==c['scene']
            assert len(s['points'])==13 and s['score']==sum(s['points'].values())
            points=s['points']
            events,=path.parent.glob('run/episodes/*/*/episode_000000/events.jsonl')
            with events.open()as f:
                values=[json.loads(l) for l in f if '"type": "score_point"' in l]
            assert len(values)==s['score'] and set(r['point']for r in values)=={k for k,v in points.items()if v}
            counts.update({k:int(v)for k,v in points.items()})
            if s['score']==13:
                assert s['terminated'] and not s['truncated'] and s['complete']
                times.append(float(values[-1]['sim_time_s']))
            wipe=[int(v)for k,v in points.items()if k.startswith('4b_')]
            mark='all five'if sum(wipe)==5 else str(sum(wipe))+' of 5'
            reason=(s.get('blocked')or{}).get('reason')or ('completed' if s['terminated'] else 'window ended')
            rows.append((s['scene'],s['score'],sum(wipe),f'| [{job}_{i}]({path.resolve()}) | {s["scene"]} | {s["score"]} | {mark} | {reason} |'))
    assert len(set(r[0]for r in rows))==len(rows)==20
    pts=sum(r[1]for r in rows)
    full=sum(r[2]==5 for r in rows)
    tm=sum(times)/len(times)if times else float('inf')
    rank=compare(pts,tm)
    lines=['# GalBot · 20-start reliability','',f'**{pts} / 260 · {100*pts/260:.2f}%** · {len(times)}/20 fully completed · {full}/20 cleaned all five surfaces.',
           '',f'The local result fits position **{rank}** among the 126 existing [30 December leaderboard entries](https://nrp.gov.sg/SGEAIchallenge/leaderboard/). The [challenge rules](https://nrp.gov.sg/SGEAIchallenge/challenge/#tasks) use the sum across all 20 runs. Ties use the mean time of complete runs only. The local mean was {tm:.2f} simulated seconds.',
           '','This estimate uses familiar development starts, a fixed hybrid and a shared inference seed. Each run started at reset. Local previews ended on a guard or their test window. The official evaluator permits 900 simulated seconds. Neither the separate tuning trials nor client checks contribute to the estimate.',
           '','The [evaluator](https://github.com/rocochallenge/ecm2027_sim_track/blob/9759226b84e46bb157df43878368c5a8b226f6b5/robofinals_tasks/chamber_service_task.py#L523-L542) requires the entire cleaning stage before replacement earns credit.',
           '','| Milestone | Earned | Missed |','|---|---:|---:|']
    for k,v in sorted(counts.items()):lines.append(f'| {k.replace("_"," ")} | {v}/20 | {20-v} |')
    lines+=['','| Run | Start | Points | Surfaces | Final outcome |','|---|---:|---:|---|---|']+[a[-1]for a in rows]
    lines+=['','[Trial group summary](GalBot-repeatability.md) · [Full completion at start 4314](GalBot-hybrid-101148-1-0-8309-5x.mp4) · [Project log](../log.md)','']
    atomic(O/'GalBot-20-starts.md','\n'.join(lines))
    print('verified points',pts,'wiped',full,'full',times,'rank',rank,'averaged',tm)
if __name__=='__main__':main()
