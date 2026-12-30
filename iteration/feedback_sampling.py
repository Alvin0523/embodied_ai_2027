"""Offline selection of paired contact trials. No simulator outcomes enter the controller.

Success-weighted reset idea from UWLab's NIST beta_sampling_probs. The
kernel matches t=.5, kappa=1, temperature=2. Here the finite units are
development starts evaluated from scratch. This is a scheduling test only.
"""
import json,hashlib,math
from collections import defaultdict
from pathlib import Path
from confirm_watch import atomic
from generalist_report import O
H=Path('out/recheck/hybrid')
def read(p):return json.loads(p.read_text())
def beta(p):
    if not 0<=p<=1:raise ValueError('bad rate')
    return math.sqrt(max(1e-8,math.sqrt((p+1e-8)*(1.0-p+1e-8)))+1e-8)

def rows():
    for f in sorted(H.glob('*/*/*/summary.json')):
        d=f.parent
        if not d.parent.name.isdigit()or int(d.parent.name)<101104:continue
        s=read(f)
        if any(s[k]for k in ('assisted','premature','unsupported')):continue
        if not (d/'handoff.json').exists():continue
        h=read(d/'handoff.json')
        for side in h.get('sides',[]):
            n=side['face']
            if n not in ('y_pos','y_neg','x_neg')or side['approach'] is None:continue
            hit=s['points']['4b_wipe_wall_'+n]
            yield (int(d.parent.name),int(d.name),s['scene'],n,int(hit),
                (side.get('depth')or 0),side.get('reason'),str(f.resolve()))

def priority(history):
    recent=history[-8:]
    # A Jeffreys prior softens extremes given the tiny sample count.
    # Keep a separate 20% uniform component for low- and high-success starts.
    p=(sum(recent)+.5)/(1+len(recent))
    return p,beta(p)
def compare(data):
    old=defaultdict(list)
    # Use only strictly earlier jobs than the held-out development attempt.
    for job,idx,start,side,hit,depth,reason,src in data:
        old[(start,side)].append((job,hit))
    eligible=[]
    for key,items in old.items():
        train=[x for j,x in items if j<items[-1][0]]
        if len(train)<2:continue
        p,w=priority(train)
        eligible.append((w,int(items[-1][1]!=(sum(train)>.5*len(train)))))
    if not eligible:return 0,0.,0.
    same=sum(f for _,f in eligible)/len(eligible)
    weighted=sum(w*f for w,f in eligible)/sum(w for w,_ in eligible)
    return len(eligible),same,.8*weighted+.2*same

def draw(history,n):
    stats={k:priority(h) for k,h in history.items()}
    total=sum(w for _,w in stats.values())
    probabilities={k:.8*w/total+.2/len(stats) for k,(p,w) in stats.items()}
    # Reproducible weighted random sample without replacement. Keep the
    # diagnostic RNG separate from the environment and the policy RNG.
    def key(k):
        u=(int(hashlib.sha256(f'ECM27_SGS_v1/{k}'.encode()).hexdigest()[:13],16)+1)/(2**52+1)
        return -math.log(u)/probabilities[k]
    return sorted(probabilities,key=key)[:n],probabilities

def main():
    assert math.isclose(beta(.2),beta(.8)) and beta(.5)>beta(.95)>beta(1)>0
    data=sorted(rows())
    cases=defaultdict(list)
    for job,idx,scene,face,hit,depth,why,src in data:
        if face in ('y_pos','y_neg'):cases[scene].append(hit)
    assert len(cases)>=6
    sample,w=draw(cases,6)
    assert len(set(sample))==6 and all(v>0 for v in w.values()) and abs(sum(w.values())-1)<1e-7
    m,n,t=compare(data)
    lines=['# Success-weighted contact trials','',
        f'{len(data)} completed wall approaches on {len(cases)} starts. Suggested diagnostic starts for the two Y walls include '+', '.join(map(str,sample))+'.',
        '',f'On {m} repeated start and face pairs, uniform sampling assigned {100*n:.1f}% of its probability to a final outcome that differed from the earlier majority. Success weighting assigned {100*t:.1f}%. Ties in earlier trials defaulted to a miss.',
        '', 'This is a retrospective comparison of trial selection across changing controllers. It measures how often the outcome surprised the earlier majority. It cannot establish a score or a training gain. Each pair uses its own latest available job as a holdout.',
        '', 'The [UWLab success-guided sampler](https://github.com/UW-Lab/UWLab/blob/main/source/uwlab_tasks/uwlab_tasks/manager_based/manipulation/nist/mdp/events.py#L322-L339) favors recent success near 50%. Here the sampling unit is a public development reset, with eight recent approaches, half a prior success and half a prior failure, and a 20% uniform component. No change to the locked 20-start trial or deployed controller.',
        '','| Start | Recent Y hits | Smoothed success | Chance on first draw | Selected |','|---:|---:|---:|---:|---|']
    for k,h in sorted(cases.items(),key=lambda kv:-w[kv[0]]):
        p,_=priority(h)
        lines.append(f'| {k} | {sum(h[-8:])}/{len(h[-8:])} | {100*p:.1f}% | {100*w[k]:.2f}% | {"yes"if k in sample else ""} |')
    atomic(O/'GalBot-success-sampling.md','\n'.join(lines)+'\n')
    atomic(O/'GalBot-success-sampling.json',json.dumps(dict(choices=sample,rows=data),indent=2))
    print(*lines[2:5:2],sep='\n')
if __name__=='__main__':main()
