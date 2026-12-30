"""Report local restored vs continuous motion, never autonomous scores."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys
from generalist_report import O
from confirm_watch import atomic,stamp
def check(label='held-v1'):
    root=Path('out/recheck/contact-parity')/label
    file=root/'evidence.json'
    data=json.loads(file.read_text())
    assert data['source']==json.loads((root/'trial.json').read_text())
    assert data['source']['sha256']==hashlib.sha256((root/'commands.npy').read_bytes()).hexdigest()
    assert data['source']['category']=='assisted_parity' and len(data['cases'])==24
    cuts=data['source']['cuts']
    assert cuts==[1232,1984,2040,2244]
    arm={True:'Scene and drives',False:'Scene only'}
    by=[]
    for i,(k,name)in enumerate(zip(cuts,['After lift','Before floor contact','Leaving floor','First wall press'])):
        assert data['held'][str(k)]['valid']
        for mode in (False,True):
            trials=[x for x in data['cases']if x['tick']==k and x['augmented']==mode]
            assert [r['repeat']for r in trials]==[0,1,2]
            for r in trials:
                a,b=r['reference_bits'],r['restored_bits']
                assert len(a)==len(b)==48 and set(a+b)<={'0','1'}
                assert r['contact_divergences']==sum(c!=d for c,d in zip(a,b))
                assert r['eligible']
                if r['admitted']:
                    assert r['initial']['strict'] and r['matched'] and r['sustained_match']
                    assert r['peak']['bound_deg']<=2 and r['peak']['rel_mm']<=3
            counts=[sum(r['initial']['strict']for r in trials),sum(r['admitted'] for r in trials)]
            vals=[max(r['peak'][f] for r in trials) for f in ('rel_mm','sponge_mm','bound_deg')]
            by.append(dict(phase=name,tick=k,mode=arm[mode],readback=counts[0],passed=counts[1],
                relative_mm=vals[0],absolute_mm=vals[1],angle_bound=vals[2],contact_delta=max(r['contact_divergences']for r in trials)))
    assert data['all_augmented_match']==all(b['passed']==3 for b in by[1::2])
    def total(rows):return sum(b['passed']for b in rows)
    title='GalBot held-sponge restart check'
    job=(root/'job.id').read_text().strip()
    lines=['# '+title,'',f'{stamp()} · Local diagnostic {job} · One uninterrupted trajectory, four cuts, three restarts per method per cut.',
           '',f"Scene-only restarts passed **{total(by[::2])}/12** checks. Restoring action history, wheel state and actuator targets as well passed **{total(by[1::2])}/12**.",
           '', 'Use the passing cuts to debug short motions. Floor transitions still fail the angular check. Keep learning and final evaluation on independent, complete episodes until new states have passed separately.',
           '', '| Start | Restore | Initial match | Passed | Relative drift mm | Sponge drift mm | Angle bound ° | Different contact ticks |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in by:
        lines.append('| {phase} ({tick}) | {mode} | {readback}/3 | {passed}/3 | {relative_mm:.2f} | {absolute_mm:.2f} | {angle_bound:.2f} | {contact_delta} |'.format(**r))
    lines+=['','Each branch follows 48 identical simulator commands over 0.96 seconds. Drift columns give maxima over three repeats. Relative drift measures the sponge in the wrist frame. The angle check sums wrist and sponge rotation drift, a conservative upper bound. The limits were 3 mm relative drift, 4 mm absolute drift for each body, a 2° angle bound and 0.03 rad jaw error. The held load, readback and contact timing must also agree.',
        '', 'The contact sensor identifies sponge against chamber. It cannot distinguish one surface from another. Contrast alone does not verify camera continuity. These within-run repeats share one solver process and one reference. They give no estimate of autonomous task success.',
        '', 'The development trace uses saved commands from trial 101426/2. No hidden state enters participant inference. No model was trained on these cases.',
        '',f'[Raw physics evidence]({file.resolve()}) · [Frozen comparison code]({(root/"check.py").resolve()}) · [Research and code](GalBot-rl-code-review.md) · [Decision log](../log.md)','']
    atomic(O/'GalBot-held-resets.md','\n'.join(lines))
    atomic(O/'GalBot-held-resets.json',json.dumps(dict(job=job,trial=label,results=by),indent=2))
    print(lines[4])
if __name__=='__main__':check(*sys.argv[1:])
