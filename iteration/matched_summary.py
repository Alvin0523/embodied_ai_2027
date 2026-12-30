"""Report matched 24-second diagnostics separately from completed competition episodes."""
from intent_report import audit,done,O,atomic,stamp
from collections import Counter
import json
experiments=[
    ('Hand targets',[7,8],[('aligned','Original'),('intent','Hand targets')]),
    ('Demo retrieval',[9],[('intent','Hand targets'),('retrieve','Plus retrieval')]),
    ('Readiness',[10],[('intent','With template'),('direct','Learned switch')]),
    ('Motion estimate',[11],[('direct','Original motion estimate'),('calibrated','Corrected motion estimate')])]
def stage(i):return f'guarded{i}'
def publish(last=11):
    rows=audit([stage(i) for i in range(7,last+1)])
    pairs=Counter(r['seed'] for r in rows)
    assert len(pairs)==4*(last-6) and set(pairs.values())=={2} and 42 not in pairs
    assert len(set((x['start_yaw'],*x['wrist_xyz']) for x in rows))==len(pairs)
    assert all(r['steps']==1200 for i in range(7,last+1) for r in done(stage(i)).values())
    lines=['# What worked across different starting positions?','',stamp()+' · GalBot simulation · Each pair shares one verified starting pose. Each trial runs for 24 simulated seconds.',
        '','The first 48 trials all reused seed 42. This comparison excludes those trials. The simulator can diverge even with matching starts. Each comparison changes a different part of the controller and uses new seeds. Compare rows within each experiment. These are development trials. None is a full competition score.',
        '','| Experiment | Controller | Trials | Switched to opener | Stable lid | Stable after switch¹ | Pickup enabled | Early | Right close | Part lift |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    scores={(i,k):r['scores'] for i in range(7,last+1) for k,r in done(stage(i)).items()}
    def counts(a):
        return [len(a),sum(x['transfer'] is not None for x in a),sum(x['stable'] for x in a),sum(x['transfer'] is not None and x['stable'] and scores[int(x['stage'][7:]),x['k']]['1b_lid_stable_open']>=x['transfer']/50 for x in a),sum(x['unlock'] is not None for x in a),sum(x['early'] for x in a),sum(x['first_close'] is not None for x in a),sum(x['lift'] for x in a)]
    for name,ix,modes in experiments:
        if max(ix)>last:continue
        for mode,label in modes:
            a=[x for x in rows if x['stage'] in [stage(i) for i in ix] and x['opening']==mode]
            assert len(a)==4*len(ix)
            lines.append('| '+name+' | '+label+' | '+' | '.join(map(str,counts(a)))+' |')
            print(name,label,counts(a))
    lines+=['| **Total** | All variants | '+' | '.join(map(str,counts(rows)))+' |','',
        '¹ The time of the stable opening event followed the change to the opening model. The approach controller can also lift a lid. A switch can occur too late or with the wrong alignment. No causal claim follows from the event order. A 1 cm part lift alone cannot confirm a pickup.','',
        'The pickup lock checks the head image for an open and settled chamber. An early unlock would precede the scored stable opening. No new right-hand grip may start while locked. An open gripper could still touch an object.','',
        '## Review the videos','',
        ' · '.join(f'[Batch {j}](GalBot-guarded{j}-all.mp4)' for j in range(7,last+1)),'',
        '[Seed 1723 with wrist views](GalBot-open-no-grip.mp4) · [Wrist cameras](GalBot-handle-views.jpg) · [Research and training decisions](GalBot-what-to-use.md) · [Trial records](GalBot-matched.json)','',
        '## Timing by starting pose','',
        'Times are simulated seconds from reset. A dash means the event did not occur within the preview.','',
        '| Batch | Seed | Variant | Heading | Switch | Stable lid | Enabled | Right close | Part lift |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    def fmt(t):return f'{t:.2f}' if t is not None else '—'
    def ticks(t):return fmt(t/50 if t is not None else None)
    for x in sorted(rows,key=lambda r:(r['seed'],r['opening'])):
        i=int(x['stage'][7:])
        s=scores[i,x['k']]
        x['event_times_s']=s
        lines.append('| '+' | '.join([str(i),str(x['seed']),x['opening'],f"{x['start_yaw']:.2f}°",ticks(x['transfer']),fmt(s.get('1b_lid_stable_open')),ticks(x['unlock']),ticks(x['first_close']),fmt(s.get('2_part_lifted_1cm'))])+' |')
    atomic(O/'GalBot-matched.json',json.dumps(rows,indent=2))
    atomic(O/'GalBot-matched.md','\n'.join(lines)+'\n')
    print('TOTAL',counts(rows))
if __name__=='__main__':
    import sys
    publish(int(sys.argv[1]) if len(sys.argv)>1 else 11)
