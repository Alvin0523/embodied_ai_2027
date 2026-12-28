"""Read-only policy reviewer. Includes completed sibling and rejected prefixes.
Outputs under generalist-audit only. No calls to inference or simulator."""
from pathlib import Path
import json,sys
import numpy as np,torch
from generalist_audit import D,BASE,write,read,digest,LID
from generalist_audit_pair import validate_pair,check,pins
from generalist_audit_v2 import digest_file,npz
import generalist_audit_sync_check as sync
import generalist_audit_anchor_check as measured
from generalist_audit_signed import audit
from generalist_audit_headtohead import trace
def denied_case(root,spec):
    log=root.parent/f'scene-{root.name}.log'
    if not log.exists()or 'arm target coordinates must be within +/-10 metres' not in log.read_text(errors='replace'):
        return None
    f,=(root/'run').glob('episodes/*/*/*/events.jsonl')
    lines=[json.loads(x)for x in f.read_text().splitlines()]
    a=[x for x in lines if x['type']=='action']
    events={x['point']:x['sim_time_s']for x in lines if x['type']=='score_point'}
    assert all(x['step']==i and abs(50*x['sim_time_s']-i)<1e-3 for i,x in enumerate(a,1))
    assert read(root/'run/local-scene.json')['seed']==spec['scene']
    assert read(f.parent/'manifest.json')['recorded_steps']==len(a)<spec['steps']
    assert read(f.parent/'score.json')['process_score']==len(events)
    x,y=[np.array([q[name]for q in a],np.float32)for name in ('values','applied_values')]
    ids=[0,1,2,7,8,9]
    assert np.array_equal(x[:,ids],y[:,ids])and np.max(abs(x[:,ids]))<=10
    return dict(accepted=len(a),events=events,action_sha=digest(x),applied_sha=digest(y),peak_coordinate_m=float(abs(x[:,ids]).max()),
      last_targets=x[-1,ids].tolist(),status='Out-of-range target',limitation='Server accepted prefix only. No prediction ledger after client error.')
def summarize(row,spec):
    folder=Path(row['folder'])
    proof=row['ledger']['checkpoint']
    z=npz(folder,'robot')
    cmd=npz(folder,'trace')['cmd']
    signed=audit(z,cmd,len(cmd),proof['prior_pos'],proof['prior_rot'])
    analysis=trace(row,{})
    close=row['outcome']['first_close']
    return dict(status='Verified',accepted=len(cmd),close=close,premature=row['outcome']['premature'],events=row['events'],
        tracking=signed,approach=analysis,ledger=row['ledger'],first_rgb=row['ledger']['first_rgb'])
def review(root):
    job=(root/'job.id').read_text().strip()
    d=read(root/'dispatch.json')
    script=d['script']
    if script not in ('night_generalist_pair6','night_generalist_pair7','night_generalist_pair9'):return []
    assert digest_file(root/'plan.json')==d['plan_hash']
    assert digest_file('iteration/'+script+'.py')==d['entry_hash']
    records=[]
    for i,entry in enumerate(read(root/'plan.json')):
        validate_pair(entry['cases'])
        spec=entry['cases'][0]
        if not set(s['scene']for s in entry['cases']).issubset({6361,5523,5213,7458}):continue
        if spec['steps']<1200 or spec['prefix']!=4:continue
        path=root/job/str(i)
        if script=='night_generalist_pair9':
            schema=sync
            assert d['entry_hash']==sync.PINS['iteration/night_generalist_pair9.py']
        else:
            schema=pins(script)
            if Path(spec['checkpoint']).parents[2]==measured.ROOT:schema=measured
        complete=(path/'summary.json').is_file()
        if complete:rows,rate=check(root,path,entry,schema)
        for j,s in enumerate(entry['cases']):
            dst=path/str(j)
            key=dict(job=job,index=f'{i}/{j}',scene=s['scene'],variant=s['variant'],limit=s['steps'],rng=s['rng'])
            if complete:
                obs=summarize(rows[j],s)
                obs['overlap_s']=rate['overlap']
            elif (dst/'summary.json').is_file():
                obs=summarize(schema.verify(dst,s),s)
                obs['partial_pair']=True
            else:
                obs=denied_case(dst,s)or dict(status='Pending',events={})
            x=dict(**key,**obs)
            print(job,x['index'],x['scene'],x['variant'],x['status'],x['events'],x.get('close'),x.get('tracking',{}).get('summary',{}).get('peak_mm'),flush=True)
            records.append(x)
    return records
def main():
    torch.set_num_threads(1)
    records=[]
    for p in sorted(BASE.glob('night-generalist-*/job.id')):
        if not any(k in p.parent.name for k in ('-v8-','-v9-','-v10-','-measured-')):continue
        records+=review(p.parent)
    output=['# Model-only preview inventory','',
         'Repeated development scenes. Failed command streams count among attempts. Their accepted prefix is separate from verified complete forecast ledgers. Peak tracking uses the largest 3D prior minus measured wrist gap in the first 1,200 ticks.','',
         '| Run | Scene | Model | Status | Accepted ticks | Stable at s | Right close tick | Peak gap mm |',
         '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |']
    for r in records:
        show=lambda x:'–' if x is None else str(x)
        error=r.get('tracking',{}).get('summary',{}).get('peak_mm')
        output.append(f"| {r['job']}/{r['index']} | {r['scene']} | {r['variant']} | {r['status']} | {show(r.get('accepted'))} | {show(r['events'].get(LID))} | {show(r.get('close'))} | {show(error)} |")
    (D/'continuation-inventory.md').write_text('\n'.join(output)+'\n')
    write('continuation-inventory.json',dict(rows=records))
if __name__=='__main__':main()
