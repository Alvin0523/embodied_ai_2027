"""Independent controls for measured reference, sync, late and support development pairs.
Only signed measurements and logged public action ledgers on CPU. No policy import.
"""
from pathlib import Path
import cv2,sys,numpy as np,torch
from generalist_audit import D,BASE,write,read,require,LID
from generalist_audit_pair import validate_pair,check,pins,PARALLEL,RUNNER
from generalist_audit_v2 import digest_file,npz
from generalist_audit_continuations import summarize,denied_case
from generalist_audit_tracking_support import values
import generalist_audit_sync_check as sync
import generalist_audit_support_check as support
import generalist_audit_anchor_check as measured
import generalist_audit_late_check as late
from generalist_audit_late_check import training
from generalist_audit_signed import onset
from generalist_audit import actual,action_ledger,context_check,outcome,PROMPT,STOCK,LID
from generalist_audit_v2 import npz
from generalist_audit_v6 import physical

def verify(folder,spec):
    source=read(folder/'source.json')
    require(source['prompt']==PROMPT and source['base']==spec['base']==STOCK,'prompt or base mismatch')
    require(spec['rate']==50 and spec['prefix'] in (1,2,4),'query schedule')
    require(all(source[k]==spec[k] for k in ('checkpoint','files','sha256')),'manifest mismatch')
    require(all(digest_file(k)==v for k,v in spec['files'].items()),'runtime source drift')
    proof=training(Path(spec['checkpoint']))
    require(proof['name']==spec['variant'] and proof['episodes']==802,'variant mismatch')
    require(all(proof[k]==source[k] for k in ('history','frame','schema','body_warp','flow_steps','sha256','prior_pos','prior_rot')),
            'checkpoint differs from source')
    summary=read(folder/'summary.json')
    sent,applied,events=actual(folder,spec,summary)
    robot,trace,flow=[npz(folder,k) for k in ('robot','trace','flow')]
    ledger=action_ledger(spec,trace,robot,flow['code'],sent,applied)
    ledger.update(checkpoint=proof,**context_check(robot,flow['context']))
    ledger.update(physical(flow,robot,proof))
    require(ledger['queries']==summary['queries'],'query count')
    details=outcome(sent,events,robot)
    require(all(details[k]==summary[k] for k in ('first_close','closes','opens','premature')),'hand timing')
    require(events.get(LID)==summary['stable'],'stable timing')
    left=np.flatnonzero(sent[:,14]<0)
    details['left_close']=int(left[0]) if len(left) else None
    return dict(folder=str(folder),variant=spec['variant'],scene=spec['scene'],steps=len(sent),events=events,
        rate=spec['rate'],prefix=spec['prefix'],score=len(events),complete=summary['complete'],
        source_reviewed=True,ledger=ledger,outcome=details)




def validator(root,entry,script):
    assert digest_file(PARALLEL)==RUNNER
    c=Path(entry['cases'][0]['checkpoint']).parents[2]
    if script in ('night_generalist_pair9','night_generalist_pair12'):
        mod=sync if script=='night_generalist_pair9'else support
        assert digest_file('iteration/'+script+'.py')==mod.PINS['iteration/'+script+'.py']
        assert mod.ROOT==c
        return mod
    assert script=='night_generalist_pair6'
    mod=pins(script)
    if c==late.ROOT:return sys.modules[__name__]
    if c==measured.ROOT:return measured
    return mod
def drift(r):
    f=Path(r['folder'])
    z=npz(f,'robot'); cmd=npz(f,'trace')['cmd']
    t=z['tick'][:300]
    v=values(z['q'][:300],z['prev'][:300],cmd)
    error=v['pos'].max(1)
    hand=v['pos'].argmax(1)
    proj=v['projection'][np.arange(300),hand]
    over=error>250
    return dict(first_11_queries_over_train_p99=onset(t,error,197.65,11),
        over250=int(over.sum()),outward=int((proj[over]>0).sum()),
        peak_prior_gap_mm=np.round(v['pos'].max(0),1).tolist(),
        peak_prior_angle_deg=np.round(v['angle'].max(0),1).tolist(),
        tail_median_gap_mm=np.round(np.median(v['pos'][-30:],0),1).tolist())
def compare(row,old):
    f=Path(row['folder']); g=Path(old['folder'])
    def first_rgb(folder,cam):
        v=cv2.VideoCapture(str(next(folder.glob('run/episodes/*/*/*/'+cam+'_camera_rgb.mp4'))))
        ok,img=v.read();v.release();assert ok
        return img.astype('f')
    left=npz(f,'trace')['frames'];right=npz(g,'trace')['frames']
    views={}
    for k,cam in enumerate(('first_person','left_hand','right_hand')):
        a,b=first_rgb(f,cam),first_rgb(g,cam)
        views[cam]=dict(identical_raw_hash=bool(left[0,k]==right[0,k]),
            initial_decoded_mae_255=round(float(np.mean(abs(a-b))),2),
            first_10_queries_unique=len(set(left[:10,k])),all_unique=len(set(left[:,k])))
    return dict(reference=old['folder'],scene=old['scene'],initial_robot_match=
        row['ledger']['reset_robot_sha256']==old['ledger']['reset_robot_sha256'],views=views,
        initial_public_context_equal=np.array_equal(npz(f,'flow')['context'][0],npz(g,'flow')['context'][0]),
        reference_drift=drift(old),events=old['events'])
def inspect(tag):
    assert tag.startswith(('v9-','v10-','v11-','v12-','v8-'))and Path(tag).name==tag
    folder=BASE/('night-generalist-'+tag)
    if not(folder/'job.id').exists():return
    job=(folder/'job.id').read_text().strip()
    d=read(folder/'dispatch.json')
    script=d['script'];assert digest_file(folder/'plan.json')==d['plan_hash']
    assert d['entry_hash']==digest_file('iteration/'+script+'.py')
    records=[]
    for i,entry in enumerate(read(folder/'plan.json')):
        validate_pair(entry['cases'])
        s=entry['cases'][0]
        if not set(z['scene']for z in entry['cases']).issubset({6361,5523,5213,7458}):continue
        if s['prefix']!=4 or s['steps']<1200:continue
        schema=validator(folder,entry,script)
        path=folder/job/str(i)
        complete=(path/'summary.json').is_file()
        if complete:
            rows,timing=check(folder,path,entry,schema)
        for j,sp in enumerate(entry['cases']):
            dst=path/str(j)
            basic=dict(job=job,index=f'{i}/{j}',scene=sp['scene'],variant=sp['variant'],rng=sp['rng'])
            if not(dst/'summary.json').is_file():
                item=denied_case(dst,sp)or dict(status='Pending',events={})
            else:
                r=rows[j]if complete else schema.verify(dst,sp)
                item=summarize(r,sp)
                item.update(drift=drift(r),pair_complete=complete)
                if complete:item['timing']=timing
                if sp['scene']in (6361,5523):
                    wrist='wrist'in sp['variant']
                    ref=BASE/('night-generalist-v6-wrist'if wrist else 'night-generalist-v6-forecast')
                    ctrl=read(ref/'plan.json')[0]['cases'][j]
                    assert ctrl['scene']==sp['scene']
                    f=ref/(ref/'job.id').read_text().strip()/'0'/str(j)
                    old=pins('night_generalist_pair6').verify(f,ctrl)
                    item['comparison']=compare(r,old)
            x=dict(**basic,**item);records.append(x)
            print(job,x['index'],x['scene'],x['variant'],x['status'],x['events'],x.get('close'),x.get('drift',{}))
    write('new-pair-'+job+'.json',dict(job=job,panel=tag,rows=records,
       limits='Development pairs only. Initial camera hash equality and compressed video MAE test input similarity, not attention to images. 250 mm is a drift diagnostic only.'))
if __name__=='__main__':
    torch.set_num_threads(1)
    for tag in sys.argv[1:]:inspect(tag)

