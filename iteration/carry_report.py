"""Separate offline reporting. Neither the evaluator nor the controller reads this report."""
from carry_submit import *
import sys
from grip_validation import folder,np
def audit(r):
    f=folder(r);g=np.load(f/'guard.npy');m=np.load(f/'lid-motion.npy')
    with np.load(f/'trace.npz') as z:cmd=z['cmd']
    close=cmd[:,15]<0
    starts=np.flatnonzero(close & ~np.r_[False,close[:-1]])
    permit=r.get('sponge_permit')
    if permit is not None:
        assert permit>=r['release_tick']+48
        post=np.load(f/'finish.npy')
        assert np.isfinite(post).all() and post[post[:,7]>0,0].min()==permit
        assert starts[starts>=permit].tolist()==([] if r.get('sponge_close') is None else [r['sponge_close']])
        starts=starts[starts<permit]
    assert (g[starts//4,2]>0).all()
    if r['permit'] is not None:
        i=r['permit']//4
        assert i>=35 and m[i,1]>=10 and m[i,2]==0 and min(g[i-35:i+1,1])>.69
    if r.get('carry_tick') is not None:
        assert r['grasp_tick']>=r['permit'] and close[r['grasp_tick']:r['carry_tick']].all()
        assert not (starts>=r['carry_tick']).any()
        assert np.isfinite(np.load(f/'carry.npy')).all()
    seeds=re.findall(r'Environment seed\s*:\s*(\d+)',(f/'run/server.log').read_text(errors='replace'))
    assert seeds and int(seeds[-1])==r['scene_seed']
    return dict(batch=r['stage'],k=r['k'],seed=r['scene_seed'],opening=r['approach'],pair=('E'+str(r['carry_pair']) if r.get('event_study') else r.get('carry_pair')),
                yaw=r['heading']['reset_yaw_deg'],scores=r['scores'],early=r['premature'],
                finish=r.get('finish_pair'),descent=r.get('use_descent'),lost=r.get('grip_lost'),early_sponge=r.get('premature_sponge',False),
                **{k:r.get(k)/50 if r.get(k) is not None else None for k in ('permit','first_close','carry_tick','release_tick','sponge_permit','sponge_close')})
def publish():
    jobs=queue()
    running=sum(j[-1] for j in jobs if j[2]=='RUNNING' and j[1].startswith(('ct-check-guardedC','carry-fit')))
    data=[];clips=[];batches=[]
    for specfile in sorted(S.glob('guardedC[0-9][0-9].json')):
        s=specfile.stem
        a=done(s)
        batches.append(s[-3:]+' '+str(len(a))+'/'+str(len(read(specfile))))
        for k,r in sorted(a.items()):
            p=R/'logs'/f'audit-{s}-{k}.json'
            if not p.exists():atomic(p,json.dumps(audit(r)))
            x=read(p)
            if r.get('carry_tick') is not None and not x['early']:
                name=f'GalBot-{s}-{k}'
                if not (O/(name+'.mp4')).exists():clips.append((s,k,r['steps'],name))
                else:x['video']=name+'.mp4'
            data.append(x)
    a=[v for v in data if v['pair'] is not None]
    success=lambda v:'3_part_in_box_stable' in v['scores'] and not v['early'] and v['release_tick'] is not None and v['scores']['3_part_in_box_stable']>=v['release_tick']
    counts=[len(a),sum('1b_lid_stable_open' in v['scores'] for v in a),sum(v['carry_tick'] is not None for v in a),sum(v['release_tick'] is not None for v in a),sum(success(v) for v in a)]
    now=stamp()
    note=(R/'status').read_text() if (R/'status').exists() else 'Evaluating from reset'
    atomic(O/'GalBot-packing.json',json.dumps(dict(updated=now,running=running,status=note,rows=data),indent=2))
    out=['''<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=30><meta name=viewport content="width=device-width, initial-scale=1"><title>GalBot packing</title>
<style>body{margin:4% auto;padding:0 3%;max-width:1180px;font:16px system-ui;background:#101c2b;color:#e8eef4}section{display:flex;flex-wrap:wrap;gap:2em}b,a{color:#72e8c8}strong{font-size:2rem;display:block}td,th{white-space:nowrap;text-align:left;padding:.6rem;border-bottom:1px solid #284258}p{line-height:1.6;color:#c6d3df}div{overflow:auto}table{font-size:14px;width:100%;border-collapse:collapse}</style>
<a href="GalBot-pack-vs-hold.mp4">Demo and earlier pickup</a> · <a href="GalBot-packing.json">Trial data</a>
<h1>From chamber to packing box</h1>''', f'<p>{now} · {running} GPUs running · {html.escape(note)}<br>{" &nbsp; ".join(batches)}</p><section>']
    for value,title in zip(counts,['Finished trials','Stable lid','Carry started','Release commanded','Box event and release']):
        out.append(f'<span><strong>{value}</strong>{title}</span>')
    out+=['</section><p>Times in simulated seconds. The carry signal estimates a grasp from joint and wrist motion. Only the simulator confirms stable placement. C00 tested the lid check alone and is excluded from the totals. Repeated starts can give different outcomes.</p><div><table><tr>']
    for h in ['Run','Start','Opener','Model','Lid stable','Permit','Close','Lift 1 cm','Carry','Release','In box','Sponge permit','Grip','Sponge lifted','Video']:out.append(f'<th>{h}</th>')
    out.append('</tr>')
    for v in sorted(data,key=lambda v:(success(v),v['carry_tick'] is not None,v['batch']),reverse=True):
        t=v['scores']
        out.append('<tr>')
        for z in [v['batch'][-3:]+'-'+str(v['k']),v['seed'],v['opening'],v['pair'],t.get('1b_lid_stable_open'),'EARLY' if v['early'] else v['permit'],v['first_close'],t.get('2_part_lifted_1cm'),v['carry_tick'],v['release_tick'],t.get('3_part_in_box_stable'),'EARLY' if v.get('early_sponge') else v.get('sponge_permit'),v.get('sponge_close'),t.get('4a_sponge_picked_up')]:
            out.append('<td>'+('—' if z is None else f'{z:.2f}' if isinstance(z,float) else str(z))+'</td>')
        out.append('<td>'+(f'<a href="{v["video"]}">Watch</a>' if v.get('video') else '—')+'</td></tr>')
    out.append('</table></div><p>Models 1 and 3 predict changes to the last commands. Model 3 also trains on future base and arm displacement. Models 0 and 2 use absolute targets. E0 and E2 both use relative targets with a 40-step auxiliary goal. E2 doubles the loss weight on the 4–80 steps before release.</p>')
    atomic(O/'GalBot-packing.html',''.join(out))
    for s,k,end,name in clips:
        subprocess.run([sys.executable,'iteration/carry_clip.py',s,str(k),str(end),name,'2'],check=True,timeout=100)
    return bool(clips)
if __name__=='__main__':
    lock=open(R/'report.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not stopped() and not (R/'STOP').exists():
        try:
            again=publish()
            if not again and (R/'FINISHED').exists():break
        except Exception:traceback.print_exc()
        time.sleep(8)
