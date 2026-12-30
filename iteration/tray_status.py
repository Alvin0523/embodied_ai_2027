"""Refresh while the bounded study is active. Only post-run artifacts are read."""
from aim_campaign import *
from sponge_audit import annotate,candidate
from tray_clip import video
import html
def update():
    q=queue()
    run=[j for j in q if j[1].startswith(('ct-check-guardedC','aim-train','tray-')) and j[2]=='RUNNING']
    trials=[]
    for i in range(11,100):
        if not (S/stage(i)).exists():continue
        for k,v in sorted(done(stage(i)).items()):
            trials.append((stage(i)[-3:]+'-'+str(k),v))
    probes=[(p.parent.name.rsplit('-',1)[0],annotate(read(p),p.parent)) for p in sorted((F/'assisted').glob('*/summary.json'))]
    clips=[]
    for label,v in trials+probes:
        if v['release_tick'] is None:continue
        name='GalBot-release-'+label
        path=O/(name+'.mp4')
        if path.exists():v['video']=path.name
        else:
            f=next((F/'assisted').glob(label+'-*/summary.json')).parent if v.get('assisted') else folder(v)
            clips.append((f,name))
    for label,v in trials:
        if '4a_sponge_picked_up' in v['scores']:annotate(v,folder(v))
    now=stamp();active=sum(j[-1] for j in run)
    note=(R/'status').read_text()
    if active and any(j[1].startswith('tray-') for j in run):note='Assisted placement checks, excluded from autonomous totals'
    if not active and (R/'FINISHED').exists():note='This comparison has finished'
    if not active and not (R/'FINISHED').exists():note='Between jobs or paused. Check the queue and alerts.'
    record=dict(updated=now,gpus=active,status=note,autonomous=trials,assisted=probes)
    atomic(O/'GalBot-tray.json',json.dumps(record,indent=2))
    page=['''<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=refresh content=20><meta name=viewport content="width=device-width,initial-scale=1"><title>Chamber service | Live test</title>
<style>body{margin:4% auto;padding:0 3%;max-width:1150px;background:#0d1824;color:#e4edf9;font:16px system-ui}b,a{color:#67e3c1}p,small{color:#bacde2;line-height:1.55}header{display:flex;gap:2.2em;flex-wrap:wrap;padding:1.4em 0;border-block:1px solid #2e4259;margin:1.6em 0}strong{display:block;font-size:2em}div{overflow:auto}h1{font-size:2.2em;margin:1em 0 .3em}h2{margin:1.5em 0 .4em}td,th{white-space:nowrap;text-align:left;padding:.64em;border-bottom:1px solid #243850}table{font-size:14px;width:100%;border-collapse:collapse}th{color:#9bb8d6}em{color:#ffd084;font-style:normal}tr:hover{background:#112b3c}</style>
<a href="GalBot-packing.html">All packing trials</a> &nbsp; <a href="GalBot-tray.json">Trial records</a> &nbsp; <a href="GalBot-alerts.txt">Alerts</a><h1>From the chamber to the packing box</h1>''']
    page+=[f'<p>{now} &nbsp; · &nbsp; <b>{active} GPUs running</b> &nbsp; · &nbsp; {html.escape(note)}</p><header>']
    data=[r for _,r in trials]
    vals=[len(data),sum(stable(r) for r in data),sum(r['carry_tick'] is not None for r in data),sum(r['release_tick'] is not None for r in data),sum(placed(r) for r in data),sum(placed(r) and candidate(r) for r in data)]
    for title,n in zip(['From reset','Stable lid','Carry started','Release sent','Stable after release','Sponge hold candidates'],vals):
        page+=[f'<span><strong>{n}</strong>{title}</span>']
    page+=['</header><p>Counts cover completed trials since C11. Repeat starts share seeds. The robot estimates a hold from wrist motion and finger position. The simulator scores placement after a second of stillness inside the box. A release command alone earns no credit here.</p>']
    for assisted,items in [(False,trials),(True,probes)]:
        if assisted:
            page+=['<h2>Assisted tests</h2><p>Excluded from the totals. A1 used demonstration commands. A2 and later tests used recorded pickups. A4 adds camera and wrist feedback. A5 tests the transition to the sponge. A6 adds camera-guided base and wrist motion for the sponge. A plausible start requires the lift event and measured finger loading at the handoff. A sponge point can come from a bump. Hold candidates additionally need closure and six raised, loaded finger readings. Inspect video for actual contact.</p>']
        else:page+=['<h2>Autonomous tests</h2><p>All times are in simulated seconds. A 1 cm lift can also occur if the part tips. Video links show recorded camera frames.</p>']
        page+=['<div><table><tr><th>Trial</th><th>Start</th><th>Method</th><th>Lid stable</th><th>Lift</th><th>Hold estimate</th><th>Release</th><th>Box stable</th><th>Sponge 1 cm</th><th>Hold evidence</th><th>Video</th></tr>']
        for label,v in sorted(items,key=lambda t:(placed(t[1]),t[1]['release_tick'] is not None,t[0]),reverse=True):
            hits=v['scores']
            what='F'+str(v['pair'])+' '+v.get('rotation','') if assisted else v.get('aim','Original')+(' + local' if v.get('use_descent') else '')
            if 'post_pair' in v:what+=' / post F'+str(v['post_pair'])
            if 'sponge_method' in v:what+=' / '+v['sponge_method']
            if v.get('pickup_correction'):what+=' / pickup correction'
            if v.get('rim_control'):what+=' / '+v.get('rotation','camera feedback')
            info=('plausible' if v['plausible_start'] else 'invalid start') if assisted else ('lost' if v.get('grip_lost') else 'carry' if v['carry_tick'] is not None else None)
            if v.get('premature') or v.get('premature_sponge') or v.get('early'):info='<em>early permit</em>'
            link='<a href="'+v['video']+'">Watch</a>' if 'video' in v else None
            cols=[label,v.get('ep',v.get('scene_seed')),what,hits.get('1b_lid_stable_open'),hits.get('2_part_lifted_1cm'),info,v['release_tick']/50 if v['release_tick'] else None,hits.get('3_part_in_box_stable'),hits.get('4a_sponge_picked_up'),v.get('sponge_evidence'),link]
            page+=['<tr>'+''.join('<td>'+('—' if item is None else str(item))+'</td>' for item in cols)+'</tr>']
        page+=['</table></div>']
    page+=['<p>F1 predicts wrist changes. F3 also predicts future hand movement. The four pickup variants compare a visual veto on the previous controller, relative targets, a learned grasp goal, and a combination that retains the previous base and left arm policy.</p></html>']
    atomic(O/'GalBot-tray.html',''.join(page))
    for f,name in clips:video(f,name)
    return bool(clips)
if __name__=='__main__':
    lock=open(F/'status.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not stopped() and not any((r/'STOP').exists() for r in (F,R)):
        try:
            if not update() and (R/'FINISHED').exists():break
        except Exception:traceback.print_exc()
        time.sleep(10)
