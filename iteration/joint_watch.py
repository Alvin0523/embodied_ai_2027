from joint_detail import details
import transfer_detail,approach_detail,confirm_detail
from drive_detail import D,detail
from progress_watch import O,R,F,read,atomic,summaries
from pathlib import Path
import datetime,json,os,subprocess,time,traceback,fcntl,re,html
J=Path('out/joint-pilot')
names={'ct-approach-tracking':'Test wrist tracking error input','ct-approach-continuity':'Test wrist target continuity','ct-approach-shadow':'Compare demonstration and autonomous feedback','ct-approach-isolate':'Compare base and arm alignment','ct-approach-ref':'Test pickup after recorded approach','ct-transfer-fit':'Continue training on 802 episodes','ct-transfer-test':'Test continued fits','ct-drive-fit':'Train with motion-weighted loss','ct-drive-test':'Evaluate motion-weighted checkpoints','ct-drive-overlap':'Compare overlapping predictions','ct-drive-repeat':'Confirm stable opening','ct-drive-full':'Run full episode','ct-wholecache':'Encode the remaining training demonstrations','ct-nativecache':'Encode RGB and task','ct-largefit':'Train pickup on 802 episodes','ct-joint-fit':'Fine-tune native action expert','ct-large-eval':'Pickup · starts 1 and 18','ct-large-next':'Pickup · starts 68 and 778','ct-large-more':'Pickup · starts 377 and 130','ct-native-first':'Native · 1,000 updates','ct-native-final':'Native · 3,000 updates'}
names.update({'ct-phase-cache':'Encode opening instructions','ct-short-fit':'Fit opening expert'})
names.update({'ct-check-'+k:v for k,v in confirm_detail.titles.items()})
def update():
 q=subprocess.check_output(['squeue','-u',os.environ['USER'],'-r','-h','-o','%j|%T|%b'],text=True,timeout=25)
 active=[x.split('|') for x in q.splitlines() if x.split('|')[0] in names]
 running=sum(s=='RUNNING' for _,s,_ in active)
 fb=summaries(F);ct=summaries(R);jo=summaries(J)
 n=len(list((J/'features').glob('*.pt')))
 frames=len(list((J/'frames').glob('*.npz')))
 fit=[read(p) for p in sorted((J/'models').glob('*.json'))]
 nt=len(list((J/'models').glob('*.json')))
 nf=len(list((R/'models').glob('alltrain-*.json')))
 steps=[]
 for p in sorted((J/'logs').glob('fit-*.log')):
    log=p.read_text(errors='ignore')
    a=re.findall(r'^step (\d+) loss',log,re.M)
    steps.append(a[-1] if a else '—')
 stages=' · '.join(f"{title} ({sum(1 for j,s,_ in active if j==key and s=='RUNNING')})" for key,title in names.items() if any(j==key and s=='RUNNING' for j,s,_ in active))
 if 'ct-wholeframes|RUNNING' in q:stages+=(' · ' if stages else '')+'Align training frames on CPU'
 confirmation=confirm_detail.status()
 approach=approach_detail.collect()
 approach['confirmation']=confirmation
 trans=transfer_detail.current()
 finished={r['k'] for r in trans['trials'] if r['group']=='screen'}
 ok=({r["k"] for r in approach["tracking"]}==set(range(8)) and {r["k"] for r in approach["continuity"]}==set(range(8)) and {r["k"] for r in approach["shadow"]}==set(range(8)) and {r["k"] for r in approach["trials"]}==set(range(8)) and finished==set(range(8)) and len(trans['trials'])==11 and trans['full']['complete'] and len(jo)==16 and len(ct)==48 and (O/'GalBot-vision-readout-802.json').exists())
 status=stages or ('Waiting for Slurm' if active else 'Checks finished' if ok else f'Incomplete · inspect simulator logs · {len(finished)}/8 continued-fit tests, {len(approach["trials"])}/8 approach tests, {len(approach["shadow"])}/8 feedback checks, {len(approach["continuity"])}/8 wrist tests, {len(approach["tracking"])}/8 tracking tests')
 if not active and confirmation:status=confirmation['status']
 stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%d %b %Y · %H:%M SGT')
 def count(items,key):
    return sum(key in x['scores'] for x in items)
 def boxes(value,k):return f'<div><strong>{value}</strong>{k}</div>'
 body=f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>GalBot training</title><style>body{{max-width:1050px;margin:auto;background:#eef4f5;color:#10374b;padding:4vw;font:16px/1.5 system-ui}}header,section{{background:white;border-radius:16px;padding:22px;margin-bottom:18px;overflow:auto}}header{{background:#113148;color:white}}h1,h2{{line-height:1.2;margin:0 0 12px}}h1{{font-size:27px;margin-top:10px}}.box{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}}.box div{{background:#e4f6f0;color:#116152;border-radius:12px;padding:12px}}strong{{display:block;font-size:24px}}table{{width:100%;border-collapse:collapse;text-align:left}}td,th{{padding:9px;border-bottom:1px solid #d7e4e8}}th{{background:#edf3f4}}small{{display:block}}video{{width:100%}}a{{color:#006050}}</style>
<header>{stamp} · {running}/8 workers running<h1>{status}</h1><div class=box>{boxes(str(frames)+'/851','Aligned episodes')}{boxes(str(n)+'/851','GR00T inputs')}{boxes(str(nt)+'/8','Native checkpoints')}{boxes(str(nf)+'/4','Pickup models · 802')}{boxes(str(len(jo))+'/16','Native previews')}{boxes(str(len(ct))+'/48','Pickup trials')}</div></header>
<section><h2>Native GR00T · from reset and after a recorded approach</h2><p>96 balanced training episodes, 49 development episodes. Both models train the state and action projections with coordinated body, wrist and grip outputs. One also tunes the final transformer block. All 49 development episodes are excluded from both pilot fits. The extended feature cache covers 802 training episodes and these 49 development episodes. The 49 reserved tests stay out of the cache.</p>
<p>Latest logged updates per worker out of 3,000 · {', '.join(steps) or 'waiting for training'}</p>
<table><tr><th>Variant</th><th>Step</th><th>From reset</th><th>Stable lid</th><th>Part lift</th><th>Valid assisted</th><th>Assisted 1 cm</th><th>After ≥4 closes</th></tr>"""
 for j in (1000,3000):
    for mode in ['projection','lastblock']:
        rows=[x for x in jo if x['mode']==mode and x['step']==j]
        a=[x for x in rows if x['condition']=='autonomous'];b=[x for x in rows if x['condition']=='assisted' and x['valid']]
        body+=f"<tr><td>{'Projections' if mode=='projection' else '+ final block'}</td><td>{j}</td><td>{len(a)}/2</td><td>{count(a,'1b_lid_stable_open')}</td><td>{count(a,'2_part_lifted_1cm')}</td><td>{len(b)}</td><td>{count(b,'2_part_lifted_1cm')}</td><td>{sum(x['before_lift']>=4 and '2_part_lifted_1cm' in x['scores'] for x in b)}</td></tr>"
 body+="</table><h3>Development checks · mean of training seeds 27 and 42</h3><table><tr><th>Variant</th><th>Step</th><th>Right wrist · all</th><th>Right wrist · near close</th><th>Close commands near event</th></tr>"
 for j in (1000,3000):
    for mode in ['projection','lastblock']:
        runs=[r['dev'] for r in fit if r['mode']==mode and r['step']==j]
        if len(runs)!=2:continue
        def mean(k,v):return sum(r[k][v] for r in runs)/2
        body+=f"<tr><td>{'Projections' if mode=='projection' else '+ final block'}</td><td>{j}</td><td>{mean('all','right_mm'):.1f} mm</td><td>{mean('grasp','right_mm'):.1f} mm</td><td>{100*mean('grasp','close_rate'):.1f}% · demo {100*mean('grasp','label_rate'):.1f}%</td></tr>"
 body+='</table><p>Wrist error measures the first four commanded positions against recorded targets. Near close covers ±16 ticks around the first sustained right close. Simulator outcomes decide progression.</p><p>Preview scores are partial. Only completed, logged trials enter these tables. Training seeds are independent of simulator resets. The assisted fixture uses training example 68.</p></section><section><h2>Pickup specialist · assisted starts only</h2><table><tr><th>Input</th><th>Train</th><th>Trials</th><th>Valid starts</th><th>1 cm</th><th>Close then lift</th><th>Limited ticks</th></tr>'
 for pool in ['pilot96','alltrain']:
    for mode in ['state','wrist']:
        runs=[x for x in ct if x['mode']==mode and x['pool']==pool]
        valid=[x for x in runs if x['valid']]
        body+=f"<tr><td>{'State' if mode=='state' else 'State + wrist'}</td><td>{96 if pool=='pilot96' else 802}</td><td>{len(runs)}</td><td>{len(valid)}</td><td>{count(valid,'2_part_lifted_1cm')}</td><td>{sum(x['inspect_lift'] for x in valid)}</td><td>{sum(x['clipped_ticks'] for x in valid)}</td></tr>"
 body+='''</table><p>Review requires at least four close commands before a 1 cm height event. A grip can still slip. Only trials starting with the lid stably open and no earlier part lift are valid. All fixtures come from the training pool.</p>
<video controls muted preload="metadata" src="GalBot-extraction.mp4"></video><p>Training fixture 68 · pilot · both wrist-camera models on the right lift the part clear. This establishes extraction on this assisted start only. In <a href="GalBot-wrist.mp4">fixture 1</a> the part tipped back.</p></section>
<section><h2>Control checks</h2><p>The bounded wrist models needed no limit intervention in eight completed previews but achieved zero stable openings from four resets. The earlier GR00T controller remains the incumbent. The completion detector remains offline because it missed the stable autonomous opening and falsely triggered in closed-lid footage.</p>
<a href="GalBot-feedback.mp4">Feedback video</a> · <a href="GalBot-progress.html">Pickup detail</a> · <a href="GalBot-training-plan.html">Research and plan</a> · <a href="GalBot-lab.json">Trial data</a></section>
<script>setInterval(()=>{if([...document.querySelectorAll('video')].every(v=>v.paused))location.reload()},30000)</script></html>'''
 transfer=trans
 body=body.replace('</header>','</header>'+confirm_detail.panel(confirmation)+approach_detail.html(approach)+transfer_detail.html(transfer)+detail())
 body=body.replace('<section><h2>Control checks',details(O)+'<section><h2>Control checks')
 atomic(O/'GalBot-lab.json',json.dumps(dict(time=stamp,state=status,workers=running,approach=approach,transfer=transfer,frames=frames,features=n,dev=fit,checkpoint_count=nt,steps=steps,pickup=ct,native=jo,feedback=fb),indent=1))
 atomic(O/'GalBot-lab.html',body)
 print(stamp,status,running,n,steps,len(ct),len(jo),flush=True)
 return confirmation.get('status')=='Review results' and ok and len(jo)>=16 and len(ct)>=48 and n>=851 and not active and (O/'GalBot-vision-readout-802.json').exists() and (D/'status.json').exists() and read(D/'status.json')['stage']=='review'
if __name__=='__main__':
 lock=open(J/'watch.lock','a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while not (J/'STOP').exists() and time.time()<float(Path('out/galbot-live/deadline').read_text()):
    try:
        if update():break
    except Exception:traceback.print_exc()
    time.sleep(20)
