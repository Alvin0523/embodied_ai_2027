"""Update the workspace scoreboard, audit the observation lock, and render review candidates."""
from landing_queue import *
from grip_validation import folder,candidate
import numpy as np
from collections import defaultdict
names={'direct':'Prior approach and opener','fusion0':'Absolute · predicted points','fusion1':'Relative · predicted points','fusion2':'Absolute · detected + predicted','fusion3':'Relative · detected + predicted'}
reviewed={('guardedL01',1):'Confirmed hold through 24 s',('guardedL01',4):'Confirmed hold after regrip',('guardedL04',4):'Too little time to confirm retention'}
for i in range(4):
    names['left'+str(i)]='Left preference · '+('extra weighting' if i%2 else 'regular weighting')+(' + detected points' if i>=2 else '')
for key,value in list(names.items()):
    if key!='direct':names[key+'_w3']=value+' · pickup 3'
def inspect_one(r):
    d=folder(r)
    matches=re.findall(r'Environment seed\s*:\s*(\d+)',(d/'run/server.log').read_text(errors='replace'))
    assert matches and int(matches[-1])==r['scene_seed']
    p=np.load(d/'robot.npz')['p'][0,0]
    motion=np.load(d/'lid-motion.npy')
    guard=np.load(d/'guard.npy')
    cmd=np.load(d/'trace.npz')['cmd']
    close=cmd[:,15]<0
    starts=np.flatnonzero(close & ~np.r_[False,close[:-1]])
    assert (guard[starts//4,2]>0).all()
    if r['permit'] is not None:
        i=r['permit']//4
        assert i>=35 and motion[i,1]>=3 and motion[i,2]==0 and min(guard[i-35:i+1,1])>.69
    heading=r['heading']
    x=dict(batch=r['stage'],k=r['k'],mode=r['approach'],seed=r['scene_seed'],yaw=heading['reset_yaw_deg'],wrist=p.tolist(),
           stable=stable(r),enabled=r['permit'] is not None,early=r['premature'],close=r['first_close'] is not None,
           raised=lift(r),review=candidate(r),events=r['scores'],unlock=r['permit'],duration=r['steps']/50)
    if (d/'landmarks.npy').exists():
        a=np.load(d/'landmarks.npy')
        assert a.shape==(len(guard),28) and np.isfinite(a).all()
        x['detections']=a[:,[5,9,13]].sum(0).astype(int).tolist()
        x['approach_window']=a[40,:6].tolist()
    return x
def publish():
    plan=read(L/'plan.json')
    rows=[];seen=defaultdict(list);video=[]
    for s in plan:
        if s.startswith('land-'):continue
        for k,r in sorted(done(s).items()):
            dest=L/'audit'/f'{s}-{k}.json'
            if not dest.exists():
                x=inspect_one(r);atomic(dest,json.dumps(x))
            x=read(dest);x['camera_review']=reviewed.get((s,k));rows.append(x);seen[x['seed']].append([x['yaw']]+x['wrist'])
            if x['stable'] and not x['early']:
                f=f'GalBot-{s}-{k}'
                if not (O/(f+'.mp4')).exists():
                    subprocess.run([sys.executable,'iteration/landing_clip.py',s,str(k),str(r['steps']),f,'2'],check=True,timeout=100)
                video.append((int(x['review'])*3+int(x['raised'])+int(x['enabled']),x,f))
    for seed,a in seen.items():assert np.ptp(np.array(a),axis=0).max()<.002,(seed,a)
    assert len({tuple(a[0]) for a in seen.values()})==len(seen)
    q=queue()
    used=sum(t[-1] for t in q if t[2]=='RUNNING' and t[1].startswith(('ct-check-guardedL','land-')))
    out=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GalBot spatial controller</title><style>body{font:16px/1.5 system-ui;background:#eef3f4;color:#142e44;margin:auto;max-width:995px;padding:4vw}h1{font-size:30px}section,header{background:white;padding:22px 25px;border-radius:14px;overflow:auto;margin-bottom:18px}header{background:#122c44;color:#fff}b{color:#77e6c9}table{border-collapse:collapse;width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #d9e4eb}th{font-size:14px}a{color:#006657}video{max-width:100%}</style>',
        f'<header><b>GALBOT &nbsp; / &nbsp; ECM 2027</b><h1>Chamber alignment and opening</h1>{stamp()} · {used} GPUs running · {len(rows)} finished previews · {len(seen)} distinct starts</header>',
        '<section><h2>From reset to pickup</h2><p>The reference and new controllers share matched starting poses. Each preview starts from reset. A stable lid event does not verify left handle contact. A 1 cm lift needs camera review.</p><table><tr><th>Controller</th><th>Runs</th><th>Stable lid</th><th>Enabled</th><th>Early</th><th>Grip command</th><th>Part lift</th><th>Review</th></tr>']
    groups=defaultdict(list)
    for x in rows:groups[x['mode']].append(x)
    for mode,g in sorted(groups.items()):
        out.append('<tr><td>'+html.escape(names.get(mode,mode))+f'</td><td>{len(g)}</td>'+''.join(f'<td>{sum(x[k] for x in g)}</td>' for k in ['stable','enabled','early','close','raised','review'])+'</tr>')
    out+=['</table><p><a href="GalBot-spatial-trials.json">Verified starting poses and trial data</a> · <a href="GalBot-landing.json">Job log</a></p></section>']
    if (O/'GalBot-comparison-2539.mp4').is_file():
        out+=['<section><h2>Matched comparison · seed 2539</h2><video controls muted playsinline preload="metadata" src="GalBot-comparison-2539.mp4"></video><p>Both runs started at the same measured position. The spatial controller held the inside part at 24 seconds. The left gripper lost the handle during opening. <a href="GalBot-guardedL01-4.mp4">Seed 2447</a> shows a second hold after a regrip. The automatic review filter requires continuous grip, so it misses that case.</p><p><a href="GalBot-spatial-review.md">Experiment notes and manual review</a> · <a href="GalBot-alerts.txt">Issue history</a></p></section>']
    if video:
        out+=['<section><h2>Camera review</h2>']
        for j,(_,x,f) in enumerate(sorted(video,key=lambda z:-z[0])):
            out.append(f'<p><a href="{f}.mp4">{x["mode"]} · seed {x["seed"]}</a> · '+(x['camera_review'] or ('Review grip and retention' if x['review'] else 'No continuous grip detected'))+'</p>')

        out+=['</section>']
    if (O/'GalBot-spatial-final.json').exists():
        out+=['<section><h2>Independent comparison finished</h2><a href="GalBot-spatial-final.json">Final counts on the eight fresh starts</a></section>']
    out+=['<section><h2>Paired starts</h2><table><tr><th>Seed</th><th>Start yaw</th><th>Controller</th><th>Lid stable</th><th>Pickup enabled</th><th>Part lift</th></tr>']
    def tm(t):return '—' if t is None else f'{t:.2f} s'
    for x in sorted(rows,key=lambda x:(x['seed'],x['mode'])):
        out.append(f'<tr><td>{x["seed"]}</td><td>{x["yaw"]:.2f}°</td><td>{html.escape(x["mode"])}</td><td>{tm(x["events"].get("1b_lid_stable_open"))}</td><td>{tm(x["unlock"]/50 if x["enabled"] else None)}</td><td>{tm(x["events"].get("2_part_lifted_1cm"))}</td></tr>')
    out+=['</table></section><script>setInterval(()=>{if([...document.querySelectorAll("video")].every(v=>v.paused))location.reload()},30000)</script>']
    atomic(O/'GalBot-spatial-trials.json',json.dumps(rows,indent=2))
    atomic(O/'GalBot-spatial.html',''.join(out))
    print(stamp(),used,len(rows),len(seen),len(video),flush=True)
if __name__=='__main__':
    (L/'audit').mkdir(exist_ok=True)
    lock=open(L/'report.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not stopped() and not (L/'STOP').exists():
        try:publish()
        except Exception:traceback.print_exc()
        time.sleep(15)
