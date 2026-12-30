"""Small visual supplement to the training dashboard. Uses existing saved command traces only."""
from pathlib import Path
import json, numpy as np
from progress_watch import O,atomic
R=Path('out/approach-study')
def samples(p):
    a=np.load(p)['cmd'][:60]
    assert a.shape==(60,20)
    return (np.linalg.norm(np.diff(a[:,7:10],axis=0),axis=1)*1000).round(2).tolist()
def one(name):
    return [samples(p) for p in sorted(Path('out/transfer/results').glob(name))]
def view():
    d=[json.loads(p.read_text()) for p in sorted((R/'shadow').glob('*/summary.json'))]
    assert len(d)==8 and not any(r['batch_sign_mismatch'] for r in d)
    counts={}
    for g in ['replay','autonomous']:
        runs=[r for r in d if r['driver']==g]
        assert len(runs)==4
        counts[g]=dict(steps=sum(r['closed'] for r in runs),**{k:sum(r['closed_by_input'][k] for r in runs) for k in ('record','sim','sim_vision','sim_body')})
    a,b=counts['replay'],counts['autonomous']
    series=one('screen-[0-3]-*/trace.npz')
    assert len(series)==4
    page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
    <title>GalBot · First 60 commands</title>
    <style>body{max-width:930px;margin:30px auto;padding:0 4%;background:#f5f7fa;color:#153247;font:16px/1.5 system-ui}header,figure,section{margin:20px 0;padding:24px;background:white;border-radius:14px}small{font-weight:bold;color:#526776;letter-spacing:.08em}h1,h2{line-height:1.15}select{font:inherit;padding:6px;border-radius:5px;color:inherit}svg,video{width:100%;display:block;margin-top:12px}a{color:#00746b}strong{color:#953717}td,th{padding:6px 12px;text-align:left;border-bottom:1px solid #eee}table{width:100%;border-collapse:collapse;font-size:15px}section{overflow:auto}</style>
    <header><small>GALBOT &nbsp; / &nbsp; OPENING DIAGNOSTIC</small><h1>Where does the motion change?</h1>
    <video controls muted playsinline preload="metadata" src="GalBot-approach-802.mp4"></video>
    <p>The comparison includes a demonstration, a successful early preview from the 96-episode model and two autonomous runs after training on 802 episodes. The preview shows a single opening attempt.</p></header>
    <figure><h2>The right wrist target jumps at each new plan</h2><label>802-episode policy &nbsp; <select id=m><option>Seed 81 · original</option><option>Seed 81 · extra gripper loss</option><option>Seed 109 · original</option><option>Seed 109 · extra gripper loss</option></select></label>
    <p id=readout></p><svg role=img aria-label="Change in right wrist target in millimetres per command" viewBox="0 0 850 328" id=chart></svg>
    <figcaption><strong>Orange</strong> marks the first command of each new plan. Blue marks the other commands. The dashed line is the 99th percentile of target changes at the same boundaries across 802 demonstrations. The chart shows changes to requested position in the robot frame. Actual wrist travel depends on the controller.</figcaption></figure>"""
    page+=f"""<section><h2>What makes the gripper close early?</h2><p>We used one policy with seed 81 for four runs per condition. Over the first 300 steps per run, the policy predicted a close on <b>{a['steps']}/1,200</b> commands while observing replay and <b>{b['steps']}/1,200</b> when driving itself.</p>
    <table><tr><th>Camera images</th><th>Robot state and command feedback</th><th>Close predictions / 400</th></tr>"""
    for key,vision,state in [('sim','Autonomous','Autonomous'),('sim_body','Recorded','Autonomous'),('sim_vision','Autonomous','Recorded'),('record','Recorded','Recorded')]:
        page+=f'<tr><td>{vision}</td><td>{state}</td><td>{b[key]}</td></tr>'
    page+='''</table><p>We recomputed four proposed commands every 12 steps using saved inputs. These comparisons use the same time indices across four autonomous runs with four example recordings. Swapping inputs can create unrealistic combinations. The test measures sensitivity and cannot identify the initial cause by itself.</p>
    <a href="GalBot-lab.html">Live simulator results</a> &nbsp; · &nbsp; <a href="GalBot-wrist-jumps.json">Wrist data</a></section>
    <script>const sets='''+json.dumps(series)+''';
    const m=document.getElementById("m"), chart=document.getElementById("chart");
    function draw(){
      const values=sets[m.selectedIndex], y=v=>284-v, x=i=>60+13*i;
      const sorted=values.filter((v,i)=>(i+1)%4===0).sort((a,b)=>a-b);
      document.getElementById("readout").textContent="Median target change at updates is "+((sorted[6]+sorted[7])/2).toFixed(1)+" mm. The demonstration median is 0.96 mm.";
      let s='<g font-family="system-ui" font-size="14" fill="#3a5769"><text x="5" y="18">mm</text>';
      for(let a=0;a<=250;a+=50)s+='<path d="M50 '+y(a)+'h784" stroke="#dde4eb"/><text x="42" y="'+(y(a)+5)+'" text-anchor="end">'+a+'</text>';
      values.forEach((v,i)=>{const n=i+1;s+='<rect x="'+x(i)+'" y="'+y(v)+'" width="9" height="'+v+'" fill="'+(n%4===0?'#bc4b20':'#3074a3')+'"><title>Step '+n+' · '+v+' mm</title></rect>';
        if(n%4===0)s+='<text x="'+(x(i)+4)+'" y="302" text-anchor="middle">'+n+'</text>';});
      chart.innerHTML=s+'<path d="M50 '+y(26.19)+'h784" stroke="#00766c" stroke-width="2" stroke-dasharray="4 4"/><text x="430" y="326" text-anchor="middle">Command index</text></g>';}
    m.onchange=draw;draw();</script></html>'''
    atomic(O/'GalBot-opening-diagnosis.html',page)
    print(counts)
if __name__=='__main__':view()
