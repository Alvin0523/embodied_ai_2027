"""Regenerate the portable review and CSV using the local source list and audit."""
from pathlib import Path
from html import escape as esc
import os, csv, json
os.chdir(Path(__file__).resolve().parent)
audit=json.loads(Path('audit.json').read_text())
assert audit['ticks']==45000 and audit['score']==1
rows=list(csv.reader(open('../research100.tsv'),delimiter='\t'))[1:]
assert len(rows)==len(set(r[1] for r in rows))==len(set(r[0] for r in rows))==100
assert sum(r[4]=='abstract' for r in rows)==82
aliases="""DEPO|CL-SFT / CSD|ARFM|VLRLA|VLA-Corrector|OopsieRecover|CorrectVLA|PICES|SpecPrune-VLA|EcoVLA|VLA-Triage|DiffGR00T|RAPID|REPAIR|LIFT|QGF|FPO for π₀|FPO|FASTER|VLASH|RACE|PVD|HiL-ResRL|RRL-AC|Object-Centric Residual RL|CR-DAgger|HIL-UMI|ConRFT|PLD|RECAP|RTC|Live Imitation|Twin-DAgger|REAL-I|PreFlight|HAMSTER|MOKA|DAgger|HG-DAgger|ACT""".split('|')
short={**dict(enumerate(aliases,1)),74:'Grounded 3D point',81:'ATLAS',94:'Rotation 6D',96:'Sequential teaching'}
tiers={'First tests':[34,54,55,58,66,77,81,94,95,99],'Recovery':[14,29,32,33,36,37,38,39,51,67,68,74,85,86,96],'Later trials':[1,3,5,6,8,9,10,11,16,17,19,20,21,22,23,24,25,30,31,56,57,63,64,71,75,76,82,87,88,89,90,98],'Poor fit':[2,4,7,12,13,15,26,27,28,61,62,69,100],'Context':[]}
def tier(i):
    return next((k for k,v in tiers.items() if i in v),'Context')
def link(i,label=None):
    r=rows[i-1]
    return '<a href="'+esc(r[1],quote=True)+'">'+esc(label or short.get(i,r[0]))+'</a>'
def ref(url,label):
    return '<a href="'+esc(url,quote=True)+'">'+esc(label)+'</a>'
def cite(s):
    import re
    return re.sub(r'@([0-9]+)',lambda m:link(int(m[1])),s)
items=[]
for i,(name,url,cat,note,level) in enumerate(rows,1):
    assert url.startswith('https://')
    items.append([i,tier(i),short.get(i,''),name,url,cat,note,{'abstract':'Abstract or report','repo':'Software or model page'}[level]])
with open('GR00T-100.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(['ID','ECM priority','Method','Title','Primary link','Topic','Application to GalBot','Evidence checked'])
    w.writerows(items)
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GR00T N1.7 • Chamber service review</title>
<style>
:root{--teal:#056859;--line:#cddbd7;--ink:#132d32}*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f5f7f3;font:16px/1.55 system-ui,sans-serif}
main,header>div{width:min(1100px,92%);margin:auto}header{background:#10383a;color:#f4f8f3;padding:32px 0 30px}header a{color:#99ecce;margin-right:18px}
h1,h2,h3{line-height:1.15;letter-spacing:-.03em}h1{font-size:clamp(32px,5vw,56px);max-width:880px;margin:16px 0}
h2{font-size:30px;margin-top:40px}h3{font-size:20px;margin:6px 0 12px}a{color:var(--teal);text-underline-offset:3px;overflow-wrap:anywhere}p{max-width:89ch}
.kicker,small{font:600 12px/1.6 system-ui;letter-spacing:.07em;text-transform:uppercase}header p{color:#daede6;font-size:18px}nav{margin-top:22px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:14px;margin:20px 0}
article,.panel{border:1px solid var(--line);border-radius:12px;padding:20px;background:#fff}article p{margin:6px 0}article b.big{font-size:32px;color:var(--teal);display:block}
table{width:100%;border-collapse:collapse;text-align:left;font-size:15px}th,td{padding:12px 10px;vertical-align:top;border-bottom:1px solid var(--line)}th{background:#e5eeeb}td:first-child{font-weight:600}
.scroll{overflow:auto}code{overflow-wrap:anywhere;color:#80471b}li{margin:.6em 0}.strip{background:#e1efe7;border-left:4px solid var(--teal);padding:14px 20px}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:10px;background:#f5f7f3;padding:12px 0;position:sticky;top:0}
input,select,button{max-width:100%;font:inherit;color:var(--ink);background:white;border:1px solid #91aca7;border-radius:7px;padding:9px 12px}input{flex:1;min-width:170px}button{cursor:pointer}
#library{padding-bottom:48px}.record{display:grid;grid-template-columns:150px 1fr 1fr;gap:18px;padding:16px 0;border-bottom:1px solid var(--line);font-size:15px}.record strong{display:block}.record span{display:block;font-size:13px;color:#49635e}.record[hidden]{display:none}
@media(max-width:750px){.record{grid-template-columns:1fr;gap:6px}.controls{position:static}th,td{font-size:14px;padding:8px}}
@media print{header{background:white;color:var(--ink)}header p{color:inherit}.controls,nav{display:none}.record,article,tr{break-inside:avoid}}
</style><header><div><div class="kicker">ECM 2027 &nbsp; / &nbsp; GalBot &nbsp; / &nbsp; 24 Dec 2026</div>
<h1>Why the robot misses the lid</h1><p>The saved GR00T N1.7 rollout changes direction too quickly to sustain an approach. First verify that the policy can reproduce a short, successful demonstration, including the base motion.</p>
<nav><a href="#audit">Evidence</a><a href="#plan">Experiments</a><a href="#papers">Method comparison</a><a href="#library">100 sources</a></nav></div></header><main>
<div class="grid"><article><small>GR00T alone · one episode</small><b class="big">1 / 13</b>Lifted the lid 1 cm. No stable opening. Timed out at 900 simulated seconds.</article>
<article><small>Median wrist target change</small><b class="big">715 mm</b>Demonstrations changed by 1.55 mm per target. These are commanded positions.</article>
<article><small>Moving base · median Δ velocity</small><b class="big">1.203 m/s</b>Demonstrations changed by 0.016 m/s per target, using the same movement filter.</article></div>
<p class="strip"><b>Scoring rule for this review</b> &nbsp; Only GR00T produces evaluation actions, including approach, grasp, transport and recovery. The separate scripted run scored 5/13. It provides debugging context only. No new benchmark was run for this review.</p>
<h2 id="audit">What happened in the rollout</h2>
<p>We compared 27,000 target updates from the 45,000 logged simulator ticks against 81,824 frames across 16 training episodes. We removed the 50 Hz holds using the client’s 30 Hz index, retained repeated demonstration targets, and excluded transitions between episodes. The runs visit different states, so this is a diagnostic comparison.</p>
<div class="scroll"><table><thead><tr><th>Per-target diagnostic</th><th>Demonstrations</th><th>GR00T</th><th>Interpretation</th></tr></thead><tbody>
<tr><td>Moving base velocity change, median</td><td>0.016 m/s</td><td>1.203 m/s</td><td>Euclidean change in decoded XY velocity when current speed exceeds 0.02 m/s.</td></tr>
<tr><td>Yaw rate change, 95th percentile</td><td>0.023 rad/s</td><td>1.913 rad/s</td><td>Large changes in turn command make facing the handle difficult.</td></tr>
<tr><td>Wrist target change, median</td><td>1.55 mm</td><td>715.21 mm</td><td>Both hands pooled. Within chunks 715.69 mm, across chunks 706.39 mm.</td></tr>
<tr><td>Gripper command changes per 1,000 transitions</td><td>Left 0.15 · Right 2.52</td><td>Left 219 · Right 491</td><td>Signs after applying the service’s zero threshold. A sustained grasp is unlikely.</td></tr>
<tr><td>Wrist XYZ at demonstration extrema</td><td>Reference range</td><td>33.36%</td><td>Within 0.00001 m of each component’s min or max. Inspect clipping before and after decoding.</td></tr></tbody></table></div>
<p><b>Even the opening frames are difficult.</b> In the saved offline check, the first 16 actions from each of four training episodes had 60.8 cm mean hand target error. This small in-sample test warrants checking the model and data path before treating the failure as unfamiliar scenery.</p>
<h3>How this checkpoint works</h3>
<div class="panel"><b>Three RGB views + 77 joint offsets + a task instruction → GR00T N1.7-3B → two wrist poses, two grippers, four legacy base commands → simulator</b>
<p>LeRobot uses a new embodiment. The visual and language backbones are frozen. The projector, vision-language normalization and attention, and flow model are tuned with BF16 enabled and LoRA disabled. The head view is padded to 224² in the local adapter. The saved processor uses 256² image targets. Check decoded tensors for all three views.</p>
<p>The native checkpoint has a 40-action horizon and four flow steps. The saved processor trains on 16 actions and the client consumes all 16. The installed sampler defaults to native-length noise before the wrapper slices the result. Log actual shapes across both modes and test matching the lengths. This difference alone does not establish the cause.</p>
<p>Keep the legacy 20D path intact for the first test. The simulator converts the four recorded base channels to body velocity without smoothing. Its 19D interface applies smoothing. Switching requires conversion and a controlled comparison. Never discard the final channel.</p></div>
<h2 id="plan">What to run next</h2>
<ol>
<li><b>Verify the pipeline on one short clip.</b> Choose a visually verified approach, lid contact and stable hold. Compare the training and serving tensors from the exact same frame. Check camera order, RGB scaling, instruction, state offsets, action alignment, embodiment ID 10, masks and normalization. Compare fixed-noise predictions before saving and after reload. A repeat with several noise seeds measures variability.</li>
<li><b>Test whether the model can memorize that clip.</b> Disable augmentation for this test. Match <code>--steps=N --policy.max_steps=N --policy.warmup_ratio=0.05</code> and verify the saved scheduler. The previous job used 500 warmup steps out of 1,000 because the policy budget was 10,000. For a fresh 1,000-step diagnostic, 5% means 50. That mismatch is real, but correcting it may be insufficient.</li>
<li><b>Use an explicit gate.</b> Proposed engineering targets for the memorization test are median wrist error under 2 cm, moving XY velocity error under 0.05 m/s and correct gripper transitions within two targets. Compare against repeating the current pose and holding the previous command. Examine opening and stopping separately. If the test fails, inspect gradient flow to the new embodiment, input masks, noise dependence and decoder clipping before adding data.</li>
<li><b>Train and compare representations.</b> Reserve four whole episodes for validation, stratifying by scene where possible. Fit statistics only on the other twelve. Compare raw absolute poses, then sign-continuous quaternions, then chunk-start-relative wrist targets with 6D rotation. Keep grip and base channels absolute. Derive wrists in the robot root frame by restoring default joints and using forward kinematics. Verify invertibility before training. A generic subtraction of 77 joint offsets from 20 target values is invalid.</li>
<li><b>Test shorter feedback.</b> Use the same checkpoint, initial states and noise seeds. Compare predicting 16 and executing 16, 8 or 4 at 30 Hz, approximately 533, 267 or 133 ms of simulation. Preserve the 30-to-50 Hz cadence and edit the explicit modulo logic in <code>rollout.py</code> for each trial. Setting <code>n_action_steps</code> alone will not change this client.</li>
<li><b>Measure autonomous progress.</b> Start with five paired simulator resets per condition if reseeding is available. Log facing and stopping, stable-open count, first failure time, all 13 point flags, and wall-clock latency. Report counts with denominators. A proposed pilot gate is stable opening on at least four of five, then repeat on fresh resets. Always score full episodes from reset separately from staged diagnostics.</li>
</ol>
<p><b>Data checks.</b> We found 503 adjacent quaternion pairs with normalized dot product below −0.99, consistent with sign ambiguity. Left and right grippers close on 1.94% and 60.08% of frames. Sample around transitions. On moving targets, the median wrist-to-command gap falls from 52/53 mm to 22/24 mm at a ten-frame lookahead. This may reflect controller response. Confirm timestamps and replay before shifting any labels.</p>
"""
page+=cite("""
<h2 id="papers">Which ideas transfer to GalBot?</h2>
<p>These priorities reflect the saved failure, the available sensors and the requirement that GR00T controls the full robot at evaluation. The papers use different robots, datasets and evaluation protocols. Their headline rates cannot be ranked as ECM scores.</p>
<div class="scroll"><table><thead><tr><th>Decision</th><th>Primary evidence</th><th>How to use it</th></tr></thead><tbody>
<tr><td>Start here</td><td><a href="https://arxiv.org/pdf/2609.13679#page=6">REAL-I, Table 3</a> · @94</td><td>RCL-Lab’s N1.7 setup predicted 16 and executed 8 with a task curriculum. Its delta joints and larger training budget differ from our absolute wrist targets. Borrow the comparison and test it locally.</td></tr>
<tr><td>Collect recoveries</td><td>@38 · @39 · @33 · @32</td><td>After the policy can approach, collect corrections on the states where it drifts. Start with batched updates. Live weight refresh adds complexity and requires a reliable intervention interface. Perturb recoverable states in simulation during training if available.</td></tr>
<tr><td>Test pointing</td><td>@74 · @37 · @36 · @81</td><td>Mark the two intended finger contacts and the approach direction at demonstration time. Train a visual auxiliary objective. The 3D-point paper used N1.6 and a grounded target. Two RGB clicks alone leave depth and approach tilt ambiguous.</td></tr>
<tr><td>Distill later</td><td>@14 · @29 · @24 · @23 · @25</td><td>A learned specialist could correct a specific insertion or wipe failure during training. Validate the resulting standalone GR00T checkpoint with the specialist removed. Report any residual-assisted result separately.</td></tr>
<tr><td>Wait for evidence of transfer failure</td><td>@1 · @3 · @30 · @17 · @16 · @78</td><td>DEPO targets distribution shifts. ARFM and RECAP need useful value or advantage signals. FPO changes optimization and QGF adds a critic. A robotic chess case study found no measurable improvement from some more complex alternatives. Establish a competent imitation baseline first.</td></tr>
<tr><td>Compare after fixed prefixes</td><td>@5 · @8 · @21 · @31</td><td>Try adaptive replanning only if drift concentrates late in a chunk. Current instability appears inside chunks as well. The synchronous simulator waits between Step calls, so faster computation alone does not shorten the simulated open-loop interval.</td></tr>
<tr><td>Optimize after success</td><td>@11 · @19 · @20 · @9 · @10 · @22</td><td>Time decoding, preprocessing, vision, sampler and gRPC separately on the deployment GPU. Check score after each change. The local sampler already uses four steps. Hardware-specific speedups are hypotheses here.</td></tr>
<tr><td>Different interface</td><td>@12 · @15 · @26 · @61 · @4</td><td>SONIC-based whole-body training, force or compliant interventions, and rolling reward-conditioned memory do not match the current service. Available RGB and joint signals would need different methods.</td></tr>
<tr><td>Different deployment or task</td><td>@13 · @2 · @6 · @7 · @28</td><td>RAPID ends with a student. CL-SFT is demonstrated in driving. Semantic costs and constant action biases need a repeatable failure. ConRFT changes the policy head. None of these directly validates this GalBot checkpoint.</td></tr>
</tbody></table></div>
<h3>From the lid to all 13 points</h3>
<p>Annotate boundaries using video plus joint traces. Preserve the original full instruction for autonomous tests. Use phase labels to balance training windows, never to reveal the scorer’s current state to the policy. If phase ambiguity remains, train a phase predictor from permitted observations and history and label the architecture change in the result.</p>
<div class="grid">
<article><small>Opening · 2 points</small><h3>Face, grasp, hold</h3><p>Keep both approach and braking sequences. Include left and right offsets, missed grasps and successful realignments. Check stable opening separately from a 1 cm lift.</p></article>
<article><small>Extraction and packing · 2 points</small><h3>Clear the rim</h3><p>Oversample first contact, vertical clearance and release. Include recoveries when the old part catches or misses the box.</p></article>
<article><small>Cleaning · 6 points</small><h3>Keep the sponge</h3><p>Track pickup, the four individual walls and floor separately. Include loss of contact, regrasp and transitions between surfaces. No force stream is provided.</p></article>
<article><small>Replacement and closure · 3 points</small><h3>Seat and close</h3><p>Separate lifting from stable placement. Include misalignment and retry sequences, then teach closing after clearance. Retest earlier stages after every update.</p></article></div>
<p><b>Correction protocol.</b> Keep pre-intervention observations as context, mark who controlled each frame, and train imitation only on demonstrated correct actions. Mask failed actions and windows that cross resets. Keep successes and failures in separate logs for later value estimation. Mix new recoveries with original demonstrations to check for forgetting. Manual clicks and interventions are training or debugging aids only.</p>
<h3>Scope and source quality</h3>
<p>One hundred distinct sources were screened using web search and primary pages. The list contains 82 papers or reports checked at least at abstract or report-summary level, plus 18 software, package or model pages. Selected methods received deeper checks. The recommendations are engineering judgments. No papers were reproduced as part of this review.</p>
<p>Read the <a href="https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/finetune_new_embodiment.md">NVIDIA embodiment guide</a>, <a href="https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/data_config.md">relative statistics instructions</a> and <a href="https://huggingface.co/docs/lerobot/groot">LeRobot GR00T guide</a> alongside the installed code. Recompute statistics when the action representation or relative prediction horizon changes. Changing just the execution prefix leaves the prediction targets intact.</p>
<p>The M1mic report and macmimic cover Apple Silicon motion tracking. The direct M1mic repository, SO101-GAP and LinkedIn article were inaccessible in the web check. They supply no benchmark evidence here. Generic tutorials and videos are excluded from the 100.</p>
<details><summary>Reproduce the local measurements</summary><p>From the ECM workspace run <code>.train-env/bin/python research/audit.py</code>. The script reads <code>pilot/batch1_16</code>, the step-1000 configuration from <code>pilot/batch-1798019723</code>, and the first episode and metrics in <code>out/benchmark-SfsSDx</code>. Use the fixed transforms generated during setup. The original rollout logs and offline logs are local artifacts. Set ECM_AUDIT_RUN to an equivalent benchmark directory to inspect another run. The lookahead analysis uses targets moving more than 4 mm, a common set of frames and no episode crossings. See <code>pilot/offline.log</code> for the four-window check and <code>ecm2027_sim_track/README.md</code> for the control equations.</p></details>
<h2 id="library">Source library</h2>
<p>Filter by topic or by when to use a method. Each title links to its source. The CSV contains the same 100 entries.</p>""")
def options(xs): return ''.join('<option>'+esc(x)+'</option>' for x in xs)
page+='<div class="controls"><input type="search" id="query" placeholder="Find GR00T, PICES, DAgger…" aria-label="Search sources"><select aria-label="Priority" id="priority"><option value="">All priorities</option>'+options(tiers)+'</select><select aria-label="Topic" id="topic"><option value="">All topics</option>'+options(sorted(set(x[5] for x in items)))+'</select><button id="reset">Clear</button><b id="count" aria-live="polite">100 / 100</b></div>'
for i,rank,method,title,url,cat,note,level in sorted(items,key=lambda v:(list(tiers).index(v[1]),v[0])):
    page+=f'<div class="record" data-tier="{esc(rank)}" data-topic="{esc(cat)}"><div><small>{i:03d} · {esc(rank)}</small><span>{esc(cat)}</span></div><div><strong>{esc(method)}</strong>{link(i)}<span>{esc(level)}</span></div><div>{esc(note)}</div></div>'
page+="""
</main><script>
const el=id=>document.getElementById(id),records=[...document.querySelectorAll('.record')];
function applyFilters(){
const text=el('query').value.toLowerCase().trim(),priority=el('priority').value,topic=el('topic').value;
let count=0;
for(const row of records){
row.hidden=!!((priority&&priority!==row.dataset.tier)||(topic&&topic!==row.dataset.topic)||!row.textContent.toLowerCase().includes(text));
if(!row.hidden)count++;
}
el('count').textContent=count+' / '+records.length;
}
for(const id of ['query','priority','topic'])el(id).addEventListener('input',applyFilters);
el('reset').onclick=()=>{for(const id of ['query','priority','topic'])el(id).value='';applyFilters()};
applyFilters();
</script></html>"""
Path('GR00T-review.html').write_text(page,encoding='utf-8')
def trace(k,color):
    points=' '.join(f'{62+i*6},{123-50*v[2]:.2f}' for i,v in enumerate(audit[k+'_first_5s_vx_vy_yaw']))
    return f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round" />'
chart="""<article><small>First five simulated seconds · commanded yaw rate (rad/s)</small>
<h3>74 direction reversals in the GR00T commands</h3>
<svg viewBox="0 0 1000 265" role="img" aria-label="The GR00T commanded yaw rate changes sign frequently. Demonstration 0 has a small, smooth turn.">
<g font-size="16" fill="#345658" text-anchor="end">"""
for v in (2,1,0,-1,-2):
    y=123-v*50
    chart+=f'<path d="M62 {y} H962" stroke="#cfdcd7"/><text x="48" y="{y+5}">{v}</text>'
for v in range(6):
    chart+=f'<text x="{73+180*v}" y="250">{v}s</text>'
chart+='</g>'+trace('policy','#c35427')+trace('demo','#00705e')+"""</svg>
<p><b style="color:#a33d19">GR00T rollout</b> &nbsp; / &nbsp; <b style="color:#00705e">First demonstration</b></p>
<p>Count changes of sign after ignoring yaw commands of magnitude 0.1 rad/s or less. All 16 demonstrations had zero such reversals in their first five seconds. The starting scenes may differ. These traces show requested turn rates, not measured heading.</p></article>"""
Path('GR00T-review.html').write_text(page.replace('<h3>How this checkpoint works',chart+'<h3>How this checkpoint works'),encoding='utf-8')
