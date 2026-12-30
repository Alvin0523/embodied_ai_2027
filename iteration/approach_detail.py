"""Summarize the memory readout and matched 148-tick intervention on training examples."""
from progress_watch import O,read,summaries
from pathlib import Path
R=Path('out/approach-study')
def collect():
    return dict(probe=read(O/'GalBot-approach-memory.json'),trials=summaries(R),tracking=[read(p) for p in sorted((R/'tracking').glob('*/summary.json'))],jumps=read(R/'jumps.json'),continuity=[read(p) for p in sorted((R/'continuity').glob('*/summary.json'))],shadow=[read(p) for p in sorted((R/'shadow').glob('*/summary.json'))])
def html(d):
    s='''<section><h2>Can the robot predict the next second of base travel?</h2>
    <p>Offline prediction on 49 development demonstrations. The target is the displacement implied by the next 50 base commands. Smaller errors are better. The translation column gives equal weight to each source batch. Yaw is averaged over individual windows.</p>
    <table><tr><th>Inputs</th><th>Position error</th><th>Yaw error</th><th>Episodes beating current RGB</th></tr>'''
    for k,title in [('state','Robot state and last command'),('state_rgb','State and current cameras'),('robot_history','State with robot history'),('rgb_robot_history','Cameras with robot history'),('both_histories','Camera and robot history')]:
        r=d['probe']['comparison'][k]
        win='Reference' if k=='state_rgb' else str(r['episodes_better_than_rgb'])+'/49'
        s+=f"""<tr><td>{title}</td><td>{r['cm_equal_batch']:.2f} cm</td><td>{r['yaw_deg']:.3f}°</td><td>{win}</td></tr>"""
    s+='''</table><p>Each linear model used 24,060 training windows from 802 episodes. History covers up to 48 prior control steps. This test measures command prediction. It does not evaluate measured motion or lid opening.</p>
    <a href="GalBot-approach-memory.json">Detailed errors</a> · <a href="demos/opening-side-by-side.mp4">Demo and policy side by side</a>
    <h2 style="margin-top:24px">What causes the early divergence?</h2>
    <p>All eight previews use the same 3,000-update opener from the 96-episode pilot. The two reset trials are autonomous. The other six replay either the base or the whole body for 148 commands from a training recording, then give the policy full control. An assisted trial is excluded if the lid already rose during replay.</p>
    <table><tr><th>First 2.96 seconds</th><th>Finished</th><th>Valid</th><th>Stable opening</th><th>New close after opening</th><th>Part height event</th></tr>'''
    for k,lab,n in [('reset','Autonomous',2),('base','Recorded base only',3),('both','Recorded base and arms',3)]:
        rows=[r for r in d['trials'] if r['mode']==k]
        valid=[r for r in rows if r['valid']]
        def count(key):return sum(key in r['scores'] for r in valid)
        s+=f"""<tr><td>{lab}</td><td>{len(rows)}/{n}</td><td>{len(valid)}</td><td>{count('1b_lid_stable_open')}</td><td>{sum(r['close_after_open'] for r in valid)}</td><td>{count('2_part_lifted_1cm')}</td></tr>"""
    s+='</table><p>A new close must start after stable opening and persist for 30 commands. The height event cannot establish a secure grasp. These simulator resets have random variation.</p>'
    s+='''<h2 style="margin-top:24px">When does the gripper command change?</h2>
    <p>One 802-episode policy, seed 81, original loss. During replay the simulator follows training commands for 300 steps while the policy predicts silently. For autonomous runs the policy drives from reset. The recording number then identifies only the reference inputs used for comparison. The simulator varies between resets.</p>
    <p>First close and total closed steps describe the policy's proposed commands. The remaining columns count close predictions across 100 sampled commands. Swapping images or body states helps locate sensitivity but can create unfamiliar combinations. Only the unmodified autonomous trial tests control.</p>
    <table><tr><th>Driver</th><th>Reference</th><th>First close</th><th>Closed / 300</th><th>Recorded inputs</th><th>Simulator inputs</th><th>Sim cameras only</th><th>Sim body only</th><th>Batch disagreements</th></tr>'''
    for r in d['shadow']:
        nums=r['closed_by_input']
        cells=[r['driver'],r['reference'],r['first_close'] if r['first_close'] is not None else 'None',r['closed']]+[nums[key] for key in ('record','sim','sim_vision','sim_body')]+[r['batch_sign_mismatch']]
        s+='<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>'
    return tracking(d)+continuity(d)+s+f"""</table><p>{len(d['shadow'])}/8 comparisons complete. Batch disagreements count changes between online prediction and batched recomputation using identical inputs.</p><a href="GalBot-approach-802.mp4">12-second comparison video</a> · <a href="GalBot-approach-check.json">Early gripper commands</a></section>"""

def continuity(d):
    s='''<section><h2>Do sudden changes to wrist targets disrupt the approach?</h2>
    <p>Over the first 60 commands, the median change in right wrist target at each four-step update was 0.96 mm across 802 demonstrations. The four new policies had medians of 72–93 mm. These are changes in the commanded position in the robot frame. They do not measure actual wrist travel.</p>
    <table><tr><th>Wrist controller</th><th>Model</th><th>Change at update</th><th>Within plan</th><th>First close step</th><th>Lifted lid</th><th>Stable opening</th><th>Part lift</th></tr>'''
    raw=read(O/'GalBot-approach-check.json')['models']
    inputs=[dict(method='Original',model=i,issued=j,first_close=raw[i]['first_close'],scores=raw[i]['scores']) for i,j in enumerate(d['jumps']['continued'])]
    for r in inputs+d['continuity']:
        label={'Original':'Original','limit':'Limit per step','overlap':'Average plans'}[r['method']]
        a=r['issued']
        cells=[label,r['model'],f"{a['replan_median_mm']:.2f} mm",f"{a['within_median_mm']:.2f} mm",r['first_close'] if r['first_close'] is not None else 'None']
        cells+=['Yes' if k in r['scores'] else '—' for k in ('1a_lid_lifted_1cm','1b_lid_stable_open','2_part_lifted_1cm')]
        s+='<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>'
    return s+f"""</table><p>{len(d['continuity'])}/8 follow-up trials complete. Each starts autonomously. Both treatments change wrist targets only. One caps the change per step at the 99th percentile of early demonstration updates for each arm, about 26 mm. The other averages overlapping predictions for the same future moment, weighting recent ones more. Scores are from single randomized previews per condition. Only stable opening and subsequent controlled pickup would justify further trials.</p><a href="GalBot-wrist-jumps.json">Detailed target changes</a></section>"""

def tracking(d):
    s='''<section><h2>Does the error between the last wrist target and current position amplify drift?</h2>
    <p><a href="GalBot-opening-diagnosis.html">View the 12-second comparison and interactive chart</a></p>
    <p>Four autonomous runs from one 802-episode checkpoint produced 964 close commands in the first 1,200 combined steps. Observing recorded actions, it proposed 20. When we changed the camera inputs to recorded images offline, 312 of 400 sampled autonomous predictions were still close commands. Replacing robot inputs instead left 4 of 400. These combinations can be unfamiliar to the model.</p>
    <p>The comparison below keeps all four checkpoints fixed and uses a fresh simulator reset each time. The diagnostic removes the six input values for wrist tracking error only. Both conditions keep the measured joints, wrist poses, camera images and original action decoder. Neither applies a wrist filter.</p>
    <table><tr><th>Model</th><th>Tracking error input</th><th>Target change</th><th>Closed / 350</th><th>Lid lift</th><th>Stable opening</th><th>Part lift</th></tr>'''
    for r in d['tracking']:
        cells=[r['model'],'Hidden' if r['hide'] else 'Present',f"{r['issued']['replan_median_mm']:.1f} mm",r['early_closed']]
        cells+=['Yes' if k in r['scores'] else '—' for k in ('1a_lid_lifted_1cm','1b_lid_stable_open','2_part_lifted_1cm')]
        s+='<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>'
    return s+f"""</table><p>{len(d['tracking'])}/8 trials complete. A single reset per checkpoint and condition is diagnostic. A closed command does not confirm a grasp.</p></section>"""
