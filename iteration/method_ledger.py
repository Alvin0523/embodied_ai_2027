"""Consolidate source references and measured local adaptations."""
from active_progress import *
from mv_report import note
import shutil,statistics
def publish():
    data=read(D.parent/'dense/test-88537-0/results.json')
    branches=read(D.parent/'dense/test-88543-0/branch.json')
    assert len(data)==6 and len(branches)==9 and len(done(st(31)))==len(done(st(32)))==16
    raw=dict(restore=data,branches=branches)
    atomic(O/'GalBot-restore.json',json.dumps(raw,indent=2))
    out=['# GalBot experiments and decisions', '',f'Updated {stamp()} · [Latest completed trials]({O}/GalBot-current.md) · [Earlier 128-source review]({O}/GalBot-research-review.html) · [Implementation log]({O.parent}/log.md)','',
    '## What transferred to this robot','',
    'The controller uses a mobile base and both arms during approach, live head and wrist cameras, frozen GR00T features, learned opening and pickup models, a lid check and placement feedback from the tray rim. The right fingers must stay open during lid opening. A stable lid score cannot tell us which handle the left gripper touched.','',
    '| Source or tool | Local test | Evidence and decision |','|---|---|---|',
    f'| [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) and [independent INTACT-Zero implementation](https://github.com/Foreloop-Lab/INTACT-zero-reproduce) | Trained a three-camera pickup predictor that decodes actions from a predicted change in visual features. | [21 assisted tests]({O}/GalBot-multiview.md). On seven matched starts the future model kept four original grasps, direct prediction kept three and the existing wrist model kept one. Keep the predictor for live tests. This is a local adaptation. |',
    f'| [INTACT-Zero](https://github.com/Roboparty/INTACT-Zero) | Official weights were not used. Also tested prediction on frozen features. | [Offline probe]({O}/GalBot-intent-probe.json). [Source and code map]({O}/GalBot-NIST-and-INTACT.md). |',
    '| Spatial grounding and hand roles | C31–32 compare the current opener and a second model trained to lead with the left hand. Both use the same pickup and packing policies. | Spatial reached stable lid opening on 10/16 and placement on 2/16. Left-led reached 5/16 and 1/16. Continue to check handle contact separately. |',
    f'| [SuperSONIC-inspired hand forecasting]({O}/GalBot-paper-hands.json) and wrist history | Eight additional opening fits on 802 training episodes and 49 separate development episodes. | Tracking feedback improved offline action prediction. C33–34 check actual contact. |',
    '| [OmniReset](https://weirdlabuw.github.io/omnireset/) and [assembly example](https://x.com/pthangeda_/status/2136898112086016357) | Captured and restored six physical simulator states, then repeated short reaches with small offsets. | See the measurements below. Use pre-grasp states to investigate contact. Omit mid-carry resets because the held object diverged. No Newton migration or PPO training in this experiment. |',
    f'| [Success-Guided Sampling](https://arxiv.org/abs/2610.12465) | Calculated a local sampling distribution from repeated scenes under one fixed controller. | [Eight practice draws]({O}/GalBot-curriculum.json) for C35. Separate fresh starts for validation. The eight draws include repeats. This scheduling test has no RL result yet. |',
    '| [Blind Precise Assembly](https://younghyopark.me/blind-proprioceptive-assembly/) | Compare commanded closure, finger load and wrist elevation. | Earlier A6 produced two sponge height events but no retained sponge. Continue to require sustained evidence and inspect video. |',
    '| Wrist-camera correction for the sponge | Fit a bounded correction on 763 training demonstrations. Tested offline on 48 held-out demonstrations and scheduled A7 on four prior releases with and without it. | Across the last 48 steps, median error to the final contact command fell from 30.61 to 21.21 mm versus staying still. At closure the 90th percentile worsened from 30.56 to 38.34 mm. The correction switches off close to contact. |',
    f'| GR00T 2-inspired sampling | [Offline sampling diagnostic]({O}/GalBot-paper-sampling.json) on 96 demonstrations with N1.7. | Reduced coverage near grasp. Keep full-trajectory coverage. |',
    '| ACT-style averaging and phase prompts | Earlier local comparisons showed no consistent improvement. | Use phase checks and camera feedback for handoff. |',
    '| SERF, CoTracker, KITE, SG-VLA | The local system has separate visual landmark, tray tracking and wrist corrections. | No claim of running those official models. Track errors first where the lid and sponge are missed. |',
    '| DAgger, Twin-DAgger and HG-DAgger | Collect failure states in the local simulator. | Need verified corrective actions before treating any failed trajectory as a training target. No on-policy expert runs counted. |',
    '| AlphaNIST, Newton, DexScale, humanoid and world-model systems | Background sources for randomized training, physics and control. | Remain references. All autonomous scores here come from the original competition simulator. |','',
    '## Training the opener','','Mean development errors for the two individual checkpoints in each condition. Evaluation uses the first four-step action target for windows starting at frame 132 or later. A lower number does not predict live success by itself.','',
    '| Controller | Left wrist, mm | Right wrist, mm |','|---|---:|---:|']
    for label,name,index in [('Spatial','land-fusion',2),('Left-led','land-left',2)]+[(names['motion'+str(i)],'land-motion',i) for i in range(4)]:
        z=[read(Path(f'out/landing/models/{name}-{k}.json')) for k in (2*index,2*index+1)]
        out.append('| '+label+' | '+' | '.join(f'{1000*statistics.mean(v[key] for v in z):.2f}' for key in ('dev_left_m','dev_right_m'))+' |')
    out+=['','## Dense reset results','','One locally reproduced 6361 trajectory. Coordinates match at restoration. The table measures deviation after 16 further commands, or 0.32 seconds, against an uninterrupted run with the same commands. The comparison includes physical poses. Controller memory and contact forces may differ.','',
    '| Saved tick | Source phase | Robot base drift, mm | Inside part drift, mm | Sponge drift, mm |','|---|---|---:|---:|---:|']
    for d,phase in zip(data,['Approach','Opening','After opening','Before grasp','Carrying','After release']):
        out.append('| '+str(d['tick'])+' | '+phase+' | '+' | '.join(f'{d["after"][k+"/root_pose/pos_mm"]:.3f}' for k in ('articulation/robot','rigid_object/Chamber002','rigid_object/spongebody'))+' |')
    out+=['',f'[All reset measurements]({O}/GalBot-restore.json). Nine restored continuations kept the inside part at least 80 mm above its initial height during the final six sampled frames. Three unmodified trials and four ±5 mm wrist perturbations began at tick 948. Two unmodified trials began at tick 800. Final height gain ranged from {min(v["end_mm"] for v in branches):.1f} to {max(v["end_mm"] for v in branches):.1f} mm. These are short recorded-action probes on one scene. They do not count as autonomous trials, new demonstrations or policy training.','',
    '## What counts as a result','','The placement metric requires a release followed by the simulator’s stable-in-box event. A controller slip or early pickup disqualifies it. Assisted trials include a replayed approach, restored state or recorded release. The comparison and practice schedules are separate. A single scored placement cannot verify left-handle contact, successful wiping or full completion.']
    atomic(O/'GalBot-methods.md','\n'.join(out)+'\n')
    note('physical-probes',f'Local state test completed using the simulator reset_to API after restoring the Tk library path in the standalone launcher. Six captures matched at the reset instant. After 16 commands, the old part drifted 24.38 mm during carry and 0.58 mm just before grasp. Nine short pre-grasp branches on 6361 raised the inside part through the final six samples. Exclude mid-carry snapshots and never count a replay as an autonomous result. [Evidence and methods]({O}/GalBot-methods.md)')
if __name__=='__main__':publish()
