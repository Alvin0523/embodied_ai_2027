# GalBot chamber service experiment log

**Experiment navigation** · [Live tray results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-tray.html) · [Packing history](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing.html) · [Research decisions](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-source-decisions.csv) · [Alerts](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-alerts.txt)

[Scoring and controls](#measurement) · [Setup](#setup) · [Research choices](#research) · [Opening and pickup](#opening) · [Placement changes](#placement) · [Operations](#operations) · [Reports](#reports) · [Run ledger](#ledger) · [A3 decision](#a3decision) · [Model results](#trainingresults) · [Code](#codeindex)

The project copy is the source of record. New evidence appears at the end. This file records experiments and decisions, including failures. For the current running count use the live tray results.

This is the decision record for HTX. Times use Singapore time (UTC+8). Entries through 27 December 2026 at 11:06 reconstruct earlier work from saved reports, code, configurations and local simulator traces. Missing history stays unverified. Later entries record when the local watcher observed a job or result. A job being queued says nothing about its outcome.

The target sequence is to face the chamber, open the lid with the left hand aligned to the left handle, secure the original part inside with the right hand, put it in the empty packing box on the side table, pick up the sponge, wipe, fit the replacement and close the lid. Touching the spare outside first is a failure. The left handle remains a visual quality check. The opening score cannot identify which hand made contact.

<a id="measurement"></a>

## How to read results

- **Autonomous** means the policy starts from reset using the public camera and robot observations. Local scene seeds configure the test harness only. An **assisted** test begins with recorded commands and reports the point where the learned controller takes over. A **replay check** evaluates predictions on existing data without changing the physical outcome. These categories have separate denominators.
- The simulator may count a 1 cm rise when the part tips, even with an open gripper. A carry handoff estimates a grasp from the fingers and the wrist. Review the wrist video to confirm the grasp. A release command, measured opening and stable placement are separate events.
- The box point requires the original part's center inside the box footprint, below its rim and moving at most 5 cm/s continuously for one second. Only the simulator can award that point. The next grasp requires separate visual and finger evidence. Predictions and scores are compared after a rollout. The live controller never gets the scores or the true task phase.
- One simulator tick is 20 ms. A controller generates 16 commands and normally executes four before observing again. A 1,840-tick run is a 36.8-second preview. The complete episode limit is 45,000 ticks. Repeating a seed does not guarantee identical actions or contact.

<a id="setup"></a>

## 24–25 December · Data, model and timing

| Decision | Why and what changed | Verification and limits |
|---|---|---|
| Rebuild on HTX | The Dikai project and its earlier checkpoint were not mounted here. Use the challenge simulator and Hugging Face data, GR00T N1.7 3B and Cosmos Reason2 tokenizer locally. Start with the pinned 16 demonstrations. | Data revision `b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59`. The HTX checkpoint is `pilot/batch-1798098725/checkpoints/001000/pretrained_model`. The later adapters reuse frozen features. |
| Check timing before ranking policies | Encoded video is 30 fps. The original simulation used 5 ms physics and decimation four. Decode video by index at its encoded rate and send one action per 50 Hz control tick. | Replay arrays 76225 and 76239 checked episodes 0, 1 and 11. Only episode 1 at 50 Hz opened stably and lifted the part. Those are recorded actions. Learned previews used 76236 and 76246. |
| Correct the action interface | Earlier commands reversed yaw 74 times in five seconds. Median wrist target changes were 715 mm compared with 1.55 mm in demonstrations. Restore joint defaults, compute forward kinematics, learn continuous 6D rotation targets and decode back to normalized XYZW. | Keep 20 channels for two absolute wrist poses, two grips and four wheel commands. Negative grip means close. The previous-action observation has 19 channels. Compare like-for-like channels only. See `iteration/geometry.py`, `research/audit.json` and `iteration/README.md`. |
| Scale supervision and retain a test split | The pilot was too narrow to judge different starting poses. The 900-recording manifest separates 802 training, 49 development and 49 reserved recordings. Cache the aligned cameras, state, action windows and hashes. | Earlier pilot holdouts had also appeared in the base fine-tune. Avoid claims of unseen generalization from those comparisons. The later release set has its own exclusions below. |
| Use stage-specific controllers | The full task requires the mobile base and both arms. A right hand reaching for the outside replacement before opening was an observed failure. Use the base and both arms for approach and opening, an inside grasp controller after visual admission, and a separate transport controller. | Motion comes from learned models. The phase interlocks, vetoes, holds and sensor thresholds are engineered. This is a hybrid system. It does not establish a learned preference for the left handle on every reset. |

<a id="research"></a>

## 26 December · Choosing which ideas to pursue

The following are local adaptations. The source index and earlier test notes are linked in the evidence section. No full reproduction of a paper is claimed.

| Observation | Decision and implementation |
|---|---|
| A full earlier episode scored 1/13. An independent scripted result is excluded. Four 802-episode continuation previews closed the right grip at ticks 60–76 before a first lid lift. | Stop spending the main budget on an undifferentiated full-task loss sweep. Fix checkpoint selection, rerun 84912, keep assisted starts separate, and use cheap stage-specific comparisons first. |
| With the wrist tracking error masked, two of five resets received stable opening. Both videos then showed the lid falling back. | Compare tracking and history on matched training draws. Require sustained visual evidence before pickup. Repeats and execution intervals used 85241 and 85251. Feedback fits used 85250 and history fits 85295. Full episode 85280 remained at 1/13. |
| In the approach comparison, base alone produced 0/4 initial lifts. Coordinated base and arms gave 4/4 initial lifts, with 0/4 stable by 9.6 s. | Keep coordinated base and arm control. Record initial heading, wrist motion and wheel commands. A straight-looking video or an initial lift alone cannot validate docking. |
| Whole-task and opening prompts each reached stable opening in 2/4 short previews. | Keep phase-specific behavior and an explicit right-grip interlock. Changing the text alone did not resolve sequencing. |
| GR00T 2-inspired loss sampling on 96 recordings gave 0.37% close-window coverage, against 1.42% for uniform bins and 10.11% in the event cache. | Reject that sampler variant. Retain event-centered data. The comparison measured coverage using the available N1.7 loss. |
| Near grasp, camera plus state prediction error was 20.4 mm. Robot history reduced it to 16.3 mm and adding camera history gave 15.9 mm. | Keep short motion history. Test future hand displacement supervision inspired by SuperSONIC at 12, 24 and 36 ticks, with the base movement accounted for. |
| ACT-style smoothing had no clear advantage. Demonstration retrieval tied the hand-target model at 1/4 stable openings. Corrected base motion alone yielded 0/4. | Deprioritize smoothing and retrieval. Retain short execution windows, motion diagnostics and camera grounding. No live lookup of a demonstration trajectory. |
| RoboLab and Humanoid World suggested separating scene setup and stage verification. EmbodiVerse suggested sensor fault testing. DexScale suggested separating simulation and learning. | Keep the official simulator, separate feature caches, use matched starts, log arm-specific video and check missing, frozen, darker, occluded and shifted images. Defer a simulator migration and corrective imitation until genuine corrections exist. No SERF, DAgger or HIL-SERL result is established here. |

<a id="opening"></a>

## 27 December · Opening and pickup

- **00:47–01:54**. The first 48 previews used the same default seed 42. Exclude them from the varied-start comparison. In 40 matched previews, five received stable opening, three enabled pickup and none lifted the part. The future-hand branch gave 2/8 stable openings against 0/8 for its control. Keep it as a candidate.
- **Early admission**. The first camera matcher accepted an open-looking lid at 13.68 s before the 14.14 s stable event. Stop that promotion. Require persistent matches and low image change across the upper lid. The recorded 40-run test admitted 18 original views with zero early decisions. Frozen and black frames admitted none. A central occlusion reduced permissions to three. These are detector checks.
- **Spatial model**. Add head and both wrist image encoders, estimates of the window and handle locations, visibility and future base/hand motion to the frozen GR00T features. On the first four matched starts the previous approach gave 0/4 stable openings, absolute targets gave 3/4, and relative targets gave 1/4. Use absolute wrist targets for opening. The first 32 spatial trials had 12 stable openings and three camera-confirmed holds. Two of six 1 cm events occurred without a close command.
- **Camera review**. Seeds 2539, 2447 and 2963 each showed a hold through 24 s in one reviewed run. On 2539 the left hand moved off the handle. On 2963 the right hand initiated the lift and the left joined. Preserve this limitation when showing any opening footage.
- **Carry transition**. The wrist grasp training windows ended 132 steps after the reference grip. The old controller could freeze when the chamber left the head view. Add `iteration/carry_policy.py` to transfer only after sustained right closure, measured finger loading and wrist rise. The carry model uses three images, GR00T features, arm pose, previous command and wheel odometry. Train on 30,806 windows and evaluate on 1,829 development windows. Each pair uses two training seeds.
- **C00–C04**. C00 checked lid admission. C01 compared relative models with and without the future movement objective. C02 changed pickup/transition behavior. C03 varied starts. C04 compared wrist models and exposed another early permission. Pause and recalibrate. From C05 require 36 consecutive matches above 0.69 with mean above 0.76, ten quiet updates and a fresh camera frame. Lower the maximum measured closure to 1.66 rad and require an 80 mm rise for carry. These are estimates of contact.
- **C05–C10**. Across C01–C10, three of 80 previews switched to carry. C05 trial 2 held the part too high above the tray. C10 trial 4 lost the part and reached about 1.70 rad, consistent with closing on air. C10 trial 7 held the part at about 1.59 rad, lowered it towards the tray and kept the fingers closed. Its learned release probability peaked around 0.41. No stable packing was confirmed. E0 uses relative carry targets and a future goal. E2 adds extra loss weight before release. C10 trial 7 used E0.
- **Supervisor gap**. The earlier queue ended around 05:52. The next work did not resume until about 10:42. A terminal session survived but the completed queue did not generate new work. Record this gap. Subsequent supervisors chain bounded comparisons, check occupancy, retry missing simulations and write status independent of the chat.

<a id="placement"></a>

## 27 December · Release and next-grasp changes

### 10:42–10:52 · Reject an empty hand and a high hover

**Problem.** A gripper can receive a close command with nothing between its fingers. A wrist can also be over the right table while the part is still too high to release.

**Change.** In `iteration/pack_gate.py`, fit coordinate-wise 5th–95th percentile bounds from the wrist and estimated base displacement four ticks before release in 802 training recordings. Monitor the measured finger angle. Three lost readings latch failure. Require a stopped base, more than 12 cm descent from peak wrist height and a wrist inside those training bounds. Require three consecutive release probabilities above 0.10, or two with the latest above 0.50. The lower threshold is conditional on all of the physical checks. These bounds approximate the release area and do not locate the actual tray.

**Evidence.** On earlier traces, this rejected the high C05 wrist and the lost part in C10 trial 4. It would have allowed release at tick 1184 in C10 trial 7. The counterfactual did not physically move the part. C11 Slurm array 87246 lost a simulator at startup. Retry 87275 replaced the missing index. C12 used array 87309. Across C11–C12, ten of sixteen lids opened stably, five permits were issued and there were three 1 cm events. No run established a carry or release.

### 10:43–10:47 · Train the placement specialist while resets run

- **Why.** The carry network could hover or keep squeezing. It also lacked training for withdrawing the hand and reaching for the sponge.
- **Data.** Cache 87255 and pack 87274 used `iteration/finish_data.py` and `iteration/finish_pack.py`. Derive weak stages from the first sustained right close, release and next long close. Keep holds lasting 80–540 ticks and delays of 45–510 ticks to the next grasp. Exclude 32 ambiguous recordings. The remaining 771 training and 48 development recordings supplied 90,073 aligned windows. No reserved test recordings entered this fit.
- **Model.** Array 87292 trained eight specialist networks, two seeds per combination of absolute or relative wrist targets and future-motion supervision on or off. Head and right wrist images, forward kinematics, previous commands and finger state predict wrist poses, wheel motion, grip logits, release proximity, next-grip proximity and a post-release appearance estimate. See `iteration/finish_model.py` and `out/finish/models/0.json` through `7.json`.
- **Choice.** Mean right wrist error near release was about 27 mm for relative targets and 32 mm for absolute targets. Keep the absolute opener and test relative release pairs F1 and F3. F3 adds a future displacement objective. A low wrist error is only evidence about imitation.
- **Integration.** In `iteration/finish_policy.py`, optionally blend 68% local right-wrist prediction with the carry prediction in the approach region. Use the stronger learned release vote with the physical checks. After release, wait for observed opening, allow withdrawal and inhibit base travel and a renewed close until permitted. The separate visual check requires both models above 0.92, low image change, at least six open-hand observations and repeated votes. A model can mistake a familiar post-release scene for a correctly packed box.
- **Audit.** `iteration/approach_confirm.py` compares actual transmitted commands with the logged commands. First-grasp authorization and sponge permission use different masks. Record gripper loss, carry, release, next permit, close and any early permit. Compare to simulator events offline. `iteration/carry_report.py` independently checks traces and seed identity.

### 10:51–11:03 · Separate upstream failure from placement failure

| Experiment | Why and how | Observed outcome and decision |
|---|---|---|
| A1, array 87336 | Replay training episodes 1, 68 and 377 to a pre-release cut. Test both learned finish pairs. | Zero of eight had a plausible hold at handoff. All eight empty-hand releases were blocked. Exclude these starts from placement effectiveness. |
| C13, array 87361 | Compare the previous carry controller with and without the local descent blend on matched starts. Disable next-grip progression pending evidence. | Four of eight stable openings and two permits. No first grip. C11–C13 together yielded 14 stable openings, seven permits and zero carries in 24 trials. These runs cannot rank release methods. |
| A2, array 87375 | Replay two earlier successful pickup prefixes at two handoff times each. One begins with demonstration 68 followed by the learned wrist model. The other uses the recorded commands of autonomous C10 trial 7 at seed 3329. After the cut the specialist predicts its own commands. | All eight passed the initial hold proxy, issued release and opened their fingers. Zero earned the box point. In the first setup the part was beside the tray. In the second it remained tilted at the rim. Three false visual permissions, zero next-grip commands. Disable progression in new autonomous configurations. |
| Post-release classifier check | Measure four-frame confidence with a stationary view on development demonstrations. | F1 identified a post-release view in 48/48 and F3 in 46/48. F3 also matched an early sequence. The three false A2 permits show why the positive demonstration results cannot establish correct placement. |

### 10:52–11:07 · Improve the grasp, then test at the same starts

1. **Inspect the cause.** In two real holds the thin handle was between the fingers. C11 trial 5 closed with it outside the left finger. Compare the prior command and public observation to rule out a previous-wrist channel mismatch. On the three inspected runs the first 14 channels agreed.
2. **Train.** Build 51,911 contact windows using two wrist frames, a short command history, wrist kinematics and finger state. Array 87351 trained eight fits on 802 demonstrations with 49 development episodes. Compare absolute versus relative commands and an auxiliary contact goal predicting displacement toward the grasp. Keep seeds 611 and 612 paired. The target is the demonstrated wrist at contact, a proxy for the handle. See `iteration/aim_data.py`, `aim_model.py`, `aim_policy.py` and `aim_check.py`.
3. **Choose the check.** Near contact, relative targets yielded roughly 19–20 mm error compared with 23–24 mm for absolute targets. On six old wrist sequences a 0.50 visual check at the original closing instant would allow two holds and block three of four misses. The subsequent slip was still allowed. Keep the finger-loss check and evaluate from reset. This six-case inspection is a development diagnostic.
4. **Compare alternatives.** The veto variant blocks a poorly aligned close by the previous model. Intent uses the learned contact goal. Relative uses change from the last wrist command. Combine keeps the old base and left arm while changing the right arm. All four apply the camera check before a new grip. C14 ran on seeds 3329 and 2963. Six of eight stable lids, four permits and three 1 cm events included two lifts without a close. Trial 3 with intent switched to carry at tick 1408 after closing at 1304, then lost the part. No release. No variant is yet proven.
5. **Compare the lid detector independently.** Additional templates use stable views from C05–C08. Require 36 matches above 0.74 with mean above 0.81 and at least 16 quiet updates for the extra route. In 43 eligible archived sequences outside that template set there were five additional permits and zero early ones by the offline calculation. Compression, frozen views and policy changes can alter live results. Keep the comparison on new resets separate. See `iteration/holdout_lid.py` and `additional_lid.py`.

### 11:03 onward · Correct where the part is placed

**Decision.** Stop treating a release vote as evidence of tray alignment. The same movement can place the part on the tabletop beside the tray or catch the rim. The green sponge is a visible reference beside the tray. It is not the object to pick up during packing.

**Implementation.** `iteration/tray_target.py` detects the green region in the head image. Fit a robust quadratic mapping from its center to the demonstrated release wrist pose. Estimate the per-axis correction gain and movement limits from the final 70 ticks of the training approaches. The fitted set contained 665 training examples after filtering. On 45 development examples with a detection, median horizontal error was 58 mm against 80 mm for a constant mean target. The code uses the original grasp orientation or the fitted orientation in paired tests. A missing landmark is a reason to withhold release.

**A3 test.** Array 87438 depends on C14 finishing to keep the eight-GPU cap. Both prior pickups hand off before placement this time. Compare two wrist orientations and the two finish pairs. Explicitly block a sponge attempt during this diagnostic. A3 tests the marker correction only in the assisted harness. Promotion to autonomous control requires separate integration and evaluation.

<a id="operations"></a>

## Operating record

- The working tree is `~/work/cook/embodied_ai_2027` on HTX. The observed Git base was `c7a04e4`. Working files include local research additions beyond that commit. No submission is implied.
- Use Zellij session `ecm-reports`. The watchers submit one-GPU Slurm workers, respect a ceiling of eight concurrent GPUs and leave the held decoder job alone. The independent local reports do not deliver external notifications. The recorded deadline is 28 December at 18:04 SGT.
- `iteration/aim_campaign.py` schedules C14–C16 on matched seeds, selects candidates for C17, then compares them on new starts in C18–C21. It ranks successful placement and sponge pickup before grip proxies. An uninformative tie keeps veto and intent as comparison candidates. `iteration/lid_followup.py` schedules C22–C25 to compare additional lid views. Planned trials do not count until their summaries exist. Missing tasks may retry once. Early permission pauses progression for inspection.
- Read `out/finish/logs`, `out/carry/logs` and `out/approach-study/confirm` for controller settings, Slurm IDs, results, recorded actions, robot sensors, guard traces and server logs. `out/finish/assisted` stores replay-assisted experiments separately. `iteration/tray_status.py` and `tray_clip.py` build the dashboard and clips. The heavy videos remain on disk.
- Local status commands include `squeue -u "$USER"`, `zellij list-sessions` and `tail -n 30 out/finish/logs/campaign.log`. The run controls include `out/carry/STOP` and the existing project stop files. Do not start duplicate supervisors. A watcher running in Zellij survives chat closure while its host, session and scheduler remain available. It ends with the bounded study, a stop condition or the deadline.

<a id="reports"></a>

## Evidence index

### Current results

- [GalBot-tray.html](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-tray.html)
- [GalBot-tray.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-tray.json)
- [GalBot-packing.html](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing.html)
- [GalBot-wrist-results.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-wrist-results.json)
- [GalBot-additional-lid.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-additional-lid.json)
- [GalBot-tray-validation.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-tray-validation.json)
- [GalBot-alerts.txt](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-alerts.txt)

### Data, controls and research

- [GalBot-manifest.csv](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-manifest.csv)
- [GalBot-training-audit.csv](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-training-audit.csv)
- [GalBot-128-sources.csv](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-128-sources.csv)
- [GalBot-research-review.html](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-research-review.html)
- [GalBot-source-decisions.csv](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-source-decisions.csv)
- [GalBot-design-review.html](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-design-review.html)

### Earlier experiment reports

- [GalBot-32-trials.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-32-trials.md)
- [GalBot-continuation.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-continuation.md)
- [GalBot-first-part-review.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-first-part-review.md)
- [GalBot-hand-targets.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hand-targets.md)
- [GalBot-hold-results.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hold-results.md)
- [GalBot-how-training-works.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-how-training-works.md)
- [GalBot-matched.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-matched.md)
- [GalBot-opening-pickup.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-opening-pickup.md)
- [GalBot-packing-notes.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-notes.md)
- [GalBot-prompt-rollouts.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-prompt-rollouts.md)
- [GalBot-prompt-timing.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-prompt-timing.md)
- [GalBot-spatial-review.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-spatial-review.md)
- [GalBot-training-evidence.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-training-evidence.md)
- [GalBot-update.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-update.md)
- [GalBot-what-to-use.md](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-what-to-use.md)

### Supporting measurements

- [GalBot-approach-check.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-approach-check.json)
- [GalBot-approach-commands.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-approach-commands.json)
- [GalBot-approach-memory.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-approach-memory.json)
- [GalBot-base-drift.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-base-drift.json)
- [GalBot-base-first32.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-base-first32.json)
- [GalBot-calibrated.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-calibrated.json)
- [GalBot-camera-stress-guarded5.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-camera-stress-guarded5.json)
- [GalBot-direct.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-direct.json)
- [GalBot-drive.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-drive.json)
- [GalBot-hand-targets.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hand-targets.json)
- [GalBot-handle-check.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-handle-check.json)
- [GalBot-history-reload.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-history-reload.json)
- [GalBot-hover-study.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hover-study.json)
- [GalBot-lab.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-lab.json)
- [GalBot-landing.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-landing.json)
- [GalBot-lid-motion-replay.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-lid-motion-replay.json)
- [GalBot-lid-recheck.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-lid-recheck.json)
- [GalBot-matched.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-matched.json)
- [GalBot-measured-approach.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-measured-approach.json)
- [GalBot-motion-calibration.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-motion-calibration.json)
- [GalBot-opening-pose.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-opening-pose.json)
- [GalBot-pack-gpu-checks.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pack-gpu-checks.json)
- [GalBot-packing-replay.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-replay.json)
- [GalBot-packing-validation.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-validation.json)
- [GalBot-packing.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing.json)
- [GalBot-paper-hands.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-paper-hands.json)
- [GalBot-paper-sampling.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-paper-sampling.json)
- [GalBot-progress.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-progress.json)
- [GalBot-prompt-dev.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-prompt-dev.json)
- [GalBot-prompt-test.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-prompt-test.json)
- [GalBot-range-check.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-range-check.json)
- [GalBot-release-study.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-study.json)
- [GalBot-retrieval.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-retrieval.json)
- [GalBot-seed-audit.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-seed-audit.json)
- [GalBot-spatial-trials.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-spatial-trials.json)
- [GalBot-vision-readout-802.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-vision-readout-802.json)
- [GalBot-vision-readout-96.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-vision-readout-96.json)
- [GalBot-wrist-jumps.json](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-wrist-jumps.json)

<a id="ledger"></a>

## Job and outcome ledger

The watcher in `iteration/decision_log.py` appends entries to this file. It uses local job markers, saved trial summaries and the publication time of clips. Configuration links include start seeds, checkpoints, methods and preview limits. Numbered trial links lead to the original JSON summaries. Times in the trial tables are simulated seconds. A dash means no recorded event. Counters for stages absent in an older controller stay zero. Some submission entries have no matching result because those jobs only produced fits, caches or partial records.

The six values in the wrist supervisor comparisons are the counts of sponge with packing, packing after release, release while apparently holding, carry without a detected loss, sustained grip proxy and the negative number of detected losses. The supervisor uses that order to rank candidates. Earlier alerts describe conditions at their recorded time. Later recovery or retry entries may supersede them.


<!-- entry job-85241 -->
### 26 Dec 22:27 SGT · repeat submitted

Slurm 85241 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/repeat.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/repeat)

<!-- entry job-85250 -->
### 26 Dec 22:29 SGT · fit submitted

Slurm 85250 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/fit.id) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/fit)

<!-- entry job-85251 -->
### 26 Dec 22:29 SGT · stride submitted

Slurm 85251 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/stride.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/stride)

<!-- entry summary-repeat -->
### 26 Dec 22:31 SGT · repeat results

Trials 8 | Stable lid 2 | Pickup permit 0 | Right close 8 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry monitor-f071af025e7f5c663246 -->
### 26 Dec 22:34 SGT · Supervisor record

26 Dec 22:34 SGT · Two of five repeats scored stable opening. The lid fell back down in both recordings before pickup. No part lift in any repeat.

<!-- entry job-85280 -->
### 26 Dec 22:35 SGT · fullbase submitted

Slurm 85280 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/fullbase.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/fullbase)

<!-- entry summary-stride -->
### 26 Dec 22:36 SGT · stride results

Trials 4 | Stable lid 0 | Pickup permit 0 | Right close 4 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85295 -->
### 26 Dec 22:42 SGT · hfit submitted

Slurm 85295 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/hfit.id) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/hfit)

<!-- entry job-85298 -->
### 26 Dec 22:43 SGT · screen submitted

Slurm 85298 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/screen.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/screen)

<!-- entry job-85308 -->
### 26 Dec 22:49 SGT · reload submitted

Slurm 85308 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/reload.id)

<!-- entry summary-screen -->
### 26 Dec 22:53 SGT · screen results

Trials 8 | Stable lid 2 | Pickup permit 0 | Right close 5 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85317 -->
### 26 Dec 22:53 SGT · verify submitted

Slurm 85317 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/verify.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/verify)

<!-- entry job-85329 -->
### 26 Dec 22:59 SGT · hcheck submitted

Slurm 85329 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/hcheck.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/hcheck)

<!-- entry monitor-c61df08ae03eb7a64b00 -->
### 26 Dec 23:02 SGT · Supervisor record

26 Dec 23:02 SGT · Models 0 and 3 failed the approach check in the two lid clips. The left hand crossed to the wrong side and the right hand reached outside the chamber. The lid milestone alone cannot confirm correct opening.

<!-- entry monitor-dc59618a21d40bd96f24 -->
### 26 Dec 23:03 SGT · Supervisor record

26 Dec 23:03 SGT · Opening repeated, but no part lift in the selected follow-up. Inspect the wrist video. No more blind fitting.

<!-- entry summary-verify -->
### 26 Dec 23:03 SGT · verify results

Trials 10 | Stable lid 2 | Pickup permit 0 | Right close 9 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85387 -->
### 26 Dec 23:08 SGT · front submitted

Slurm 85387 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/front.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/front)

<!-- entry monitor-2dee8e05cfc9f02da094 -->
### 26 Dec 23:15 SGT · Supervisor record

26 Dec 23:15 SGT · front did not finish at indices [0]. One retry only.

<!-- entry job-85419 -->
### 26 Dec 23:15 SGT · front.retry submitted

Slurm 85419 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/front.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/front)

<!-- entry job-85421 -->
### 26 Dec 23:16 SGT · inside submitted

Slurm 85421 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/inside.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/inside)

<!-- entry monitor-18ed54255b519a487b7f -->
### 26 Dec 23:17 SGT · Supervisor record

26 Dec 23:17 SGT · Approach tests finished. Verify chamber centering, left handle and right support in the recordings before evaluating extraction.

<!-- entry summary-front -->
### 26 Dec 23:17 SGT · front results

Trials 8 | Stable lid 0 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry monitor-5cb00ac751a26f5f1b7b -->
### 26 Dec 23:19 SGT · Supervisor record

26 Dec 23:19 SGT · First-part tests complete. 0/4 reached stable opening and 0/4 lifted the old part. Check the two handle views and the right grasp before promotion.

<!-- entry monitor-a576d101458155b0b6d9 -->
### 26 Dec 23:19 SGT · Supervisor record

26 Dec 23:19 SGT · No matched history variant improved part lifts with repeated stable lid scores. Stop this branch and inspect the handoff.

<!-- entry summary-hcheck -->
### 26 Dec 23:19 SGT · hcheck results

Trials 20 | Stable lid 3 | Pickup permit 0 | Right close 7 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry summary-inside -->
### 26 Dec 23:19 SGT · inside results

Trials 4 | Stable lid 0 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85426 -->
### 26 Dec 23:20 SGT · handoff submitted

Slurm 85426 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/handoff.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/handoff)

<!-- entry monitor-9ef3c84e10593eef12f2 -->
### 26 Dec 23:23 SGT · Supervisor record

26 Dec 23:23 SGT · Longer contact tests finished. coordinated · 0/4 stable openings and 0/4 part lifts. earlier · 0/3 stable openings and 0/3 part lifts. Check the left handle before further training.

<!-- entry summary-handoff -->
### 26 Dec 23:23 SGT · handoff results

Trials 7 | Stable lid 0 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85463 -->
### 26 Dec 23:30 SGT · lidonly submitted

Slurm 85463 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/lidonly.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/lidonly)

<!-- entry job-85483 -->
### 26 Dec 23:33 SGT · lidmean submitted

Slurm 85483 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/lidmean.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/lidmean)

<!-- entry monitor-5d2312cd26c5df607758 -->
### 26 Dec 23:34 SGT · Supervisor record

26 Dec 23:34 SGT · Whole task · 2/4 stable openings, 4 switched to lid control. Lid prompt · 2/4 stable openings, 4 switched to lid control. Review handle contact. The pickup controller was disabled during these tests.

<!-- entry summary-lidonly -->
### 26 Dec 23:34 SGT · lidonly results

Trials 8 | Stable lid 4 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry monitor-57c75efb9db263af7ece -->
### 26 Dec 23:36 SGT · Supervisor record

26 Dec 23:36 SGT · Smoothed transition tests · 4/6 stable openings. Check the wrist recordings before enabling pickup.

<!-- entry summary-lidmean -->
### 26 Dec 23:36 SGT · lidmean results

Trials 6 | Stable lid 4 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85495 -->
### 26 Dec 23:36 SGT · lidhold submitted

Slurm 85495 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/lidhold.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/lidhold)

<!-- entry monitor-9129ec10cd49bb0684fb -->
### 26 Dec 23:39 SGT · Supervisor record

26 Dec 23:39 SGT · Long opening trials · 4/7 stable milestones. Review the last frames and right hand before enabling the pickup model.

<!-- entry summary-lidhold -->
### 26 Dec 23:39 SGT · lidhold results

Trials 7 | Stable lid 4 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry monitor-fe28af732a7f40b646d9 -->
### 26 Dec 23:52 SGT · Supervisor record

26 Dec 23:52 SGT · fullbase finished with 1/13 and no part lift. Review approach and first contact.

<!-- entry summary-fullbase -->
### 26 Dec 23:52 SGT · fullbase results

Trials 1 | Stable lid 0 | Pickup permit 0 | Right close 1 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85671 -->
### 27 Dec 00:34 SGT · guarded submitted

Slurm 85671 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded)

<!-- entry summary-guarded -->
### 27 Dec 00:37 SGT · guarded results

Trials 8 | Stable lid 4 | Pickup permit 4 | Right close 2 | 1 cm 2 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85684 -->
### 27 Dec 00:37 SGT · guarded2 submitted

Slurm 85684 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded2.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded2)

<!-- entry summary-guarded2 -->
### 27 Dec 00:40 SGT · guarded2 results

Trials 8 | Stable lid 4 | Pickup permit 3 | Right close 2 | 1 cm 3 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85695 -->
### 27 Dec 00:40 SGT · guarded3 submitted

Slurm 85695 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded3.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded3)

<!-- entry summary-guarded3 -->
### 27 Dec 00:43 SGT · guarded3 results

Trials 8 | Stable lid 5 | Pickup permit 5 | Right close 5 | 1 cm 5 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85708 -->
### 27 Dec 00:44 SGT · guarded4 submitted

Slurm 85708 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded4.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded4)

<!-- entry monitor-8ed81effd8175eb3ad00 -->
### 27 Dec 00:47 SGT · Supervisor record

27 Dec 00:47 SGT · 1/8 trials passed the command and lift checks. Confirm the wrist and part in the video before any full episode.

<!-- entry summary-guarded4 -->
### 27 Dec 00:47 SGT · guarded4 results

Trials 8 | Stable lid 3 | Pickup permit 3 | Right close 2 | 1 cm 2 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85732 -->
### 27 Dec 00:47 SGT · guarded5 submitted

Slurm 85732 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded5.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded5)

<!-- entry monitor-7b9000842a3018d0713c -->
### 27 Dec 00:51 SGT · Supervisor record

27 Dec 00:51 SGT · Early unlock in guarded5. No further automatic batches.

<!-- entry monitor-c8b0ea50296db51debd9 -->
### 27 Dec 00:51 SGT · Supervisor record

27 Dec 00:51 SGT · Camera enabled pickup before stable opening. Inspect guarded5 before promotion.

<!-- entry summary-guarded5 -->
### 27 Dec 00:53 SGT · guarded5 results

Trials 8 | Stable lid 4 | Pickup permit 4 | Right close 3 | 1 cm 3 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 1

Review early admission before promoting this controller.

<!-- entry job-85862 -->
### 27 Dec 01:30 SGT · guarded6 submitted

Slurm 85862 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded6.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded6)

<!-- entry summary-guarded6 -->
### 27 Dec 01:33 SGT · guarded6 results

Trials 8 | Stable lid 1 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85877 -->
### 27 Dec 01:33 SGT · guarded7 submitted

Slurm 85877 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded7.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded7)

<!-- entry summary-guarded7 -->
### 27 Dec 01:37 SGT · guarded7 results

Trials 8 | Stable lid 2 | Pickup permit 1 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85896 -->
### 27 Dec 01:37 SGT · guarded8 submitted

Slurm 85896 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded8.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded8)

<!-- entry summary-guarded8 -->
### 27 Dec 01:40 SGT · guarded8 results

Trials 8 | Stable lid 0 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85918 -->
### 27 Dec 01:41 SGT · guarded9 submitted

Slurm 85918 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded9.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded9)

<!-- entry summary-guarded9 -->
### 27 Dec 01:44 SGT · guarded9 results

Trials 8 | Stable lid 2 | Pickup permit 1 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85940 -->
### 27 Dec 01:45 SGT · guarded10 submitted

Slurm 85940 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded10.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded10)

<!-- entry summary-guarded10 -->
### 27 Dec 01:48 SGT · guarded10 results

Trials 8 | Stable lid 1 | Pickup permit 1 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-85958 -->
### 27 Dec 01:50 SGT · guarded11 submitted

Slurm 85958 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded11.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guarded11)

<!-- entry summary-guarded11 -->
### 27 Dec 01:53 SGT · guarded11 results

Trials 8 | Stable lid 0 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86254 -->
### 27 Dec 04:05 SGT · guardedL00 submitted

Slurm 86254 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL00.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL00)

<!-- entry summary-guardedL00 -->
### 27 Dec 04:08 SGT · guardedL00 results

Trials 8 | Stable lid 0 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86298 -->
### 27 Dec 04:08 SGT · land-fusion submitted

Slurm 86298 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/land-fusion.id)

<!-- entry job-86306 -->
### 27 Dec 04:09 SGT · guardedL01 submitted

Slurm 86306 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL01.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL01)

<!-- entry summary-guardedL01 -->
### 27 Dec 04:12 SGT · guardedL01 results

Trials 8 | Stable lid 5 | Pickup permit 3 | Right close 2 | 1 cm 2 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86329 -->
### 27 Dec 04:12 SGT · guardedL02 submitted

Slurm 86329 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL02.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL02)

<!-- entry summary-guardedL02 -->
### 27 Dec 04:15 SGT · guardedL02 results

Trials 8 | Stable lid 3 | Pickup permit 3 | Right close 0 | 1 cm 2 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86340 -->
### 27 Dec 04:15 SGT · land-left submitted

Slurm 86340 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/land-left.id)

<!-- entry job-86349 -->
### 27 Dec 04:16 SGT · guardedL04 submitted

Slurm 86349 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL04.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL04)

<!-- entry summary-guardedL04 -->
### 27 Dec 04:19 SGT · guardedL04 results

Trials 8 | Stable lid 2 | Pickup permit 1 | Right close 1 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86358 -->
### 27 Dec 04:19 SGT · guardedL03 submitted

Slurm 86358 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL03.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedL03)

<!-- entry monitor-4ce09372aeed62bf2770 -->
### 27 Dec 04:25 SGT · Supervisor record

27 Dec 04:25 SGT · Early pickup authorisation. No promotion or further arrays.

<!-- entry summary-guardedL03 -->
### 27 Dec 04:25 SGT · guardedL03 results

Trials 16 | Stable lid 3 | Pickup permit 3 | Right close 1 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 1

Review early admission before promoting this controller.

<!-- entry job-86480 -->
### 27 Dec 05:07 SGT · guardedC00 submitted

Slurm 86480 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC00.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC00) · 8 trial settings

<!-- entry summary-guardedC00 -->
### 27 Dec 05:10 SGT · guardedC00 results

Trials 8 | Stable lid 4 | Pickup permit 4 | Right close 3 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86500 -->
### 27 Dec 05:10 SGT · guardedC01 submitted

Slurm 86500 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC01.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC01) · 8 trial settings

<!-- entry summary-guardedC01 -->
### 27 Dec 05:14 SGT · guardedC01 results

Trials 8 | Stable lid 5 | Pickup permit 4 | Right close 1 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86513 -->
### 27 Dec 05:14 SGT · guardedC02 submitted

Slurm 86513 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC02.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC02) · 8 trial settings

<!-- entry summary-guardedC02 -->
### 27 Dec 05:18 SGT · guardedC02 results

Trials 8 | Stable lid 3 | Pickup permit 3 | Right close 2 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86529 -->
### 27 Dec 05:18 SGT · guardedC03 submitted

Slurm 86529 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC03.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC03) · 8 trial settings

<!-- entry summary-guardedC03 -->
### 27 Dec 05:22 SGT · guardedC03 results

Trials 8 | Stable lid 1 | Pickup permit 1 | Right close 1 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86539 -->
### 27 Dec 05:22 SGT · guardedC04 submitted

Slurm 86539 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC04.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC04) · 8 trial settings

<!-- entry job-86548 -->
### 27 Dec 05:23 SGT · guardedC04.retry submitted

Slurm 86548 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC04.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC04) · 8 trial settings

<!-- entry monitor-471ede290ff9ec5afd5f -->
### 27 Dec 05:25 SGT · Supervisor record

27 Dec 05:25 SGT · Camera check admitted pickup early. Inspect guardedC04

<!-- entry summary-guardedC04 -->
### 27 Dec 05:27 SGT · guardedC04 results

Trials 8 | Stable lid 5 | Pickup permit 3 | Right close 1 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 1

Review early admission before promoting this controller.

<!-- entry job-86561 -->
### 27 Dec 05:27 SGT · guardedC05 submitted

Slurm 86561 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC05.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC05) · 8 trial settings

<!-- entry summary-guardedC05 -->
### 27 Dec 05:30 SGT · guardedC05 results

Trials 8 | Stable lid 5 | Pickup permit 3 | Right close 1 | 1 cm 1 | Carry 1 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry video-GalBot-guardedC05-2 -->
### 27 Dec 05:30 SGT · Camera evidence

[GalBot-guardedC05-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC05-2.mp4) · Autonomous preview

<!-- entry job-86573 -->
### 27 Dec 05:30 SGT · guardedC06 submitted

Slurm 86573 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC06.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC06) · 8 trial settings

<!-- entry summary-guardedC06 -->
### 27 Dec 05:34 SGT · guardedC06 results

Trials 8 | Stable lid 4 | Pickup permit 2 | Right close 0 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86589 -->
### 27 Dec 05:35 SGT · guardedC07 submitted

Slurm 86589 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC07.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC07) · 8 trial settings

<!-- entry summary-guardedC07 -->
### 27 Dec 05:39 SGT · guardedC07 results

Trials 8 | Stable lid 6 | Pickup permit 4 | Right close 2 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86599 -->
### 27 Dec 05:39 SGT · guardedC08 submitted

Slurm 86599 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC08.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC08) · 8 trial settings

<!-- entry summary-guardedC08 -->
### 27 Dec 05:43 SGT · guardedC08 results

Trials 8 | Stable lid 2 | Pickup permit 1 | Right close 1 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86627 -->
### 27 Dec 05:44 SGT · guardedC09 submitted

Slurm 86627 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC09.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC09) · 8 trial settings

<!-- entry summary-guardedC09 -->
### 27 Dec 05:48 SGT · guardedC09 results

Trials 8 | Stable lid 2 | Pickup permit 1 | Right close 0 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry job-86649 -->
### 27 Dec 05:48 SGT · guardedC10 submitted

Slurm 86649 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC10.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC10) · 8 trial settings

<!-- entry video-GalBot-guardedC10-4 -->
### 27 Dec 05:52 SGT · Camera evidence

[GalBot-guardedC10-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC10-4.mp4) · Autonomous preview

<!-- entry summary-guardedC10 -->
### 27 Dec 05:52 SGT · guardedC10 results

Trials 8 | Stable lid 4 | Pickup permit 3 | Right close 2 | 1 cm 2 | Carry 2 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

<!-- entry video-GalBot-guardedC10-7 -->
### 27 Dec 05:52 SGT · Camera evidence

[GalBot-guardedC10-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC10-7.mp4) · Autonomous preview

<!-- entry job-87246 -->
### 27 Dec 10:42 SGT · guardedC11 submitted

Slurm 87246 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11) · 8 trial settings

<!-- entry job-87255 -->
### 27 Dec 10:43 SGT · cache submitted

Slurm 87255 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/cache.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry job-87274 -->
### 27 Dec 10:43 SGT · pack submitted

Slurm 87274 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/pack.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry job-87275 -->
### 27 Dec 10:44 SGT · guardedC11.retry submitted

Slurm 87275 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11) · 8 trial settings

<!-- entry job-87292 -->
### 27 Dec 10:46 SGT · fit submitted

Slurm 87292 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/fit.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry summary-guardedC11 -->
### 27 Dec 10:48 SGT · guardedC11 results

Trials 8 | Stable lid 6 | Pickup permit 3 | Right close 2 | 1 cm 2 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11/0-87275/summary.json) | 3329 | retain1 E0 | 9.5 | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11/1-87248/summary.json) | 3329 | retain1 E0 | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11/2-87249/summary.json) | 2963 | retain1 E0 | 11.48 | 30.74 | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11/3-87250/summary.json) | 2447 | retain1 E0 | 9.8 | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11/4-87251/summary.json) | 3329 | retain1 E2 | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11/5-87252/summary.json) | 3329 | retain1 E2 | 9.78 | 18.7 | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11/6-87253/summary.json) | 2963 | retain1 E2 | 9.58 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC11/7-87246/summary.json) | 2447 | retain1 E2 | 10.3 | — | — | — | — | — | — | — | — |

<!-- entry job-87309 -->
### 27 Dec 10:48 SGT · guardedC12 submitted

Slurm 87309 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12) · 8 trial settings

<!-- entry summary-guardedC12 -->
### 27 Dec 10:51 SGT · guardedC12 results

Trials 8 | Stable lid 4 | Pickup permit 2 | Right close 0 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12/0-87310/summary.json) | 2963 | retain1 E2 | 9.22 | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12/1-87311/summary.json) | 3329 | retain1 E2 | 9.9 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12/2-87312/summary.json) | 2539 | retain1 E2 | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12/3-87313/summary.json) | 2963 | retain1 E2 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12/4-87314/summary.json) | 2963 | retain1 E0 | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12/5-87315/summary.json) | 3329 | retain1 E0 | 7.98 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12/6-87316/summary.json) | 2539 | retain1 E0 | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC12/7-87309/summary.json) | 2963 | retain1 E0 | 8.64 | 12.42 | — | — | — | — | — | — | lift without close |

<!-- entry job-87336 -->
### 27 Dec 10:51 SGT · Assisted a1 submitted

Slurm 87336 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a1.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry job-87351 -->
### 27 Dec 10:54 SGT · aim-fit submitted

Slurm 87351 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/aim/fit.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry summary-a1 -->
### 27 Dec 10:55 SGT · Assisted a1 finished

0/8 plausible starts, 0 release commands on plausible starts, 0 stable box events after release, 0 early next permits. Excluded from autonomous totals. The initializations cannot evaluate placement.

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a1-0-87337/summary.json) | 1 | F1  | 8.48 | — | 11.76 | — | — | — | — | — | invalid start, loss detected |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a1-1-87338/summary.json) | 68 | F1  | 9.62 | — | 18.24 | — | — | — | — | — | invalid start, loss detected |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a1-2-87339/summary.json) | 377 | F1  | 9.76 | — | 15.04 | — | — | — | — | — | invalid start, loss detected |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a1-3-87340/summary.json) | 1 | F1  | 8.48 | — | 12.48 | — | — | — | — | — | invalid start, loss detected |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a1-4-87341/summary.json) | 1 | F3  | 8.48 | — | 11.76 | — | — | — | — | — | invalid start, loss detected |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a1-5-87342/summary.json) | 68 | F3  | 9.62 | — | 18.24 | — | — | — | — | — | invalid start, loss detected |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a1-6-87343/summary.json) | 377 | F3  | 9.76 | — | 15.04 | — | — | — | — | — | invalid start, loss detected |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a1-7-87336/summary.json) | 1 | F3  | 8.48 | — | 12.48 | — | — | — | — | — | invalid start, loss detected |

<!-- entry job-87361 -->
### 27 Dec 10:55 SGT · guardedC13 submitted

Slurm 87361 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13) · 8 trial settings · Next grasp disabled

<!-- entry summary-guardedC13 -->
### 27 Dec 10:59 SGT · guardedC13 results

Trials 8 | Stable lid 4 | Pickup permit 2 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13/0-87362/summary.json) | 3329 | retain1 E2 F1 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13/1-87363/summary.json) | 2963 | retain1 E2 F1 | 13.18 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13/2-87364/summary.json) | 2447 | retain1 E2 F1 | 10.64 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13/3-87365/summary.json) | 3329 | retain1 E2 F1 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13/4-87366/summary.json) | 3329 | retain1 E2 F1 | 16.6 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13/5-87367/summary.json) | 2963 | retain1 E2 F1 | 9.92 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13/6-87368/summary.json) | 2447 | retain1 E2 F1 | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC13/7-87361/summary.json) | 3329 | retain1 E2 F1 | — | — | — | — | — | — | — | — | — |

<!-- entry job-87375 -->
### 27 Dec 10:59 SGT · Assisted a2 submitted

Slurm 87375 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a2.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry video-GalBot-release-a2-0 -->
### 27 Dec 11:02 SGT · Camera evidence

[GalBot-release-a2-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-0.mp4) · Assisted start

<!-- entry video-GalBot-release-a2-1 -->
### 27 Dec 11:02 SGT · Camera evidence

[GalBot-release-a2-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-1.mp4) · Assisted start

<!-- entry video-GalBot-release-a2-4 -->
### 27 Dec 11:02 SGT · Camera evidence

[GalBot-release-a2-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-4.mp4) · Assisted start

<!-- entry video-GalBot-release-a2-5 -->
### 27 Dec 11:02 SGT · Camera evidence

[GalBot-release-a2-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-5.mp4) · Assisted start

<!-- entry video-GalBot-release-a2-6 -->
### 27 Dec 11:02 SGT · Camera evidence

[GalBot-release-a2-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-6.mp4) · Assisted start

<!-- entry video-GalBot-release-a2-7 -->
### 27 Dec 11:02 SGT · Camera evidence

[GalBot-release-a2-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-7.mp4) · Assisted start

<!-- entry summary-a2 -->
### 27 Dec 11:02 SGT · Assisted a2 finished

8/8 plausible starts, 8 release commands on plausible starts, 0 stable box events after release, 3 early next permits. Excluded from autonomous totals. Keep placement unverified.

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a2-0-87376/summary.json) | demo68_then_learned_wrist | F1  | 9.62 | 14.26 | 17.60 | 17.76 | — | 21.28 | — | — | plausible start, early permit, no box point |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a2-1-87377/summary.json) | demo68_then_learned_wrist | F1  | 9.62 | 14.26 | 16.72 | 18.48 | — | 19.68 | — | — | plausible start, early permit, no box point |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a2-2-87378/summary.json) | C10-7 | F1  | 9.58 | 15.4 | 23.36 | 25.44 | — | — | — | — | plausible start, no box point |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a2-3-87379/summary.json) | C10-7 | F1  | 9.58 | 15.4 | 22.00 | 24.40 | — | — | — | — | plausible start, no box point |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a2-4-87380/summary.json) | demo68_then_learned_wrist | F3  | 9.62 | 14.26 | 17.60 | 17.76 | — | 19.12 | — | — | plausible start, early permit, no box point |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a2-5-87381/summary.json) | demo68_then_learned_wrist | F3  | 9.62 | 14.26 | 16.72 | 18.08 | — | — | — | — | plausible start, no box point |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a2-6-87382/summary.json) | C10-7 | F3  | 9.58 | 15.4 | 23.36 | 24.32 | — | — | — | — | plausible start, no box point |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a2-7-87375/summary.json) | C10-7 | F3  | 9.58 | 15.4 | 22.00 | 23.04 | — | — | — | — | plausible start, no box point |

<!-- entry job-87402 -->
### 27 Dec 11:02 SGT · guardedC14 submitted

Slurm 87402 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14) · 8 trial settings · combine, intent, relative, veto · Next grasp disabled

<!-- entry video-GalBot-release-a2-2 -->
### 27 Dec 11:03 SGT · Camera evidence

[GalBot-release-a2-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-2.mp4) · Assisted start

<!-- entry video-GalBot-release-a2-3 -->
### 27 Dec 11:03 SGT · Camera evidence

[GalBot-release-a2-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-3.mp4) · Assisted start

<!-- entry job-87438 -->
### 27 Dec 11:05 SGT · Assisted a3 submitted

Slurm 87438 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a3.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry monitor-9bb42b528abad26ef62f -->
### 27 Dec 11:07 SGT · Supervisor record

27 Dec 11:07 SGT outcomes {'combine': [0, 0, 0, 0, 0, 0], 'intent': [0, 0, 0, 0, 1, -1], 'relative': [0, 0, 0, 0, 0, 0], 'veto': [0, 0, 0, 0, 0, 0]}

<!-- entry summary-guardedC14 -->
### 27 Dec 11:07 SGT · guardedC14 results

Trials 8 | Stable lid 6 | Pickup permit 4 | Right close 1 | 1 cm 3 | Carry 1 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14/0-87403/summary.json) | 3329 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14/1-87404/summary.json) | 2963 | veto E2 F3 | 7.8 | 34.08 | — | — | — | — | — | — | lift without close, vetoes 1 |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14/2-87405/summary.json) | 3329 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14/3-87406/summary.json) | 2963 | intent E2 F3 | 8.06 | 27.9 | 28.16 | — | — | — | — | — | loss detected |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14/4-87407/summary.json) | 3329 | relative E2 F3 | 9.9 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14/5-87408/summary.json) | 2963 | relative E2 F3 | 9.36 | 20.74 | — | — | — | — | — | — | lift without close |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14/6-87409/summary.json) | 3329 | combine E2 F3 | 10.12 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC14/7-87402/summary.json) | 2963 | combine E2 F3 | 16.22 | — | — | — | — | — | — | — | — |

<!-- entry video-GalBot-guardedC14-3 -->
### 27 Dec 11:07 SGT · Camera evidence

[GalBot-guardedC14-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC14-3.mp4) · Autonomous preview

<!-- entry video-GalBot-release-a3-0 -->
### 27 Dec 11:09 SGT · Camera evidence

[GalBot-release-a3-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a3-0.mp4) · Assisted start

<!-- entry video-GalBot-release-a3-1 -->
### 27 Dec 11:09 SGT · Camera evidence

[GalBot-release-a3-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a3-1.mp4) · Assisted start

<!-- entry video-GalBot-release-a3-4 -->
### 27 Dec 11:09 SGT · Camera evidence

[GalBot-release-a3-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a3-4.mp4) · Assisted start

<!-- entry video-GalBot-release-a3-5 -->
### 27 Dec 11:09 SGT · Camera evidence

[GalBot-release-a3-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a3-5.mp4) · Assisted start

<!-- entry video-GalBot-release-a3-6 -->
### 27 Dec 11:09 SGT · Camera evidence

[GalBot-release-a3-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a3-6.mp4) · Assisted start

<!-- entry summary-a3 -->
### 27 Dec 11:10 SGT · Assisted a3 finished

8/8 plausible starts, 5 release commands on plausible starts, 0 stable box events after release, 0 early next permits. Excluded from autonomous totals. Keep placement unverified.

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a3-0-87497/summary.json) | demo68_then_learned_wrist | F1 fit | 9.62 | 14.26 | 16.72 | 17.84 | — | — | — | — | plausible start, no box point |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a3-1-87498/summary.json) | demo68_then_learned_wrist | F1 grasp | 9.62 | 14.26 | 16.72 | 17.84 | — | — | — | — | plausible start, no box point |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a3-2-87499/summary.json) | C10-7 | F1 fit | 9.58 | 15.4 | 19.12 | — | — | — | — | — | plausible start |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a3-3-87500/summary.json) | C10-7 | F1 grasp | 9.58 | 15.4 | 19.12 | — | — | — | — | — | plausible start |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a3-4-87501/summary.json) | demo68_then_learned_wrist | F3 fit | 9.62 | 14.26 | 16.72 | 17.84 | — | — | — | — | plausible start, no box point |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a3-5-87502/summary.json) | demo68_then_learned_wrist | F3 grasp | 9.62 | 14.26 | 16.72 | 17.84 | — | — | — | — | plausible start, no box point |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a3-6-87503/summary.json) | C10-7 | F3 fit | 9.58 | 15.4 | 19.12 | 24.80 | — | — | — | — | plausible start, no box point |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a3-7-87438/summary.json) | C10-7 | F3 grasp | 9.58 | 15.4 | 19.12 | — | — | — | — | — | plausible start |

<!-- entry job-87538 -->
### 27 Dec 11:10 SGT · guardedC15 submitted

Slurm 87538 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15) · 8 trial settings · combine, intent, relative, veto · Next grasp disabled

<a id="a3decision"></a>

### 27 Dec 11:10 SGT · Placement decision after A3

**Keep the marker correction experimental.** All eight assisted starts passed the lift and finger check. Five commanded release and zero earned the box event. Of the four runs beginning with the 68 prefix, all four released around the table beside the tray. Of the four beginning with C10 trial 7, one released and three stayed closed. In the three holds, the last release probabilities were 0.042, 0.028 and 0.080. The visual proxy did not put the part inside the rim. Lowering the threshold again would not fix that positioning error. The next placement change should measure the tray and part directly and check their relative alignment before opening the fingers. Keep the sponge locked during the current reset comparison.

**What continues.** C15 is a matched pickup comparison on starts 2447 and 2539. It uses the existing E2 carry controller with F3 local descent. A3 did not replace that controller. The eight A3 trials and the eight A2 trials reuse two recorded pickup histories. They cannot establish success from a fresh start. The full sequence, sponge lift, wiping, replacement and final closure remain unverified.

**Reporting change.** The Zellij decision logger checks completed records every 25 seconds. A repeat scan left the first 133 event keys unchanged. The running process subsequently picked up five A3 clips, the completed A3 table and the C15 submission. New records use immutable keys so repeated scans preserve earlier decisions. The project log is authoritative and its matching workspace copy is refreshed automatically. If the workspace copy diverges independently the logger preserves both and reports the conflict.

<a id="trainingresults"></a>

### 27 Dec 11:10 SGT · Training records behind the decisions

The tables below list each saved model on its development split. Values in millimeters are command prediction errors. Grasp and appearance figures are proxies computed from demonstration timing. They cannot establish simulator success.

| Finish fit | Seed | Wrist target | Future motion | Epoch | Release mm | Next grasp mm | Early view % |
|---|---|---|---|---|---|---|---|
| [0.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/models/0.json) | 171 | absolute | False | 20 | 32.41 | 27.77 | 3.89 |
| [1.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/models/1.json) | 172 | absolute | False | 16 | 30.81 | 27.98 | 5.07 |
| [2.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/models/2.json) | 171 | relative | False | 6 | 27.4 | 24.43 | 2.71 |
| [3.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/models/3.json) | 172 | relative | False | 4 | 27.49 | 24.38 | 3.89 |
| [4.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/models/4.json) | 171 | absolute | True | 20 | 31.86 | 29.0 | 4.51 |
| [5.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/models/5.json) | 172 | absolute | True | 14 | 31.93 | 28.99 | 4.72 |
| [6.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/models/6.json) | 171 | relative | True | 2 | 26.84 | 24.91 | 6.46 |
| [7.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/models/7.json) | 172 | relative | True | 4 | 27.53 | 24.36 | 4.17 |

| Wrist fit | Seed | Target | Grasp goal | Epoch | Near contact mm | Approach mm | Close recall % |
|---|---|---|---|---|---|---|---|
| [0.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/aim/0.json) | 611 | absolute | False | 14 | 23.32 | 31.63 | 82.99 |
| [1.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/aim/1.json) | 612 | absolute | False | 8 | 24.08 | 32.08 | 82.31 |
| [2.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/aim/2.json) | 611 | relative | False | 4 | 19.33 | 27.8 | 91.16 |
| [3.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/aim/3.json) | 612 | relative | False | 4 | 19.45 | 28.53 | 81.63 |
| [4.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/aim/4.json) | 611 | absolute | True | 14 | 24.44 | 32.87 | 80.95 |
| [5.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/aim/5.json) | 612 | absolute | True | 16 | 24.39 | 31.38 | 85.71 |
| [6.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/aim/6.json) | 611 | relative | True | 4 | 19.68 | 27.42 | 83.67 |
| [7.json](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/aim/7.json) | 612 | relative | True | 10 | 19.91 | 27.9 | 82.99 |

<a id="codeindex"></a>

### 27 Dec 11:10 SGT · Implementation and verification index

- Policy and interlocks · [landing_policy.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/landing_policy.py) · [guarded_pickup.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/guarded_pickup.py) · [settled_lid.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/settled_lid.py) · [carry_policy.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/carry_policy.py) · [pack_gate.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/pack_gate.py) · [finish_policy.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/finish_policy.py) · [aim_policy.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/aim_policy.py) · [additional_lid.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/additional_lid.py)
- Data preparation and fitting · [finish_data.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/finish_data.py) · [finish_pack.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/finish_pack.py) · [finish_model.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/finish_model.py) · [aim_data.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/aim_data.py) · [aim_model.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/aim_model.py) · [tray_target.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/tray_target.py)
- Separate diagnostics · [finish_diagnostic.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/finish_diagnostic.py) · [aim_check.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/aim_check.py) · [view_recall.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/view_recall.py) · [holdout_lid.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/holdout_lid.py)
- Scheduling and monitoring · [place_queue.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/place_queue.py) · [finish_submit.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/finish_submit.py) · [finish_progress.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/finish_progress.py) · [second_assist.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/second_assist.py) · [aim_submit.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/aim_submit.py) · [aim_campaign.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/aim_campaign.py) · [align_submit.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/align_submit.py) · [lid_followup.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/lid_followup.py) · [tray_status.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/tray_status.py) · [tray_clip.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/tray_clip.py) · [decision_log.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/decision_log.py)
- Evidence checks · [approach_confirm.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/approach_confirm.py) · [carry_report.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/carry_report.py) · [grip_validation.py](/tier1/htx_joseph_wong/cook/embodied_ai_2027/iteration/grip_validation.py)

A3 views are available in the [GalBot-tray.html](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-tray.html) report. The older assisted placements can be reviewed in [GalBot-release-a2-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-0.mp4) and [GalBot-release-a2-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a2-6.mp4). The autonomous C14 loss is visible in [GalBot-guardedC14-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC14-3.mp4).

<!-- entry summary-guardedC15 -->
### 27 Dec 11:14 SGT · guardedC15 results

Trials 8 | Stable lid 3 | Pickup permit 1 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15/0-87539/summary.json) | 2447 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15/1-87540/summary.json) | 2539 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15/2-87541/summary.json) | 2447 | intent E2 F3 | 12.24 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15/3-87542/summary.json) | 2539 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15/4-87548/summary.json) | 2447 | relative E2 F3 | 22.94 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15/5-87550/summary.json) | 2539 | relative E2 F3 | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15/6-87551/summary.json) | 2447 | combine E2 F3 | 10.26 | — | — | — | — | — | — | — | vetoes 13 |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC15/7-87538/summary.json) | 2539 | combine E2 F3 | — | — | — | — | — | — | — | — | — |

<!-- entry monitor-fadfc76153388e010e12 -->
### 27 Dec 11:14 SGT · Supervisor record

27 Dec 11:14 SGT outcomes {'combine': [0, 0, 0, 0, 0, 0], 'intent': [0, 0, 0, 0, 1, -1], 'relative': [0, 0, 0, 0, 0, 0], 'veto': [0, 0, 0, 0, 0, 0]}

<!-- entry job-87591 -->
### 27 Dec 11:14 SGT · guardedC16 submitted

Slurm 87591 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16) · 8 trial settings · combine, intent, relative, veto · Next grasp disabled

<!-- entry video-GalBot-guardedC16-0 -->
### 27 Dec 11:18 SGT · Camera evidence

[GalBot-guardedC16-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC16-0.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC16-5 -->
### 27 Dec 11:18 SGT · Camera evidence

[GalBot-guardedC16-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC16-5.mp4) · Autonomous preview

<!-- entry monitor-cbdd0dce6603c9853729 -->
### 27 Dec 11:19 SGT · Supervisor record

27 Dec 11:19 SGT outcomes {'combine': [0, 0, 0, 0, 0, 0], 'intent': [0, 0, 0, 0, 1, -1], 'relative': [0, 0, 0, 0, 1, -1], 'veto': [0, 0, 0, 1, 1, 0]}

<!-- entry summary-guardedC16 -->
### 27 Dec 11:19 SGT · guardedC16 results

Trials 8 | Stable lid 4 | Pickup permit 3 | Right close 2 | 1 cm 2 | Carry 2 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16/0-87592/summary.json) | 3989 | veto E2 F3 | 9.04 | 18.72 | 19.12 | — | — | — | — | — | vetoes 5 |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16/1-87593/summary.json) | 4093 | veto E2 F3 | 12.02 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16/2-87595/summary.json) | 3989 | intent E2 F3 | 9.8 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16/3-87597/summary.json) | 4093 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16/4-87599/summary.json) | 3989 | relative E2 F3 | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16/5-87602/summary.json) | 4093 | relative E2 F3 | 9.68 | 26.14 | 25.60 | — | — | — | — | — | vetoes 1, loss detected |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16/6-87603/summary.json) | 3989 | combine E2 F3 | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC16/7-87591/summary.json) | 4093 | combine E2 F3 | — | — | — | — | — | — | — | — | — |

<!-- entry job-87621 -->
### 27 Dec 11:23 SGT · guardedC17 submitted

Slurm 87621 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17) · 8 trial settings · intent, veto · Next grasp disabled

<!-- entry monitor-2e0df68aee213db48054 -->
### 27 Dec 11:27 SGT · Supervisor record

27 Dec 11:27 SGT outcomes {'combine': [0, 0, 0, 0, 0, 0], 'intent': [0, 0, 0, 0, 1, -1], 'relative': [0, 0, 0, 0, 1, -1], 'veto': [0, 0, 0, 1, 1, 0]}

<!-- entry summary-guardedC17 -->
### 27 Dec 11:27 SGT · guardedC17 results

Trials 8 | Stable lid 1 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17/0-87622/summary.json) | 3329 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17/1-87623/summary.json) | 2963 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17/2-87624/summary.json) | 4517 | veto E2 F3 | 13.66 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17/3-87625/summary.json) | 4561 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17/4-87626/summary.json) | 3329 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17/5-87627/summary.json) | 2963 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17/6-87628/summary.json) | 4517 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC17/7-87621/summary.json) | 4561 | intent E2 F3 | — | — | — | — | — | — | — | — | — |

<!-- entry job-87752 -->
### 27 Dec 11:31 SGT · guardedC18 submitted

Slurm 87752 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18) · 8 trial settings · intent, veto · Next grasp disabled

### 27 Dec 11:33 SGT · Hourly reports and shared GPU scheduling

**What changed in the tests.** C15–C17 added 24 autonomous previews with eight stable openings, two carry transitions and one detected loss. Neither issued a release. C16 trial 0 at seed 3989 is the clearest recent carry. The right hand lifted the inside part and moved toward the side table, then kept the fingers closed. See the [short C16 clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-C16-0-carry.mp4) at double speed. The box and sponge remain unverified.

**Why the queue waited.** C17 ended at 11:27 SGT. The old scheduler counted each pending array element as an independent GPU reservation and waited for eight free slots. Another project had four GPUs running and six elements waiting behind a four-task concurrency cap. The existing GalBot supervisor stayed active. The companion in `iteration/shared_slots.py` and `iteration/partial_launch.py` now checks the scheduler's actual throttle before submitting eligible C18–C25 trials. If it cannot verify the limit it counts the full reservation. It retains the original test order, matched seeds, safety checks and deadline. The held decoder and other project were left alone.

**Verification.** Reservation checks covered a four-task throttle, unknown limits, a partly completed array, a separate two-GPU job and a held job. Zellij started C18 as array 87752 at 11:31 SGT. Slurm showed four GalBot trials running and four waiting, alongside four running elsewhere. GPU assignment does not measure device utilization.

**Hourly reporting.** The earlier cloud validation attempt lacked HTX access. A local Zellij process now runs `iteration/hourly_status.py` via `pilot/hourly-status.sh`. It refreshes a [timestamped results table](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hourly.png), [Markdown table](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hourly.md), [machine-readable counts](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hourly.json) and [short autonomous clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hourly.mp4). The last-hour row uses summary publication times. The cumulative row starts at C14. The windows overlap and assisted diagnostics are excluded. Earlier footage is labelled if no better recent clip is available. Local snapshots are kept under `outputs/hourly`.

The chat scheduler confirmed an hourly report at half past the hour, starting 27 December at 12:30 SGT through the existing experiment window ending 28 December at 18:04 SGT. It is configured for the existing chat. If a scheduled run cannot read HTX, it should link to the local table and clip and flag the limitation. No video was uploaded externally. First delivery and remote access are still unverified.

<!-- entry monitor-1fc0bd8b75f5d5978d77 -->
### 27 Dec 11:39 SGT · Supervisor record

27 Dec 11:39 SGT outcomes {'combine': [0, 0, 0, 0, 0, 0], 'intent': [0, 0, 0, 0, 1, -1], 'relative': [0, 0, 0, 0, 1, -1], 'veto': [0, 0, 0, 1, 1, 0]}

<!-- entry summary-guardedC18 -->
### 27 Dec 11:39 SGT · guardedC18 results

Trials 8 | Stable lid 5 | Pickup permit 1 | Right close 1 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18/0-87753/summary.json) | 4621 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18/1-87754/summary.json) | 4679 | veto E2 F3 | 9.42 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18/2-87755/summary.json) | 4723 | veto E2 F3 | 9.3 | — | — | — | — | — | — | — | vetoes 6 |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18/3-87756/summary.json) | 4813 | veto E2 F3 | 8.06 | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18/4-87783/summary.json) | 4621 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18/5-87785/summary.json) | 4679 | intent E2 F3 | 8.34 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18/6-87786/summary.json) | 4723 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC18/7-87752/summary.json) | 4813 | intent E2 F3 | 8.84 | — | — | — | — | — | — | — | — |

<!-- entry job-87815 -->
### 27 Dec 11:39 SGT · guardedC19 submitted

Slurm 87815 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19) · 8 trial settings · intent, veto · Next grasp disabled

<!-- entry monitor-41c9070bc61956ac3b97 -->
### 27 Dec 11:48 SGT · Supervisor record

27 Dec 11:48 SGT outcomes {'combine': [0, 0, 0, 0, 0, 0], 'intent': [0, 0, 0, 0, 1, -1], 'relative': [0, 0, 0, 0, 1, -1], 'veto': [0, 0, 0, 1, 1, 0]}

<!-- entry summary-guardedC19 -->
### 27 Dec 11:48 SGT · guardedC19 results

Trials 8 | Stable lid 4 | Pickup permit 1 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19/0-87816/summary.json) | 4871 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19/1-87817/summary.json) | 4933 | veto E2 F3 | 8.82 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19/2-87818/summary.json) | 5003 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19/3-87820/summary.json) | 5011 | veto E2 F3 | 9.1 | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19/4-87842/summary.json) | 4871 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19/5-87845/summary.json) | 4933 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19/6-87851/summary.json) | 5003 | intent E2 F3 | 8.86 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC19/7-87815/summary.json) | 5011 | intent E2 F3 | 9.48 | — | — | — | — | — | — | — | — |

<!-- entry job-87861 -->
### 27 Dec 11:48 SGT · guardedC20 submitted

Slurm 87861 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20) · 8 trial settings · intent, veto · Next grasp disabled

### 27 Dec 11:52 SGT · Diagnose placement and prepare the A4 comparison

- C19 gave four stable lid openings in eight attempts and zero lifts. The existing comparisons from reset continue unchanged. The four slots available alongside the unrelated four-GPU reservation are shared, with Zellij and Slurm tracking both waves.
- Reviewing A3 showed that a centered wrist could still leave the part beyond the box or tilted against its rim. I replaced the sponge-only wrist regression for this diagnostic with an estimate of the part center from measured wrist orientation and a fitted offset. The sponge is a search cue for the rim. A single visual permit is insufficient for a subsequent grasp.
- In iteration/head_calibration.py and tray_geometry.py I used fixed robot mount transforms, public joint readings and head RGB to project a tabletop view. I widened the rim search from 18 to 29 pixels to tolerate the partially visible box. The detector now agrees across later frames of two assisted examples. It is unreliable without the green cue, so missing cues veto motion and release in this test.
- rim_examples.py and rim_fit.py use 819 training/development examples with clean weak phase labels. There are 442 detections passing the cue and confidence checks, including 20 development cases. A robust fit kept 415 training cases. The median 3D residual on those 20 development examples was 41 mm versus 52 mm with a fixed offset. This measures agreement with demonstration releases and a projected target, not true object pose or packing success. No reserved test data were used.
- A4 compares a wide versus central wrist workspace and two release heights, the fitted 0.828 m versus the training 90th percentile of 0.862 m. Both estimate the carried center from the grip angle and wrist pose at pickup, adjust base velocity using gains fitted to the last 110 demonstration ticks, keep the part up until aligned and retain finger, measured wrist, descent and stop checks. Visual alignment replaces integrated wheel displacement and the weak release probability for this experiment. A4 uses an engineered feedback controller and the F3 learned specialist. The initial commands are recorded. No result counts as an autonomous success.
- Preserve the official event as the only criterion for stable packing in the report. No score or scene pose enters the control loop. Disable the sponge grasp for A4. Evaluate the two initializations separately before considering a trial from reset.

<!-- entry job-87886 -->
### 27 Dec 11:52 SGT · Assisted a4 submitted

Slurm 87886 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a4.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

### 27 Dec 11:55 SGT · Occlusion test on recorded carries

- A4 passed a smoke check on images from both assisted starts. The first commands adjusted the arm and base and kept the fingers closed. Zellij submitted Slurm 87886 after 87861, eight tests capped at four concurrent GPUs.
- C16 trial 0 had a different problem. The carried part hid the sponge and the empty box moved outside the initial search range. In iteration/rim_anchor.py I aligned 350 training patches of the neighboring occupied tray using the table edge. Its location predicts the empty tray on the right. The occupied tray itself is never a grasp or release target.
- At a 0.46 match threshold, 17 of 20 development images agreed with the primary detector to a median of 3 mm and a maximum of 54 mm. This compares two estimates from the same camera. It does not measure true physical accuracy. For tracking only I also examined a 0.37 threshold and five consistent views, with conflicting cues rejected.
- The frozen video check in out/finish/logs/occupied-check.log found 78 consistent views in C10 trial 7 and 74 in C16 trial 0. The original detector alone gave zero eligible views on the latter. Both dropped trials also showed box detections, so the independent finger interlock stays mandatory. Next compare it under actual robot motion. Keep the recorded runs separate from reset trials.

<!-- entry monitor-3627884c70c4806bbb6d -->
### 27 Dec 11:56 SGT · Supervisor record

27 Dec 11:56 SGT outcomes {'combine': [0, 0, 0, 0, 0, 0], 'intent': [0, 0, 0, 0, 1, -1], 'relative': [0, 0, 0, 0, 1, -1], 'veto': [0, 0, 0, 1, 1, 0]}

<!-- entry summary-guardedC20 -->
### 27 Dec 11:56 SGT · guardedC20 results

Trials 8 | Stable lid 1 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20/0-87862/summary.json) | 5077 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20/1-87863/summary.json) | 5119 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20/2-87864/summary.json) | 5167 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20/3-87865/summary.json) | 5209 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20/4-87887/summary.json) | 5077 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20/5-87888/summary.json) | 5119 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20/6-87890/summary.json) | 5167 | intent E2 F3 | 9.84 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC20/7-87861/summary.json) | 5209 | intent E2 F3 | — | — | — | — | — | — | — | — | — |

### 27 Dec 11:57 SGT · Verify pickup admission independently

- The C14–C20 reset trials produced 24 stable opening events in 56 runs. Ten were followed by pickup permission, four by a close command and three by carry handoff. Two of those slipped. Zero stable placements.
- The frozen additional-view matcher, fitted earlier on C05–C08, identified six of the 14 missed openings on recorded frames without an early permit in this 56-trial check. I inspected the six views and could see the open lid and cavity. Eight still failed the similarity check. Keep the current timing and stability requirements, and check both versions in paired trials from reset. The offline check cannot predict the result of a different pickup action.
- [Frame-by-frame admission summary](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-lid-audit-C14-20.json) · [Camera views of 14 misses](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-missed-openings.jpg)
- Restarted only the tray report writer in Zellij after checking its process and working directory. New hybrid placement videos distinguish the recorded prefix and camera feedback. The experiment queue and simulator processes were untouched.

<!-- entry video-GalBot-release-a4-0 -->
### 27 Dec 11:59 SGT · Camera evidence

[GalBot-release-a4-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a4-0.mp4) · Assisted start

<!-- entry video-GalBot-release-a4-1 -->
### 27 Dec 11:59 SGT · Camera evidence

[GalBot-release-a4-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a4-1.mp4) · Assisted start

<!-- entry video-GalBot-release-a4-3 -->
### 27 Dec 11:59 SGT · Camera evidence

[GalBot-release-a4-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a4-3.mp4) · Assisted start

<!-- entry job-87911 -->
### 27 Dec 12:00 SGT · guardedC26 submitted

Slurm 87911 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26) · 8 trial settings · veto · Next grasp disabled

<!-- entry video-GalBot-release-a4-5 -->
### 27 Dec 12:01 SGT · Camera evidence

[GalBot-release-a4-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a4-5.mp4) · Assisted start

<!-- entry summary-a4 -->
### 27 Dec 12:02 SGT · Assisted a4 finished

8/8 plausible starts, 7 release commands on plausible starts, 4 stable box events after release, 0 early next permits. Excluded from autonomous totals. Review the video and compare from reset before promotion.

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a4-0-87894/summary.json) | demo68_then_learned_wrist | F3 wide-fit | 9.62 | 14.26 | 16.72 | 19.84 | 20.94 | — | — | — | plausible start |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a4-1-87895/summary.json) | demo68_then_learned_wrist | F3 center-fit | 9.62 | 14.26 | 16.72 | 19.44 | 20.62 | — | — | — | plausible start |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a4-2-87896/summary.json) | C10-7 | F3 wide-fit | 9.58 | 15.4 | 19.12 | — | — | — | — | — | plausible start |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a4-3-87897/summary.json) | C10-7 | F3 center-fit | 9.58 | 15.4 | 19.12 | 25.52 | — | — | — | — | plausible start, no box point |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a4-4-87902/summary.json) | demo68_then_learned_wrist | F3 wide-upper | 9.62 | 14.26 | 16.72 | 19.68 | 20.82 | — | — | — | plausible start |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a4-5-87903/summary.json) | demo68_then_learned_wrist | F3 center-upper | 9.62 | 14.26 | 16.72 | 19.44 | 20.7 | — | — | — | plausible start |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a4-6-87907/summary.json) | C10-7 | F3 wide-upper | 9.58 | 15.4 | 19.12 | 20.64 | — | — | — | — | plausible start, no box point |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a4-7-87886/summary.json) | C10-7 | F3 center-upper | 9.58 | 15.4 | 19.12 | 20.56 | — | — | — | — | plausible start, no box point |

<!-- entry video-GalBot-release-a4-4 -->
### 27 Dec 12:02 SGT · Camera evidence

[GalBot-release-a4-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a4-4.mp4) · Assisted start

<!-- entry video-GalBot-release-a4-6 -->
### 27 Dec 12:02 SGT · Camera evidence

[GalBot-release-a4-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a4-6.mp4) · Assisted start

<!-- entry video-GalBot-release-a4-7 -->
### 27 Dec 12:02 SGT · Camera evidence

[GalBot-release-a4-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a4-7.mp4) · Assisted start

### 27 Dec 12:06 SGT · First stable placements, remaining failure and next grasp

- The A4 simulator awarded stable packing to trials 0, 1, 4 and 5. All four share the same recorded pickup. None of the four runs from the C10 trial 7 pickup packed the part. The wrist camera shows the handle changing angle within the fingers during the latter lift. The part approaches edge-first. A higher release increased the number of releases but did not fix that grip. Keep the fitted lower height for transfer checks.
- [11-second assisted success](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a4-0.mp4) · [Tilted failure](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a4-3.mp4). Both use a recorded pickup before handoff to the visual controller. No autonomous success is implied.
- C26 was inserted ahead of C21 to check real transfer immediately. The existing C21–C25 comparisons keep their original settings. Job 87911 uses a new start 5923 and three earlier starts 3989, 3329 and 2963. Compare two ranges of base motion. The optional controller in carry_policy.py and rim_follow.py starts from a measured grasp and the tracker requires five consistent box observations. After a detected loss, halt the new placement path. Only release on supported observations. The legacy policies keep their original behavior. The sleeve of tests in C26 ends at placement.
- For the sponge handoff I ran both F1 and F3 on four successful placements using public head and wrist frames. Neither predicted immediate closure. View confidence varied on successful releases. A ridge predictor using approximate before/after labels separated demonstrations but assigned high scores to empty trays in simulator recordings. Reject it for the interlock. A separate sponge-position regression had 83 mm median error on 12 development examples versus 75 mm for the constant baseline, so do not use it for commands.
- seat_guard.py checks 16 consecutive views, open fingers, elapsed time, stable projected box center and a high-contrast dark handle near its center. It accepted all four correct A4 releases after their official score and none of 16 misses across A2–A4. Thresholds were informed by the same recordings, so these are calibration statistics. This remains an experimental guard. The extra four observations before permission and the learned close votes still apply.
- A5 tests F3 versus F1 after the same visual placement. Include the C16 trial 0 pickup with an occluded reference and the tilted pickup as well as two different placements after the flatter grasp. Test for the official sponge pickup event. Record a permission before the box point as a failure. Do not pass score events to the policy or enable this transition in reset trials on calibration evidence alone.

<!-- entry job-87924 -->
### 27 Dec 12:07 SGT · Assisted a5 submitted

Slurm 87924 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a5.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry video-GalBot-guardedC26-4 -->
### 27 Dec 12:10 SGT · Camera evidence

[GalBot-guardedC26-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC26-4.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C26-4 -->
### 27 Dec 12:10 SGT · Camera evidence

[GalBot-release-C26-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C26-4.mp4) · Autonomous preview

<!-- entry summary-guardedC26 -->
### 27 Dec 12:10 SGT · guardedC26 results

Trials 8 | Stable lid 6 | Pickup permit 4 | Right close 1 | 1 cm 2 | Carry 1 | Release 1 | Box point 0 | Sponge point 0 | Early permits 1

Review early admission before promoting this controller.

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26/0-87916/summary.json) | 3989 | veto E2 F3 extra views | 8.88 | 34.58 | — | — | — | — | — | — | lift without close |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26/1-87917/summary.json) | 3329 | veto E2 F3 extra views | 8.36 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26/2-87918/summary.json) | 2963 | veto E2 F3 extra views | 10.04 | — | — | — | — | — | — | — | vetoes 4 |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26/3-87919/summary.json) | 5923 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26/4-87921/summary.json) | 3989 | veto E2 F3 extra views | 8.96 | 17.0 | 17.28 | 23.44 | — | — | — | — | vetoes 3, no box point |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26/5-87922/summary.json) | 3329 | veto E2 F3 extra views | 10.02 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26/6-87923/summary.json) | 2963 | veto E2 F3 extra views | 10.36 | — | — | — | — | — | — | — | early permit |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC26/7-87911/summary.json) | 5923 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |

<!-- entry job-87935 -->
### 27 Dec 12:12 SGT · guardedC27 submitted

Slurm 87935 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27) · 8 trial settings · veto · Next grasp disabled

### 27 Dec 12:13 SGT · C26 release, interlock fix and C27 pickup comparison

- C26 trial 4 autonomously opened the chamber, lifted its part, carried it and commanded release at 23.44 s. It received no box point. The projected view suggests the disc touched the left rim. Both camera estimates agreed on the box location at release, but the offset to the part is less certain. [Autonomous 12-second release clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C26-4.mp4). The separate camera check gave zero permits on this additional failed release.
- C26 trial 6 allowed pickup at 9.84 s, before stable opening at 10.36 s. There was no right close. The original matching path, rather than the additional templates, enabled it while the estimated change was 0.077. Added a final four-sample motion limit below 0.065 to both paths in settled_lid.py and additional_lid.py. On 144 saved trials the stricter calculation reduced permissions from 37 to 29 and early permissions from one to zero. Five of seven earlier carry cases still qualified in recorded windows. This is a retrospective check. Recheck under live motion. New reset trials log the threshold.
- In C26 trial 0, the peak predicted contact confidence was 0.98 while the handle was beside the fingers. Do not relax the grip threshold. Train a bounded correction to move the wrist during approach using the original action, image goal, fused goal and predicted short motion. The left hand, gripper logic and base are unchanged. No correction while closing or closed. Fit on 802 demonstrations after an initial 180-demonstration check. On 49 development demonstrations, mean 3D error over the next four commands in the final 72 steps improved from 11.80 to 10.31 mm. In the final 20 steps it improved from 10.47 to 8.79 mm. No success inference from offline errors.
- Seven CPU tests passed, covering the lid gate, relock, alignment, loss and correction bounds. C27 is Slurm 87935 after A5, four paired scene starts including new start 6043. This isolates the correction under the revised interlock. It does not enable the sponge. The earlier C21–C25 batches resume after these targeted runs.
- A5 is Slurm 87924. The first offline harness used the 19-channel observation for a held action. The live controller passes the actual 20-channel command. Correcting the harness to use those commands verified F3 and F1 on A4 trial 1, with permission at 21.52 s after the box point at 20.62 s. The first 16 channels agreed within floating point tolerance.

<!-- entry video-GalBot-release-a5-0 -->
### 27 Dec 12:14 SGT · Camera evidence

[GalBot-release-a5-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-0.mp4) · Assisted start

<!-- entry video-GalBot-release-a5-1 -->
### 27 Dec 12:14 SGT · Camera evidence

[GalBot-release-a5-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-1.mp4) · Assisted start

<!-- entry video-GalBot-release-a5-3 -->
### 27 Dec 12:14 SGT · Camera evidence

[GalBot-release-a5-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-3.mp4) · Assisted start

<!-- entry video-GalBot-release-a5-2 -->
### 27 Dec 12:14 SGT · Camera evidence

[GalBot-release-a5-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-2.mp4) · Assisted start

<!-- entry video-GalBot-release-a5-4 -->
### 27 Dec 12:16 SGT · Camera evidence

[GalBot-release-a5-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-4.mp4) · Assisted start

<!-- entry video-GalBot-release-a5-5 -->
### 27 Dec 12:17 SGT · Camera evidence

[GalBot-release-a5-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-5.mp4) · Assisted start

<!-- entry summary-a5 -->
### 27 Dec 12:17 SGT · Assisted a5 finished

8/8 plausible starts, 8 release commands on plausible starts, 6 stable box events after release, 0 early next permits. Excluded from autonomous totals. Review the video and compare from reset before promotion.

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a5-0-87931/summary.json) | demo68_then_learned_wrist | F3 wide-fit | 9.62 | 14.26 | 16.72 | 19.84 | 20.94 | 21.92 | — | — | plausible start |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a5-1-87932/summary.json) | demo68_then_learned_wrist | F3 center-fit | 9.62 | 14.26 | 16.72 | 19.52 | 20.7 | 21.60 | — | — | plausible start |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a5-2-87933/summary.json) | C16-0 | F3 dual-center-fit | 9.04 | 18.72 | 21.68 | 25.28 | 26.38 | — | — | — | plausible start |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a5-3-87934/summary.json) | C10-7 | F3 center-upper | 9.58 | 15.4 | 19.12 | 20.56 | — | — | — | — | plausible start, no box point |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a5-4-87936/summary.json) | demo68_then_learned_wrist | F3 wide-fit | 9.62 | 14.26 | 16.72 | 19.84 | 20.96 | 21.92 | — | — | plausible start |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a5-5-87937/summary.json) | demo68_then_learned_wrist | F3 center-fit | 9.62 | 14.26 | 16.72 | 19.52 | 20.72 | 21.60 | — | — | plausible start |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a5-6-87938/summary.json) | C16-0 | F3 dual-center-fit | 9.04 | 18.72 | 21.68 | 25.20 | 26.28 | — | — | — | plausible start |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a5-7-87924/summary.json) | C10-7 | F3 center-upper | 9.58 | 15.4 | 19.12 | 20.56 | — | — | — | — | plausible start, no box point |

<!-- entry video-GalBot-release-a5-6 -->
### 27 Dec 12:17 SGT · Camera evidence

[GalBot-release-a5-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-6.mp4) · Assisted start

<!-- entry video-GalBot-release-a5-7 -->
### 27 Dec 12:17 SGT · Camera evidence

[GalBot-release-a5-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-7.mp4) · Assisted start

<!-- entry job-87944 -->
### 27 Dec 12:18 SGT · Assisted a6 submitted

Slurm 87944 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a6.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

### 27 Dec 12:20 SGT · A5 handoff results and A6 sponge controller

- Eight assisted tests from three recorded pickup histories reached six stable box events. The two C16 trial 0 runs scored at 26.38 and 26.28 s despite the sponge being occluded during placement. The two tilted pickups still missed. Four of the six stable placements enabled the sponge approach. Neither F3 nor F1 produced a subsequent grip command. Zero early next permits. [C16 assisted placement clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-2.mp4) · [Sponge approach](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a5-1.mp4).
- In the wrist view the sponge stayed well away from the pinch point. The arm moved while the base remained too far to the right. The earlier fit used images before the base had moved to the actual pickup location. Instead, sponge_examples.py extracts the image at the next sustained close. In 819 eligible demonstrations, sponge_contact.py found 274 usable camera views. It kept 248 training inliers and fitted the wrist-to-contact offset. Median contact residual on 18 visible development cases was 14 mm. This measures agreement with a projected target and does not establish a grasp.
- sponge_motion.py estimates a representative wrist orientation from aligned grips, the wrist-image bounds and a post-close displacement from training demonstrations. sponge_follow.py coordinates the mobile base, target orientation and hand using overhead color localization, measured joints and the wrist view. The motion stays locked behind a separate visual placement check. It requires repeated grip evidence and measured closure before lifting. These are engineered controls using fitted parameters. There is no fixed trajectory after handoff.
- Two of 48 development close frames initially met all grip conditions because the base was still trying to reach a preferred wrist position. I made it stop when the fingertips were already aligned and added a check for a stable sponge location. Now 28 of 48 sampled frames meet the per-frame criteria, with 34 detections. The repeated-frame check exercises the code path only. Both positive replay checks and the failed placement control passed. I also applied inference mode to the controller for standalone CPU checks.
- Zellij scheduled A6 as job 87944 after C27. Two post-release wrist orientations and two base motion ranges are paired with two different flat-grasp placements. All A6 trials use one shared initial pickup prefix. They cannot establish generalization. C27 is the separate from-reset comparison.
- Updated the hourly report to pick the latest trial by completion time, show early permission counts and give assisted runs a separate table. Reloaded only the reporting processes and checked that the new hourly Markdown file lists 6/8 A5 placements and 0 sponge pickups. The scheduled chat report is enabled at half past the hour. Delivery and the scheduler's access to the local videos remain unverified.

### 27 Dec 12:23 SGT · Transfer criteria and comparison clip

- A5 confirms that the second recorded pickup can be placed reliably in the two repeats tested. A5 trial 2 starts from the recorded commands of C16 trial 0, then the robot controls its own placement. C26 trial 4 starts from reset in the same seeded scene but has a different pickup. [12-second comparison synchronized at release](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-comparison.mp4). Inspection of the final video and ffprobe verified the labels, order and 300 frames at 25 fps.
- The first four C27 wrist corrections gave three stable openings, two pickup permissions and no grasp. One 1 cm event came without closing the fingers and is excluded from the pickup count. The second group uses the same four scene seeds with the correction off.
- Zellij started iteration/transfer_follow.py. It waits for C27 and A6 evidence. An early permission in either blocks C28. For the pickup correction, prefer stable placements, then releases, then retained carries, keeping the earlier policy on ties. For an experimental sponge trial from reset, require both paired assisted placements of the same variant to record stable packing before the permit, then a new close and a scored sponge lift. Even two successes on this prefix would establish only readiness for transfer testing.
- The next transfer comparison, if eligible, runs after the original C21 batch. Four starts (3989, 2963, 6197, 6269) compare two learned carry models under the same controller. The last two starts are new for this comparison. If no sponge variant qualifies, C28 tests packing only. The code checks Slurm reservations before scheduling. Selection tests covered missing, early, single and repeated sponge events. The monitor will save its choice in GalBot-transfer-decision.json when the two prerequisite batches finish.

### 27 Dec 12:26 SGT · C27 complete, A6 launched

- Both pickup groups had three stable openings out of four starts. The corrected group had two pickup permissions and the original had three. Neither closed on the inside part or made a carry. Both groups had one 1 cm rise with open fingers. Retain the original pickup policy on this tie. The offline wrist improvement did not translate to demonstrated pickup success.
- All eight runs used the new 0.065 terminal motion check. Zero early permissions occurred in this batch. The sample is too small to establish a guarantee. Compare subsequent trials individually against the stable-open event.
- Slurm started four A6 tasks at 12:26 SGT. Four more can follow as slots become free. Eight GPUs remain the account-wide concurrent limit, including four running independent work. No other job was stopped or altered.

<!-- entry summary-guardedC27 -->
### 27 Dec 12:26 SGT · guardedC27 results

Trials 8 | Stable lid 6 | Pickup permit 5 | Right close 0 | 1 cm 2 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27/0-87940/summary.json) | 3989 | veto E2 F3 extra views + pickup correction + dual-wide-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27/1-87941/summary.json) | 2963 | veto E2 F3 extra views + pickup correction + dual-wide-fit | 8.2 | 15.6 | — | — | — | — | — | — | lift without close, vetoes 26 |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27/2-87942/summary.json) | 3329 | veto E2 F3 extra views + pickup correction + dual-wide-fit | 7.84 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27/3-87943/summary.json) | 6043 | veto E2 F3 extra views + pickup correction + dual-wide-fit | 9.46 | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27/4-87960/summary.json) | 3989 | veto E2 F3 extra views + dual-wide-fit | 9.56 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27/5-87961/summary.json) | 2963 | veto E2 F3 extra views + dual-wide-fit | 9.04 | — | — | — | — | — | — | — | vetoes 5 |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27/6-87962/summary.json) | 3329 | veto E2 F3 extra views + dual-wide-fit | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC27/7-87935/summary.json) | 6043 | veto E2 F3 extra views + dual-wide-fit | 9.92 | 15.46 | — | — | — | — | — | — | lift without close |

<!-- entry video-GalBot-release-a6-2 -->
### 27 Dec 12:29 SGT · Camera evidence

[GalBot-release-a6-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a6-2.mp4) · Assisted start

<!-- entry video-GalBot-release-a6-0 -->
### 27 Dec 12:29 SGT · Camera evidence

[GalBot-release-a6-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a6-0.mp4) · Assisted start

<!-- entry video-GalBot-release-a6-1 -->
### 27 Dec 12:29 SGT · Camera evidence

[GalBot-release-a6-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a6-1.mp4) · Assisted start

<!-- entry video-GalBot-release-a6-3 -->
### 27 Dec 12:30 SGT · Camera evidence

[GalBot-release-a6-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a6-3.mp4) · Assisted start

<!-- entry video-GalBot-release-a6-4 -->
### 27 Dec 12:32 SGT · Camera evidence

[GalBot-release-a6-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a6-4.mp4) · Assisted start

<!-- entry video-GalBot-release-a6-5 -->
### 27 Dec 12:32 SGT · Camera evidence

[GalBot-release-a6-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a6-5.mp4) · Assisted start

<!-- entry video-GalBot-release-a6-6 -->
### 27 Dec 12:32 SGT · Camera evidence

[GalBot-release-a6-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a6-6.mp4) · Assisted start

<!-- entry summary-a6 -->
### 27 Dec 12:33 SGT · Assisted a6 finished

8/8 plausible starts, 8 release commands on plausible starts, 8 stable box events after release, 0 early next permits. Excluded from autonomous totals. Review the video and compare from reset before promotion.

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a6-0-87970/summary.json) | demo68_then_learned_wrist | F3 wide-fit / post F3 / aligned-central | 9.62 | 14.26 | 16.72 | 19.84 | 20.94 | 21.92 | 29.84 | 30.12 | plausible start |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a6-1-87971/summary.json) | demo68_then_learned_wrist | F3 center-fit / post F3 / aligned-central | 9.62 | 14.26 | 16.72 | 19.52 | 20.72 | 21.60 | — | — | plausible start |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a6-2-87972/summary.json) | demo68_then_learned_wrist | F3 wide-fit / post F3 / mean-central | 9.62 | 14.26 | 16.72 | 19.84 | 20.94 | 21.92 | — | 31.62 | plausible start |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a6-3-87973/summary.json) | demo68_then_learned_wrist | F3 center-fit / post F3 / mean-central | 9.62 | 14.26 | 16.72 | 19.52 | 20.7 | 21.60 | — | — | plausible start |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a6-4-87987/summary.json) | demo68_then_learned_wrist | F3 wide-fit / post F3 / aligned-wide | 9.62 | 14.26 | 16.72 | 19.84 | 20.94 | 21.92 | — | — | plausible start |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a6-5-88002/summary.json) | demo68_then_learned_wrist | F3 center-fit / post F3 / aligned-wide | 9.62 | 14.26 | 16.72 | 19.52 | 20.72 | 21.60 | — | — | plausible start |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a6-6-88003/summary.json) | demo68_then_learned_wrist | F3 wide-fit / post F3 / mean-wide | 9.62 | 14.26 | 16.72 | 19.84 | 20.94 | 21.92 | — | — | plausible start |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a6-7-87944/summary.json) | demo68_then_learned_wrist | F3 center-fit / post F3 / mean-wide | 9.62 | 14.26 | 16.72 | 19.52 | 20.76 | 21.60 | — | — | plausible start |

<!-- entry video-GalBot-release-a6-7 -->
### 27 Dec 12:33 SGT · Camera evidence

[GalBot-release-a6-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a6-7.mp4) · Assisted start

<!-- entry job-88008 -->
### 27 Dec 12:33 SGT · guardedC21 submitted

Slurm 88008 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21) · 8 trial settings · intent, veto · Next grasp disabled

<!-- entry job-88013 -->
### 27 Dec 12:33 SGT · guardedC28 submitted

Slurm 88013 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28) · 8 trial settings · veto · Next grasp disabled

<!-- entry nist-intact-review-1227 -->
### 27 Dec 12:37 SGT · NIST, INTACT and pickup practice

- Searched the original [Pranay Thangeda thread](https://www.nitter.gq/pthangeda_/status/2136898112086016357), his GitHub repositories, Junhan Sun's work and related training implementations. The NIST two-hour RTX 5090 claim is for a simulated YAM and Wuji hand. No verified release of that exact trainer was found. The [INTACT-Zero repository](https://github.com/Roboparty/INTACT-Zero) has demo media. [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) is available with benchmark weights. The [Foreloop implementation](https://github.com/Foreloop-Lab/INTACT-zero-reproduce) is independent. See [source map, direct file links and decisions](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-NIST-and-INTACT.md).
- The [InSpatio-R2S2R method](https://arxiv.org/html/2612.21930v1#S3.SS4) motivated a matched pilot with and without paired future-feature prediction. Used the existing wrist encoder, 16 demonstration frames, identical architecture, three matched seeds and the same training schedule. No change to live controllers. This was a new local head on frozen features, without a GR00T refit or unverified third-party checkpoints.
- CPU job 88015 stopped on a label assertion. Eight training episodes and one development episode have short close attempts before the first sustained grasp. Preserved these examples, retained the sustained-close reference for timing and measured false closures only against actual open labels. CPU job 88040 completed all six fits on 802 training and 49 development episodes. [Measurements](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-intent-probe.json) show 23.40 to 23.18 mm mean error and 33.33 to 33.00 of 49 timely first closes averaged over seeds. Paired episode bootstrap interval for the error change was −0.53 to +0.07 mm. Retain the current pickup controller. The effect is small and changes in timing are inconclusive.
- Inspected [UWLab's SGS code](https://github.com/UW-Lab/UWLab/blob/main/source/uwlab_tasks/uwlab_tasks/manager_based/manipulation/nist/mdp/events.py#L322-L339). Created [a diagnostic index](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-prefixes.json) from C14–20 and C26–27. Of 72 trials, 53 lacked permission and one admitted pickup early. Eighteen paths across seven distinct seeds pass the stable-opening and open-hand checks. Preserve one initial recording per seed without using later outcomes. These are action prefixes pending replay, not full reset snapshots. Require stable lid and correct target at the new handoff. Keep them outside all autonomous metrics and training sets. No adaptive success weighting before matched repeated outcomes exist.

<!-- entry a6-physical-review-1227 -->
### 27 Dec 12:37 SGT · A6 correction and transfer decision

- All eight A6 trials used the same recorded pickup through tick 836, then live visual control. All eight placed the part and admitted sponge approach after placement. One issued a close and two triggered event 4a. Neither held the sponge. The simulator awards 4a for 1 cm height gain from the lowest observed position. A6-2 never closed. A6-0 closed empty to 1.70 and left the sponge on the table. [A6-0 camera evidence](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-audit.mp4).
- The first status table counted raw points. The initial transfer log counted one ordered event as confirmed. Both were inadequate for assessing physical retention. The [corrected decision](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-transfer-decision.json) records zero hold candidates. Preserve the raw scores. Added iteration/sponge_audit.py and revised transfer screening, hourly and trial reports, and labels on newly rendered clips. A candidate now requires correctly ordered events and six observations of a loaded gripper while the hand is more than 35 mm above the closing height. This is a conservative proxy subject to camera review. The first audit run found a Python wildcard import shadowing the new check. Qualified the call, tested all eight records and four synthetic cases, and reloaded the two report processes in Zellij. Production scoring and control were unchanged.
- C27 produced zero carry handoffs for both variants. Retain the original pickup on the tie. C21 job 88008 and its dependent C28 job 88013 use at most four GalBot GPUs alongside the four other account jobs. C28 has no sponge stage and compares the two existing carry options. Keep extraction as the priority. No claim of an autonomous placement from A6.

<!-- entry monitor-60388b672336ab37abfd -->
### 27 Dec 12:41 SGT · Supervisor record

27 Dec 12:41 SGT Wrist comparison finished. Inspect release, sponge and failure videos.

<!-- entry monitor-7e3ed4ec63444000bb5f -->
### 27 Dec 12:41 SGT · Supervisor record

27 Dec 12:41 SGT outcomes {'combine': [0, 0, 0, 0, 0, 0], 'intent': [0, 0, 0, 0, 1, -1], 'relative': [0, 0, 0, 0, 1, -1], 'veto': [0, 0, 0, 1, 1, 0]}

<!-- entry summary-guardedC21 -->
### 27 Dec 12:41 SGT · guardedC21 results

Trials 8 | Stable lid 1 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21/0-88009/summary.json) | 5273 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21/1-88010/summary.json) | 5323 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21/2-88011/summary.json) | 5381 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21/3-88012/summary.json) | 5441 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21/4-88048/summary.json) | 5273 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21/5-88049/summary.json) | 5323 | intent E2 F3 | 25.5 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21/6-88050/summary.json) | 5381 | intent E2 F3 | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC21/7-88008/summary.json) | 5441 | intent E2 F3 | — | — | — | — | — | — | — | — | — |

<!-- entry monitor-d7893f1fcb6c05969f1e -->
### 27 Dec 12:41 SGT · Supervisor record

27 Dec 12:41 SGT paired comparison {'veto': [0, 0, 0, 0, 0, 0], 'intent': [0, 0, 0, 0, 0, 0]} veto

<!-- entry multiview-prep-1227 -->
### 27 Dec 12:40–12:49 SGT · Training and matched pickup replays

- The earlier frozen wrist probe could not determine whether learning three views and the motion model jointly helps. Implemented a local InSpatio/INTACT-inspired pickup policy with a shared convolutional encoder, two time steps of head and both wrist images, a 192-dimensional visual representation, a predicted change, and a shared action decoder. Direct supervision and paired future supervision have identical capacity, example order, timing, augmentation and two training seeds. The paired model also reconstructs commands from observed future change during training. Inference uses only live observations and prior commands. Neither model is a reproduction of INTACT-Zero or a replacement of the entire GR00T pipeline.
- Jobs 88051 and 88059 prepared 44,110 train and 2,695 development windows, with 802 and 49 disjoint episodes. Used action hashes, time alignment and episode boundary checks. CPU smoke job 88064 exercised both losses. Jobs 88068 and 88069 tested live and offline input parity, five grasp-scoring cases, prefix integrity and lid evidence in the seven archived scenes. Seed 6043 at tick 2060 failed the recheck. Replaced that prefix before policy comparisons with the other available recording for the same start at tick 568. All seven then passed. The current scene must still be checked after replay.
- Slurm assigned four GalBot GPUs and four others to a different workload. A sample of one simulated trial used 18,338 of 97,887 MiB. Used existing C28 GPU allocations for training steps on jobs 88070, 88071, 88072 and 88013. All four completed under the eight-GPU account limit. Array 88066 remains as a verification and fallback step, skipping fits with valid saved checkpoints. Used Zellij session ecm-reports.
- The two direct models averaged 11.72 mm on approach and 8.71 mm near contact over the first four frames. The paired models averaged 12.17 and 8.63 mm. Across 16 frames direct was better at 25.25 vs 26.53 mm. The paired method had 86.39% onset recall vs 84.01% and 0.40% false closes vs 0.71%. These are development window metrics. Keep both for physical comparison.
- Started four replays inside existing allocations. Array 88074 covers any missing tests in groups of three by scene after C28 and checkpoint validation. Each group uses one GPU with separate processes and ports. Require all three valid handoffs for matched counts. Admission uses the live lid gate and the same wrist veto. The first 1 cm rise alone cannot earn a hold. The offline proxy additionally requires ordered closure and eight raised, loaded readings with visual review. The first 21 checks use recorded approach actions only up to handoff and are excluded from all autonomous counts. [Live results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-multiview.md) · [Data](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-multiview.json).

<!-- entry multiview-seed-2963 -->
### 27 Dec 12:50 SGT · Multiview pickup

Assisted start 2963. Existing wrist had no close. Three cameras had no close. Future prediction had a hold candidate. [Head and wrist comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-2963.mp4)

<!-- entry summary-guardedC28 -->
### 27 Dec 12:50 SGT · guardedC28 results

Trials 8 | Stable lid 4 | Pickup permit 3 | Right close 0 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28/0-88060/summary.json) | 3989 | veto E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28/1-88061/summary.json) | 2963 | veto E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28/2-88062/summary.json) | 6197 | veto E2 F3 extra views + dual-center-fit | 10.02 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28/3-88063/summary.json) | 6269 | veto E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28/4-88070/summary.json) | 3989 | veto E0 F3 extra views + dual-center-fit | 9.94 | 16.64 | — | — | — | — | — | — | lift without close, vetoes 1 |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28/5-88071/summary.json) | 2963 | veto E0 F3 extra views + dual-center-fit | 8.56 | — | — | — | — | — | — | — | vetoes 15 |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28/6-88072/summary.json) | 6197 | veto E0 F3 extra views + dual-center-fit | 22.08 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC28/7-88013/summary.json) | 6269 | veto E0 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-seed-2447 -->
### 27 Dec 12:54 SGT · Multiview pickup

Assisted start 2447. Existing wrist had no close. Three cameras had a hold candidate. Future prediction had no close. [Head and wrist comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-2447.mp4)

<!-- entry multiview-review-1227 -->
### 27 Dec 12:56 SGT · Pickup evidence and transfer protocol

- Reviewed start 2963 in both camera streams and the measured gripper trace. The command prefix came from C14, trial 1. Stable lid at 7.80 s, handoff to the paired model at 9.12 s, right close at 10.64 s and part-height event at 11.28 s. The right fingers held at 1.589 through the final reading and the inside part remained visible in the raised gripper. Replaying the recorded observations through the carry admission function would have admitted carry at tick 580. No placement was attempted in that pickup diagnostic. [15 s clip with the control switch](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-live-pickup-2963.mp4) and [matched comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-2963.mp4).
- Identical recorded approach commands did not guarantee identical admission times. On 2963, the direct model's live camera gate admitted pickup 76 ticks later than the other two. On 2447 the direct model alone held the part. Keep both models in a from-reset comparison with the existing wrist model. One successful recorded start is insufficient to select a policy. The separate C28 comparison completed with four stable openings, no carry and no placement in eight attempts.
- The direct model on 3989 lifted the part, then lost it. The first eight loaded readings alone would have counted that lift. Preserved the original hold-candidate count and added a stricter held-at-end count with no release, no sustained loss and eight raised, loaded final readings. The live report exposes both. Linked the matched results from the hourly report and checked that hourly progress remains scheduled.
- The third simulator sharing a GPU took over two minutes to initialize in three groups while CPU worker threads competed. All three started without a forced restart. Capped new groups at two processes per allocated GPU and separated their startups. The enlarged transfer check, C29, tests all three policies from reset with live lid opening, the same E2 carry and camera-guided release on starts 2963, 2447, 6361 and 6427. The first two were chosen after the assisted results, the other two were reserved for new starts. Twelve trials in six pairs with a Zellij launcher that rechecks the account limit. No recorded prefix, live score, or seed enters the C29 controller. The sponge remains disabled.

<!-- entry multiview-seed-3989 -->
### 27 Dec 12:56 SGT · Multiview pickup

Assisted start 3989. Existing wrist had a hold through the end by sensor checks. Three cameras had a short hold only. Future prediction had a hold through the end by sensor checks. [Head and wrist comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-3989.mp4)

<!-- entry job-88091 -->
### 27 Dec 12:56 SGT · guardedC29 submitted

Slurm 88091 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29) · 12 trial settings · mv-direct, mv-paired, veto · Next grasp disabled

<!-- entry multiview-seed-4093 -->
### 27 Dec 12:57 SGT · Multiview pickup

Assisted start 4093. Existing wrist had a close without sustained lift. Three cameras had a hold through the end by sensor checks. Future prediction had a hold through the end by sensor checks. [Head and wrist comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-4093.mp4)

<!-- entry multiview-seed-4723 -->
### 27 Dec 12:57 SGT · Multiview pickup

Assisted start 4723. Existing wrist had no close. Three cameras had a close without sustained lift. Future prediction had a close without sustained lift. [Head and wrist comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-4723.mp4)

<!-- entry multiview-seed-4933 -->
### 27 Dec 13:00 SGT · Multiview pickup

Assisted start 4933. Existing wrist had no close. Three cameras had a hold through the end by sensor checks. Future prediction had a hold through the end by sensor checks. [Head and wrist comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-4933.mp4)

### 27 Dec 13:00 SGT · Distinguish recovery and autonomous transfer

On assisted start 4723, direct three-camera prediction lost its first contact, opened at tick 1092 and closed again at 1136. The simulator records the part-height event once. Checking the wrist view and the loaded gripper after the second close revealed a recovery that the first-lift counter missed. The matched report now separates unbroken holds from later reacquisitions and flags short lifts that end in a loss.

Started Slurm array 88091 from Zellij after the first two assisted starts each showed a real pickup by a different model. C29 runs all three pickup policies from reset on 2963, 2447, 6361 and 6427. Each run uses its own approach and lid opening, the same camera gate and the same carry and rim controller. The last two positions are new to this pickup comparison. Two simulations share each GalBot GPU and the supervisor increases concurrency as assisted tests finish within the shared budget. No placement credit without the simulator's stable box event after release. Sponge actions stay disabled during this comparison.

<!-- entry multiview-seed-6043 -->
### 27 Dec 13:03 SGT · Multiview pickup

Assisted start 6043. Existing wrist had no close. Three cameras had no close. Future prediction had no close. [Head and wrist comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-6043.mp4)

<!-- entry multiview-comparison -->
### 27 Dec 13:03 SGT · Multiview pickup

All 21 assisted checks finished. Of 7 fully matched positions, the wrist controller produced 1 hold candidates, direct prediction 4 and paired prediction 4. 0 early permissions across all trials. Original holds retained through the end were {'wrist': 1, 'direct': 3, 'paired': 4}. The separate regrasp check found {'wrist': 0, 'direct': 1, 'paired': 0}. No automatic promotion. [Matched outcomes](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-multiview.md)

<!-- entry multiview-shadow-28 -->
### 27 Dec 13:03 SGT · Multiview pickup

Tested additional still views from C14 through C20 on 28 completed C26–C29 runs offline. Excluded same-seed additions and stopped at the original transition. Added 3 permissions with 1 early decisions in total. Kept the running controller unchanged. [Offline table](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-lid-shadow.md)

<!-- entry multiview-gap -->
### 27 Dec 13:04 SGT · Multiview pickup

C29 trials 4, 5, 8 and 9 finished without closure. Two lid openings failed to settle and one settled without pickup permission. In trial 4 the paired pickup policy started at 17.04 s, then lost permission at 20.40 s with zero wheel commands during the reach and no wrist-camera veto. The right hand paused beside the part. The assisted run on the same scene held it. [Compare both handoffs](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-handoff-2963.mp4)

### 27 Dec 13:04 SGT · Hold the current interlock

The single early permission in the 28-run offline audit was present in the original C26 trial 6 at 9.84 s before the lid settled at 10.36 s. It predates the current terminal motion check. All three extra permissions came after stable opening on the same start, 3329. None helped the two missed C29 handoffs on 2963 and 2447. I left the active interlock in place. Evaluate wider views on unseen starting positions before considering an update.

<!-- entry job-88174 -->
### 27 Dec 13:05 SGT · guardedC22 submitted

Slurm 88174 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22) · 8 trial settings · veto · Next grasp disabled

<!-- entry multiview-6361 -->
### 27 Dec 13:06 SGT · Multiview pickup

C29 trial 6 on start 6361 reached stable placement from reset using the multiview future predictor, camera checks and the carry controller with rim feedback. Lid stable at 12.88 s, pickup allowed at 15.92 s, close at 19.12 s, part raised at 19.72 s, release at 24.88 s and stable box event at 26.00 s. The single right closure lasted to release. No sponge phase in this test. [Continuous video at 2x](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-autonomous-6361.mp4)

<!-- entry video-GalBot-guardedC29-6 -->
### 27 Dec 13:06 SGT · Camera evidence

[GalBot-guardedC29-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC29-6.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C29-2 -->
### 27 Dec 13:06 SGT · Camera evidence

[GalBot-release-C29-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C29-2.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C29-6 -->
### 27 Dec 13:06 SGT · Camera evidence

[GalBot-release-C29-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C29-6.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC29-2 -->
### 27 Dec 13:06 SGT · Camera evidence

[GalBot-guardedC29-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC29-2.mp4) · Autonomous preview

<!-- entry multiview-transfer -->
### 27 Dec 13:08 SGT · Multiview pickup

C29 from reset finished. Existing wrist had 3/4 stable openings, 0 early permissions, 1 carry starts, 1 releases and 0 confirmed placements. Three cameras had 1/4 stable openings, 0 early permissions, 0 carry starts, 0 releases and 0 confirmed placements. Future prediction had 4/4 stable openings, 0 early permissions, 1 carry starts, 1 releases and 1 confirmed placements. [Breakdown by start](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-transfer.md)

<!-- entry monitor-e094f88afdf78173c63c -->
### 27 Dec 13:07 SGT · Supervisor record

27 Dec 13:07 SGT · Check multiview/logs/repeat.log

<!-- entry summary-guardedC29 -->
### 27 Dec 13:07 SGT · guardedC29 results

Trials 12 | Stable lid 8 | Pickup permit 6 | Right close 4 | 1 cm 3 | Carry 2 | Release 2 | Box point 1 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/0-88100/summary.json) | 2963 | veto E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/1-88100/summary.json) | 2447 | veto E2 F3 extra views + dual-center-fit | 11.48 | 37.84 | — | — | — | — | — | — | vetoes 4 |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/2-88102/summary.json) | 6361 | veto E2 F3 extra views + dual-center-fit | 8.44 | 28.44 | 29.28 | 34.24 | — | — | — | — | vetoes 6, no box point |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/3-88103/summary.json) | 6427 | veto E2 F3 extra views + dual-center-fit | 9.44 | — | — | — | — | — | — | — | vetoes 13 |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/4-88093/summary.json) | 2963 | mv-paired E2 F3 extra views + dual-center-fit | 11.34 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/5-88094/summary.json) | 2447 | mv-paired E2 F3 extra views + dual-center-fit | 11.74 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/6-88102/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit | 12.88 | 19.72 | 20.00 | 24.88 | 26.0 | — | — | — | vetoes 9 |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/7-88103/summary.json) | 6427 | mv-paired E2 F3 extra views + dual-center-fit | 11.26 | — | — | — | — | — | — | — | vetoes 78 |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/8-88093/summary.json) | 2963 | mv-direct E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/9-88094/summary.json) | 2447 | mv-direct E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/10-88091/summary.json) | 6361 | mv-direct E2 F3 extra views + dual-center-fit | 8.94 | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC29/11-88091/summary.json) | 6427 | mv-direct E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-repeat-launched -->
### 27 Dec 13:08 SGT · Multiview pickup

After the verified C29 placement, submitted C30 job 88188 with up to 4 GalBot GPUs. Frozen weights and thresholds, two repeats of 6361 and six previously unused guarded scene seeds. Keep the two counts separate. This tests repeatability before adding sponge actions.

<!-- entry multiview-c29-review -->
### 27 Dec 13:08 SGT · Multiview pickup

The C29 video confirms the right hand took the inside part after the lid opened and released it in the adjacent packing box. The left wrist view does not establish a continuous grip on the left handle. One stable placement is insufficient to claim a reliable controller. Direct prediction had no pickup permissions in C29 so its pickup quality cannot be inferred from those four runs. The original lid comparison, job 88174, grew from one to four GPUs as C29 ended. Fixed an output path import before the repeat submission and verified the dependency in Slurm.

<!-- entry monitor-cf70073455abfbc6dbd3 -->
### 27 Dec 13:08 SGT · Supervisor record

27 Dec 13:08 SGT · Resolved the missing output path import in the repeat launcher. Verified job 88188 is queued behind 88174.

<!-- entry job-88188 -->
### 27 Dec 13:08 SGT · guardedC30 submitted

Slurm 88188 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30) · 8 trial settings · mv-paired · Next grasp disabled

<!-- entry multiview-left6361 -->
### 27 Dec 13:08 SGT · Multiview pickup

Frame review of 6361 at 3.4–9.4 seconds shows the left hand moving under the lid edge after the first lift. This is a scored placement, not evidence of a sustained left-handle grasp. Track handle contact separately in repeats.

<!-- entry summary-guardedC22 -->
### 27 Dec 13:15 SGT · guardedC22 results

Trials 8 | Stable lid 2 | Pickup permit 1 | Right close 0 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22/0-88175/summary.json) | 3329 | veto E2 F3 | 10.1 | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22/1-88177/summary.json) | 2963 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22/2-88186/summary.json) | 2539 | veto E2 F3 | 9.02 | 29.9 | — | — | — | — | — | — | lift without close, vetoes 1 |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22/3-88187/summary.json) | 2447 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22/4-88190/summary.json) | 3329 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22/5-88210/summary.json) | 2963 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22/6-88211/summary.json) | 2539 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC22/7-88174/summary.json) | 2447 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |

<!-- entry video-GalBot-guardedC30-6 -->
### 27 Dec 13:20 SGT · Camera evidence

[GalBot-guardedC30-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC30-6.mp4) · Autonomous preview

<!-- entry multiview-repeat-end -->
### 27 Dec 13:20 SGT · Multiview pickup

C30 completed. Stable placements on 0/2 repeats of 6361 and 0/6 new starts. Early permissions in 0/8. Review the hand contacts and placement before the next phase.

<!-- entry summary-guardedC30 -->
### 27 Dec 13:20 SGT · guardedC30 results

Trials 8 | Stable lid 3 | Pickup permit 3 | Right close 2 | 1 cm 1 | Carry 1 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30/0-88221/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit | 11.46 | — | — | — | — | — | — | — | vetoes 13 |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30/1-88222/summary.json) | 6547 | mv-paired E2 F3 extra views + dual-center-fit | 8.96 | — | — | — | — | — | — | — | vetoes 2 |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30/2-88223/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30/3-88188/summary.json) | 6689 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30/4-88221/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30/5-88222/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30/6-88223/summary.json) | 6841 | mv-paired E2 F3 extra views + dual-center-fit | 9.6 | 24.02 | 24.40 | — | — | — | — | — | vetoes 42, loss detected |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC30/7-88188/summary.json) | 6917 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry job-88248 -->
### 27 Dec 13:20 SGT · guardedC23 submitted

Slurm 88248 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23) · 8 trial settings · veto · Next grasp disabled

<!-- entry video-GalBot-release-C23-0 -->
### 27 Dec 13:24 SGT · Camera evidence

[GalBot-release-C23-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C23-0.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC23-0 -->
### 27 Dec 13:24 SGT · Camera evidence

[GalBot-guardedC23-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC23-0.mp4) · Autonomous preview

<!-- entry summary-guardedC23 -->
### 27 Dec 13:28 SGT · guardedC23 results

Trials 8 | Stable lid 3 | Pickup permit 3 | Right close 3 | 1 cm 2 | Carry 1 | Release 1 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23/0-88249/summary.json) | 3989 | veto E2 F3 | 8.84 | 13.88 | 14.08 | 18.96 | — | — | — | — | no box point |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23/1-88250/summary.json) | 4093 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23/2-88251/summary.json) | 4517 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23/3-88252/summary.json) | 4561 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23/4-88256/summary.json) | 3989 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23/5-88264/summary.json) | 4093 | veto E2 F3 extra views | 9.5 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23/6-88265/summary.json) | 4517 | veto E2 F3 extra views | 11.08 | 23.44 | — | — | — | — | — | — | vetoes 5 |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC23/7-88248/summary.json) | 4561 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |

<!-- entry job-88282 -->
### 27 Dec 13:28 SGT · guardedC24 submitted

Slurm 88282 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24) · 8 trial settings · veto · Next grasp disabled

<!-- entry summary-guardedC24 -->
### 27 Dec 13:35 SGT · guardedC24 results

Trials 8 | Stable lid 4 | Pickup permit 3 | Right close 1 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24/0-88283/summary.json) | 5461 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24/1-88284/summary.json) | 5501 | veto E2 F3 | 11.54 | 19.94 | — | — | — | — | — | — | lift without close |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24/2-88285/summary.json) | 5563 | veto E2 F3 | 20.32 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24/3-88286/summary.json) | 5623 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24/4-88299/summary.json) | 5461 | veto E2 F3 extra views | 10.6 | — | — | — | — | — | — | — | vetoes 41 |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24/5-88300/summary.json) | 5501 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24/6-88301/summary.json) | 5563 | veto E2 F3 extra views | 11.5 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC24/7-88282/summary.json) | 5623 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |

<!-- entry job-88317 -->
### 27 Dec 13:36 SGT · guardedC25 submitted

Slurm 88317 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25) · 8 trial settings · veto · Next grasp disabled

<!-- entry monitor-b846de411b6180f26032 -->
### 27 Dec 13:44 SGT · Supervisor record

27 Dec 13:44 SGT · Packing study finished. Review GalBot-tray.html and GalBot-lid-comparison.json.

<!-- entry summary-guardedC25 -->
### 27 Dec 13:44 SGT · guardedC25 results

Trials 8 | Stable lid 2 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25/0-88318/summary.json) | 5693 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25/1-88319/summary.json) | 5717 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25/2-88320/summary.json) | 5783 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25/3-88321/summary.json) | 5849 | veto E2 F3 | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25/4-88322/summary.json) | 5693 | veto E2 F3 extra views | 8.9 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25/5-88323/summary.json) | 5717 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25/6-88324/summary.json) | 5783 | veto E2 F3 extra views | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC25/7-88317/summary.json) | 5849 | veto E2 F3 extra views | 7.48 | — | — | — | — | — | — | — | — |

<!-- entry multiview-match31 -->
### 27 Dec 15:23 SGT · Multiview pickup

The initial supervisor ended its fixed comparison at 13:44. C30 produced 3 stable lids and 0 placements across 8 attempts. Job 88519 tests two learned openers on the same eight starting positions with the paired multiview pickup and identical safety interlocks. Left2 adds left-arm supervision. Fusion2 is the current approach. The held decoder job stays untouched.

<!-- entry multiview-match32 -->
### 27 Dec 15:23 SGT · Multiview pickup

Queued 88532 after C31 to check both policies on eight unseen starts. Each arm receives the same scene seeds. Historical C30 and C22–25 had 14 stable lid openings in 40 attempts and zero stable placements. Broader templates alone made little difference, so the next training comparison targets movement into contact.

<!-- entry job-88519 -->
### 27 Dec 15:23 SGT · guardedC31 submitted

Slurm 88519 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry job-88532 -->
### 27 Dec 15:23 SGT · guardedC32 submitted

Slurm 88532 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry multiview-motion-fit -->
### 27 Dec 15:25 SGT · Multiview pickup

Run eight fits inside the existing C31 allocations. Each arm of the comparison trains two seeds on the same 802 episodes with 49 disjoint development episodes. Motion history includes wrist displacement and prior handle features from 12 frames earlier. Compare previous-command error on or off and extra loss weight around contact on or off. Confirmed the live buffer matches the cached training features. No simulator score or future observations enter control.

<!-- entry multiview-match33 -->
### 27 Dec 15:28 SGT · Multiview pickup

C33 job 88541 holds the paired predictor fixed. Compare wrist tracking feedback with and without extra contact weighting on the same positions as C31. Train and live history checks passed for all four architectures. Previous-command feedback reduced mean individual-model development left-wrist error from 34.2 mm to 23.0 mm, pending simulated verification. Each Slurm task follows its own predecessor to avoid waiting for slower nodes.

<!-- entry multiview-match34 -->
### 27 Dec 15:28 SGT · Multiview pickup

C34 job 88542 holds the paired predictor fixed. Compare wrist tracking feedback with and without extra contact weighting on the same positions as C32. Train and live history checks passed for all four architectures. Previous-command feedback reduced mean individual-model development left-wrist error from 34.2 mm to 23.0 mm, pending simulated verification. Each Slurm task follows its own predecessor to avoid waiting for slower nodes.

<!-- entry job-88541 -->
### 27 Dec 15:28 SGT · guardedC33 submitted

Slurm 88541 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry job-88542 -->
### 27 Dec 15:28 SGT · guardedC34 submitted

Slurm 88542 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry video-GalBot-release-C31-2 -->
### 27 Dec 15:28 SGT · Camera evidence

[GalBot-release-C31-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C31-2.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC31-2 -->
### 27 Dec 15:28 SGT · Camera evidence

[GalBot-guardedC31-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC31-2.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC31-4 -->
### 27 Dec 15:28 SGT · Camera evidence

[GalBot-guardedC31-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC31-4.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C31-7 -->
### 27 Dec 15:31 SGT · Camera evidence

[GalBot-release-C31-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C31-7.mp4) · Autonomous preview

<!-- entry multiview-C31-7-6427 -->
### 27 Dec 15:31 SGT · Multiview pickup

C31-7-6427 reached stable placement from reset using the multiview future predictor, camera checks and the carry controller with rim feedback. Lid stable at 8.94 s, pickup allowed at 10.40 s, close at 24.40 s, part raised at 27.20 s, release at 34.16 s and stable box event at 35.26 s. The single right closure lasted to release. No sponge phase in this test. [Continuous video at 2x](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-autonomous-C31-7-6427.mp4)

<!-- entry video-GalBot-guardedC31-7 -->
### 27 Dec 15:31 SGT · Camera evidence

[GalBot-guardedC31-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC31-7.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C31-5 -->
### 27 Dec 15:32 SGT · Camera evidence

[GalBot-release-C31-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C31-5.mp4) · Autonomous preview

<!-- entry summary-guardedC31 -->
### 27 Dec 15:32 SGT · guardedC31 results

Trials 16 | Stable lid 7 | Pickup permit 6 | Right close 5 | 1 cm 5 | Carry 4 | Release 3 | Box point 2 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/0-88520/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit | 17.56 | — | — | — | — | — | — | — | vetoes 12 |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/1-88521/summary.json) | 6547 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/2-88522/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | 11.92 | 23.66 | 24.08 | 29.44 | — | — | — | — | vetoes 2, no box point |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/3-88523/summary.json) | 6689 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/4-88524/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit | 10.88 | 21.32 | 21.68 | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/5-88525/summary.json) | 6841 | mv-paired E2 F3 extra views + dual-center-fit | 10.86 | 14.32 | 14.72 | 19.76 | 20.86 | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/6-88526/summary.json) | 6917 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/7-88519/summary.json) | 6427 | mv-paired E2 F3 extra views + dual-center-fit | 8.94 | 27.2 | 27.36 | 34.16 | 35.26 | — | — | — | vetoes 101 |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/8-88520/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/9-88521/summary.json) | 6547 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/10-88522/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | 11.04 | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/11-88523/summary.json) | 6689 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/12-88524/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/13-88525/summary.json) | 6841 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/14-88526/summary.json) | 6917 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC31/15-88519/summary.json) | 6427 | mv-paired E2 F3 extra views + dual-center-fit | 12.46 | 25.5 | — | — | — | — | — | — | lift without close, vetoes 2 |

<!-- entry video-GalBot-guardedC31-5 -->
### 27 Dec 15:32 SGT · Camera evidence

[GalBot-guardedC31-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC31-5.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C32-9 -->
### 27 Dec 15:33 SGT · Camera evidence

[GalBot-release-C32-9.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C32-9.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC32-9 -->
### 27 Dec 15:33 SGT · Camera evidence

[GalBot-guardedC32-9.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC32-9.mp4) · Autonomous preview

<!-- entry multiview-a7 -->
### 27 Dec 15:34 SGT · Multiview pickup

Queued A7 job 88566 between C33 and C34 by matching Slurm indices. Reproduce the first four autonomous releases from 6361, 6427, 6841 and 7087, then compare camera alignment to an added bounded wrist correction after visual seating permission. Reject trajectories that fail to recreate the box point and exclude all eight from autonomous totals. The correction used 763 training trajectories. Median error on 48 held-out episodes over the last 48 steps went from 30.61 to 21.21 mm, but upper-tail error at the exact close increased, so hand back to the original controller near contact.

<!-- entry video-GalBot-release-C32-8 -->
### 27 Dec 15:34 SGT · Camera evidence

[GalBot-release-C32-8.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C32-8.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC32-8 -->
### 27 Dec 15:34 SGT · Camera evidence

[GalBot-guardedC32-8.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC32-8.mp4) · Autonomous preview

<!-- entry job-88566 -->
### 27 Dec 15:34 SGT · Assisted a7 submitted

Slurm 88566 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a7.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry multiview-C31-5-6841 -->
### 27 Dec 15:34 SGT · Multiview pickup

C31-5-6841 reached stable placement from reset using the multiview future predictor, camera checks and the carry controller with rim feedback. Lid stable at 10.86 s, pickup allowed at 12.00 s, close at 13.76 s, part raised at 14.32 s, release at 19.76 s and stable box event at 20.86 s. The single right closure lasted to release. No sponge phase in this test. [Continuous video at 2x](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-autonomous-C31-5-6841.mp4)

<!-- entry multiview-C32-9-7087 -->
### 27 Dec 15:34 SGT · Multiview pickup

C32-9-7087 reached stable placement from reset using the multiview future predictor, camera checks and the carry controller with rim feedback. Lid stable at 11.12 s, pickup allowed at 14.08 s, close at 15.92 s, part raised at 16.64 s, release at 21.52 s and stable box event at 22.66 s. The single right closure lasted to release. No sponge phase in this test. [Continuous video at 2x](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-autonomous-C32-9-7087.mp4)

<!-- entry multiview-limit -->
### 27 Dec 15:36 SGT · Multiview pickup

Four unrelated GPU tasks started at 15:35 SGT after GalBot had launched its eight tasks, briefly taking the shared account to twelve GPUs. Held the pending GalBot array entries and requeued the smallest set of unfinished C33 pairs required to restore the account target. The scheduler releases our own held entries as slots become available. Preserve partial logs separately from completed comparisons.

<!-- entry video-GalBot-guardedC32-6 -->
### 27 Dec 15:38 SGT · Camera evidence

[GalBot-guardedC32-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC32-6.mp4) · Autonomous preview

<!-- entry summary-guardedC32 -->
### 27 Dec 15:38 SGT · guardedC32 results

Trials 16 | Stable lid 8 | Pickup permit 7 | Right close 4 | 1 cm 3 | Carry 3 | Release 2 | Box point 1 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/0-88533/summary.json) | 7027 | mv-paired E2 F3 extra views + dual-center-fit | 13.26 | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/1-88534/summary.json) | 7087 | mv-paired E2 F3 extra views + dual-center-fit | 10.22 | — | — | — | — | — | — | — | vetoes 186 |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/2-88535/summary.json) | 7159 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/3-88536/summary.json) | 7229 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/4-88537/summary.json) | 7307 | mv-paired E2 F3 extra views + dual-center-fit | 10.5 | — | — | — | — | — | — | — | vetoes 49 |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/5-88538/summary.json) | 7411 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/6-88539/summary.json) | 7489 | mv-paired E2 F3 extra views + dual-center-fit | 9.22 | 13.4 | 14.00 | — | — | — | — | — | vetoes 1 |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/7-88532/summary.json) | 7529 | mv-paired E2 F3 extra views + dual-center-fit | 26.74 | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/8-88533/summary.json) | 7027 | mv-paired E2 F3 extra views + dual-center-fit | 10.64 | 18.12 | 18.32 | 23.76 | — | — | — | — | no box point |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/9-88534/summary.json) | 7087 | mv-paired E2 F3 extra views + dual-center-fit | 11.12 | 16.64 | 17.04 | 21.52 | 22.66 | — | — | — | vetoes 1 |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/10-88535/summary.json) | 7159 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/11-88536/summary.json) | 7229 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/12-88537/summary.json) | 7307 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/13-88538/summary.json) | 7411 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/14-88539/summary.json) | 7489 | mv-paired E2 F3 extra views + dual-center-fit | 33.94 | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC32/15-88532/summary.json) | 7529 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-adaptive-protocol -->
### 27 Dec 15:41 SGT · Multiview pickup

Freeze an eight-draw practice set from repeated C29–C32 starts. Six difficulty-weighted draws plus two uniform draws give [6619, 6763, 6763, 6917, 6619, 6619, 6619, 6361]. No challenge scores or seeds enter policy input. The practice set is excluded from independent results. Confirm the history variants on eight new starts each and then freeze the top two openers for 32 more matched, previously unused starts. Rank by stable placements, retained carries, releases and lid stability. Exclude any method with early permission. This is a sampling adaptation, not an RL reproduction. [Sampling data](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-curriculum.json)

<!-- entry multiview-physical-probes -->
### 27 Dec 15:42 SGT · Multiview pickup

Local state test completed using the simulator reset_to API after restoring the Tk library path in the standalone launcher. Six captures matched at the reset instant. After 16 commands, the old part drifted 24.38 mm during carry and 0.58 mm just before grasp. Nine short pre-grasp branches on 6361 raised the inside part through the final six samples. Exclude mid-carry snapshots and never count a replay as an autonomous result. [Evidence and methods](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-methods.md)

<!-- entry multiview-four-clips -->
### 27 Dec 15:43 SGT · Multiview pickup

[Four selected autonomous placements](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-four-placements.mp4) on one simulation clock, 2x speed. Verified the inside pickup and box point on starts 6361, 6841, 6427 and 7087. C31–32 together had 3 placements in 32 autonomous runs, with zero early permissions. The earlier 6361 example was C29. The four clips are selected successes across multiple controllers.

<!-- entry multiview-sponge-clip-0 -->
### 27 Dec 15:45 SGT · Multiview pickup

A7-0 used aligned-central after a recorded release on scene 6361. The sensor check gave hold candidate. [Head and wrist clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-a7-0.mp4)

<!-- entry video-GalBot-release-a7-0 -->
### 27 Dec 15:45 SGT · Camera evidence

[GalBot-release-a7-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a7-0.mp4) · Assisted start

<!-- entry multiview-reset-sponge-88626 -->
### 27 Dec 15:47 SGT · Multiview pickup

A7-0 on 6361 used recorded actions through release, then live visual control. Stable box at 26.00 s, permission 26.96 s, sponge close 28.88 s and simulator lift 29.20 s. Video confirms the sponge between the fingers as the wrist rose about 37 cm. This is an assisted hold only. Keep the existing aligned-central controller. Job 88626 C42 reruns the four successful configurations twice from reset with all visual and timing checks active. No replay. Report the eight repeat attempts separately and review the wrist video for any candidate. No wiping claim. [Clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-a7-0.mp4)

<!-- entry job-88626 -->
### 27 Dec 15:47 SGT · guardedC42 submitted

Slurm 88626 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42) · 8 trial settings · mv-paired · Next grasp enabled

<!-- entry video-GalBot-release-a7-4 -->
### 27 Dec 15:48 SGT · Camera evidence

[GalBot-release-a7-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a7-4.mp4) · Assisted start

<!-- entry multiview-sponge-clip-4 -->
### 27 Dec 15:48 SGT · Multiview pickup

A7-4 used wrist-servo after a recorded release on scene 6361. The sensor check gave hold candidate. [Head and wrist clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-a7-4.mp4)

<!-- entry video-GalBot-release-a7-2 -->
### 27 Dec 15:48 SGT · Camera evidence

[GalBot-release-a7-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a7-2.mp4) · Assisted start

<!-- entry video-GalBot-release-a7-1 -->
### 27 Dec 15:50 SGT · Camera evidence

[GalBot-release-a7-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a7-1.mp4) · Assisted start

<!-- entry multiview-seat-rotation-88640 -->
### 27 Dec 15:51 SGT · Multiview pickup

6841 A7-2 had a stable part at 20.86 s and zero valid tray crops. The sponge was about 36 by 25 pixels. The locator required width below 34. In assisted A8 alone, check the same dimensions in both orientations when the first pass misses. Preserve every placement and grip test. Offline visual evidence passed at 21.84 s, with no early positives across 24 replays, including 16 without a stable box. These are diagnostic replays. Launch two assisted repeats with and without wrist correction on 6841 in job 88640. [Audit](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-seat-rotation.json)

<!-- entry multiview-servo-after-release-6361 -->
### 27 Dec 15:51 SGT · Multiview pickup

Wrist correction made 27 updates on 6361. A7-4 lifted the sponge at 32.98 s and held it through the final wrist view. A7-0 without this correction lifted it at 29.20 s. Keep the faster original for the current from-reset comparison. Both used the same recorded release. A7-1 on 6427 had permission but no subsequent grip, which is a separate failure. [Second clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-a7-4.mp4)

<!-- entry multiview-display-update-c42 -->
### 27 Dec 15:51 SGT · Multiview pickup

The live dashboard stopped refreshing when it first read a sponge lift with a Python environment missing NumPy. Switched the dashboard to the training environment. Added a separate C42 table for autonomous sponge attempts and verified that the independent scheduler and dashboard run in Zellij. Existing simulations continued.

<!-- entry job-88640 -->
### 27 Dec 15:51 SGT · Assisted a8 submitted

Slurm 88640 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a8.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry multiview-separate-early-holds -->
### 27 Dec 15:52 SGT · Multiview pickup

Verified the scheduler with a simulated early permission. If an early signal occurs in C42 or A8, leave its pending replicas on hold, flag it for review and keep independent placement tests moving. A running trial still counts against the budget. Added release clips to the live table.

<!-- entry multiview-release-6427 -->
### 27 Dec 15:53 SGT · Multiview pickup

Compared two runs from reset at 6427 aligned on the right gripper release. C31-7 reached the stable box event. C42-1 lifted and released but the disc appears tilted across the rim. The sponge gate stayed closed. Test part alignment relative to the tray, including tilt at release, before changing sponge behavior. [Simultaneous replay of both runs](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-compare-6427.mp4)

<!-- entry video-GalBot-guardedC42-1 -->
### 27 Dec 15:53 SGT · Camera evidence

[GalBot-guardedC42-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC42-1.mp4) · Autonomous preview

<!-- entry video-GalBot-release-compare-6427 -->
### 27 Dec 15:53 SGT · Camera evidence

[GalBot-release-compare-6427.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-compare-6427.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C42-1 -->
### 27 Dec 15:53 SGT · Camera evidence

[GalBot-release-C42-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C42-1.mp4) · Autonomous preview

<!-- entry multiview-audit-release-6427 -->
### 27 Dec 15:54 SGT · Multiview pickup

C42-0 opened but did not lift the part. C42-1 carried and released it, with no stable box event. The estimated horizontal error at 6427 was 47.4 mm on the success and 32.7 mm on the miss. Inspected eight releases and 422 train and 20 development wrist orientations with a visible rim. Do not tune a simple tighter horizontal threshold on this evidence. [Measurements](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-audit.json)

<!-- entry video-GalBot-release-a7-5 -->
### 27 Dec 15:55 SGT · Camera evidence

[GalBot-release-a7-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a7-5.mp4) · Assisted start

<!-- entry multiview-sponge-axis-88652 -->
### 27 Dec 15:57 SGT · Multiview pickup

A7-5 on 6427 gave a sponge event at 48.40 s with no gripper close. Reject. In a replay of the recorded video the rectangle angle changed by up to 92.86 degrees in one update and exceeded 35 degrees 31 times. Use a median relative to the previous axis modulo 180 degrees. Limit each change to 0.10 rad and keep the original wrist angle range. Job 88652 compares this change against A7 and A8 on matched recorded releases. All grasp and seat conditions stay active. A smooth angle alone cannot validate a grasp. [Video-only comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-axis-check.json)

<!-- entry job-88652 -->
### 27 Dec 15:57 SGT · Assisted a9 submitted

Slurm 88652 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a9.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry multiview-rotation-live-6841 -->
### 27 Dec 15:57 SGT · Multiview pickup

A8 on 6841 restored live permission in both assisted trials at 21.84 s after the part was stable at 20.86 s. The original controller closed empty. The wrist correction never closed. Both missed the sponge. Keep the rotation-aware tray check under evaluation and separate the remaining grasp alignment error.

<!-- entry video-GalBot-release-a8-0 -->
### 27 Dec 15:57 SGT · Camera evidence

[GalBot-release-a8-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a8-0.mp4) · Assisted start

<!-- entry video-GalBot-release-a8-1 -->
### 27 Dec 15:58 SGT · Camera evidence

[GalBot-release-a8-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a8-1.mp4) · Assisted start

<!-- entry video-GalBot-release-a7-6 -->
### 27 Dec 15:59 SGT · Camera evidence

[GalBot-release-a7-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a7-6.mp4) · Assisted start

<!-- entry video-GalBot-release-a9-1 -->
### 27 Dec 16:02 SGT · Camera evidence

[GalBot-release-a9-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a9-1.mp4) · Assisted start

<!-- entry video-GalBot-release-a9-0 -->
### 27 Dec 16:02 SGT · Camera evidence

[GalBot-release-a9-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a9-0.mp4) · Assisted start

<!-- entry video-GalBot-release-a7-3 -->
### 27 Dec 16:04 SGT · Camera evidence

[GalBot-release-a7-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a7-3.mp4) · Assisted start

<!-- entry summary-guardedC33 -->
### 27 Dec 16:07 SGT · guardedC33 results

Trials 16 | Stable lid 7 | Pickup permit 4 | Right close 2 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/0-88543/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit | 25.28 | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/1-88544-restart1/summary.json) | 6547 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/2-88545-restart1/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/3-88546-restart1/summary.json) | 6689 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/4-88547-restart1/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/5-88548/summary.json) | 6841 | mv-paired E2 F3 extra views + dual-center-fit | 15.26 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/6-88549/summary.json) | 6917 | mv-paired E2 F3 extra views + dual-center-fit | 15.56 | 45.04 | — | — | — | — | — | — | vetoes 163 |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/7-88541/summary.json) | 6427 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/8-88543/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit | 9.9 | — | — | — | — | — | — | — | vetoes 1 |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/9-88544-restart1/summary.json) | 6547 | mv-paired E2 F3 extra views + dual-center-fit | 13.2 | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/10-88545-restart1/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/11-88546-restart1/summary.json) | 6689 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/12-88547-restart1/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit | 31.64 | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/13-88548/summary.json) | 6841 | mv-paired E2 F3 extra views + dual-center-fit | 10.98 | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/14-88549/summary.json) | 6917 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC33/15-88541/summary.json) | 6427 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry video-GalBot-release-C42-4 -->
### 27 Dec 16:09 SGT · Camera evidence

[GalBot-release-C42-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C42-4.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC42-4 -->
### 27 Dec 16:10 SGT · Camera evidence

[GalBot-guardedC42-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC42-4.mp4) · Autonomous preview

<!-- entry summary-a7 -->
### 27 Dec 16:11 SGT · Assisted a7 finished

8/8 plausible starts, 8 release commands on plausible starts, 8 stable box events after release, 0 early next permits. Excluded from autonomous totals. Review the video and compare from reset before promotion.

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a7-0-88567/summary.json) | guardedC29-6 | F3  / post F3 / aligned-central | 12.88 | 19.72 | 24.96 | 24.88 | 26.0 | 26.96 | 28.88 | 29.2 | plausible start |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a7-1-88568/summary.json) | guardedC31-7 | F3  / post F3 / aligned-central | 8.94 | 27.2 | 34.24 | 34.16 | 35.26 | 36.24 | — | — | plausible start |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a7-2-88569/summary.json) | guardedC31-5 | F3  / post F3 / aligned-central | 10.86 | 14.32 | 19.84 | 19.76 | 20.86 | — | — | — | plausible start |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a7-3-88570/summary.json) | guardedC32-9 | F3  / post F3 / aligned-central | 11.12 | 16.64 | 21.60 | 21.52 | 22.66 | — | — | — | plausible start |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a7-4-88571/summary.json) | guardedC29-6 | F3  / post F3 / wrist-servo | 12.88 | 19.72 | 24.96 | 24.88 | 26.0 | 26.96 | 32.64 | 32.98 | plausible start |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a7-5-88572/summary.json) | guardedC31-7 | F3  / post F3 / wrist-servo | 8.94 | 27.2 | 34.24 | 34.16 | 35.26 | 36.24 | — | 48.4 | plausible start |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a7-6-88573/summary.json) | guardedC31-5 | F3  / post F3 / wrist-servo | 10.86 | 14.32 | 19.84 | 19.76 | 20.86 | — | — | — | plausible start |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/assisted/a7-7-88566/summary.json) | guardedC32-9 | F3  / post F3 / wrist-servo | 11.12 | 16.64 | 21.60 | 21.52 | 22.66 | 26.00 | 38.48 | — | plausible start |

<!-- entry video-GalBot-release-a7-7 -->
### 27 Dec 16:11 SGT · Camera evidence

[GalBot-release-a7-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a7-7.mp4) · Assisted start

<!-- entry video-GalBot-release-a9-2 -->
### 27 Dec 16:13 SGT · Camera evidence

[GalBot-release-a9-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a9-2.mp4) · Assisted start

<!-- entry video-GalBot-guardedC42-6 -->
### 27 Dec 16:14 SGT · Camera evidence

[GalBot-guardedC42-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC42-6.mp4) · Autonomous preview

<!-- entry video-GalBot-release-a9-3 -->
### 27 Dec 16:15 SGT · Camera evidence

[GalBot-release-a9-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a9-3.mp4) · Assisted start

<!-- entry summary-guardedC42 -->
### 27 Dec 16:15 SGT · guardedC42 results

Trials 8 | Stable lid 5 | Pickup permit 4 | Right close 3 | 1 cm 3 | Carry 3 | Release 2 | Box point 1 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42/0-88627/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 8.68 | — | — | — | — | — | — | — | vetoes 5 |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42/1-88628/summary.json) | 6427 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 8.86 | 17.74 | 18.08 | 28.72 | — | — | — | — | vetoes 3, no box point |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42/2-88657/summary.json) | 6841 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42/3-88659/summary.json) | 7087 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42/4-88660/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 12.08 | 41.28 | 41.68 | 50.08 | 51.22 | — | — | — | vetoes 65 |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42/5-88661/summary.json) | 6427 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42/6-88681/summary.json) | 6841 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 10.66 | 14.28 | 15.04 | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC42/7-88626/summary.json) | 7087 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 14.3 | — | — | — | — | — | — | — | — |

<!-- entry video-GalBot-release-C34-15 -->
### 27 Dec 16:26 SGT · Camera evidence

[GalBot-release-C34-15.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C34-15.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC34-15 -->
### 27 Dec 16:26 SGT · Camera evidence

[GalBot-guardedC34-15.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC34-15.mp4) · Autonomous preview

<!-- entry multiview-adaptive-guardedC35 -->
### 27 Dec 16:27 SGT · Multiview pickup

guardedC35 job 88720. Practice only. Test whether removing previous-command error avoids feedback drift. Compare History and History + contact with identical paired pickup, settling checks and packing feedback. Starts [6619, 6763, 6763, 6917, 6619, 6619, 6619, 6361].

<!-- entry summary-guardedC34 -->
### 27 Dec 16:26 SGT · guardedC34 results

Trials 16 | Stable lid 8 | Pickup permit 4 | Right close 2 | 1 cm 3 | Carry 1 | Release 1 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/0-88550/summary.json) | 7027 | mv-paired E2 F3 extra views + dual-center-fit | 16.64 | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/1-88551/summary.json) | 7087 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/2-88552/summary.json) | 7159 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/3-88553/summary.json) | 7229 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/4-88554/summary.json) | 7307 | mv-paired E2 F3 extra views + dual-center-fit | 16.62 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/5-88555/summary.json) | 7411 | mv-paired E2 F3 extra views + dual-center-fit | 12.46 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/6-88556/summary.json) | 7489 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/7-88542/summary.json) | 7529 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/8-88550/summary.json) | 7027 | mv-paired E2 F3 extra views + dual-center-fit | 9.66 | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/9-88551/summary.json) | 7087 | mv-paired E2 F3 extra views + dual-center-fit | 9.26 | 17.1 | — | — | — | — | — | — | vetoes 6 |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/10-88552/summary.json) | 7159 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/11-88553/summary.json) | 7229 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/12-88554/summary.json) | 7307 | mv-paired E2 F3 extra views + dual-center-fit | 10.94 | 19.38 | — | — | — | — | — | — | lift without close, vetoes 266 |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/13-88555/summary.json) | 7411 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/14-88556/summary.json) | 7489 | mv-paired E2 F3 extra views + dual-center-fit | 14.18 | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC34/15-88542/summary.json) | 7529 | mv-paired E2 F3 extra views + dual-center-fit | 10.34 | 14.7 | 15.20 | 20.56 | — | — | — | — | no box point |

<!-- entry job-88720 -->
### 27 Dec 16:27 SGT · guardedC35 submitted

Slurm 88720 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry video-GalBot-release-C35-5 -->
### 27 Dec 16:37 SGT · Camera evidence

[GalBot-release-C35-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C35-5.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC35-5 -->
### 27 Dec 16:37 SGT · Camera evidence

[GalBot-guardedC35-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC35-5.mp4) · Autonomous preview

<!-- entry summary-guardedC35 -->
### 27 Dec 16:38 SGT · guardedC35 results

Trials 16 | Stable lid 7 | Pickup permit 5 | Right close 2 | 1 cm 1 | Carry 1 | Release 1 | Box point 1 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/0-88721/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | 26.54 | — | — | — | — | — | — | — | vetoes 14 |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/1-88722/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/2-88723/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit | 16.84 | — | — | — | — | — | — | — | vetoes 12 |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/3-88724/summary.json) | 6917 | mv-paired E2 F3 extra views + dual-center-fit | 12.8 | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/4-88736/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/5-88737/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | 13.7 | 35.14 | 35.44 | 42.56 | 43.76 | — | — | — | vetoes 8 |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/6-88738/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | 18.86 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/7-88720/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/8-88721/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/9-88722/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/10-88723/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/11-88724/summary.json) | 6917 | mv-paired E2 F3 extra views + dual-center-fit | 7.68 | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/12-88736/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/13-88737/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/14-88738/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC35/15-88720/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit | 8.38 | — | — | — | — | — | — | — | — |

<!-- entry multiview-guardedC35-motion0 -->
### 27 Dec 16:38 SGT · Multiview pickup

guardedC35, History. Stable lids 5/8, carry starts 1, detected slips 0, releases 1, verified placements 1, early permissions 0.

<!-- entry multiview-guardedC35-motion2 -->
### 27 Dec 16:38 SGT · Multiview pickup

guardedC35, History + contact. Stable lids 2/8, carry starts 0, detected slips 0, releases 0, verified placements 0, early permissions 0.

<!-- entry multiview-adaptive-guardedC36 -->
### 27 Dec 16:38 SGT · Multiview pickup

guardedC36 job 88793. Independent starts for both motion models without previous-command error. Compare History and History + contact with identical paired pickup, settling checks and packing feedback. Starts [9900, 9935, 7961, 7600, 7896, 9838, 9416, 8777].

<!-- entry job-88793 -->
### 27 Dec 16:38 SGT · guardedC36 submitted

Slurm 88793 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry video-GalBot-guardedC36-9 -->
### 27 Dec 16:43 SGT · Camera evidence

[GalBot-guardedC36-9.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC36-9.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC36-14 -->
### 27 Dec 16:49 SGT · Camera evidence

[GalBot-guardedC36-14.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC36-14.mp4) · Autonomous preview

<!-- entry multiview-guardedC36-motion0 -->
### 27 Dec 16:49 SGT · Multiview pickup

guardedC36, History. Stable lids 4/8, carry starts 0, detected slips 0, releases 0, verified placements 0, early permissions 0.

<!-- entry multiview-guardedC36-motion2 -->
### 27 Dec 16:49 SGT · Multiview pickup

guardedC36, History + contact. Stable lids 6/8, carry starts 2, detected slips 0, releases 1, verified placements 0, early permissions 0.

<!-- entry multiview-adaptive-guardedC37 -->
### 27 Dec 16:49 SGT · Multiview pickup

guardedC37 job 88856. Second independent group to give every opener 16 comparison trials. Compare History and History + contact with identical paired pickup, settling checks and packing feedback. Starts [9829, 8146, 8334, 8663, 9503, 8873, 9867, 7944].

<!-- entry video-GalBot-release-C36-14 -->
### 27 Dec 16:49 SGT · Camera evidence

[GalBot-release-C36-14.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C36-14.mp4) · Autonomous preview

<!-- entry summary-guardedC36 -->
### 27 Dec 16:49 SGT · guardedC36 results

Trials 16 | Stable lid 10 | Pickup permit 8 | Right close 4 | 1 cm 3 | Carry 2 | Release 1 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/0-88794/summary.json) | 9900 | mv-paired E2 F3 extra views + dual-center-fit | 8.78 | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/1-88795/summary.json) | 9935 | mv-paired E2 F3 extra views + dual-center-fit | 8.36 | — | — | — | — | — | — | — | vetoes 7 |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/2-88796/summary.json) | 7961 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/3-88797/summary.json) | 7600 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/4-88844/summary.json) | 7896 | mv-paired E2 F3 extra views + dual-center-fit | 8.94 | 15.74 | — | — | — | — | — | — | vetoes 13 |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/5-88845/summary.json) | 9838 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/6-88847/summary.json) | 9416 | mv-paired E2 F3 extra views + dual-center-fit | 11.82 | — | — | — | — | — | — | — | vetoes 17 |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/7-88793/summary.json) | 8777 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/8-88794/summary.json) | 9900 | mv-paired E2 F3 extra views + dual-center-fit | 10.2 | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/9-88795/summary.json) | 9935 | mv-paired E2 F3 extra views + dual-center-fit | 10.02 | 16.62 | 16.96 | — | — | — | — | — | vetoes 11 |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/10-88796/summary.json) | 7961 | mv-paired E2 F3 extra views + dual-center-fit | 11.2 | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/11-88797/summary.json) | 7600 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/12-88844/summary.json) | 7896 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/13-88845/summary.json) | 9838 | mv-paired E2 F3 extra views + dual-center-fit | 16.86 | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/14-88847/summary.json) | 9416 | mv-paired E2 F3 extra views + dual-center-fit | 8.94 | 14.78 | 14.96 | 22.16 | — | — | — | — | vetoes 1, no box point |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC36/15-88793/summary.json) | 8777 | mv-paired E2 F3 extra views + dual-center-fit | 7.82 | — | — | — | — | — | — | — | vetoes 83 |

<!-- entry job-88856 -->
### 27 Dec 16:49 SGT · guardedC37 submitted

Slurm 88856 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry video-GalBot-release-C37-0 -->
### 27 Dec 16:54 SGT · Camera evidence

[GalBot-release-C37-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C37-0.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC37-0 -->
### 27 Dec 16:54 SGT · Camera evidence

[GalBot-guardedC37-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC37-0.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC37-10 -->
### 27 Dec 16:55 SGT · Camera evidence

[GalBot-guardedC37-10.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC37-10.mp4) · Autonomous preview

<!-- entry multiview-guardedC37-motion0 -->
### 27 Dec 17:01 SGT · Multiview pickup

guardedC37, History. Stable lids 5/8, carry starts 1, detected slips 0, releases 1, verified placements 0, early permissions 0.

<!-- entry multiview-guardedC37-motion2 -->
### 27 Dec 17:01 SGT · Multiview pickup

guardedC37, History + contact. Stable lids 5/8, carry starts 1, detected slips 1, releases 0, verified placements 0, early permissions 0.

<!-- entry multiview-adaptive-guardedC38 -->
### 27 Dec 17:01 SGT · Multiview pickup

guardedC38 job 88908. Locked comparison. No tuning on these starts. Compare Spatial and Left-led with identical paired pickup, settling checks and packing feedback. Starts [8856, 8696, 7979, 7703, 7733, 7776, 7928, 8842].

<!-- entry summary-guardedC37 -->
### 27 Dec 17:01 SGT · guardedC37 results

Trials 16 | Stable lid 10 | Pickup permit 7 | Right close 2 | 1 cm 3 | Carry 2 | Release 1 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/0-88857/summary.json) | 9829 | mv-paired E2 F3 extra views + dual-center-fit | 10.36 | 22.34 | 27.84 | 34.08 | — | — | — | — | vetoes 17, no box point |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/1-88858/summary.json) | 8146 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/2-88860/summary.json) | 8334 | mv-paired E2 F3 extra views + dual-center-fit | 29.92 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/3-88861/summary.json) | 8663 | mv-paired E2 F3 extra views + dual-center-fit | 15.94 | — | — | — | — | — | — | — | vetoes 103 |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/4-88877/summary.json) | 9503 | mv-paired E2 F3 extra views + dual-center-fit | 8.56 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/5-88878/summary.json) | 8873 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/6-88882/summary.json) | 9867 | mv-paired E2 F3 extra views + dual-center-fit | 10.22 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/7-88856/summary.json) | 7944 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/8-88857/summary.json) | 9829 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/9-88858/summary.json) | 8146 | mv-paired E2 F3 extra views + dual-center-fit | 10.86 | — | — | — | — | — | — | — | vetoes 65 |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/10-88860/summary.json) | 8334 | mv-paired E2 F3 extra views + dual-center-fit | 9.48 | 31.56 | 31.76 | — | — | — | — | — | loss detected |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/11-88861/summary.json) | 8663 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/12-88877/summary.json) | 9503 | mv-paired E2 F3 extra views + dual-center-fit | 8.94 | 17.18 | — | — | — | — | — | — | lift without close, vetoes 120 |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/13-88878/summary.json) | 8873 | mv-paired E2 F3 extra views + dual-center-fit | 19.14 | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/14-88882/summary.json) | 9867 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC37/15-88856/summary.json) | 7944 | mv-paired E2 F3 extra views + dual-center-fit | 19.56 | — | — | — | — | — | — | — | — |

<!-- entry job-88908 -->
### 27 Dec 17:01 SGT · guardedC38 submitted

Slurm 88908 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry video-GalBot-release-C38-12 -->
### 27 Dec 17:12 SGT · Camera evidence

[GalBot-release-C38-12.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C38-12.mp4) · Autonomous preview

<!-- entry multiview-guardedC38-fusion2 -->
### 27 Dec 17:12 SGT · Multiview pickup

guardedC38, Spatial. Stable lids 0/8, carry starts 0, detected slips 0, releases 0, verified placements 0, early permissions 0.

<!-- entry multiview-guardedC38-left2 -->
### 27 Dec 17:12 SGT · Multiview pickup

guardedC38, Left-led. Stable lids 2/8, carry starts 2, detected slips 0, releases 2, verified placements 2, early permissions 0.

<!-- entry multiview-adaptive-guardedC39 -->
### 27 Dec 17:12 SGT · Multiview pickup

guardedC39 job 88974. Locked comparison. No tuning on these starts. Compare Spatial and Left-led with identical paired pickup, settling checks and packing feedback. Starts [8386, 9725, 8074, 8956, 8643, 9732, 8742, 9437].

<!-- entry video-GalBot-guardedC38-12 -->
### 27 Dec 17:12 SGT · Camera evidence

[GalBot-guardedC38-12.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC38-12.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC38-15 -->
### 27 Dec 17:12 SGT · Camera evidence

[GalBot-guardedC38-15.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC38-15.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C38-15 -->
### 27 Dec 17:12 SGT · Camera evidence

[GalBot-release-C38-15.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C38-15.mp4) · Autonomous preview

<!-- entry summary-guardedC38 -->
### 27 Dec 17:12 SGT · guardedC38 results

Trials 16 | Stable lid 2 | Pickup permit 2 | Right close 2 | 1 cm 2 | Carry 2 | Release 2 | Box point 2 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/0-88909/summary.json) | 8856 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/1-88910/summary.json) | 8696 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/2-88911/summary.json) | 7979 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/3-88912/summary.json) | 7703 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/4-88926/summary.json) | 7733 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/5-88927/summary.json) | 7776 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/6-88928/summary.json) | 7928 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/7-88908/summary.json) | 8842 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/8-88909/summary.json) | 8856 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/9-88910/summary.json) | 8696 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/10-88911/summary.json) | 7979 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/11-88912/summary.json) | 7703 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/12-88926/summary.json) | 7733 | mv-paired E2 F3 extra views + dual-center-fit | 29.26 | 32.9 | 33.28 | 41.04 | 42.06 | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/13-88927/summary.json) | 7776 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/14-88928/summary.json) | 7928 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC38/15-88908/summary.json) | 8842 | mv-paired E2 F3 extra views + dual-center-fit | 35.36 | 38.84 | 39.20 | 43.84 | 44.98 | — | — | — | vetoes 1 |

<!-- entry job-88974 -->
### 27 Dec 17:12 SGT · guardedC39 submitted

Slurm 88974 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry video-GalBot-release-C39-2 -->
### 27 Dec 17:17 SGT · Camera evidence

[GalBot-release-C39-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C39-2.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC39-2 -->
### 27 Dec 17:17 SGT · Camera evidence

[GalBot-guardedC39-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC39-2.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC39-10 -->
### 27 Dec 17:17 SGT · Camera evidence

[GalBot-guardedC39-10.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC39-10.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C39-5 -->
### 27 Dec 17:22 SGT · Camera evidence

[GalBot-release-C39-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C39-5.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC39-5 -->
### 27 Dec 17:22 SGT · Camera evidence

[GalBot-guardedC39-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC39-5.mp4) · Autonomous preview

<!-- entry summary-guardedC39 -->
### 27 Dec 17:24 SGT · guardedC39 results

Trials 16 | Stable lid 6 | Pickup permit 6 | Right close 4 | 1 cm 3 | Carry 3 | Release 2 | Box point 2 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/0-88975/summary.json) | 8386 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/1-88976/summary.json) | 9725 | mv-paired E2 F3 extra views + dual-center-fit | 15.5 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/2-88977/summary.json) | 8074 | mv-paired E2 F3 extra views + dual-center-fit | 12.32 | 19.12 | 19.44 | 23.60 | 25.02 | — | — | — | vetoes 13 |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/3-88978/summary.json) | 8956 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/4-88986/summary.json) | 8643 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/5-88987/summary.json) | 9732 | mv-paired E2 F3 extra views + dual-center-fit | 9.5 | 14.42 | 14.64 | 20.00 | 21.22 | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/6-88988/summary.json) | 8742 | mv-paired E2 F3 extra views + dual-center-fit | 12.14 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/7-88974/summary.json) | 9437 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/8-88975/summary.json) | 8386 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/9-88976/summary.json) | 9725 | mv-paired E2 F3 extra views + dual-center-fit | 14.82 | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/10-88977/summary.json) | 8074 | mv-paired E2 F3 extra views + dual-center-fit | 9.28 | 17.96 | 18.32 | — | — | — | — | — | vetoes 16, loss detected |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/11-88978/summary.json) | 8956 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/12-88986/summary.json) | 8643 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/13-88987/summary.json) | 9732 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/14-88988/summary.json) | 8742 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC39/15-88974/summary.json) | 9437 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-guardedC39-fusion2 -->
### 27 Dec 17:24 SGT · Multiview pickup

guardedC39, Spatial. Stable lids 4/8, carry starts 2, detected slips 0, releases 2, verified placements 2, early permissions 0.

<!-- entry multiview-guardedC39-left2 -->
### 27 Dec 17:24 SGT · Multiview pickup

guardedC39, Left-led. Stable lids 2/8, carry starts 1, detected slips 1, releases 0, verified placements 0, early permissions 0.

<!-- entry multiview-adaptive-guardedC40 -->
### 27 Dec 17:24 SGT · Multiview pickup

guardedC40 job 89032. Locked comparison. No tuning on these starts. Compare Spatial and Left-led with identical paired pickup, settling checks and packing feedback. Starts [9251, 9083, 9141, 9843, 9604, 8026, 8947, 7725].

<!-- entry job-89032 -->
### 27 Dec 17:24 SGT · guardedC40 submitted

Slurm 89032 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry video-GalBot-release-C40-2 -->
### 27 Dec 17:30 SGT · Camera evidence

[GalBot-release-C40-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C40-2.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC40-2 -->
### 27 Dec 17:30 SGT · Camera evidence

[GalBot-guardedC40-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC40-2.mp4) · Autonomous preview

<!-- entry summary-guardedC40 -->
### 27 Dec 17:36 SGT · guardedC40 results

Trials 16 | Stable lid 4 | Pickup permit 3 | Right close 2 | 1 cm 3 | Carry 2 | Release 1 | Box point 1 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/0-89033/summary.json) | 9251 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/1-89034/summary.json) | 9083 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/2-89035/summary.json) | 9141 | mv-paired E2 F3 extra views + dual-center-fit | 8.96 | 14.28 | 14.56 | 30.08 | 23.28 | — | — | — | vetoes 14 |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/3-89036/summary.json) | 9843 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/4-89037/summary.json) | 9604 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/5-89038/summary.json) | 8026 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/6-89069/summary.json) | 8947 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/7-89032/summary.json) | 7725 | mv-paired E2 F3 extra views + dual-center-fit | 9.42 | 14.76 | 15.36 | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/8-89033/summary.json) | 9251 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/9-89034/summary.json) | 9083 | mv-paired E2 F3 extra views + dual-center-fit | 14.9 | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/10-89035/summary.json) | 9141 | mv-paired E2 F3 extra views + dual-center-fit | 17.3 | 39.3 | — | — | — | — | — | — | lift without close, vetoes 108 |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/11-89036/summary.json) | 9843 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/12-89037/summary.json) | 9604 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/13-89038/summary.json) | 8026 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/14-89069/summary.json) | 8947 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC40/15-89032/summary.json) | 7725 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-guardedC40-fusion2 -->
### 27 Dec 17:36 SGT · Multiview pickup

guardedC40, Spatial. Stable lids 2/8, carry starts 2, detected slips 0, releases 1, verified placements 0, early permissions 0.

<!-- entry multiview-guardedC40-left2 -->
### 27 Dec 17:36 SGT · Multiview pickup

guardedC40, Left-led. Stable lids 2/8, carry starts 0, detected slips 0, releases 0, verified placements 0, early permissions 0.

<!-- entry multiview-adaptive-guardedC41 -->
### 27 Dec 17:36 SGT · Multiview pickup

guardedC41 job 89086. Locked comparison. No tuning on these starts. Compare Spatial and Left-led with identical paired pickup, settling checks and packing feedback. Starts [7930, 8101, 8637, 8945, 9315, 8603, 9400, 8811].

<!-- entry job-89086 -->
### 27 Dec 17:36 SGT · guardedC41 submitted

Slurm 89086 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry video-GalBot-guardedC40-7 -->
### 27 Dec 17:36 SGT · Camera evidence

[GalBot-guardedC40-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC40-7.mp4) · Autonomous preview

<!-- entry multiview-C39-5-9732 -->
### 27 Dec 17:42 SGT · Multiview pickup

C39-5-9732 reached stable placement from reset using the multiview future predictor, camera checks and the carry controller with rim feedback. Lid stable at 9.50 s, pickup allowed at 10.72 s, close at 13.60 s, part raised at 14.42 s, release at 20.00 s and stable box event at 21.22 s. The single right closure lasted to release. No sponge phase in this test. [Continuous video at 2x](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-autonomous-C39-5-9732.mp4)

<!-- entry multiview-wipe-data-89146 -->
### 27 Dec 17:45 SGT · Multiview pickup

Prepare the right-hand sponge phase from the demonstration cache in sixteen CPU workers, job 89146. Reuse all three frozen GR00T views, current wrist and finger state and previous command. Exclude windows outside the sustained second grasp and reserved test episodes. Target official contacts with the four interior walls and floor. Each requires 0.5 s continuous contact. No dirt-removal measure exists in this simulator.

<!-- entry multiview-guardedC41-fusion2 -->
### 27 Dec 17:46 SGT · Multiview pickup

guardedC41, Spatial. Stable lids 3/8, carry starts 0, detected slips 0, releases 0, verified placements 0, early permissions 0.

<!-- entry multiview-guardedC41-left2 -->
### 27 Dec 17:46 SGT · Multiview pickup

guardedC41, Left-led. Stable lids 2/8, carry starts 0, detected slips 0, releases 0, verified placements 0, early permissions 0.

<!-- entry multiview-confirm-fusion2 -->
### 27 Dec 17:46 SGT · Multiview pickup

Locked comparison for Spatial on 32 independent starts. 9 stable openings and 2 stable placements, with 0 early permissions.

<!-- entry multiview-confirm-left2 -->
### 27 Dec 17:46 SGT · Multiview pickup

Locked comparison for Left-led on 32 independent starts. 8 stable openings and 2 stable placements, with 0 early permissions.

<!-- entry multiview-wipe-train-89165 -->
### 27 Dec 17:46 SGT · Multiview pickup

Job 89165 fits two seeds each for relative and absolute right wrist, left wrist and base control on the sponge phase. Inputs are three GR00T views, measured and commanded arm poses, finger readings and age since grasp. Compare the same two held sponge prefixes, monitor load throughout, and report assisted runs separately from autonomous evidence.

<!-- entry monitor-51e38e0f4e6d459563c3 -->
### 27 Dec 17:46 SGT · Supervisor record

27 Dec 17:46 SGT · The independent comparison finished. Check GalBot-current.md and the sponge videos before promoting a policy.

<!-- entry summary-guardedC41 -->
### 27 Dec 17:46 SGT · guardedC41 results

Trials 16 | Stable lid 5 | Pickup permit 1 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/0-89087/summary.json) | 7930 | mv-paired E2 F3 extra views + dual-center-fit | 10.38 | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/1-89088/summary.json) | 8101 | mv-paired E2 F3 extra views + dual-center-fit | 8.46 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/2-89089/summary.json) | 8637 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/3-89090/summary.json) | 8945 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/4-89093/summary.json) | 9315 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/5-89113/summary.json) | 8603 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/6-89119/summary.json) | 9400 | mv-paired E2 F3 extra views + dual-center-fit | 11.5 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/7-89086/summary.json) | 8811 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/8-89087/summary.json) | 7930 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/9-89088/summary.json) | 8101 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/10-89089/summary.json) | 8637 | mv-paired E2 F3 extra views + dual-center-fit | 14.68 | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/11-89090/summary.json) | 8945 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/12-89093/summary.json) | 9315 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/13-89113/summary.json) | 8603 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/14-89119/summary.json) | 9400 | mv-paired E2 F3 extra views + dual-center-fit | 31.16 | — | — | — | — | — | — | — | vetoes 19 |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC41/15-89086/summary.json) | 8811 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-refine-guardedC43 -->
### 27 Dec 17:47 SGT · Multiview pickup

guardedC43 job 89171. Compare spatial and four-head mean on eight new starts with the same pickup predictor, carrier and camera checks. Keep sponge disabled during interlock review. The comparison leaves GPU capacity for new skills. Starts [9758, 7642, 8171, 7998, 9129, 9419, 8763, 7689].

<!-- entry job-89171 -->
### 27 Dec 17:47 SGT · guardedC43 submitted

Slurm 89171 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry multiview-wipe-w1-89174 -->
### 27 Dec 17:48 SGT · Multiview pickup

W1 assisted wiping job 89174 on 2 available GPUs. Both models use the two recorded 6361 grasps from A7, confirm a sustained rise and measured load at handoff and then run live for 28.8 seconds. Exclude failed prefix replays and credits after lost load. The opening comparison continues independently. Each wipe model trained on 13,393 windows from 771 episodes, with 753 windows from 48 held out.

<!-- entry multiview-two-lanes -->
### 27 Dec 17:49 SGT · Multiview pickup

C38–41 compared both openers on 32 independent new starts. Spatial and left-led each placed twice, with 9 and 8 stable openings respectively. Use two tracks in parallel. One advances to live wiping from each verified held sponge prefix, with no credits for replayed actions. The other tests four-model combinations against the spatial opener. Keep the rotated sponge detector out of autonomous control. Rechecking 18 release recordings from autonomous tests found visual positives on three failed placements. These were offline indications only. [Architecture and evidence](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-architecture.md)

<!-- entry multiview-wipe-dev -->
### 27 Dec 17:50 SGT · Multiview pickup

Wiping on 753 held-out windows across 48 demonstrations. Right wrist error averaged over the whole chunk was 30.69 mm with relative motion, 33.54 mm with absolute targets, and 37.71 mm with held pose. On moving-base windows the relative first step was slightly worse than holding the wrist. Keep simulator contact as the decision metric. [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-wipe-offline.json)

<!-- entry video-GalBot-guardedC43-0 -->
### 27 Dec 17:52 SGT · Camera evidence

[GalBot-guardedC43-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC43-0.mp4) · Autonomous preview

<!-- entry multiview-wipe-video-w1-0 -->
### 27 Dec 17:53 SGT · Multiview pickup

w1-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w1-0.mp4)

<!-- entry multiview-wipe-video-w1-1 -->
### 27 Dec 17:53 SGT · Multiview pickup

w1-1 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1808. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w1-1.mp4)

<!-- entry multiview-wipe-transfer-v2 -->
### 27 Dec 17:54 SGT · Multiview pickup

W1-0 held the sponge through 28.8 s of live control but turned about 35 degrees in command odometry and never reached a credited surface. W1-1 lost load 1.04 s after handoff. Fit a transfer reference on 646 training demonstrations and check 40 held out. Median displacement from the grasp was 0.164 forward and 0.676 lateral in command odometry, with almost no yaw. Regressing on initial wrist position increased median endpoint error from 0.169 to 0.188, so keep the simpler median. W2 compares base correction with and without bounded wrist correction if W1 has no credited face. Use an earlier measured grip handoff for W3 if needed. [First clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w1-0.mp4)

<!-- entry multiview-wipe-video-w1-2 -->
### 27 Dec 17:58 SGT · Multiview pickup

w1-2 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1800. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w1-2.mp4)

<!-- entry multiview-wipe-check-w10 -->
### 27 Dec 17:58 SGT · Multiview pickup

w1-0 with original controller. Valid start True. Lost load at None. Wipe contacts [].

<!-- entry multiview-wipe-check-w11 -->
### 27 Dec 17:58 SGT · Multiview pickup

w1-1 with original controller. Valid start True. Lost load at 1808. Wipe contacts [].

<!-- entry multiview-wipe-check-w12 -->
### 27 Dec 17:58 SGT · Multiview pickup

w1-2 with original controller. Valid start True. Lost load at 1800. Wipe contacts [].

<!-- entry multiview-wipe-check-w13 -->
### 27 Dec 17:58 SGT · Multiview pickup

w1-3 with original controller. Valid start True. Lost load at 1812. Wipe contacts [].

<!-- entry multiview-wipe-w2 -->
### 27 Dec 17:58 SGT · Multiview pickup

w2 job 89246 with up to 2 GPUs. Compare learned wipe transfer on the two recorded 6361 grips. Require stable load and score only live contact. [Settings](out/wipe/w2.json)

<!-- entry multiview-wipe-video-w1-3 -->
### 27 Dec 17:58 SGT · Multiview pickup

w1-3 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 1812. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w1-3.mp4)

<!-- entry multiview-wipe-video-w2-0 -->
### 27 Dec 18:03 SGT · Multiview pickup

w2-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2036. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w2-0.mp4)

<!-- entry multiview-wipe-video-w2-1 -->
### 27 Dec 18:03 SGT · Multiview pickup

w2-1 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1784. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w2-1.mp4)

<!-- entry multiview-c49-repeat-89262 -->
### 27 Dec 18:03 SGT · Multiview pickup

Job 89262 after C43, at most 2 GPUs replacing the same allocation size. Two rounds of two unused starts each [3459, 6498, 8320, 9183]. Within each round compare future hand prediction to the aligned opener, holding pickup constant. Compare paired future-feature against direct pickup with the same spatial opener. All controls retain wrist veto, settling and release checks. Report eligible pickup attempts separately from failures before pickup. Independent wipe work continues.

<!-- entry job-89262 -->
### 27 Dec 18:03 SGT · guardedC49 submitted

Slurm 89262 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49) · 16 trial settings · mv-direct, mv-paired · Next grasp disabled

<!-- entry multiview-paired-probes-89267 -->
### 27 Dec 18:04 SGT · Multiview pickup

Job 89267 compares eleven small control heads and ACT overlap averaging under two matched seeds. Each uses the same 802 training episodes, 49 development episodes and cached GR00T observations. Keep these offline imitation errors separate from autonomous score. Motion targets account for base rotation. The history comparison uses two prior RGB landmarks and kinematics. The official SERF representation includes richer 3D information. Two official offline CoTracker3 runs used dev episodes 441 and 481 with weak labels from the automatic left handle detector.

<!-- entry multiview-wipe-video-w2-2 -->
### 27 Dec 18:08 SGT · Multiview pickup

w2-2 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w2-2.mp4)

<!-- entry multiview-wipe-video-w2-3 -->
### 27 Dec 18:08 SGT · Multiview pickup

w2-3 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1788. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w2-3.mp4)

<!-- entry multiview-wipe-check-w20 -->
### 27 Dec 18:08 SGT · Multiview pickup

w2-0 with  + base controller. Valid start True. Lost load at 2036. Wipe contacts [].

<!-- entry multiview-wipe-check-w21 -->
### 27 Dec 18:08 SGT · Multiview pickup

w2-1 with  + base controller. Valid start True. Lost load at 1784. Wipe contacts [].

<!-- entry multiview-wipe-check-w22 -->
### 27 Dec 18:08 SGT · Multiview pickup

w2-2 with  + base and wrist controller. Valid start True. Lost load at None. Wipe contacts [].

<!-- entry multiview-wipe-check-w23 -->
### 27 Dec 18:08 SGT · Multiview pickup

w2-3 with  + base and wrist controller. Valid start True. Lost load at 1788. Wipe contacts [].

<!-- entry multiview-wipe-w3 -->
### 27 Dec 18:08 SGT · Multiview pickup

w3 job 89311 with up to 1 GPUs. Compare learned wipe transfer on the two recorded 6361 grips. Require stable load and score only live contact. [Settings](out/wipe/w3.json)

<!-- entry multiview-refine-guardedC43-fusion2 -->
### 27 Dec 18:09 SGT · Multiview pickup

guardedC43 Spatial on eight starts. Stable lids 2, carries 1, placements 0, early permissions 0.

<!-- entry multiview-refine-guardedC43-blend2 -->
### 27 Dec 18:09 SGT · Multiview pickup

guardedC43 Four-head mean on eight starts. Stable lids 2, carries 0, placements 0, early permissions 0.

<!-- entry summary-guardedC43 -->
### 27 Dec 18:09 SGT · guardedC43 results

Trials 16 | Stable lid 4 | Pickup permit 4 | Right close 3 | 1 cm 1 | Carry 1 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/0-89172/summary.json) | 9758 | mv-paired E2 F3 extra views + dual-center-fit | 14.96 | 38.72 | 38.96 | — | — | — | — | — | vetoes 46 |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/1-89173/summary.json) | 7642 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/2-89185/summary.json) | 8171 | mv-paired E2 F3 extra views + dual-center-fit | 9.74 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/3-89188/summary.json) | 7998 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/4-89235/summary.json) | 9129 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/5-89249/summary.json) | 9419 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/6-89257/summary.json) | 8763 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/7-89171/summary.json) | 7689 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/8-89172/summary.json) | 9758 | mv-paired E2 F3 extra views + dual-center-fit | 10.28 | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/9-89173/summary.json) | 7642 | mv-paired E2 F3 extra views + dual-center-fit | 10.36 | — | — | — | — | — | — | — | vetoes 15 |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/10-89185/summary.json) | 8171 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/11-89188/summary.json) | 7998 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/12-89235/summary.json) | 9129 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/13-89249/summary.json) | 9419 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/14-89257/summary.json) | 8763 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC43/15-89171/summary.json) | 7689 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-twice-a -->
### 27 Dec 18:11 SGT · Multiview pickup

Compared 16 small heads across training seeds 1701 and 1702, jobs 89267 and 89298. Same 802 training and 49 development episodes. Relative wrist targets with motion history gave 21.30 and 20.86 mm left-wrist error versus 34.71 and 34.97 mm for the control. Adding the hand loss to the relative history head raised left error on one seed and lowered it on one. Keep this separate from the full policy. C49 job 89262 checks hand forecasting and paired pickup in simulation on matched new starts.

<!-- entry multiview-twice-b -->
### 27 Dec 18:11 SGT · Multiview pickup

Official CoTracker3 offline weights tested on development episodes 441 and 481. Sparse trials 89255 lost visibility. Repeated with contiguous RGB in job 89297. Median error against weak detections got worse on one clip and better on the other. Do not let tracks unlock grasp. W2-2 reached the learned base goal, but camera review shows the sponge still outside the right rim. Check transfer relative to the earlier inside grasp, while retaining the measured load guard.

<!-- entry multiview-w3-speed -->
### 27 Dec 18:11 SGT · Multiview pickup

Released capacity after C43 and C49 dependency resolution. Increase W3 from one to two simultaneous runs, keeping two paired C49 workers and four other account slots inside eight.

<!-- entry multiview-weak-expert -->
### 27 Dec 18:13 SGT · Multiview pickup

Job 89314 failed because SciPy expects a column of yaw angles. Corrected the shape and reran as 89317. Estimated a low sponge posture on 712 training demonstrations. Job 89319 used a bounded automatic feedback teacher fitted from demonstration gains. Two seeds reduced base velocity error to this teacher on 474 later W2 frames by 38% and 37%. W1 and W2 share the same starting scene. This measures agreement only. No human takeover labels or Twin-DAgger teacher were used.

<!-- entry multiview-wipe-video-w3-0 -->
### 27 Dec 18:14 SGT · Multiview pickup

w3-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2200. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w3-0.mp4)

<!-- entry multiview-wipe-video-w3-1 -->
### 27 Dec 18:16 SGT · Multiview pickup

w3-1 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1740. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w3-1.mp4)

<!-- entry multiview-motion-relative -->
### 27 Dec 18:18 SGT · Multiview pickup

Promote the winning two-seed screen to full 20-output controllers for validation only. Relative wrist XYZ and 12-tick motion and landmark history. Keep the heading, grip commands, rotation representation and camera interlocks. Compare 8 and 9 against absolute 0 and 1 on seeds 1181 and 1182. Jobs share two existing GalBot Slurm allocations and check available GPU memory before fitting.

<!-- entry multiview-wipe-video-w3-2 -->
### 27 Dec 18:19 SGT · Multiview pickup

w3-2 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w3-2.mp4)

<!-- entry multiview-late-fit -->
### 27 Dec 18:20 SGT · Multiview pickup

Job 89326 extracted weak late segments from demonstrations with a likely replacement lift and release. Job 89339 trained four policies on 686 training episodes and 44 development episodes with identical draws per seed. Relative targets improved right wrist carry error twice. The left post-release prediction only narrowly beat holding still, so no claim of closing. Keep the 49 sealed episodes separate. [Whole task plan](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-final-plan.md)

<!-- entry multiview-w5-plan -->
### 27 Dec 18:20 SGT · Multiview pickup

Start W5 in the slot vacated by W3-2. Test returning to the observed original grip position, with base learning on demo states, 368 automatically labeled visited states or the 184 largest disagreements. Both 6361 prefixes are paired, seed 1911 on the first and 1912 on the second. Keep the feedback corrections identical otherwise. Evaluate grip and any real face credit.

<!-- entry multiview-wipe-w5 -->
### 27 Dec 18:20 SGT · Multiview pickup

w5 job 89354 with up to 1 GPUs. Compare learned wipe transfer on the two recorded 6361 grips. Require stable load and score only live contact. [Settings](out/wipe/w5.json)

<!-- entry multiview-wipe-video-w3-3 -->
### 27 Dec 18:21 SGT · Multiview pickup

w3-3 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1740. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w3-3.mp4)

<!-- entry multiview-wipe-check-w30 -->
### 27 Dec 18:21 SGT · Multiview pickup

w3-0 with  + earlier transfer controller. Valid start True. Lost load at 2200. Wipe contacts [].

<!-- entry multiview-wipe-check-w31 -->
### 27 Dec 18:21 SGT · Multiview pickup

w3-1 with  + earlier transfer controller. Valid start True. Lost load at 1740. Wipe contacts [].

<!-- entry multiview-wipe-check-w32 -->
### 27 Dec 18:21 SGT · Multiview pickup

w3-2 with  + earlier base and wrist controller. Valid start True. Lost load at None. Wipe contacts [].

<!-- entry multiview-wipe-check-w33 -->
### 27 Dec 18:21 SGT · Multiview pickup

w3-3 with  + earlier base and wrist controller. Valid start True. Lost load at 1740. Wipe contacts [].

<!-- entry multiview-speed-w5 -->
### 27 Dec 18:21 SGT · Multiview pickup

W3 finished. Return the second released slot to W5. Keep C49 at two GPUs and keep four slots for the other project.

<!-- entry multiview-relative-live -->
### 27 Dec 18:21 SGT · Multiview pickup

C50 job 89358 follows C49 in the same two slots. Compare absolute and relative XYZ with all other history features and the pickup controller fixed. Two rounds of four matched fresh starts [7364, 6396, 4204, 3609, 3190, 5314, 2684, 3548]. Both full relative fits improved wrist error. Ranking still uses placements, carries, openings and zero premature permissions.

<!-- entry monitor-e12d1148dcccc9def19d -->
### 27 Dec 18:21 SGT · Supervisor record

27 Dec 18:21 SGT · Review the three wipe batches and release footage before further controller changes.

<!-- entry job-89358 -->
### 27 Dec 18:21 SGT · guardedC50 submitted

Slurm 89358 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry multiview-assisted-recheck -->
### 27 Dec 18:23 SGT · Multiview pickup

To avoid drawing conclusions on pickup when the opener fails, separately compare direct and paired models after matched, recorded lid openings. Select the two earliest valid permissions in C38–41, before looking at a difference between pickup methods. Two prefixes, one from each opener, 1080 live ticks per controller. These are assisted rechecks in existing W5 slots.

<!-- entry multiview-wipe-video-w5-0 -->
### 27 Dec 18:25 SGT · Multiview pickup

w5-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 1768. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w5-0.mp4)

<!-- entry multiview-wipe-video-w5-1 -->
### 27 Dec 18:26 SGT · Multiview pickup

w5-1 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1784. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w5-1.mp4)

<!-- entry multiview-clearance-plan -->
### 27 Dec 18:27 SGT · Multiview pickup

The wrist view of W5-0 shows the sponge slipping at the right wall with 0.438 m remaining before the remembered grasp. W5-1 lost load within 0.56 s. Job 89392 estimated a median high tip proxy of 1.390 m across 712 training demonstrations versus 1.225 m at handoff. W6 waits for clearance. Job 89395 aggregated 51 grip-valid states visited by the two W5 baseline fits. Teacher agreement improved in both seeds. Run both against the reference at the same clearance, on the first grip only. These repeats cannot establish generalization to other scenes.

<!-- entry multiview-pickup-verify-0 -->
### 27 Dec 18:28 SGT · Multiview pickup

Assisted repeat 0 on 9141 with direct. Valid start True, retained True, early False.

<!-- entry multiview-pickup-verify-1 -->
### 27 Dec 18:29 SGT · Multiview pickup

Assisted repeat 1 on 9141 with paired. Valid start True, retained True, early False.

<!-- entry multiview-wipe-video-w5-2 -->
### 27 Dec 18:30 SGT · Multiview pickup

w5-2 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 1772. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w5-2.mp4)

<!-- entry multiview-lid-endpoint -->
### 27 Dec 18:31 SGT · Multiview pickup

Closure diagnostics on 44 development episodes and 12 pairs of autonomous frames. Final demo frames called closed [44, 44] of 44. Open frames called closed [0, 0] of 12. Weak labels only. Require a separate stability check and simulator confirmation.

<!-- entry multiview-wipe-video-w5-3 -->
### 27 Dec 18:31 SGT · Multiview pickup

w5-3 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1784. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w5-3.mp4)

<!-- entry multiview-boundary-audit -->
### 27 Dec 18:31 SGT · Multiview pickup

The closure classifier recognized all 44 final demonstration frames in both fits. Boundary audit job 89432 on C38–41 found that both networks still classified 17/17 frames just after lift as closed. Reject single-frame confirmation. Require motion and handle-to-rim geometry plus a stable dwell, then verify against rebound cases.

<!-- entry multiview-hand-pairs-final -->
### 27 Dec 18:31 SGT · Multiview pickup

C49 hand forecasting rounds finished. 0/2 vs 1/2 and 0/2 vs 0/2 stable lids, neither controller reached permission. The only positive trial leaves correct left-hand contact unverified. Keep the spatial baseline. [Matched video](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-C49-hand-3459.mp4)

<!-- entry multiview-veto-audit -->
### 27 Dec 18:33 SGT · Multiview pickup

Job 89435 tested 14 successive camera views from both closure models. A one-second appearance check still accepted 14/17 opening windows. A motion veto rejected all 17, but only admitted 18/44 likely closed demonstration windows. Keep it in diagnostics. Control must compare relative handle and rim geometry as the base moves.

<!-- entry multiview-pickup-verify-2 -->
### 27 Dec 18:33 SGT · Multiview pickup

Assisted repeat 2 on 8074 with paired. Valid start True, retained False, early False.

<!-- entry summary-guardedC49 -->
### 27 Dec 18:33 SGT · guardedC49 results

Trials 16 | Stable lid 4 | Pickup permit 1 | Right close 0 | 1 cm 1 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/0-89313/summary.json) | 3459 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/1-89316/summary.json) | 6498 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/2-89343/summary.json) | 8320 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/3-89350/summary.json) | 9183 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/4-89356/summary.json) | 3459 | mv-direct E2 F3 extra views + dual-center-fit | 9.1 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/5-89363/summary.json) | 6498 | mv-direct E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/6-89397/summary.json) | 8320 | mv-direct E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/7-89262/summary.json) | 9183 | mv-direct E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/8-89313/summary.json) | 3459 | mv-paired E2 F3 extra views + dual-center-fit | 11.88 | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/9-89316/summary.json) | 6498 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/10-89343/summary.json) | 8320 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/11-89350/summary.json) | 9183 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/12-89356/summary.json) | 3459 | mv-paired E2 F3 extra views + dual-center-fit | 13.6 | 23.18 | — | — | — | — | — | — | lift without close, vetoes 45 |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/13-89363/summary.json) | 6498 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/14-89397/summary.json) | 8320 | mv-paired E2 F3 extra views + dual-center-fit | 8.78 | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC49/15-89262/summary.json) | 9183 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-C49-finished -->
### 27 Dec 18:34 SGT · Multiview pickup

Hand forecast at 3459 control [1, 0, 0, 0, 0, 0, 0, 0, 0] vs candidate [1, 1, 0, 0, 0, 0, 0, 0, 0]. Hand forecast at 6498 control [1, 0, 0, 0, 0, 0, 0, 0, 0] vs candidate [1, 0, 0, 0, 0, 0, 0, 0, 0]. Hand forecast at 8320 control [1, 0, 0, 0, 0, 0, 0, 0, 0] vs candidate [1, 0, 0, 0, 0, 0, 0, 0, 0]. Hand forecast at 9183 control [1, 0, 0, 0, 0, 0, 0, 0, 0] vs candidate [1, 0, 0, 0, 0, 0, 0, 0, 0]. Paired pickup at 3459 control [1, 1, 0, 0, 0, 0, 0, 0, 0] vs candidate [1, 1, 1, 0, 0, 0, 0, 0, 0]. Paired pickup at 6498 control [1, 0, 0, 0, 0, 0, 0, 0, 0] vs candidate [1, 0, 0, 0, 0, 0, 0, 0, 0]. Paired pickup at 8320 control [1, 0, 0, 0, 0, 0, 0, 0, 0] vs candidate [1, 1, 0, 0, 0, 0, 0, 0, 0]. Paired pickup at 9183 control [1, 0, 0, 0, 0, 0, 0, 0, 0] vs candidate [1, 0, 0, 0, 0, 0, 0, 0, 0]. Order is trials, stable lid, permission, close, carry, slip, release, placement, early. [Read pair results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-recheck.md)

<!-- entry multiview-recheck-pickup-block -->
### 27 Dec 18:34 SGT · Multiview pickup

C49 finished 16/16. The four direct and paired pickup comparisons had no common permissions. One trial got lift credit without a gripper close. Keep lift credit separate from grasp, use the recorded-opening rechecks to isolate pickup, and never attribute the earlier lid behavior to pickup training.

<!-- entry multiview-pickup-verify-3 -->
### 27 Dec 18:34 SGT · Multiview pickup

Assisted repeat 3 on 8074 with direct. Valid start True, retained False, early False.

<!-- entry multiview-extra-pickup-ready -->
### 27 Dec 18:35 SGT · Multiview pickup

Two complete assisted pairs. Direct retained 1/2 and paired retained 1/2. No claim of full-episode success. [See results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-next.md)

<!-- entry multiview-wipe-video-w5-4 -->
### 27 Dec 18:35 SGT · Multiview pickup

w5-4 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 1776. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w5-4.mp4)

<!-- entry multiview-wipe-w6 -->
### 27 Dec 18:35 SGT · Multiview pickup

w6 job 89443 with up to 1 GPUs. Compare learned wipe transfer on the two recorded 6361 grips. Require stable load and score only live contact. [Settings](out/wipe/w6.json)

<!-- entry multiview-pickup-video-recheck -->
### 27 Dec 18:35 SGT · Multiview pickup

[Paired pickup comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-recheck.mp4) with live motion following two recorded openings. Both methods held the original part through the end on 9141. Paired earned lift at 14.22 s versus 18.70 s. On 8074 direct never received permission and paired failed to hold. No evidence to claim a better retention rate.

<!-- entry multiview-wipe-video-w5-5 -->
### 27 Dec 18:36 SGT · Multiview pickup

w5-5 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1784. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w5-5.mp4)

<!-- entry multiview-w5-r0 -->
### 27 Dec 18:36 SGT · Multiview pickup

W5-0 demo seed 1911, assisted. Valid handoff True, lost at 1768, credited faces [].

<!-- entry multiview-w5-r1 -->
### 27 Dec 18:36 SGT · Multiview pickup

W5-1 demo seed 1912, assisted. Valid handoff True, lost at 1784, credited faces [].

<!-- entry multiview-w5-r2 -->
### 27 Dec 18:36 SGT · Multiview pickup

W5-2 aggregate seed 1911, assisted. Valid handoff True, lost at 1772, credited faces [].

<!-- entry multiview-w5-r3 -->
### 27 Dec 18:36 SGT · Multiview pickup

W5-3 aggregate seed 1912, assisted. Valid handoff True, lost at 1784, credited faces [].

<!-- entry multiview-w5-r4 -->
### 27 Dec 18:36 SGT · Multiview pickup

W5-4 disagree seed 1911, assisted. Valid handoff True, lost at 1776, credited faces [].

<!-- entry multiview-w5-r5 -->
### 27 Dec 18:36 SGT · Multiview pickup

W5-5 disagree seed 1912, assisted. Valid handoff True, lost at 1784, credited faces [].

<!-- entry multiview-expanded-89443-2 -->
### 27 Dec 18:36 SGT · Multiview pickup

Use capacity released by finished tasks for wipe-live-w6 job 89443. Increase from 1 to 2 active workers within the eight-slot shared account limit.

<!-- entry monitor-47b6682e84010900fa0a -->
### 27 Dec 18:36 SGT · Supervisor record

27 Dec 18:36 SGT · W5 gave no retained credited contact. Review tip-to-grasp errors, measured load, clipping and the actual camera before changing descent.

<!-- entry multiview-W5-decision -->
### 27 Dec 18:37 SGT · Multiview pickup

W5 job 89354 completed all six assisted runs with verified handoffs. Zero retained grips and zero face credits for each of the three conditions across two matched grip histories. On the stronger grip the three losses came at 4.00, 4.08 and 4.16 s after handoff. On the second all three were lost after 0.56 s. Do not promote automatic corrections on this evidence. W6 job 89443 tests the clearance decision on the stronger grip.

<!-- entry multiview-opening-breakdown -->
### 27 Dec 18:38 SGT · Multiview pickup

C38–41 audit. Of 64 previews, 23 never lifted the lid and 24 lifted but did not settle. Split these failure modes when collecting corrections. There were five simulator box credits. Exclude C40-2 on 9141 from the stricter success count because its box point at 23.28 s preceded release at 30.08 s. Four verified placements remain. C40-10 received lift credit without closure.

<!-- entry multiview-C50-initial -->
### 27 Dec 18:39 SGT · Multiview pickup

First two C50 matched starts. Both controllers opened 1/2. Absolute obtained lift credit on 6396 but never reached carry. Relative received no permission. This illustrates why improved offline accuracy alone is insufficient for promotion. Continue the remaining six pairs.

<!-- entry multiview-wipe-video-w6-0 -->
### 27 Dec 18:41 SGT · Multiview pickup

w6-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2120. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w6-0.mp4)

<!-- entry multiview-wipe-video-w6-1 -->
### 27 Dec 18:42 SGT · Multiview pickup

w6-1 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2148. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w6-1.mp4)

<!-- entry multiview-floor-side -->
### 27 Dec 18:42 SGT · Multiview pickup

W7 job 89505 starts after each matching W6 worker exits, using the same two GPU slots. W6-0 and W6-1 retained the grip longer but lost load during descent. W6-0 shows the elevated center under the gripper. Job 89465 estimated left and right working regions around it from 135 and 126 training segments. Limit descent to the demonstration median of 7.89 mm per update and stop pushing down when the measured hand lags or the grip changes. Two seeds, one source grip and two side targets. No score or object coordinates reach the controller.

<!-- entry multiview-relative-round1 -->
### 27 Dec 18:44 SGT · Multiview pickup

The first four matched C50 starts favored absolute opening targets 3/4 vs 1/4 for relative. Absolute reached carry once but lost the part, and neither packed. Keep the existing absolute opener. Continue relative targets as a candidate on the distinct replacement skill only.

<!-- entry video-GalBot-guardedC50-3 -->
### 27 Dec 18:44 SGT · Camera evidence

[GalBot-guardedC50-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC50-3.mp4) · Autonomous preview

<!-- entry multiview-wipe-video-w6-2 -->
### 27 Dec 18:46 SGT · Multiview pickup

w6-2 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2132. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w6-2.mp4)

<!-- entry multiview-clearance-0 -->
### 27 Dec 18:47 SGT · Multiview pickup

W6-0 demo with seed 1911. Valid start True, lost at 2120, credited surfaces [].

<!-- entry multiview-clearance-1 -->
### 27 Dec 18:47 SGT · Multiview pickup

W6-1 onpolicy with seed 1911. Valid start True, lost at 2148, credited surfaces [].

<!-- entry multiview-clearance-2 -->
### 27 Dec 18:47 SGT · Multiview pickup

W6-2 demo with seed 1912. Valid start True, lost at 2132, credited surfaces [].

<!-- entry multiview-clearance-3 -->
### 27 Dec 18:47 SGT · Multiview pickup

W6-3 onpolicy with seed 1912. Valid start True, lost at 2168, credited surfaces [].

<!-- entry multiview-wipe-video-w6-3 -->
### 27 Dec 18:47 SGT · Multiview pickup

w6-3 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2168. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w6-3.mp4)

<!-- entry multiview-summary-w5w6 -->
### 27 Dec 18:47 SGT · Multiview pickup

W5 6 complete, 6 valid starts, 0 retained, 0 with contact. W6 4 complete, 4 valid starts, 0 retained, 0 with contact. See [comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-next.md).

<!-- entry monitor-035d92b51875f9c882da -->
### 27 Dec 18:47 SGT · Supervisor record

27 Dec 18:47 SGT · Inspect the wrist film and measured clearance. No W6 trial reached contact and retained load.

<!-- entry video-GalBot-release-C50-4 -->
### 27 Dec 18:48 SGT · Camera evidence

[GalBot-release-C50-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C50-4.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC50-4 -->
### 27 Dec 18:48 SGT · Camera evidence

[GalBot-guardedC50-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC50-4.mp4) · Autonomous preview

<!-- entry multiview-C50-4-3190 -->
### 27 Dec 18:49 SGT · Multiview pickup

C50-4-3190 reached stable placement from reset using the multiview future predictor, camera checks and the carry controller with rim feedback. Lid stable at 8.40 s, pickup allowed at 9.60 s, close at 12.16 s, part raised at 13.78 s, release at 21.60 s and stable box event at 22.70 s. The single right closure lasted to release. No sponge phase in this test. [Continuous video at 2x](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-autonomous-C50-4-3190.mp4)

<!-- entry video-GalBot-guardedC50-12 -->
### 27 Dec 18:48 SGT · Camera evidence

[GalBot-guardedC50-12.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC50-12.mp4) · Autonomous preview

<!-- entry multiview-advance3190 -->
### 27 Dec 18:50 SGT · Multiview pickup

Job 89531 continues the new autonomous release at 3190 with and without the learned wrist correction, after W7. Release at 21.60 s, stable placement at 22.70 s. Offline original camera check reached confirmation at 23.68 s. Replay through release only, then require fresh live confirmation and load evidence before any wiping. Counts as assisted.

<!-- entry job-89531 -->
### 27 Dec 18:50 SGT · Assisted a10 submitted

Slurm 89531 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a10.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry multiview-w7-outcome-0 -->
### 27 Dec 18:51 SGT · Multiview pickup

W7-0 toward left, seed 1911. Valid handoff True, load lost at None, credited [].

<!-- entry multiview-wipe-video-w7-0 -->
### 27 Dec 18:51 SGT · Multiview pickup

w7-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w7-0.mp4)

<!-- entry multiview-w7-outcome-2 -->
### 27 Dec 18:51 SGT · Multiview pickup

W7-2 toward right, seed 1911. Valid handoff True, load lost at None, credited [].

<!-- entry multiview-wipe-video-w7-2 -->
### 27 Dec 18:51 SGT · Multiview pickup

w7-2 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w7-2.mp4)

<!-- entry multiview-wipe-video-w7-1 -->
### 27 Dec 18:52 SGT · Multiview pickup

w7-1 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w7-1.mp4)

<!-- entry multiview-w7-outcome-1 -->
### 27 Dec 18:52 SGT · Multiview pickup

W7-1 toward left, seed 1912. Valid handoff True, load lost at None, credited [].

<!-- entry multiview-w7-outcome-3 -->
### 27 Dec 18:52 SGT · Multiview pickup

W7-3 toward right, seed 1912. Valid handoff True, load lost at None, credited [].

<!-- entry multiview-wipe-video-w7-3 -->
### 27 Dec 18:52 SGT · Multiview pickup

w7-3 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w7-3.mp4)

<!-- entry multiview-w7-finish -->
### 27 Dec 18:53 SGT · Multiview pickup

Completed the assisted offset comparison. Review camera and load before selecting any controller. [Measured contacts](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-floor.md)

<!-- entry multiview-floor-corrected -->
### 27 Dec 18:54 SGT · Multiview pickup

W8 job 89552 uses up to 1 free GPU slots. W7 had an invalid height limiter. W8 uses wrist and command in the same base frame and limits descent without adding upward commands. W6-0 shows the elevated center under the gripper. Job 89465 estimated left and right working regions around it from 135 and 126 training segments. Limit descent to the demonstration median of 7.89 mm per update and stop pushing down when the measured hand lags or the grip changes. Two seeds, one source grip and two side targets. No score or object coordinates reach the controller.

<!-- entry multiview-w7-excluded -->
### 27 Dec 18:54 SGT · Multiview pickup

I excluded all four W7 results. The 32 mm frame offset sent a positive height correction repeatedly and produced a false impression of successful retention. Recomputing the descent limit in the command frame and clipping at zero passed 782 recorded updates over all four trajectories. A runtime test is still required.

<!-- entry multiview-C50-motion0 -->
### 27 Dec 18:54 SGT · Multiview pickup

C50 motion0 had 6 stable lids, 2 carries and 1 placements across 8 starts with 0 premature permissions.

<!-- entry multiview-C50-motion4 -->
### 27 Dec 18:54 SGT · Multiview pickup

C50 motion4 had 4 stable lids, 1 carries and 0 placements across 8 starts with 0 premature permissions.

<!-- entry multiview-w8-parallel -->
### 27 Dec 18:54 SGT · Multiview pickup

The next slot freed up. Increased W8 from one to two workers under the shared eight-GPU cap.

<!-- entry summary-guardedC50 -->
### 27 Dec 18:54 SGT · guardedC50 results

Trials 16 | Stable lid 10 | Pickup permit 7 | Right close 6 | 1 cm 4 | Carry 3 | Release 1 | Box point 2 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/0-89437/summary.json) | 7364 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/1-89438/summary.json) | 6396 | mv-paired E2 F3 extra views + dual-center-fit | 9.56 | 40.88 | — | — | — | — | — | — | vetoes 15 |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/2-89455/summary.json) | 4204 | mv-paired E2 F3 extra views + dual-center-fit | 12.28 | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/3-89457/summary.json) | 3609 | mv-paired E2 F3 extra views + dual-center-fit | 15.2 | 27.7 | 26.88 | — | — | — | — | — | loss detected |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/4-89511/summary.json) | 3190 | mv-paired E2 F3 extra views + dual-center-fit | 8.4 | 13.78 | 14.24 | 21.60 | 22.7 | — | — | — | vetoes 9 |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/5-89514/summary.json) | 5314 | mv-paired E2 F3 extra views + dual-center-fit | 19.02 | — | — | — | — | — | — | — | vetoes 4 |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/6-89530/summary.json) | 2684 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/7-89358/summary.json) | 3548 | mv-paired E2 F3 extra views + dual-center-fit | 10.2 | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/8-89437/summary.json) | 7364 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/9-89438/summary.json) | 6396 | mv-paired E2 F3 extra views + dual-center-fit | 10.62 | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/10-89455/summary.json) | 4204 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/11-89457/summary.json) | 3609 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/12-89511/summary.json) | 3190 | mv-paired E2 F3 extra views + dual-center-fit | 12.78 | 34.62 | 35.28 | — | 42.4 | — | — | — | vetoes 1 |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/13-89514/summary.json) | 5314 | mv-paired E2 F3 extra views + dual-center-fit | 14.84 | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/14-89530/summary.json) | 2684 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC50/15-89358/summary.json) | 3548 | mv-paired E2 F3 extra views + dual-center-fit | 15.24 | — | — | — | — | — | — | — | — |

<!-- entry multiview-a10-result-0 -->
### 27 Dec 18:56 SGT · Multiview pickup

A10-0 assisted after 3190 release. Valid start True, early False, grip tick 1380, result no point.

<!-- entry multiview-c50-architecture -->
### 27 Dec 18:56 SGT · Multiview pickup

Keep the absolute wrist opener with history as a candidate for the integrated sequence. C50 same eight starts, stable 6 vs 4, carry 2 vs 1, packed 1 vs 0 and no early permits. The second round tied on stable lids. Better relative XYZ error offline did not improve opening. Film 3190 confirms release before seating. Left-hand handle contact needs separate verification. [Six-stage plan](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-final-plan.md)

<!-- entry multiview-refine-guardedC44 -->
### 27 Dec 18:56 SGT · Multiview pickup

guardedC44 job 89556. Compare spatial and four-head mean on eight new starts with the same pickup predictor, carrier and camera checks. Keep sponge disabled during interlock review. The comparison leaves GPU capacity for new skills. Starts [9479, 7977, 8870, 7730, 8397, 8889, 9209, 8323].

<!-- entry video-GalBot-release-a10-0 -->
### 27 Dec 18:56 SGT · Camera evidence

[GalBot-release-a10-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a10-0.mp4) · Assisted start

<!-- entry video-GalBot-release-a10-1 -->
### 27 Dec 18:56 SGT · Camera evidence

[GalBot-release-a10-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a10-1.mp4) · Assisted start

<!-- entry job-89556 -->
### 27 Dec 18:56 SGT · guardedC44 submitted

Slurm 89556 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry multiview-a10-result-1 -->
### 27 Dec 18:56 SGT · Multiview pickup

A10-1 assisted after 3190 release. Valid start True, early False, grip tick None, result no point.

<!-- entry multiview-c44-parallel -->
### 27 Dec 18:56 SGT · Multiview pickup

A10 completed. Use two GPUs for the C44 autonomous comparison and two for W8. Four other account slots are in use.

<!-- entry multiview-sponge-clip-a10-0 -->
### 27 Dec 18:56 SGT · Multiview pickup

A10-0 used aligned-central after a recorded release on scene 3190. The sensor check gave no point. [Head and wrist clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-a10-0.mp4)

<!-- entry multiview-w8-outcome-0 -->
### 27 Dec 19:00 SGT · Multiview pickup

W8-0 toward left, seed 1911. Valid handoff True, load lost at None, credited [].

<!-- entry multiview-wipe-video-w8-0 -->
### 27 Dec 19:00 SGT · Multiview pickup

w8-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w8-0.mp4)

<!-- entry multiview-w8-outcome-1 -->
### 27 Dec 19:00 SGT · Multiview pickup

W8-1 toward left, seed 1912. Valid handoff True, load lost at 2520, credited [].

<!-- entry multiview-w8-outcome-2 -->
### 27 Dec 19:00 SGT · Multiview pickup

W8-2 toward right, seed 1911. Valid handoff True, load lost at None, credited [].

<!-- entry multiview-wipe-video-w8-1 -->
### 27 Dec 19:00 SGT · Multiview pickup

w8-1 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2520. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w8-1.mp4)

<!-- entry multiview-wipe-video-w8-2 -->
### 27 Dec 19:00 SGT · Multiview pickup

w8-2 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w8-2.mp4)

<!-- entry multiview-a11-angle -->
### 27 Dec 19:00 SGT · Multiview pickup

Job 89587. The failed grasp on 3190 had a wrist image angle of −35 degrees, versus −3 and +3 on two earlier grips. Fit a late yaw correction using the measurable angle and joint feedback on two subsets of 703 training episodes. Validated on 45 other episodes. Keep the old grasp gate and require the wrist angle to be within the 90th percentile of training error. Compare 3190 and 6361 with both seeds after replay through release. No angle adjustment in the from-reset tests.

<!-- entry multiview-w8-outcome-3 -->
### 27 Dec 19:00 SGT · Multiview pickup

W8-3 toward right, seed 1912. Valid handoff True, load lost at None, credited [].

<!-- entry multiview-wipe-video-w8-3 -->
### 27 Dec 19:00 SGT · Multiview pickup

w8-3 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w8-3.mp4)

<!-- entry job-89587 -->
### 27 Dec 19:00 SGT · Assisted a11 submitted

Slurm 89587 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a11.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry video-GalBot-guardedC44-0 -->
### 27 Dec 19:01 SGT · Camera evidence

[GalBot-guardedC44-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC44-0.mp4) · Autonomous preview

<!-- entry multiview-w8-finish -->
### 27 Dec 19:01 SGT · Multiview pickup

Completed the assisted offset comparison. Review camera and load before selecting any controller. [Measured contacts](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-corrected-floor.md)

<!-- entry video-GalBot-release-C44-0 -->
### 27 Dec 19:01 SGT · Camera evidence

[GalBot-release-C44-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C44-0.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC44-9 -->
### 27 Dec 19:01 SGT · Camera evidence

[GalBot-guardedC44-9.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC44-9.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C44-9 -->
### 27 Dec 19:01 SGT · Camera evidence

[GalBot-release-C44-9.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C44-9.mp4) · Autonomous preview

<!-- entry multiview-C44-0-9479 -->
### 27 Dec 19:02 SGT · Multiview pickup

C44-0-9479 reached stable placement from reset using the multiview future predictor, camera checks and the carry controller with rim feedback. Lid stable at 9.76 s, pickup allowed at 10.96 s, close at 13.36 s, part raised at 14.08 s, release at 20.08 s and stable box event at 21.22 s. The single right closure lasted to release. No sponge phase in this test. [Continuous video at 2x](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-autonomous-C44-0-9479.mp4)

<!-- entry multiview-w8-analysis -->
### 27 Dec 19:02 SGT · Multiview pickup

All four W8 assisted trials passed the grip handoff on 6361. Three held to the end. W8-1 lost load after 19.04 s. No face was credited. Under full descent, the estimated tip remained at least 153–175 mm above the unadjusted numeric target. Demonstrations give low targets in base coordinates so the world target needs the measured base offset, about 32 mm on this scene. Even after conversion a large gap remains. The initial wrist direction differed from the working directions by about 35 and 48 degrees. W9 tests pivoting around the sponge. The offline replay check passed 1,228 updates across the four runs with finite rotations and bounded motion. [Transfer clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w8-0.mp4)

<!-- entry multiview-c44-9479 -->
### 27 Dec 19:02 SGT · Multiview pickup

The independent spatial opener packed on 9479. Permission 10.96 s after stable lid at 9.76 s, first close 13.36 s, release 20.08 s and stable box at 21.22 s. The other opener only lifted the lid. No claims about the rest of this batch. [Camera footage](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-autonomous-C44-0-9479.mp4)

<!-- entry multiview-status-v2 -->
### 27 Dec 19:03 SGT · Multiview pickup

The hourly report now sorts assisted batches numerically. Both reports mark W7 excluded and distinguish the right and left targets and seeds. Restarted only the report processes in Zellij. The live jobs continued independently.

<!-- entry video-GalBot-release-a11-0 -->
### 27 Dec 19:04 SGT · Camera evidence

[GalBot-release-a11-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a11-0.mp4) · Assisted start

<!-- entry multiview-a11-result-0 -->
### 27 Dec 19:04 SGT · Multiview pickup

A11-0 start 3190 seed 1911. Valid release True, early False, corrections 211, close None, outcome no point.

<!-- entry multiview-a11-result-1 -->
### 27 Dec 19:04 SGT · Multiview pickup

A11-1 start 6361 seed 1911. Valid release True, early False, corrections 50, close None, outcome no point.

<!-- entry multiview-a11-result-2 -->
### 27 Dec 19:04 SGT · Multiview pickup

A11-2 start 3190 seed 1912. Valid release True, early False, corrections 210, close None, outcome no point.

<!-- entry multiview-pivot-submit -->
### 27 Dec 19:04 SGT · Multiview pickup

W9 job 89593. Compare retained pickup orientation against the low-work wrist direction fitted on 126 demonstration segments on the right. Match seeds and keep the rate and lag checks. Both arms convert demonstration tip height from the base to world coordinates before testing the gap. Conditions 0 and 1 keep the grasp angle, 2 and 3 pivot about the tip. Compare within W9 to isolate angle.

<!-- entry multiview-a11-result-3 -->
### 27 Dec 19:04 SGT · Multiview pickup

A11-3 start 6361 seed 1912. Valid release True, early False, corrections 51, close None, outcome no point.

<!-- entry video-GalBot-release-a11-1 -->
### 27 Dec 19:04 SGT · Camera evidence

[GalBot-release-a11-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a11-1.mp4) · Assisted start

<!-- entry video-GalBot-release-a11-2 -->
### 27 Dec 19:04 SGT · Camera evidence

[GalBot-release-a11-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a11-2.mp4) · Assisted start

<!-- entry video-GalBot-release-a11-3 -->
### 27 Dec 19:05 SGT · Camera evidence

[GalBot-release-a11-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a11-3.mp4) · Assisted start

<!-- entry multiview-a11-reject -->
### 27 Dec 19:06 SGT · Multiview pickup

Reject the wrist angle controller. It made 210–211 updates on 3190 and 50–51 on 6361, with zero closes across four valid assisted starts. Offline median angle error improved by under 0.1 degrees and tail error worsened. The two recorded good-grip checks did not predict live behavior. Use the previous alignment for the next integrated test.

<!-- entry multiview-c51-plan -->
### 27 Dec 19:06 SGT · Multiview pickup

C51 will compare from reset on two groups with the original sponge interlock. Repeat positions 3190, 9479, 6361 and 6619 plus four fresh positions sampled from unused IDs below 5900. Avoided interference with the frozen C43–48 draw. Reserve two workers after W9 completes. Each model receives the same eight starts, and the earlier wrist correction stays off.

<!-- entry multiview-double-clip -->
### 27 Dec 19:07 SGT · Multiview pickup

[Two autonomous placements](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-two-placements.mp4) side by side from reset at twice normal speed. Times are simulator events, except the two command labels for gripper close and release. Different initial scenes. These are selected examples, unsuitable for comparing rates.

<!-- entry multiview-w9-outcome-0 -->
### 27 Dec 19:10 SGT · Multiview pickup

W9-0 toward right, pivot False, seed 1911. Valid handoff True, load lost at None, credited [].

<!-- entry multiview-w9-outcome-1 -->
### 27 Dec 19:10 SGT · Multiview pickup

W9-1 toward right, pivot False, seed 1912. Valid handoff True, load lost at None, credited [].

<!-- entry multiview-w9-outcome-2 -->
### 27 Dec 19:10 SGT · Multiview pickup

W9-2 toward right, pivot True, seed 1911. Valid handoff True, load lost at 2540, credited ['4b_wipe_floor'].

<!-- entry multiview-wipe-video-w9-0 -->
### 27 Dec 19:10 SGT · Multiview pickup

w9-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w9-0.mp4)

<!-- entry multiview-wipe-video-w9-1 -->
### 27 Dec 19:10 SGT · Multiview pickup

w9-1 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w9-1.mp4)

<!-- entry multiview-wipe-video-w9-2 -->
### 27 Dec 19:10 SGT · Multiview pickup

w9-2 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2540. Credited surfaces after live control began and before any loss 1/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w9-2.mp4)

<!-- entry multiview-w9-retry -->
### 27 Dec 19:11 SGT · Multiview pickup

W9-3 stopped producing observations at tick 2184 for over two minutes. The simulator was running but idle on the GPU. Keep its incomplete records out of the comparison. Resubmitted only trial 3 as job 89602 on a different worker. The completed W9-1 on its original worker is preserved.

<!-- entry monitor-45cc709db812c8a653eb -->
### 27 Dec 19:11 SGT · Supervisor record

27 Dec 19:11 SGT · An assisted wrist-angle pair failed. Inspect W9 logs before counting any missing trials.

<!-- entry multiview-w10-dwell -->
### 27 Dec 19:12 SGT · Multiview pickup

W10 job 89609 uses one free GPU. Two different recorded sponge grips on the same scene. W9-2 confirmed a floor contact at 50.26 s while the grip was loaded. The finger reading first exceeded the loaded interval at 50.56 s. Loss confirmed at 50.80 s. Discard the 51.04 s wall award. W10 preserves the tilt and uses wrist lag plus grip deformation to reduce downward pressure and stop lateral motion. On the recorded W9-2 state, it first engaged at 49.84 s. No contact sensor, object pose or score is available to the controller. [W9 footage](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w9-2.mp4)

<!-- entry multiview-w9-outcome-3 -->
### 27 Dec 19:16 SGT · Multiview pickup

W9-3 toward right, pivot True, seed 1912. Valid handoff True, load lost at 2684, credited ['4b_wipe_floor'].

<!-- entry multiview-wipe-video-w9-3 -->
### 27 Dec 19:16 SGT · Multiview pickup

w9-3 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2684. Credited surfaces after live control began and before any loss 1/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w9-3.mp4)

<!-- entry multiview-w9-finish -->
### 27 Dec 19:16 SGT · Multiview pickup

Completed the assisted angle comparison. Review camera and load before selecting any controller. [Measured contacts](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pivot.md)

<!-- entry multiview-c51-start -->
### 27 Dec 19:16 SGT · Multiview pickup

C51 job 89618 reconnects the original sponge approach after live seating verification. Compare spatial and absolute-history openers in two groups, each on two previously packed and two fresh starts. No recorded actions. Preserve the same 58 second limit and guards as C42. Exclude this practice set from the C43 to C48 comparison. [Tracker](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-integrated.md)

<!-- entry multiview-w9-final -->
### 27 Dec 19:17 SGT · Multiview pickup

W9 completed with one retry after the stalled simulator. Matched on one assisted grip and two base training seeds. Both pivot trials credited the floor while loaded, versus neither fixed-angle trial. Both fixed-angle trials kept the sponge, both pivots eventually lost it. On the retry, floor at 50.34 s, first out-of-range finger reading 53.44 s, confirmed loss 53.68 s. [Second recording](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w9-3.mp4)

<!-- entry multiview-refine-guardedC44-fusion2 -->
### 27 Dec 19:17 SGT · Multiview pickup

guardedC44 Spatial on eight starts. Stable lids 5, carries 1, placements 1, early permissions 0.

<!-- entry multiview-refine-guardedC44-blend2 -->
### 27 Dec 19:17 SGT · Multiview pickup

guardedC44 Four-head mean on eight starts. Stable lids 3, carries 1, placements 0, early permissions 0.

<!-- entry job-89618 -->
### 27 Dec 19:16 SGT · guardedC51 submitted

Slurm 89618 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51) · 16 trial settings · mv-paired · Next grasp enabled

<!-- entry summary-guardedC44 -->
### 27 Dec 19:16 SGT · guardedC44 results

Trials 16 | Stable lid 8 | Pickup permit 5 | Right close 4 | 1 cm 2 | Carry 2 | Release 2 | Box point 1 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/0-89557/summary.json) | 9479 | mv-paired E2 F3 extra views + dual-center-fit | 9.76 | 14.08 | 14.48 | 20.08 | 21.22 | — | — | — | vetoes 1 |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/1-89558/summary.json) | 7977 | mv-paired E2 F3 extra views + dual-center-fit | 7.58 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/2-89590/summary.json) | 8870 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/3-89591/summary.json) | 7730 | mv-paired E2 F3 extra views + dual-center-fit | 9.48 | — | — | — | — | — | — | — | vetoes 2 |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/4-89595/summary.json) | 8397 | mv-paired E2 F3 extra views + dual-center-fit | 17.02 | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/5-89596/summary.json) | 8889 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/6-89603/summary.json) | 9209 | mv-paired E2 F3 extra views + dual-center-fit | 12.22 | — | — | — | — | — | — | — | vetoes 262 |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/7-89556/summary.json) | 8323 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/8-89557/summary.json) | 9479 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/9-89558/summary.json) | 7977 | mv-paired E2 F3 extra views + dual-center-fit | 9.2 | 28.34 | 28.88 | 37.12 | — | — | — | — | vetoes 10, no box point |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/10-89590/summary.json) | 8870 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/11-89591/summary.json) | 7730 | mv-paired E2 F3 extra views + dual-center-fit | 10.52 | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/12-89595/summary.json) | 8397 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/13-89596/summary.json) | 8889 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/14-89603/summary.json) | 9209 | mv-paired E2 F3 extra views + dual-center-fit | 9.5 | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC44/15-89556/summary.json) | 8323 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-c51-up-3 -->
### 27 Dec 19:17 SGT · Multiview pickup

C44 ended. Increased the C51 worker limit to 3 inside the eight-GPU shared account limit. The next comparison waits for the integrated array to finish.

<!-- entry multiview-w10-check-0 -->
### 27 Dec 19:17 SGT · Multiview pickup

W10-0 valid True, held False, feedback update 238, trusted contacts ['4b_wipe_floor'].

<!-- entry multiview-wipe-video-w10-0 -->
### 27 Dec 19:17 SGT · Multiview pickup

w10-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2572. Credited surfaces after live control began and before any loss 1/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w10-0.mp4)

<!-- entry multiview-c51-up-4 -->
### 27 Dec 19:18 SGT · Multiview pickup

C44 ended. Increased the C51 worker limit to 4 inside the eight-GPU shared account limit. The next comparison waits for the integrated array to finish.

<!-- entry multiview-w10-check-1 -->
### 27 Dec 19:18 SGT · Multiview pickup

W10-1 valid True, held False, feedback update None, trusted contacts [].

<!-- entry multiview-wipe-video-w10-1 -->
### 27 Dec 19:18 SGT · Multiview pickup

w10-1 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1820. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w10-1.mp4)

<!-- entry multiview-w10-final -->
### 27 Dec 19:18 SGT · Multiview pickup

One of two W10 handoffs produced a floor point and neither remained loaded through the end. W10-0 pressure estimate at 50.40 s, score at 50.80 s, finger opened beyond the loaded range at 51.20 s. W10-1 lost the second recorded grip 1.28 s into live control. Automatic pressure relief did not demonstrate retention. [Check the two outcomes](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-dwell.md)

<!-- entry multiview-c43c44-recheck -->
### 27 Dec 19:18 SGT · Multiview pickup

C43 and C44 compare spatial with averaging on the same 16 starts. Stable openings were 2 vs 2 and 5 vs 3. Placement was 0 vs 0 and 1 vs 0. Keep the spatial model ahead of averaging pending the remaining batches. Do not combine with the C51 repeat positions.

<!-- entry video-GalBot-guardedC51-11 -->
### 27 Dec 19:24 SGT · Camera evidence

[GalBot-guardedC51-11.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC51-11.mp4) · Autonomous preview

<!-- entry multiview-c52-launch -->
### 27 Dec 19:26 SGT · Multiview pickup

C52 job 89644. Scene IDs reproduce the initial robot state but not the camera background. Only one of four C49 hand pairs matched on the floor band. Repeat the aligned and hand-forecast policies twice more per position using the original settings. Use the same four slots after each corresponding C51 worker finishes. All outcomes included. Within a start and background use chronological pairing by repeat index, without selecting successes.

<!-- entry job-89644 -->
### 27 Dec 19:26 SGT · guardedC52 submitted

Slurm 89644 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry multiview-render-mismatch -->
### 27 Dec 19:27 SGT · Multiview pickup

The original seed-only comparison was incomplete. On 3190 and 9479 the first joint, end-effector, gripper and prior-action readings were identical on repeat. First camera grid brightness differed and maximum wheel-command differences were 0.163 and 0.193. Only 1/4 C49 hand pairs and 3/8 C50 wrist pairs also matched the visual grouping. C50 had stable lids 3 vs 2 in that subset and no placement on either side. Treat all results as descriptive. [Camera controls](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-render-audit.md)

<!-- entry video-GalBot-guardedC51-12 -->
### 27 Dec 19:29 SGT · Camera evidence

[GalBot-guardedC51-12.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC51-12.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC51-5 -->
### 27 Dec 19:29 SGT · Camera evidence

[GalBot-guardedC51-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC51-5.mp4) · Autonomous preview

<!-- entry multiview-c51-fusion2-True -->
### 27 Dec 19:30 SGT · Multiview pickup

C51 fusion2, fresh True. Four starts, stable lids 1, packed 1, sponge permissions 0, closes 0, early False. See [grip tests](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-integrated.md).

<!-- entry multiview-c51-fusion2-False -->
### 27 Dec 19:30 SGT · Multiview pickup

C51 fusion2, fresh False. Four starts, stable lids 1, packed 0, sponge permissions 0, closes 0, early False. See [grip tests](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-integrated.md).

<!-- entry multiview-c51-motion0-True -->
### 27 Dec 19:30 SGT · Multiview pickup

C51 motion0, fresh True. Four starts, stable lids 1, packed 0, sponge permissions 0, closes 0, early False. See [grip tests](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-integrated.md).

<!-- entry multiview-c51-motion0-False -->
### 27 Dec 19:30 SGT · Multiview pickup

C51 motion0, fresh False. Four starts, stable lids 3, packed 0, sponge permissions 0, closes 0, early False. See [grip tests](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-integrated.md).

<!-- entry summary-guardedC51 -->
### 27 Dec 19:30 SGT · guardedC51 results

Trials 16 | Stable lid 6 | Pickup permit 5 | Right close 5 | 1 cm 5 | Carry 4 | Release 1 | Box point 1 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/0-89619/summary.json) | 3190 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/1-89620/summary.json) | 9479 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/2-89627/summary.json) | 2124 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/3-89631/summary.json) | 3414 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/4-89639/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/5-89640/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 10.1 | 14.18 | 14.64 | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/6-89642/summary.json) | 3937 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/7-89618/summary.json) | 4638 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 10.44 | 20.24 | 37.04 | 41.92 | 43.04 | — | — | — | vetoes 2 |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/8-89619/summary.json) | 3190 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 11.44 | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/9-89620/summary.json) | 9479 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/10-89627/summary.json) | 2124 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/11-89631/summary.json) | 3414 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 8.52 | 35.18 | 35.44 | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/12-89639/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 10.8 | 20.16 | 20.64 | — | — | — | — | — | vetoes 4 |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/13-89640/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 12.24 | 18.22 | — | — | — | — | — | — | vetoes 5 |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/14-89642/summary.json) | 3937 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC51/15-89618/summary.json) | 4638 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |

<!-- entry video-GalBot-release-C51-7 -->
### 27 Dec 19:30 SGT · Camera evidence

[GalBot-release-C51-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C51-7.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC51-7 -->
### 27 Dec 19:30 SGT · Camera evidence

[GalBot-guardedC51-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC51-7.mp4) · Autonomous preview

<!-- entry multiview-c51-recover -->
### 27 Dec 19:32 SGT · Multiview pickup

The single-grip video check correctly rejected C51-7 as a single grasp. The trace has two closures. I checked the recovery separately. On fresh scene 4638 the first close at 19.84 s lifted briefly and came back empty. It opened at 25.88 s, closed again at 34.80 s, carried under load at 37.04 s and released at 41.92 s. Stable box at 43.04 s. No next permission before 58 s. [Recovery footage](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-recovery-4638.mp4)

<!-- entry multiview-c51-integrated-result -->
### 27 Dec 19:34 SGT · Multiview pickup

C51 tested 8 repeat-position and 8 fresh-position previews. One fresh placement, zero sponge permissions and zero early permissions. Spatial had 2 settled lids and 1 placement. History had 4 settled lids and no placement. Both had 2 carry handoffs. The system needs more reliable opening and camera confirmation.

<!-- entry multiview-seat-recheck-full -->
### 27 Dec 19:34 SGT · Multiview pickup

The placement check requires a visible sponge marker. On 4638 this yielded zero usable windows. Rotated marker detection recovered 196 views without confirming placement. Across 24 recorded releases replaying up to 16 seconds of detector inputs, original confirmation identified 5/13 with 2 invalid or early triggers, rotated found 7/13 with 3. The other-tray template found 8/13 with 5 and 7/13 with 5 at two existing thresholds. Keep the looser checks disabled. The replay tests evaluate only the visual detector. [Paired results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-other-seat.md)

<!-- entry multiview-seat-plan -->
### 27 Dec 19:34 SGT · Multiview pickup

Screen a learned seated-part check once using two random fits with all recordings of the evaluated scene removed from training. Use only post-release RGB and measured joints for predictions. Use earlier release outcomes as weak training labels. Report abstentions, valid detections and incorrect approvals on every recording. Do not use a check with false positives to advance the robot.

<!-- entry multiview-seat-learned-2 -->
### 27 Dec 19:35 SGT · Multiview pickup

On 24 recorded releases in 19 scenes with each evaluated scene removed completely, fit 3401 recognized 3 of 13 valid placements and made 3 incorrect approvals. Fit 3402 recognized 2 and made 2 incorrect approvals. Both abstained on 4638. Reject both. The test set is now development data. Obtain fresh verified releases and difficult negatives for the next box detector. [Measurements](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-seat-learning.md)

<!-- entry multiview-w11-dwell -->
### 27 Dec 19:38 SGT · Multiview pickup

W11 job 89677 starts as C52 workers 4 and 5 finish. Compare pressure relief alone with the same controller returning to the previous clearance after eight consecutive compression observations under load. On the W10-0 recording this condition first held at tick 2548, after the recorded floor contact and before slip. A simulated break in the readings suppressed it. Two seeds on the same recorded grip. No simulator event enters control. A credit without retained load cannot advance to a wall.

<!-- entry multiview-c52-check -->
### 27 Dec 19:41 SGT · Multiview pickup

Finished 16 C52 hand tests. Combined C49 and C52 by attempts, stable lids, permission and placement. Aligned [12, 0, 0, 0]. Forecast [12, 1, 0, 0]. Same appearance groups [10, 0, 0, 0] vs [10, 1, 0, 0]. Four distinct starts only. [Video appearance comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hands-final.md)

<!-- entry summary-guardedC52 -->
### 27 Dec 19:41 SGT · guardedC52 results

Trials 16 | Stable lid 0 | Pickup permit 0 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/0-89645/summary.json) | 3459 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/1-89646/summary.json) | 6498 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/2-89647/summary.json) | 8320 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/3-89644/summary.json) | 9183 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/4-89645/summary.json) | 3459 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/5-89646/summary.json) | 6498 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/6-89647/summary.json) | 8320 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/7-89644/summary.json) | 9183 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/8-89645/summary.json) | 3459 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/9-89646/summary.json) | 6498 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/10-89647/summary.json) | 8320 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/11-89644/summary.json) | 9183 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/12-89645/summary.json) | 3459 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/13-89646/summary.json) | 6498 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/14-89647/summary.json) | 8320 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC52/15-89644/summary.json) | 9183 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-refine-guardedC45 -->
### 27 Dec 19:42 SGT · Multiview pickup

guardedC45 job 89709. Compare spatial and four-head mean on eight new starts with the same pickup predictor, carrier and camera checks. Keep sponge disabled during interlock review. The comparison leaves GPU capacity for new skills. Starts [8409, 9940, 9133, 8055, 7974, 9771, 8667, 9169].

<!-- entry multiview-capacity-45-2 -->
### 27 Dec 19:42 SGT · Multiview pickup

Scale the C45 robustness comparison to 2 available GPUs as slots return. Preserve the shared account limit.

<!-- entry job-89709 -->
### 27 Dec 19:42 SGT · guardedC45 submitted

Slurm 89709 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45) · 16 trial settings · mv-paired · Next grasp disabled

<!-- entry multiview-hand-verdict -->
### 27 Dec 19:42 SGT · Multiview pickup

Do not add the SuperSONIC-inspired head to the integrated controller. C52 repeats gave 0 stable openings in 8 attempts each. Combined C49 plus C52 are 1/12 vs 0/12 and appearance-matched subset 1/10 vs 0/10, only four distinct positions. Neither reached permission. This closes the auxiliary hand question for the present configuration. [Raw comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hands-final.md)

<!-- entry multiview-w11-check-0 -->
### 27 Dec 19:45 SGT · Multiview pickup

W11-0 valid True, held False, feedback update 235, withdrawal None, trusted contacts ['4b_wipe_floor'].

<!-- entry multiview-wipe-video-w11-0 -->
### 27 Dec 19:45 SGT · Multiview pickup

w11-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2560. Credited surfaces after live control began and before any loss 1/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w11-0.mp4)

<!-- entry multiview-w11-check-2 -->
### 27 Dec 19:45 SGT · Multiview pickup

W11-2 valid True, held False, feedback update 234, withdrawal None, trusted contacts ['4b_wipe_floor'].

<!-- entry multiview-wipe-video-w11-2 -->
### 27 Dec 19:45 SGT · Multiview pickup

w11-2 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2544. Credited surfaces after live control began and before any loss 1/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w11-2.mp4)

<!-- entry multiview-w11-check-1 -->
### 27 Dec 19:46 SGT · Multiview pickup

W11-1 valid True, held False, feedback update 231, withdrawal None, trusted contacts ['4b_wipe_floor'].

<!-- entry multiview-wipe-video-w11-1 -->
### 27 Dec 19:46 SGT · Multiview pickup

w11-1 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2552. Credited surfaces after live control began and before any loss 1/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w11-1.mp4)

<!-- entry multiview-capacity-45-4 -->
### 27 Dec 19:46 SGT · Multiview pickup

Scale the C45 robustness comparison to 4 available GPUs as slots return. Preserve the shared account limit.

<!-- entry multiview-w11-check-3 -->
### 27 Dec 19:46 SGT · Multiview pickup

W11-3 valid True, held False, feedback update 230, withdrawal None, trusted contacts ['4b_wipe_floor'].

<!-- entry multiview-wipe-video-w11-3 -->
### 27 Dec 19:46 SGT · Multiview pickup

w11-3 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick 2532. Credited surfaces after live control began and before any loss 1/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w11-3.mp4)

<!-- entry multiview-w12-dwell -->
### 27 Dec 19:47 SGT · Multiview pickup

W12 job 89752 repeats both assisted W11 candidates after shortening the contact estimate to six consecutive positive measurements. This advances the earliest response by 160 ms. The simulator duration requirement and scoring stay unchanged. Both old candidates began slipping before their former eight-sample trigger. Count an early retreat with no floor point as a failure.

<!-- entry multiview-w12-check-0 -->
### 27 Dec 19:53 SGT · Multiview pickup

W12-0 valid True, held True, feedback update 233, withdrawal 238, trusted contacts ['4b_wipe_floor'].

<!-- entry multiview-wipe-video-w12-0 -->
### 27 Dec 19:53 SGT · Multiview pickup

w12-0 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 1/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w12-0.mp4)

<!-- entry multiview-w12-check-1 -->
### 27 Dec 19:53 SGT · Multiview pickup

W12-1 valid True, held True, feedback update 231, withdrawal 236, trusted contacts ['4b_wipe_floor'].

<!-- entry multiview-wipe-video-w12-1 -->
### 27 Dec 19:53 SGT · Multiview pickup

w12-1 started from a7-0-88567. Valid raised sponge at handoff True. Lost grip check at tick None. Credited surfaces after live control began and before any loss 1/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w12-1.mp4)

<!-- entry multiview-w13-transfer -->
### 27 Dec 19:54 SGT · Multiview pickup

W13 job 89766 tests the same two W12 controllers on the other recorded grip A7-4 of scene 6361. This grip slipped during transport on W10. Use only assisted evidence. Stop if the grip fails before contacting the floor. No change to the official scorer.

<!-- entry multiview-floor-held-w12 -->
### 27 Dec 19:54 SGT · Multiview pickup

W11 awarded the floor 4/4 while loaded and lost all four grips. Both withdrawal candidates failed to engage. With six readings, W12 trials 0 and 1 withdrew at 50.40 and 50.24 s. Both earned floor credit and kept the sponge for the rest of the preview. Wrist height rose 458 and 459 mm respectively. Both gripper traces stayed inside the loaded range. The recorded wrist views still show the sponge. Use the earlier withdrawal candidate for further trials. This is one assisted grip repeated twice on scene 6361, with zero credited walls. [Watch](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w12-0.mp4).

<!-- entry multiview-all-task-selection-v2 -->
### 27 Dec 19:54 SGT · Multiview pickup

Use frozen GR00T features where available with the spatial absolute opener, paired three-camera pickup, retained-grip feedback and tray-rim alignment. Keep motion history as a challenger. Disable the hand forecast after the two no-gain repeats. The autonomous test packed once in 16 previews. Separate the next changes into opening alignment, tray seating from both views, and independent sponge grips. Neither installation nor closure is verified live. [Six-stage design, decisions and delivery checks](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-final-plan.md).

<!-- entry multiview-moderate-sampler -->
### 27 Dec 19:56 SGT · Multiview pickup

Two additional opening models trained with a local difficulty sampler. Hold training length and the first 190 steps fixed. Resample three quarters of later windows by intermediate difficulty estimated from the training set alone. At seeds 1701 and 1702 the average left-wrist errors fell by 0.12 and 0.27 mm. Right-wrist error fell by 0.29 mm then rose by 0.26 mm. Keep uniform sampling. This measures prediction on demonstrations. The live sampling curriculum still has only one practice batch. [Measurements](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-recheck.md).

<!-- entry multiview-c53-begin -->
### 27 Dec 19:57 SGT · Multiview pickup

C53 job 89769. In C49 no simultaneous permission was observed. Test paired and direct pickup in two groups of four previous permission scenes with the same spatial opening, sponge approach, and camera checks. Retain the full denominator plus the authorized pairs. No controller is automatically promoted. [Tracker](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-intent-reset.md).

<!-- entry job-89769 -->
### 27 Dec 19:57 SGT · guardedC53 submitted

Slurm 89769 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53) · 16 trial settings · mv-direct, mv-paired · Next grasp enabled

<!-- entry summary-guardedC45 -->
### 27 Dec 19:57 SGT · guardedC45 results

Trials 16 | Stable lid 4 | Pickup permit 3 | Right close 1 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/0-89710/summary.json) | 8409 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/1-89714/summary.json) | 9940 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/2-89747/summary.json) | 9133 | mv-paired E2 F3 extra views + dual-center-fit | 11.08 | — | — | — | — | — | — | — | vetoes 12 |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/3-89749/summary.json) | 8055 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/4-89750/summary.json) | 7974 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/5-89759/summary.json) | 9771 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/6-89764/summary.json) | 8667 | mv-paired E2 F3 extra views + dual-center-fit | 8.0 | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/7-89709/summary.json) | 9169 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/8-89710/summary.json) | 8409 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/9-89714/summary.json) | 9940 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/10-89747/summary.json) | 9133 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/11-89749/summary.json) | 8055 | mv-paired E2 F3 extra views + dual-center-fit | 9.36 | — | — | — | — | — | — | — | vetoes 26 |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/12-89750/summary.json) | 7974 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/13-89759/summary.json) | 9771 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/14-89764/summary.json) | 8667 | mv-paired E2 F3 extra views + dual-center-fit | 9.36 | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC45/15-89709/summary.json) | 9169 | mv-paired E2 F3 extra views + dual-center-fit | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-c53-expand-3 -->
### 27 Dec 19:58 SGT · Multiview pickup

Reassign released capacity to the live paired pickup comparison. C53 can use up to 3 concurrent GPUs within the shared limit.

<!-- entry multiview-refine-guardedC45-fusion2 -->
### 27 Dec 19:58 SGT · Multiview pickup

guardedC45 Spatial on eight starts. Stable lids 2, carries 0, placements 0, early permissions 0.

<!-- entry multiview-refine-guardedC45-blend2 -->
### 27 Dec 19:58 SGT · Multiview pickup

guardedC45 Four-head mean on eight starts. Stable lids 2, carries 0, placements 0, early permissions 0.

<!-- entry multiview-refine-no-gain -->
### 27 Dec 19:58 SGT · Multiview pickup

The combined model placed nothing on 24 starts and had fewer carries and stable lids. End the blend comparison early.

<!-- entry multiview-c53-guard -->
### 27 Dec 19:58 SGT · Multiview pickup

C53 startup failed before simulation on workers running the older experiment list. Register only the exact 16 paired C53 configurations with spatial opening, the existing C51 checks and identical conditions across each pair except pickup training. Rerun the missing trials and exclude all initialization failures from the counts.

<!-- entry multiview-w13-check-0 -->
### 27 Dec 20:00 SGT · Multiview pickup

W13-0 valid True, held False, feedback update None, withdrawal None, trusted contacts [].

<!-- entry multiview-w13-check-1 -->
### 27 Dec 20:00 SGT · Multiview pickup

W13-1 valid True, held False, feedback update None, withdrawal None, trusted contacts [].

<!-- entry multiview-c53-retry -->
### 27 Dec 20:00 SGT · Multiview pickup

Job 89784 retries only pairs 0–4. All ten processes failed at the experiment name check before creating a simulator folder. Same starts, timing, thresholds and model settings. Keep the three remaining pairs on the original job.

<!-- entry multiview-wipe-video-w13-0 -->
### 27 Dec 20:00 SGT · Multiview pickup

w13-0 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1820. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w13-0.mp4)

<!-- entry job-89784 -->
### 27 Dec 20:00 SGT · guardedC53.retry submitted

Slurm 89784 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53) · 16 trial settings · mv-direct, mv-paired · Next grasp enabled

<!-- entry multiview-wipe-video-w13-1 -->
### 27 Dec 20:00 SGT · Multiview pickup

w13-1 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1820. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w13-1.mp4)

<!-- entry multiview-w13-check-travel -->
### 27 Dec 20:02 SGT · Multiview pickup

On the second grasp, both trials confirmed loss after 1.28 s, well before contact. Right wrist horizontal displacement over this period was 151–152 mm in W13 vs 72–73 mm for W12. Rise differed by under 2 mm. Check commanded lateral movement separately. 64 matched offline checks passed with the new 2.84 mm cap on the lateral target while distant. [Wrist frames](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/w13-slip.jpg).

<!-- entry multiview-w14-transfer -->
### 27 Dec 20:05 SGT · Multiview pickup

W14 job 89812 repeats both failed W13 trials. Only change is a wrist XY command limit of 2.84 mm per update during transport away from the chamber. This is the pooled median of the first 16 updates of both W12 trials. Stop after these two. Keep the result separate from from-reset scores. [Monitor](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-transport-limit.md).

<!-- entry video-GalBot-guardedC53-0 -->
### 27 Dec 20:06 SGT · Camera evidence

[GalBot-guardedC53-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC53-0.mp4) · Autonomous preview

<!-- entry multiview-w14-check-0 -->
### 27 Dec 20:10 SGT · Multiview pickup

W14-0 valid True, held False, feedback update None, withdrawal None, trusted contacts [].

<!-- entry multiview-wipe-video-w14-0 -->
### 27 Dec 20:10 SGT · Multiview pickup

w14-0 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1816. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w14-0.mp4)

<!-- entry multiview-w14-check-1 -->
### 27 Dec 20:11 SGT · Multiview pickup

W14-1 valid True, held False, feedback update None, withdrawal None, trusted contacts [].

<!-- entry multiview-wipe-video-w14-1 -->
### 27 Dec 20:11 SGT · Multiview pickup

w14-1 started from a7-4-88571. Valid raised sponge at handoff True. Lost grip check at tick 1816. Credited surfaces after live control began and before any loss 0/5. [Recorded cameras](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-w14-1.mp4)

<!-- entry multiview-c53-timeout -->
### 27 Dec 20:11 SGT · Multiview pickup

Scene 6361, paired pickup trial 9 had a simulator RPC timeout after step 1006. Preserve the partial trace and rerun trial 9 in isolation under job 89826, with the same controller, scene and stopping rules. Report timeout separately from robot failures. Slurm had started all four workers during the last concurrency change, despite returning an error for a finished array index. No further change required.

<!-- entry job-89826 -->
### 27 Dec 20:11 SGT · guardedC53.timeout submitted

Slurm 89826 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53) · 16 trial settings · mv-direct, mv-paired · Next grasp enabled

<!-- entry multiview-w14-stop -->
### 27 Dec 20:12 SGT · Multiview pickup

Both W14 trials lost the assisted grip 1.20 s after handoff, versus 1.28 s without the limit. Actual horizontal movement over the first 1.20 s fell from 141 to 103 mm. Reject the cap. Do not tune speed further from this one grasp. Focus on locating the pad between the fingers and reacquiring a marginal hold after a short lift. [Two-seed outcome](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-transport-limit.md).

<!-- entry video-GalBot-release-C53-4 -->
### 27 Dec 20:16 SGT · Camera evidence

[GalBot-release-C53-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C53-4.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC53-4 -->
### 27 Dec 20:17 SGT · Camera evidence

[GalBot-guardedC53-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC53-4.mp4) · Autonomous preview

<!-- entry multiview-c53-end-Direct -->
### 27 Dec 20:17 SGT · Multiview pickup

Direct across 8 previews had 2 permissions, 2 carries and 1 placements. On the 1 mutually authorized starts it had 1 closes, 1 carries and 1 placements. Early permissions across all previews False. [Details](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-intent-reset.md).

<!-- entry multiview-c53-end-Paired -->
### 27 Dec 20:17 SGT · Multiview pickup

Paired across 8 previews had 3 permissions, 0 carries and 0 placements. On the 1 mutually authorized starts it had 1 closes, 0 carries and 0 placements. Early permissions across all previews False. [Details](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-intent-reset.md).

<!-- entry monitor-929a45e1f469007c0bb2 -->
### 27 Dec 20:17 SGT · Supervisor record

27 Dec 20:17 SGT · Review partial C53 trials before any comparisons.

<!-- entry summary-guardedC53 -->
### 27 Dec 20:17 SGT · guardedC53 results

Trials 16 | Stable lid 8 | Pickup permit 5 | Right close 3 | 1 cm 3 | Carry 2 | Release 1 | Box point 1 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/0-89785/summary.json) | 2963 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 12.0 | 25.54 | 26.00 | — | — | — | — | — | vetoes 17 |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/1-89814/summary.json) | 6361 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 8.7 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/2-89815/summary.json) | 6427 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/3-89820/summary.json) | 6547 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 24.94 | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/4-89784/summary.json) | 6841 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 9.9 | 16.92 | 17.28 | 23.20 | 24.34 | — | — | — | vetoes 3 |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/5-89777/summary.json) | 6619 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/6-89778/summary.json) | 6763 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/7-89769/summary.json) | 7027 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 9.16 | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/8-89785/summary.json) | 2963 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/9-89826/summary.json) | 6361 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 13.86 | — | — | — | — | — | — | — | vetoes 8 |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/10-89815/summary.json) | 6427 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/11-89820/summary.json) | 6547 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/12-89784/summary.json) | 6841 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 9.54 | 43.36 | — | — | — | — | — | — | vetoes 50 |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/13-89777/summary.json) | 6619 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 22.86 | — | — | — | — | — | — | — | vetoes 344 |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/14-89778/summary.json) | 6763 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC53/15-89769/summary.json) | 7027 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |

<!-- entry multiview-c53-shared -->
### 27 Dec 20:19 SGT · Multiview pickup

Job 89845. Only one of eight C53 scenes gave both models permission. Isolate pickup from the opener by using every prior valid C53 permission as an assisted start for both pickup models. Five starts, four scenes. No full-episode scores or automatic promotion. [Table](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-shared-start.md).

<!-- entry monitor-2de73bd31a1b09f3cb2c -->
### 27 Dec 20:19 SGT · Supervisor record

27 Dec 20:19 SGT · Resolved. C53 now has 16 completed previews. The final rerun of trial 9 used the separate job 89826 after a simulator timeout.

<!-- entry multiview-shared-start-dash -->
### 27 Dec 20:20 SGT · Multiview pickup

The two live displays filtered out the new assisted job name. Include ct-shared-start, link the post-run checks, and reload the report processes in Zellij. Simulator workers continue unchanged.

<!-- entry multiview-final-pickup-c53 -->
### 27 Dec 20:21 SGT · Multiview pickup

C53 complete with 16 distinct previews. Direct had two permissions, two carries and one placement. Paired had three permissions, zero carries and no placement. No early permission or sponge permission. Only 6841 gave both a chance. Direct got permission 19.60 s earlier, packed at 24.34 s. The paired lift event preceded finger closure. Prioritize direct in the next integrated build, keeping paired as a comparison and the 4638 recovery checkpoint. Do not infer a general advantage. [Comparison video](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-pickup-6841.mp4).

<!-- entry multiview-c54-scheduled -->
### 27 Dec 20:24 SGT · Multiview pickup

One independent next step after job 89845. Compare direct pickup under both opening models with original approval checks, two groups of four fresh starts. Only start after all assisted handoffs are recorded without an early action. No automatic promotion. [Tracker](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-fresh-direct.md).

<!-- entry multiview-c53-shared-summary -->
### 27 Dec 20:31 SGT · Multiview pickup

Both models received valid opportunities in 4/5 pairs so far. Retained original grasps on those pairs were 3 for direct and 3 for paired. Count recoveries separately. [Full assisted table](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-shared-start.md). No automatic promotion.

<!-- entry multiview-c54-start -->
### 27 Dec 20:31 SGT · Multiview pickup

C54 job 89866 reconnects the original sponge approach after live seating verification. Compare spatial and absolute-history openers with direct pickup in two groups of four fresh positions. No recorded actions. Preserve the same 58 second limit and guards as C42. Exclude this practice set from the C43 to C48 comparison. [Tracker](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-fresh-direct.md)

<!-- entry job-89866 -->
### 27 Dec 20:31 SGT · guardedC54 submitted

Slurm 89866 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54) · 16 trial settings · mv-direct · Next grasp enabled

<!-- entry multiview-pickup-final-shared -->
### 27 Dec 20:31 SGT · Multiview pickup

All ten assisted previews were valid. Four starts gave both policies permission. Both retained the part in three of those four. The second 6841 start blocked direct and neither retained the part. No general JEPA benefit established. Use direct for the autonomous test on new positions because it reached carry twice and packed once during C53. Keep the paired checkpoint available. [Interpretation](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-shared-start.md).

<!-- entry multiview-c54-cap-6 -->
### 27 Dec 20:31 SGT · Multiview pickup

Other account slots have freed up. Allow up to 6 paired C54 GPU workers, subject to the cluster scheduler. No new trials, thresholds or model changes.

<!-- entry video-GalBot-guardedC54-10 -->
### 27 Dec 20:37 SGT · Camera evidence

[GalBot-guardedC54-10.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC54-10.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C54-10 -->
### 27 Dec 20:37 SGT · Camera evidence

[GalBot-release-C54-10.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C54-10.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC54-6 -->
### 27 Dec 20:42 SGT · Camera evidence

[GalBot-guardedC54-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC54-6.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C54-6 -->
### 27 Dec 20:42 SGT · Camera evidence

[GalBot-release-C54-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C54-6.mp4) · Autonomous preview

<!-- entry multiview-c54-fusion2-1 -->
### 27 Dec 20:43 SGT · Multiview pickup

C54 fusion2, group 1. Four starts, stable lids 2, packed 0, sponge permissions 0, closes 0, early False. See [grip tests](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-fresh-direct.md).

<!-- entry multiview-c54-fusion2-2 -->
### 27 Dec 20:43 SGT · Multiview pickup

C54 fusion2, group 2. Four starts, stable lids 1, packed 0, sponge permissions 0, closes 0, early False. See [grip tests](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-fresh-direct.md).

<!-- entry multiview-c54-motion0-1 -->
### 27 Dec 20:43 SGT · Multiview pickup

C54 motion0, group 1. Four starts, stable lids 1, packed 1, sponge permissions 0, closes 0, early False. See [grip tests](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-fresh-direct.md).

<!-- entry multiview-c54-motion0-2 -->
### 27 Dec 20:43 SGT · Multiview pickup

C54 motion0, group 2. Four starts, stable lids 3, packed 0, sponge permissions 0, closes 0, early False. See [grip tests](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-fresh-direct.md).

<!-- entry summary-guardedC54 -->
### 27 Dec 20:43 SGT · guardedC54 results

Trials 16 | Stable lid 7 | Pickup permit 4 | Right close 4 | 1 cm 3 | Carry 2 | Release 2 | Box point 1 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/0-89867/summary.json) | 1603 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/1-89868/summary.json) | 5637 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/2-89869/summary.json) | 3478 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 9.8 | — | — | — | — | — | — | — | vetoes 4 |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/3-89871/summary.json) | 5620 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 14.0 | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/4-89872/summary.json) | 2717 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/5-89879/summary.json) | 2982 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/6-89880/summary.json) | 4889 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 10.82 | 14.98 | 15.28 | 20.40 | — | — | — | — | vetoes 1, no box point |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/7-89866/summary.json) | 4720 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/8-89867/summary.json) | 1603 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/9-89868/summary.json) | 5637 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/10-89869/summary.json) | 3478 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 8.32 | 22.38 | 22.72 | 46.16 | 47.26 | — | — | — | vetoes 23 |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/11-89871/summary.json) | 5620 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/12-89872/summary.json) | 2717 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/13-89879/summary.json) | 2982 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 10.94 | 21.54 | — | — | — | — | — | — | vetoes 22 |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/14-89880/summary.json) | 4889 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 18.46 | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC54/15-89866/summary.json) | 4720 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 10.62 | — | — | — | — | — | — | — | — |

<!-- entry multiview-history-new-guardedC55 -->
### 28 Dec 00:19 SGT · Multiview pickup

Job 90317 tests both pickup variants with the history opener on eight fresh scenes. In C54 it had the only verified placement. Keep the same closure, grip, release and seating checks. Stop this series on early permission, an incomplete group, or after C56. [Tracker](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-history-continuation.md).

<!-- entry job-90317 -->
### 28 Dec 00:19 SGT · guardedC55 submitted

Slurm 90317 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55) · 16 trial settings · mv-direct, mv-paired · Next grasp enabled

<!-- entry multiview-a12-views -->
### 28 Dec 00:20 SGT · Multiview pickup

A12 job 90322 compares the original post-release controller with added vertical withdrawal on 3478 and 6841. Both had box credit but no sponge approval. Replay only through release. The candidate raises an open wrist in 5 mm increments up to 21 cm above its release command if still waiting. Preserve all live gates. Check for retention and early approvals. [Assisted trials](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-clear-view.md).

<!-- entry job-90322 -->
### 28 Dec 00:20 SGT · Assisted a12 submitted

Slurm 90322 · [Job record](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/a12.id) · [Logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/finish/logs)

<!-- entry multiview-c54-progress-check -->
### 28 Dec 00:20 SGT · Multiview pickup

All 16 C54 trials finished by 27 Dec 20:43 SGT. At 28 Dec 00:17 SGT I found zero active GalBot jobs. The supervisor had ended after C54 and reporting continued. The motion-history model settled 4/8 lids and placed once, spatial settled 3/8 and placed none. No sponge permission or early pickup. Started the C55 and C56 sequence with motion history across sixteen new positions, using the two pickup models. [Fresh results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-fresh-direct.md).

<!-- entry video-GalBot-guardedC55-4 -->
### 28 Dec 00:36 SGT · Camera evidence

[GalBot-guardedC55-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC55-4.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C55-4 -->
### 28 Dec 00:36 SGT · Camera evidence

[GalBot-release-C55-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C55-4.mp4) · Autonomous preview

<!-- entry multiview-a12-feedback-0 -->
### 28 Dec 00:43 SGT · Multiview pickup

Assisted 3478 higher view False. Repeated placement valid True. Permission None, close None, early False, grip no point.

<!-- entry video-GalBot-release-a12-0 -->
### 28 Dec 00:43 SGT · Camera evidence

[GalBot-release-a12-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a12-0.mp4) · Assisted start

<!-- entry multiview-a12-feedback-1 -->
### 28 Dec 00:44 SGT · Multiview pickup

Assisted 3478 higher view True. Repeated placement valid True. Permission None, close None, early False, grip no point.

<!-- entry video-GalBot-release-a12-1 -->
### 28 Dec 00:44 SGT · Camera evidence

[GalBot-release-a12-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a12-1.mp4) · Assisted start

<!-- entry multiview-a12-feedback-2 -->
### 28 Dec 00:47 SGT · Multiview pickup

Assisted 6841 higher view False. Repeated placement valid True. Permission None, close None, early False, grip no point.

<!-- entry multiview-a12-feedback-3 -->
### 28 Dec 00:48 SGT · Multiview pickup

Assisted 6841 higher view True. Repeated placement valid True. Permission None, close None, early False, grip no point.

<!-- entry video-GalBot-release-a12-2 -->
### 28 Dec 00:47 SGT · Camera evidence

[GalBot-release-a12-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a12-2.mp4) · Assisted start

<!-- entry video-GalBot-release-a12-3 -->
### 28 Dec 00:48 SGT · Camera evidence

[GalBot-release-a12-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-a12-3.mp4) · Assisted start

<!-- entry multiview-history-results-guardedC55 -->
### 28 Dec 00:49 SGT · Multiview pickup

| C55 | 90317 | direct | 8/8 | 7 | 6 | 2 | 2 | 0 | 0 | 0 | | C55 | 90317 | paired | 8/8 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | Mutually authorized pairs 0/8. [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-history-continuation.md).

<!-- entry multiview-history-new-guardedC56 -->
### 28 Dec 00:49 SGT · Multiview pickup

Job 90373 tests both pickup variants with the history opener on eight fresh scenes. In C54 it had the only verified placement. Keep the same closure, grip, release and seating checks. Stop this series on early permission, an incomplete group, or after C56. [Tracker](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-history-continuation.md).

<!-- entry summary-guardedC55 -->
### 28 Dec 00:49 SGT · guardedC55 results

Trials 16 | Stable lid 11 | Pickup permit 7 | Right close 4 | 1 cm 4 | Carry 2 | Release 2 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/0-90319/summary.json) | 2915 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/1-90328/summary.json) | 4238 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 11.44 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/2-90331/summary.json) | 1092 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 12.38 | 20.38 | — | — | — | — | — | — | lift without close, vetoes 13 |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/3-90333/summary.json) | 3074 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 12.06 | — | — | — | — | — | — | — | vetoes 5 |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/4-90338/summary.json) | 1243 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 11.92 | 22.26 | 22.56 | 27.12 | — | — | — | — | no box point |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/5-90350/summary.json) | 1611 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 7.18 | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/6-90351/summary.json) | 3126 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 17.5 | — | — | — | — | — | — | — | vetoes 92 |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/7-90317/summary.json) | 1561 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 12.84 | 23.9 | 24.24 | 30.48 | — | — | — | — | vetoes 34, no box point |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/8-90319/summary.json) | 2915 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 10.7 | 24.52 | — | — | — | — | — | — | vetoes 257 |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/9-90328/summary.json) | 4238 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 18.74 | — | — | — | — | — | — | — | — |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/10-90331/summary.json) | 1092 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 8.9 | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/11-90333/summary.json) | 3074 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/12-90338/summary.json) | 1243 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/13-90350/summary.json) | 1611 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/14-90351/summary.json) | 3126 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC55/15-90317/summary.json) | 1561 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 12.14 | — | — | — | — | — | — | — | — |

<!-- entry video-GalBot-release-C55-7 -->
### 28 Dec 00:49 SGT · Camera evidence

[GalBot-release-C55-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C55-7.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC55-7 -->
### 28 Dec 00:49 SGT · Camera evidence

[GalBot-guardedC55-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC55-7.mp4) · Autonomous preview

<!-- entry job-90373 -->
### 28 Dec 00:49 SGT · guardedC56 submitted

Slurm 90373 · [Configuration](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56.json) · [Output directory](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56) · 16 trial settings · mv-direct, mv-paired · Next grasp enabled

<!-- entry multiview-seat-tools-v1 -->
### 28 Dec 01:02 SGT · Multiview pickup

Placement verification decision. The existing crop depends on a fresh sponge cue even with a usable rim estimate during carry. Four valid A12 placements got no permission. Reused the last visually tracked tray center offline. On 27 comparable releases, 14 valid and 13 unconfirmed, SAM 2.1 Tiny with both geometric mask checks approved 13 valid and 10 unconfirmed. YOLOE-26s visual references gave 0/1 and 4/2 correct/unsupported. Strict motion fits each gave 2/1. Keep live gates unchanged. The scorer requires a settled part below the rim, which a 2D mask cannot establish. A13 uses observed robot joints and the last visual center to aim a withdrawn open wrist. Projection passed 27/27 endpoints in the simplified model, awaiting physical rendering checks. Four command dry runs passed. The bounded Zellij supervisor uses free account slots up to four within eight, then writes paired images. Reproduce with iteration/seat_views.py, seat_sam_probe.py, seat_screen.py, seat_yolo.py, seat_motion.py, seat_sight.py, seat_relook.py, seat_pilot.py and seat_observe.py. YOLO dependencies are isolated under .cache/seat-vision. No policy deployment. [Methods and results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-seat-tools.md) · [A13](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-inspection.md).

<!-- entry multiview-camera-a13-start -->
### 28 Dec 01:03 SGT · Multiview pickup

A13 camera inspection job 90417, up to four GPUs after C56. Verified the other two throttled four-GPU arrays are mutually exclusive by whole-array afterok dependency. No changes to other jobs. Two placements and two misses replay to +2 seconds, then the robot points the open wrist toward its remembered tray location. No sponge commands. [Live report](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-inspection.md)

<!-- entry multiview-view-clip-C54-10False -->
### 28 Dec 01:03 SGT · Multiview pickup

[Release comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-placement-and-miss.mp4) for ('C54-10', 'C54-6'), synchronized at gripper opening. Recorded simulator views at 1x. Assisted camera study = False. Labels describe each whole rollout.

<!-- entry multiview-history-results-guardedC56 -->
### 28 Dec 01:04 SGT · Multiview pickup

| C56 | 90373 | direct | 8/8 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | | C56 | 90373 | paired | 8/8 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | Mutually authorized pairs 0/8. [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-history-continuation.md).

<!-- entry summary-guardedC56 -->
### 28 Dec 01:04 SGT · guardedC56 results

Trials 16 | Stable lid 5 | Pickup permit 1 | Right close 0 | 1 cm 0 | Carry 0 | Release 0 | Box point 0 | Sponge point 0 | Early permits 0

| Trial | Start | Controller | Lid stable | 1 cm | Carry or cut | Release | Box point | Next permit | Next close | Sponge point | Review |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/0-90374/summary.json) | 6719 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 47.06 | — | — | — | — | — | — | — | — |
| [1](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/1-90376/summary.json) | 6156 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | 11.28 | — | — | — | — | — | — | — | — |
| [2](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/2-90377/summary.json) | 5023 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [3](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/3-90397/summary.json) | 1923 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [4](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/4-90401/summary.json) | 5129 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [5](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/5-90403/summary.json) | 1324 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [6](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/6-90404/summary.json) | 6376 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [7](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/7-90373/summary.json) | 4005 | mv-direct E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [8](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/8-90374/summary.json) | 6719 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [9](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/9-90376/summary.json) | 6156 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 13.76 | — | — | — | — | — | — | — | vetoes 113 |
| [10](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/10-90377/summary.json) | 5023 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [11](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/11-90397/summary.json) | 1923 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [12](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/12-90401/summary.json) | 5129 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 8.36 | — | — | — | — | — | — | — | — |
| [13](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/13-90403/summary.json) | 1324 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [14](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/14-90404/summary.json) | 6376 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | — | — | — | — | — | — | — | — | — |
| [15](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/approach-study/confirm/guardedC56/15-90373/summary.json) | 4005 | mv-paired E2 F3 extra views + dual-center-fit / aligned-central | 8.82 | — | — | — | — | — | — | — | — |

<!-- entry multiview-camera-a13-C54-10 -->
### 28 Dec 01:12 SGT · Multiview pickup

A13 assisted camera check C54-10. Source placement True, replay placement True, fingers open True. open and aimed. Inspect [views](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-inspect-C54-10.jpg) before inferring usable visibility. No autonomous progress attributed.

<!-- entry multiview-camera-a13-C54-6 -->
### 28 Dec 01:14 SGT · Multiview pickup

A13 assisted camera check C54-6. Source placement False, replay placement False, fingers open True. open and aimed. Inspect [views](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-inspect-C54-6.jpg) before inferring usable visibility. No autonomous progress attributed.

<!-- entry multiview-view-clip-C54-10True -->
### 28 Dec 01:14 SGT · Multiview pickup

[Release comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-A13-C54-10.mp4) for ('C54-10', 'C54-6'), synchronized at gripper opening. Recorded simulator views at 1x. Assisted camera study = True. Labels describe each whole rollout.

<!-- entry multiview-camera-a13-C53-4 -->
### 28 Dec 01:15 SGT · Multiview pickup

A13 assisted camera check C53-4. Source placement True, replay placement True, fingers open True. open and aimed. Inspect [views](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-inspect-C53-4.jpg) before inferring usable visibility. No autonomous progress attributed.

<!-- entry multiview-view-clip-C53-4True -->
### 28 Dec 01:18 SGT · Multiview pickup

[Release comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-A13-C53-4.mp4) for ('C53-4', 'C55-7'), synchronized at gripper opening. Recorded simulator views at 1x. Assisted camera study = True. Labels describe each whole rollout.

<!-- entry multiview-camera-a13-C55-7 -->
### 28 Dec 01:18 SGT · Multiview pickup

A13 assisted camera check C55-7. Source placement False, replay placement False, fingers open True. open and aimed. Inspect [views](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-inspect-C55-7.jpg) before inferring usable visibility. No autonomous progress attributed.

<!-- entry multiview-a14-side-start -->
### 28 Dec 02:41 SGT · Multiview pickup

A13 completed with two confirmed placements and two misses. Visual review found the part in the re-aimed wrist views on all four. The images still lack an obvious distinction between good and bad placement. A13 had no automatic successor. Job 90703 starts A14 on the same four assisted release prefixes. Keep the first inspection. Translate and re-aim the open wrist to add parallax. Choose the largest projected angle between views within joint limits and predicted image margin. Dry checks matched all four A13 first movements and proposed 11.7–13.4 cm of lateral motion. No sponge actions, no autonomous credit. Max 3 simultaneous GPUs after accounting for both serial arrays and the unrelated pending job. [A14 status](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-side-views.md)

<!-- entry multiview-a14-side-C54-6 -->
### 28 Dec 02:45 SGT · Multiview pickup

A14 assisted C54-6 placement False, open True. Camera translation 7.3 cm and predicted view change 18.7 degrees. [View comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-side-C54-6.jpg)

<!-- entry multiview-a14-side-C53-4 -->
### 28 Dec 02:46 SGT · Multiview pickup

A14 assisted C53-4 placement True, open True. Camera translation 10.2 cm and predicted view change 20.9 degrees. [View comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-side-C53-4.jpg)

<!-- entry multiview-a14-side-C54-10 -->
### 28 Dec 02:46 SGT · Multiview pickup

A14 assisted C54-10 placement True, open True. Camera translation 6.9 cm and predicted view change 16.0 degrees. [View comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-side-C54-10.jpg)

<!-- entry multiview-side-clip-C54-10True -->
### 28 Dec 02:46 SGT · Multiview pickup

[Release comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-A14-C54-10.mp4) for ('C54-10', 'C54-6'), synchronized at gripper opening. Recorded simulator views at 1x. Assisted camera study = True. Labels describe each whole rollout.

<!-- entry multiview-a14-side-C55-7 -->
### 28 Dec 02:49 SGT · Multiview pickup

A14 assisted C55-7 placement False, open True. Camera translation 7.3 cm and predicted view change 18.7 degrees. [View comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-side-C55-7.jpg)

<!-- entry multiview-side-clip-C53-4True -->
### 28 Dec 02:49 SGT · Multiview pickup

[Release comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-A14-C53-4.mp4) for ('C53-4', 'C55-7'), synchronized at gripper opening. Recorded simulator views at 1x. Assisted camera study = True. Labels describe each whole rollout.

<!-- entry multiview-packing-A15 -->
### 28 Dec 02:54 SGT · Multiview pickup

Job 90721 with up to 1 GPUs in A15. 4 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/A15/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-packing-loop-start -->
### 28 Dec 02:59 SGT · Multiview pickup

A15 uses recorded commands and a read-only observer in the local simulation process. No simulator state is available to the robot. Scene 1561 rested 5.48 mm above the rim at zero speed. A missing linked-directory path caused the first 6841 process to exit. Fixed the launch path and scheduled retry of missing sources. A16 separates a dwell from small visual centering corrections. A17 checks a candidate on eight separate releases. Fresh C57 onward uses direct pickup with original guards. Recheck available GPUs and stop/deadline flags before every submission. [Monitor](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-packing-1561-metric -->
### 28 Dec 03:00 SGT · Multiview pickup

A15 replay of the exact scene 1561 commands completed on Slurm 90721_1 with 340 post-release samples, 3/13 and no packing event. The part center passed the XY criterion in the last second, its maximum measured speed rounded to 0 mm/s, and its height stayed 5.48 mm above the rim. The downstream visual check alone cannot recover that point. The 6841 original reached its packing event 1.14 s after release. Its diagnostic retry is still needed. The camera motion study A14 matched all four prior labels, two confirmed and two misses. [Annotated replay](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-rim-C55-7-audit.mp4) · [A14](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-side-clips.md). The box collision walls lie about 159.8 mm from center, while the visible disc radius is about 150.6 mm. Treat the difference as approximate mechanical clearance rather than the scorer threshold.

The first motion predictor data selection assumed a four-tick interval and included only 123 training demonstrations. After accounting for variable sampling intervals, reran both fits on all 802 training and 49 held-out episodes. Median 3D errors were 16.60 and 17.02 mm for motion, 17.15 and 17.24 mm adding camera and GR00T features. Hold position was 17.64 mm. Did not deploy these predictors. Test small bounded realignment as a separate hypothesis. All 51 command sequence checks passed. Verified four simulated release command pathways in a mock and checked the new batch selection rule on synthetic counts. [Training report](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-motion-release.md).

The first simulator measurement process failed due to the simulator symlink. Fixed the path, and the next replay ran correctly. A15 began with seven other GPUs running. A separate project expanded from seven to eight while one A15 task was running. Deferred our two pending tasks in Zellij and left unrelated jobs untouched. The budget watcher checks for a free slot and resumes only its own deferred tasks. The continuation watcher handles the retry, follow-up tests and fresh starts, with existing stop flags and deadline. The hourly automation now links the live report. [Status](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-packing-C57 -->
### 28 Dec 03:29 SGT · Multiview pickup

Job 90780 with up to 1 GPUs in C57. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C57/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry video-GalBot-guardedC57-0 -->
### 28 Dec 03:34 SGT · Camera evidence

[GalBot-guardedC57-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC57-0.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C57-0 -->
### 28 Dec 03:34 SGT · Camera evidence

[GalBot-release-C57-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C57-0.mp4) · Autonomous preview

<!-- entry multiview-packing-A15R -->
### 28 Dec 03:43 SGT · Multiview pickup

Job 90794 with up to 1 GPUs in A15R. 1 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/A15R/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-packing-A16 -->
### 28 Dec 03:46 SGT · Multiview pickup

Job 90800 with up to 1 GPUs in A16. 16 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/A16/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-packing-loop-C57-done -->
### 28 Dec 04:11 SGT · Multiview pickup

C57 finished. 1/8 confirmed autonomous placements and 0 sponge permissions. The guarded policy still controls all phase transitions.

<!-- entry multiview-packing-C58 -->
### 28 Dec 04:11 SGT · Multiview pickup

Job 90833 with up to 3 GPUs in C58. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C58/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-packing-loop-C58-done -->
### 28 Dec 04:28 SGT · Multiview pickup

C58 finished. 0/8 confirmed autonomous placements and 0 sponge permissions. The guarded policy still controls all phase transitions.

<!-- entry multiview-packing-C59 -->
### 28 Dec 04:28 SGT · Multiview pickup

Job 90864 with up to 4 GPUs in C59. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C59/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry video-GalBot-guardedC59-2 -->
### 28 Dec 04:34 SGT · Camera evidence

[GalBot-guardedC59-2.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC59-2.mp4) · Autonomous preview

<!-- entry multiview-packing-loop-C59-done -->
### 28 Dec 04:42 SGT · Multiview pickup

C59 finished. 0/8 confirmed autonomous placements and 0 sponge permissions. The guarded policy still controls all phase transitions.

<!-- entry multiview-packing-C60 -->
### 28 Dec 04:42 SGT · Multiview pickup

Job 90885 with up to 4 GPUs in C60. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C60/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-packing-loop-A16-decision -->
### 28 Dec 04:46 SGT · Multiview pickup

A16 matched assisted comparisons. For each candidate, rescues, regressions and valid paired starts were {'settle': (0, 1, 4), 'fine': (0, 1, 4), 'center': (0, 1, 4)}. Next comparison uses original. A held-out candidate needs at least two rescues without a regression across seven or more pairs to enter an autonomous comparison. No deployment.

<!-- entry multiview-packing-A17 -->
### 28 Dec 04:46 SGT · Multiview pickup

Job 90897 with up to 3 GPUs in A17. 16 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/A17/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry video-GalBot-guardedC60-4 -->
### 28 Dec 04:53 SGT · Camera evidence

[GalBot-guardedC60-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC60-4.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C60-4 -->
### 28 Dec 04:53 SGT · Camera evidence

[GalBot-release-C60-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C60-4.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC60-5 -->
### 28 Dec 04:54 SGT · Camera evidence

[GalBot-guardedC60-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC60-5.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C60-5 -->
### 28 Dec 04:54 SGT · Camera evidence

[GalBot-release-C60-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C60-5.mp4) · Autonomous preview

<!-- entry multiview-packing-loop-C60-done -->
### 28 Dec 04:55 SGT · Multiview pickup

C60 finished. 1/8 confirmed autonomous placements and 1 sponge permissions. The guarded policy still controls all phase transitions.

<!-- entry multiview-packing-C61 -->
### 28 Dec 04:55 SGT · Multiview pickup

Job 90918 with up to 4 GPUs in C61. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C61/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-packing-loop-A17-decision -->
### 28 Dec 05:06 SGT · Multiview pickup

A17 matched assisted comparisons. For each candidate, rescues, regressions and valid paired starts were {'settle': (0, 0, 0), 'fine': (1, 0, 8), 'center': (0, 0, 0)}. Next comparison uses original. A held-out candidate needs at least two rescues without a regression across seven or more pairs to enter an autonomous comparison. No deployment.

<!-- entry video-GalBot-guardedC61-4 -->
### 28 Dec 05:06 SGT · Camera evidence

[GalBot-guardedC61-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC61-4.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C61-4 -->
### 28 Dec 05:06 SGT · Camera evidence

[GalBot-release-C61-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C61-4.mp4) · Autonomous preview

<!-- entry multiview-packing-loop-C61-done -->
### 28 Dec 05:07 SGT · Multiview pickup

C61 finished. 0/8 confirmed autonomous placements and 0 sponge permissions. The guarded policy still controls all phase transitions.

<!-- entry multiview-packing-C62 -->
### 28 Dec 05:07 SGT · Multiview pickup

Job 90947 with up to 4 GPUs in C62. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C62/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry video-GalBot-release-C62-1 -->
### 28 Dec 05:13 SGT · Camera evidence

[GalBot-release-C62-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C62-1.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC62-1 -->
### 28 Dec 05:14 SGT · Camera evidence

[GalBot-guardedC62-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC62-1.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC62-5 -->
### 28 Dec 05:19 SGT · Camera evidence

[GalBot-guardedC62-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC62-5.mp4) · Autonomous preview

<!-- entry multiview-packing-loop-C62-done -->
### 28 Dec 05:20 SGT · Multiview pickup

C62 finished. 1/8 confirmed autonomous placements and 1 sponge permissions. The guarded policy still controls all phase transitions.

<!-- entry multiview-packing-C63 -->
### 28 Dec 05:20 SGT · Multiview pickup

Job 90965 with up to 4 GPUs in C63. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C63/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry video-GalBot-guardedC63-0 -->
### 28 Dec 05:25 SGT · Camera evidence

[GalBot-guardedC63-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC63-0.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C63-0 -->
### 28 Dec 05:25 SGT · Camera evidence

[GalBot-release-C63-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C63-0.mp4) · Autonomous preview

<!-- entry multiview-packing-loop-C63-done -->
### 28 Dec 05:36 SGT · Multiview pickup

C63 finished. 0/8 confirmed autonomous placements and 0 sponge permissions. The guarded policy still controls all phase transitions.

<!-- entry multiview-packing-C64 -->
### 28 Dec 05:36 SGT · Multiview pickup

Job 90984 with up to 4 GPUs in C64. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C64/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry video-GalBot-guardedC64-0 -->
### 28 Dec 05:41 SGT · Camera evidence

[GalBot-guardedC64-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC64-0.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C64-0 -->
### 28 Dec 05:41 SGT · Camera evidence

[GalBot-release-C64-0.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C64-0.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC64-4 -->
### 28 Dec 05:47 SGT · Camera evidence

[GalBot-guardedC64-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC64-4.mp4) · Autonomous preview

<!-- entry multiview-packing-loop-C64-done -->
### 28 Dec 05:47 SGT · Multiview pickup

C64 finished. 0/8 confirmed autonomous placements and 0 sponge permissions. The guarded policy still controls all phase transitions.

<!-- entry multiview-packing-C65 -->
### 28 Dec 05:47 SGT · Multiview pickup

Job 91003 with up to 4 GPUs in C65. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C65/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry monitor-7808233d29262f8320b8 -->
### 28 Dec 05:58 SGT · Supervisor record

28 Dec 05:58 SGT · Review early action in C65. No more autonomous launches until it is reviewed.

<!-- entry video-GalBot-release-C65-4 -->
### 28 Dec 05:58 SGT · Camera evidence

[GalBot-release-C65-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C65-4.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC65-4 -->
### 28 Dec 05:58 SGT · Camera evidence

[GalBot-guardedC65-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC65-4.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C65-5 -->
### 28 Dec 05:58 SGT · Camera evidence

[GalBot-release-C65-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C65-5.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC65-5 -->
### 28 Dec 05:58 SGT · Camera evidence

[GalBot-guardedC65-5.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC65-5.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC65-6 -->
### 28 Dec 05:59 SGT · Camera evidence

[GalBot-guardedC65-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC65-6.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C65-6 -->
### 28 Dec 05:59 SGT · Camera evidence

[GalBot-release-C65-6.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C65-6.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC65-7 -->
### 28 Dec 06:00 SGT · Camera evidence

[GalBot-guardedC65-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC65-7.mp4) · Autonomous preview

<!-- entry multiview-packing-A18 -->
### 28 Dec 13:21 SGT · Multiview pickup

Job 92312 with up to 8 GPUs in A18. 10 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/A18/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-packing-loop-C65-reviewed -->
### 28 Dec 13:24 SGT · Multiview pickup

C65-4 granted a false sponge approach at 45.92 seconds after a 1.68 second gap in tray tracking. No sponge closure. C60-5 and C62-1 had legitimate permissions and uninterrupted tracks. Replayed all three timelines with a one-second dropout veto. Both legitimate permissions survived and the false one was blocked. This is a retrospective screen, not independent validation. C66 retests these inputs and a placement with no permission from reset. Compare the existing sponge handoff with one extra frame only if the wrist is still seeing the target, one full candidate was recorded and all contact conditions pass again. The 9 mm correction rescued 1/8 on A17 and is not promoted. Separate A18 diagnostics replay all ten recent releases. New false permissions switch follow-ups to observation only. [Monitor](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-continuation.md).

<!-- entry multiview-sponge-paired-clip -->
### 28 Dec 13:26 SGT · Multiview pickup

[C60-5 and C62-1 synchronized on the first sponge approach](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-approaches.mp4). Both ran from reset, earned the packing point, and began to approach the sponge. Neither closed the gripper on it during the preview. Camera footage at normal speed with simulator event labels.

<!-- entry multiview-packing-C66 -->
### 28 Dec 13:26 SGT · Multiview pickup

Job 92336 with up to 4 GPUs in C66. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C66/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry multiview-C66-extend-5 -->
### 28 Dec 13:28 SGT · Multiview pickup

Raised the C66 array limit from 4 to 5 as the replay group released capacity. Reserved remaining account slots for other jobs under the eight GPU maximum.

<!-- entry multiview-C66-extend-6 -->
### 28 Dec 13:28 SGT · Multiview pickup

Raised the C66 array limit from 5 to 6 as the replay group released capacity. Reserved remaining account slots for other jobs under the eight GPU maximum.

<!-- entry multiview-A18-replay-findings -->
### 28 Dec 13:28 SGT · Multiview pickup

After C65 ended at 05:58 SGT, a false sponge permission stopped dispatch for over seven hours while the monitor stayed online. Resumed in the ecm-reports Zellij session. Across 72 from-reset previews, five packing points included one before release on 3135. Four were verified after release. Two correct approvals, zero sponge grips. On scene 6002 the [diagnostic replay](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-rim-C65-4-audit.mp4) measured the part center 0.91 mm above the rim, motionless. Compare the two [valid approaches](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-approaches.mp4). A loss of tray tracking for more than a second now vetoes approval. C66 is testing this from reset, with and without an extra wrist check. [Follow-up](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-followup.md). Report output was moved to its own file after a collision with the Dec 26 handoff. Reconstructed the known opening of that file, remaining contents unverified.

<!-- entry multiview-C66-extend-7 -->
### 28 Dec 13:29 SGT · Multiview pickup

Raised the C66 array limit from 6 to 7 as the replay group released capacity. Reserved remaining account slots for other jobs under the eight GPU maximum.

<!-- entry multiview-C66-extend-8 -->
### 28 Dec 13:29 SGT · Multiview pickup

Raised the C66 array limit from 7 to 8 as the replay group released capacity. Reserved remaining account slots for other jobs under the eight GPU maximum.

<!-- entry video-GalBot-guardedC66-1 -->
### 28 Dec 13:34 SGT · Camera evidence

[GalBot-guardedC66-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC66-1.mp4) · Autonomous preview

<!-- entry video-GalBot-release-C66-1 -->
### 28 Dec 13:34 SGT · Camera evidence

[GalBot-release-C66-1.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C66-1.mp4) · Autonomous preview

<!-- entry multiview-packing-loop-C66-summary -->
### 28 Dec 13:36 SGT · Multiview pickup

C66 from reset. 1/8 packed. 0 permissions, 0 early or unsupported, 0 sponge closures. [Monitor](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-followup.md)

<!-- entry multiview-packing-C67 -->
### 28 Dec 13:36 SGT · Multiview pickup

Job 92401 with up to 8 GPUs in C67. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C67/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry video-GalBot-release-C66-7 -->
### 28 Dec 13:36 SGT · Camera evidence

[GalBot-release-C66-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-release-C66-7.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC66-7 -->
### 28 Dec 13:36 SGT · Camera evidence

[GalBot-guardedC66-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC66-7.mp4) · Autonomous preview

<!-- entry multiview-C57-C66-phase-audit -->
### 28 Dec 13:42 SGT · Multiview pickup

[Phase-by-phase review](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-phase-review-C57-C66.md). Compared controller decisions with scorer timing across 72 C57–65 autonomous previews. 37 stable openings, 24 pickup permissions, 17 right-hand closes, 14 carry starts. Three lifts without a close and one packing point before release show why event totals alone overstate progress. Of four verified placements, two let the robot approach the sponge. Scene 1217 met one of two required consecutive grasp checks. On 5962 the closest estimated height error was 43.3 mm against a 40 mm limit. Separate C66 retest on 6002 packed at 29.76 seconds. With continuous tracking, all 569 eligible samples missed both visual edge and dark-pixel thresholds. Review appearance and lost tracking separately. Keep the assisted W12 floor result separate. No live transition from sponge grip to wiping is connected. This audit made no control changes.

<!-- entry video-GalBot-guardedC67-7 -->
### 28 Dec 13:44 SGT · Camera evidence

[GalBot-guardedC67-7.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC67-7.mp4) · Autonomous preview

<!-- entry multiview-packing-loop-C67-summary -->
### 28 Dec 13:44 SGT · Multiview pickup

C67 from reset. 0/8 packed. 0 permissions, 0 early or unsupported, 0 sponge closures. [Monitor](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-followup.md)

<!-- entry multiview-packing-C68 -->
### 28 Dec 13:44 SGT · Multiview pickup

Job 92452 with up to 8 GPUs in C68. 8 tests. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/C68/plan.json) · [Results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-packing-loop.md).

<!-- entry video-GalBot-guardedC68-4 -->
### 28 Dec 13:51 SGT · Camera evidence

[GalBot-guardedC68-4.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC68-4.mp4) · Autonomous preview

<!-- entry video-GalBot-guardedC68-3 -->
### 28 Dec 13:52 SGT · Camera evidence

[GalBot-guardedC68-3.mp4](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-guardedC68-3.mp4) · Autonomous preview

<!-- entry multiview-packing-loop-C68-summary -->
### 28 Dec 13:52 SGT · Multiview pickup

C68 from reset. 0/8 packed. 0 permissions, 0 early or unsupported, 0 sponge closures. [Monitor](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-sponge-followup.md)

<!-- entry multiview-Dec30-architecture-first -->
### 28 Dec 13:56 SGT · Multiview pickup

[Dec 30 architecture and evaluation plan](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-Dec30-architecture.md). C68 closed with five stable lids, two carry starts, zero releases. C66–68 combined had one verified placement in 24 previews and no valid sponge attempts. Paused further C-series launches under REVIEW, kept Zellij reporting, and left all unrelated jobs and the held decoder alone. New priority is to isolate skills on matched assisted starts, measure false approvals and matched outcomes, then validate end to end separately. Keep 802 train, 49 development and 49 sealed. The manifest includes 38 eligible autonomous event labels and 42 distinct assisted geometry targets. Changed phase design after independent review of stale observations, NumPy loss flags, delayed finger opening and inspection-time drops. All 33 offline tests pass. Command audit covered 22800 saved blocks, maximum prior-action error 5.96e-8 over 22776 observations. A grip monitor saw four losses but initially accepted all six assisted starts. No live integration or new score claimed. Login Docker daemon inaccessible to this account. A clean image, full 45000-tick run and simultaneous-slot test with actual weights remain release blockers. Hourly reports include an independent critical check on their existing schedule. No automatic extension or external upload.

<!-- entry multiview-private-reports-dec30 -->
### 28 Dec 15:16 SGT · Multiview pickup

Hourly delivery review. The 14:30 SGT task completed at 14:32:58 in the separate ChatGPT GalBot hourly progress conversation without HTX filesystem access. Recovered the [14:30 snapshot](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/hourly/20261228-14.png) from HTX. Started a CPU-only [local preview report](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-verified.md) in ecm-reports through Dec 30. It includes pack- jobs and shows the C-series review pause. Verified two consecutive refreshes. The hourly schedule points at the local report, next due at 15:30 SGT. Delivery into this Codex workspace chat is unavailable through that schedule. No GPU jobs launched or training deadline changed.

<!-- entry multiview-phase-full-92907 -->
### 28 Dec 15:22 SGT · Multiview pickup

Job 92907, up to 1 GPUs. One 45,000-tick local engineering run from a fresh confirmation seed 1328, reference C68 fusion2, 50 Hz, prefix four. Not a submission score or a test of the new shadow supervisor. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/phase-full/logs). C-series review remains in place.

<!-- entry multiview-phase-advance-92912 -->
### 28 Dec 15:24 SGT · Multiview pickup

Job 92912, up to 7 GPUs. Four paired assisted sponge tests from recorded placement commands. Keep autonomous results separate. A verified post-release point is needed to accept an assisted start. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/phase-advance/logs). C-series review remains in place.

<!-- entry multiview-phase-teams-dec28 -->
### 28 Dec 15:25 SGT · Multiview pickup

At the user check the earlier three assignments had finished and GalBot was idle. Reassigned advancement, visual diagnosis and independent review. Launched a separate fallback from reset on 92907 and four paired assisted starts on 92912 using Zellij and Slurm. Preserved C68 config by extracting its policy factory. The full run requires an explicit episode end and 45,000 ticks or completed success. Kept the original time limit after Slurm started early. Set assisted jobs to four CPU cores and two numerical threads to use the available slots. The new descent uses current wrist evidence, stops the base and limits additional descent to 30 mm. The critic verified four pair prefixes, two previously retained grips, one empty-grasp negative and delayed-release tests. Require fresh post-close frames and a strictly later sponge event. Across 19 eligible progression cases original live permission had 2 valid and 1 unsupported. Learned two-second approvals gave 3 valid and 3 unsupported. Different horizons limit the comparison. Reject automatic approval. 12 of 21 matched heights project to less than a pixel in the head view. Test calibrated side views and a greater physical seating margin next. [Local results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-phase-tracks.md) · [Camera examples](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/phase-review/seat-probe-cases.jpg) · [Geometry audit](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/phase-review/seat-probe-ambiguity.json).

<!-- entry multiview-paired-result-92912 -->
### 28 Dec 15:34 SGT · Multiview pickup

8/8 summaries. 4/4 valid pairs. 4 pairs allowed both approaches and activated the new descent. 1 baseline and 1 new hold candidates on those pairs. Assisted only. No autonomous credit. [Review](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-phase-tracks.md).

<!-- entry multiview-prediction-audit-28 -->
### 28 Dec 15:43 SGT · Multiview pickup

Audited both three-camera pickup models. Both decode using an internal motion branch. Only the paired model explicitly supervises the visual change 16 steps ahead. Same-weight [offline masking experiment](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/phase-review/motion-sensitivity.json) on 2695 windows in 49 development episodes. In the deployed direct pickup ensemble, normal vs masked right wrist errors were 11.20 vs 13.65 mm on approach, 8.19 vs 8.75 mm near contact and 24.25 vs 26.26 mm over the full chunk. Closure onset recall was 83.67% for both. Masking changes the input distribution. This is sensitivity, not a training comparison. Preserve the branch. No full GR00T 2 or DreamZero run. Earlier matched assisted [pickup comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-multiview.md) showed 4/7 hold candidates for each. In job 92912 both sponge controls retained a candidate on 1/4 assisted starts. The successful scenes differed. [Wrist comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-assisted-92912.mp4). Candidate-specific future grasp and seating outcomes remain untested. Do not promote a selector on these four starts.

<!-- entry multiview-frontier-wipe-93077 -->
### 28 Dec 16:01 SGT · Multiview pickup

Job 93077 on up to 4 GPUs. Two W12 fits for each of two assisted raised grips from 92912. Verify continuous grip, separation of faces and live credit. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/logs).

<!-- entry multiview-freeze-F19 -->
### 28 Dec 16:02 SGT · Multiview pickup

A16 and A17 had only one physical rescue among 12 original versus fine corrections. Freeze a small pre-release clearance forecast before the new intervention labels. It suggests a 9 mm maximum nudge on 9 of 10 A18 sources from eight disjoint scenes. Compare to always nudging, pausing alone and the unchanged original. This is assisted development evidence only. [Frozen choices](out/recheck/packing-loop/F19/prediction.json).

<!-- entry multiview-late-screen-deferral -->
### 28 Dec 16:07 SGT · Multiview pickup

All four previous replacement models repeated the prior right grip in the first four executable commands on all 1,124 demonstration windows. They missed 4 closes and 8 openings. The new event-balanced head was early on 23/44 closes and 35/44 releases in the generous first-alert test. Keep it offline. Use wrist and grip geometry checks next. [Results](out/recheck/frontier-late/grip-head.json).

<!-- entry multiview-late-gap-1 -->
### 28 Dec 16:07 SGT · Multiview pickup

The lid gap check retained all 44 weak demonstration endings, rejected all 17 known opening clips and 28/29 additional opening clips. Both frozen models were tested on the same clips. Reject independent closure authorization pending real closing and rebound trials. [Counts](out/recheck/frontier-late/closure.json).

<!-- entry multiview-live-wipe-chain-1 -->
### 28 Dec 16:07 SGT · Multiview pickup

Added one GR00T backbone and an observation-driven handoff from verified lift into W12. Both archived raised grips passed, all eight induced faults blocked transfer. This exercised the real handoff logic with a stubbed wipe step. The new local simulation checks two descents on four chosen development scenes, always from reset, first 4,800 ticks. The existing deployment baseline is untouched. [Test](iteration/frontier_chain_check.py).

<!-- entry multiview-frontier-chain-93102 -->
### 28 Dec 16:08 SGT · Multiview pickup

Job 93102 on up to 1 GPUs. Live handoff from reset with one shared GR00T backbone and W12 floor controller, two descent variants on four previously examined development scenes. No replays or automatic promotion. 4,800 steps each. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-chain/logs).

<!-- entry multiview-frontier-wall-93112 -->
### 28 Dec 16:10 SGT · Multiview pickup

Job 93112 on up to 2 GPUs. Assisted wall diagnostic from retained W12 floor withdrawal on scene 6361. Two lateral bounds. Do not count preceding replayed points. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wall/logs).

<!-- entry multiview-assisted-new-93077-0 -->
### 28 Dec 16:11 SGT · Multiview pickup

Assisted wipe 93077-0 on 5962. Live points []. Retained grip candidate = False. Lost after 2.08 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93077/0/summary.json).

<!-- entry multiview-assisted-new-93077-1 -->
### 28 Dec 16:11 SGT · Multiview pickup

Assisted wipe 93077-1 on 5962. Live points []. Retained grip candidate = False. Lost after 1.44 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93077/1/summary.json).

<!-- entry multiview-assisted-new-93077-2 -->
### 28 Dec 16:11 SGT · Multiview pickup

Assisted wipe 93077-2 on 6361. Live points ['4b_wipe_floor']. Retained grip candidate = True. Lost after —. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93077/2/summary.json).

<!-- entry multiview-frontier-pair-93118 -->
### 28 Dec 16:11 SGT · Multiview pickup

Job 93118 on up to 1 GPUs. Ten A18 originals compared with settle and 9 mm correction. Paired assisted diagnostics only. Use prior A16/A17 to forecast clearance. Hold original victories and report scene grouping. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/packing-loop/F19/logs).

<!-- entry multiview-assisted-new-93077-3 -->
### 28 Dec 16:11 SGT · Multiview pickup

Assisted wipe 93077-3 on 6361. Live points ['4b_wipe_floor']. Retained grip candidate = True. Lost after —. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93077/3/summary.json).

<!-- entry multiview-frontier-lift-93134 -->
### 28 Dec 16:16 SGT · Multiview pickup

Job 93134 on up to 1 GPUs. Two raised grips with W12 fit 0. Require vertical clearance before transit. Compare allowing ordinary planar arm motion with holding wrist XY fixed relative to base. Assisted trials only. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-lift/logs).

<!-- entry multiview-assisted-new-93112-0 -->
### 28 Dec 16:16 SGT · Multiview pickup

Assisted wall 93112-0 on 6361. Live points ['4b_wipe_wall_x_pos']. Retained grip candidate = True. Lost after —. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93112/0/summary.json).

<!-- entry multiview-frontier-replace-93144 -->
### 28 Dec 16:18 SGT · Multiview pickup

Job 93144 on up to 1 GPUs. Test replacement recognition, reach and pickup from two packed, free-hand starts. Measure lift and placement after the trial. Assisted diagnostic only. Official stage prerequisites remain in effect. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-replace/logs).

<!-- entry multiview-assisted-new-93112-1 -->
### 28 Dec 16:18 SGT · Multiview pickup

Assisted wall 93112-1 on 6361. Live points ['4b_wipe_wall_x_pos']. Retained grip candidate = True. Lost after —. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93112/1/summary.json).

<!-- entry multiview-live-chain-93102-0 -->
### 28 Dec 16:19 SGT · Multiview pickup

From reset development preview, job 93102, trial 0 · [5962, 'reference', '0/13', False, None, None, [], '—']. Unsupported permission = False. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-chain/93102/0/summary.json).

<!-- entry multiview-paired-5962-release -->
### 28 Dec 16:20 SGT · Multiview pickup

The first reset probe of 93102 earned 0/13 on development scene 5962. Compared to prior C62-1 on the same seed, initial joint, EEF, gripper and preceding command values matched exactly. The first left wrist command differed by 8.8 mm, approaching 100 mm deviation within 204 ticks. The camera recordings also differ slightly after compression. No cause established. [Left shows new run, right shows previous success](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-start-5962.jpg). No exposure to sponge descent. Keep this failure in the results.

<!-- entry multiview-wall-bounds-93112 -->
### 28 Dec 16:20 SGT · Multiview pickup

Two assisted withdrawals held the sponge after one positive X wall contact from the same scene 6361 start. Commands first differed on withdrawal, after wall credit. This is one acquisition, two retreats. Three inner walls remain unverified. [Recorded floor then live wall](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-floor-wall-93112-0.mp4).

<!-- entry multiview-parallel-late-checks -->
### 28 Dec 16:20 SGT · Multiview pickup

Proceed with isolated replacement and closure tests during wiping development. Keep the original scoring dependencies. Measure physical outcomes only after local simulation exits. Match the float32 dwell timer, which first clears one second at 51 updates at 50 Hz. Reject a rebound to the prior position as a lift. Passed ten synthetic cases and ten gap rejections. Real replacement needs confirmed right-gripper closure, retained lift, correct destination, release and a stable part. Closure needs both wrists clear. [All trials](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-frontier.md).

<!-- entry multiview-client-27-mock -->
### 28 Dec 16:20 SGT · Multiview pickup

Tested the private C68 client with 27 independent contexts, 12 accepted commands matching serial mode, 9 protocol checks, 13 loaded specialist modules and synthetic GR00T inputs. These do not verify actual GPU inference in the batched evaluator. This client still needs HTX training assets and cannot ship as an independent image. [Bundle audit](out/recheck/frontier-bundle/README.md).

<!-- entry multiview-inspection-timing-28 -->
### 28 Dec 16:23 SGT · Multiview pickup

A staged geometric inspection signal occurred on 34/44 development demonstrations, typically 1.67 s before release, with zero in the immediate release window. Command integration put only 3/44 wrist proxies within 5 cm. Keep the original successful pickup pose from public wrist sensors and an independent clearance measurement. The sponge target is offset and its low point would be about 17 cm too low for replacement. [Dry run](iteration/frontier_replace_transport.py).

<!-- entry multiview-frontier-close-93169 -->
### 28 Dec 16:23 SGT · Multiview pickup

Job 93169 on up to 1 GPUs. Compare a controlled left arm return and disengagement from two already open positions. Measure hinge settling after the trial. Assisted diagnostic only. Official stage prerequisites remain in effect. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-close/logs).

<!-- entry multiview-full-result-92907 -->
### 28 Dec 16:23 SGT · Multiview pickup

Scene 1328, 45000 ticks, time budget. Verified end of episode = True. Score recorded 3/13. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/phase-full/92907/summary.json) Single local engineering check. Excluded from policy selection.

<!-- entry multiview-assisted-new-93134-0 -->
### 28 Dec 16:24 SGT · Multiview pickup

Assisted lift 93134-0 on 5962. Live points []. Retained grip candidate = False. Lost after 2.64 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93134/0/summary.json).

<!-- entry multiview-late-trial-93144-0 -->
### 28 Dec 16:24 SGT · Multiview pickup

Assisted replace 93144-0. Valid start True, measured hold False, peak rise 0.0 mm, continuous lift 0.0 s, final distance 605.55 mm, settled after lift False · [Video](GalBot-replace-93144-0.mp4). Independent measurements only. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-replace/93144/0/summary.json).

<!-- entry multiview-replace-retry-proposal -->
### 28 Dec 16:26 SGT · Multiview pickup

Valid assisted 93144 trial 0 locked the occupied tray on update 2612. Lateral tip residual reached 1.46 mm relative to its own estimate. No close, no lift. The 26 mm workspace check repeatedly toggled around the threshold. On the saved trace, braking with a separate drift boundary reduces descent entries from 17 to 1. Retain the original final wrist and three-vote grip checks. This is a replay of decisions only. Queue two same-start simulation retests. [Video](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-replace-93144-0.mp4).

<!-- entry multiview-full-reference-video-92907 -->
### 28 Dec 16:26 SGT · Multiview pickup

The valid 45,000-step reference run on local scene 1328 ended by time at 3/13. Released at 25.84 s with no stable packing credit, no sponge permission and no subsequent closure. [First 40 seconds at 4x](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-autonomous-92907.mp4).

<!-- entry multiview-late-trial-93169-0 -->
### 28 Dec 16:26 SGT · Multiview pickup

Assisted close 93169-0. Valid start True, physical return with hands clear False, timing never, started open True, final stable closure 0.0 s, one-second return False · [Video](GalBot-close-93169-0.mp4). Independent measurements only. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-close/93169/0/summary.json).

<!-- entry multiview-first-reset-pair-93102 -->
### 28 Dec 16:27 SGT · Multiview pickup

Both 4,800-tick development runs on 5962 scored zero before the lid opened. Neither candidate got to control sponge descent. Identical command arrays = False. Continue with other starts. Separate isolated reach and closure results do not raise the autonomous score. [All stage records](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-frontier.md).

<!-- entry multiview-live-chain-93102-1 -->
### 28 Dec 16:28 SGT · Multiview pickup

From reset development preview, job 93102, trial 1 · [5962, 'bounded', '0/13', False, None, None, [], '—']. Unsupported permission = False. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-chain/93102/1/summary.json).

<!-- entry multiview-late-trial-93169-1 -->
### 28 Dec 16:29 SGT · Multiview pickup

Assisted close 93169-1. Valid start True, physical return with hands clear False, timing never, started open True, final stable closure 0.0 s, one-second return False · [Video](GalBot-close-93169-1.mp4). Independent measurements only. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-close/93169/1/summary.json).

<!-- entry multiview-frontier-faces-93192 -->
### 28 Dec 16:29 SGT · Multiview pickup

Job 93192 on up to 1 GPUs. After the assisted floor withdrawal run all reachable walls in sequence. Compare a direct turn vs extra inward clearance after the first wall. One development scene. No combined score. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-faces/logs).

<!-- entry multiview-late-trial-93144-1 -->
### 28 Dec 16:30 SGT · Multiview pickup

Assisted replace 93144-1. Valid start True, measured hold False, peak rise 0.0 mm, continuous lift 0.0 s, final distance 605.55 mm, settled after lift False · [Video](GalBot-replace-93144-1.mp4). Independent measurements only. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-replace/93144/1/summary.json).

<!-- entry multiview-assisted-new-93134-1 -->
### 28 Dec 16:31 SGT · Multiview pickup

Assisted lift 93134-1 on 5962. Live points []. Retained grip candidate = False. Lost after 2.64 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93134/1/summary.json).

<!-- entry multiview-late-trial-93169-2 -->
### 28 Dec 16:32 SGT · Multiview pickup

Assisted close 93169-2. Valid start True, physical return with hands clear False, timing never, started open True, final stable closure 0.0 s, one-second return False · [Video](GalBot-close-93169-2.mp4). Independent measurements only. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-close/93169/2/summary.json).

<!-- entry multiview-frontier-retry-93207 -->
### 28 Dec 16:35 SGT · Multiview pickup

Job 93207 on up to 1 GPUs. Recheck assisted replacement on the two unchanged recorded starts. Stop the base nearer its target and prevent repeated engagement near the descent boundary. Keep closure conditions identical and verify retained lift separately. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-retry/logs).

<!-- entry multiview-late-trial-93169-3 -->
### 28 Dec 16:35 SGT · Multiview pickup

Assisted close 93169-3. Valid start True, physical return with hands clear False, timing after_left_motion, started open True, final stable closure 0.44 s, one-second return False · [Video](GalBot-close-93169-3.mp4). Independent measurements only. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-close/93169/3/summary.json).

<!-- entry multiview-assisted-new-93192-0 -->
### 28 Dec 16:36 SGT · Multiview pickup

Assisted faces 93192-0 on 6361. Live points ['4b_wipe_wall_x_pos']. Retained grip candidate = False. Lost after 9.12 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93192/0/summary.json).

<!-- entry multiview-live-chain-93102-2 -->
### 28 Dec 16:37 SGT · Multiview pickup

From reset development preview, job 93102, trial 2 · [1217, 'reference', '0/13', False, None, None, [], '—']. Unsupported permission = False. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-chain/93102/2/summary.json).

<!-- entry multiview-assisted-new-93134-2 -->
### 28 Dec 16:37 SGT · Multiview pickup

Assisted lift 93134-2 on 6361. Live points ['4b_wipe_floor']. Retained grip candidate = False. Lost after 20.72 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93134/2/summary.json).

<!-- entry multiview-late-trial-93207-0 -->
### 28 Dec 16:42 SGT · Multiview pickup

Assisted retry 93207-0. Valid start True, measured hold True, peak rise 148.875 mm, continuous lift 14.26 s, final distance 581.3 mm, settled after lift False · [Video](GalBot-replace-93207-0.mp4). Independent measurements only. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-retry/93207/0/summary.json).

<!-- entry multiview-assisted-new-93134-3 -->
### 28 Dec 16:43 SGT · Multiview pickup

Assisted lift 93134-3 on 6361. Live points ['4b_wipe_floor']. Retained grip candidate = False. Lost after 25.04 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93134/3/summary.json).

<!-- entry multiview-assisted-new-93192-1 -->
### 28 Dec 16:43 SGT · Multiview pickup

Assisted faces 93192-1 on 6361. Live points ['4b_wipe_wall_x_pos']. Retained grip candidate = False. Lost after 12.96 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-wipe/93192/1/summary.json).

<!-- entry multiview-live-chain-93102-3 -->
### 28 Dec 16:46 SGT · Multiview pickup

From reset development preview, job 93102, trial 3 · [1217, 'bounded', '1/13', False, None, None, [], '—']. Unsupported permission = False. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-chain/93102/3/summary.json).

<!-- entry multiview-live-chain-93102-4 -->
### 28 Dec 16:46 SGT · Multiview pickup

From reset development preview, job 93102, trial 4 · [6361, 'reference', '4/13', True, None, None, [], '—']. Unsupported permission = False. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-chain/93102/4/summary.json).

<!-- entry multiview-intent-goal-93270 -->
### 28 Dec 16:48 SGT · Multiview pickup

Job 93270 on up to 1 GPUs. Test two expert-goal models and unmodified fusion2 on four matched development starts, 2400 steps each. Stable opening, safe permission, verified first lift, carry and premature actuation decide. A preview is not a full score. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/logs).

<!-- entry multiview-late-trial-93207-1 -->
### 28 Dec 16:48 SGT · Multiview pickup

Assisted retry 93207-1. Valid start True, measured hold False, peak rise 0.0 mm, continuous lift 0.0 s, final distance 605.55 mm, settled after lift False · [Video](GalBot-replace-93207-1.mp4). Independent measurements only. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-retry/93207/1/summary.json).

<!-- entry multiview-intent-start-v1 -->
### 28 Dec 16:48 SGT · Multiview pickup

The previous opener ends at the wrist peak but continues commanding while waiting for permission. Selected 1,578 low-motion left-hand windows with a commanded right hold after peak. Fitted new four-phase and goal-conditioned action heads on 802 training episodes. On 49 separate development episodes next-event supervision reached 8.49 and 8.38 mm wrist error in align and rise vs 8.40 and 8.39 mm with the 36-tick goal. No promotion on this evidence. During support the predicted motion was worse than holding still, so the controller pauses the right translation when both heads agree twice, keeping the camera gate intact. Offline checks passed 443 observations per variant.

[Live results](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-intent.md) · [π0.5](https://www.pi.website/download/pi05.pdf) inspired phase supervision and [ChainedDiffuser](https://chained-diffuser.github.io/) inspired key poses as input to the dense controller. These are local adaptations. The separate replacement wrist model reduced median dev error from 14.14 to 13.33 mm on 44 episodes. The revised braking test 93207/0 held for 14.26 s, with no placement. Evaluate transport separately. Preserve fusion2 until reset trials show verified gains.

<!-- entry multiview-intent-result-93270-0 -->
### 28 Dec 16:54 SGT · Multiview pickup

goal from reset 93270-0 · reference on 1217, 2/13 at 2400 ticks, stable lid 9.74 s, permission tick None, verified lift False, early action False, carry tick None, support holds 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/0/summary.json).

<!-- entry multiview-live-chain-93102-6 -->
### 28 Dec 16:54 SGT · Multiview pickup

From reset development preview, job 93102, trial 6 · [3190, 'reference', '3/13', False, None, None, [], '—']. Unsupported permission = False. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-chain/93102/6/summary.json).

<!-- entry multiview-intent-install-93293 -->
### 28 Dec 16:55 SGT · Multiview pickup

Job 93293 on up to 1 GPUs. Test transport after the same 93207/0 assisted replacement pickup with and without expert wrist tilt. Learned profile from 685 train cases cut median dev peak orientation error from 43 to 22 degrees. Require placement and independent settling. No score claim. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-install/logs).

<!-- entry multiview-live-chain-93102-5 -->
### 28 Dec 16:55 SGT · Multiview pickup

From reset development preview, job 93102, trial 5 · [6361, 'bounded', '1/13', False, None, None, [], '—']. Unsupported permission = False. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-chain/93102/5/summary.json).

<!-- entry multiview-intent-wipe-93296 -->
### 28 Dec 16:55 SGT · Multiview pickup

Job 93296 on up to 1 GPUs. Correct the sponge grasp before transit from the wrist axis learned on 648 training grasps. Compare two seated depths at 5962, keep 6361 as aligned control. Require fresh measured hold before W12 and independent floor contact. Assisted only. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-wipe/logs).

<!-- entry multiview-verified-teacher-4e4368cc435f01 -->
### 28 Dec 16:57 SGT · Multiview pickup

Matched corrections in local simulation, [report](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-teacher/evidence.json). Initial 12 releases yielded 1 verified rescue(s). Dev fine adjustments physically stable 3/5 vs 3/5 without. Keep those scenes separate. Replacement rescue labels 0. No automatic promotion.

<!-- entry multiview-teacher-failure-recheck-v1 -->
### 28 Dec 16:57 SGT · Multiview pickup

Checked W5 and W6 for actual intervention evidence. W5 lost all six assisted grips. The two W6 fits using 51 learner states reduced teacher velocity error from 4.94 to 2.00 and 7.11 to 2.30 mm/s, yet neither they nor their paired controls reached the surface. No human takeover or Twin-DAgger was run. Learn the contact correction only when a paired simulation verifies recovery. [Comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-next.md).

The separate hard-coded release moved the hand 5.2 mm over a 24-tick delay on C37-0, earning a stable placement after the matched failure. Saved the matching action prefix digest, last three observations of the rim, original command and verified correction. Six of 12 pairs with the original and seven with correction satisfied the physical test at two seconds. Both earned six post-release points by then. One rescue is insufficient to overwrite a policy. [Replay](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-correction-C37.mp4).

In scene 6361 the 93102/4 controller still withheld permission after verified placement. Offline reconstructed tray tracking persisted on 81/81 frames. The learned expert tray classifier passed 31/33 expert images per fit but both fits agreed to approve just 3/19 positive and 5/19 unsupported autonomous releases. Reject. The camera and hand pose replacement check now records the live observation history, prior proposal, and intervention for review after verified lift. [Decisions and evidence](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-intent.md).

<!-- entry multiview-intent-result-93270-1 -->
### 28 Dec 16:59 SGT · Multiview pickup

goal from reset 93270-1 · event on 1217, 2/13 at 2400 ticks, stable lid 12.3 s, permission tick 1716, verified lift False, early action False, carry tick None, support holds 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/1/summary.json).

<!-- entry multiview-verified-teacher-4735230dd7c467 -->
### 28 Dec 17:00 SGT · Multiview pickup

Matched corrections in local simulation, [report](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-teacher/evidence.json). Initial 12 releases yielded 1 verified rescue(s). Dev fine adjustments physically stable 4/6 vs 4/6 without. Keep those scenes separate. Replacement rescue labels 0. No automatic promotion.

<!-- entry multiview-intent-result-93293-0 -->
### 28 Dec 17:02 SGT · Multiview pickup

install assisted 93293-0 · Expert tilt False on 1217, target distance 53.38 mm, settled False. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-install/93293/0/summary.json).

<!-- entry multiview-intent-veto-1217 -->
### 28 Dec 17:03 SGT · Multiview pickup

93270/0 baseline and 93270/1 milestone reached stable lid in 9.74 and 12.3 s respectively. Baseline had zero permission. The new fit had 138 permitted commands between ticks 1716 and 2268 but its support override never fired. Both ended 2/13. Reconstructing three-camera control with compressed recorded views gave 18 rejected closures, median wrist command discrepancy 0.108 mm. The first two had the part off center and later ones had left the part. Do not disable the veto. Added bounded recentering before a new grip attempt. The CPU preflight first intervened at 1976, changed position by 6.4 mm and kept the hand open. A separate test checks the original recorded replacement views with synthetic sensor markers only for verifying the request recorder. No synthetic inputs reach live testing.

Job 93293/0 carried and released the replacement on an assisted start, ended 53.38 mm away with 0.76 s inside the target at best and failed. Job 93296/0 revised the sponge angle, then measured a fresh hold at tick 3152. [Evidence](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-intent.md).

<!-- entry multiview-live-chain-93102-7 -->
### 28 Dec 17:03 SGT · Multiview pickup

From reset development preview, job 93102, trial 7 · [3190, 'bounded', '2/13', False, None, None, [], '—']. Unsupported permission = False. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/frontier-chain/93102/7/summary.json).

<!-- entry multiview-intent-result-93270-2 -->
### 28 Dec 17:05 SGT · Multiview pickup

goal from reset 93270-2 · fixed on 1217, 2/13 at 2400 ticks, stable lid 9.4 s, permission tick 540, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/2/summary.json).

<!-- entry multiview-intent-result-93296-0 -->
### 28 Dec 17:05 SGT · Multiview pickup

wipe assisted 93296-0 · Scene 5962, corrected True, valid True, reason stopped None, credited [], retained False, loss tick 3956. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-wipe/93296/0/summary.json).

<!-- entry multiview-verified-teacher-dd791efc5be940 -->
### 28 Dec 17:06 SGT · Multiview pickup

Matched corrections in local simulation, [report](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-teacher/evidence.json). Initial 12 releases yielded 1 verified rescue(s). Dev fine adjustments physically stable 4/7 vs 4/7 without. Keep those scenes separate. Replacement rescue labels 0. No automatic promotion.

<!-- entry multiview-intent-close-93355 -->
### 28 Dec 17:09 SGT · Multiview pickup

Job 93355 on up to 1 GPUs. Compare the fitted left press from 129 expert tails with a longer withdrawal on each of two assisted starts. Verify one second closed after clearing the hands. No replacement or score claim. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-close/logs).

<!-- entry multiview-intent-result-93270-3 -->
### 28 Dec 17:10 SGT · Multiview pickup

goal from reset 93270-3 · reference on 7339, 0/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/3/summary.json).

<!-- entry multiview-intent-result-93293-1 -->
### 28 Dec 17:10 SGT · Multiview pickup

install assisted 93293-1 · Expert tilt True on 1217, target distance 42.86 mm, settled True. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-install/93293/1/summary.json).

<!-- entry multiview-verified-teacher-5c88ea3e034e54 -->
### 28 Dec 17:10 SGT · Multiview pickup

Matched corrections in local simulation, [report](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-teacher/evidence.json). Initial 12 releases yielded 1 verified rescue(s). Dev fine adjustments physically stable 5/8 vs 5/8 without. Keep those scenes separate. Replacement rescue labels 0. No automatic promotion.

<!-- entry multiview-intent-result-93355-0 -->
### 28 Dec 17:13 SGT · Multiview pickup

close assisted 93355-0 · expert_press on 6917, valid start True, closed at end for 0.0 s, returned after left motion False, matched prior control n/a. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-close/93355/0/summary.json).

<!-- entry multiview-intent-result-93296-1 -->
### 28 Dec 17:13 SGT · Multiview pickup

wipe assisted 93296-1 · Scene 5962, corrected True, valid True, reason stopped None, credited [], retained False, loss tick 3956. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-wipe/93296/1/summary.json).

<!-- entry multiview-verified-teacher-dd9713cafa783b -->
### 28 Dec 17:13 SGT · Multiview pickup

Matched corrections in local simulation, [report](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-teacher/evidence.json). Initial 12 releases yielded 1 verified rescue(s). Dev fine adjustments physically stable 5/9 vs 5/9 without. Keep those scenes separate. Replacement rescue labels 0. No automatic promotion.

<!-- entry multiview-intent-tip-93374 -->
### 28 Dec 17:13 SGT · Multiview pickup

Job 93374 on up to 1 GPUs. Test the learned gripper center correction alone against the four identical reference starts in 93270. Offline center error fell from 50.37 to 47.21 mm, better on 46 of 49 development episodes. No change to base, orientation, grip or permission. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-tip/logs).

<!-- entry multiview-intent-result-93270-4 -->
### 28 Dec 17:15 SGT · Multiview pickup

goal from reset 93270-4 · event on 7339, 0/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/4/summary.json).

<!-- entry multiview-intent-result-93355-1 -->
### 28 Dec 17:16 SGT · Multiview pickup

close assisted 93355-1 · long_outward on 6917, valid start True, closed at end for 4.94 s, returned after left motion True, matched prior control True. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-close/93355/1/summary.json).

<!-- entry multiview-intent-contact-93398 -->
### 28 Dec 17:16 SGT · Multiview pickup

Job 93398 on up to 1 GPUs. Check the learned replacement wrist and pose against live alignment before allowing close. Keep full motion and grip protections. Compare with 93207 on same 1217 and 5962 assisted starts. Swapping in old-part/sponge views passed 0/88 offline. No placement points. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-contact/logs).

<!-- entry multiview-verified-teacher-410726a3cf9e40 -->
### 28 Dec 17:16 SGT · Multiview pickup

Matched corrections in local simulation, [report](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-teacher/evidence.json). Initial 12 releases yielded 1 verified rescue(s). Dev fine adjustments physically stable 5/10 vs 5/10 without. Keep those scenes separate. Replacement rescue labels 0. No automatic promotion.

<!-- entry multiview-intent-recenter-93404 -->
### 28 Dec 17:17 SGT · Multiview pickup

Job 93404 on up to 1 GPUs. After a rejected inside grasp, correct right wrist translation once with three consecutive demonstration-based views. Preserve independent lid and closure checks. Compare 1217 and 7339 from reset against 93270 event. Offline replay first correction at tick 1976 with a 6.4 mm step. [Run logs](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-recenter/logs).

<!-- entry multiview-intent-result-93296-2 -->
### 28 Dec 17:18 SGT · Multiview pickup

wipe assisted 93296-2 · Scene 6361, corrected False, valid True, reason stopped None, credited ['4b_wipe_floor'], retained True, loss tick None. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-wipe/93296/2/summary.json).

<!-- entry multiview-f19-outcomes -->
### 28 Dec 17:19 SGT · Multiview pickup

Assisted stable after two seconds out of ten releases in eight scenes. audit 5/10, settle 5/10, fine 5/10, policy 5/10. No promotion from this test alone.

<!-- entry multiview-intent-result-93355-2 -->
### 28 Dec 17:19 SGT · Multiview pickup

close assisted 93355-2 · expert_press on 6002, valid start True, closed at end for 0.0 s, returned after left motion False, matched prior control n/a. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-close/93355/2/summary.json).

<!-- entry multiview-intent-result-93374-0 -->
### 28 Dec 17:19 SGT · Multiview pickup

tip from reset 93374-0 · tcp on 1217, 0/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-tip/93374/0/summary.json).

<!-- entry multiview-intent-result-93270-5 -->
### 28 Dec 17:20 SGT · Multiview pickup

goal from reset 93270-5 · fixed on 7339, 1/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/5/summary.json).

<!-- entry multiview-intent-result-93398-0 -->
### 28 Dec 17:22 SGT · Multiview pickup

contact assisted 93398-0 · Replacement grasp on 1217, valid start True, measured hold True, lift 148.128 mm, duration 14.26 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-contact/93398/0/summary.json).

<!-- entry multiview-verified-teacher-44399a7a7c7973 -->
### 28 Dec 17:22 SGT · Multiview pickup

Matched corrections in local simulation, [report](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-teacher/evidence.json). Initial 12 releases yielded 1 verified rescue(s). Dev fine adjustments physically stable 5/10 vs 5/10 without. Keep those scenes separate. Replacement rescue labels 0. No automatic promotion.

<!-- entry multiview-intent-result-93355-3 -->
### 28 Dec 17:23 SGT · Multiview pickup

close assisted 93355-3 · long_outward on 6002, valid start True, closed at end for 10.44 s, returned after left motion True, matched prior control True. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-close/93355/3/summary.json).

<!-- entry multiview-intent-result-93404-0 -->
### 28 Dec 17:23 SGT · Multiview pickup

recenter from reset 93404-0 · event on 1217, 2/13 at 2400 ticks, stable lid 30.86 s, permission tick None, verified lift False, early action False, carry tick None, support holds 11, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-recenter/93404/0/summary.json).

<!-- entry multiview-intent-result-93270-7 -->
### 28 Dec 17:24 SGT · Multiview pickup

goal from reset 93270-7 · event on 6361, 2/13 at 2400 ticks, stable lid 9.66 s, permission tick 564, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/7/summary.json).

<!-- entry multiview-intent-result-93270-6 -->
### 28 Dec 17:24 SGT · Multiview pickup

goal from reset 93270-6 · reference on 6361, 2/13 at 2400 ticks, stable lid 47.96 s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/6/summary.json).

<!-- entry multiview-intent-result-93270-8 -->
### 28 Dec 17:26 SGT · Multiview pickup

goal from reset 93270-8 · fixed on 6361, 2/13 at 2400 ticks, stable lid 9.48 s, permission tick None, verified lift False, early action False, carry tick None, support holds 159, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/8/summary.json).

<!-- entry multiview-intent-result-93374-1 -->
### 28 Dec 17:26 SGT · Multiview pickup

tip from reset 93374-1 · tcp on 7339, 0/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-tip/93374/1/summary.json).

<!-- entry multiview-intent-result-93398-1 -->
### 28 Dec 17:28 SGT · Multiview pickup

contact assisted 93398-1 · Replacement grasp on 5962, valid start True, measured hold True, lift 145.186 mm, duration 15.76 s. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-contact/93398/1/summary.json).

<!-- entry multiview-intent-result-93404-1 -->
### 28 Dec 17:28 SGT · Multiview pickup

recenter from reset 93404-1 · event on 7339, 0/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-recenter/93404/1/summary.json).

<!-- entry multiview-verified-teacher-7d097eab37b47d -->
### 28 Dec 17:28 SGT · Multiview pickup

Matched corrections in local simulation, [report](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-teacher/evidence.json). Initial 12 releases yielded 1 verified rescue(s). Dev fine adjustments physically stable 5/10 vs 5/10 without. Keep those scenes separate. Replacement rescue labels 0. No automatic promotion.

<!-- entry multiview-intent-result-93374-2 -->
### 28 Dec 17:29 SGT · Multiview pickup

tip from reset 93374-2 · tcp on 6361, 1/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-tip/93374/2/summary.json).

<!-- entry multiview-intent-result-93270-9 -->
### 28 Dec 17:29 SGT · Multiview pickup

goal from reset 93270-9 · reference on 4628, 2/13 at 2400 ticks, stable lid 36.46 s, permission tick 1864, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/9/summary.json).

<!-- entry multiview-intent-result-93270-10 -->
### 28 Dec 17:29 SGT · Multiview pickup

goal from reset 93270-10 · event on 4628, 0/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/10/summary.json).

<!-- entry multiview-intent-result-93374-3 -->
### 28 Dec 17:31 SGT · Multiview pickup

tip from reset 93374-3 · tcp on 4628, 0/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-tip/93374/3/summary.json).

<!-- entry multiview-intent-result-93270-11 -->
### 28 Dec 17:31 SGT · Multiview pickup

goal from reset 93270-11 · fixed on 4628, 0/13 at 2400 ticks, stable lid None s, permission tick None, verified lift False, early action False, carry tick None, support holds 0, recenter steps 0. [Result](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/intent-goal/93270/11/summary.json).

<!-- entry multiview-evening-93685 -->
### 28 Dec 18:04 SGT · Multiview pickup

Follow-up job 93685, pickup, up to 2 GPUs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/plan.json).

<!-- entry multiview-evening-93707 -->
### 28 Dec 18:07 SGT · Multiview pickup

Follow-up job 93707, grasp, up to 1 GPUs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/grasp/plan.json).

<!-- entry multiview-evening-93712 -->
### 28 Dec 18:09 SGT · Multiview pickup

Follow-up job 93712, install, up to 1 GPUs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/install/plan.json).

<!-- entry multiview-evening-93713 -->
### 28 Dec 18:09 SGT · Multiview pickup

Follow-up job 93713, wipe, up to 1 GPUs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/wipe/plan.json).

<!-- entry multiview-evening-resume -->
### 28 Dec 18:12 SGT · Multiview pickup

Slurm accounting shows the last prior worker finished at 17:31:50 SGT on Dec 28, then no more GalBot trials ran until 18:07:20. Monitoring continued but the previous manifest was exhausted. Started a separate bounded campaign in ecm-reports with the user’s eight-GPU limit, preserving the earlier stop files and user-held decoder. The account scheduler counts a simple afterany pair once because those workers cannot overlap. New trials include 16 matched from-reset pickups, four assisted grasp tests, six assisted replacement trials and five assisted wipe tests.

Prior results explain the choices. Out of four recorded starts with permission, only the 1217 milestone trial reached recentering. Its first correction would be at tick 1976. We replay the prefix only for the assisted check. The 5962 wipe lost the load at 3956 before the floor point at 3992, so attempt alignment before descent. The tilted 1217 replacement settled close to the target but slipped before a deliberate release. Require controlled release and hand clearance. Compare viable controllers automatically, repeat fresh development starts and extend the leader. [Live status](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-evening.md). Evening follow-up is finite and closes by 23:59 SGT Dec 28. No submission or automatic promotion.

<!-- entry multiview-evening-clip-GalBot-evening-93685-0 -->
### 28 Dec 18:12 SGT · Multiview pickup

From-reset development preview, scene 1217, 3/13 at 3000 ticks. [Video](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-evening-93685-0.mp4).

<!-- entry multiview-eve-93685-0 -->
### 28 Dec 18:12 SGT · Multiview pickup

Job 93685 trial 0, pickup, scene 1217, from reset. event · 3/13 · stable 9.84 s, permission 576, adjustments 0, verified lift True, release 1128, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/0/summary.json).

<!-- entry multiview-eve-93685-1 -->
### 28 Dec 18:13 SGT · Multiview pickup

Job 93685 trial 1, pickup, scene 1217, from reset. event · 2/13 · stable 9.74 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/1/summary.json).

<!-- entry multiview-eve-93707-0 -->
### 28 Dec 18:13 SGT · Multiview pickup

Job 93707 trial 0, grasp, scene 1217, assisted. Correction enabled False, valid start True, adjustments 0, lift False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/grasp/93707/0/summary.json).

<!-- entry multiview-eve-93712-0 -->
### 28 Dec 18:16 SGT · Multiview pickup

Job 93712 trial 0, install, scene 1217, assisted. Tilt 0.0 · held True, release 3396, placed and clear True, final distance 34.78 mm. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/install/93712/0/summary.json).

<!-- entry multiview-eve-93713-0 -->
### 28 Dec 18:17 SGT · Multiview pickup

Job 93713 trial 0, wipe, scene 5962, assisted. align · verified handoff True, load lost at None, floor with retention False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/wipe/93713/0/summary.json).

<!-- entry multiview-eve-93707-1 -->
### 28 Dec 18:17 SGT · Multiview pickup

Job 93707 trial 1, grasp, scene 1217, assisted. Correction enabled True, valid start True, adjustments 3, lift False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/grasp/93707/1/summary.json).

<!-- entry multiview-eve-93685-3 -->
### 28 Dec 18:18 SGT · Multiview pickup

Job 93685 trial 3, pickup, scene 6361, from reset. event · 2/13 · stable 11.92 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/3/summary.json).

<!-- entry multiview-eve-93685-2 -->
### 28 Dec 18:19 SGT · Multiview pickup

Job 93685 trial 2, pickup, scene 6361, from reset. event · 2/13 · stable 12.98 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/2/summary.json).

<!-- entry multiview-eve-93712-1 -->
### 28 Dec 18:23 SGT · Multiview pickup

Job 93712 trial 1, install, scene 5962, assisted. Tilt 0.0 · held True, release 3264, placed and clear False, final distance 59.98 mm. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/install/93712/1/summary.json).

<!-- entry multiview-eve-93707-2 -->
### 28 Dec 18:23 SGT · Multiview pickup

Job 93707 trial 2, grasp, scene 1217, assisted. Correction enabled False, valid start True, adjustments 0, lift False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/grasp/93707/2/summary.json).

<!-- entry multiview-eve-93685-4 -->
### 28 Dec 18:24 SGT · Multiview pickup

Job 93685 trial 4, pickup, scene 3190, from reset. event · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/4/summary.json).

<!-- entry multiview-eve-93713-1 -->
### 28 Dec 18:24 SGT · Multiview pickup

Job 93713 trial 1, wipe, scene 5962, assisted. inset · verified handoff True, load lost at None, floor with retention False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/wipe/93713/1/summary.json).

<!-- entry multiview-eve-93685-5 -->
### 28 Dec 18:25 SGT · Multiview pickup

Job 93685 trial 5, pickup, scene 3190, from reset. event · 2/13 · stable 11.34 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/5/summary.json).

<!-- entry multiview-rollup-93685-3 -->
### 28 Dec 18:28 SGT · Multiview pickup

Increased job 93685 concurrency to 3 after checking available account capacity.

<!-- entry multiview-eve-93707-3 -->
### 28 Dec 18:28 SGT · Multiview pickup

Job 93707 trial 3, grasp, scene 1217, assisted. Correction enabled True, valid start True, adjustments 3, lift False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/grasp/93707/3/summary.json).

<!-- entry multiview-eve-93712-2 -->
### 28 Dec 18:29 SGT · Multiview pickup

Job 93712 trial 2, install, scene 1217, assisted. Tilt 0.5 · held True, release 3392, placed and clear True, final distance 39.59 mm. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/install/93712/2/summary.json).

<!-- entry multiview-eve-93685-6 -->
### 28 Dec 18:30 SGT · Multiview pickup

Job 93685 trial 6, pickup, scene 5962, from reset. event · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/6/summary.json).

<!-- entry multiview-eve-93685-7 -->
### 28 Dec 18:32 SGT · Multiview pickup

Job 93685 trial 7, pickup, scene 5962, from reset. event · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/7/summary.json).

<!-- entry multiview-eve-93713-2 -->
### 28 Dec 18:32 SGT · Multiview pickup

Job 93713 trial 2, wipe, scene 5962, assisted. align · verified handoff True, load lost at None, floor with retention False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/wipe/93713/2/summary.json).

<!-- entry multiview-eve-93685-8 -->
### 28 Dec 18:34 SGT · Multiview pickup

Job 93685 trial 8, pickup, scene 1217, from reset. fixed · 3/13 · stable 12.18 s, permission 692, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/8/summary.json).

<!-- entry multiview-eve-93712-3 -->
### 28 Dec 18:35 SGT · Multiview pickup

Job 93712 trial 3, install, scene 5962, assisted. Tilt 0.5 · held True, release 3204, placed and clear False, final distance 53.02 mm. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/install/93712/3/summary.json).

<!-- entry multiview-evening-clip-GalBot-evening-93685-9 -->
### 28 Dec 18:36 SGT · Multiview pickup

From-reset development preview, scene 1217, 4/13 at 3000 ticks. [Video](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-evening-93685-9.mp4).

<!-- entry multiview-eve-93685-9 -->
### 28 Dec 18:36 SGT · Multiview pickup

Job 93685 trial 9, pickup, scene 1217, from reset. fixed · 4/13 · stable 9.52 s, permission 576, adjustments 3, verified lift True, release 2440, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/9/summary.json).

<!-- entry multiview-eve-93685-10 -->
### 28 Dec 18:38 SGT · Multiview pickup

Job 93685 trial 10, pickup, scene 6361, from reset. fixed · 2/13 · stable 9.14 s, permission 552, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/10/summary.json).

<!-- entry multiview-eve-93713-3 -->
### 28 Dec 18:39 SGT · Multiview pickup

Job 93713 trial 3, wipe, scene 5962, assisted. inset · verified handoff True, load lost at None, floor with retention False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/wipe/93713/3/summary.json).

<!-- entry multiview-eve-93685-11 -->
### 28 Dec 18:40 SGT · Multiview pickup

Job 93685 trial 11, pickup, scene 6361, from reset. fixed · 2/13 · stable 9.7 s, permission 568, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/11/summary.json).

<!-- entry multiview-eve-93712-4 -->
### 28 Dec 18:40 SGT · Multiview pickup

Job 93712 trial 4, install, scene 1217, assisted. Tilt 1.0 · held True, release 3392, placed and clear True, final distance 40.13 mm. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/install/93712/4/summary.json).

<!-- entry multiview-eve-93685-12 -->
### 28 Dec 18:42 SGT · Multiview pickup

Job 93685 trial 12, pickup, scene 3190, from reset. fixed · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/12/summary.json).

<!-- entry multiview-eve-93685-13 -->
### 28 Dec 18:43 SGT · Multiview pickup

Job 93685 trial 13, pickup, scene 3190, from reset. fixed · 2/13 · stable 9.18 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/13/summary.json).

<!-- entry multiview-eve-93713-4 -->
### 28 Dec 18:45 SGT · Multiview pickup

Job 93713 trial 4, wipe, scene 6361, assisted. align · verified handoff True, load lost at None, floor with retention False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/wipe/93713/4/summary.json).

<!-- entry multiview-eve-93685-14 -->
### 28 Dec 18:46 SGT · Multiview pickup

Job 93685 trial 14, pickup, scene 5962, from reset. fixed · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/14/summary.json).

<!-- entry multiview-eve-93712-5 -->
### 28 Dec 18:47 SGT · Multiview pickup

Job 93712 trial 5, install, scene 5962, assisted. Tilt 1.0 · held True, release None, placed and clear False, final distance 141.0 mm. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/install/93712/5/summary.json).

<!-- entry multiview-evening-93879 -->
### 28 Dec 18:48 SGT · Multiview pickup

Follow-up job 93879, compare, up to 5 GPUs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/plan.json).

<!-- entry multiview-eve-93685-15 -->
### 28 Dec 18:48 SGT · Multiview pickup

Job 93685 trial 15, pickup, scene 5962, from reset. fixed · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/pickup/93685/15/summary.json).

<!-- entry multiview-eve-93879-0 -->
### 28 Dec 18:57 SGT · Multiview pickup

Job 93879 trial 0, compare, scene 5962, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/0/summary.json).

<!-- entry multiview-eve-93879-1 -->
### 28 Dec 18:57 SGT · Multiview pickup

Job 93879 trial 1, compare, scene 5962, from reset. reference · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/1/summary.json).

<!-- entry multiview-eve-93879-2 -->
### 28 Dec 18:57 SGT · Multiview pickup

Job 93879 trial 2, compare, scene 5962, from reset. fixed · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/2/summary.json).

<!-- entry multiview-eve-93879-3 -->
### 28 Dec 18:57 SGT · Multiview pickup

Job 93879 trial 3, compare, scene 6361, from reset. reference · 2/13 · stable 57.42 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/3/summary.json).

<!-- entry multiview-eve-93879-4 -->
### 28 Dec 18:57 SGT · Multiview pickup

Job 93879 trial 4, compare, scene 6361, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/4/summary.json).

<!-- entry multiview-eve-93879-5 -->
### 28 Dec 19:05 SGT · Multiview pickup

Job 93879 trial 5, compare, scene 6361, from reset. fixed · 4/13 · stable 11.56 s, permission 648, adjustments 2, verified lift True, release 1756, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/5/summary.json).

<!-- entry multiview-eve-93879-6 -->
### 28 Dec 19:06 SGT · Multiview pickup

Job 93879 trial 6, compare, scene 6841, from reset. reference · 3/13 · stable 12.94 s, permission 796, adjustments 0, verified lift True, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/6/summary.json).

<!-- entry multiview-eve-93879-7 -->
### 28 Dec 19:06 SGT · Multiview pickup

Job 93879 trial 7, compare, scene 6841, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/7/summary.json).

<!-- entry multiview-eve-93879-8 -->
### 28 Dec 19:06 SGT · Multiview pickup

Job 93879 trial 8, compare, scene 6841, from reset. fixed · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/8/summary.json).

<!-- entry multiview-eve-93879-9 -->
### 28 Dec 19:07 SGT · Multiview pickup

Job 93879 trial 9, compare, scene 6427, from reset. reference · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/9/summary.json).

<!-- entry multiview-eve-93879-10 -->
### 28 Dec 19:13 SGT · Multiview pickup

Job 93879 trial 10, compare, scene 6427, from reset. reference · 2/13 · stable 12.06 s, permission 968, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/10/summary.json).

<!-- entry multiview-evening-94006 -->
### 28 Dec 19:14 SGT · Multiview pickup

Follow-up job 94006, generalize, up to 5 GPUs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/plan.json).

<!-- entry multiview-eve-93879-11 -->
### 28 Dec 19:14 SGT · Multiview pickup

Job 93879 trial 11, compare, scene 6427, from reset. fixed · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/compare/93879/11/summary.json).

<!-- entry multiview-rollup-94006-6 -->
### 28 Dec 19:20 SGT · Multiview pickup

Increased job 94006 concurrency to 6 after checking available account capacity.

<!-- entry multiview-eve-94006-1 -->
### 28 Dec 19:22 SGT · Multiview pickup

Job 94006 trial 1, generalize, scene 8031, from reset. reference · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/1/summary.json).

<!-- entry multiview-eve-94006-0 -->
### 28 Dec 19:23 SGT · Multiview pickup

Job 94006 trial 0, generalize, scene 8031, from reset. fixed · 2/13 · stable 9.72 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/0/summary.json).

<!-- entry multiview-eve-94006-3 -->
### 28 Dec 19:23 SGT · Multiview pickup

Job 94006 trial 3, generalize, scene 3269, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/3/summary.json).

<!-- entry multiview-eve-94006-4 -->
### 28 Dec 19:23 SGT · Multiview pickup

Job 94006 trial 4, generalize, scene 9534, from reset. fixed · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/4/summary.json).

<!-- entry multiview-eve-94006-2 -->
### 28 Dec 19:23 SGT · Multiview pickup

Job 94006 trial 2, generalize, scene 3269, from reset. fixed · 2/13 · stable 45.72 s, permission 2728, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/2/summary.json).

<!-- entry multiview-eve-94006-5 -->
### 28 Dec 19:29 SGT · Multiview pickup

Job 94006 trial 5, generalize, scene 9534, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/5/summary.json).

<!-- entry multiview-eve-94006-6 -->
### 28 Dec 19:31 SGT · Multiview pickup

Job 94006 trial 6, generalize, scene 2107, from reset. fixed · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/6/summary.json).

<!-- entry multiview-eve-94006-7 -->
### 28 Dec 19:31 SGT · Multiview pickup

Job 94006 trial 7, generalize, scene 2107, from reset. reference · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/7/summary.json).

<!-- entry multiview-eve-94006-10 -->
### 28 Dec 19:31 SGT · Multiview pickup

Job 94006 trial 10, generalize, scene 5623, from reset. fixed · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/10/summary.json).

<!-- entry multiview-eve-94006-8 -->
### 28 Dec 19:31 SGT · Multiview pickup

Job 94006 trial 8, generalize, scene 4183, from reset. fixed · 2/13 · stable 11.24 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/8/summary.json).

<!-- entry multiview-eve-94006-9 -->
### 28 Dec 19:31 SGT · Multiview pickup

Job 94006 trial 9, generalize, scene 4183, from reset. reference · 2/13 · stable 11.4 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/9/summary.json).

<!-- entry multiview-eve-94006-11 -->
### 28 Dec 19:37 SGT · Multiview pickup

Job 94006 trial 11, generalize, scene 5623, from reset. reference · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/11/summary.json).

<!-- entry multiview-eve-94006-12 -->
### 28 Dec 19:39 SGT · Multiview pickup

Job 94006 trial 12, generalize, scene 7061, from reset. fixed · 3/13 · stable 67.5 s, permission 3440, adjustments 3, verified lift True, release 3836, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/12/summary.json).

<!-- entry multiview-eve-94006-13 -->
### 28 Dec 19:39 SGT · Multiview pickup

Job 94006 trial 13, generalize, scene 7061, from reset. reference · 3/13 · stable 76.44 s, permission 3876, adjustments 0, verified lift True, release 4408, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/13/summary.json).

<!-- entry multiview-eve-94006-14 -->
### 28 Dec 19:39 SGT · Multiview pickup

Job 94006 trial 14, generalize, scene 8817, from reset. fixed · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/14/summary.json).

<!-- entry multiview-evening-94120 -->
### 28 Dec 19:40 SGT · Multiview pickup

Follow-up job 94120, repeat, up to 5 GPUs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/plan.json).

<!-- entry multiview-rollup-94120-6 -->
### 28 Dec 19:40 SGT · Multiview pickup

Increased job 94120 concurrency to 6 after checking available account capacity.

<!-- entry multiview-eve-94006-15 -->
### 28 Dec 19:40 SGT · Multiview pickup

Job 94006 trial 15, generalize, scene 8817, from reset. reference · 3/13 · stable 70.98 s, permission 3968, adjustments 0, verified lift True, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/generalize/94006/15/summary.json).

### 28 Dec 19:47 SGT · Project session restart

Moved queue follow-up, clip generation and private reporting to the Monitors tab of the codex Zellij session. The previous ecm-reports session had accumulated 61 finished panes. Staged each replacement until its original process exited and verified one running instance per script. Archived and retired the idle old session. Left mec and fascinating-pigeon intact. No model, checkpoint, GPU allocation or policy change.

Use `zellij a codex` for Codex, Progress and Monitors. The live comparison at handoff is Slurm array 94120, paired repeat starts after generalization. Check `out/recheck/evening/watch.log`, `out/recheck/evening/repeat`, and the current Slurm queue before launching any new jobs. The evening controller may promote an eligible candidate to six longer previews. It stops scheduling at 23:59 SGT on Dec 28. Keep autonomous and assisted results separate. The older verified report tracks a different job set. The Progress tab shows current evening work. The two legacy helpers lid_followup.py and finish_progress.py still reference the retired session and should be checked before reuse.

Updated both legacy reporting helpers to target codex with --no-focus so they can run again without stealing the active terminal. Verified Python syntax and tested a temporary pane with /bin/true. No legacy campaign was relaunched.

<!-- entry multiview-eve-94120-3 -->
### 28 Dec 19:48 SGT · Multiview pickup

Job 94120 trial 3, repeat, scene 3269, from reset. fixed · 3/13 · stable 10.3 s, permission 608, adjustments 3, verified lift True, release 1132, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/3/summary.json).

<!-- entry multiview-eve-94120-4 -->
### 28 Dec 19:49 SGT · Multiview pickup

Job 94120 trial 4, repeat, scene 9534, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/4/summary.json).

<!-- entry multiview-eve-94120-2 -->
### 28 Dec 19:50 SGT · Multiview pickup

Job 94120 trial 2, repeat, scene 3269, from reset. reference · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/2/summary.json).

<!-- entry multiview-eve-94120-5 -->
### 28 Dec 19:50 SGT · Multiview pickup

Job 94120 trial 5, repeat, scene 9534, from reset. fixed · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/5/summary.json).

<!-- entry multiview-eve-94120-0 -->
### 28 Dec 19:50 SGT · Multiview pickup

Job 94120 trial 0, repeat, scene 8031, from reset. reference · 2/13 · stable 11.26 s, permission 728, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/0/summary.json).

<!-- entry multiview-eve-94120-1 -->
### 28 Dec 19:50 SGT · Multiview pickup

Job 94120 trial 1, repeat, scene 8031, from reset. fixed · 2/13 · stable 9.56 s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/1/summary.json).

<!-- entry multiview-eve-94120-6 -->
### 28 Dec 19:56 SGT · Multiview pickup

Job 94120 trial 6, repeat, scene 2107, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/6/summary.json).

<!-- entry multiview-eve-94120-7 -->
### 28 Dec 19:58 SGT · Multiview pickup

Job 94120 trial 7, repeat, scene 2107, from reset. fixed · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/7/summary.json).

<!-- entry multiview-eve-94120-9 -->
### 28 Dec 19:58 SGT · Multiview pickup

Job 94120 trial 9, repeat, scene 4183, from reset. fixed · 2/13 · stable 10.32 s, permission 600, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/9/summary.json).

<!-- entry multiview-eve-94120-11 -->
### 28 Dec 19:58 SGT · Multiview pickup

Job 94120 trial 11, repeat, scene 5623, from reset. fixed · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/11/summary.json).

<!-- entry multiview-eve-94120-8 -->
### 28 Dec 19:59 SGT · Multiview pickup

Job 94120 trial 8, repeat, scene 4183, from reset. reference · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/8/summary.json).

<!-- entry multiview-eve-94120-10 -->
### 28 Dec 19:59 SGT · Multiview pickup

Job 94120 trial 10, repeat, scene 5623, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/10/summary.json).

<!-- entry multiview-evening-94231 -->
### 28 Dec 20:00 SGT · Multiview pickup

Follow-up job 94231, cross, up to 3 GPUs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/cross/plan.json).

<!-- entry multiview-cross-ablation-94231 -->
### 28 Dec 20:00 SGT · Multiview pickup

Job 94231 isolates two changes that were bundled. Cross the original versus fixed-horizon opening correction with right-wrist recentering off versus on, on 1217, 6361, 3269 and 7061. All four are previously used development scenes with known reach opportunities. The primary checks are no early permission, measured lift after closure and verified stable placement after release. Record trigger frequency and never attribute a pre-trigger difference to recentering. Rotate order across scenes. Sixteen 4800-tick previews, up to three GPUs, separate from the extended selection. No fresh-start performance claim.

### 28 Dec 20:03 SGT · night-wipe

Job 94267, 6 trials on up to 1 GPUs. Five previous retained grips never descended. Compare direct descent and inward correction on three validated prefixes with measured wrist error, loss checks and floor then positive X wall evidence. Assisted only. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-wipe/plan.json)

<!-- entry multiview-eve-94120-12 -->
### 28 Dec 20:05 SGT · Multiview pickup

Job 94120 trial 12, repeat, scene 7061, from reset. reference · 2/13 · stable 9.78 s, permission 1720, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/12/summary.json).

### 28 Dec 20:06 SGT · night-wipe

Raised concurrency on 94267 from 1 to 2 after Slurm confirmed spare account capacity.

<!-- entry multiview-eve-94120-13 -->
### 28 Dec 20:06 SGT · Multiview pickup

Job 94120 trial 13, repeat, scene 7061, from reset. fixed · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/13/summary.json).

<!-- entry multiview-eve-94120-14 -->
### 28 Dec 20:06 SGT · Multiview pickup

Job 94120 trial 14, repeat, scene 8817, from reset. reference · 3/13 · stable 13.36 s, permission 692, adjustments 0, verified lift True, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/14/summary.json).

<!-- entry multiview-evening-94294 -->
### 28 Dec 20:07 SGT · Multiview pickup

Follow-up job 94294, extended, up to 3 GPUs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/extended/plan.json).

<!-- entry multiview-eve-94120-15 -->
### 28 Dec 20:07 SGT · Multiview pickup

Job 94120 trial 15, repeat, scene 8817, from reset. fixed · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/repeat/94120/15/summary.json).

<!-- entry multiview-cross-94231-1 -->
### 28 Dec 20:10 SGT · Multiview pickup

Original opener and recentering on 1217 reached 4/13. Verified pack after release, no verified sponge pickup. [Clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-evening-94231-1.mp4). Distinct first commands in the earlier scene-matched comparisons prevent attributing this to the adjustment alone.

### 28 Dec 20:17 SGT · Team operating plan, comparison design and early physical results

The user approved one lead and three specialist roles. I own GPU allocation, integrations and acceptance decisions. The main policy specialist handles carry, packing and sponge entry, the wiping specialist handles retention and individual faces, and the reviewer checks timing, controls and later phases. I check any intervention authored by the reviewer independently. [Team plan](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-team-plan.md) and [team status](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-team-status.md). The evening monitor keeps its original stop. The active team can launch finite follow-up batches separately through the codex session, with the shared submission lock, all STOP checks, pending reservations and up to eight GPUs. The held decoder and unrelated sessions remain untouched.

The 60 completed earlier previews reached 27 stable lids, 17 permissions, 10 closes, 9 ordered lifts, 8 carries, 6 releases, two ordered packs and no sponge pickup. No verified pack in the 32 generalization and repeat trials. Scores changed on ten of 16 repeat pairs with identical robot starts but different initial commands. Same seed does not guarantee an identical image. In 28 paired comparisons every first command differed, before the intended recenter action. Large blue-background differences coincided with larger command changes. We did not modify the simulator. New runs record input and proposal fingerprints, report whether interventions actually activated and treat same-seed repeats as clusters. [Independent audit](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-review/review.md).

The 15 evening starts under 85 degrees from three scenes never reached stable opening. In 490 disjoint historical previews the early stable event occurred 9/74 below 85 degrees and 196/416 otherwise. Both heading and parking error differed. Fitted a three-number robust approach goal over 38 distinct earlier successful scenes from documented public wrist and joint measurements, using five samples strictly before 1 cm lift and no later than tick 160. CPU checks on the 60 traces confirm the transform and preservation of all non-base commands. A four-arm analysis will separate XY feedback, heading, both and neither. This is a hybrid feedback addition, not an end-to-end GR00T result.

Both assisted 94267/0 and /1 retained the sponge and earned the positive X wall point on the same scene 5962 without floor credit. The strict floor-then-wall criterion is still false. We separately verify individual face contact using 13 fresh aligned wrist and finger-load samples around each event. [Assisted clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-night-wipe-94267-1.mp4). Keep the compact descent feedback and test pre-contact wrist roll to reach the floor. Independent scoring of these assisted trials never changes the 3/13 complete episode or 4/13 best shorter preview.

<!-- entry multiview-eve-94294-1 -->
### 28 Dec 20:19 SGT · Multiview pickup

Job 94294 trial 1, extended, scene 7621, from reset. reference · 4/13 · stable 9.14 s, permission 4056, adjustments 0, verified lift True, release 4572, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/extended/94294/1/summary.json).

<!-- entry multiview-eve-94294-0 -->
### 28 Dec 20:20 SGT · Multiview pickup

Job 94294 trial 0, extended, scene 9671, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/extended/94294/0/summary.json).

<!-- entry multiview-eve-94294-2 -->
### 28 Dec 20:22 SGT · Multiview pickup

Job 94294 trial 2, extended, scene 2418, from reset. reference · 1/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/extended/94294/2/summary.json).

### 28 Dec 20:27 SGT · night-style

Job 94386, 1 trials on up to 1 GPUs. Hold GR00T fixed. Compare the unchanged opening ensemble to two matched four epoch adaptations on 802 training demonstrations, with and without render agreement. Check 49 dev demonstrations and disjoint paired camera scenes before live testing. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-style/plan.json)

### 28 Dec 20:29 SGT · night-handoff

Job 94394, 8 trials on up to 2 GPUs. Compare the original and camera-centered approach plus measured hand withdrawal at four matched carry handoffs before placement. Two archived hits and two misses. Assisted development only, confirm wrist and gripper agreement and judge visual permission after physical placement. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-handoff/plan.json)

<!-- entry multiview-eve-94294-3 -->
### 28 Dec 20:29 SGT · Multiview pickup

Job 94294 trial 3, extended, scene 3541, from reset. reference · 4/13 · stable 9.22 s, permission 516, adjustments 0, verified lift True, release 932, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/extended/94294/3/summary.json).

### 28 Dec 20:30 SGT · night-chain

Job 94397, 8 trials on up to 1 GPUs. From reset on four development scenes. Compare the same control with RGB disc centering and measured 90 mm empty hand clearance before visual verification. Verify ordered lift, release, sponge permission, first action and activation in each arm. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-chain/plan.json)

### 28 Dec 20:31 SGT · Render robustness, a second placement and a rejected shortcut

The same 25 pairs of early recordings (21 unique simulator starts) have identical 360 commands and 90 samples of robot readings within a pair. Both camera streams can differ. The initial data index assumed a nonzero MP4 header frame count. Some valid fragmented streams report zero, so I switched to verifying every requested presentation timestamp, stream rate and actual frames. All 50 traces then passed. I trained the spatial opening heads for four epochs on the same 802 training demonstrations, once with the original objective and once with a cross-render consistency term. The original fine-tuned GR00T N1.7 backbone, models, simulator and test partition stayed unchanged. On six scene-disjoint camera pairs grouped by scene, wheel-command variation fell from 0.01984 for matched additional demonstration training to 0.01512 with consistency. Wrist disagreement fell from 10.42 to 8.57 mm. Wheel disagreement fell on all six. Left and right errors on 49 development episodes are 31.07 and 28.19 mm versus 31.31 and 28.43 mm. These are offline action metrics. A live comparison against the original and additional training is warranted. [Metrics](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-style/94386/0/summary.json)

Both new extended scenes 7621 and 3541 reached ordered packing in 94294 with the original policy. On 3541 the lid was stable at 9.22 s and packing was stable at 19.78 s. No sponge event followed. On 7621 the diagonal outline gave only 7 usable axis-aligned tray crops from 656 recorded frames. Rotated boxes recovered 655, but indiscriminate use added a mistaken permission on a failed placement. Require independent seated-disc evidence and review full lengths before any deployment. [3541 development clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-evening-94294-3.mp4)

All four 5962 assisted trials in 94267 earned positive X wall credit while holding, with no floor event. The 6361 tests earned floor points just before losing the sponge, with 11/13 and 8/13 valid observations, so neither counts as retained. A prior control withdrew after roughly 20 ticks of compression. Compare earlier unloading and moving the base to keep the arm inside the demonstrated range. Updated the read-only Progress pane in the codex project with the actual GPU tasks and per-worker ticks. No unrelated session or manually held job was changed.

<!-- entry multiview-eve-94294-4 -->
### 28 Dec 20:31 SGT · Multiview pickup

Job 94294 trial 4, extended, scene 6382, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/extended/94294/4/summary.json).

### 28 Dec 20:31 SGT · night-handoff-angle

Job 94401, 4 trials on up to 1 GPUs. Assisted carry handoff, compare original and independently corroborated tray registration on a successful 7621 carry and failed 7061 placement. Check genuine placement and reject spurious sponge permissions before any integration. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-handoff-angle/plan.json)

<!-- entry multiview-eve-94294-5 -->
### 28 Dec 20:33 SGT · Multiview pickup

Job 94294 trial 5, extended, scene 1978, from reset. reference · 0/13 · stable None s, permission None, adjustments 0, verified lift False, release None, premature False. [Evidence](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/evening/extended/94294/5/summary.json).

### 28 Dec 20:33 SGT · night-shift

Job 94411, 6 trials on up to 1 GPUs. Six assisted starts pairing early pressure unloading with or without measured base adjustment across two retained 5962 grasps and one 6361 grasp. Check contact, actual load and clearance through lift, using the same wrist orientation. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-shift/plan.json)

### 28 Dec 20:47 SGT · night-generalist-ref

Job 94496, 4 trials on up to 4 GPUs. Single native GR00T step-1000 policy trained on 16 demonstrations. Run both arms, both grippers and wheels directly from predicted chunks from reset at two action rates on two development starts, with an exact action ledger. No scripted task actions. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-ref/plan.json)

### 28 Dec 20:52 SGT · night-generalist-smoke

Job 94507, 2 trials on up to 2 GPUs. Verify gradients through the native GR00T action expert and learned history projection on two initializations. Check model reload and every action channel before the full 802-episode fit. No programmatic action interventions. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-smoke/plan.json)

### 28 Dec 20:53 SGT · night-generalist-fit

Job 94515, 8 trials on up to 8 GPUs. Eight single-policy GR00T full fits on all 802 training demonstrations, 165913 distinct windows each. Shared action head controls all 20 channels. Paired sampling tests measured history, future supervision, DiT finetuning and warm starts. Development screening on 49 separate episodes. No scripted actions. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-fit/plan.json)

### 28 Dec 20:54 SGT · Correction to the architecture and retirement of scripted results

The user requires a single generalist GR00T policy, with no programmed task actions. I had optimized the hybrid pipeline and presented an assisted contact result as progress. That does not meet the requested policy definition. I cancelled the remaining tasks in only my experimental arrays 94231, 94394, 94397, 94401 and 94411. The unrelated sessions and manually held decoder remain unchanged. The previous 4/13 preview and the 3/13 local completed run do not qualify for the model-only leaderboard. The old wipe clip used a recorded prefix and a feedback controller. All old scores and controller clips remain diagnostic history only.

Before retirement the assisted pressure comparison 94411/0 earned two supported events after the prefix. Through tick 2592 its commanded and measured state matched 94267/4. A 7.89 mm higher target initiated earlier unloading and prevented the previous collapse at tick 2608. No such withdrawal, contact threshold or programmed pose is part of the new policy. The offline camera tests recovered 17 valid lid approvals on 128 validation prefixes after excluding every known prior template scene. The visual and geometry gates are also excluded. The prototype bank includes 11 source videos overlapping the original validation pool. The reviewer caught it and supplied the exclusion mask. The authority to move passes exclusively to a learned policy.

[Expert demonstration 349](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-train-349-sponge.mp4) shows a brief closure and reopening, another close and a high transfer to the chamber, lower strokes, then raised wall strokes. Four earlier wipe heads were trained on 13,393 windows from 771 episodes with 48 development episodes. None of four W1 assisted evaluations achieved live contact credit. Those were specialist models and are retired. A training audit found 82 of 771 previously labelled episodes had intervening right-hand closure. The full-task data loader covers all training episodes including the ones missing those weak labels. It includes gripper changes regardless of the task stage.

The independent reviewer traced the 16-demo checkpoint to the training set, checked all 5,800 commands against the 1,162 returned chunks from 94496, and measured 0/13 in all four 1,450-step previews. Every one commanded closure at tick zero. No early gripper veto was used. These trials establish a poor reference, never a complete episode score. The previous cache at reset contained the first target as the previous action. The former native residual masked it. The new history loader discards that cache field entirely, reads only past base commands with a zero vector on reset, and uses measured wrists and joints.

CPU job 94505 matched action hashes and aligned 802 training episodes plus 49 development episodes over the full task. There are 165,913 training windows, drawn from 4,064,520 demonstration rows. 49 final test episodes stay sealed. The action representation has an exact inverse up to floating-point and quaternion equivalence on all 802 training episodes. Raw spatial, finger and four wheel commands come directly from the same native GR00T output without velocity masks, gripper thresholds or independent action rules. Two ten-update GPU tests in 94507 checked native action and state gradients, learned context, final transformer block, finite outputs and checkpoint reload.

Job 94515 tests one native GR00T action model per run. Compare matched history with forecast and current-state baselines for two independent sampling seeds, history alone, projection adaptation, and a second initialization from 96 episodes. The forecast is a training objective for the next 16, 36 and 72 recorded steps. It has no action path at inference. All variants use the same 802 episodes with extra training draws near changes of grip or driving. Validation includes the first four predicted actions on development episodes and traceable closed-loop simulation from reset, with no scripted action paths.

### 28 Dec 20:59 SGT · Generalist data and timing review at 21:00 SGT

Eight GR00T training workers are running. The first 402-episode comparison on the same seed and 1,003 development windows gives left/right wrist errors of 42.1/62.6 mm for current input, 79.5/91.4 mm for history alone, 45.0/56.6 mm with history and future predictions, and 43.9/54.6 mm for the projection-only adaptation with future prediction. These are offline measurements and no variant is promoted. Tracked auxiliary projection initialization separately from training seeds. Each checkpoint is checked for zero activity in unused action dimensions and no phase-controlled outputs.

802 training episodes provided 165,913 sampled windows covering 1,712,709 unique action rows, or 42.1%. The supplemental cache plan needs 171,431 additional starts to cover all 4,064,520 labels without touching the held-out examples. Measured jaw motion indicates 49.975 Hz, despite source video metadata at 30 fps. Keep 50 Hz execution and preserve causal image timing. 579 command patterns involving a brief close, release and reclose span a median of 87 rows. Only five fit into one 16-step chunk. The current 64-step history and a longer history need comparison. [Timing](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/generalist-demo/TIMING.md) and [current policy plan](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-team-plan.md).

### 28 Dec 21:02 SGT · night-generalist-live-a

Job 94602, 8 trials on up to 4 GPUs. One GR00T policy per episode from reset. Same two development starts, fixed 50 Hz clock and four predicted actions per update. Retain every raw flow output, input history, command and event for independent audit. No manual task control. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-live-a/plan.json)

### 28 Dec 21:02 SGT · night-generalist-dense

Job 94608, 16 trials on up to 1 GPUs. Complete the demonstration coverage with 171431 extra frozen GR00T observations across 802 training episodes. Preserve current action samples, causal histories, RGB parity and alignment checks. No simulator or evaluation actions. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-dense/plan.json)

### 28 Dec 21:04 SGT · night-generalist-dense

Raised concurrency on 94608 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 21:05 SGT · night-generalist-live-b

Job 94619, 8 trials on up to 2 GPUs. One GR00T policy per episode from reset. Same two development starts, fixed 50 Hz clock and four predicted actions per update. Retain every raw flow output, input history, command and event for independent audit. No manual task control. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-live-b/plan.json)

### 28 Dec 21:09 SGT · GR00T only · first full pass, timing diagnosis and revised comparison

94515 completed eight one-policy fits, all 802 training episodes per fit, 165,913 distinct cached input windows. Independent checks passed for all 24 saved checkpoints. A fixed 1,003-window sample of 49 development episodes gave right wrist error at four executed predictions of 42.0/42.8 mm with history plus a future-state auxiliary loss and 51.7/51.6 mm with current input only. Pilot96 initialization scored 39.5/40.4 mm. The measured-wrist persistence control scored 48.4 mm on the right and 21.0 on the left. Repeating the last gripper command gives 0.52% error, better than all 8 policies on this sparse sample. These are diagnostic comparisons only.

The independent reviewer reconstructed all 7,200 actions for the first four trials, 94602/0–3, under the identical reset 6361. Two had no points and two received a 1 cm lid event only. No stable opening. The models began raising the arms while the base still lagged the demonstrations. The correct response is to train the shared policy on synchronized motion and contact, with no scripted timing, speed or gripper correction. Additional training windows in 94608 will cover gaps in the action labels. A separate grid-aligned cache will include all 10,910 training gripper transitions in the first four executed actions, with 690 held-out transitions reserved for evaluation. We will compare full 49-episode predictions, counterfactual visual and state swaps, and model-only rollouts. Postpone any winner until the movement is verified in new starts.

### 28 Dec 21:10 SGT · night-generalist-dev

Job 94639, 8 trials on up to 1 GPUs. Score all eight trained GR00T checkpoints on all 9798 development windows. Save full action traces for an independent audit of every skill. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-dev/plan.json)

### 28 Dec 21:11 SGT · night-generalist-edges

Job 94641, 9 trials on up to 1 GPUs. Add 25292 training inputs at gripper transitions plus 1589 evaluation-only inputs using the verified native GR00T encoder. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-edges/plan.json)

### 28 Dec 21:11 SGT · night-generalist-modality

Job 94643, 8 trials on up to 1 GPUs. Test the same eight models with controlled vision and state swaps across 980 queries from 49 development episodes. No training or policy fallback. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-modality/plan.json)

### 28 Dec 21:12 SGT · night-generalist-edges

Raised concurrency on 94641 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 21:16 SGT · How the next model comparison is isolated

Corrections from the reviewer. All 131 of the initial training recordings with exact reset joints come from a single recording batch. Those starts are stationary at tick zero. Their median speed over a predicted chunk is 0.137 m/s, consistent with 0.082–0.165 in the first four learned runs. It would be wrong to force the base faster on reset. Matched first wrist displacement, however, was at most 2.56/2.86 mm at the 90th percentile, versus model commands 47–107 mm from measured wrists. The correct wrist coordinate frame was verified from independent measured base and end effector poses, including during turns. The first eight live evaluations, 94602, gave 4 small lid events, 0 stable openings and 4 right closes, across 14,400 verified commands.

The next matched experiment keeps the original 802 episodes, exact optimizer update order and native GR00T action head. Compare absolute translations with measured-relative translations, each with and without passive caster readings. An additional condition omits passive casters and randomly masks proprioceptive features on 20% of training examples. Two seeds with identical held starts. Raw relative xyz in meters is converted with a single addition of the observed wrist origin for each query. All other channels remain unchanged. CPU job 94659 verified the conversion on 2,654,608 label rows and the reviewer reproduced every training statistic independently. Drive-wheel measurements remain. The model will never be told the episode ID, progress, duration or contact state.

Reason for further work. On matched donor inputs the first model's right-hand error increased 4.55 mm when exchanging images vs 118.74 mm when exchanging proprioception. Early approach speed was scarcely affected by the images. The first model captured 1 of 85 grid-aligned right grip changes in the original dev cache. Its temporal motion was compressed, with mean first-to-fourth displacement of 5.0 mm vs 17.7 mm on moving right-wrist targets. Trainable horizon embeddings, multi-step motion supervision and exact grid transitions are the next investigations, without hand edits to predictions.

### 28 Dec 21:19 SGT · night-generalist-motion

Job 94699, 8 trials on up to 2 GPUs. Matched measured-wrist translation and passive-wheel input study on 802 demos. Two seeds with the same draw schedule as 94515. GR00T alone emits all 20 commands. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-motion/plan.json)

### 28 Dec 21:22 SGT · night-generalist-approach

Job 94717, 3 trials on up to 1 GPUs. Complete the observed startup grid in the 131 train and 4 isolated development recordings beginning at the public simulator reset. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-approach/plan.json)

### 28 Dec 21:25 SGT · night-generalist-motion

Raised concurrency on 94699 from 2 to 3 after Slurm confirmed spare account capacity.

### 28 Dec 21:28 SGT · night-generalist-trial-a

Job 94740, 4 trials on up to 1 GPUs. Run matched reset previews from the new whole-task GR00T checkpoints. Preserve all raw predicted coordinates and actual commands for independent reconstruction. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-trial-a/plan.json)

### 28 Dec 21:30 SGT · Audit of 16 previews and decision on short-horizon motion

94602 and 94619 are complete. The reviewer independently accounted for all 7,200 policy queries and 28,800 issued actions in these 36-second previews from reset. 9 of 16 runs triggered the 1 cm lid scorer, 0 maintained an opening, 9 closed the right gripper before a stable opening. Current-observation only 0/4 small lifts, history without forecast 0/2, native history plus forecast 3/4, projections plus forecast 2/2, pilot96 plus forecast 4/4. Just two scene seeds. Retain the forecast for the next matched experiments and report no reliable success. Full split scoring (94639) found 38.92 and 40.35 mm right wrist errors for the pilot96 warm starts but neither predicted any of 338 stable releases at the correct index when asked four ticks earlier. The two native full history plus forecast seeds predicted only about 1% of releases in advance, then about 99.7% given the expert observation four ticks after. In the camera and state study (94643), eight models, 980 queries each and 24 matched donor cycles, swapping visual tokens increased right error by 3.47 mm versus 113.53 mm on state swap. Keep all three views. These results point to copying the observed grasp and posture. Report onset separately from background state accuracy.

The first two matched 94699 candidates trained end to end on all 802 original training episodes. On the sparse 1,003-window dev check the two measured-relative representations reduce left/right errors to 13.61/28.40 and 13.54/27.50 mm, but the first wrist movements on the four matched reset records remain 32–52 mm. Trial 94740 starts the first independent paired simulator comparison. The zero-start RGB cache 94717 now covers 131 relevant training episodes and 4 isolated dev episodes at every control query up to tick 160. There is no special treatment of the initial observation at inference.

For the next comparison I introduced a training-only loss on jointly moving wrists and base, including body-frame odometry at 4, 16 and 48 ticks (94696), causal feedback and step-to-step displacements (94715), and a disjoint loader that checks every prior input and raw-row association (94725 sampled preflight). At the first step the mean positional scale varies from 14 to 46 mm by axis, subsequent steps 1.3 to 5.6 mm. Compare predicting full offsets and predicting the first offset plus 15 increments. Compare ordinary linear velocity coordinates and a smooth invertible coordinate transform tuned on all 802 training episodes, plus an ablation of previous command inputs. No stop masks, extra hands, correction rules, phase prompts or controller selection. The inverse only reconstructs physical commands. The independent reviewer reproduced the prior actions to 5.96e−8 over 4,064,520 training rows and caught all 48 deliberately corrupted traces. A simulator outcome is still required. See out/recheck/generalist-audit/panels.md and out/recheck/generalist-demo/segments/94639 for evidence.

### 28 Dec 21:30 SGT · night-generalist-path

Job 94750, 8 trials on up to 1 GPUs. One GR00T model per fit. Learn wrist increments versus displacements, an invertible base representation and prior command feedback with exact onset labels. Same training draws for two seeds. All gripper moves, base and wrist commands remain direct model outputs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-path/plan.json)

### 28 Dec 21:30 SGT · night-generalist-devplus

Job 94753, 10 trials on up to 1 GPUs. Measure when each whole policy initiates hand changes on 690 development events and matched starts, preserving the pilot measurements for all original 9798 observations. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-devplus/plan.json)

### 28 Dec 21:37 SGT · night-generalist-path-b

Job 94795, 8 trials on up to 1 GPUs. Restart the matched trajectory study after correcting a validation invariant for invertible velocity coordinates. Run the complete score check before training and verify the full inverse for every representation. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-path-b/plan.json)

### 28 Dec 21:38 SGT · Retired 94750 and restarted only the affected comparison as 94795

The legacy midpoint report compared the three transformed base channels byte-for-byte with physical velocities. With the new invertible transform those values deliberately use different coordinates. The old assertion tripped at the first midpoint and no checkpoint from this comparison was eligible for scoring. Cancelled the remaining 94750 copies and preserved the failure log. Its replacement checks exact grip, rotation and wheel residual channels, the full forward-inverse round trip, and the untransformed identity control. It exercises development scoring once before training as well as at both checkpoints. The early score test and first 200 updates passed on 94795/0. The sampler, targets, network and runtime are unchanged. All eight slots were active again by 21:38 SGT.

Terminology correction. The whole-task fits control the robot throughout each preview. GR00T's visual-language backbone remained frozen throughout 94515 and 94699. The learned weights include the action and state projections, context encoder and selected native transformer parameters. The 94795 group also updates action position embeddings. Job 94778 found prior wrist command angular errors averaging 0.27°/0.97° for the first prediction vs 2.86°/9.64° for measured pose on development data. The reviewer found large angular jumps in both live model groups. Next test a reversible relative-pose representation, preserving feedback and verifying accumulated error in closed loop. The first 94740 preview earned zero and initiated right closure at 589. Earlier average errors alone cannot justify using it.

### 28 Dec 21:39 SGT · night-generalist-path-b

Raised concurrency on 94795 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 21:42 SGT · night-generalist-trial-b

Job 94882, 4 trials on up to 1 GPUs. Run matched reset previews from the new whole-task GR00T checkpoints. Preserve all raw predicted coordinates and actual commands for independent reconstruction. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-trial-b/plan.json)

### 28 Dec 21:42 SGT · night-generalist-pose

Job 94884, 8 trials on up to 1 GPUs. Test measured and last accepted wrist coordinates and training-only prior perturbation inside one native GR00T expert. All controls share visual inputs, target poses, 194742 unique starts, two seeds and the same optimizer. No correction at deployment. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-pose/plan.json)

### 28 Dec 21:43 SGT · night-generalist-trial-c

Job 94905, 8 trials on up to 1 GPUs. Run matched reset previews from the new whole-task GR00T checkpoints. Preserve all raw predicted coordinates and actual commands for independent reconstruction. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-trial-c/plan.json)

### 28 Dec 21:44 SGT · night-generalist-pose-b

Job 94913, 8 trials on up to 1 GPUs. Use full FP32 matrix products in wrist geometry, verify the complete physical round trip with the existing tolerance, measure comparison against reduced precision before training. Same paired GR00T studies. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-pose-b/plan.json)

### 28 Dec 21:48 SGT · night-generalist-v3-a

Job 95015, 2 trials on up to 1 GPUs. Matched model-only evaluations with checkpoint and code provenance, no manual actions. Verify the entire command and physical outcome trace after each run. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v3-a/plan.json)

### 28 Dec 21:55 SGT · Wrist geometry, precision failure and the next throughput test

The 94753 held-out evaluation covered ten earlier frozen checkpoints on all 11,495 observations across 49 dev recordings. None timed more than 2 of 343 right releases exactly. Across 339 stable release references with a single prediction four steps before actuation, measured-relative model 2519 anticipated 22 releases within four ticks and 279 were missing by the end of the predicted horizon. Do not use whole-sequence grip accuracy as evidence of initiation. See out/recheck/generalist-demo/segments/devplus/94753/anticipation.md.

For wrist orientation, 94806 independently fitted measured and previous-command scales and verified all 165,913 training windows. The four matched trials compare prior position and rotation coordinates, measured coordinates, measured position with prior rotation, and same-prior conditioning with a small coherent perturbation during training only. At reset there is no previous accepted pose, so the numerical reference is measured FK. Every predicted wrist command still comes from GR00T. The same images, current state and true physical target are used in training. The perturbation moves only the prior frame, and the targets and prior-to-measured residual are expressed in that frame. This is motivated by observed angular drift and by the proprioception-shift issue described in Adapt Your Body (https://arxiv.org/html/2506.23944v1). It is our own training ablation.

The first GPU preflight of the new pose model, 94884, failed at the physical rotation round trip even after autocast was disabled for geometry. I retired its other tasks before they trained. In 94913, switching to full float32 matrix products brought the maximum discrepancy from 0.00014737 to 0.000000238 on the exact same predictions. The original absolute tolerance of 0.000004 is unchanged. Live and development pose evaluations now explicitly use full float32 geometry. The first 94913 fit completed all 802 train recordings. Sparse checks were 5.31/11.30 mm wrist error and 6.02/6.51 mm first commands on the four matched resets. Copying previous commands is a strong stationary reference, so hold judgement for actual trajectories.

One sample of GPU load showed evaluation using 40% with 18.5 GiB-class memory, training 86%, and dense extraction 85%. This is a snapshot. Test two fixed independent simulator instances on one allocated card, check separate observation and command traces, wall time, ports and process isolation. Keep the same eight-GPU total. An equal nominal seed does not guarantee identical rendered backgrounds. We have observed both light and dark floors for the same seed and will compare distributions and repeat trials.

### 28 Dec 21:57 SGT · night-generalist-v3-pair

Job 95048, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v3-pair/plan.json)

### 28 Dec 21:58 SGT · One-hour review of model-only evidence and throughput decision

The first 28 audited 36-second previews from 94515, 94699 and 94795 account for 50,400 commands. 14/28 triggered the initial 1 cm event, 0/28 held the lid open and 13/28 closed the right hand before a stable opening. No stable result is attributed to GR00T beyond the brief lid event. The original 16-demo checkpoint has a separate four-run, zero-point reference. The first trajectory model in 95015 came closer to demo wrist speeds on scene 6361, and did not close the right hand early on either scene. Its angular jumps remain much larger than the demonstrations. See the 12-second, frame-aligned expert versus model video in outputs/GalBot-demo-541-vs-95015-0-1200.mp4.

At identical V3 draw schedules, predicting offsets from the current wrist gave 11.52/20.35 mm error versus 15.47/29.61 mm on cumulative increments, with sparse grip errors of 5.02% and 4.32%. Check actual first-contact outcomes on both starts. I launched 95048 to evaluate these two scenes independently on one card with the offset model. The paired harness pins the model, records distinct worker PIDs, ports, timings, histories, simulator logs and every model output. It must pass the same provenance check individually. We will compare allocated GPU seconds and completed preview throughput.

The V4 prior-anchor offline reference matters. Holding the previous expert command already scores 5.67/12.92 mm on the same observations, versus 5.31/11.30 mm with the model. Motion, angular resets and independently verified progress decide promotion. No pose model has been promoted. Reference for the relative action comparison is UMI (https://arxiv.org/html/2402.10329v1). Visual feature probes favor keeping spatial pooling of all three camera streams with motion history. The realized base start repeats to logged precision for each requested seed, but even identical seeds show different visual backgrounds. We will use the same seed sets with repetitions and separate visual checks.

### 28 Dec 21:59 SGT · night-generalist-v4-pair

Job 95057, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v4-pair/plan.json)

### 28 Dec 22:01 SGT · night-generalist-v3-score

Job 95063, 4 trials on up to 1 GPUs. Evaluate frozen whole-task GR00T functions on all 11495 verified held-out visual inputs. Quantify boundary shifts, onset and false switch behavior. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v3-score/plan.json)

### 28 Dec 22:05 SGT · night-generalist-v4-measured

Job 95097, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v4-measured/plan.json)

### 28 Dec 22:06 SGT · night-generalist-v4-score

Job 95104, 2 trials on up to 1 GPUs. Evaluate frozen whole-task GR00T functions on all 11495 verified held-out visual inputs. Quantify boundary shifts, onset and false switch behavior. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v4-score/plan.json)

### 28 Dec 22:09 SGT · night-generalist-v3-nominal

Job 95133, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v3-nominal/plan.json)

### 28 Dec 22:12 SGT · night-generalist-render

Job 95177, 1 trials on up to 1 GPUs. Offline training episode 1 camera readback only. Four recorded poses, 32 paired base perturbations, four repeat controls. No actions or evaluation. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-render/plan.json)

### 28 Dec 22:14 SGT · night-generalist-v4-nominal

Job 95207, 2 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v4-nominal/plan.json)

### 28 Dec 22:14 SGT · night-generalist-v3-controls

Job 95209, 2 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v3-controls/plan.json)

### 28 Dec 22:14 SGT · night-generalist-pose-b

Raised concurrency on 94913 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 22:18 SGT · night-generalist-pose-b

Raised concurrency on 94913 from 2 to 3 after Slurm confirmed spare account capacity.

### 28 Dec 22:18 SGT · night-generalist-v3-replica

Job 95269, 4 trials on up to 1 GPUs. Evaluate frozen whole-task GR00T functions on all 11495 verified held-out visual inputs. Quantify boundary shifts, onset and false switch behavior. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v3-replica/plan.json)

### 28 Dec 22:19 SGT · night-generalist-v4-jitter

Job 95284, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v4-jitter/plan.json)

### 28 Dec 22:20 SGT · Paired previews, cross-checks, and why physical late starts are separate

Two independent GR00T simulators on one GPU preserve separate ports, histories, RGB streams and command ledgers. The first V3 pair 95048 completed in about 264 s vs 514 s summed for separate early checks. The V4 measured pair 95097 achieved 12.72 vs 7.00 control ticks per allocated GPU second on the same host across different models. This supports paired throughput experiments without raising the eight-GPU cap. None of these previews yielded a stable opening. The reviewer checked nominal 95133 near both training starting poses. Even there, there were no events, and unearned right closes appeared at 1220 and 1183 ticks. Initial pose mismatch alone is insufficient to explain the failure.

At 95057 V4 prior reduced initial angle spikes, but missed the actual measured angle later and reversed all 16 recorded right grip decisions relative to the forecast made 80 ms earlier on scene 6361. 95097 measured reduced tracking lag to ~3.6 degrees vs 14–16 degrees for 95057. Neither was a stable lift. On held-out recorded frames V4 prior improved moving right wrist error in wipe (13.8 vs 19.5 mm) and replacement (12.2 vs 21.7 mm) vs V3 displacement. It still moved ~10.6 instead of 21.3 mm over four commands, and 28.5% of the replacement hold checks predicted release. These are offline diagnostics only.

The user wants parallel progress beyond wiping. Fetched the single original archive matching held-out development episode 541 through the pinned Hugging Face revision and verified archive SHA and extracted HDF5. All 4,755 LeRobot controls match raw actions at offset 0 and raw obs/actions at offset 1. The same alignment for training example 1 differed by eight raw ticks. Joint and joint velocity readback were exact. Commissioned independent snapshot tests at t=1200 and 4048 in 541, plus t=816 and 3660 in training example 1. Only the initial state and past observations may be restored. Every command in the rollout must come from the trained model. Warm starts are excluded from all reset scores. A successful isolated replacement would still leave whole-task validation outstanding.

95177 produced 40 training-only observation renders with exact state readback and median 0.57 px sponge projection error against 38.7 px if stale. Two independent shards will compare slight initial pose changes and two floor appearances, then freeze paired native vision features. Pose labels are supervised targets for training only.

### 28 Dec 22:20 SGT · night-generalist-balance

Job 95297, 8 trials on up to 1 GPUs. GR00T from all 366173 nonoverlapping query starts. Two seeds and two wrist references compare balanced vs paired training objective with identical controller and action supervision. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-balance/plan.json)

### 28 Dec 22:23 SGT · night-generalist-late

Job 95326, 8 trials on up to 1 GPUs. Isolated V4 GR00T tests from one physical state per run. Development 541 and training 1. Two anchors and two skills. No official credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-late/plan.json)

### 28 Dec 22:23 SGT · night-generalist-render-v2

Job 95331, 2 trials on up to 1 GPUs. Two state-only training observer shards with 2048 unique perturbations and 256 held-out poses. Locked native GR00T features and no controls. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-render-v2/plan.json)

### 28 Dec 22:24 SGT · night-generalist-balance

Raised concurrency on 95297 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 22:24 SGT · night-generalist-render-v2

Raised concurrency on 95331 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 22:27 SGT · Full training coverage, calibrated sampling and evaluation lanes

The 16 partitions of 94608 completed. Checked every receipt against 802 distinct train records, with non-overlapping starts in original (165,913), edges (25,292), approach (3,537), and dense (171,431). The independent audit verified overlapping 24-D targets. The 366,173 unique starts cover 4,064,520/4,064,520 physical commands somewhere in their 16-step training targets. Across the four-step executed prefix positions it is 1,359,439 distinct rows, covering all 10,910 gripper changes and 20,960 matched early rows. No dev or test data used for optimization.

95297 is a controlled comparison. The previous 18.27% right-switch sampling rate exceeds the natural 1.05%, contributing to false closures. Every available window is used. Replace extra reversal draws with N/18 stable closed and N/36 stable open draws while retaining N/12 each for early approaches and arm motion. Reduce the timing penalty from 1.3 to 0.25. Per seed compare off vs 0.35 for an agreement penalty on overlapping right-gripper forecasts made four frames apart. Both anchors share exactly 12,855 disjoint strict pairs, without changes in either 12-tick past or following 16 labels. Two seeds give 457,872 and 457,824 examples, 6.25% and 6.24% switching. Independent reviewer confirmed both ordered training hashes. Rewards, phase gates, forced holds and postprocessing never enter the action path. All use the unmodified V4 runtime.

The first 95326 dev sponge readback passed at every state field and every one of its 880 commands matched GR00T. It moved the sponge 269 mm upward and held above +100 mm for 65 ticks, but there were only three chamber contact ticks and no recognized interior wiping. Check grip-relative position and contact traces before calling that a pickup. Warm starts have one state restoration and no contact-solver restart, and are excluded from the main tally. 95331 is extracting observation-only features for two background render modes.

The 131 exact-zero training starts were all in the 215 batch 2 archives. Four test downloads verified source hashes and recorded root poses. Fetch only the 16.7 GB state-only training batch 2 via the pinned HF revision for measured base, wrist and object labels. All three camera batches with much larger RGB archives remain local LeRobot-only except the one example already on disk. Do not download the other 1.4 TB or feed a state label to the actor.

### 28 Dec 22:27 SGT · night-generalist-late

Raised concurrency on 95326 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 22:28 SGT · night-generalist-balance

Raised concurrency on 95297 from 2 to 3 after Slurm confirmed spare account capacity.

### 28 Dec 22:29 SGT · night-generalist-v4-score-b

Job 95357, 4 trials on up to 1 GPUs. Evaluate frozen whole-task GR00T functions on all 11495 verified held-out visual inputs. Quantify boundary shifts, onset and false switch behavior. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v4-score-b/plan.json)

### 28 Dec 22:33 SGT · night-generalist-balance

Raised concurrency on 95297 from 3 to 4 after Slurm confirmed spare account capacity.

### 28 Dec 22:34 SGT · night-generalist-v4-frame

Job 95379, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v4-frame/plan.json)

### 28 Dec 22:37 SGT · night-generalist-spatial

Job 95432, 8 trials on up to 1 GPUs. One native GR00T with a learned scene forecast conditioned on public RGB and robot history. Match two seeds, supervised geometry and action coordinates. Training state targets on 216 demonstrations and two floor appearances. No runtime teacher. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-spatial/plan.json)

### 28 Dec 22:40 SGT · night-generalist-handoff-v4

Job 95498, 8 trials on up to 1 GPUs. Short held-carry and seated-closure physical diagnostics. One state restoration per run and all GR00T commands. No official credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-v4/plan.json)

### 28 Dec 22:41 SGT · Why V6 predicts the scene and future motion, and what it may control

On development snapshot 541 before sponge pickup, 95326/0 held and moved the sponge for 74 consecutive ticks, lifted to 269 mm above rest, struck the outside rim and lost it. It crossed at z=1.010 m vs expert 1.377 m. The gripper was still commanding closed at contact. In post-wipe snapshots 95326/2 and /3 both lifted the replacement. /2 carried to 490 mm above rest but moved the base +697 mm in world X before release versus expert −569 mm and dropped it off the table. /3 held to 340 mm and let go before the base moved far enough. The larger 445 mm free-flight peak is excluded from carried height. Both failed placement and closure. This supports teaching motion intent and clearance rather than suppressing open commands. The independent reviewer is reconstructing the action ledgers. 95498 will separately test entry with a held sponge and closure from a seated replacement. Those are assisted one-time resets only and may lack physical solver state.

All 215 state-only training archives plus training example 1 yielded 1,234,846 retained rows with matched action hashes and causal measured states. Batch 2 had 131 zero-offset and 84 nine-tick offsets, and batch 1 example 1 had an eight-tick offset. Every measured row passed independent world-EFF displacement verification within 1.77 µm. Nominal robot and chamber starting poses are constant but the sponge has 22 initial poses. At 48 ticks, command integration errors reach median 13.3 and p90 35.9 mm, which is too large for precise action supervision. Measured motion now replaces estimated future motion labels for these 216 episodes. The other 586 episodes keep original motion labels. All original action targets stay intact.

95432 V6 adds 4×4 spatial vision features per view to the existing native GR00T cross-attention. The model predicts base location, hinge opening, object poses and both gripper signals with 0, 48 and 112-tick targets plus 4/16/48 motion forecasts. It uses only its own predictions in training and serving. The network receives camera tokens, the same whole-task prompt, previous accepted command and causal proprioception. There is no scripted move, stage transition, release threshold, action overwrite or score access. 110,013 of 366,173 training starts have measured interaction supervision, plus two observation-only samples per batch from 2,048 training renders. Exclude the 256 render holdouts, all dev labels and all 49 sealed test episodes. 95331 verified training readouts in both floor appearances.

Compare a geometry objective against zero geometry weight with identical latent predictions, measured future labels and sampling. Separately compare 16 poses relative to one query origin in base axes, full wrist axes, and accumulated increments. The two latter differences are action representations. The V5 to V6 comparison alone cannot isolate one improvement. The independent reviewer verified fixed-frame moments and gradients through all heads. Native training gradients, CPU score paths and the 11,495-window V5/V6 coordinate inversions passed. Only counterfactual live tests can support promotion.

### 28 Dec 22:42 SGT · night-generalist-spatial

Raised concurrency on 95432 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 22:43 SGT · night-generalist-v5-overlap

Job 95511, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v5-overlap/plan.json)

### 28 Dec 22:44 SGT · night-generalist-balance

Changed array concurrency on 95297 from 4 to 3. Running trials continue uninterrupted. The next released reservation goes to parallel physical tests of the first two fully trained models so the six training workers do not delay evaluation.

### 28 Dec 22:46 SGT · night-generalist-v5-balance

Job 95542, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v5-balance/plan.json)

### 28 Dec 22:50 SGT · night-generalist-handoff-pickup-v5-prior

Job 95560, 4 trials on up to 1 GPUs. Paired physical tests from original pre-pickup states. Compare GR00T sponge and replacement behavior under exactly matched sensor histories. No official credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-pickup-v5-prior/plan.json)

### 28 Dec 22:51 SGT · night-generalist-handoff-delayed

Job 95593, 1 trials on up to 1 GPUs. One 1500-step dev 541 recovery trial from matched pre-rim grasp. Single fresh restoration, no previous rollout replay and no official credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-delayed/plan.json)

### 28 Dec 22:53 SGT · night-generalist-v5-dev

Job 95608, 4 trials on up to 1 GPUs. Evaluate frozen whole-task GR00T functions on all 11495 verified held-out visual inputs. Quantify boundary shifts, onset and false switch behavior. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v5-dev/plan.json)

### 28 Dec 22:58 SGT · night-generalist-v6-forecast

Job 95640, 1 trials on up to 1 GPUs. First two model-only previews for the scene forecasting model. Separate simulator processes at 6361 and 5523. Strictly camera, state and public feedback inputs. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v6-forecast/plan.json)

### 28 Dec 22:58 SGT · night-generalist-transport

Job 95649, 8 trials on up to 1 GPUs. Train GR00T with longer object, wrist and base displacement forecasts at 112, 240 and 352 ticks. Same sampled training windows, two seeds, compare long and identity losses and continuous feedback robustness. No actor rules. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-transport/plan.json)

### 28 Dec 22:59 SGT · Do not confuse grip statistics or floor contact with success

52 independently checked reset previews across V1–5 produced 21 first rises and no stable opening. In 95511/95542 the reviewer checked all 7200 executed commands. The overlap objective decreased forecast reversals and overall held-out grip error on one seed but increased the error on the 1589 boundary examples from 25.16% to 27.08%. On the paired live starts, right orientation error in the human pickup window rose from 54/52° to 155/139°. The front-right edge can physically fold the fingers while the model commands them open. Leave the overlap loss out of V7 and keep the same continuous action API.

95560/0 started from held-out recording 541 before pickup. GR00T carried the sponge for 2.70 s with 675 mm rise. At 1.19 m on descent it had 33 mm near-wall clearance, versus 246 mm in the expert. Grip remained commanded closed when the sponge collided and came loose. All 703 subsequent floor contact frames were unheld with under 0.34 mm horizontal movement. No wiping. 95560/1 raised 714 mm with 15 mm clearance and also lost it. 95498/7, restored from train 1 after placement, reached the closed angle only in the last four ticks. The hold is too short to claim stability and the restored dev scene did not close. A longer matched run is required. 95593 failed before observation with a child EOF. Isolate recorder output to resolve suspected contention and retain the original artifacts.

The reviewer measured 42/216 clear destination movements by 112 ticks after a pre-pickup query, increasing to 207/216 at 240 ticks. The 95560 closure and movement discrepancies favor supervision for where the object should be taken. Across 2044 arbitrary in-sample dataset windows grouped by unseen layouts for the probe, current RGB and proprioception separate the four object-intent classes with 89.3% balanced accuracy, 90.6% with 1 and 2 s lags. At first pickup identity is much easier. 95649 adds a continuous prediction of the three objects, both wrists and base at 112/240/352 ticks and an object-identity objective. Matched control has neither extra loss. A second arm has transport only, and a third varies input grip noise. All keep short-range scene supervision and the same native GR00T outputs. Independent CPU checks passed tags on 102518 of the 110013 measured starts and valid long-term targets on 108361/106444/104651. Live evaluation required. No privileged data, correct phases or timers enter the actor.

### 28 Dec 23:01 SGT · night-generalist-handoff-closure400

Job 95660, 2 trials on up to 1 GPUs. Two measured V4 closure probes extended to 400 ticks. Training 1 and development 541 matched to 95498 trial 7 and 5. Private per-run recorder, no official credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-closure400/plan.json)

### 28 Dec 23:03 SGT · night-generalist-handoff-delayed-retry

Job 95663, 1 trials on up to 1 GPUs. Retry 95593 after Isaac startup failed before observation. Private per-trial recorder output and child traceback capture, otherwise identical 1500-step dev 541 diagnostic. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-delayed-retry/plan.json)

### 28 Dec 23:03 SGT · night-generalist-v6-control

Job 95664, 1 trials on up to 1 GPUs. Two model-only reset previews of the matched V6 control without extra geometry supervision. Check against the same 6361 and 5523 scenes and same seed. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v6-control/plan.json)

### 28 Dec 23:07 SGT · night-generalist-handoff-pickup-v6-forecast

Job 95719, 4 trials on up to 1 GPUs. Paired physical tests from original pre-pickup states. Compare GR00T sponge and replacement behavior under exactly matched sensor histories. No official credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-pickup-v6-forecast/plan.json)

### 28 Dec 23:08 SGT · night-generalist-transport

Raised concurrency on 95649 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 23:11 SGT · night-generalist-v6-dev

Job 95733, 2 trials on up to 1 GPUs. Evaluate frozen whole-task GR00T functions on all 11495 verified held-out visual inputs. Quantify boundary shifts, onset and false switch behavior. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v6-dev/plan.json)

### 28 Dec 23:13 SGT · night-generalist-handoff-v6-forecast

Job 95744, 4 trials on up to 1 GPUs. Matched physical tests from the pre-rim sponge grasp or seated replacement. GR00T policy only. Separate from reset score. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-v6-forecast/plan.json)

### 28 Dec 23:14 SGT · night-generalist-v6-wrist

Job 95753, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v6-wrist/plan.json)

### 28 Dec 23:15 SGT · Whole-body reference frames and the two failures exposed by the reviewers

Read Wu et al., https://arxiv.org/html/2612.37522v1 §§3,5,6, especially the difference between hinge progress and hand slip in the moving handle frame. Acting in Meters https://arxiv.org/html/2609.18243v1 motivates an object-relative auxiliary inside the learned policy. We only adapt the supervision idea, without their joint ICT denoiser, point cloud or inference correction. MoPA https://arxiv.org/html/2609.12081v1 and InCoM https://arxiv.org/html/2602.23024v4 suggest keeping shared observations while allowing base and hands to emphasize different features. DreamTrajectory https://arxiv.org/html/2608.01381v1 motivates a time-synchronized trajectory test. Preserve every action from one learned model and keep geometry out of the observation path.

The independent reviewer found a 63–67 mm shortfall in the reach direction and 35–39 mm excess height near first right-bar approach in paired V6 grounded runs. Even perfect per-frame planar alignment left a 44–53 mm shape residual across six hand landmarks by tick 240. Both hands were commanded open across the corresponding demonstration window in all 216 measured recordings. Jaw opening alone cannot determine support. The geometric pad boxes are proxies. The V6 control reached a 1 cm lid event in one of two scenes. Both V6 variants produced zero stable openings. Reviewer has checked 56 short reset rollouts through these trials, 24 with the first lift point, no stable opening. Do not count restored tests toward this score.

Label work locked 216 measured opening trajectories, 421 additional high-confidence style estimates from public kinematics, and 165 unknowns. Of 179 accepted leave-one-out predictions, 177 agreed on hand and style. Predictions affect training sampling only. No estimated handle geometry. CPU job 95728 stopped on an assertion that identified duplicate picks when random bins shared a rounded boundary. Corrected by drawing from disjoint integer bins, rechecked 802/802, kept the failed run isolated. Job 95741 verified 26,117 unique cached starts. This includes 12,832 retention starts, 13,792 opening starts and 6,730 near contact. Overlap is deduplicated. Training comparisons use the same warm weights and retention draw with an auxiliary loss on or off. Planned matched cohorts each include 26 measured plus 52 estimated training demonstrations.

V4 trial 95660/0 restored from training episode 1 with part already seated, remained closed for 226 ticks, left pad near panel. Matched development 541 in 95660/1 stayed open 85.75 degrees with pad ≥43.8 mm away. Episode 541 retry 95663/0 lost sponge by 134 and had zero supported wipe. 95560/3 lifted a replacement by 545 mm and moved it 436 mm in the expert direction, still 322 mm off target. V6 grounded 95719/0 dropped the sponge after negative near-wall clearance despite continued grip command. V6 control 95719/1 kept it through 880 but hit the lip and withdrew. New verified clearance-v1 targets measure both pad and sponge gaps with continuous hand support, for training-only comparisons. No generalist success beyond the first point from reset.

### 28 Dec 23:18 SGT · night-generalist-open

Job 95770, 18 trials on up to 1 GPUs. Matched continuations from the full 802-episode GR00T V6 checkpoint. Two adaptation seeds. Identical retention draws with 78-demo cohorts and training-only finger-to-moving-bar losses on and off. Unchanged inference. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-open/plan.json)

### 28 Dec 23:19 SGT · night-generalist-handoff-v6-2000

Job 95772, 1 trials on up to 1 GPUs. Extended grounded V6 restored in-hand local carry. Check wall support and continued motion with every command learned, private recorder, no score claim. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-v6-2000/plan.json)

### 28 Dec 23:21 SGT · night-generalist-v7-joint

Job 95782, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v7-joint/plan.json)

### 28 Dec 23:23 SGT · night-generalist-v8-opening-0

Job 95794, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v8-opening-0/plan.json)

### 28 Dec 23:26 SGT · night-generalist-sync

Job 95803, 8 trials on up to 1 GPUs. Survey-inspired dense whole-body trajectory prediction. Full matched training on 802 demonstrations with split versus shared queries, trajectory loss on versus off and two seeds. GR00T predicts all commands. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-sync/plan.json)

### 28 Dec 23:26 SGT · night-generalist-v8-opening-1

Job 95816, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v8-opening-1/plan.json)

### 28 Dec 23:28 SGT · night-generalist-v8-open-replicate

Job 95853, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v8-open-replicate/plan.json)

### 28 Dec 23:30 SGT · night-generalist-spatial

Changed array concurrency on 95432 from 2 to 1. Running trials continue uninterrupted. One remaining replication at a time leaves capacity for measured wrist re-anchoring and late-task comparisons.

### 28 Dec 23:30 SGT · night-generalist-transport

Changed array concurrency on 95649 from 2 to 1. Running trials continue uninterrupted. V7 joint did not yet improve stable openings. Continue the matched second seed at one GPU, releasing one slot on completion of the current pair.

### 28 Dec 23:31 SGT · night-generalist-handoff-v6-dev601

Job 95882, 2 trials on up to 1 GPUs. Independent assisted local probes on development 601 before left pickup and after transfer to right. Separate from the reset score. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-v6-dev601/plan.json)

### 28 Dec 23:32 SGT · night-generalist-measured

Job 95893, 4 trials on up to 1 GPUs. Measured wrist origin versus prior accepted command after the reviewer found large command accumulation. Match full V6 training, base-axis and wrist-axis coordinates with two seeds. No command intervention. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-measured/plan.json)

### 28 Dec 23:33 SGT · First model-only stable opening. Reject the checkpoint for uncontrolled target drift

95794 scene 5523 earned 2/13 in a 1,200-tick preview using one learned GR00T policy and one task prompt. At tick 176 the right support pad was within +3.3, +1.5, −14.7 mm of the right bar center in the proxy measurement. First centimeter at tick 179, right jaw command closed at 284 adjacent to the rising handle, stable event at tick 696 (13.92 s). Left hand helped. The hand drifted back toward the outside after release and the original object was still inside. Scene 6361 scored 1. Exact command readback for all 2,400 ticks. Matching 95816 plain control got 1/13 on both starts. The active 95853 repeat was submitted for reproducibility before the full drift finding. The comparison is too small to credit distance supervision.

Signed wrist check found simulated targets at tick 1199 of −3.298 m measured 0.848 m (5523 right z) or +5.907 m measured 1.638 m (6361). Unacceptable for promotion. The original command-relative output can accumulate mismatch. V4 prior-origin runs exceeded 250 mm tracking error consistently in 4/4 matched starts, measured XYZ in 0/4, measured XYZ plus prior rotation 0/2. Shift the next training coordinate origin to measured wrists with the same frame, draws, visual inputs and 16 targets. Compare rotation references separately. Do not alter simulator outputs, apply postprocessing or scripted corrections.

Rechecked 95744/0 on every recorded tick. Earlier spot estimate of 0.86 s uninterrupted contact was wrong, first uninterrupted interval lasted 25 ticks (0.50 s, 8.2 mm), later 65 consecutive contact ticks (1.30 s) with 31 uninterrupted paired ticks covering 45.2 mm. Grounded 95772 extended independent restored test supported x+ contact for 102 and 140 ticks, including sliding and rotation, lost grip tick 456–460 with continued close command, first commanded release 863. Zero supported floor ticks. No wiping completion. Control 95744/2 had 86 uninterrupted paired-contact ticks and 25.8 mm motion. Re-rendered images differ, comparisons need repeats. Next fit will prioritize path on entry, retention, motion under hand support and signs of slip.

Both V8 and V9 passed the 11,495-query reference checks. The V9 split and shared query models passed CPU gradient and shape tests before dispatch. Trajectory guidance uses 16 predicted future wrist deltas from current public features in the query base frame, grouped into four context tokens, and direct prediction by the native GR00T action head. Split versus shared visual queries crossed with trajectory supervision on or off, both seeds across full 802 trajectories. No benchmark result yet. Local reading note in outputs/GalBot-whole-body-survey.md.

### 28 Dec 23:35 SGT · night-generalist-measured

Raised concurrency on 95893 from 1 to 2 after Slurm confirmed spare account capacity.

### 28 Dec 23:36 SGT · night-generalist-v8-opening-2-3-4

Job 95924, 3 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v8-opening-2-3-4/plan.json)

### 28 Dec 23:43 SGT · night-generalist-late-fit

Job 95949, 4 trials on up to 1 GPUs. V10 matched V6 continuations with 12 V8 retention and 12 late windows, held motion and signed clearance supervision on versus off, no inference changes. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-late-fit/plan.json)

### 28 Dec 23:50 SGT · night-generalist-support

Job 95980, 8 trials on up to 1 GPUs. Whole-task measured wrist origins with learned head camera bar, proprioceptive pad and individual wrist cues. Locked 322-episode geometry subset and all 802 action traces. Cross supervision with measured versus prior orientation and repeat two seeds. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-support/plan.json)

### 28 Dec 23:53 SGT · night-generalist-measured

Changed array concurrency on 95893 from 2 to 1. Running trials continue uninterrupted. Keep the second replication running serially after the current pair so the first two measured-origin checkpoints can be tested immediately.

### 28 Dec 23:53 SGT · Closing an apparent opening win and expanding measured supervision

The 95853 repeat of V8 far-gap failed. Scene 6361 completed 1,800 commands with a transient lift only. Scene 5523 accepted 1,557 commands before rejecting the next target as outside ±10 m. One incomplete failure counts as an attempt and its missing full flow trace is recorded separately. No further long runs on this variant. Focused far-plain 95816 reached no stable openings and also drifted. Mixed opening focus with or without the loss likewise achieved no stable opens on 95924/0 and /1. The full-task uniform continuation 95924/2 hit both stable events at 8.86 s and 6.62 s. Both 1,200-command ledgers verified. The camera review shows shell leverage, sag on 5523, and no extraction. Both jaw commands stayed open even as measured fingers closed from contact. Peak wrist tracking errors 2.776 m and 5.976 m disqualify this otherwise stronger comparator. No evidence that opening-specific weighting or the auxiliary caused the gain. A verified stable event is distinct from keeping the lid open, correct hand contact, or success from a full reset through the whole task. See outputs/GalBot-two-starts-95924-2-1200.mp4.

An independent tracking comparison located persistent wrist-command deviations before planned jaw closure. On affected steps above 250 mm, V8 far-gap moved the subsequent target further outward every time. A sustained deviation above the demonstration p99 (~198 mm over eleven 4-tick queries) is a diagnostic only. The V11 ablation changes the query origin to the actual measured wrist while keeping the training and evaluation data. V12 adds learned head-camera bar, proprioceptive pad and per-wrist relative estimates. It combines predicted values only. Compare a zero-loss latent model and measured versus previous rotations. Verified all 322 measured-episode masks, all gradients and mixed coordinate round trips before training. Actor never receives bar coordinates or measured object state.

Data expansion uses official training-only archive ranges at the original Hugging Face revision. The 586 larger archives total 1.411 TB so entire video transfers are unnecessary. Compared the sparse approach to a full local archive byte for byte in both retrieved segments, and independently verified matching actions, q, FK, quaternions and HDF5 dataset byte coverage. Two distinct decompression starts must agree over each recovered suffix. Missing chamber poses are marked NaN and excluded from every label, with no static filling. The recorded import is partial, so it cannot verify a SHA of each complete remote archive. Initial transfer recovered 167 of 583 remaining files after three probes. A reduced pose export added 75 over 168 attempts plus four test records. A bounded additional read is in progress for remaining training archives only. It requires consistent metadata references across two independent decompressions, discards ambiguous records, and preserves source hashes. No changes to original cameras, actions or evaluation recordings.

Development 601 is a contrasting left-to-right sponge handoff. From before pickup 95882/0 lifted only 4.49 mm, neither hand closed and no grasp was retained. From the recorded grasp after transfer 95882/1 entered with +83 mm near-wall clearance and held the sponge for 360 ticks, making zero wall or floor contact. This is a local diagnostic only. V10 tested a training-only late motion loss using 24,926 and 24,944 distinct starts, retaining all 802, matched with a zero-weight control. Its prior-reference inference remains under review. A measured-origin variant is planned. The handoff branch has just 14 plausible left-first table attempts among 802, with 13 transfers to the right. Collect matched data in training without supplying hand assignments in deployment.

### 28 Dec 23:54 SGT · night-generalist-v11-wrist

Job 95986, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v11-wrist/plan.json)

### 28 Dec 23:56 SGT · night-generalist-v9-split

Job 96006, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v9-split/plan.json)

### 28 Dec 23:58 SGT · Use actual wrist poses for the relative-action origin and expand verified base measurements

Why. V8 uniform continuation produced two stable-lid awards in 24 s from 6361 and 5523, then lost control. The reviewer found metre-scale pose errors after the target ran ahead of the wrist. Repeating the focused 95794 variant in 95853 reproduced neither success, with a simulator rejection on the second scene. Count that trial as failed. Stronger emphasis on the opening style or relative gap is unsupported.
Change. 95893 fits GR00T on measured position and orientation at each query start in two coordinate frames, preserving learned action history. 95986 evaluates the wrist frame. 96006 independently tests predicted bimanual trajectory conditioning plus separate camera queries. V14 will repeat only the all-task continuation draw with the measured anchors. Recovered 516 more exact training traces from the original pinned dataset through bounded reads. The additional traces need validation before joining the prior 216 in a separate v15 snapshot. Missing fixture labels stay masked. No inference logic controls either hand or the base.

### 28 Dec 23:59 SGT · night-generalist-v11-base

Job 96019, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v11-base/plan.json)

### 29 Dec 00:00 SGT · night-generalist-handoff-pickup-v10-motion

Job 96024, 4 trials on up to 1 GPUs. Paired physical tests from original pre-pickup states. Compare GR00T sponge and replacement behavior under exactly matched sensor histories. No official credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-pickup-v10-motion/plan.json)

### 29 Dec 00:04 SGT · night-generalist-groundsync

Job 96039, 6 trials on up to 1 GPUs. V15 combine measured positions and dense 16-tick bimanual prediction from 732 verified recordings with all 802 imitation episodes. Split and shared attention plus no trajectory loss control across two seeds. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-groundsync/plan.json)

### 29 Dec 00:08 SGT · night-generalist-handoff-fromzero-v11

Job 96110, 2 trials on up to 1 GPUs. Initial state only. Compare unmodified GR00T from empty history on a training and a development start. No expert actions or subsequent interventions. Off-score diagnostic. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-fromzero-v11/plan.json)

### 29 Dec 00:15 SGT · night-generalist-capacity

Job 96132, 1 trials on up to 1 GPUs. Training capacity diagnostic. Overfit one familiar training episode and compare on its own measurements and held-out control. No official score from this checkpoint. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-capacity/plan.json)

### 29 Dec 00:16 SGT · night-generalist-load-measured

Job 96135, 4 trials on up to 1 GPUs. V13 measured-coordinate GR00T continuations. Late motion and signed clearances on versus off with identical training draws and unchanged inference. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-load-measured/plan.json)

### 29 Dec 00:17 SGT · night-generalist-v8-opening-13

Job 96138, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v8-opening-13/plan.json)

### 29 Dec 00:18 SGT · night-generalist-handoff-fromzero-067

Job 96140, 2 trials on up to 1 GPUs. Matched poses using identical current sensors and no expert history. Diagnostic only and segregated from autonomous results. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-fromzero-067/plan.json)

### 29 Dec 00:19 SGT · Match the physical start before diagnosing a demonstration failure

96110 used measured-coordinate GR00T from empty history on the initial poses of training 067 and dev 541. No recorded action was sent, no scene was reset again, and this diagnostic has no official score. All initial measured robot and object fields matched. The camera floor and simulator caches can differ. Both lids moved by less than one degree. Over the first 160 ticks, right command error against the expert on training 067 went from 10.74 mm under the recorded context to 230.04 mm with self-generated motion. Dev 541 changed from 10.80 to 81.58 mm. Substituting live images at t0 accounted for under 3 mm. The expert starts diverge in their timing, so matching a single recording is a diagnostic and physical outcomes decide selection.

96132 applied 1,600 more updates with action labels from training 067 only and retained the camera-only regularizer. Early right command error on the familiar example fell from 10.74 to 8.71 mm. Held 541 worsened from 10.80 to 16.53 mm. Recheck both closed-loop in 96140. An independent analysis proposes adding explicit base pose to the public history. Our live trial verified that the two sensor estimates agree to 1.7 micrometres per coordinate. Converted using arm link FK and a fixed tool-to-sensor rotation. This operation changes only observations.

Recovered all 802/802 training sensor traces from original pinned data. The 366,173 train query starts now have verified fixed-frame trajectory targets. There are 36,330 valid offset labels per hand. The earlier 732-episode run remains pinned and independently valid. The new public-history branch compares the correct 802-episode features with the same network and a matched zero input. CPU attempt 96139 refused an incorrectly transcribed index hash. 96142 uses the original verified digest. No command overrides.

### 29 Dec 00:21 SGT · night-generalist-public

Job 96155, 4 trials on up to 1 GPUs. Two seeds of GR00T with measured world wrist and base history from the permitted EEF sensors or identical masked input. Matched all 802 episodes and learning schedules. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-public/plan.json)

### 29 Dec 00:29 SGT · Separate demonstration styles and keep the selected approach consistent across effectors

A fresh review of the released simulation and HDF5 data identified legal world-frame end-effector measurements. CPU 96142 verified 366,173 aligned starts in all 802 demonstrations with per-coordinate error below 2.7 micrometres when reconstructing the base from public sensors. 96155 is the matched all-episode measured pose history test. The sensor feature is present on both hands and no object coordinate goes into the model. The development-only sensor cache covers all 11,495 held-out queries and cannot contribute statistics. Fit-time metrics with a zero feature remain diagnostics.

Reviewer found that initial cameras distinguish human timing at 33% balanced accuracy, near chance. Approach motion later makes it predictable. An inconsistent average movement is a plausible failure. CPU 96167 separated 802 traces into 12 groups without hand labels, explaining 78.8% of the dispersion in the normalized geometric features. They will be compared with four supervised human styles (101, 483, 102, 115, one unlabeled) and a constant-condition control. V19 uses one shared categorical embedding to condition the GR00T state token. Fit each prior by maximum likelihood on the corresponding training labels. Use its most probable class consistently throughout a test. No hand rule, points, elapsed time, labels or object location can select a live command. Score only by matched simulator rollouts.

96039_0 encountered CUDA illegal memory access in the final reset validation pass. It did not produce a final checkpoint. The retry keeps the same training draw, saves a non-deployable recovery copy before validation, and checks the reset cases individually. Other frozen runs remain unchanged.

### 29 Dec 00:29 SGT · night-generalist-route

Job 96178, 6 trials on up to 1 GPUs. Train one GR00T policy with measured public pose and a categorical trajectory latent. Compare timing and hand classes versus unsupervised clustering and constant controls on both seeds. No phase or hand routing. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-route/plan.json)

### 29 Dec 00:31 SGT · night-generalist-v12-contact

Job 96185, 2 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v12-contact/plan.json)

### 29 Dec 00:39 SGT · night-generalist-handoff-pickup-v13-measured

Job 96217, 4 trials on up to 1 GPUs. Paired physical tests from original pre-pickup states. Compare GR00T sponge and replacement behavior under exactly matched sensor histories. No official credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-pickup-v13-measured/plan.json)

### 29 Dec 00:41 SGT · night-generalist-v17-base

Job 96227, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v17-base/plan.json)

### 29 Dec 00:45 SGT · night-generalist-alignment-public

Job 96244, 4 trials on up to 1 GPUs. Compare verified shifted starts with their original controls under identical labels and dropout masks. Both receive the same 802-episode rehearsal data. No external controller or trajectory replay. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-alignment-public/plan.json)

### 29 Dec 00:51 SGT · night-generalist-v19-joint

Job 96261, 1 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v19-joint/plan.json)

### 29 Dec 00:52 SGT · Separate arrival, alignment and contact failures

Job 96185 measured and rotation variants each had one transient lift in two 24-second resets. Neither stabilized. Public sensor model 96155/0 passed 19,078 steps and trial 96227 had zero events in both matched resets. Independent reconstruction confirmed the two tools agree to within 1.6 μm. On 6361 the right support pad remained 33.6 mm away in the first 500 ticks. On 5523 the contact proxy underestimated failure because the axis crosses the bar plane 44.8 mm away from pad center, outside the pad. No right close was commanded. Keep paired shifted-start training and separately measure precontact posture.

The second groundsync worker also hit a CUDA error during final validation, and I held its three unstarted repeats 96039/3–5. Preserve earlier work and rerun with a pre-validation checkpoint. Reprioritized four unstarted second-seed sync fits 95803/4–7 behind fast matched rollouts. Release them with a spare reservation. V19 joint fit 96178/0 completed all 802 episodes, 366,173 windows. Alignment-public 96244 started from 96155/0 on original or shifted histories with identical sample draws. Route alignment preflight passed on 96178/0. All are for the same GR00T action interface.

### 29 Dec 00:52 SGT · Separate a public source snapshot from live artifacts

Published one new branch experiments/galbot-generalist-20261229 on the configured public remote. Verified it points at 1dde814cd6da898dce58590b5b604a0c8af9cdd3. main remains c7a04e42. The 423-file commit contains the generalist code and its local module dependencies, a worker template, a results record, and CPU checks. No raw log, data, model, rendered media, private workspace path or simulator checkout was included. All 415 staged Python files compiled. The earlier pilot test passed and three new tests confirmed both wrist-based poses, action round trips, prior-action indexing and history causality. Existing files with an extra blank line at EOF were kept byte-for-byte where experimental plans pin hashes. The local dashboard now resolves its workspace using ECM_REPORT_WORKSPACE or an ignored local link. Later work remains local pending any further request.

### 29 Dec 00:56 SGT · night-generalist-v20-public

Job 96268, 4 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v20-public/plan.json)

### 29 Dec 00:57 SGT · night-generalist-alignment-route

Job 96271, 4 trials on up to 1 GPUs. Compare verified shifted starts with their original controls under identical labels and dropout masks. Both receive the same 802-episode rehearsal data. No external controller or trajectory replay. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-alignment-route/plan.json)

### 29 Dec 00:57 SGT · night-generalist-handoff-precutlate

Job 96273, 4 trials on up to 1 GPUs. Assisted diagnostics only. Restore each physical state once and prime only causal history of public observations. Require every subsequent action to be predicted by GR00T and verify all ledgers without score credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-precutlate/plan.json)

### 29 Dec 00:58 SGT · Matched reaching style improves first lift count only

Whole-task GR00T 96178/0 trained on all 802 demonstrations. On paired resets in job 96261, it briefly lifted at 5.00 and 5.94 s, up from 0 of 2 lifts with 96155/0. Both lids fell back before stability and neither hand received a close command during the 24 s runs. The first scene's right support pad stayed at least 64.5 mm separated from the handle before lift at the sampled instants. Contact elsewhere is possible. This is a 1/13 partial result on both, with no new completed benchmark. The uniform continuation still needs a trajectory sanity check even when it reaches stable opening.

Assisted dev 541 job 96217 from t1200, V13 motion and control lifted and moved the sponge with no chamber contact. Motion held closure 697 ticks, released off target, and recorded 683 ticks of coordinated hand and sponge motion. Control had 207 such ticks. At the same world X the expert took 178 ticks and retained 221 mm rightward extension whereas the two models crossed in 100–104 ticks with about 31 mm rightward extension. From t4048 the motion model also missed replacement. Matched late test 96273 compares the original V17 and V19 on the same initial physical states with their actual public tool inputs and past observations. Only compare the first 780 replacement ticks to V13. Job 96268 is testing matched V20 shifted starts and control. Job 96271 is training the V19 equivalent. These checks leave the live policy unchanged.

### 29 Dec 01:02 SGT · night-generalist-v23-euler

Job 96319, 2 trials on up to 1 GPUs. Run the frozen GR00T models using one native integration step from zero noise with identical reset seeds and four actions per observation. Check whether the last three integration steps are losing precision. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v23-euler/plan.json)

### 29 Dec 01:02 SGT · night-generalist-recovery-route

Job 96320, 4 trials on up to 1 GPUs. Paired demonstrations of free approach and expert-coordinated correction. Identical supervised examples and two fit seeds. The actor remains one model from complete sensor observations to all commands. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-recovery-route/plan.json)

### 29 Dec 01:07 SGT · night-generalist-v21-route

Job 96342, 4 trials on up to 1 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v21-route/plan.json)

### 29 Dec 01:39 SGT · night-generalist-handoff-precut17

Job 96527, 4 trials on up to 1 GPUs. Assisted diagnostics only. Restore each physical state once and prime only causal history of public observations. Require every subsequent action to be predicted by GR00T and verify all ledgers without score credit. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-handoff-precut17/plan.json)

### 29 Dec 01:39 SGT · night-generalist-v19-clusters

Job 96529, 2 trials on up to 2 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v19-clusters/plan.json)

### 29 Dec 01:39 SGT · night-generalist-v22-route

Job 96531, 4 trials on up to 2 GPUs. Two independent model-only evaluation scenes per GPU. Distinct processes, GR00T histories, simulators, recordings and action evidence. Check speed and memory without expanding the GPU budget. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v22-route/plan.json)

### 29 Dec 01:46 SGT · night-generalist-v23-dev20

Job 96632, 10 trials on up to 1 GPUs. Fixed 20-start development cohort for the V17 public GR00T model at Euler 1. Each trial runs 1700 ticks for early milestone checks only. Compare G1 on these same starts. The final 20 are sealed. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/night-generalist-v23-dev20/plan.json)

### 29 Dec 01:49 SGT · NVIDIA G1 smoke1 smoke

Job 96644 uses 1 GPU(s), 8 examples per rank, 4 accumulation steps, batch 32. Train the projector and entire diffusion head with trainable vision, frozen language, official GR00T weights and all 802 train episodes. [Manifest](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/runs/smoke1/train.json)

### 29 Dec 01:51 SGT · night-generalist-v23-dev20

Raised concurrency on 96632 from 1 to 2 after Slurm confirmed spare account capacity.

### 29 Dec 01:52 SGT · NVIDIA G1 galbot-g1a train

Job 96656 uses 2 GPU(s), 8 examples per rank, 2 accumulation steps, batch 32. Train the projector and entire diffusion head with trainable vision, frozen language, official GR00T weights and all 802 train episodes. [Manifest](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/runs/galbot-g1a/train.json)

### 29 Dec 01:53 SGT · NVIDIA G1 galbot-g1b train

Job 96664 uses 2 GPU(s), 8 examples per rank, 2 accumulation steps, batch 32. Mix 2% per episode split for full episode coverage. Train the projector and entire diffusion head with trainable vision, frozen language, official GR00T weights and all 802 train episodes. [Manifest](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/runs/galbot-g1b/train.json)

### 29 Dec 01:59 SGT · Continuing 346a77f with one learned policy

The GitHub update recommends demonstration playback as the primary controller. That would change the user's previous hard constraint. I explained the difference and kept deployed actions model-only. No new staged controller was run. G1 is the compatible priority. The 20-D legacy format is documented in the simulator and is projected to base velocity by the server. Two independent slot resets and 27 terminal slots pass the transport tests. Existing legacy previews neither count as G1 nor count as completed episodes.

I verified the untouched N1.7 shards, index, model config, processor config, statistics and embodiment map against revision 373d34e. NVIDIA source 83485ee4. Native preprocessing with default camera resize failed because head and wrist tensors differed. Letterboxing before stacking passed. I enabled official strict padding masks so training and serving use the same 16 active actions, 20 channels each. The language model stays frozen. Vision, projector and complete diffusion transformer are trainable. The two-step model saved and exited normally. The first 20,000-step run 96656 uses the default schedule which exposes 654 of 802 episodes. Auditing actual NVIDIA sample indices at 0.02 showed 802 of 802 by update 15,303 and 640,000 distinct windows at update 20,000 assuming an uninterrupted run. I sent corrected 96664 at 0.02 and kept 96656 as an early comparison. Both have two GPUs, microbatch 8, gradient accumulation 2. This training budget is a subset of 4,052,490 valid starts.

The historical staged comparison pools 364 trials and 122 starts across 24 campaigns, with 17 placements credited and 15 occurring after release. One was early and one lacked a release after grasp. The private backup contains 1,637 locally available files with per-file hashes verified after reading the tar archive, including all eight launchers, 24 plans and 364 summaries. Files from the separate workstation path were not present on this host. No uploads. The 20 development starts are frozen, stratified by initial pose. Final seeds remain sealed. A second representation candidate is being prepared offline because XYZW sign jumps and clipped wrist angles occur at lift. It is not a score improvement yet.

### 29 Dec 02:07 SGT · G1A stock-sampling control

96656 only. 1,000-step control saved. Stock schedule misses 148 demonstrations. Move these slots to D6 while G1B runs. Saved all weight shards, processor, both optimizer partitions and trainer state. G1B has not been interrupted.

### 29 Dec 02:08 SGT · NVIDIA G1 galbot-d6 train

Job 96775 (d6) uses 2 GPU(s), 8 examples per rank, 2 accumulation steps, batch 32. Mix 2% per episode split for full episode coverage. Train the projector and entire diffusion head with trainable vision, frozen language, official GR00T weights and all 802 train episodes. [Manifest](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/runs/galbot-d6/train.json)

### 29 Dec 02:09 SGT · NVIDIA galbot-g1a-1000-flow4 exercise

Job 96782 uses up to 1 GPUs with pinned weights 01f3ac0e199a. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/a1k-batch/plan.json)

### 29 Dec 02:10 SGT · NVIDIA galbot-g1a-1000-flow4 exercise

Job 96787 uses up to 1 GPUs with pinned weights 01f3ac0e199a. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/a1k-batch2/plan.json)

### 29 Dec 02:11 SGT · NVIDIA galbot-g1a-1000-flow4 preflight

Job 96789 uses up to 1 GPUs with pinned weights 01f3ac0e199a. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/a1k-pair/plan.json)

### 29 Dec 02:11 SGT · NVIDIA galbot-g1b-1000-flow4 preflight

Job 96790 uses up to 1 GPUs with pinned weights 5e34ea9613ea. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b1k-pair/plan.json)

### 29 Dec 02:15 SGT · NVIDIA galbot-g1a-1000-flow4 diagnostic

Job 96800 uses up to 1 GPUs with pinned weights 01f3ac0e199a. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/a1k-dev/plan.json)

### 29 Dec 02:15 SGT · NVIDIA galbot-g1b-1000-flow4 diagnostic

Job 96801 uses up to 1 GPUs with pinned weights 5e34ea9613ea. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b1k-dev/plan.json)

### 29 Dec 02:17 SGT · First completed native GR00T checks

G1B and G1A each scored 0 and 2 in their first two 1,700-tick development previews. The successful lid scene switched from 5213 for A to 7458 for B. Neither lifted the part. All 6,800 20D wire commands matched policy outputs. The two new G1B attempts commanded a right grip too early. The GPU batch test failed before loading when the memory counter was read before CUDA initialization. Initializing CUDA first fixed it. Real G1A weights passed all seven staggered resets and 240 predicted commands, using a 6.95 GB peak reserved. These are interface tests and previews, not full-episode improvements.

The prior V17 Euler-1 policy (96632) reached 10 brief rises, 4 stable lids and 2 part-height credits in 20 test starts. Both 3869 and 9666 left the part in the chamber. No placement and no deliberate grasp. Across the 802 original train starts, 452 right wrists rose at most 50 mm in one second and 310 rose at least 200 mm. The wrist separation within 483 base-first right-hand starts is much tighter. Next use those recorded frames to give the network a consistent opening example distribution while retaining all tasks, all 802 episodes and unchanged runtime. In parallel compare prefix lengths of 4, 8 and 16 on the same early checkpoint to check for replanning jitter.

### 29 Dec 02:17 SGT · NVIDIA galbot-g1b-1000-flow4 preflight

Job 96824 uses up to 1 GPUs with pinned weights 5e34ea9613ea. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b1k-h8/plan.json)

### 29 Dec 02:17 SGT · NVIDIA galbot-g1b-1000-flow4 preflight

Job 96825 uses up to 1 GPUs with pinned weights 5e34ea9613ea. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b1k-h16/plan.json)

### 29 Dec 02:21 SGT · NVIDIA galbot-g1b-1000-flow4 preflight

Job 96864 uses up to 1 GPUs with pinned weights 5e34ea9613ea. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b1k-h16-private/plan.json)

### 29 Dec 02:22 SGT · NVIDIA galbot-g1b-1000-flow4 preflight

Job 96872 uses up to 1 GPUs with pinned weights 5e34ea9613ea. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b1k-h8-private/plan.json)

### 29 Dec 02:25 SGT · NVIDIA galbot-d6-1000-flow4 preflight

Job 96900 uses up to 1 GPUs with pinned weights 512631310ee6. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/d6-1k-pair/plan.json)

### 29 Dec 02:26 SGT · NVIDIA galbot-d6-1000-flow4 diagnostic

Job 96902 uses up to 1 GPUs with pinned weights 512631310ee6. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/d6-1k-dev/plan.json)

### 29 Dec 02:29 SGT · NVIDIA galbot-g1b-2000-flow4 diagnostic

Job 96919 uses up to 1 GPUs with pinned weights f37d2362742c. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b2k-dev/plan.json)

### 29 Dec 02:30 SGT · NVIDIA galbot-g1b-2000-flow4 preflight

Job 96941 uses up to 1 GPUs with pinned weights f37d2362742c. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b2k-pair/plan.json)

### 29 Dec 02:31 SGT · NVIDIA G1 galbot-mix train

Job 96952 (mix) uses 2 GPU(s), 8 examples per rank, 2 accumulation steps, batch 32. Sample 0.01 per episode split. Train the projector and entire diffusion head with trainable vision, frozen language, official GR00T weights and all 802 train episodes. [Manifest](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/runs/galbot-mix/train.json)

### 29 Dec 02:33 SGT · D6 first results and the controlled opening mix

The two D6 previews in job 96900 both scored zero in 1,700 ticks. The base drove away. Across the same 3,519 development windows, D6 at step 1,000 improved right orientation over G1B from 55.33° to 34.29° but right wrist XYZ worsened from 153.31 to 224.90 mm, base error from 210.77 to 369.19 mm/s. D6 also widens normalisation from percentiles to full ranges so the two changes cannot be attributed separately. The reviewer's jump audit found 2.85 mm between adjacent right targets for experts at replanning boundaries vs 139 mm G1B and 226 mm D6. Preserve both to measure learning beyond warmup.

G1B step 2,000 in job 96919 brought those held-out errors to 126.09 mm, 40.25° and 175.95 mm/s. Grip changes within two ticks fell from 24 to 19 of 690. Job 96952 began an opening sampler matched to D6 once two slots freed. It keeps 802 whole demonstrations and emphasizes 483 similar approaches including 75 accurate resets. The evidence agent is checking previous accepted target vs measured wrist anchors for a relative alternative. G4 preparation separately tests using the public joint and EEF streams to invert world poses at each tick. No chosen paths, scoring feedback or teacher outputs are wired to the controller.

### 29 Dec 02:34 SGT · NVIDIA galbot-g1b-2000-flow8 diagnostic

Job 96958 uses up to 1 GPUs with pinned weights f37d2362742c. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b2k-dev-flow8/plan.json)

### 29 Dec 02:34 SGT · NVIDIA galbot-g1b-2000-flow2 diagnostic

Job 96959 uses up to 1 GPUs with pinned weights f37d2362742c. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b2k-dev-flow2/plan.json)

### 29 Dec 02:37 SGT · NVIDIA galbot-d6-2000-flow4 preflight

Job 97010 uses up to 1 GPUs with pinned weights 11a6cd78e6a8. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/d6-2k-pair/plan.json)

### 29 Dec 02:37 SGT · NVIDIA galbot-d6-2000-flow4 diagnostic

Job 97011 uses up to 1 GPUs with pinned weights 11a6cd78e6a8. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/d6-2k-dev/plan.json)

### 29 Dec 02:40 SGT · NVIDIA galbot-d6-2000-flow4 exercise

Job 97043 uses up to 1 GPUs with pinned weights 11a6cd78e6a8. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/d6-2k-wire/plan.json)

### 29 Dec 02:41 SGT · NVIDIA galbot-d6-2000-flow8 diagnostic

Job 97045 uses up to 1 GPUs with pinned weights 11a6cd78e6a8. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/d6-2k-dev-flow8/plan.json)

### 29 Dec 02:43 SGT · NVIDIA galbot-g1b-3000-flow4 diagnostic

Job 97057 uses up to 1 GPUs with pinned weights 74fb47c1e358. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b3k-dev/plan.json)

### 29 Dec 02:45 SGT · Hybrid restore-a

Job 97059, 4 development reset trials using up to 4 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/restore-a/plan.json)

### 29 Dec 02:50 SGT · Switch the main evaluation to a hybrid, explicitly authorized

The user approved the hybrid and raised total allocation from eight to ten GPUs for parallel simulation. Four 97059 tasks in Zellij repeat previous development reset configurations (two controllers on 1217, plus 3541 and 6361). Six GPUs remain on G1B, D6 and the opening-weighted mix. Standalone baseline evaluation still uses its more conservative eight-slot check. The hybrid launcher accounts for the entire account and throttled arrays against ten. I coordinate integration, one agent owns sponge localization, one owns wipe contact, and a separate reviewer checks failures and leaks. Keep historical scripted, restored-state, hybrid and model-only evidence separate. No recorded expert actions or score events enter these new runs.

The candidate is based on the old learned opener with public sensor feedback, the additional visual lid check, two-view-history pickup ensemble with an independent wrist veto, learned carry and release models, rim tracking, placement confirmation and sponge/wipe skills. It contains geometric corrections and explicit transition logic. It is not a pure GR00T policy. Its previous 4/13 comes from a preview with release and subsequent stable packing. Four of five reviewed placements never got camera authorization for sponge pickup. On 93685/9 it did authorize, but the right jaw reached 1.703 rad while rising. The system stopped after four unloaded observations.

Lessons from [BEHAVIOR 2026 first](https://arxiv.org/html/2612.35965v1), [second](https://arxiv.org/html/2611.13818v1), [BEHAVIOR 2025](https://arxiv.org/html/2512.06951v1), [Walden](https://www.waldenrobotics.com/news/lbm-2-0-accelerating-learning-in-deployment) and [Mobile ALOHA](https://arxiv.org/html/2401.02117v1) drive the change. Freeze fixed development contexts, measure physical transitions, only reopen empty grips with evidence, keep memory across skills, collect actual recovery attempts separately for future training, and retain joint base/hand control. The published 2.2× gain covers 39 runs in 13 tasks. It is unverified here. Walden adds human corrections, which are unavailable in this automatic test. We can learn from verified successful recovery attempts under training starts. Do not call that expert DAgger.

Public EEF plus q reconstruction agrees within 2.12 µm across the 802 demonstrations. Base motion to lid onset is 0.983 m median and at least 0.769 m. 768/802 commands fall below 50 mm/s at contact, then the base moves again. Both G1B 2k tests entered the reference pose range but drove 42 and 67 cm past. G1B step 3k reduced right error to 101.39 mm and base to 132.79 mm/s. D6 step 2k missed both openings. Changing inference integration count from four to eight made the 2k outputs smoother but did not consistently improve position. Keep the default for the learning comparison. G4 world-frame conversion and the conditional diagnostic are CPU verified. The immediate hybrid comparison gets priority over a fourth training job.

### 29 Dec 02:52 SGT · Hybrid angle-a

Job 97149, 2 development reset trials using up to 2 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/angle-a/plan.json)

### 29 Dec 02:52 SGT · Hybrid guided-a

Job 97167, 2 development reset trials using up to 2 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/guided-a/plan.json)

### 29 Dec 02:58 SGT · First verified sponge pickup in the resumed hybrid track

Job 97059 finished four from-reset previews on three distinct development starts, 13,300 commands checked against simulator recordings. Scores [5, 0, 4, 3]. Trial 0 on 1217 first rose at 4.90 s, opened stably at 13.66, closed over the part at 19.52, lifted at 20.42, released at 25.92, packed at 27.04, confirmed the placement by camera at 28.00, closed for the sponge at 34.16, earned pickup at 34.84 and transferred to wiping at 36.64. The gate observed 317/317 fresh loaded and aligned samples from wipe handoff through the last query. The sponge remained held without a wipe point at the 62 s preview cutoff. The tool stopped about 78–80 mm above its estimated floor target with 23–25 mm persistent tracking error. [21-second synchronized video](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hybrid-97059-0-0-3100-3x.mp4).

1217 with different opening corrections missed entirely. 3541 packed but its visual check did not pass. 6361 moved the part before first commanded closure, later carried it off-center and missed the pack. Do not count it as a clean pick. The next comparisons use angle-aware tray detection, an independently calibrated sponge center and a measured inset/relief step near contact. Trials 97149 and 97167 diverged before release, so their scores alone cannot identify a better post-release method.

An empty-grasp detector uses four fresh unloaded observations with physical jaw and wrist-image evidence, while vetoing any prior sustained hold. On recorded public data it would reopen at tick 2952 in 93685/9 and never reopen on the three retained cases checked (97059/0 and assisted 92912/3 and /4). A retry resets stale contact state and requires fresh visual alignment after observed jaw reopening. No live recovery has yet been demonstrated. Future short previews stop early on explicit terminal blocks or missing public prerequisites. Full episodes always retain the full time limit.

### 29 Dec 03:00 SGT · Hybrid lift-a

Job 97310, 2 development reset trials using up to 2 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/lift-a/plan.json)

### 29 Dec 03:00 SGT · Hybrid retry-b

Job 97312, 2 development reset trials using up to 2 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/retry-b/plan.json)

### 29 Dec 03:04 SGT · Hybrid registered-1

Job 97350, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/registered-1/plan.json)

### 29 Dec 03:05 SGT · Hybrid regturn-0

Job 97351, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/regturn-0/plan.json)

### 29 Dec 03:05 SGT · Hybrid registered-2

Job 97359, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/registered-2/plan.json)

### 29 Dec 03:09 SGT · Transfer BEHAVIOR decisions and validate the new visual gate

The [hybrid plan](iteration/HYBRID.md) records why task-level selection in the [2026 champion](https://arxiv.org/html/2612.35965v1) becomes stage checks here, how we use progress and retry evidence from both other reports, and what remains unverified. The supplemental check combines a tray-wall and adjacent-tray estimate with a stationary handle footprint. Reprocessing the same 59 exploratory releases yielded 15/32 supported permits versus 13/32, with zero unsupported out of 27 for both. The new 97351/0 from-reset run packed, permitted, closed and picked the sponge at 21.24, 22.64, 25.28, 25.62 s respectively. Verify the exact activation after recording. 97310/0 had no pack credit at the old permit. Treat any such transition as unsupported. An additional TRAIN-based fingertip proposal corrects only precontact right-hand height. Strong correction offsets premature rise. It preserved 37/37 historical early opening proposals in archived checks. New jobs execute saved source snapshots and use the shared 10-GPU bound.

### 29 Dec 03:09 SGT · Hybrid regproject-1

Job 97422, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/regproject-1/plan.json)

### 29 Dec 03:11 SGT · Assisted wipe diagnostic turn-early

Job 97425, prealign, one GPU. First 1,832 accepted actions from the hybrid policy run 97059/0, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/turn-early/diagnostic_plan.json)

### 29 Dec 03:11 SGT · Hybrid duo-2

Job 97431, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/duo-2/plan.json)

### 29 Dec 03:12 SGT · Hybrid duo-0

Job 97440, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/duo-0/plan.json)

### 29 Dec 03:15 SGT · Assisted wipe diagnostic turn-early-v2

Job 97453, prealign, one GPU. First 1,832 accepted actions from the hybrid policy run 97059/0, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/turn-early-v2/diagnostic_plan.json)

### 29 Dec 03:16 SGT · Hybrid duo-3

Job 97454, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/duo-3/plan.json)

### 29 Dec 03:16 SGT · NVIDIA galbot-g1b-5000-flow4 diagnostic

Job 97455 uses up to 1 GPUs with pinned weights adedde501d9a. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b5k-dev/plan.json)

### 29 Dec 03:18 SGT · Assisted wipe diagnostic roll-late-1

Job 97491, roll, one GPU. First 1,388 accepted actions from the hybrid policy run 97351/0, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/roll-late-1/diagnostic_plan.json)

### 29 Dec 03:18 SGT · NVIDIA galbot-g1b-5000-flow4 preflight

Job 97492 uses up to 1 GPUs with pinned weights adedde501d9a. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/b5k-pair/plan.json)

### 29 Dec 03:21 SGT · Hybrid nudge-0

Job 97495, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/nudge-0/plan.json)

### 29 Dec 03:22 SGT · Hybrid dwell-0

Job 97504, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/dwell-0/plan.json)

### 29 Dec 03:22 SGT · Hybrid nudge-1

Job 97514, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/nudge-1/plan.json)

### 29 Dec 03:23 SGT · Physical handoff verified and first orientation test rejected

New camera registration actually enabled the second valid autonomous pickup. In 97351/0 the ordinary texture test was false at the permit, while two tray references and the compact handle footprint were stable. All 2,868 commands matched. Grip evidence remained fresh and loaded 359/359 samples through the wrist timeout. That 57.36 s preview earned 5/13, no wipe. [Clip](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hybrid-97351-0-0-2868-3x.mp4)

In 97310/0 the original camera check allowed a transition before packing. The new check rejected the same view. 97350/0 correctly waited on a missed placement. An estimated 3D part center from 365 TRAIN releases (grouped median XY error 16.3 mm) and a three-view tray estimate motivate a small correction at a high, off-center release. Compare against an equal delay without displacement. Wrist features improved TRAIN error but falsely flagged 16/33 successful development placements, so reject that feature set.

Assisted 97425 failed before physics due to simulator TorchAudio entering the train import path. Loading the training backbone first fixed it. In 97453 the earlier turn failed despite a comparable new handoff, 322 live model decisions, and a sustained grip. Two runs now show wrist joint saturation. V3 evaluates the measured rotation about the actual shaft independently and retains inclination, tracking, grip and clearance bounds. Also test a demonstration-derived base position before descent.

At 5k, native G1B right wrist XYZ worsened slightly from 101.39 to 103.87 mm since 3k on the same 3,519 windows, while right angle improved to 26.06 degrees and base velocity error to 111.80 mm/s. Within-two-tick grip transitions fell to 26/690. Job 97492 had no points on either of two 1,700-tick starts. Extra training alone has yet to produce reliable contact. The hybrid's 97454/0 received a part lift event with no right closure. Exclude this as a verified grasp. The shipped evaluator is unchanged.

### 29 Dec 03:24 SGT · NVIDIA galbot-d6-5000-flow4 diagnostic

Job 97544 uses up to 1 GPUs with pinned weights 00b3acafd661. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/d6-5k-dev/plan.json)

### 29 Dec 03:26 SGT · Hybrid dwell-1

Job 97561, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/dwell-1/plan.json)

### 29 Dec 03:26 SGT · Assisted wipe diagnostic roll-early-0

Job 97562, roll_early, one GPU. First 1,832 accepted actions from the hybrid policy run 97059/0, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/roll-early-0/diagnostic_plan.json)

### 29 Dec 03:27 SGT · NVIDIA galbot-d6-5000-flow4 preflight

Job 97563 uses up to 1 GPUs with pinned weights 00b3acafd661. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/d6-5k-pair/plan.json)

### 29 Dec 03:27 SGT · Assisted wipe diagnostic park-1

Job 97572, park, one GPU. First 1,388 accepted actions from the hybrid policy run 97351/0, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/park-1/diagnostic_plan.json)

### 29 Dec 03:30 SGT · Hybrid confirm-0

Job 97597, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/confirm-0/plan.json)

### 29 Dec 03:30 SGT · Hybrid confirm-3

Job 97598, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/confirm-3/plan.json)

### 29 Dec 03:32 SGT · Hybrid free-1

Job 97640, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/free-1/plan.json)

### 29 Dec 03:35 SGT · Hybrid free-0

Job 97675, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/free-0/plan.json)

### 29 Dec 03:36 SGT · Hybrid free-2

Job 97711, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/free-2/plan.json)

### 29 Dec 03:37 SGT · Assisted wipe diagnostic roll-early-1

Job 97712, roll_early, one GPU. First 1,388 accepted actions from the hybrid policy run 97351/0, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/roll-early-1/diagnostic_plan.json)

### 29 Dec 03:42 SGT · Hybrid panel-ring

Job 97733, 48 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/panel-ring/plan.json)

### 29 Dec 03:42 SGT · Hybrid panel-ref

Job 97734, 48 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/panel-ref/plan.json)

### 29 Dec 03:42 SGT · Hybrid panel-center

Job 97735, 48 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/panel-center/plan.json)

### 29 Dec 03:42 SGT · Hybrid panel-release

Job 97736, 48 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/panel-release/plan.json)

### 29 Dec 03:44 SGT · Slurm handoff and first autonomous 8/13 preview

Stopped the three AI workers at the user's request to reduce token usage. The remaining work is a finite set of Slurm jobs. In Zellij attach to codex and open Progress for the read-only display. Slurm keeps the work running across disconnections. There are no chat updates from these jobs.

Scene 3541, job 97640_0, from reset, hybrid with learned skills, stage checks and geometric feedback, no assisted prefix. Simulator recorded stable lid 9.74 s, lift 28.46 s, stable packing 35.24 s, sponge 50.98 s, floor 71.10 s, +X 74.52 s and −Y 88.84 s plus initial lid lift. The camera permit came after packing. Alignment load stopped the run at tick 5180. Two walls, replacement and closure remain. This single development preview gives no success rate. Saved the 20 s video in outputs/GalBot-hybrid-97640-0-0-5000-5x.mp4.

Three GR00T jobs 96664, 96775 and 96952 continue with two GPUs each. Four one-GPU arrays 97733 ring, 97734 reference, 97735 center and 97736 release each wait for a different previous test via afterany and use a concurrency limit of one. Verified the first two handovers and the ten-GPU cap. Each array has two repeats on 4 design starts and 20 comparison starts with matched seeds and 12500 simulation ticks per preview. Use the 20 comparison starts to measure generalization separately. Fixed arrays end when consumed or limited by the scheduler deadline 30 Dec 01:25 SGT. No adaptive changes by agents. The Progress view groups pending rows and retains the best eligible hybrid preview. Raw task rows remain available in the status JSON.

### 29 Dec 12:01 SGT · NVIDIA galbot-g1b-20000-flow4 dev

Job 99756 uses up to 3 GPUs with pinned weights 963f2e600d5c. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/g1b-20k-matched/plan.json)

### 29 Dec 12:01 SGT · NVIDIA galbot-mix-20000-flow4 dev

Job 99760 uses up to 3 GPUs with pinned weights d767b64f02fe. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/mix-20k-matched/plan.json)

### 29 Dec 12:01 SGT · NVIDIA galbot-d6-20000-flow4 dev

Job 99761 uses up to 3 GPUs with pinned weights c6112e9c71fa. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/g1/eval/d6-20k-matched/plan.json)

### 29 Dec 12:04 SGT · Hybrid dock-check

Job 99803, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/dock-check/plan.json)

### 29 Dec 12:06 SGT · Hybrid dock-v2

Job 99831, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/dock-v2/plan.json)

### 29 Dec 12:08 SGT · Finished the fixed panel and started direct localization tests

The four batches finished by 09:22 SGT. Across 192 previews, one was excluded, 80 achieved stable opening, 18 passed the conservative packing check, five had verified sponge pickup, four scored at least one wipe. Job 97736_25 on design start 3541 matched 8/13 at 66.64 s and later blocked on base alignment. On the 160 comparison previews the best was 7/13. On their first replicate the unmodified reference had 8/20 stable lids and 2/20 verified packs. Reserve the final test set.

GR00T fine-tunes 96664, 96775 and 96952 finished 20k steps with exit zero. Matched jobs 99756, 99761, 99760 test the final models directly on the same 20 development starts, each for 1700 simulation ticks. Job 99756_0 on 5213 scored 3/13 with zero command mismatch. This is separate from the hybrid. The hourly report now includes the new tests.

The 802 TRAIN starts share the same base x, y and yaw. Live test poses vary in all three. Pose is recoverable from public eef_pos, eef_quat and joint_pos with bilateral FK. Maximum disagreement over the first 85 sensor samples of each panel trial was below 0.002 mm. Use local feedback to align to the TRAIN distribution before the hybrid acts. This is a programmed base controller with measured wrist hold during alignment, no simulator pose, expert commands, reset or scene ID input. Score from tick zero. 99803 reduced yaw error 7.76 to 0.78 degrees but stalled. 99831 retests bounded minimum commands with fresh feedback and a settle criterion. The kinematic checks covered 48 starts for each mode and rejected inconsistent sensors.

### 29 Dec 12:09 SGT · Hybrid dock-v3

Job 99863, 1 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/dock-v3/plan.json)

### 29 Dec 12:10 SGT · Hybrid dock-full

Job 99876, 20 development reset trials using up to 3 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/dock-full/plan.json)

### 29 Dec 12:10 SGT · Hybrid dock-yaw

Job 99877, 20 development reset trials using up to 3 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/dock-yaw/plan.json)

### 29 Dec 12:10 SGT · Hybrid dock-repeat

Job 99878, 20 development reset trials using up to 3 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/dock-repeat/plan.json)

### 29 Dec 12:12 SGT · Base correction handed off to the live policy on scene 7745

99831 reached the neighborhood of the target but oscillated around the initial 3 mm and 0.29 degree thresholds and timed out. 99863 uses a tighter entry threshold than the threshold for resuming corrections, plus three consecutive low-motion samples. It handed off after 88 ticks with 3.55 mm and 0.589 degree residuals, down from 7.759 degrees. The simulator logged lid lift at 6.20 s and stable open at 14.76 s. The earlier matched 97734_10 logged zero points. All eight prior hybrid attempts on this start missed stable opening. A single development case cannot establish a rate. The two failed alignment pilots remain recorded separately.

Jobs 99876, 99877, 99878 wait for the entire GR00T evaluation arrays 99756, 99760, 99761 respectively. Each inherits at most three slots. All three compare to the saved reference by scene and RNG. Full XY plus yaw uses two different seeds on each of 20 registered comparison starts. Yaw alone uses the first seed. No final test cases. All alignment ticks and actions count. The hourly tracker now writes GalBot-alignment.md and GalBot-panel-hourly.md. New clips include GalBot-7745-heading-comparison.mp4 (same seed, synced at reset), GalBot-GR00T-99756-0-1-0-1700-2x.mp4 (native) and GalBot-hybrid-97736-25-0-4640-5x.mp4 (hybrid).

### 29 Dec 12:23 SGT · BEHAVIOR champion review and GalBot stage audit

All 192 reference previews were reviewed. Exclude one early handoff. The 191 valid runs yielded 119 initial lifts, 80 stable openings, 76 permissions, 49 first right closures, 42 verified lifts, 38 carries, 27 releases, 18 verified packs, 5 sponge pickups and 4 runs with wipe credit. Of 27 without closure despite permission, 25 later froze to the end. Recenter records prove at least one wrist veto in 11, a further veto is inferred by video replay, and 15 contained no reconstructed request. Compressed video reconstruction reproduced 48/49 approvals on live closure blocks. Lowering the threshold to 0.40 left the same one passing run in the 27 stalled previews and increased earlier approvals on controls from 1 to 8. Keep the threshold and investigate reacquisition. Read outputs/GalBot-grip-audit.md and GalBot-BEHAVIOR-review.md.

The first successful 7745 alignment did not repeat in jobs 99876_0 or 99878_0. At handoff the rounded base positions matched. After another 160 ticks 99876_0 differed from 99863_0 by 80 mm in world Y. Prioritize feedback during the approach. Finished native GR00T mini-previews across 20 matched starts each at 20k steps. G1B achieved five stable lids and three lifts, D6 three stable lids and one lift, Mix two stable lids and zero lifts. No promotion on a single high score.

### 29 Dec 12:46 SGT · Hybrid gain-lid

Job 100271, 12 development reset trials using up to 2 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/gain-lid/plan.json)

### 29 Dec 12:47 SGT · Hybrid gain-hand

Job 100280, 12 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/gain-hand/plan.json)

### 29 Dec 12:49 SGT · Hybrid rail-line

Job 100287, 20 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/rail-line/plan.json)

### 29 Dec 12:49 SGT · Hybrid rail-approach

Job 100297, 20 development reset trials using up to 2 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/rail-approach/plan.json)

### 29 Dec 12:56 SGT · Assisted wipe diagnostic wall-both-a

Job 100367, adaptive, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-both-a/diagnostic_plan.json)

### 29 Dec 12:56 SGT · Assisted wipe diagnostic wall-press-a

Job 100368, pressure, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-press-a/diagnostic_plan.json)

### 29 Dec 12:56 SGT · Assisted wipe diagnostic wall-stall-a

Job 100369, wheel, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-stall-a/diagnostic_plan.json)

### 29 Dec 12:57 SGT · Hybrid gain-both

Job 100381, 12 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/gain-both/plan.json)

### 29 Dec 12:58 SGT · Concurrent reset and wall tests, release-time correction

All 60 dock previews finished. Each comparison used the same twenty development starts and seeds as its reference. Stable openings with first-seed full alignment were 8/20 vs 8/20. Heading alone gave 9/20 vs 8/20. The second full comparison fell to 4/20 vs 8/20. Keep the original starter as a reference. Test position and heading while moving using measured bilateral kinematics and aggregate TRAIN approach locations. Jobs 100287 and 100297.

Saved-camera reconstructions of 27 no-close cases identified 15 with renewed strong dual-model and still-image support after losing authorization. Jobs 100271, 100280 and 100381 isolate recovery, learned grip retargeting, and the combination. Only a rejected close may trigger learned wrist movement. Preserve the first-opening gate, approval threshold and actuator bounds. Live request, veto, corrections and reauthorization now have separate diagnostics. Start 5213 in 100271/1 earned 7/13 before a base-alignment timeout. Its added guard never activated, so this is not evidence for the change.

Trained separate head, right wrist and combined placement verifiers, three training seeds each on 92 earlier archived releases. Excluded the current development starts by scene. Caught an offset in the saved release field on docking trials. Internal scoring and verified flags already used global ticks. Fixed new exports and reconstructed affected prior camera indexes against accepted close-to-open transitions. Recomputed the offline probabilities with the frozen models. Do not count a sponge permit without independently verified packing. 99878/5 and 100287/0 have unsupported permits.

On 97736/25, the first side dwell matched measured slowing to 0.1 mm per query. On the opposite wall, 0.55 mm per query was mistaken for a stall. The base later kept requesting forward motion without measured progress. Jobs 100367–100369 compare stricter pressure evidence and residual arm alignment separately and together. All three start from the same previous raised-grip history under the assisted-only harness. It checks action and physical state parity. Exclude every assisted diagnostic from reset scores.

### 29 Dec 13:03 SGT · Hybrid seat-vote

Job 100430, 12 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/seat-vote/plan.json)

### 29 Dec 13:06 SGT · Assisted wipe diagnostic wall-probe-b

Job 100456, probe, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-probe-b/diagnostic_plan.json)

### 29 Dec 13:06 SGT · Assisted wipe diagnostic wall-soft-b

Job 100457, soft, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-soft-b/diagnostic_plan.json)

### 29 Dec 13:16 SGT · Assisted wipe diagnostic wall-reach-c

Job 100527, reach, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-reach-c/diagnostic_plan.json)

### 29 Dec 13:16 SGT · Assisted wipe diagnostic wall-offset-c

Job 100528, offset, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-offset-c/diagnostic_plan.json)

### 29 Dec 13:16 SGT · Assisted wipe diagnostic wall-tight-c

Job 100529, tight, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-tight-c/diagnostic_plan.json)

### 29 Dec 13:18 SGT · What the behavior paper supports and what we can measure here

The HiPhys-RSI authors separate routines from learned manipulation and verify a local skill before switching. They do not provide a wrist threshold or a trained GalBot scorer. We keep camera and motion evidence separate. On 40 compressed historical releases replaying all available observations, 23 were scored placements. The reconstructed incumbent passed 7 of 23 and incorrectly approved 2 of 17 failures. The new verifier combining jaw motion, support, visual tracking and independent classifiers passed 13 of 23 and approved 0 of 17 failures. The actual incumbent passed 8 of 23 and incorrectly approved 2. Compression changed one true positive. This is retrospective development evidence. The seat-vote reset array measures actual progress.

Both assisted wall tests B obtained floor, +X and −Y. The nearest observed −X gap in 100456 was 85 mm even where wrist motion stopped, so a slow hand alone was a false contact signal. The chassis also stops short at +Y. Tests C vary reach and lateral position selected using the expert wrist workspace. The separate diagnostic sensor log is read only after termination. Never pass hidden observations to the controller.

For opening, 101/802 training examples first lifted on the left, 700 on the right and 1 unclear. Trained population motion models split by coordination style. The models estimate progress from both wrist poses and base state. They predict wrist and wheel targets and retain visual opening authorization and the trained pickup policy. No single trajectory, scene ID or scorer state is supplied. In an offline smoke test all four tracked their population means to within one sample at the end. Test matching reset positions before considering adoption. New short previews stop a failed carry after 50 s or if the carry monitor reports a drop. Count these in the denominator, and let earlier jobs finish their original windows.

### 29 Dec 13:26 SGT · Hybrid field-left

Job 100626, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/field-left/plan.json)

### 29 Dec 13:38 SGT · Scheduler labels and allocation

Applied the exact Slurm name htx to all current GPU jobs on the account at the user's request, including the separate project, while keeping task IDs, holds, and dependencies. The hybrid, assisted diagnostic, GR00T training and GR00T evaluation launchers now submit under htx. The local GalBot ID map preserves experiment labels and duplicate checks. Six additional jobs submitted from the separate project during the check were relabeled as well. Slurm reports these as one-GPU jobs, wait-listed tasks are counted per array limit. Strict serial dependencies on equal-size standalone jobs share a reservation. Coverage includes chains, missing parents, holds and branches. The other project initially started more jobs than expected while eight GalBot tasks were live, bringing account usage temporarily to twelve. Reduced 100297 to one concurrent task without terminating trials. Current GalBot usage six GPUs plus four in the other project. No change to the ten-GPU authorization.

### New evidence at 13:38 SGT

The second distinct 8/13 starting position is 9666 in 99876/16. The same three wipe surfaces were credited as on 3541. Start 4314 in 100297/8 reached 7/13 with floor and +X before grip confirmation failed. All three assisted C runs stopped after the floor, +X and −Y. The position-only variants got within 80–81 mm of −X and did not establish physical sponge contact. Camera frames show the upright wrist near the rim. Extracted 512,741 observations from 800 sustained right-grip demonstrations in 802 TRAIN episodes. Near −X, 366 qualifying front-facing grips have median inward shaft command 0.769. Near +Y, 46 have median 0.692. Fit these jointly with body position and tip height. These are proximity proxies, not expert contact labels. Test the derived angle and pivot controller, which passed a tip-invariance check, under the assisted audit first.

The first two left-opening runs on 1217 and 3541 both achieved stable opening at 9.28 s and lifted the part. Both missed placement. One later false approval on 1217 excludes that trial. At 1,088 ticks after releasing, the historic tray-edge path could still authorize a sponge reach without a new multiview vote. The new candidate requires a fresh evaluated view for that path. The 365-demo held-out-by-episode, five-fold horizontal part estimator check yielded 32.18 to 17.05 mm median, 52.40 to 33.75 mm p90. Estimated grasp offset error in the two actual releases was in a consistent direction. Trial mix-part combines the revised frame and the left-opening model. No inference about physical improvement until it runs.

### 29 Dec 13:56 SGT · Grasp memory, release verification and shared queue

The user kept ten GPUs across both projects. Four are allocated to the other project. Six existing GalBot trials continue until their slots free. Leave job 75968 held. All thirty-five running and waiting GPU entries read htx at the 13:55 check. Maintain the existing controls and both projects' dependencies.

For the left opening, six of the first six starts held the lid open, lifted the correct part and issued a release. All six missed the tray. One late unsupported permission on 1217 invalidates the whole trial for score comparisons. The next candidate stores measured pose 16 ticks after grip, estimates the changing part-to-wrist offset and adds a camera calibration only when the tray is observed. On 365 TRAIN demonstrations, three poses each, episode-grouped fivefold position error in XY fell from 16.33/32.83 mm to 8.70/20.25 mm at median/p90. Camera bias uses 309 training matches. A recorded proposal comparison withheld the four known missed drops. This does not establish successful placement or a causal improvement. Compare with and without camera calibration from the same eight resets.

Synchronized head and wrist checks on a fixed set of 55 archived releases accepted 11 of 32 real placements with zero of 23 failed placements accepted. This stricter variant requires fresh frames at every approval, including the original tray edge path. It loses too many real placements. Instrument each check in feedback_seat_trace.py before changing the decision.

On development start 3869, job 100381/8 reached 7/13 with 11 observed wrist adjustments. It packed the part, picked up the sponge and wiped +X and −Y before base alignment timed out. Same start and seed in prior center, lid recovery only and wrist only reached 2, 0 and 3. Only one of the four entered wiping. Repeatability and causation remain open. Compare the upper body reach and wrist pitch together using a training-fitted grasp and base pose after an assisted prefix. Report these separately from reset scores.

### 29 Dec 13:57 SGT · Hybrid mix-calibrated

Job 100816, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/mix-calibrated/plan.json)

### 29 Dec 14:03 SGT · Assisted wipe diagnostic wall-tilt-d

Job 100850, tilt, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-tilt-d/diagnostic_plan.json)

### 29 Dec 14:10 SGT · Hybrid mix-memory

Job 100893, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/mix-memory/plan.json)

### 29 Dec 14:11 SGT · Assisted wipe diagnostic wall-swing-e

Job 100904, swing, one GPU. First 1,332 accepted actions from the hybrid policy run 100816/0, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-swing-e/diagnostic_plan.json)

### 29 Dec 14:11 SGT · Hybrid mix-map

Job 100906, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/mix-map/plan.json)

### 29 Dec 14:12 SGT · Assisted wipe diagnostic wall-tilt-second

Job 100910, tilt, one GPU. First 1,448 accepted actions from the hybrid policy run 99876/16, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-tilt-second/diagnostic_plan.json)

### 29 Dec 14:15 SGT · Assisted wipe diagnostic wall-retain-f

Job 100933, retain, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-retain-f/diagnostic_plan.json)

### 29 Dec 14:16 SGT · Hybrid join-contact

Job 100940, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/join-contact/plan.json)

### 29 Dec 14:18 SGT · Assisted wipe diagnostic wall-steady-f

Job 100957, steady, one GPU. First 1,424 accepted actions from the hybrid policy run 97736/25, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-steady-f/diagnostic_plan.json)

### 29 Dec 14:20 SGT · Four surfaces after a prior sponge grip and four verified sponge pickups from reset

The learned left-hand opener finished 8/8 stable openings and lifts. The earlier reference with matching seeds was 4/8 stable and 2/8 lifts. One later false placement approval on 1217 excludes the full run. Of the eight left-hand tests, seven dropped outside the tray. On 7458 the simulator credited the part while the fingers remained closed. Its camera lost the target and it never released. Use measured release followed by placement as the handoff criterion. Four completed grasp-memory trials across three settings and two positions all placed and picked up the sponge at this check. Two reached the near wall but missed the floor. The map variant follows the neighboring loaded tray and uses camera geometry for a fresh reprojection on occlusion. It restored the visual release signal offline for 7458 and held all seven misses. Confirm in physics.

Assisted test 100850 (3541, 97736/25 prefix) passed the fresh handoff audit and earned four surfaces. First −X contact in these tests, with 33 contiguous simulation ticks. The longest continuous contacts were 33, 62, 45, 13 and 34 ticks on −X, +X, −Y, +Y and the floor respectively. The +Y shortfall is a pressure and dwell problem. Original withdrawal timed out while still climbing. Compare 100933 and 100957 with longer contact, preserved pressure limits and a measured progress check for withdrawal. 100940 tests the longer dwell on five previously successful starts from reset. Do not count these targeted starts as a random evaluation. The separate 100910 diagnostic from 99876/16 earned only the floor, +X and −Y, then gripper loading spiked in the traverse past the center. 100904 got past the wrist turn but no surfaces, so do not promote it. Refit cross-chamber clearance using expert samples. Keep all assisted results excluded from reset scores.

Visual evidence from the 55 archived releases shows model disagreement in 14/21 missed true placements. Temporal freshness, missing geometry and insufficient measured rise affect the others. Avoid globally reducing confidence because negatives show similar confidence. The observed gains so far come from moving the part closer to center, which also makes visual confirmation easier.

### 29 Dec 14:26 SGT · Hybrid mix-curve

Job 100976, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/mix-curve/plan.json)

### 29 Dec 14:29 SGT · Assisted wipe diagnostic wall-corridor-g

Job 100983, corridor, one GPU. First 1,448 accepted actions from the hybrid policy run 99876/16, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-corridor-g/diagnostic_plan.json)

### 29 Dec 14:38 SGT · Five surfaces after two assisted handoffs and a new reset preview

Retained pad control in 100933 and slower release in 100957 both reached all five wipe surfaces and lifted the replacement (5a) after restoring the same accepted prefix on 3541. Neither completed installation. The earlier +Y contact lasted only 13 ticks, below the required 25. The longer dwell and progress-checked withdrawal are worth keeping. Job 100933 stopped on rising tracking error. In 100957 the ring detector placed the released center 56 mm from the original image-derived target, a possible slip or tilt to test. A second assisted start 9666 in 100983 has now reached five surfaces with the revised crossing. Assisted tests are excluded from reset rankings.

100976_0 on 1217 earned nine distinct events from reset in the live simulator, including the floor and three walls. +X is missing. Check final event order, sensor support and video before promoting. There is no inference from the event stream. Installation work uses 685 TRAIN replacements, 306 with object labels. Five-fold episode validation of the fitted grip offset gave median 6.77 mm versus 44.76 mm at the fingertip proxy. This is offline and cannot establish a successful release. Test on withheld runtime views first. Keep 10 GPUs combined, Slurm name htx.

### 29 Dec 14:39 SGT · Hybrid mix-ring

Job 101000, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/mix-ring/plan.json)

### 29 Dec 14:41 SGT · Assisted wipe diagnostic wall-curve-h

Job 101007, corridor, one GPU. First 1,344 accepted actions from the hybrid policy run 100976/0, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-curve-h/diagnostic_plan.json)

### 29 Dec 14:54 SGT · Verification of the 9/13 preview, 12/13 assisted and two independent fixes

100976_0 completed 8,708 steps from reset at 1217, with supported release and sponge pickup, no premature action, 9 points. The floor, −Y, −X and +Y counted. The replacement verifier accepted the new disk and let the lid approach run. Missing +X prevented 5a, 5b and lid credit. At 9666, diagnostic 100983 had an audited prefix to tick 1448 and fresh control afterward. The simulator awarded all five surfaces, 5a and 5b. Only closure was missing. Its visual check rejected the placement at 61.5 mm, while a failed placement in 100957 measured only 56.3 mm. Widening the threshold would accept both. Keep the original release and seat tests. Use the registered old disk as placement target, estimate held center at every step with 28-tick grip memory and limit tracking lag in the upcoming balance trial. Three recordings passed numerical agreement between the training and public estimators. This does not prove the controller on a live trial.

In three stalled starts, wrist orientation differed by 0–1 degree at sponge grip and by 50–63 degrees at transport handoff. We kept orientation fixed while lifting. TRAIN median commanded pitch change at 56 source frames is about −37.5 degrees. Fit the rotation vector using the starting command and elevation, separate from the sponge detection, jaw guard and GR00T residual heads. 747 eligible TRAIN episodes, 3921 windows, 5 folds grouped by episode. Median/90th-percentile rotation vector errors in degrees were 15.93/50.68 fixed, 11.86/36.28 height only and 9.85/25.46 with grasp pose. Use a measured tracking limit and reject a stalled handoff in future versions. Compare 3541, 9666, 1217 and 6361 from reset with identical starting RNGs. These are selected development cases. The benefit in control is still unproven. Frozen jobs keep their old sources.

### 29 Dec 14:55 SGT · Assisted wipe diagnostic wall-balance-i

Job 101032, corridor, insertion balance, one GPU. First 1,448 accepted actions from the hybrid policy run 99876/16, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-balance-i/diagnostic_plan.json)

### 29 Dec 14:58 SGT · Separate loss of contact from short contact at the two X faces

The audited 101007 continuation from the 1217 grip earned floor, −Y and +Y, compared with four wipe points in the original from-reset preview. The longest uninterrupted −X contact was 21 ticks against 25 required at 50 Hz. At +X the simulator recorded no contact at all, even with a 48-tick dwell. This rules out dwell length alone. The offline geometry observer measured a 43 mm nearest X gap, versus 39 and 40 mm on the successful 100983 and 100957 continuations. Command lag at the presumed touch was comparable. The public wrist shaft pointed slightly outward in the miss, while both successes leaned inward.

Keep all fresh-frame, retention and travel limits. New edge test pivots the wrist about the loaded pad toward the lower quartile of the TRAIN contact direction with 0.125 radians maximum additional lean, then unwinds on exit. Extend the far −X pressure window from 32 to 68 ticks while keeping existing overload exits. Unit checks on all three recordings preserved tip position within 0.1 micrometre, kept gripper and base commands intact, and left stale observations unchanged. The robot never reads diagnosis files. Current GPU test 101032 is the independent placement comparison from 9666, leaving the wall policy unchanged on purpose. Upcoming lift-pose trial runs from reset at four named starts under the combined cap.

### 29 Dec 15:06 SGT · Hybrid lift-pose

Job 101050, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/lift-pose/plan.json)

### 29 Dec 15:07 SGT · Assisted wipe diagnostic wall-edge-j

Job 101055, edge, insertion None, one GPU. First 1,344 accepted actions from the hybrid policy run 100976/0, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-edge-j/diagnostic_plan.json)

### 29 Dec 15:11 SGT · Assisted wipe diagnostic wall-vote-k

Job 101065, corridor, insertion consensus, one GPU. First 1,448 accepted actions from the hybrid policy run 99876/16, then a fresh controller using live cameras and measured grip. Excluded from all reset scores. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid-diagnostics/wall-vote-k/diagnostic_plan.json)

### 29 Dec 15:17 SGT · Hybrid lift-adaptive

Job 101080, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/lift-adaptive/plan.json)

### 29 Dec 15:19 SGT · Hybrid lift-gentle

Job 101085, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/lift-gentle/plan.json)

### 29 Dec 15:21 SGT · Hybrid relief-pose

Job 101089, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/relief-pose/plan.json)

### 29 Dec 15:22 SGT · Hybrid lift-limited

Job 101093, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/lift-limited/plan.json)

### 29 Dec 15:23 SGT · Hybrid finish-pose

Job 101099, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/finish-pose/plan.json)

### 29 Dec 15:24 SGT · 12/13 from reset on 3541, release failure, and a measured whole-body closing model

The audited 101050_0 run (lift-pose) started at reset, first sponge close at 1172, transport at 1296, clearance by 1896. First 10/13 with all five wipe surfaces, then 5a at 134.64 s and 5b at 142.68 s. The open request was at 142.96 s, after 5b. Measured aperture stayed near 1.0 rad instead of opening below .45. Stop at 7316 protected the lid route. The simulator measures replacement location and stability, so 5b alone cannot certify a free gripper. 12/13 from reset is the best individual development result and says nothing about the mean over unseen episodes. Prior attempts at this start stalled at 5/13. The new version also limits lift speed. Compare 101093 with the speed change alone to isolate rotation. Alternate 101080 and 101085 test tracking-sensitive and gentler lifts. All jobs use htx, now ten GalBot GPUs as the other project finished.

The release sighting in assisted 101032 reduced the estimated shift to a 41.3 mm final median and earned 5b again. After 16 fresh frames, combining camera scatter with the estimated position at release recovers this case offline. In live diagnostic 101065 the held and detected centers disagreed by 44.6 mm. The new check rejected it and the reviewer confirmed 5b was absent. Keep this veto. 101055 at 1217 held −X long enough but the small inward tilt still missed +X. No automatic adoption of that change.

Used public pose data and offline hinge angles from 683 TRAIN episodes. Opening commands start unloading vertical pressure while fingers open. Median wrist lead was 20.9 mm and subsequent lift 29.7 mm. 101089 tests limited pressure relief after a partially open jaw without authorizing base motion until the existing camera and open-jaw checks pass. In an earlier side press at 1217, the base stood still and the hand stalled with lid upright. Selected 192 compatible successful left-hand closes with measured base motion. A conditional whole-body regression reduced held-out median base/tip errors from 167.7/94.8 mm to 96.7/77.6 mm. Errors remain material, so keep the original starting-side and live tracking checks. New job 101099 applies contact-aligned base and wrist feedback after the seated and withdrawn handoff. Trained clips supply statistics only. No scene ID, reference poses, scores, simulator state or demonstration sequences enter the runtime policy.

All 13 CPU client and transport tests passed, including independent RNG, four staggered episodes, 27 synthetic histories and stop isolation. An independent CPU constructor audit tested shared heads and fresh per-environment state with GR00T omitted. This identifies 52 startup resources and cannot validate full GPU inference or image portability. Continue the release audit privately.

### 29 Dec 15:27 SGT · Hybrid finish-fast

Job 101104, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/finish-fast/plan.json)

### 29 Dec 15:39 SGT · Hybrid finish-flexible

Job 101125, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/finish-flexible/plan.json)

### 29 Dec 15:40 SGT · From-reset repeats, failed wall test and lid approach

User confirmed a combined cap of ten GPUs across projects. All current GPU names are htx, including the existing held job. Launchers retain experiment identities by job ID. Use one-slot arrays as previous tests finish.

The unassisted lift-pose array 101050 scored 12, 12, 6 and 5 on development starts 3541, 9666, 1217 and 6361. The latter two respectively stopped on unconfirmed contact and a measured transport stall. On 9666, simulator placement was credited but 32.25 mm visual displacement exceeded the 32 mm check. The added camera plus grip test accepted 79 of 95 eligible windows offline. The original 3541 release never opened sufficiently. Relief-pose 101089_0 instead released and reached the side at 12/13 but left finger deflection during pressing tripped the 0.45 limit. No closure point.

At user request we screened sparse 3D memory motivated by [SERF](https://arxiv.org/html/2606.12956v1) and its [mapper](https://github.com/ExistentialRobotics/SERF-mapping). This was a geometric regression experiment with no neural point map or privileged runtime inputs. The 800 TRAIN loaded-sponge tracks yielded 383 with aligned labels. On the 382 eligible episodes there were 65,496 held, low working poses. Grouped five-fold median and p90 error in millimeters came to 14.26 and 28.44 using current state, 13.94 and 27.52 with the chamber anchor, 13.13 and 27.70 with the grasp history, 13.05 and 27.66 including recent motion. The first eleven completed +X presses checked offline showed two false high estimates on misses and only four credited hits. The current-state estimator ranked all pairs correctly in that small set. Set the memory experiment aside as requested. No deployment change, no GPU allocated to it.

Finish-pose 101099_0 had four credited surfaces and ended in a route timeout. Final endpoint error was about 6 mm and 0.056 radians, just outside the yaw condition at 0.055. In the 192 coupled expert examples every closing command asked the left fingers to stay open but 31 showed flexion above 0.45. The 90th percentile peak was 0.685, the 95th percentile flexion span was 28 ticks among the 31. Test 101125 can pass from low speed at the final waypoint to visual assessment after six readings inside a tighter 20 mm translation window and a matching landmark. Still require three fresh camera confirmations and measured withdrawal. Permit bounded brief flexion only in the active left-hand press with a verified approach, open command, limited wrist lag and clear right hand. Earlier checks remain. Offline verification on two recorded endpoints reached view, with no press authorized from pose alone. No SERF code used.

### 29 Dec 15:45 SGT · Hybrid panel20-locka

Job 101132, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/panel20-locka/plan.json)

### 29 Dec 15:46 SGT · Hybrid panel20-lockb

Job 101138, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/panel20-lockb/plan.json)

### 29 Dec 15:46 SGT · Hybrid finish-repeat

Job 101140, 3 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/finish-repeat/plan.json)

### 29 Dec 15:47 SGT · Hybrid panel20-lockc

Job 101143, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/panel20-lockc/plan.json)

### 29 Dec 15:49 SGT · Hybrid panel20-lockd

Job 101148, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/panel20-lockd/plan.json)

### 29 Dec 15:55 SGT · First 13/13 from reset, validation protocol and visual evidence

Job 101104_0, finish-fast on 3541 with policy RNG 3982, completed at 163.56 simulated seconds after 8178 actions. The simulator terminated normally. Its first episode score.json and all thirteen distinct score_point events agree with the action audit. The simulator started another empty episode after termination and stopped it at service shutdown. Its empty log was excluded. No assistance or premature or unsupported transition was flagged. All video annotations are post-run, including a 1.6 s hold on the final frame to show the closure credit awarded at termination.

The reference hybrid combines GR00T N1.7 visual and policy components, learned skill heads, explicit observation tests and geometric feedback. The 747-demo conditional wrist rotation, calibrated tray memory, fitted grip offset, release corroboration and coupled closing model are selected features. The momentum variant uses a larger fraction of the estimated press lead. This is a single local development success. It does not establish that one setting caused the gain. On start 9666 the same launch got 11/13. Earlier controls also reached all five surfaces and placement. Never use simulator scores, hidden object poses, reset identifiers or old actions to choose commands.

Lock source manifest 3474b62dbf951be70b5c289f1500c9a67f80f054b3744634fa5751f724a9243a. A local evidence file lists input hashes, score times and both videos. The launch copies the exact candidate resources and changes only the test plan. Jobs 101132, 101138, 101143 and 101148 partition the twenty registered starts. Job 101140 repeats start 3541 three times with the same RNG 3982. Several of those twenty are familiar development scenes. Report repeatability separately. Run the participant Session wrapper with the original pose, corridor and momentum configuration and seed as an independent check once there is room.

The [BEHAVIOR champion](https://arxiv.org/html/2612.35965v1) analyzes execution failures and poor physical clearance. [GR00T 2](https://research.nvidia.com/labs/gear/gr00t-2/) motivates testing explicit contact regions in video. [Mobile ALOHA](https://mobile-aloha.github.io/) motivates joint base and hand learning. [Physical Intelligence](https://arxiv.org/abs/2604.15483) motivates visual subgoals. These are local interpretations. No comparative score from these papers is a GalBot score.

The public schema has no force or depth stream. Depth Anything V2 Small 5426e4f0f36572d16453bbda7a8389317b1bef99 was run on CPU over four pre-exit head camera frames per +X press. For 34 eligible recorded approaches with 16 hits from five of eleven starts we held out every entire starting position in turn. A regularized linear screen classified 31/34 correctly from current geometry, 28/34 from relative depth, 33/34 from measured geometry with RGB history, and 33/34 when depth was also included. All four-frame windows had visible pad-color pixels. Calibrating to an observable hand projection proxy gave median 35.4 mm absolute error. That proxy is not measured sponge depth. Keep the extra model out of deployment. Assess a prospective set before letting a completion estimate trigger recovery. See iteration/feedback_depth.py, iteration/feedback_depth_review.py and out/recheck/field/depth-review-34.json.

The old angle gate sometimes skipped a visibly misaligned jaw on 1217. One test uses the lower quartile of 103 TRAIN roll votes for eligibility instead of comparing a second, unrelated jaw component. A second test adds bounded shaft rotation in free space from the actual wrist orientation. No change to force control or finger commands on contact. The offline trigger tests now admit 1217 and leave the two correctly aligned post-turn measurements unchanged.

### 29 Dec 16:00 SGT · Hybrid client-final

Job 101177, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/client-final/plan.json)

### 29 Dec 16:01 SGT · Hybrid finish-track

Job 101180, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/finish-track/plan.json)

### 29 Dec 16:02 SGT · Hybrid finish-margin

Job 101182, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/finish-margin/plan.json)

### 29 Dec 16:06 SGT · Hybrid finish-align

Job 101194, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/finish-align/plan.json)

### 29 Dec 16:10 SGT · Hybrid finish-clear

Job 101210, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/finish-clear/plan.json)

### 29 Dec 16:13 SGT · Second complete autonomous hybrid and repeat check

Start 4314 in the frozen 20-start development panel achieved all 13 points and normal termination in 8,309 steps (166.18 simulation seconds), run 101148_1. The initial success was 3541 at 8,178 steps in 101104_0. This is a second starting position, still no claim about hidden evaluation. The first two 3541 repeats scored 9 and 8. Both missed +X. In those runs commands and measured joints coincided until the right-arm pickup handoff at tick 568. A fixed-state CPU replay of the pickup network produced identical outputs twice from the same decoded input. Changing only the recorded images between repeats moved the first predicted wrist by 0.042–0.071 mm. Video compression precludes attributing that shift to raw camera noise. In the first repeat, the measured wrist separation exceeded 1 mm after contact at 632 and 1 cm at 680. Comparing matched phases is required as later decisions also changed in time.

Client 101177_0 through the participant Session earned 9 with a halt for wrist alignment or load. It reached pickup permission 40 ticks earlier. Review the seed and inference paths separately. The offline CPU stage r02 constructed isolated episode states with shared immutable weights and a stub for the GPU backbone. Starting private CPU job 101215 to build and independently unpack and verify a restricted allowlist of 29,836 files. No submission or upload. Keep score, scene IDs, demonstrator actions, logs and reset states outside the deployed client. New live development variants 101194 and 101180 test jaw alignment and 101182 and 101210 test larger pad placement margin. All compute jobs use htx with ten total GPUs allowed.

### 29 Dec 16:14 SGT · Hybrid finish-reactive

Job 101219, 4 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/finish-reactive/plan.json)

### 29 Dec 16:26 SGT · Hybrid world-jaw

Job 101248, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/world-jaw/plan.json)

### 29 Dec 16:28 SGT · Hybrid world-jaw-r1

Job 101259, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/world-jaw-r1/plan.json)

### 29 Dec 16:29 SGT · Hybrid world-shaft

Job 101262, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/world-shaft/plan.json)

### 29 Dec 16:30 SGT · Hybrid world-load

Job 101265, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/world-load/plan.json)

### 29 Dec 16:32 SGT · Hybrid world-depth

Job 101270, 5 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/world-depth/plan.json)

### 29 Dec 16:37 SGT · Reliability benchmark, actual scoring dependency and new controls

The 20-start panel pinned to 101104 and RNG 3982 is complete. All 153 credited milestones were verified in the simulator event files with iteration/feedback_leaderboard.py. Score 153/260 or 58.85%, between 155 and 145 on the 29 December public board, equivalent to position 87. The 119 entries included no listing for this team. Top 50 required 252/260 and a tie time under 85.9 s, or 253/260. These are only local development trials, some familiar starts. The 15-minute contest episode window exceeds the local previews. Source links are in the report. All 20 reached a loaded sponge. Five earned all five cleaning credits, four raised the replacement, three installed, one completed in 166.18 s. Counts for the floor, +X, -Y, -X, +Y were 10, 7, 12, 9, 7. Four transport stalls occurred with large wrist error and four other blocks were unconfirmed wall contact. The pinned public task requires continuous physical contact on the same face for 0.5 s and all five faces to qualify for replacement. Those predicates are read offline only. No hidden score, stage or contact flags are passed into the robot.

Participant client run 101177_1 on start 9666 verified 13 events and normal termination in 165.64 s, a separate third successful start. First fixed-start repeats on 3541 scored 9, 8 and 9. Hardware cap remains 10 across the account. Use newly available GPU slots to improve repeatability. CPU-only job 101215 failed during archive construction because the decord package records a 17-byte optional import hint but its installed file is 7 bytes. Excluded that hint and kept all inference-code hashes. Revision r03, CPU job 101228, built a private 17,771,345,920-byte archive. Independent Docker archive and OCI readers matched. Verification and real runtime checks remain separate.

Movement feedback 101180 lifted two hard starts from six to nine points in single trials. 101194 managed eight and five. Neither recovered +X in those two trials. Compare a world-frame correction learned from 69 matching training postures with and without shaft compensation. First attempt 101248 rejected the new selector before simulation. Fixed the constructor allowlist, tested all new selectors and restarted as 101259, 101262. 101265 tests longer holds with all load limits unchanged. The fixed 34-press offline ridge was rechecked on 21 new presses, including six on four unseen starting positions. Depth-only estimated the outcome on 20/21, pose + RGB and pose + RGB + depth both on 17/21. Run 101270 tests the development-only depth head on raw RGB and a single unload, reorient and retry. Never treat this as ground-truth depth. Keep it out of the frozen candidate. Two new reach limits of 250 and 282 mm derive from the 10th and 20th percentiles of 722 eligible TRAIN trajectories. Only use them to avoid excessive retraction while the pad is high and the carry is diagonal.

### 29 Dec 16:41 SGT · Hybrid pad-stance

Job 101284, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/pad-stance/plan.json)

### 29 Dec 16:42 SGT · Hybrid carry-reach

Job 101290, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/carry-reach/plan.json)

### 29 Dec 16:44 SGT · Hybrid wall-edge

Job 101295, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/wall-edge/plan.json)

### 29 Dec 16:44 SGT · Hybrid pad-advance

Job 101297, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/pad-advance/plan.json)

### 29 Dec 16:48 SGT · Hybrid wall-protected

Job 101306, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/wall-protected/plan.json)

### 29 Dec 16:57 SGT · Hybrid carry-swing

Job 101327, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/carry-swing/plan.json)

### 29 Dec 16:58 SGT · Reliability before expansion, new paired controls and checks

The same immutable controller across 20 starts earned 153/260 and one completion. The live-code participant client earned 9, 13, 5 and 13 at fixed inference seed 3982. Those four are an interface check. Each new candidate must preserve the first five points and reach every wipe before downstream points count. Count every reset. Development cases come from earlier diagnostics. Do not pool scores across different controllers.

* The reach-only carry adjustment left starts 4150, 7745, 5532 and 1495 at five. Sign and lag together isolated all four original transport stalls in retrospective replay with zero triggers on the other 16. Job 101327 tests early wrist braking with a bounded pitch correction about the measured pad. The next comparison can separate braking from pitch.
* 101210 scored 12, 12, 13 and 10. All four got all surfaces. Lifting and pressing the new part into place used the live return clearance and reactive insertion variant. Start 3541 finished at 164.78 simulator seconds in the event stream. Pressure protection blocked 6361. The four outcomes are a development signal, with repeated starts.
* 101306 combines the base adjustment and tip-preserving shaft angle. 1217 reached all five wipe events, pending termination. Standalone variants 101284 and 101295 missed one or more surfaces there. For comparison, the world-frame pose estimate uses 69 demonstrations near an earlier floor configuration. It is a prealignment reference, not a calibrated wall contact.
* The time-out test for the depth-based retry now verifies that the first press cannot leave valid contact evidence on a second press. Keep the earlier 101270 snapshot separate. Variants with too-strict wrist settling often never got to a depth prediction. The corrected turn threshold is fitted to the lower quartile.
* Trained a wrist shape envelope on 641 demonstrations with 136 suitable terminal views. On the 159 remaining demonstrations a looser shape alone recovered 28/41 in place of 14/41 but falsely accepted 108/318 released views vs 94/318. Never use shape alone. Added an opt-in retention extension only on fresh, continuous head and wrist agreement with stable jaw load after confirmed pickup. A separate variant narrows the last wall dwell from 76 to 48 ticks, retaining pressure protection. Both are experimental pending closed-loop verification. The three plan variants match wall-protected except for the stated controls and report labels.
* Keep two reviewers assigned to independent matched evidence and failure recovery. No changes to the account limit of ten GPUs or user-held job. The private CPU archive r04 is undergoing extraction checks. No upload.

### 29 Dec 17:06 SGT · Hybrid wall-dwell

Job 101359, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/wall-dwell/plan.json)

### 29 Dec 17:07 SGT · Hybrid carry-cruise

Job 101363, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/carry-cruise/plan.json)

### 29 Dec 17:18 SGT · Hybrid ik-grasp

Job 101389, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/ik-grasp/plan.json)

### 29 Dec 17:26 SGT · Official rules check and reliability diagnostics

The [organizer FAQ](https://docs.google.com/document/d/1BhqCn5QO8kWDkaibk2TsQPP3jNJ4uTyVRjx2UktMkZA/edit?usp=sharing) explicitly allows perception plus planning. It permits camera and proprioceptive observations. Privileged simulator poses are excluded. Lid pushing is accepted. The robot starts perturbed and the sponge and box can move by centimetres. The published [participant contract](https://github.com/rocochallenge/ecm2027_sim_track#participant-policy-interface) accepts legacy 20-vector commands, including four values converted to body velocities. No score enters control. Keep everything offline. Use learned approach targets, bounded body corrections and measured contact. There is no requirement to route every action through a VLA.

[HoMeR](https://arxiv.org/html/2506.01185v1) motivates checking the approach and refining contact in separate modes. [BEHAVIOR](https://arxiv.org/html/2612.35965v1) motivates changing the approach under measured failure. [HomeRobot](https://arxiv.org/html/2407.06939v1) includes a planning winner. These are design references. None of their benchmark scores establishes GalBot success.

* Job 101306 scored 11, 10, 13 on its first three resets. Each earned all five wipe events. 3541 had no base correction, so the last success cannot be attributed to that change. 1217 missed seating, 5213 withdrew on pressure. The camera comparison aligns the two difficult walls by the simulator event logs offline. The separate 48-tick final wall test 101359 scored 9 on both early resets. One pressure limit came on first contact and one occurred on the preceding wall.
* A load-sensitive withdrawal with at least 28 ticks of continuous public wrist evidence would precede six late pressure stops and follow all 47 credited contacts in the 50-press retrospective series. Three uncredited presses remain. Preserve hard overload limits. Added a 32-tick far-wall option and an exit recovery for a shoulder and wrist stop. On stuck trials 101270/4 and 101262/4 the candidate would intervene at +120 and +152 ticks, while the three checked controls remain unchanged.
* Job 101327 pitch with braking failed to unblock three carries. Its 1495 trial failed earlier with only three points and a false pack approval. Do not omit this run or attribute it to wrist pitch. 101363 preserved high wrist posture to ~174 mm from target but then lost it on the upright rotation. 101389/0 used the new seven-axis differential pregrasp planner, gained 0.1 rad at closure and exhausted that margin in the lift. Next test moves the base with fingers open toward an expert-supported lateral reach and removes the inward bias at lift. This planner uses public camera registration and measured joint geometry. Independent numeric checks cover its Jacobian. The optional hinge guard forecasts the parked hand during the sweep. The current development log indicates four of four closing misses flagged and none of ten successes. Re-evaluate independently.
* Another project launched two jobs at about 17:02 SGT while this project occupied ten GPUs. Brief peak twelve. Ended only our own lower-priority 101284 and 101297 after their first two recorded comparisons each. Mark the interrupted/pending tasks cancelled. All new GPU labels checked or changed to htx. Verified accounting for serial Slurm chains including full-array dependencies with synthetic checks. A dependency on one element remains charged independently. Do not change other project jobs beyond authorized naming.
* Local r04 private image passed the 29,834-file inventory, Docker and OCI format checks and zero credential patterns. Isolated CPU wrapper loaded 6,002 modules, none external, and cloned two states with the neural backbone omitted. This archive is an earlier policy snapshot. No GPU package result or submission claimed.

### 29 Dec 17:32 SGT · Hybrid whole-client

Job 101426, 20 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/whole-client/plan.json)

### 29 Dec 17:43 SGT · Parallel participant checks

Raised 101426 from 2 to 3 simultaneous starts after checking all pending and active account reservations. No model, reset or profile changes.

### 29 Dec 17:43 SGT · Hybrid floor-repeat

Job 101439, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/floor-repeat/plan.json)

### 29 Dec 17:43 SGT · Whole-body client, placement veto and second floor check

The organizer FAQ explicitly permits perception and planning. We keep one autonomous hybrid with learned visual and contact predictions, public feedback, inverse kinematics and explicit progress checks. The participant is never given scores, scene identifiers, hidden poses or a recorded action sequence. Its controller consumes the three RGB views and robot state. Navigation software would have to fit this same interface and work offline.

101426 fixes one profile and seed 3982 across the 20 earlier starts in galbot_client.Session. After confirming released capacity and testing serial Slurm reservations, the width increased from one to two to three. A running array with no queued siblings can hand off each charged slot once to its own strict dependent. Pending siblings, duplicate successors and ambiguous dependencies retain separate reservations. 101431 and 101432 received the requested htx name with dependencies unchanged. Ten GPUs total at 17:43 SGT.

The integrated changes preserve lateral reach following an open-hand base adjustment, project a tilt at the grasp center, monitor fresh packing evidence, shorten a far-wall dwell, unload after sustained pressure, steer on blocked withdrawal, and preserve hand clearance at closure. Start 4150 reached floor, −Y and −X before a +Y lateral drift stop. That is 8 versus 5 with the prior reference. The new profile and participant interface both changed. Isolate effects before attributing the gain. Source lock ba75ad6275f5b0d648bca8d88d176b2cc575fd6e7f7ba7ed99e6c44092ad7f47, paired event checks in feedback_paired.py. CPU-only packaging job 101428 built private r05, verification pending. No upload.

101439 tests only the additional floor response against the integrated settings in the ordinary runner. At seat plus 20 ticks, weak fresh wrist area change at measured height up to 40 mm requests the original bounded contact hold through 40 ticks without a deeper target. A higher, lightly loaded stall gets one inward recenter after a measured 80 mm lift with retained grip. These thresholds came from development failures including 3869, 7272, 9874 and 5213. Guard and timing tests passed. This is a development comparison, with 1393 and 591 as additional controls.

### 29 Dec 17:47 SGT · Hybrid wall-reserve

Job 101445, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/wall-reserve/plan.json)

### 29 Dec 17:55 SGT · Hybrid wall-combine

Job 101466, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/wall-combine/plan.json)

### 29 Dec 17:58 SGT · Research transfer, first paired scores and contact probes

[Code review](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-rl-code-review.md). UWLab publishes OmniReset and SGS code. The 18.7-minute Metamorphysics port is a UR7e nut-threading example. No verified public 28-task checkpoint or GalBot replacement. The SGS-inspired offline diagnostic applied a beta kernel to recent outcomes with explicit exploration and tested 21 repeated start and wall pairs across 211 recorded approaches. Probability on a last outcome different from the earlier majority moved from 28.6% to 29.7%. This is small evidence about selection, with no training or success claim. Preserve uniform controls and mandatory hard cases. [Trial selector](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-success-sampling.md).

Old scene-only restorations omitted targets and contact caches. In local dense test 88537, a chamber object's position deviated by 24.38 mm within 16 ticks at the 1040 branch. The released client only observes and steps the simulator. Require a new held-sponge parity check with actuator history before trusting fast starts even for training. Never use restored starts in the main count.

At 17:58 the participant profile had 45/65 on five completed starts against 37/65 on matched references, three improvements and two ties. Start 4314 gave 13/13 and all 13 events in 169.26 s. [Verified video](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hybrid-101426-2-0-8463-5x.mp4). Start 3869 in 101439 received floor at 48.24 s after the requested longer hold, still missed −Y and later lost replacement load. Compare mechanisms cautiously as the two runner paths differ.

101445 tests an extra base alignment after the curved transfer when joint 54 has less than 115 mrad reserve on either branch. The 4150 trial now has +Y, with activation pending verification. 101466 tests this with the floor response, up to 90 mrad of pure shaft rotation while unloaded after the floor, and rejection of shallow Y-wall contact while the tip is still moving. Guard tests passed, and original force and time limits remain. Each candidate starts independently. This is a combined test with separate controls, not attribution of gains to a single change.

### 29 Dec 18:03 SGT · Parallel participant checks

Raised 101426 from 3 to 4 simultaneous starts after checking all pending and active account reservations. No model, reset or profile changes.

### 29 Dec 18:04 SGT · Local GPU verification of r05

Job 101486 tests the unpacked entrypoint over local gRPC on one fresh start. The simulator seed 2589 is held by the server. The client environment contains only packaged configuration, GPU selection and loopback endpoint. Kernel isolation and Docker runtime still need independent checks.

### 29 Dec 18:10 SGT · Hybrid reserve-margin

Job 101502, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/reserve-margin/plan.json)

### 29 Dec 18:20 SGT · Reject r05, repeat the packaged trial, and separate changes to loaded motion

Job 101486 used the unpacked r05 entrypoint on the local gRPC interface. It reached five credits on 2589 and crashed when the deferred loader requested out/wipe/models/0.pt. Two wipe head weights were absent. The earlier archive and startup tests did not exercise deferred inference. Pinned both weights, ran the actual 425-input heads, included late closure checks, rebuilt as r06 via 101496 and reserved the same local server start for verification. Further positive control on a previously successful start will test the later modules. This does not validate Docker namespace behavior. No submission was made.

The fixed whole-client comparison after 13 completed starts was 114 versus 101, eight up, four tied, one down. Pilot 101445/0 moved the base by 37.5 mm and gained 96 mrad at the shoulder but other starts missed the last wall despite regaining reach. Trial 101466/0 combined an unloaded wrist adjustment and a second alignment. On 4150 it still missed the first and last walls. Trial 101502/0 raised the wrist adjustment when reach was short, varied the alignment by the observed reserve and allowed an in-progress lift to finish. This time 4150 earned all five wipes. Treat that as one development result. Keep the fixed 20 trials unchanged.

The review found different last-wall outcomes at comparable depth with ~17 mm difference in lateral position. Test a small centerward shift while free, before contact. Independently check an oscillating jaw on entry to the far wall and compare an unload-before-release guard at the replacement fixture. The restored-state experiment must first prove that the held sponge and subsequent contact match uninterrupted physics. None of these pilot selections contributes to the main comparison.

### 29 Dec 18:31 SGT · Held contact diagnostic held-v1

Job 101584 compares uninterrupted physics with four restored states, three repetitions per mode. Uses an existing local action record in a separate diagnostic scene. No policy access, training or score. These branches are excluded from autonomous metrics.

### 29 Dec 18:31 SGT · Start 591, pilot 5213, release review and physics checks

The frozen participant client earned all 13 credits on 591 at 159.4 simulated seconds. Its hand clearance adjustment first activated with a 16.51 mm change. Trial 101445/2 reached 13/13 on 5213 at 163.1 seconds with the extra base alignment. It previously had eight points under 101426, so test that combination in a fixed panel. Keep all pilot results outside the panel count. The independent trace review corrected an earlier attribution on 101502/0. All five wipes scored on 4150 but the adaptive wrist roll did not fire. Its jaw was already well aligned. Base realignment did fire. Placement failed after the wrist was 40.735 mm above its commanded height at release and the fingers bounced back after opening.

We replayed the old contact decision on saved inputs. Its release time matched on all 45 examined openings. The high lag or rebound checks were absent in 15/15 full completions in that review. Added pressure-only, rebound-only and combined trials. Reduce a stored downstroke while preserving the closed hand, reacquire support before opening, allow at most 2 mm per step and 12 mm total to recenter if the radius drifts just beyond 25 mm at low load, and suspend lateral withdrawal on a rebound. Preserve the earlier partial-open relief. Unit tests passed. These are diagnostic predictions pending live comparisons.

The research reviewer verified 2,292 accepted commands and 573 action echoes for the held-sponge test. Revised the gate to require initial readback and agreement across the entire contact interval, including loss of contact. Flag an invalid grip or missing contact as ineligible. Seven offline checks passed. A generic contact sensor does not identify which surface was touched.

Slurm scheduled a later job between older arrays. The previous budget method charged the dependent chain multiple times. Count that sequence once only if all required dependencies are confirmed, acyclic and lead to an active reservation. Tests cover pending-only cycles, competing siblings and array throttles. The account ceiling stays at ten. No job was cancelled or its dependency changed.

### 29 Dec 18:33 SGT · Hybrid pad-pivot

Job 101588, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/pad-pivot/plan.json)

### 29 Dec 18:36 SGT · Hybrid shift-balance

Job 101592, 9 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/shift-balance/plan.json)

### 29 Dec 18:36 SGT · Hybrid release-both

Job 101598, 7 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/release-both/plan.json)

### 29 Dec 18:42 SGT · Local GPU verification of r06

Job 101627 tests the unpacked entrypoint over local gRPC on a repeat of the r05 failure. The simulator seed 2589 is held by the server. The client environment contains only packaged configuration, GPU selection and loopback endpoint. Kernel isolation and Docker runtime still need independent checks.

### 29 Dec 18:43 SGT · Hybrid look-both

Job 101629, 7 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/look-both/plan.json)

### 29 Dec 18:48 SGT · First fixed client result and pilot separation

The registered 20-start 101426 panel finished at 170/260 versus 153/260 with the earlier frozen client. Eleven higher, four tied and five lower. Three full five-surface sets and two complete episodes. Times were 169.26 s on 4314 and 159.40 s on 591. Every point was checked against raw events. No premature or unsupported handoffs. Estimated position 82 on the 29 December table, for orientation only. These are known development starts. Separate trials 101445/2 on 5213, 101445/3 on 6361, 101466/3 on 2725 and 101502/1 on 7745 each got 13. Only 7745 exercised the stronger adaptive wrist rotation and extra base offset together. The 0.1045 rad orientation correction and 43.1 mm measured base adjustment reduced Y+ tangent error from 38.9 to 0.3 mm in that pair. Avoid attributing 2725 or 6361 to changes that did not activate. The pilot totals will never be inserted into the fixed run.

Job 101584 completed 24 local branches in 4 min 58 s. No plain scene restarts passed. Recording targets, actions and wheel state passed all three repeats in flight and during the first wall press. The two floor windows failed all six repeats with peak angular bounds of 3.09° and 5.18°. Keep the two passing cuts for diagnostics only. Do not build a training bank from this development trajectory.

The r06 image archive is 17,773,004,800 bytes with SHA256 20da6d2f3f3ff4a2826de77125584a3cf50a499afcdd5283908f268c938be558. 101496 verified 29,848 extracted files and zero detected credential or private path patterns. Isolated CPU cloning loaded the two formerly missing wipe weights. 101627 then passed through the earlier failure on the same 2589 loopback test and earned the first wall point. This checks the unpacked runtime, not a live Docker daemon. No upload.

A missed pickup on 1495 exposed the stale multi-camera trend check. The declining confidence veto at +116 after release had no path to refresh beyond +476. Replaying longer on camera recordings left wrist confidence below 0.68. The recovery now tests a fresh six-frame consensus of camera outputs, edge, centered object, measured withdrawal, open hand and bounded tracking disagreement, followed by the four existing approvals. It cleared the logged 1495 latch at +380, then allowed pickup at tick 1300, well after placement at tick 956. No change for the two earlier 13s. Review of historical negative examples found no new false permits. This is a decision replay only.

The loaded transport projection is now opt-in and forecasted for a short arm motion using public joints. The CPU tests cover five approach variants, four unchanged controls and a second limited extension restricted to high corrected joint reserve. Job 101629 uses the original arm gate. Also added a pre-braking Y margin before the side camera check if the fitted endpoint is deeper in the admissible region, prompted by a 4.0 mm miss after braking on 1393. No change to the image or final alignment acceptance thresholds.

### 29 Dec 18:51 SGT · Local GPU verification of r06

Job 101660 tests the unpacked entrypoint over local gRPC on a previously completed development start. The simulator seed 4314 is held by the server. The client environment contains only packaged configuration, GPU selection and loopback endpoint. Kernel isolation and Docker runtime still need independent checks.

### 29 Dec 18:56 SGT · Hybrid whole-next

Job 101674, 20 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/whole-next/plan.json)

### 29 Dec 18:57 SGT · Packaged smoke test and fixed follow-up 101674

r06 ran through local gRPC on start 2589 (101627, 8/13). The prior missing wipe weight failure is fixed. The extraction test includes the real model, CPU libraries and driver access but is not a Docker daemon run. Start 4314 on 101660 checks a previous completion. Separate release-both 101598/0 scored 13/13 on 7458 in 165.88 seconds with no recorded release intervention. It cannot establish efficacy of the new release guard. Pad pivot missed +X on two starts and both lost right wrist confirmation 20 ticks into the final retreat. Keep axial roll over added pitch for this follow-up.

Started 101674 whole-next with one account slot in codex Zellij. This is a single participant profile across all 20 identical development starts (RNG 3982). Pinned inventory 1286c65ea7e4a5abd6235fc088044fc227286f82bfb4a4bfa8485d982d1dc1f7. Keep the adaptive roll and reach reserve, measured floor hold, settled jaw checks for two walls, bounded last-wall load check, corroboration from two fresh images for a recently confirmed grip, late placement recheck, shared arm reach forecast, guarded replacement and side approach braking. Exclude experimental deeper margin and lateral shift. Priority changes execution order only. 20/26 regular CPU tests passed with six native dependencies skipped, profile, common forecast and frozen input checks passed. Compare total, wipes and completions to the fixed 170 run. Treat pilots separately.

### 29 Dec 18:59 SGT · Parallel participant checks

Raised 101674 from 1 to 2 simultaneous starts after checking all pending and active account reservations. No model, reset or profile changes.

### 29 Dec 19:06 SGT · Partial transfer to the packaged client and two pilot completions

The seven native GR00T client checks all passed, including the six omitted from the generic environment. Offline export of the coordinated profile resolves 149 modules and 178 source/config plus 63 materialized files, with both transport weights, kinematics and retained-grip model present. 101660 evaluated the r06 archive through gRPC on reset 4314. It scored 9/13 and stopped on uncertain last-wall contact. This same reset had previously finished 13/13. Combined with 101627, software loading passes two runs while reliability remains open. Do not infer deterministic equivalence to 101426 or Docker-level validation.

101598/1 confirmed 13/13 on 4150 in 163.32 simulated seconds. Six roll adjustments summed to .116 rad and a 60.6 mm additional base target was requested. No release relief or reload occurred. The same start scored 8 on 101426 and 11 on 101502. See [camera comparison](outputs/GalBot-4150-wall-comparison.mp4). 101588/2 on 5532 reached 13/13 with .080 rad pitch and a 58.2 mm base target, so keep monitoring the active pitch trial despite two earlier misses. These selected runs are diagnostic. The coordinated report pairs against 101426 (170 points) and now shows phase counts. No result is substituted into a fixed panel.

Free approach to the final wall often already uses around 8.3 mm of normal lead before pressure begins. Prepared an isolated variant allowing up to 8.5 mm only if forward progress exceeds 1 mm, jaw change is under 2 mrad and the held pad is still in the free region. Limit the lateral move to 2 mm per observation and 16 mm total. Synthetic stop, stale observation, drift and motion tests passed. The reviewer’s 97 trajectories at three response gains reached the free-space boundary in simulation of the arm equations only. The frozen 101674 profile has no lateral bias. No leaderboard submission.

### 29 Dec 19:15 SGT · Independent package evaluation

Registered ten paired local server starts and twenty further reserved starts before viewing results. Sorted the 0–10000 reset range by SHA-256 using the fixed 101674 manifest as salt and excluded 80 values in 152 existing experiment plans and package tests. Registration hash 72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1. These are disjoint from recorded evaluation plans, not guaranteed disjoint from every demonstration or organizer case. No policy receives a seed. The first ten assess both offline clients. Keep the last twenty separate from tuning.

### 29 Dec 19:19 SGT · Hybrid travel-press

Job 101894, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/travel-press/plan.json)

### 29 Dec 19:21 SGT · Whole-next initial results and limits on the two late checks

101674/0 and /1 verified 13/13 from reset on 1495 and 3010, earlier 4 and 5. Completion in 163.28 s and 168.56 s. Neither late visual renewal nor reach proposal fired. Both had one two-view grip confirmation. 1495 used 0.125 rad roll and requested 73 mm body adjustment. 3010 used neither, and logged extra lift time when already near clearance. Both results are strong evidence of achievable completions, not proof of the cause. 101674/3 on 5213 stopped at 9 on far wall pressure. 101674/2 missed +X. [Fixed comparison](outputs/GalBot-coordinated.md) and [separate pilots](outputs/GalBot-pilots.md) keep one baseline and no best-of selection. Build 101784 packages this exact client as r07 on a CPU-only node for fresh test resets.

The long evidence audit found one false permission if the old learned path is extended without a rim check. The new tests require fresh centered nonfallback evidence after +476 and limit extended observation to a real simultaneous-decline veto. A separate optional twelve-view path also requires <4 px disagreement, >60 mm lift/withdrawal, very high head and fusion confidence, a .30 wrist minimum, then four ordinary views. On 40 archived camera streams only the vetoed 8365 changed, with permit at +540 and no uncredited approvals. Video decoding is approximate. [Extended replay](outputs/late-trial-review/review.md)

For a second wrist branch, tested first/second/third eligible starts and ±10% arm gain on two stalled high carries. New support projected clearance on 18/18, with unchanged initial commands on two ordinary controls. The projection without support also cleared on 101389/4 despite the live stall, showing a model limitation. Opt-in only. The 101894 lateral test is deliberately separate. Its free-motion gate can activate broadly. It uses the same camera conditions after +476 but neither optional recovery. All component code is frozen per array.

### 29 Dec 19:32 SGT · First-wall recovery prepared and depth cue retested

101674/2 and /3 both got 9 against 8 on their starts. 4150 lost the first wall. 5213 had earned the third side when pressure triggered a normal retreat and stop. The first four 101674 runs now total 44/52 against 25/52, including two full scores. No combined panel claim until all 20 are done.

I evaluated the same depth detector on a larger follow-up set including the initial 21. It flagged 33/45 missed first walls but also 19/97 good ones, so 111/142 correct. A direct lateral slip cue marked 33/45 and 0/97 in the same set. The latter thresholds were developed on recorded cases and this is retrospective. In a separate archived registry of 170 tracked contacts the two implementations agree on 39/59 misses flagged, zero of 111 successes disturbed. Only four of those 39 can start the physical recovery under the arm restrictions. 101674/2 is a later overlapping example.

I integrated slide-press as an isolated participant option. One attempt is allowed after observing at least 25 mm of unloading and fresh retained grip, in a limited arm pose with the base stationary. Hold translation, rotate the wrist at most 0.020 rad per decision or 0.13 total, require three settled views, forget the old contact and make a new approach. Recover at most 10 mm of vertical tracking error toward the original free reference once. This reduced predicted double sag in the independent geometric test. Repeated commands, stale input, clearance, step limits, approach resets and profile tests passed. The existing pressure stops remain enabled. This is ready for a six-start pilot when the account has an opening.

### 29 Dec 19:37 SGT · Hybrid slide-press

Job 101940, 6 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/slide-press/plan.json)

### 29 Dec 19:39 SGT · Independent package checks r06

HTX array 101948 runs 10 matched resets through local gRPC with at most 1 concurrent GPUs. Image sha256:20da6d2f3f3ff4a2826de77125584a3cf50a499afcdd5283908f268c938be558, server registration 72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1. End on 13 points, 1400 repeats after the first identical action, 14500 steps or a 2600 second local test bound. Report all outcomes including stopped runs. These are local package checks, not organizer scores.

### 29 Dec 19:56 SGT · Coordinated policy halfway, offline image and placement checks

Of ten complete development comparisons, job 101674 has 107/130 versus 81/130 on identical starts. 10/10 floor, 9/10 +X, 9/10 −Y, 9/10 −X, 6/10 +Y. Five installed and four closed. Scores come from the same GR00T-feature hybrid, not a single end-to-end GR00T model. Latest complete start 3869 took 168.6 simulated seconds. 101894/1 on 5213 achieved 13 with a 16 mm lateral adjustment. Another run had previously finished without that adjustment. The shift succeeds in some trials but is not a proven cause.

Image r07, tied to 101674, verified on CPU job 101784. SHA256 d58270cbbebe3bb1e1a0c9cebd4e7be23d9348a32c09a2d545273d295deb180a, 29,854 unpacked files. The packaged CPU loader imported 6,019 modules without any external package, constructed two independent state objects and loaded both wipe heads, retained-grip check and closure weights. This test substitutes for GR00T feature extraction. A separate GPU and loopback run is needed. r06 started matching test 101948 and scored 9 on the first fresh start. Frozen scheduler and evaluator code, layout and 439 simulator source file hashes prevent accidental version drift between comparisons. I fixed an episode accounting race before launching. Read all first-episode events and the archived score after shutdown. Count points within the exact cutoff even if a second episode started or the monitor polled late. The event and negative tests pass.

The 7745 trial earned seating but never opened the hand. The camera shows lateral movement while the grip remained closed. Accumulated fingertip command lead reached roughly 130 mm laterally and 79 mm downward. I added a separate option to stop this accumulation when supported just off centre, tapering by 2 mm at most per command toward 30 mm horizontal and 35 mm downward. Seven of 90 recorded approaches triggered, two with prior visual confirmation. The original physical release gate and motion limits remain mandatory. This is an offline check with possible regressions. Two independent earlier withdrawal windows target X− with 28 ticks of measured support and an increasing load, and Y+ with a 3.85 mm target once when pressure returns as the wrist descends. A version without persistent jaw load would have withdrawn a tick before credit on a 13-point run. I required prior jaw change of at least .002 and a further increase. Recorded flags were 2/150 and 2/125, restricted to previous pressure stops.

### 29 Dec 19:57 SGT · Randomized training rl-wall-a

Job 102005 pairs 24 randomized training trials on 12 new starts, with two isolated simulator and actor processes per assigned GPU. Maximum 1 GPUs at once. The decision during free motion before the last wall is sampled independently of the starting configuration. All rewards are read after the episode stops. Do not pool these cases into any autonomous assessment. [Assignment](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/rl-wall-a/plan.json)

### 29 Dec 19:58 SGT · Use ordinary starts for the first reinforcement learning trial

The user asked again which RL ideas can help. I checked the paste and primary publications. The previous contact experiment restored 6/12 branches faithfully only when including the controller state. Neither of the two tested floor states passed. The pressure samples and controlled simulator restarts warrant a training branch but cannot yet establish a score gain. A reviewer verified raw train-only initial states for 215 complete batch-2 archives. Replay with a grasp and a subsequent sampled action remains an assisted training experiment.

Registered SHA256 a91f55b93479fc8bd38abd5f1d29debdd0bbc91c3ab83cca4835cc871f9ad1de. Excluded all 110 previously known or reserved starts. One random action and its complement at each of 24 fresh starts. Twelve further starts are for validating a learned decision. Two separate actors can share a 96 GB GPU using isolated process state, homes for runtime files, recordings, and servers. Array 102005 waits on the final 101598_6 release trial before reserving its single GPU. It runs the first 12 paired starts. The remaining 12 pairs are registered and have no active job. All combined reservations stay at ten. The comparison is one-step reinforcement learning with a fixed-baseline REINFORCE update, not PPO or a GR00T fine-tune. The model sees shoulder clearance, height, jaw load and lateral error only. Each decision either keeps the standard path or permits at most 16 mm sideways in 2 mm steps, subject to every ongoing grip and progress check. The terminal reward is one for confirmed Y+ credit after the intervention with successful withdrawal. Scores cannot reach the acting process. The learner ignores unfinished pairs. A running estimate stays separate from any deployment. Unit checks for exploration, pair matching, limits, sign and feature-dependent gradients passed.

An independent audit found 26/124 Y+ approaches eligible to test a small normal correction at contact. The archives contained no 5 mm requests on that first update. The proposed change remains untested and stays out of this first lateral experiment.

### 29 Dec 20:10 SGT · Separate randomized learning from full evaluation

102005 entered GPU execution after 101598_6 returned its slot. The two training clients on start 1649 agreed on only the first 532 actions, then drifted before any experimental treatment. Both lifted the sponge but at 1313 and 1249 ticks respectively. Treat these as randomized paired starts, never as a shared physical state or a one-pair causal demonstration. Require completed registered pairs before a gradient, and all 48 assigned episodes before freezing. The evaluator uses equal pressure safeguards, the untouched 12 other starts, and full 12500-step windows. A held-out control supplies zero displacement allowance. Synthetic checks passed for no advantage, no delivered movement, incomplete fits, ordering, untouched collection and full horizons. The frozen evaluation code has no reward or model update at runtime.

At 20:08, client 101674 was 127/156 against 98/156 on 12 matched development starts. Four full completions and no sequence flags. Package r06 returned 9 and 12 on the first two fresh starts. No r07 comparison or autonomous improvement attributable to RL yet.

### 29 Dec 20:13 SGT · Independent package checks r07

HTX array 102090 runs 10 matched resets through local gRPC with at most 1 concurrent GPUs. Image sha256:d58270cbbebe3bb1e1a0c9cebd4e7be23d9348a32c09a2d545273d295deb180a, server registration 72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1. End on 13 points, 1400 repeats after the first identical action, 14500 steps or a 2600 second local test bound. Report all outcomes including stopped runs. These are local package checks, not organizer scores.

### 29 Dec 20:16 SGT · Randomized training rl-wall-b

Job 102113 pairs 24 randomized training trials on 12 new starts, with two isolated simulator and actor processes per assigned GPU. Maximum 1 GPUs at once. The decision during free motion before the last wall is sampled independently of the starting configuration. All rewards are read after the episode stops. Do not pool these cases into any autonomous assessment. [Assignment](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/rl-wall-b/plan.json)

### 29 Dec 20:30 SGT · Early review of the lateral RL trial

After three observed ties, the user asked to use RL only when it helps. Limit the first pass to four predetermined pairs per training array. Held pending tasks 4–11 in 102005 and 102113. Keep all running work. This sequential review was added after observing the first three ties. Resume only if a shifted success rescues a failed control and the net reward on jointly eligible decisions is positive. No use in a scoring client unless a disjoint comparison improves wall reliability and total score without sacrificing full finishes or introducing flags. Unchanged registry remains the maximum authorized experiment.

### 29 Dec 20:37 SGT · Early vertical motion on the last wall

Job 102186 compares the standard coordinated participant and the expert-derived allowance from the 18 matched training examples on eight paired development starts. Both run to normal completion or a stop. No grip, pressure, contact duration or release limit changes. Measure actual descent separately from what was requested. At most 1 GPUs.

### 29 Dec 20:44 SGT · 17 coordinated starts and a missed-contact signal

At 17 completed development starts, the coordinated participant scored 175 of 221 against the prior participant's 144 on those starts, with five full finishes and seven all-surface wipes. There are twelve non-finishes. The independent archive check has only two matched runs and favors r06 so far, 21 to 18. Do not infer the development advantage transfers. Six assigned RL pairs finished, five with both decisions and five ties. No RL in either archive.

On 145 archived positive-Y approaches through jobs 101894 and 101940 (repeated scenes, 23 unique, excluding the new trials), 28 received no final-wall point. Lack of any finger-joint motion above 0.28 milliradians from 24 ticks before to 16 ticks after detected contact, while the tip still advanced over 0.25 mm, was present on three misses and zero successes. This is exploratory, after seeing one of the cases. Test continued approach within the original pressure and time limits for this case. Also test for a weak differential response between the opposing fingers after the ordinary dwell and full safe retreat. A single fresh pass may recover cases where the controller cannot tell if the sponge was continuously touching. Never use the score or simulator object state as policy inputs. Retain existing overload, retention, travel and wrist checks. Source data for the exploratory comparison is private in outputs/y-wall-review/fingers-dev.json.

### 29 Dec 20:46 SGT · Hybrid guarded-trial

Job 102234, 8 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/guarded-trial/plan.json)

### 29 Dec 20:49 SGT · Parallel participant checks

Raised 102234 from 1 to 2 simultaneous starts after checking all pending and active account reservations. No model, reset or profile changes.

### 29 Dec 20:57 SGT · Verify the final wall using measured finger motion

Job 102269 compares the same coordinated participant with and without finger feedback on eight selected development starts. Recheck an unloaded moving approach. Retry once at a lower height after weak response only if the first pass withdrew normally and grip is intact. No change to pressure cutoffs or support requirements. Record actual intervention and all outcomes. Up to 1 simultaneous pairs.

### 29 Dec 20:58 SGT · Joint checks and genuine intervention accounting

By 20:57, 101674 had 19/20 development starts signed, 197 versus 161 points of 247 and 6 full completions. Travel alone did not resolve all last-wall misses. All six slide-press starts scored the first wall before retry eligibility. That experiment has zero active retries despite its higher total. The first demo-down pair got the last wall in both trials and finished 13 versus 11, with the downward allowance active only in the latter. Wrist locations had already diverged before the vertical adjustment. No deployment based on this comparison.

Finger feedback was reviewed against the public observations of 145 archived approaches. The moving-without-grip-response check activated in 3 misses and no credited wipe. After withdrawal, the separate low differential motion test would have initiated one more press on 7 misses and 8 credited wipes. Compare both aggregate results and the first actual changes. Job 102269 runs the unchanged participant against those checks on eight starts. The first 7 randomized training pairs have one win and five ties on the six jointly eligible starts. The episode trajectories diverged at tick 532 on the only win. The shift earned the wall but a causal gain is unproven. Continue to require independent evidence against the simpler fixed behavior before adding a learned component.

Verified a clean Git tree with only proposed source additions, the protocol checkout linked externally and the original offline model assets. The general client tests passed 20 with 6 environment-dependent skips. In the native GR00T environment all 7 entrypoint and model tests passed. No weights, videos or experiment data in Git staging.

### 29 Dec 21:00 SGT · Continue collection on one GPU

The eight-start resource check met its continuation condition. Cumulative advantage +1 on 6 jointly eligible pairs. Resumed ['102005_4', '102005_5', '102005_6', '102005_7', '102005_8', '102005_9', '102005_10', '102005_11'] with the original sources, assignment and one-task throttle. This is still training. No learned policy used for the task, no gain claimed. Keep testing the simpler controls.

### 29 Dec 21:02 SGT · Parallel participant checks

Raised 102269 from 1 to 2 simultaneous starts after checking all pending and active account reservations. No model, reset or profile changes.

### 29 Dec 21:22 SGT · Verify all twenty coordinated episodes and separate package readiness from measured results

The complete 101674 coordinated development panel earned 205/260, after 170/260 for 101426. Twelve starts improved, five tied and three regressed. All 20 achieved the lid, removal, storage and sponge steps. Floor 19, +X 18, −Y 19, −X 18, +Y 10. All surfaces and replacement lift 8, seated 7, lid closure 6. No flags. This result has no RL intervention. It remains development evidence. On five pairs from the new packaged comparison r06 had 49/65 and r07 48/65, even though r07 was substantially stronger in development. Complete the ten pairs and separately test the eventual candidate. Treat the 252-point public top-50 line with a time tiebreak as a moving target. Aim for at least 253.

The team asked to prepare the submission. The organizers confirmed 30 December 2026 at noon Singapore time. They accept a maximum of five valid submissions and use the latest. There is no receipt in the connected inbox and no team entry on the retrieved leaderboard. Neither check rules out an outstanding submission. Prepare an offline Docker archive, hardware/readme and checksums, keep model access private and wait for the team lead to complete the declaration. HTX currently has read access only. No upload or external submission made. Allow new hybrid experiments until 10am Singapore time, two hours before the cutoff. The original independent GR00T limit is unchanged. Exercised the boundary and shared STOP guards.

Prepared a matched recovery experiment. A 16-tick extension on detected late floor loading would have flagged both studied misses and none of 206 recorded successes. Optional pitch could recover four additional unloaded +X retry opportunities in archived presses. On 120 withdrawals, bounded world recentering flagged seven that did not verify. Unloading a stalled opening targeted four that did not verify and one successful release, so this requires explicit regression checks. First compare as a package on eight fixed development starts with a separate reference and randomized order. None of these projections count as live gains.

### 29 Dec 21:37 SGT · Can wrist deflection identify a missed press in time to recover?

Job 102397 compares a coordinated participant to the same participant with a final-wall wrist check on eight selected starts. Leave the first pass unchanged. Compare shaft pitch before, during and after a normal press. On weak response or insufficient measured depth, request one lower retry with a demonstration-derived downward stroke only after full withdrawal and six clear grip samples. No repeated attempts or changed pressure limits. Count new wall credit after reentry separately from incidental differences and compare full task scores. Up to 1 pairs.


### 29 Dec 21:37 SGT · Prepare the two checked archives and validate a public wrist measurement

The registration form calls for private Hugging Face delivery above 20 MB. The competition package needs a hardware declaration. The packaged client used 13,474 MiB of GPU memory at observation and had a 29,955,260 KiB process high water mark on RTX PRO 6000 Blackwell. Attached an external README with a resource allowance, original third-party notices and SHA256SUMS. Each release has exactly ten allowlisted files. Both complete tar hashes and the HF upload inputs verified offline. The independently audited 4- and 27-slot synthetic client reset paths passed. One synthetic inconsistent-wrist exception aborted a whole batch. We have not observed that naturally. Actual Docker namespace startup remains untested, and a local package score is not an official receipt.

A bounded retrospective review found low wrist shaft deflection under near-wall load in 18 of 25 misses and 1 of 106 credited presses. The three indicators are small angular excursion, weak sustained deflection against two unloaded baselines and shallow measured depth. The recorded first pass of 101674 would change all six missed dwells and none of ten credited ones. The CPU checks also rejected missing, misordered, stale and unsafe sequences. Freeze the response settings before rollout. Candidate reenters at most once after confirmed clearance with a retained sponge. Only the second approach is lowered and gets the demonstration-derived pressure adjustment. Record new points earned after reentry separately from earlier trajectory differences. This is an experimental control check, independent of the training-only RL pairs.

### 29 Dec 21:38 SGT · Paired check of recovery after late floor movement, wall slip and stalled disk withdrawal

Job 102402 compares the coordinated client with a single recovery configuration on eight selected starts. Extra contact time requires late finger motion on the floor. A single unloaded wall retry can adjust roll or pitch. A hand that has opened but drifted can recenter under bounded motion. A stuck opening may unload once. Keep all original release and pressure checks. Compare the entire episode, record opportunities and actual changes, and count every outcome. Up to 1 pairs concurrently.


### 29 Dec 21:43 SGT · Parallel participant checks

Raised 102397 from 1 to 2 simultaneous starts after checking all pending and active account reservations. No model, reset or profile changes.

### 29 Dec 21:43 SGT · Correct classification for the new pairs and test slot isolation

Two duplicate launcher paragraphs for 102397 and 102402 incorrectly called the diagnostic comparisons randomized training. Removed the duplicate paragraphs and fixed the launcher to end each specific entry before reaching the generic training text. Both are development pairs. Order is randomized within each pair, no examples are added to the RL dataset, and no policy sees an evaluator event. The original plans and source locks have not changed.

In a fault injection, two inconsistent public wrist-frame errors could interrupt an entire batch. A future deployment can isolate these errors by repeating the last validated arm and grip targets for just the affected slot with zero wheel commands. Five CPU tests passed, including peer continuation, a fresh slot after reset, unrelated exceptions, and no previous pose. The deployed r06 and r07 archives are unchanged. Checked r07 stage regeneration byte-for-byte. New export rejects pilot pairs and preserves the exact calibration bytes for a matched expert downstroke.

### 29 Dec 21:58 SGT · Private submission transfer and source review

The user requested that we check the organizer’s current participant guide and put the oversized Docker file on the dedicated private Hugging Face repository. The organizer accepts a Linux amd64 image archive with an endpoint-driven client, included weights and declared hardware. Verified the live guide against the local source. After explicit transfer authorization, the uploader rechecked all ten files, archive SHA-256 and private repository status before writing. Transfers are progressing with some retries. FormSG remains with the team lead. A Hub commit is not a competition entry. Do not change access, upload a newer candidate, or declare acceptance for the team.

Committed 248 local GalBot sources, tests, scripts and documentation in 2b7926e. The GitHub project is public. Keep weights, competition payload, private run files and unrelated edits out of this source branch. A pristine checkout with the selected files passed 27 protocol tests with six skipped, plus seven native fixture tests. Verified no unexpected whitespace changes except retained terminal blank lines in existing frozen inputs.

Placement failure evidence now includes two runs on 9350 and one on 1495. The commanded descent stopped at the nominal height with the visually corrected horizontal error below one millimeter. The measured lag remained below the supported release threshold even though the hand was stationary. Investigate a bounded contact probe with the original release checks intact. The improved score on one 9350 pair occurred without the intended recovery firing.

### 29 Dec 21:58 SGT · Complete participant whole-sensing

Job 102510 on all 20 prior development starts. A small expert-derived downward stroke, measured wrist deflection with one lower retry after complete withdrawal, delayed floor load, a single wall slip retry and bounded release correction. Same fixed inference profile and horizon for every start. Compare to coordinated 101674 including all stops. No learning updates and no mixed control arms. Up to 1 GPUs.

### 29 Dec 21:59 SGT · Parallel participant checks

Raised 102510 from 1 to 2 simultaneous starts after checking all pending and active account reservations. No model, reset or profile changes.

### 29 Dec 22:04 SGT · r07 private handoff verified and the next experiments are independent

At 22:03 SGT, confirmed that the immutable revision f45da296dcc8e1aa60e89df8a478a58544db176b in the team's private model repository includes the 17,773,025,280-byte Linux amd64 archive, README, SHA256SUMS and seven notices. All sizes and remote checksums matched. An independent HTTP request downloaded the README, checksum and 64 KiB samples at the beginning, middle and end, all identical. Archive SHA-256 d58270cbbebe3bb1e1a0c9cebd4e7be23d9348a32c09a2d545273d295deb180a. Shared the pinned link for the user to enter in FormSG. Our credential confirms team access only. We have no organizer receipt and no evidence yet of organizer-side acceptance of the read invitation. Do not alter this revision.

The r07 package has 85/104 on eight new first episodes versus 81 for r06. Development evidence remains 205/260 over 20 known starts. Finger pilot 81 to 90, but the only actual reentry produced a 9 to 9 tie. Wrist and recovery pilots still pending. On the first three wrist pairs no retry fired. Two GPUs run the integrated candidate 102510 with digest ddd610796613e3d99c7d527a121b3d4ade3fd8c2ec4b88b4cb061bad85e31e86. The CPU-only build 102522 is local r08. Verified its staged profile constructs wrist and downstroke classes with a 3.554 mm training prior. The normal pressure and release checks are still required. Selection depends on measured gains, not trial scheduling.

### 29 Dec 22:09 SGT · Contact after nominal height

Job 102542 starts eight local matched trials. Three repeats at each of two prior installation stalls and two known successes. Compare the same participant with or without a small axial approach. At the nominal height require twelve slow observations and three new estimates of in-hand position. Limit the axial command increment to 1.5 mm. Keep support, release and seating checks unchanged. Count any actual intervention and compare after the trigger. Up to 1 pairs at once.

### 29 Dec 22:19 SGT · Align the wrist before another final-wall attempt

Job 102591 on eight paired development starts. Same coordinated version in both arms. The treatment detects weak wrist response and can request a second approach only after a normal withdrawal, a retained grip and a short alignment under the original limits. Recheck grip, height, direction and motion before another approach. No extra contact time or larger pressure request. Verify actual retry, score after the retry and final outcome separately. At most 1 pairs at once.

### 29 Dec 22:28 SGT · Recover one missing randomized observation

Job 102622 reruns control row 23 at start 620. Job 102005 task 11 lost the connection at tick 1200, before sponge pickup or the assigned choice. All original results are preserved. Same snapshot and random assignment. Record the new job ID in the ledger. The previously completed trial 22 remains unchanged.

### 29 Dec 22:29 SGT · Parallel participant checks

Raised 102510 from 2 to 3 simultaneous starts after checking all pending and active account reservations. No model, reset or profile changes.

### 29 Dec 22:30 SGT · Verify the FormSG handoff and evaluate the packaged policy

Read the complete private r07 archive back from the pinned Hugging Face revision f45da296dcc8e1aa60e89df8a478a58544db176b. All 17,773,025,280 bytes produced the same SHA-256 d58270cbbebe3bb1e1a0c9cebd4e7be23d9348a32c09a2d545273d295deb180a as the local archive. Access for the recipient and the team's FormSG receipt still need confirmation. No declaration or form action on the team's behalf.

Ten separate matched starts scored 103 → 107/130 (r06 → r07), four gains, four ties, two losses, with two complete runs each. Keep r07 available. The 205/260 development result should be reported separately. The full clip for start 8974 was checked and shared.

At 5213 a credited final wall triggered a second attempt because reach was 248.5 mm despite 8.74 mrad span and 6.41 mrad bend. Remove the distance-only trigger in the next trial. On 131 archived histories it uniquely detected just one missed press. New trial results must include cases where an unnecessary retry prevents replacement.

Control observation 23 lost its original gRPC session before the treatment. My retry wrapper passed a string to a Path method after sbatch. Worker 102615 rejected the missing job receipt and did not simulate. Its log and a separate failure record were retained. Changed the wrapper to hash the script before submission and persist the job ID first. Job 102622 successfully started with the same pinned observation in a new directory. No RL applied to r07.

### 29 Dec 22:32 SGT · Independent package checks r08

HTX array 102632 runs 10 matched resets through local gRPC with at most 1 concurrent GPUs. Image sha256:15d29ed8a5e0dea15f7614d50e2b66e068162651a44d465e4ffe921bafbd6d4a, server registration 72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1. End on 13 points, 1400 repeats after the first identical action, 14500 steps or a 2600 second local test bound. Report all outcomes including stopped runs. These are local package checks, not organizer scores.

### 29 Dec 22:36 SGT · Share the next free slot

Job 102510 continues all 20 starts. Return its maximum from three concurrent starts to two after each active trial finishes. Reserve room for two independent simulations per GPU on the supported-contact test. Do not interrupt active trials.

### 29 Dec 22:38 SGT · Load-aware retries and placement test

Job 102642 runs all 20 prior development starts, with a single fixed profile. Keep the early downward motion. Require a weak measured wrist response for re-entry and align while clear. Release a sustained far-wall load before pressure trips. If the first near-wall contact slipped, preserve the angle after load on a second press and ignore slides that start too late. Check nominal fixture height and withdrawal on replacement. Measure actual activations. Compare to 101674 by start, including every stop. Two isolated simulator and participant processes per GPU. Up to 1 GPUs.

### 29 Dec 22:38 SGT · Continue collection on one GPU

The eight-start resource check met its continuation condition. Cumulative advantage +2 on 12 jointly eligible pairs. Resumed ['102113_4', '102113_5', '102113_6', '102113_7', '102113_8', '102113_9', '102113_10', '102113_11'] with the original sources, assignment and one-task throttle. This is still training. No learned policy used for the task, no gain claimed. Keep testing the simpler controls.

### 29 Dec 22:40 SGT · Run paired simulations on the next participant

Job 102642 is testing a single fixed policy from snapshot fa5b0fe3d7ea56cb9ed59426a3e5eb51d0b04df5334b03d0c9be8a5695d35503 on 20 development starts. Each GPU hosts two isolated clients with distinct reset positions and separate logs. Offline checks passed for preserving all earlier plans, separating the starts, withholding loaded tilt only after a retry, ignoring unexplained late drift, excluding missing wrist feedback, full withdrawal and retained grip before re-entry, and restoring height before a new approach. The fixture probe selected three prior timeouts and none of 77 releases in the replay screen. The far-wall check can release a measured rising load after sustained support. Actor versions r07 and r08 were frozen beforehand.

CPU r08 build 102522 verified the full archive. My initial probe used the wrong shell, so 102627 ended before testing. Running it in Bash as 102629 passed two-state construction, wipe and closure heads and 6,024 imports with zero external modules. Local matched validation 102632 is active. r09 build 102645 and CPU validation 102646 are local only.

The interrupted control completed as job 102622. Among 16 returned training pairs, both actions were eligible on 12. The bounded move won three, tied eight and lost one. Resumed the remaining eight training pairs one GPU at a time with no changes in assignment. This is exploratory evidence and the learned actor is not deployed. Wrist-load 102397 index 7 lost both Isaac servers during camera initialization before any simulated decision, so only seven matched results count. The posture-aware candidate is tested separately.

### 29 Dec 22:47 SGT · Share the next free slot

Job 102510 continues all 20 starts. Reduce its maximum from two concurrent starts to one after each active trial finishes. Reserve room for two independent simulations per GPU on the new pressure relief comparison. The 87/104 development tie so far includes three unnecessary retries. Do not interrupt active trials.

### 29 Dec 22:52 SGT · Corroborate pad load and reduce stored wrist offset

Job 102702 repeats all 20 development starts from initial reset. The candidate adds joint corroboration before an optional last-wall retry and horizontal relief after support. The ten array members each run two isolated sessions. Same policy for all 20. Compare to 101674 and 102642 by matching each initial position. Track actual changes and every failure. No score, seed, arm number or previous trajectory in the participant. Up to 1 GPUs.

### 29 Dec 22:56 SGT · Compare the last-wall and placement failures before the next release

One reviewer reconstructed public finger motion. The other reviewed installation and lid closure. In the latter archive 27 runs scored 12 and only three of them reached the closing stroke. The pressure-relief signature occurred in seven of those 12s plus two runs with an uncredited last wall. None of 49 complete runs had it. Keep the original support, pressure and seating checks. Reduce a large horizontal request only during the first three positive lift corrections, up to 5 mm each, with a reduction in both predicted tip and wrist error. A CPU test replays the first changed command and tests untouched controls.

Start 4314 joined 5213 and 7458 as a 10-point false retry in r08. A complete trial can still be lost after good wrist feedback. The new candidate checks two finger linkage differences during a 28-tick stationary interval before allowing another approach. In my local replay of 76 valid sensor histories there were 19 wrist warnings. It suppressed four correctly, kept 14 genuine misses eligible and retained one false alert on 9350. It would prevent all three recorded r08 false retries. The linkage values are simulator-specific and need live confirmation.

Job 102702, snapshot 369b682493b8106bf820012c93f48a690c238786ebb026fd37ee8354e9dbb836, started in Zellij from this fixed combination. It uses two independent participant sessions per GPU and every one of the same 20 development starts. It takes the first freed slot for both improvements. The narrower comparison of horizontal relief against the existing policy will use another slot. Local archive build 102708 and CPU test 102709 remain separate from Hugging Face. The r08 package scored 12 instead of 9 on 9421 but the hand did not start closing after visual verification failed. [Comparison](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-9421-r07-r08.mp4).

On r09 start 5213 the arm settled vertically but maintained 3.1–3.7 mm normal lead during free alignment, so re-entry was abandoned at the 120-tick limit. Earlier successful approaches started with a median of 2.23 mm on 137 recorded dwell histories. Test a change in the alignment controller to remove stored lead before approaching, without loosening active-contact bounds.

### 29 Dec 23:06 SGT · Continue a moving, unopposed final-wall approach

Job 102749 on all 20 development starts with the same participant. Preserve the wrist and linkage checks. If 11 public observations show continuing forward travel without finger deflection, reject the tentative hold. Keep the original time, descent and pressure bounds. Stop correcting when load appears. Check actual activations, wall credit, replacement and closure against 101674 and 102702. Up to 1 GPUs, two independent episodes per GPU.

### 29 Dec 23:07 SGT · Relieve a sideways pull during supported release

Job 102750 compares eight paired starts using coordinated r07 and the same policy with one feedback change. A supported downward release with both downward lag and horizontal tip lead over 60 mm can take up to three 5 mm steps toward the measured wrist. Each step must reduce both wrist and tip offset. No earlier intervention or relaxed support, release, tracking or inspection criteria. Count activations and all paired outcomes. Up to 1 pairs simultaneously.

### 29 Dec 23:08 SGT · Distinguish a moving sponge from a completed hold

The completed 20-start r07 reference earned 205/260. Of the 55 missed points, 16 were missed surfaces and 36 were points blocked on the 12 runs missing a surface. One further seat and two closures account for the last three. Recheck the five surfaces first. Retain the immutable r07 package until more complete evidence is available.

Replay up to the first decision found five moving contacts in 87 records, all uncredited. The proposal stayed inactive on 65 credited and 17 other missed contacts. Only public wrist and finger history can cause a change. Keep the linkage-based veto for a repeat, preserve the original motion and pressure envelope and share the downward command allowance across a resumed approach. CPU tests covered the prior handoff flags, linkage vetoes, missing grip, old frames, time and pressure stops and a shared stroke budget. A replay cannot establish a score gain.

Zellij launched 102749 as whole-motion (r11) after all of 102402, and 102750 as a paired release experiment after all of 102542. Verified each predecessor reserves one GPU, each successor is limited to one, and no second dependency claims either slot. CPU build 102751 and isolated probe 102752 cover the local r11 artifact. The stream audit now has 19 of 24 RL training pairs. No RL actor in any release.

### 29 Dec 23:16 SGT · Check delayed landing and reduce pressure when wrist support changes

Job 102778. Same profile on all 20 development starts. A light late impact may keep the floor command unchanged for 16 more ticks. A rapid vertical change near the last wall with a measurable jaw change but minimal pitch response may trim the forward command once. Never increase lead or lower the floor target. Compare with both 101674 and 102749. Track actual interventions apart from overall scores. Up to 1 GPUs, two independent simulations per GPU.

### 29 Dec 23:17 SGT · Test a delayed floor landing and one gentler final-wall request

Review of the public 50 Hz observations showed that four more uncredited floor wipes settled too late for the three-sample load plateau. On the reconstructed trajectories, the additional test changed four misses and zero successes. The new branch only holds the existing floor command for 16 extra ticks, with no target or pressure increase. Loss of grip or an old observation cancels the extension. A separate review of the first last-wall press found five candidate changes among 49 misses, none among 166 credited presses. Limit the first forward request to 3.85 mm in place of 4.5 mm when vertical support changes suddenly without a corresponding wrist bend. Leave all other components and bounds in place. Both observed immediate pressure stops were on the same start. Live benefit is unknown.

The runtime guard tests and public replay passed, including the real motion transform on all five warnings. Array 102778 uses all 20 starts as r12 after 102591. Its CPU-only build and package probe are 102779 and 102780. The independent seat check review found one plausible rescue on 21 long enough rejected histories, so keep it offline. A 39-pixel shift after placement credit on fresh r08 trial 9421 also argues against advancing on earlier placement evidence alone. On the first two r10 starts both tasks finished, but neither actually needed a linkage veto or the release correction. Credit no specific change for that improvement.

### 29 Dec 23:32 SGT · Interrupted r09 development start

Job 102900 reruns just row 7 from reset on 3010. The participant step in 102642 task 3 timed out after the five early points. Last heartbeat was tick 1600. No wipe or replacement point was seen. The neighboring run and failed attempt remain intact. The plan and source fingerprint fa5b0fe3d7ea56cb9ed59426a3e5eb51d0b04df5334b03d0c9be8a5695d35503 are identical. Charge one slot after 102113. Exclude the partial attempt from totals and label the rerun.

### 29 Dec 23:38 SGT · Check a learned release cue on settled placements

Job 102917. Pair by start with r12 and r07. One identical profile for 20 starts, two independent sessions per GPU, up to 1 GPU. On a centred, settling load, two successive release windows similar to those in expert demonstrations can open the hand. Keep the normal support path, actual opening and visual seat checks. Record triggers separately. Stop counting this as useful if it increases rejected or lost replacements.

### 29 Dec 23:38 SGT · Release diagnostics, expert supervision and packaging checks

In the 685 eligible training demonstrations, measured vertical tracking lag met the conventional 30.94 mm support cut at only 98 expert opening frames. Median lag was −0.425 mm. On development start 4150, 102642/4 received 12 points but commanded 22 extra downward moves and timed out before opening. The score is used for diagnosis only.

Fitted a nine-coefficient release-window classifier from two near-opening and three earlier windows per training carry. The 44 held-out demonstrations produce 23 cues at opening and 6 at 64 ticks early. A raw cue is insufficient. The added path requires two consecutive cues, a stable held object near the expected fixture, eight fresh observations, a settling load, the original minimum descent and no probe or active unloading. Keep the existing hand-opening, clearance and camera checks. The development replay flagged 7 of 206 recorded carries, including five 12-point stops and zero of 72 successful episodes. These are triggers, not recovered points. The 20-start r13 test 102917 waits for the one GPU used by 102510. The fit reproduced the exported coefficients, and tests passed for stale inputs, counterexamples and unchanged profiles.

The first r10 CPU probe used two new r12-only attributes. A compatibility fix for those absent flags kept both assertions mandatory on r12. Running the probe again with no change to the packaged bytes passed under 102903. r11 passed 102752. No change to the private r07 archive.

### 29 Dec 23:45 SGT · Persistent slide on the first wall

Job 102957. Same participant as r13 plus one optional observation window before leaving the first wall. A high-heading arm posture adjacent to the previous range now requires a sustained shift by 28 ticks and through 40 ticks. Every existing grip, unloaded pose, movement and pressure limit still applies. Count changed pitch requests and any new missed wipes. One fixed profile on every development start. Up to 1 GPUs, two independent sessions per GPU.

### 29 Dec 23:47 SGT · First-wall review and an unseen packaged completion

The old posture test blocked a second approach on 102642/6 and 102510/2. Both were slipping while loaded and moved into an acceptable pose after retreat. The extended dwell review requires 2 mm of lateral slip by tick 28 and a sustained slide through tick 40 even after an early warning. It only allows the original pitch correction after every existing load, angle, command and retreat guard. On 289 earlier development presses, this identified two missed contacts and changed none of 227 credited presses. Both first commands passed independent checks. Job 102957 waits for 102642. It compares r14 against r13 with this one change. It has not yet shown a recovered point in simulation.

In the packaged r08 test on start 7976, the event log includes all 13 points through closure at 163.12 seconds. The same r07 start scored 9 and missed the last wall. Verified the end frame of the 5× clip. Cameras and public state drive the policy. Offline scoring supplies the annotations. This is one local paired example, no ranking claim.

### 29 Dec 23:51 SGT · Let weak final-wall contacts settle after withdrawal

Job 103003. Compare to r14. Verify the same clearance and grip before starting another approach. If the rearward tracking correction is cancelled by the old position target, shorten the forward lead up to 0.75 mm per update and 2.5 mm total. Keep timing and all stability bounds. Also check a short reach with small wrist bend and no detected linkage load. Count actual interventions, acknowledged wall contacts and carry-through on all starts. Up to 1 GPUs.

### 29 Dec 23:52 SGT · Final-wall clearance and what the learned residual actually does

Two missed final-wall contacts on 5213 and 9874 reached a second-pass alignment but spent 120 ticks waiting. The position feedback continued to oppose a correction while the normal tracking lead stayed around 3.6 mm. Preserve the 3 mm re-entry threshold. Test a 0.75 mm maximum decrease per update after three settled observations, with a 2.5 mm total allowance. A low-bend, short approach with no linkage support also requests a check. Across 215 dwells on 23 development starts there were two extra warnings on misses and zero on credits. The retrospective alignment screen suggests a first change on two uncredited attempts and neither credited one. This screen omits body movement, which stays mandatory at runtime. Job 103003 follows 102702.

All 24 randomized training pairs are complete. Both participants reached the eligible action in 19 pairs. Comparing successful contact followed by retained withdrawal, the lateral choice helped five, tied thirteen and hurt one. Fitted weights are locked at SHA-256 666a3bd3fe5e90543be49701068192eeb1f8264283fbc1812a06a67053b06da4. Bias minus the sum of absolute nonbias weights is +0.000450002. The inputs are clipped to ±1. Every one of the 16 corners produces the same choice. The policy thus permits every otherwise safe lateral shift. It is equivalent to a constant permission after the motion guard. Validate it against zero shift on the 12 preassigned pairs. It cannot show an advantage for context-dependent RL over the same constant permission.

### 29 Dec 23:58 SGT · Local regression and score checks before midnight

All ten contact, withdrawal, pressure, profile and alignment checks finished, including the reconstructed first-wall evidence and negative controls. The two release checks on r10 and r11 and the r12 CPU check all pass. Snapshot of the 32 current source and test files is commit ffe1039ab4fe7c09c087130c3a332d33ca43b233, kept local. No model artifacts, competition package or unrelated working-file changes are in that commit.

The live scorecard now assigns every point lost to an early stop, a missed wipe, the three later points blocked by a missed wipe, or the remaining replacement and closure milestones. The 29 December leaderboard shows 252/260 and 85.9 seconds at rank 50, so 253 would clear that snapshot. Among the first six r08 fresh package trials, all five wipe surfaces received credit every time, but two placement timeouts, one drift during pressure relief and one failed visual seat check cost six points in total. Complete all ten trials before a release recommendation.

### 30 Dec 00:03 SGT · Validation of frozen contact actor

Job 103073 evaluates one learned decision against no lateral change on the 12 held-out starts with identical pressure limits. Both use the complete participant session. No training outcomes or new updates in this comparison. Maximum 1 GPUs.

### 30 Dec 00:23 SGT · Recovery after camera obstruction or slow arm motion

Job 103176. Fixed r10 profile plus a new multiview rebound check during a decline veto, a guarded forecast for a shorter sponge reach and a bounded extension while withdrawal is measurably progressing. No direct change to pressure, placement or completion criteria. Compare 20 starts against both r10 and r07 and inspect actual triggers separately. Up to 1 GPUs, two isolated simulations per GPU.

### 30 Dec 00:29 SGT · Distinguish brief wrist motion from sustained contact

Job 103210. Use r16 plus r15 wrist alignment and a new two-sided check after the first final-wall retreat. Only suppress a retry for a measured release of finger and tracking displacement after sustained depression. Check a bend that reverses during the requested hold for re-entry with the existing load, approach and withdrawal limits. No extra pressing time or depth. Same profile on all 20 starts, at most 1 GPUs. Count new and suppressed decisions separately from actual wipe and final scores.

### 30 Dec 00:33 SGT · Hold submission and test contact recovery

The user asked to keep improving and leave submission on hold. The r07 archive remains intact. No review link, form, or new model upload. Ten GPUs remain an account-wide limit. The two reviewers handled short diagnostic jobs and the Slurm tasks run independently.

- The 205/260 development run lost 52 of 55 points on starts with incomplete wiping. When any face misses, the next three credits are locked. The two highest priorities are real contact on +Y and a safe exit from the first wall. Full scores and individual triggers must be tracked separately.
- For r16 we branched from r10. On 102510/14 the loaded arm reached a joint stop. A 20 mm shorter target, assessed over 20 updates, projects joint 60 from −0.159 to +0.033 rad. It changes the tracking term by at most 2 mm per update and leaves the normal motion bounds in force. The audit found one possible activation and none among 298 credited transports. On 102749/3 the hand missed clearance by 0.91 mm while still withdrawing. We kept the distances and load conditions and added bounded time only while fresh measured progress continues. Four recorded timeouts pass the continuity test and interruption, stall and overrun checks deny it.
- A release on 102749/2 was physically complete but the required wrist score could not recover to its value before obstruction. An additional camera check uses six reference views and 12 new agreeing views, then four further votes above the absolute thresholds with the geometric and finger checks intact. Replay would permit at +448 ticks. Removing any of 16 views denies. One probable activation across 445 observed histories and zero among 24 unique historic failed packs. This is a pilot, not a guarantee.
- r17 tests the measured release of the fingers and command tracking lag versus an earlier high bend that reverses during the hold, with the r15 alignment. An implementation that treated unloading as a global veto missed the strong-bend reversal on 102542/15. Corroboration now applies only to the weak-bend branch while the original continuous linkage veto retains priority. Across 224 first presses the offline flags went from 35/47 missed and 5/177 credited to 38/47 missed and 1/177 credited. Trigger counts are retrospective. Both trial sources, independent ledgers, and local CPU packaging are isolated. All 14 checks passed, including truncated, stale and future-frame cases.
- The reference in the 5090 thread uses privileged observations. [OmniReset](https://arxiv.org/abs/2603.15789) motivates training near the contact transition, [SGS](https://arxiv.org/abs/2610.12465) reweights moderately difficult situations and [AlphaNIST](https://arxiv.org/abs/2610.13354) combines diverse resets and repeated assembly experience. [Mind the Gap](https://arxiv.org/abs/2602.08776) motivates measured command error as an input without a force sensor. These are local adaptations. The training-only reweighting and 8-sample tracking feature changed zero of 42 held-start decisions. Do not spend another GPU on indistinguishable actions. The original frozen trial continues.
- Test training demonstration 103 separately with the scene, previous actions and drive targets restored. Compare a free approach from tick 2976, a shorter start at 3040 and direct contact at 3072. Check the following 48 simulated samples against the archive, a local approach and the raw prefix when available. Evaluate both physical contact and drift. Never count assisted examples as autonomous trials and never use simulator state in the participant.

### 30 Dec 00:36 SGT · Held contact diagnostic train103-a

Job 103244 checks the physical fidelity of raw expert controls, four restorations with and without the previous drive targets and three preparations of a final-wall hold from 96, 32 or zero approach ticks. Only training demonstration 103 is read. Uses an isolated evaluation-format simulator. No policy training, assessment, or score during this diagnostic.

### 30 Dec 00:46 SGT · Dense reset pilot and account limit

Training-only diagnostic 103244 completed. For demonstration 103 the three 48-step free-approach continuations at step 2976 all stayed within tolerance, while three restarts at 3088 in contact lost pose parity. With the previous drives and history restored, all nine held the sponge but only one produced a continuous 25-tick positive-Y hit in the common 48-tick window. The raw initial episode failed to hold the sponge at 1396. Retain only verified free-space cuts for further training interventions, measure new physical outcomes and make no generalization claim from one episode. No score, official seed or deployment control uses those simulator states.

After 103244 another project used two additional short jobs. An overlap briefly raised account GPU use to eleven at 00.44 SGT. Renamed the new jobs 103254 and 103270 to htx and put only pending GalBot array members 103073_[3-11] on temporary hold. Now ten are running. No new launch until the account has room. The verified r10 package test gets the next free slot.

### 30 Dec 00:46 SGT · Independent package checks r10

HTX array 103272 runs 10 matched resets through local gRPC with at most 1 concurrent GPUs. Image sha256:860f364a84eb86e7d00cceb821389d09cfe60ddf25b04f86150ff7500313d64a, server registration 72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1. End on 13 points, 1400 repeats after the first identical action, 14500 steps or a 2600 second local test bound. Report all outcomes including stopped runs. These are local package checks, not organizer scores.

### 30 Dec 00:52 SGT · Diverse free approach test train-height-a

Job 103287 runs 16 distinct training demonstrations with held-sponge free space cuts and two comparisons per episode in reverse order. Compare recorded controls and a smooth 6 mm lower right-hand trajectory. Predeclare 25 consecutive measured contact steps during an 80-step window plus retention. Keep all readback, drift and failed grip diagnostics. No participant, score or evaluation reset used.

### 30 Dec 00:54 SGT · r08 completed, fresh r10 packaging and first diverse training experiment

Verified 20 identical development starts for r08. It scored 218/260 against r07 at 205, with ten gains, eight ties, two losses, eight full completions and no sequence flags. Its package earned 117/130 against 107 on the ten separate starts. The first r10 package run is in progress under Slurm 103272. Use the same ten starts as the earlier packages. Do not combine evaluations. Rank 50 is now 256 points with 136.9 seconds on the official board viewed at 00.50 SGT. Aim at least 257 to clear this snapshot. This remains a local experiment, and external submission stays on hold.

Two new short jobs from another project independently overlapped the GalBot and longer project reservations, briefly raising total usage to twelve. Renamed the GPU jobs to htx and held two future GalBot batches to keep other projects and running episodes intact. Training pairs 103073 resumed and r14 is running under 102957 after r09. Upon a new reservation check showing nine GPUs, the assisted experiment 103287 took the next free slot. Slurm will start pending r12 members 3–9 only after that job finishes. The pending jobs are no longer on hold. The isolated experiment was checked on CPU against the exact state and action layout for all 9,200 steps. It uses 16 distinct episodes from 107 candidates among 215 training sources, eight in each base orientation group. Compare two opposite-order repetitions per approach. Report similar pre-action states and all trials separately to audit stochastic drift. Use a real change in sustained contact and retention before giving a lower target more testing. No public controller change or training claim from these diagnostics.

### 30 Dec 00:59 SGT · 01.00 SGT review and private launch checks

Independent verification finds r08 218/260 and r09 217/260 across all 20 starts, with r10 at 187/208 against 166 on its first 16. On separate matched packaged starts r08 scored 117/130 and the first r10 package scored 13/13 on 9421, previously 9 for r07 and 12 for r08. Checked a 33.56 s clip through stable closure. Independent wall-shift evaluation is still early. Restored training approaches tied on the first nine complete demonstrations. r16 and r17 images passed local offline imports and two-state CPU checks. Updated the offline report from 119 to 126 anonymized public scores, checked all tied rows. Position 50 was 256 points at 136.9 seconds. The previous day's snapshot understated the cutoff. No external submission or policy upload.

### 30 Dec 01:07 SGT · Cost and outcome of the held-grasp intervention

Training job 103287 completed all 9,200 physical steps and all 64 restarts across 16 separate training episodes. CPU verification in iteration/feedback_dense_height_test.py checked the two counterbalanced repeats, firm grip, readbacks, source digests and continuous contact. Actual median changes during the full 6 mm command were 5.53 mm down at the wrist and 5.42 mm down at the pad. Valid free approaches were 32/32 in each condition, grip retention 30/32 and sustained positive-Y contact with retention 12/32. Matching the pre-action states within 4 mm and 0.03 radians gave 11/31 both ways. No branch decision changed. Exclude a further uniform height change. This tests one motion change on assisted training starts and provides no RL or task score gain. Follow up on timing and the difference between a sliding pad and a blocked wrist. The original demonstrations, trial evidence, deployment observations and official metrics stay separate. The Slurm dependency resumed 102778_3. The pinned CPU test and the dated leaderboard snapshot are saved at local commit 4e68174.

### 30 Dec 01:16 SGT · One lead and two wipe failures to prioritize

The full development run 102702 is signed at 235/260, 11 complete, 15 with all surfaces. Direct comparison with the previous leading fallback 102510 on identical starts gives +17, nine gained, six tied, five declined. Compared with the older packaged 205 the net is +30. Positive Y misses on 3869, 591 and 2725 cost up to 12. Positive X misses on 331 and 7272 cost up to 8. Three lost closure points and two lost installation points make up the remainder. Keep the coupling of the GR00T features, skill models, base tracking and feedback checks fixed. Put no more compute into broad new configurations. Keep r10 as lead and r08 as fallback pending the same ten package checks.

Applied reversible holds to pending members of 102749, 102778, 102917, 102957, 103003 and 103176. Never terminated a running episode. Moved the existing last-wall check 103210 from waiting on 102750 to waiting on the completed 102702 so it could start sooner. The original predecessor record remains in the frozen log. The first freed slot increased the packaged array 103272 from one to two concurrent jobs. Slurm warned that the already finished task 1 did not change. The surviving siblings and actual running jobs confirmed two. Continue respecting the account cap of ten. Lead view GalBot-focus.md reports matched totals and disjoint lost points. No upload or submission.

Two finite CPU audits have finished. The global 6 mm drop is rejected. Sustained +Y contact was unchanged, 20 of 32 streaks shortened. On the first wall the reliable slip warning at +28 should stay, since a lateral correction in contact could drag an obstructing finger. Use a small world-Y pivot only after verified withdrawal and measurable pose convergence. Retain live grip and all pressure, travel and route limits. Conditional effect estimates and assisted trials receive no points.

### 30 Dec 01:25 SGT · First-wall finger clearance

Job 103453 repeats the fixed 235-point participant on the same 20 development starts with only the unloaded wrist correction enabled. Require a positive slip alert, no late linkage load, actual retreat, fresh grip, stable position and measured direction change. Keep the first approach, normal command, contact time and later sequence unchanged. Count triggered motion, settled retries, wall credit, costs to successful starts and the full score separately. Up to 1 jobs in parallel.

### 30 Dec 01:26 SGT · One lead and two measured wall corrections

Job 102702 finished at 235/260 on the shared twenty development starts. Eleven perfect runs. The five missed walls cost 20 of the 25 missing points, including the blocked later work. The previous package remains the backup until the independent comparisons finish. Kept the user’s hold on submissions. No GPU cap increase. After freeing the earlier comparison slots I raised 103210 and 103272 to three simultaneous pairs and single trials respectively. Reduced 103272 to two at the next natural finish, leaving running work untouched.

The study of first-wall misses exposed low finger clearance. Commit ce27644 adds a guarded second approach only after the sponge is unloaded, with four small pitch changes about the held tip. It checks the observed pitch and motion before re-entry. First approaches stay unchanged. All 15 CPU regression scripts finished. Job 103453 began in Zellij on one freed GPU at 01.25 SGT, with frozen source inventory 45bd38b0c2d79c0f58168a7430f88f985866db7caac95a7107cc9b0995a7e79a. Job 103210 still missed the last wall on its first completed challenge case. That case reached the pressure limit at 24 ticks and did not enter the release verification branch. Investigate the measured grip before deciding to keep this bundle. Compare both changes against the same 20 lead starts. No score credit is inferred from the CPU tests.

### 30 Dec 01:43 SGT · What counts for ranking and which policy to keep

I checked the official rules and the 30 December public table at 01.29 SGT. The lead scored eleven 13s, three 12s, one 11 and five 9s. That is 235/260 or 90.38% with a 169.4 second tie-break. Rank 50 was 256 points at 136.9 seconds. The local result would insert around 72nd. To reach 257, recovering all five wall failures with every subsequent point is still two points short. Keep the lid and replacement diagnosis active. Evidence is in GalBot-scorecard.md. This is a development comparison, not a competition entry.

The current stack uses GR00T features, learned motion modules and programmed feedback. I reviewed https://allenai.org/blog/molmoact2 and https://github.com/Physical-Intelligence/openpi for the proposed switch. Their pre-trained action models could use the existing demonstration data but would need an action mapping, new training, packaging and a fresh set of closed-loop tests. No measured advantage on this task has been established. Preserve all four operations through sponge pickup that passed 20/20. No model swap for the deadline.

I found 23 early last-wall pressure withdrawals with at most 24 ticks of sustained controller contact in the recorded development episodes. None earned that face. At 28 ticks there were two misses and one credit. Longer pressure stops sometimes earned credit. The current policy fully retracts and exits on pressure. In commit 59e454d one measured retry is possible only after the original pressure withdrawal, six clearance readings, a stable open path and retained sponge for presses under 32 ticks. The ordinary load, alignment, displacement and pressure limits still apply. All 16 CPU scripts passed, including three recorded re-entry opportunities and adverse cases. A second pressure event still ends the attempt. Reduced the pending last-wall allocation from three to two to make room for this isolated comparison.

First-wall job 103453 on start 331 detected the slide. After 32.3 mm of withdrawal, active motion fell below 0.7 mm per sample but the controller still saw 8.24 mm total error. The 7.6 mm vertical offset remained nearly constant. No pivot took place and this run scored 7/13. On start 7272 contact succeeded on the first pass so the correction never ran. I held only pending tasks 2–9. The correction needs a check of actual horizontal lag and vertical stability rather than further trials of an unreachable 6 mm threshold.

### 30 Dec 01:43 SGT · Last-wall pressure recovery

Job 103650 repeats the same lead on all 20 development starts. The only change is one optional re-entry after measured full clearance from an interrupted last-wall press. Keep the original pressure cut-out, grip and motion limits. Record actual re-entries, resulting contact, blocked and restored later milestones and matched losses. The test uses up to 1 GPUs with two independent sessions per GPU.

### 30 Dec 01:43 SGT · Hybrid whole-pressure

Job 103650, 20 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/whole-pressure/plan.json)

### 30 Dec 01:51 SGT · Verify first-wall settling under vertical load

Job 103697 keeps the original wrist pivot and motion limits. Check the actual lateral tracking, measured motion and change in vertical error during withdrawal. An existing, stable vertical offset can keep the total error above 6 mm even when the grip has settled. Require both a measured pivot and new physical contact to claim a fix. Compare against the frozen lead. Up to 1 GPUs.

### 30 Dec 01:51 SGT · Hybrid whole-pivot

Job 103697, 20 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/whole-pivot/plan.json)

### 30 Dec 01:54 SGT · Guarded correction tests and post-release diagnosis

Job 103650 in codex uses the frozen source list a07b5efc6c8dc28335bb99ffcb3f7b92de2f36c28f738cfea42e0aab07004292. Job 103697 uses 8ebe4111cc0033b22cc6d49cba0f87010e69c2bb441f4af25400af41977d49c3 and commit c3b5eff. The second job separates the remaining horizontal wrist error from a small stable vertical offset. In the recorded first-wall miss, the two low-motion readings now permit a first 5 mrad request at tick 2628. Excess lateral error, changing height or tracking angle still veto it. No physical gain has been measured from this offline result. Both changes passed 16 CPU scripts. As the previous first-wall run finished I moved one slot to 103650, now two GPUs. Total stays at ten.

I inspected matched wrist and head frames for 8365. In a failed run fingers partly reloaded after opening and the disk tilted while the hand tried to rise. In a success the hand stayed open and cleared. Screened 130 earlier released placements and 40 additional releases using only sensed jaw, motion, wrist rotation and command lag. The early load pattern can precede a jam, while a later warning occasionally overlaps a success. Test only early relief with a small change toward the measured position. Separately nine of 141 measured seat-to-close transitions had no translation violation but exceeded the existing yaw limit. Check heading recovery only after verified seating, open fingers and measured retraction. No change to the working opening or extraction stages.

### 30 Dec 02:11 SGT · Replacement clearance and closing handoff

Job 103853 repeats the same lead on all 20 development starts. Before releasing the replacement it leaves every command unchanged. In a narrow finger reload window after opening, shorten the existing lift offset. If eligible after confirmed seating, clear the hands and correct heading in place before starting the learned route. Verify action changes and actual placement and closure, including all regressions. Up to 1 GPUs with two sessions per GPU.

### 30 Dec 02:11 SGT · Hybrid whole-release

Job 103853, 20 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/whole-release/plan.json)

### 30 Dec 02:11 SGT · Recheck the cause of missed points and keep replacement work in parallel

The signed local package comparison is complete. All ten common starts count. r07 scored 107/130, r08 117/130 and r10 108/130. The lead on the 20 development starts remains r10 at 235/260. Keep both source profiles for a separate comparison. Reusing the ten package starts to select the submission by score alone would overstate certainty.

An independent reviewer confirmed that job 103697 made a measured wrist change and a second full press on 331. Slip fell from 11.39 to 0.83 mm but the wall remained uncredited. The reviewer is checking angle, finger loading and alternatives. On 7272 the press succeeded without this intervention. No demonstrated improvement. The frozen shift on 103073 has a minimum decision margin of 0.000450 over all possible clipped inputs. This is effectively a constant action. At eight completed pairs the 80 to 92 improvement disappears when both have every prior point, 54 to 54 across five pairs with three +Y hits each. Keep all twelve pairs in the main analysis.

The separate after-release trial 103853 was submitted via Zellij, initially throttled to one GPU. Its source digest is e729b03f83e90ce10e9d8e03621fcd79fc87f011fa277b4876a5c212dfb2eaab. Commit 891a7d3 passed all 21 CPU test scripts. Evaluate commanded relief after finger reload and observed heading recovery after verified seating. Log changes separately from score differences, and count any earlier regressions. No new upload or submission.

### 30 Dec 02:23 SGT · Restore wall contact after a verified miss signal

Job 103919 evaluates both corrections on all 20 development starts. A slipping first-wall press with two low headings can trigger a small unloaded shaft roll. A final press with weak wrist and finger response can trigger a new approach after full withdrawal. The stationary residual must match the same arm before its original approach when the fixed tolerance cannot be achieved. All original force cutoffs and single-retry limits remain. Quantify fresh contacts after each intervention and full scores with paired losses. At most 1 GPUs and two isolated sessions per GPU.

### 30 Dec 02:23 SGT · Hybrid whole-feedback

Job 103919, 20 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/whole-feedback/plan.json)

### 30 Dec 02:35 SGT · Independent contact review and two early stops

Complete 103210 result 225/260 against 235/260 with 11 full finishes each. Ten starts changed scores, split evenly into gains and regressions. No promotion. Review outputs/second-review-summary.md documents the physical wrist check used in 103919. The earlier pitch changed the measured tip but failed to earn the wall.

Commit 570f9d0 passed all 23 CPU scripts. Job 103919 uses source digest 35e5c7de87ee32851311b407b0064ef88a27a5f4ff9d71f9cc00bd6897de0fe2. On a slipping first contact, roll around the unloaded shaft only with low actual and requested headings plus weak finger response. On the final wall, use joint displacement relative to the previous free windows, shaft motion, counterevidence during retreat and a stationary comparison with the arm before the original approach. In 252 first dwells out of 272 archived windows the new rule would warn on 24 of 48 misses and zero of 204 credits. All cases are retrospective and correlated across starts. The other 20 were pressure cases, outside this rule. A dark band by the sponge in the wrist camera overlapped both successes and failures. In particular the wider and darker band at low image rows occurred on 26 misses and 48 credits. Do not use that alone to authorize a retry.

First two runs on 103919 scored 7 and 8. Neither correction ran. 331 scored the first wall without turning the wrist, then timed out while clearing toward the next wall. 3869 had a fluctuating finger reading on the second transfer. Re-examine these early stops separately. A wall credit at a later simulation time does not imply a successful retry.

### 30 Dec 02:46 SGT · Check the handoffs between wipes and after placement

Job 104006 runs the same integrated participant on the 20 development starts. Keep the two feedback checks. Allow visibly progressing clearance, a single small vertical unloading adjustment on persistent oscillation, and measured support before an interrupted far press. Original withdrawal, alignment, contact and load checks remain. Enable the guarded replacement and stationary heading check. Count each intervention separately from the complete score and keep all regressions. Up to 1 GPUs.

### 30 Dec 02:46 SGT · Hybrid whole-transit

Job 104006, 20 development reset trials using up to 1 GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan](/tier1/htx_joseph_wong/cook/embodied_ai_2027/out/recheck/hybrid/whole-transit/plan.json)

### 30 Dec 02:47 SGT · Vet contact timing before crediting a retry and evaluate the transfer to closure

The first calibrated last-wall repeat on 5213 in 103919/4 scored 12. The evaluator recorded that wall at tick 4697. The next approach began at 4900 and contacted at 5280. This was an unnecessary retry. I removed any inference that credit seen earlier came from the second approach. On this trace the two finger readings and increasing bend under load supported the initial contact despite the small release signal. The next test suppresses a retry when this independent combination holds. The earlier offline screen of 24/48 misses flagged and zero of 204 credited cases flagged did not predict this new false alarm.

Frozen source 7e70b90a in Slurm array 104006 combines that check with bounded vertical relief on an unstable transfer, continued withdrawal only during measured progress, and a stationary heading check after alignment. The arm must first return to the original target and recover steady grip. The 3010 trace previously stopped after reaching the alignment target and rebounding by a few milliradians. The revised stationary check would have accepted it at tick 8012. All 24 CPU checks completed. Commit f9b3bb4 saved locally. The run started with one available GPU under the ten-GPU account limit. The 235/260 development lead remains unchanged pending closed-loop evidence. No submission.

### 30 Dec 02:57 SGT · Test a short vertical release of wrist pressure and separate the effect of the learned shift

The 215 participant installation traces include 15 stops while relieving pressure. In a typical stop on 9061, the hand was barely descending at a measured offset around 36 mm while rotation error rose from 0.17 to 0.45 rad. Pressure then moved the hand out of the original supported window. A four-reading load and rotation check would have changed 13 of the 15 pressure stalls, five other incomplete handoffs and two of 142 verified seats. These are opportunities and regression risks. The check cannot establish a gain without another closed-loop run. The change in local commit 4ecb405 holds XY and orientation and reduces existing downward error for a bounded time, leaving the 25 mm release and all visual checks in place. All 25 CPU checks passed. Slurm 104006 expanded to three GPUs as capacity became available.

The 12 held-out comparisons of a final-wall action finished. Score 122 to 143 out of 156, final wall 7 to 10 and perfect completions 2 to 6. Four of these comparisons had unequal earlier outcomes. For the other eight the score moved from 88 to 93 out of 104 and final wall from 5 to 6. The actor always picks the same action when eligible. The original actor test used a different stack. The 235-point policy never requested this shift in its 20 starts. Check the same bounded 16 mm adjustment on the lead for a direct comparison before considering a change. No new RL training or promotion is justified by the aggregate alone.

### 30 Dec 03:03 SGT · Check load when the replacement meets the edge of the mount

Job 104132 runs one policy on all 20 starts. Keep the transfer, contact and closure checks. A wrist rotating under sustained load with a stalled approach can shorten the existing vertical request once. Preserve the previous XY and orientation during relief, all support and release checks, and the visual seating requirement. Track activation and actual later outcomes. Maximum 1 GPUs in parallel.

### 30 Dec 03:05 SGT · Isolate the 16 mm free approach to the last wall

Job 104138 uses the original verified participant on the same 20 starts. Apply the learned policy’s only selected motion when advancing with retained grip in the free approach. Allow no lateral correction under load or during a second approach. Record use of the correction, preceding surfaces, last wall, subsequent milestones and complete scores. Maximum 1 GPUs.

### 30 Dec 03:10 SGT · First verified withdrawal recovery and final-wall test allocation

On start 331 the new integrated version earned all 13 points versus 9 from the lead. The first wall had been credited at tick 2452, well before the new withdrawal time allowance at 3016. Continued clearance reduced the remaining offset from 8.48 to 3.33 mm in the recorded extension. At most 32 extra ticks were used. The complete new run ended at 172.32 seconds. Attribute the handoff only to this intervention. The 3010 completion did not trigger the heading correction. Start 3869 still stopped on the final wall.

The isolated pressure retry finished 220/260 with six full runs against 235/260 and eleven. I held pending tasks 8 and 9 on the weaker release-only comparison after 12 runs, leaving running jobs alone. Array 104132 tests the mount with source 1a14e9b7. Array 104138 tests only the 16 mm free approach shift on the 235-point lead with source b6a19ace. The first-pass correction requires forward motion, a fresh aligned frame and retained grip. All 26 CPU checks passed in the shift profile. Local commit a094551. All GPU allocations kept at or below ten across the account. Results remain local.

### 30 Dec 03:23 SGT · Separate two first-wall errors using measured grip and forearm motion

The first-wall review covers 284 completed development approaches with wrist observations and full pose logs, with 26 missed presses. Seven misses on one repeated pose (331) had a forearm angle above the existing limit at the free settling step and no roll correction. The arm moved back inside the existing limit well before contact. Resume the unused roll only while advancing in verified free space with a decreasing forearm angle and a fresh, aligned grip. Three public-telemetry replays changed the command 52 to 60 ticks before the original hold. This describes a repeated start, not a generalization test.

For a folded arm, train a regularized logistic predictor on the gripper angle, image centroid of the held pad, and first commanded shaft tilt before pressing. On 49 early examples with the starting pose held out in turn it flagged 7 of 13 misses and 2 of 36 credited presses. The fixed model flagged 2 of 5 additional misses and 0 of 8 credits from later jobs. Above the fixed threshold the command can reduce the next tilt toward the median of credited approaches. It preserves the existing tip pivot, force checks and release. Commit 75b83db, all 27 scripts passed, local only. Inputs and diagnostics are in outputs/GalBot-grasp-clearance.py and .json. Compare the complete profile against the unchanged lead. The shift and mount comparisons remain separate.

Decision on Y. Among 268 first attempts, 20 closed early on the jaw-load check and 44 normal dwells missed. Four of the pressure stops had already earned credit. The jaw opening changed quickly, while the wrist tracking limit did not trip on these 20 cases. Keep the safety limits. Check if feedback can distinguish an unsupported hold before asking for another pass.

### 30 Dec 03:29 SGT · Align an obstructed grip before the first wall

Job 104270 checks an observation-based first approach on the unchanged lead. When the elbow is folded, use the wrist marker and grip estimate to bound excess shaft tilt. When the forearm has reached its rotation limit, resume an interrupted alignment only in confirmed free motion as that joint moves away from the limit. Track corrections and new credits independently. The order changes to inspect earlier misses first. At most 1 GPUs.

### 30 Dec 03:33 SGT · Last-wall evidence and the next check at pickup

From 268 archived first approaches, the sensor window at initial contact flags 10 of 60 missed contacts and zero of 208 credited ones. This is a retrospective rule discovery on repeated development positions. No new credit is claimed. The implementation rejects stale grip observations and broken sampling, requires normal tip speed above 0.33 mm per observation with median above 0.52 mm, wrist lag between 3 and 7.5 mm and jaw range under 0.18 mrad. Keep the existing rate, pressure, direction and retention stops, defer for under 124 ticks and 25 mm only during the first approach. All 28 CPU checks finished at 19:33 UTC. The separate first-wall comparison 104270 is running within the account cap.

The next possible shared cause is the open-hand alignment before closing on the sponge. Across 256 development positions and repeats with both walls logged, the lowest first-wall grip bin earned first-wall credit in 26 of 43 but last-wall credit in 38. The highest grip bin earned 43 and 30 respectively. Explore an observation-only, bounded correction using camera and alignment history before closure. Repeated starting positions confound these bins. Require new full runs to attribute any benefit. No release, submission or other-project change.

### 30 Dec 03:36 SGT · Distinguish a static grip offset from last-wall contact

Job 104297 compares the verified policy on the same 20 development positions. During a first approach with a securely held sponge, defer the contact decision for at most 124 ticks and 25 mm while the tip advances under a steady jaw angle. Continue with the usual speed and pressure limits. Stop deferring if motion slows or load changes. Record interventions and lost or gained credits. At most 1 GPUs.

### 30 Dec 03:42 SGT · Predict the sponge offset with the hand still open

Job 104324 evaluates a single adjustment on the original verified policy over the same 20 development resets. Three images and grip-frame error readings predict lateral offset before closure. If the forecast lies outside the central observed grasp range, recenter by at most six millimetres. Keep all existing camera, jaw, reach and release gates. Measure impact on both walls, the grasp and subsequent steps. Maximum 1 GPUs.

### 30 Dec 03:42 SGT · Prioritize the grasp over another wall-only variant

I trained a ridge regressor on three successive observations with the hand open, using measured relative sponge location, change in lateral offset, wrist marker position and area. The label is measured offset at the original close. It receives no reset identity, reference motion or assessment at runtime. Of 284 archived approaches, 282 qualified. Mean error was 0.666 mm in leave-one-position-out evaluation on 217 earlier windows and 0.559 mm on 65 later windows from the same development pool. The latter were also viewed during design, so this checks prediction accuracy, not independent improvement. Across these later windows, 13/16 central forecasts between −4 and 0 mm earned all five wipes versus 22/49 outside. Differences by initial pose could explain the association.

Target the median −1.16 mm among 43 successful central grasps from earlier trials. Apply a bounded 5 mm negative or 6 mm positive change to the open-hand target for under 60 ticks. Preserve open-hand speed and workspace bounds, original gripper, orientation, wrist approval, load and release checks. No movement change with a stale marker or motion of the base. In recorded examples, 62 stayed unchanged, 159 requested a positive correction and 63 a negative one. Refit and 29 CPU checks passed. Commit 5651f87. Compare actual measured change, pickup, both wall credits and complete scores in 20 new full resets. The previous wrist realignment job 103919 ended 223/260, down 12 points from the lead, so retain the original policy for this test.

### 30 Dec 03:54 SGT · What changed in the pickup and replacement tests

The original transfer variant 104006 ended at 220/260, seven perfect starts, versus 235/260 and 11 perfect on the lead. Keep it out of the selected package. On 104324/3 the new open-hand predictor measured a +1.28 mm forecast, adjusted by +3.17 mm and closed at −0.41 mm. Start 331 got the first wall but ended at 7/13 during withdrawal. On the last 80 ticks the remaining distance fell by 14.31 mm to 14.49 mm. Over the last 20 ticks the tip advanced 3.94 mm. Offline replay of the moving-grip condition passed. A future combined comparison should include only the independently gated withdrawal extension, which previously activated on 104006 and still required complete clearance.

After six starts no replacement relief command had activated on 104132. Keep running the fourth pair, hold only remaining pending siblings 4–9 and divert that slot to an earlier phase of the same problem. Commit d6d38a8 fits six measurements at the start of final descent, using the first 108 eligible archives and checking 41 later ones. Of the six later cases flagged, five lacked visual confirmation and two lost the point. Of all 149 eligible placements the speed limit could change a command in 19, including seven missed placements and seven unconfirmed credited placements. The new gate can only shorten a downward step for up to four commands. No change to grip, support, clearance or seating conditions. All CPU checks passed. No new placement gain claimed.

The official leaderboard still showed 256/260, 136.9 seconds at rank 50 at 03:52 SGT. The current published submission deadline is 30 December, noon SGT. No submission or transfer.

### 30 Dec 03:57 SGT · A same-position comparison explains why early success is inconclusive

The three unassisted starts at 4150 share the same initial position. Comparing the raw recordings and exact 50 Hz event files, 104270/1 had no first-wall intervention and missed that wall. The 5 mm target correction in 104324/0 changed closing offset from roughly −5.3 mm in the first run to −2.36 mm in the second and earned first-wall credit. The last wall was missed, so both runs scored 9/13. The separate 104138/9 earned 13/13 in 163.96 s and applied the 16 mm move before the last wall. That intervention happened later than first-wall contact. Do not attribute first-wall credit to it. [Phase-aligned recording](outputs/GalBot-4150-comparison.mp4) and [complete run](outputs/GalBot-hybrid-104138-9-0-8198-5x.mp4).

### 30 Dec 04:04 SGT · Carry the adjusted sponge grasp through first-wall withdrawal and the final wall

Job 104503 preserves the open-hand policy and adds two observation checks on the same 20 development starts. An incomplete withdrawal may continue only with recent, measured progress and secure grip. A last-wall approach may continue at normal limits while the tip is still advancing under a static jaw offset. Compare to the original lead and to the grasp change alone. Separate first-wall credit, complete wipes, placement and closure. At most 1 GPUs.

### 30 Dec 04:05 SGT · Two concrete failures after changing sponge pickup

Compare three changes together in job 104503. Frozen inventory 317a7c04173808c96ec721e87a6dbc340a7dc05be2a5c8c9bef0931d0064431d. The two new checks passed with exact time-aligned observation histories. On 104324/0 (4150), contact was accepted at 248.42 mm while the tip was still advancing. The first-approach measurement passes the no-load condition. Use the initial attempt in the replay because the later alignment record includes prior_press. On 104324/3, the withdrawal check with the actual body motion, wrist lag and gripper sequence grants the next four ticks, without relaxing the clearance test. This evidence only shows an action would have changed. Full runs determine efficacy. The broad 30-test suite had passed before the isolated plan addition. Seven targeted checks then passed, including the combined plan. Source commit 1f51491.

First-wall risk alignment changed no commands on the first six starts and the free-motion test changed none on the first two. The older relief after the mount stalls (104132) changed none of the first six. Held pending low-yield siblings after 10, 6 and 8 starts respectively. Keep the integrated trial, existing controls and placement test within ten GPUs account-wide. The alternative speed-limited placement check is next in line for capacity. No changes to unrelated jobs.

### 30 Dec 04:09 SGT · Reduce downward motion as the replacement approaches its mount

Job 104535 uses the same 20 development starts and the original verified profile. A fitted model estimates risk from wrist lag, lateral residual, current and changing grip and descent speed. Limit the vertical request for at most four commands on risky approaches. Retain the original grip, position, pressure and visual release checks. Measure physical correction, placement, verified withdrawal and final score. At most 1 GPUs.

### 30 Dec 04:14 SGT · Separate the calibrated wrist check from other recovery changes

The original set of 312 final-wall approaches included 39 retry requests. Three reached another wall contact. Of the three, one newly earned credit, one missed and one had credit already. Inspecting each attempt corrected my first interpretation. All three that used measured calibration got through. The missing initial wrist reading on the other requests usually reflects an older controller with calibration disabled. Changing the 3 mm criterion or increasing force would address the wrong cause.

Reconstructed finger movement, deflection, unloading and free reference on 323 completed, unassisted development approaches. The replayed bend matched 213/213 available logged values to 0.01 mrad. Among the 37 calibrated approaches the reference matched all 26 measured values and all 11 absences. Of 30 weak-contact warnings, 27 coincided with a missed first press. With a valid reference 25 of 26 coincided with a miss. These are correlated historical starts, and the moving-tip check overlaps with 13 of these misses. The figures indicate potential eligibility only. They do not show 25 recoveries.

Test the calibrated check without the shaft rotation, finish changes or pressure retry that were mixed in earlier trials. Change only that flag from the cleaning trial with identical starts. Preserve the initial approach, pressure veto, stationary withdrawal check and maximum one second approach. Record re-approaches separately from newly earned points. Commit 0867b57. Ten CPU checks passed including original alignment, unloading, pose, plan and wrist calibration tests. See outputs/GalBot-Y-response.py and GalBot-Y-results.py for the diagnostic. Job 104535 is running for the replacement descent. No change to package selection or distribution.

### 30 Dec 04:17 SGT · Test free-space wrist calibration after a weak final wipe

Job 104579 adds only the calibrated retry to the open-hand, withdrawal and final-wall checks. A single re-approach requires a weak wrist response, little finger displacement, measured clearance and a retained grasp. Match any stationary tracking bias to the same hand before its approach. Preserve all pressure and timing limits. Compare actual retries, recovered wall contacts and completed tasks against the same 20 starts. At launch the limit is 1 GPUs.

### 30 Dec 04:31 SGT · Verify which correction actually mattered on 331 and 4150

The 16 mm sideways approach (104138) finished at 223/260, down 12 versus 235/260. It earned the last wall on 14/20 instead of 17/20. Keep it out. The first wall tilt check 104270 ended at 108/130 versus 116, and moving-tip rejection 104297 at 66/78 versus 68. Small ordering advantages did not survive those comparisons.

On 104503/0 start 4150 the adjusted pickup got 13/13 after a 9/13 result on 104324/0. The moving-tip gate did not activate, so that gain cannot be assigned to the gate. On 104503/1 start 7272 the first wall was recovered and placement was credited. The measured release lag went from 83 to 39 mm and the lateral error grew to 29 mm. The robot correctly withheld opening beyond its 25 mm support window. It stopped on 12/13. On 104503/2 the far wall received credit but the jaw had changed by 16.28 mrad even after release from the wall. Keep that pressure stop.

Start 331 shows an actual intervention. 104324/3 earned the first wall but stopped during withdrawal on 7/13. The renewed withdrawal check on 104503/3 issued 20 additional four-tick commands over 1.60 s. Residual distance fell from 13.68 to 4.60 mm. This trial cleared the wall, earned all wipes and seated the replacement. It stopped at 12/13 because the robot did not verify seating. Earlier 104006/0 used 32 additional ticks and completed 13/13. Trajectories differed before the shared trigger. See [three clips aligned on 331](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-331-comparison.mp4) and [full 4150](/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/GalBot-hybrid-104503-0-0-8292-5x.mp4). The comparison freezes the last image after the early stop during the second segment.

### 30 Dec 04:31 SGT · Narrow the pressure retry and add an independent visual cue

Among 208 complete runs with the recent controller families the first missing point was the last wall in 36, first wall in 24, seating in 16 and lid closure in 27. Some first misses at the last wall followed a pressure stop on the previous wall. Do not count these as contact failures on the last wall. The open-hand comparison has 12 complete starts and is close to the lead. Leave it running on a single slot once its two current pairs finish. The cleaning and calibrated comparisons have three and two slots respectively, the placement trial one. The first free slot is reserved for the new recovery test within ten GPUs across the account.

Commit abfd2d5 adds two specific observations after the final-wall retreat. Require a short negative grip excursion, recovery to within 1.5 mrad of the unloaded grip, and a visibly retained pad for an interrupted press. Never restart after a persistent grip change, long pressure event, missing images or a second approach. For an apparently complete press check whether the finger linkage and marker changed very little, the wrist bent weakly and no other support check was positive. Both require the original reference, measured clearance and normal alignment and force limits. No additional motion while the hand is loaded.

A six-input regularized logistic regression identified six additional misses at 0.75 on the earlier held-position folds and later development screen combined, with no extra positives among successful contacts. The simple agreement check identified eight under the same analysis, also with no additional false calls, so use that for the trial. The rule and threshold were selected with access to this archive. They require independent validation. The pinned CPU check used 336 original approaches, hash ec26aca7ad545ecb347e4db671f0eb2e192c21bc32fd4c7e0d310baff6c6dd15. It reproduced eight extra low-response and eleven transient-load warnings, all on missed first attempts. An eligible retry does not guarantee another contact or a new score. All 32 CPU scripts passed. This change is off outside the comparison. No upload or submission.

### 30 Dec 04:35 SGT · Recognize an unloaded sponge from the hand and camera

Job 104701 tests two additional reasons to request one calibrated final-wall re-approach. On a full weak press require small wrist deflection, finger linkage response and image change. After an early pressure stop require a short compression that has returned to its unloaded aperture. Retain the original withdrawal, measured alignment, detection, grip and pressure vetoes. Compare each signal and actual recovery with the previous profile on the same 20 starts. At launch the limit is 1 GPUs.

### 30 Dec 04:45 SGT · Follow demonstrated descent speed on high-risk placement approaches

Job 104821 retains the complete touch comparison. Change only the vertical request for a risky placement between 123 and 50 mm above the original grasp. Use measured wrist and grip history, the estimated part residual and median requested motion from the training demonstrations. No changes to gripper opening, clearance, supported release or success checks. Inspect all 20 starts for intervention, seat and closure. At launch the limit is 1 GPUs.

### 30 Dec 04:47 SGT · Preempt a loaded replacement placement with demonstration speed

The previous launch 104535 reacts once near 98 mm and only for four commands. It fired on three of four starts and those four totalled 42/52 versus 47 on the lead. The visually clean placement on 1393 also worked before the change. On 7458 movement was reduced but the replacement failed. Keep that launch separate. On early placement traces the typical unsuccessful approach was already moving 5 to 8 mm sideways per update when the wrist entered 90–98 mm above the original grasp, despite tiny errors at 125 mm. The previous speed cap came from a fraction of the largest demonstrated downward step during the entire transfer.

Commit ee8c587 uses the original training height reference and the same 0.21 m tip transform on 685 valid training carries. At the first crossing of each descending height, calculate the requested movement over the next four frames. Median movement is 9.54 mm near 123 mm and 5.64 mm near 60 mm. The new profile changes only the downward component for at most 12 commands between 123 and 50 mm. Never request more descent than the existing servo. Preserve the release, pressure, lateral control and tracking checks. Compare whole-descent against whole-touch with just that change. Job 104821 is active under name htx.

An eight-input logistic regression uses grip change, wrist lag and motion, downward speed and the estimated held-part error to screen for post-release visual failures. The 108 earlier records contributed to fitting. A screen leaving one pose out at a time flagged 15 of 36 failures plus 6 confirmed cases. On the 108 later development records the score was 15 of 34 plus 6. These records informed model selection. They are not blind test data. Initially the CPU test confused the 42 predictions from different cross-validation fits with those from one deployed model. Replaced that assertion with an independent refit check on every output. The deployed fit flags 40 cases, 30 of which lacked visual confirmation. All 34 CPU scripts passed. Raw development data and counts in outputs/GalBot-placement-motion.json, sha256 a2c0ab5d6158044673b5e0f6a89f234947fdad61af07110c359fd3d9a1e2b5f6.

### 30 Dec 04:47 SGT · Build one local archive for a matched package comparison

The first ten completed starts of 104503 scored 115/130 versus 110 for the same starts on the lead. The adjusted grasp reached the first wall on 10/10, versus 8/10. The last wall dropped from 8/10 to 7/10. The delayed contact action fired on 8365 and 5213. Only 8365 earned the point. In 104579/0 the simulator credited 9874 at wall tick 1909, before the calibrated second approach at 2124. Count this as an unnecessary retry. In 104701/1 the pressure change did reverse, but the pre-approach wrist readings were still rising and did not constitute a settled reference. Do not treat this as a completed recovery.

Freeze whole-cleaning (source manifest 317a7c04173808c96ec721e87a6dbc340a7dc05be2a5c8c9bef0931d0064431d) for local package comparison r18. This is a test candidate. The lead remains r10 and the backup r08. The ten matched starts already used for r07, r08 and r10 will test the full package. The registered 20 reserved starts remain unused until selection. CPU-only jobs 104829 and 104830 prepare and inspect the package. The server and evaluator match the locked source inventory. The Docker service denied access from the headnode, so validation continues through the separate local unpacked image and gRPC tests. No upload, form or change to r07.

### 30 Dec 04:54 SGT · Keep the free-space wrist reference and pressure vetoes

I tested whether a moving wrist could substitute for four stable observations before a last-wall approach. Among 364 prior approaches, 237 had a usable reference and 127 lacked one. A monotone extrapolation added only two likely misses at the cost of flagging one credited attempt. None of the 30 rising windows had the later settled readings needed to validate its predicted bias. Keep the original veto. On the current touch run for 3869 the jaw returned after a 7 mrad compression, but the wrist reference was missing. No second approach was made. This is an unresolved miss.

At sponge pickup the positive correction group reduced the median lateral error from 3.3 to 2.4 to 1.9 mm over the next eight ticks as the jaw actually closed. The outcomes of modest remaining error and near-centred grips overlapped. Do not add a fixed delay. Across the far X pressure stops, 9874 still had a 16.3 mrad jaw change on clearance. It would be wrong to ignore retained load simply because the wall already earned a point. Check whether the separate supported-clearance test can be retained for stable cases.

### 30 Dec 04:59 SGT · Distinguish clearing the previous wall from missing the final wall

I extracted seven interruptions on the far X wall from public sensor logs. I used the existing 28-tick stationary support test and the original clearance and grip conditions from feedback_transit_test, which assumes the usual six good readings and retained grip in its reconstructed checks. The test would allow four of seven to proceed. These include 104579/2 and 104701/2. It rejects the 16.3 mrad residual in 104503/2. One allowed case had continued to 13 in an earlier full run (104006/6, start 9874). This is a reason for a controlled full-run comparison, not four recovered episodes. Keep pressure cutoffs and the physical withdrawal unchanged. Isolate supported exit from the two other changes previously coupled to settle_entry and compare to the complete pickup and wipe candidate.

### 30 Dec 05:04 SGT · Check a completed far-wall withdrawal separately

Job 104973 uses the adjusted pickup, progressive withdrawal and motion test of whole-cleaning. After an interrupted far-wall press, require the existing sustained support test and complete clearance, a retained grip and light residual load before moving to the last wall. Keep all pressure cutoffs and contact commands. No entry relief or other final-wall changes. Measure the actual handoff and subsequent wall and placement points. Up to 1 GPUs.

### 30 Dec 05:06 SGT · Retain the complete pressure withdrawal and compare the handoff only

The independent clearance check is commit 44016ea. The 35 local test scripts completed, including six recorded pressure stops. The dedicated switch does not turn on entry relief or change the last-wall threshold. Development job 104973 starts from reset with the whole-cleaning settings and this one extra check. It began in the Monitors tab of the codex session and now runs up to two GPUs. The existing descent and touch comparisons also have up to two each. Every increase was checked against the shared ten-GPU account budget. The first two runs of the demonstration-speed profile reached 13 but their predicted risks were 0.13 and 0.26. Neither changed a descent request.

Kept completed comparisons and held only the queued siblings 6–9 of the wrist calibration test 104579 and 4–9 of the shorter descent change 104535. Calibration scored 127 versus 132 on 12 starts and its extra approach on 9874 followed an already credited press. The shorter descent test had not improved the score at the checkpoint. The pickup change alone completed at 218 versus 235. Combining it with progress feedback reached 214 versus 209 after 18 matched starts. The first wall improved from 16 to 18. Last wall and full runs remained tied at 15 and 9. Wait for the two remaining starts and a separate package comparison before choosing a release.

### 30 Dec 05:15 SGT · Independent package checks r18

HTX array 105052 runs 10 matched resets through local gRPC with at most 1 concurrent GPUs. Image sha256:9031c7da37842f362e4827ffe06c87b2709c412796be50dd21ce673ce8386eda, server registration 72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1. End on 13 points, 1400 repeats after the first identical action, 14500 steps or a 2600 second local test bound. Report all outcomes including stopped runs. These are local package checks, not organizer scores.

### 30 Dec 05:16 SGT · Match the frozen package and test a separate response to binding

CPU build 104829 verified all 29,862 files in r18. The archive is 17,773,056,000 bytes, SHA-256 9031c7da37842f362e4827ffe06c87b2709c412796be50dd21ce673ce8386eda. Job 104830 passed isolated offline imports and two-state construction. I checked the local queue and directory before starting a single matched comparison 105052 from Zellij with the same ten previously registered starts. The local unpacked-image simulator still needs to complete. There was no upload or official form action. The hand and descent tests now have one and two slots respectively, clearance falls to one as the current pair finishes. New package jobs get the vacated slots within the cap.

On starts 7272 and 7745 the command was sometimes over 100 mm ahead of the measured tip sideways while the downward lag approached 78 mm. From 685 training trajectories, 453 had a loaded near-mount observation with at least 10 mm of downward lag. The upper quartiles of their per-episode peak tracking errors were 44.47 mm lateral and 38.95 mm vertical. I built a separate single-window correction that shortens both demands after two successive slow off-centre measurements. It checks retreat direction for wrist and tip and has no authority over the gripper, support threshold or camera. Among 216 archived approaches, 23 would change. Prior outcomes included 16 stopped before release, four unverified after release and three confirmed. This measures targeting, not recoveries. The source changed via a limited patch checked against the tracked base. The earlier failed broad edit wrote none of those files.

### 30 Dec 05:18 SGT · Shorten both requests when placement stalls under load

Job 105116 uses the supported-clearance candidate on the same 20 starts. A single short relief interval requires two consecutive off-centre lower observations with lateral and vertical tip errors above their demonstrated bounds. Decrease both commands within the original tracking limits. Keep the release radius, support, camera and stage checks and all earlier tasks unchanged. Count actual corrections, placement, visual confirmation and closure. Initial maximum 1 GPUs.

### 30 Dec 05:32 SGT · Separate the lid camera timing error from late placement failures

Whole-cleaning finished at 240/260, 11 perfect out of 20 development starts. Local r18 passed unpacked gRPC checks and CPU build verification. The official Docker runtime is still unverified. Matched job 105052 started with three GPUs, the first two scores are 9 and 9. Both missed the last wall. No submission. Held remaining whole-touch siblings after 75/104 vs 90 and no perfect runs. Start 9350 reached a scorer placement but the robot never confirmed it. Whole-envelope 105116 is independently testing 12 bounded corrections from a fit on 453 of 685 captures when the wrist is loaded and has a position error. Whole-descent 104821 has 128/130 vs 118 but only one run actually used the slower movement and it stopped at 12. Do not credit it with unrelated early gains.

To explain inconsistent openings, compared two camera appearances for the same 20 development starts. The recorded wrist poses match up to tick 524 on all 20. Average original lid template similarity differs by 0.093 with the background, versus 0.014 for the center crop. Across 305 records the two groups have similar total scores. Test the timing change alone against whole-cleaning. CPU runs 105145/105153/105157 evaluated frozen RGB and both CNNs. With 36 view checks, 20 fresh positive CNN pairs, and 12 still views the estimated mean interlock gap is 9.6 vs 36.2 ticks. Reconstructed videos are diagnostic. Excluding template scenes, no early decisions vs stable labels on 361 train/calibration, 128 validation, 74 evening traces, with 3, 0, 1 earlier existing permissions respectively. Use the independent crop only following transfer, with settled full-view checks. Require closed-loop evidence before adopting.

### 30 Dec 05:40 SGT · Test lid visibility across backgrounds

Job 105191 changes only the camera evidence for whole-cleaning on the same 20 starts. Following left-arm transfer, require a settled lid, two confident networks over fresh views, persistent central template agreement and continued broad-view evidence. Record extra permissions, actual opening order, extraction, complete wipes and full score. At launch up to 1 GPUs.

### 30 Dec 05:42 SGT · Keep one score candidate, an independent camera test and a direct check of the last wall

At 05:36 SGT whole-descent had 152/156 on the first 12 development starts. Nine complete starts and all walls on 12. Only one approach changed speed. On 591 the second pass earned the final wall. Keep r19 as a challenger for independent starts, using the exact manifest 35f44988d08900013b187dd86962fb2245f268c33e11ca3f0d376ef17c622863. Started local CPU-only archive and probes 105175 and 105176. The earlier r18 archive had 43/52 over the first four matched starts versus 39 for r07. Do not replace a verified fallback with evidence from partial runs.

Commit a8ef7c1 adds the optional center-crop interlock to the participant and a direct event record. All 38 CPU checks passed, including 40 recorded camera traces, contact interlocks and strict profile tests. Sent job 105191 from Zellij when the last active touch pair finished. Its first slot stays within ten total GPUs. New background timing events are displayed separately. No other-project changes. After seeing two unconfirmed late placements with a 5b credit, asked an independent reviewer to distinguish an early latched point from a genuinely seated part after release. Never treat simulator credit as a signal to move. CPU job 105203 compares the gripped pad and its reflection across prior attempts to see if the robot can detect false contact earlier.

### 30 Dec 05:52 SGT · Look for a sideways slip with low finger load

Job 105218 changes only detection on the first wall of whole-cleaning. On folded approaches require sustained lateral drift, reduced visible pad area, fresh held observations and little finger strain, including during withdrawal. Use the original clearance, pitch, second-approach and retraction checks. At most one second press. Count detections, verified re-approaches, recovered surface points and final scores. Up to 1 GPUs at launch.

### 30 Dec 05:53 SGT · Shift the next comparison to observed pad slip, keep placement protections

Whole-touch stopped at 91/130 with zero completions over ten starts. Whole-supported tied 88/104 and has no standalone evidence of a new recovery. Held its unstarted siblings 4 through 9. Whole-envelope still runs that support check and independently recorded its first two load-relief actions on 5213 and 1393. Both received 12 points then stopped on fixture movement. Whole-descent caught up to 192/208, missing the first wall twice on the newest pair. A local score can hide multiple failing contacts. The first seven r18 package starts scored 76/91. Even three perfect runs cannot beat the r08 matched total of 117.

Independent late-stage review on 173 eligible camera checks found one possible fallback at 0.88 mm residual margin. Leave all release, verification and closure guards unchanged. Wrist video job 105203 found 268 usable last-wall dwells. Gap to the reflected pad correlates with contact but overlaps strongly across pad angles. Do not command deeper motion from that signal. Switch focus to the missed first wall on the folded arm.

A wrist and finger replay covering 315 first-wall events yielded 73 adjacent folded postures with full windows. Lateral travel beyond 2 mm and continuing, marker shrinkage and low linkage motion through unloading jointly flagged 17 of 22 misses and zero of 51 credited presses. Cases recur across controller variants and the same archive was used to develop the rule. This is detection, not confirmed recovery. The 17 traces pass the isolated detector and integration tests with protected movement vetoes. Whole-shear 105218 from Zellij is an independent change relative to whole-cleaning, source 21fcc1bdbaa79ece9b0db54f56ec8fdd9d7756e52ff3d9297da200c203174153. Original clearance, orientation, load and single-retry limits remain. No release or submission.

### 30 Dec 05:57 SGT · Confirm a faster visual decision with unchanged score

The two first-person recordings on 7272 show stable opening at 9.28 seconds. Whole-cleaning allowed the grasp at 11.36 seconds and lifted the part at 12.90. Whole-focus logged an extra permit at 10.80 and lifted at 12.34. Both scored 12. This is an actual 0.56 second timing change with no new point. See outputs/GalBot-opening-7272-compare.mp4 in the session workspace. Rechecked the published leaderboard and the agenda at 05:54 SGT. Rank 50 was still 256/260 and the deadline is noon SGT. No official ECM-061 entry was visible.

All 39 CPU checks passed for commit 9e32e5e. Rerun the development and package comparisons independently. The new pad check is only permitted to request the existing measured recovery. It cannot grant credit or skip the wipe.

### 30 Dec 06:04 SGT · Independent package checks r19

HTX array 105224 runs 10 matched resets through local gRPC with at most 3 concurrent GPUs. Image sha256:0f6bd924d43fe0eded6938c7682f4694827c589b23ea2fad3784291b1e58297d, server registration 72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1. End on 13 points, 1400 repeats after the first identical action, 14500 steps or a 2600 second local test bound. Report all outcomes including stopped runs. These are local package checks, not organizer scores.

### 30 Dec 06:13 SGT · Suppress redundant retries on the last wall

Job 105267 checks the whole-sensing settings on all 20 starts in the current runtime. Ignore global depth alone as evidence of a missed normal dwell. Accept repeated finger strain at a steady tip as evidence against an optional second press. Keep pressure, image validity, withdrawal, release and post-wipe stages intact. Count confirmed first contacts, missed contacts, avoided retries, successful withdrawals and finished episodes. Initial limit 1 GPUs.

### 30 Dec 06:15 SGT · Keep the strongest independent test as reference and isolate the final-wall retry

Whole-cleaning r18 finished at 240/260 on 20 development starts with 11 perfect. Its separate local gRPC test ended at 105/130, two perfect and six with all wipe points, compared with 117/130, three perfect and ten complete wipes for r08. One r18 run stopped at 5 on a large measured wrist error. Preserve that stop. Whole-descent r19 ended at 234/260, 11 perfect. Seven improved, eight declined and five tied versus r18. Only two runs applied faster descent. Job 105224 now runs up to five matched package evaluations concurrently. Neither a lead on the development starts nor a faster attempt establishes an improvement on unseen poses.

Held pending pairs 4–9 of 105116 and 105218 after the early diagnostic runs. Whole-envelope used relief twice and both placements ended with fixture motion. Eight attempts scored 92/104 against 94 for the cleaning configuration. The slide check in 105218 detected failure on 4150 and enabled a new approach, but it did not restore the first-wall point. Start 331 in 105218_2 lost the server connection to a 120-second gRPC deadline after the last tick update at 3300. Preserve the incomplete record, including its missing result. No credit. The remaining siblings already assigned are finishing.

Local commit 728148c applies only two optional recheck criteria to the sensing settings in the current runtime. A normal, sustained dwell must show weak wrist response to justify an optional retry. Repeated finger strain at a steady tip can suppress the request. Keep all mandatory pressure, retention, withdrawal and release checks. Reconstructed 282 earlier dwells. All 115 logged positive finger support times matched reconstruction. Fourteen unnecessary requests were removed including all five old sensing stalls. The 28 requests on missed first presses remained and 14 other misses remain undetected. This is a repeated historical sample with no estimate of a new score. Hardware job 105267 checks the same 20 development starts, prior failures first. CPU jobs 105269 and 105270 stage and verify the candidate as r20 locally. No upload or official entry.

### 30 Dec 06:25 SGT · Keep the adjustment after a confirmed first-wall slide

Job 105294 retains whole-shear detection and the existing measured pressure and exit limits. After an unloaded folded slide, wait for actual settling, pivot about the wall tangent instead of the wrist axis and verify settled motion before one new approach. Preserve the unloaded orientation through that attempt. Record requests, physical response, surface credit, complete wipes and total score. At launch at most 1 GPUs.

### 30 Dec 06:29 SGT · Validate a change to the first-wall recovery while the last-wall test runs

The original free pitch after a confirmed slide on 4150 was followed by two near-wall tilts, measured bias −0.030 rad. Both presses missed. A reconstruction using nominal finger boxes shows median projected clearance of 2.62 mm for 56 credited folded presses versus 0.07 mm on 25 misses. This is diagnostic geometry, not measured pad contact. A larger early shaft roll changes the predicted gap by only 0.37 mm in the median case, including three credited presses among eleven affected starts. Do not perturb those successful first approaches.

Use the existing settling and free tangent pivot after a sensor-detected slide instead. Eighteen candidate unloaded observations passed the kinematic screen. The median projected clearance change was 0.96 mm with a 2.09 mm transient tip drift. The 18 forecasts include the extra development miss and do not predict contact or score. Retain the extra settled orientation only for the second press. The new check in 684dfb6 passes the motion, view, clearance and retained-grip tests plus all 41 CPU checks. Test 105294 started at 06:25 SGT in Zellij, separately from 105267. Its evaluator starts with challenging poses but uses one policy throughout. Earlier comparison 105218 ended at 73/91 on seven verified runs with the one missing trial preserved. The camera test used the added check three times and scored 61/78 against 68 on the same starts with whole-cleaning. Paused its remaining pending pairs to prioritize wipe coverage.

The official agenda still shows 12 noon SGT on 30 Dec. At 06:26 the published 50th place was 256/260 with 19 completions and a 136.9 s mean. Our scores are local. The new one-release reserved-results report reproduces all three prior complete comparison totals and timestamps. Keep the 20 reserved starts separate until package selection. No submission or external transfer.

### 30 Dec 06:36 SGT · Measure the unloaded wrist before returning to the final wall

Job 105312 adds the calibrated retry to the sensing profile with finger support. After an ambiguous normal press require little finger activity, measured withdrawal and a retained grip. If the free approach gave no reference, use four matched observations early in cleared alignment and require a second independent stable interval. Keep the pressure stop, withdrawal, first approach, time budget, single retry and exit checks. Separate retry requests, actual new contacts and new credits. At most 1 simultaneous GPUs at launch.

### 30 Dec 06:41 SGT · Independent package checks r20

HTX array 105346 runs 10 matched resets through local gRPC with at most 1 concurrent GPUs. Image sha256:03cf02068eb2800880f814ca93d477d896e65b0b90a884003478b202c8e5197f, server registration 72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1. End on 13 points, 1400 repeats after the first identical action, 14500 steps or a 2600 second local test bound. Report all outcomes including stopped runs. These are local package checks, not organizer scores.

### 30 Dec 06:42 SGT · Audit requests separately from actual second presses and check the r20 archive

A review of 347 completed unassisted development episodes identified 60 with the final wall as the first missing point, costing 240 points including later tasks. The first wall was next at 186. These counts span repeated poses and multiple controllers. Among 26 final-wall recheck requests after an uncredited first press, 22 returned to the old record at the alignment timeout. Only two recovered the point. Logging a request as a repeat overstated the actual actions. On 105267/1 (7458) the arm requested a return but never made a second contact. The report now distinguishes these paths.

On 38 measurable normal-dwell attempts we reconstructed the camera, finger and wrist histories. Of the 21 timed-out misses, 12 would pass the earlier free-space calibration and low-load screens. Two more, including 7458, lacked a usable initial reference. After full clearance, measure a reference at 52–64 ticks from four stable observations and require the existing steady wrist checks at least 24 ticks later with a separate sample window. The empty-hand, pressure, grip, motion and retreat limits remain. No previously credited timed-out case passed this combination. This is a retrospective screen before live vetoes and its parameters use development observations. Commit dfbea7d in 105312 applies it to the sensing profile with finger support. All 42 CPU checks passed.

The reference run on 5532 stopped at 10, while 105267/3 finished at 159.18 s with all 13 points. It had stronger first-press bending and did not use the new rule. See outputs/GalBot-5532-multicam-97.mp4. In 105294/0 (4150), the freed wrist pivot measured 0.01565 rad with 1.71 mm tip drift. A distinct new contact followed at tick 2608, still without a point. Do not promote it. Held its pending pairs from 2 onward. Matched r19 scored 106/130 with four perfect, seven complete wipes and one pre-wipe stop, below 117/130 for r08. The local r20 build and independent CPU probes completed. Trial 105346 now evaluates the unpacked release on the ten identical package starts with the simulator unchanged. No upload, public release or entry.

### 30 Dec 06:53 SGT · Test a possible cause of replacement withdrawal stalls

Of 255 archived development withdrawals, the fingers returned above .002 after first reaching below .001 in 21/28 timeouts and 17/227 other runs. This is evidence of renewed finger load, not proof of what was touched. The lateral tip error was larger at release, and the depth error was similar. Use sensor history through release +12 only to fit a regularized logistic discriminator. With each starting position left out in turn, AUC was .921 and 12 of the 16 gated predictions anticipated a second load. This covers 12 of 38 reloads, including seven timeouts. Thresholds are exploratory and were chosen on development histories. No matched or reserved package cases are in the fit. The local opening test compares with whole-origin. Act only to shorten existing wrist and fingertip requests after the normal support check and opening command. Deny after a sign reversal, lag excursion, pause or when the hand opens fully. No pressure, vertical, wheel, grip or stage changes. An additional pass replayed 31 histories through the original FK and action code, with identical trigger decisions, inactive controls unchanged and a maximum 2.501 mm horizontal change. The replay checks prediction and bounds only, with no demonstrated score gain. Keep this option off for existing packages.

### 30 Dec 08:46 SGT · Confirm r08 as the release candidate, no new GPU work, no upload

Clock 08:46 SGT, deadline 12:00 SGT. Slurm shows no running htx jobs, only held or dependency-blocked arrays, so this session adds no GPU load. Recomputed every matched package total from the raw `summary.json` files. The seeds were the same for all releases: 9421, 1647, 8856, 2145, 7976, 4815, 3491, 573, 6987 and 8974. Every run used server registration 72d2ac88. Totals were r08 117/130 (3 complete), r10 108, r07 107, r19 106 (4 complete), r20 106 (2 complete), r18 105 and r06 103. r21 has no matched package run. The report file GalBot-package-matched-r07-r20.json is a stale snapshot (r20 "running"), so the raw summaries take precedence. In r08, `raw_score` equals `score` in all 10 runs. Lid, extraction, packing, sponge and all five wipes scored on 10/10, replacement lift on 8, seating on 6 and closure on 3. Replacement and closure are the remaining losses.

Selected r08. Recomputed the SHA-256 of `out/recheck/hybrid-release/r08/private/build/policy.tar` (17,773,035,520 bytes). It is 15d29ed8a5e0dea15f7614d50e2b66e068162651a44d465e4ffe921bafbd6d4a and matches receipt.json, verification.json and readers.json, plus the archive hash in all ten r08 check.json files. The manifest is ff9018482b96…, the config 766fc13ca676…, the tag galbot-policy:local-prototype, GR00T base 373d34e2 and Cosmos 9ce19a19. The bundle entrypoint is `/opt/python/bin/python3.12 -Bu -m galbot_client` in /app with GALBOT_PREFIX=4, GALBOT_SEED=3982 and GALBOT_WIRE_DIM=20. Skopeo verified both the docker-archive and OCI formats, the rootless unpack matched the inventory, and the scans found no credential patterns or private paths. The offline CPU import probe passed. Caveat: neither a Docker engine load nor a GPU run inside the official container has been verified, and all matched scores came from the unpacked runtime over local gRPC. The 20 reserved starts have not been used. No upload or submission, because the user has paused them. The previous private upload remains r07.

### 30 Dec 08:50 SGT · Predeclare r08 for the 20 reserved starts

The user authorized one reserved-start check of r08 under existing limits. The selection was fixed before launch on the basis of the 10 matched package starts alone: r08 117/130, archive sha256:15d29ed8a5e0dea15f7614d50e2b66e068162651a44d465e4ffe921bafbd6d4a, independently re-hashed. The reserved results are a final unseen estimate only. They will not be used to tune, re-select or compare candidates, and no other release goes onto these starts. Launcher `iteration/feedback_pack_panel.py submit r08 reserved 6`. The supported concurrency maximum is 6. `available()` reports 8 free of the account cap of 10, after counting the two running htx_isaac GPUs (101397_3, 102185_1). Total use at launch is at most 8/10. The existing safety stop LIMIT=10:00 SGT with `--time=50` stays as it is, so tasks that cannot start by about 09:10 SGT will be removed by Slurm. An incomplete reserved panel will be reported as such, with missing starts shown and never counted as points. Corrected the guide's "less than 20 minutes" timezone error: the deadline is 12:00 SGT. No upload or submission.

### 30 Dec 08:49 SGT · Independent package checks r08

HTX array 105755 runs 20 reserved resets through local gRPC with at most 6 concurrent GPUs. Image sha256:15d29ed8a5e0dea15f7614d50e2b66e068162651a44d465e4ffe921bafbd6d4a, server registration 72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1. End on 13 points, 1400 repeats after the first identical action, 14500 steps or a 2600 second local test bound. Report all outcomes including stopped runs. These are local package checks, not organizer scores.

### 30 Dec 08:55 SGT · Reschedule the reserved r08 panel so all 20 can finish

At 08:49 SGT the launcher submitted array 105755 (0–19%6, `--time=50`, `--deadline` 10:00 SGT). Tasks 0–5 started at once on 6 GPUs. The 10:00 SGT cutoff was our engineering buffer, not a challenge rule. At about 13 min per run, waves 3–4 would have been dropped. Also, `feedback_image_trial.py` stops in-progress runs once `alive()` passes LIMIT. The user directed that all 20 must be able to finish, so I made these changes:
(1) Moved `LIMIT` in iteration/hybrid_launch.py from 10:00 to 11:00 SGT. That file is not part of the pinned panel snapshot or evaluator reference, and the comment in the code records why. This leaves one hour before the 12:00 SGT deadline for final review.
(2) Slurm refused to extend a user's array Deadline ("Access/permission denied"). So I cancelled only the never-started tasks 105755_[6-19] and resubmitted them as array 105762 (6–19%6). It uses the identical script, pin 3a44df34…, source 216ee14d… and resources, plus `--deadline` 11:00 SGT and `--dependency=afterany:105755`. I wrote job.id as 105762 after the running tasks had passed their start check, and recorded the history in reserved-r08/job-history.txt and the htx job ledger.
GPU use is at most 6 panel + 2 htx_isaac = 8/10 throughout, and `available()`=2 after the change. Concurrency stays at the launcher's supported width of 6. Expected finish is about 09:50 SGT. Any task that does not finish will be reported as missing with no points. No upload or submission.

### 30 Dec 08:55 SGT · User asks to submit one package now; r08 upload bundle verified offline, awaiting go-ahead

The user asked to submit a package now rather than wait for further gains. Submission has two steps. First, a private Hugging Face upload to ecm061-team/ecm2027-policy using submission/transfer.py. Second, the team lead files FormSG; the agent cannot file it. r07 is already uploaded at revision f45da296dcc8e1aa60e89df8a478a58544db176b (archive d58270cb…). Whether a FormSG entry exists for it is unknown to this session. The prepared r08 bundle passed `transfer.py check r08` offline at 08:54 SGT: 10 files, archive 15d29ed8…, which is the same archive scored 117/130 on the matched starts. Recommend r08 over r07 (107/130) and over r18, whose 240/260 development total fell to 105/130 on the package starts. Nothing uploaded yet: waiting for explicit confirmation of the exact action. The reserved r08 panel continues, and its results will not change the selection.

### 30 Dec 08:56 SGT · Upload r08 to the private HF repo at the user's direction

The user left the choice to the agent ("whichever u think is a good idea") after hearing the recommendation. Uploading r08 (archive 15d29ed8…, 117/130 matched) as a new private revision of ecm061-team/ecm2027-policy on top of r07 revision f45da296…, using the existing submission/transfer.py with --replace-revision. No visibility, membership or FormSG changes. The team lead files FormSG.

### 30 Dec 08:57 SGT · r08 upload blocked: stored HF token is read-only

The transfer.py preflight returned HTTP 403. Diagnosis: the stored token belongs to an admin of ecm061-team, but its role is "read". Read access works (repo private, head still f45da296…, r07). The write check fails. Nothing was uploaded. A write-scoped login by the user is needed before retrying. No other workaround attempted.

### 30 Dec 09:01 SGT · Credential diagnosis corrected, no upload

The 08:57 diagnosis used the default ~/.cache/huggingface login, which is read-only. The saved competition login is HF_HOME=/home/htx_joseph_wong/.cache/ecm061-upload, token "ecm061-upload" (fine-grained). It passes the repository write check against ecm061-team/ecm2027-policy (private, not gated, head f45da296… = r07). No new login is needed. Any future transfer.py run must set that HF_HOME. No upload started. The r08 payload needs fresh explicit confirmation from the user under the approval review, because submission had previously been paused.

### 30 Dec 09:03 SGT · User explicitly approved the r08 upload

The user explicitly approved uploading r08 to the private repo ecm061-team/ecm2027-policy in reply to the specific upload question. Uploader runs with HF_HOME=/home/htx_joseph_wong/.cache/ecm061-upload (the fine-grained ecm061-upload token). The default training login is left unchanged. Expected parent revision f45da296… (r07). No FormSG.

### 30 Dec 09:04 SGT · r08 upload started

`transfer.py check r08` passed offline (10 files, archive 15d29ed8…). The README's docker load/run instructions and archive hash match r08. Preflight with the ecm061-upload HF_HOME confirmed the private repo ecm061-team/ecm2027-policy is at the expected parent f45da296… (r07). Started `transfer.py upload r08 --replace-revision f45da296…`, output in submission/transfer-r08-01.log. The script re-hashes all bytes before sending and validates the remote file sizes and LFS SHA-256 afterwards. No FormSG.

### 30 Dec 09:04 SGT · r08 uploaded and verified on the private HF repo

Ran `transfer.py upload r08` with HF_HOME=/home/htx_joseph_wong/.cache/ecm061-upload, 09:03:34–09:04:17 SGT, exit 0. It created private revision 8c2f9675ca95c040f02c91ff133484bbf879ad1d on ecm061-team/ecm2027-policy (parent f45da296… = r07), recorded in submission/r08-remote.json and transfer-r08-01.log. An independent read-only check found all 10 files present. The archive is 17,773,035,520 bytes and its LFS SHA-256 matches 15d29ed8…. The uploader validated the git blob IDs of the 9 small files. The repo is private, the head is now 8c2f9675…, and the r07 revision is still reachable. No full re-download was done. Added an r08 notice with the pinned link to submission/FormSG.md for the team lead. FormSG not submitted by the agent. The default training login is unchanged. The reserved r08 panel continues.

### 30 Dec 09:48 SGT · Reserved r08 panel complete: 218/260

All 20 reserved starts finished with none missing: 105755_0–5 plus 105762_6–19, all COMPLETED. The only CANCELLED record is the never-started 105755_[6-19] that was resubmitted. Every run's check.json matches its planned seed and archive 15d29ed8…, and raw_score equals score in all 20. Total 218/260 (83.8%), with 5 full 13/13 runs (starts 2800, 5970, 9553, 8891, 8967). Per-stage counts out of 20: lid lift 20, stable lid 20, part lift 20, packed 20, sponge 19, floor wipe 19, wipe +X 18, wipe −Y 19, wipe −X 18, wipe +Y 17, replacement lift 12, seating 11, closure 5. Start 5699 reached the local step window at 4 points after never picking up the sponge. Losses are concentrated in replacement and closure. This is a local package score on unseen starts, not an organizer score. Per the predeclaration, it changes no selection: r08 stays the uploaded candidate at private revision 8c2f9675…. GPU use is back to the 2 htx_isaac GPUs. No FormSG action by the agent.

### 30 Dec · User-requested consolidation

Stopped experiment work at the user’s direction. Consolidated final scores, research decisions, failure mechanisms and release status in the existing Notion challenge project. Preserved historical notes. Prepared the repository source archive for commit and push, excluded generated outputs and credentials, checked Python syntax and secret patterns, and fixed trailing whitespace in generalist_report.py. Optional opening damping remains unproven and disabled by default.
