# GalBot chamber to packing box

The simulator awards packing for the old part staying in the box on the side table. A brief rise by 1 cm can be a tip. It does not establish a secure grasp or placement. The old left handle observation describes opening technique, not a required contact in the packing rule.

## Procedure

- The opening model uses both arms. The right gripper is commanded open. The lid camera check requires 36 sustained image matches and ten low-motion updates before admitting pickup. It can withdraw that permission.
- The wrist policy reaches for the part. The earlier implementation held the last pose and stopped the wheels when the chamber moved out of view. The learned pickup windows ended 132 control steps after the reference close.
- The new policy checks for a sustained close, measured gripper response and measured wrist rise after admission. These are hand-written transition rules. The sensor test estimates a held part and can be wrong. No score, scene ID, demo action, elapsed phase or object pose selects a motion during a trial.
- The packing model receives three small grayscale frames, frozen GR00T visual features, wrist state, the previous command and base movement estimated from commands since closure. It predicts both arms, grip and base motion. The first two consecutive release votes allow opening and the trial holds to assess placement. No new right grasp is possible after handoff.
- The first sustained close and subsequent release in each demo provide weak labels. Not every such interval represents successful placement. Unusually long and short holds receive less training weight. There are 30,806 training windows from 802 episodes and 1,829 validation windows from 49 other episodes. The reserved test demonstrations are excluded.
- Each method averages two training seeds. Models 0 and 2 predict absolute wrist targets. Models 1 and 3 predict changes from the previous command. Models 2 and 3 receive auxiliary supervision on future base and wrist motion. Predictions cover 16 control steps and the simulator executes four at a time.
- C00 checks the revised lid admission only. C01 compares models 1 and 3 at four starts. C02 includes separate opening and pickup controllers on the default start. C03 tests new starts. C04 compares wrist models with a more selective gripper angle and earlier measured lift threshold. C04 trial 0 authorized pickup before the stable event without closing the gripper, so the monitor paused the original plan. C05 repeats the paired starts with an additional 36-view mean match requirement above 0.76. C06 checks eight other starts if C05 passes the early admission check. Ordering of ties favors model 3. A tie without successful transfers gives no evidence for choosing either placement model.

## Monitoring

Zellij session `ecm-reports` runs the study. The original queue, revised queue and dashboard logs are in `out/carry/logs`. The monitor submits at most eight one-GPU tasks when capacity is available, checks each batch for premature pickup, retries a missing result once and ends at C06 or the project stop or deadline. The previous stopped opening study is separate.

Use `squeue -u "$USER"` and inspect `out/carry/logs/recovery.log`, `out/carry/logs/follow.log`, `out/carry/logs/report.log` and the workspace file `outputs/GalBot-packing.html`. Each trial preserves its measurements and video under `out/approach-study/confirm/guardedC*/`. An offline reporter renders candidates. Review the right wrist and the chamber camera before calling an outcome successful. These are partial task tests, not competition submissions.

The original 16-demo workflow uses `out/groot-trials-2mnXmV/refit`. Its historical CUDA raw frame comparison passed. The auxiliary CPU run against those CUDA features exceeded the original 0.005 tolerance. The current GPU rollout checks use `joint_eval.Joint.check` with current raw frames and cached features. A separate post-run diagnostic in C04 compares the actual packing network on raw validation images and cached features after the simulator has stopped.


## Evidence through C04

The first 32 staged runs with a placement model included 14 stable openings. Three runs registered a 1 cm lift. None satisfied the handoff conditions and none achieved stable placement. The original admission rule produced one early signal in these 32 trials. The right hand did not close on that trial. None of these counts establishes a ranking of placement policies.

Only four of the 802 training episodes had any left-close command in sampled opening windows, and none of the 49 validation episodes did. On all three earlier camera-confirmed pickups the left hand stayed open through the stable lid event. The important distinction is where the fingers support the lid. A command log cannot establish physical contact.

After the C04 simulations, comparing 24 raw validation observations against their cached equivalents gave a maximum right-wrist difference below 0.015 mm. This checks that the deployed network reproduces its cached predictions. It does not measure accuracy against the demonstrator. The paired model averages on held-out frames had mean right-wrist error of 23.4 mm and 23.68 mm. The older 16-demo decoder passed the three CUDA checks when run again on the original GPU configuration.

[Opening comparison](GalBot-left-handle.mp4) · [Placement demonstration and the old hold](GalBot-pack-vs-hold.mp4) · [Live report](GalBot-packing.html) · [Command audit](GalBot-handle-check.json) · [Revised lid check](GalBot-lid-recheck.json) · [Placement validation](GalBot-packing-validation.json) · [Raw input checks](GalBot-pack-gpu-checks.json)
