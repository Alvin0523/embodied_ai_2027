# ECM-061 simulation handoff

Updated 30 December 2026. This is an operational guide for improving the autonomous score. Read `log.md` for the dated decisions and `iteration/README.md` for setup. The live report is `outputs/GalBot-focus.md` in the Codex workspace, linked below.

## Objective and deadline

The simulator awards 13 sequential points per episode. A 20 episode local total has a maximum of 260. The official leaderboard is based on the organizer's evaluation, so local development and package totals do not establish a rank. The published rank 50 was 256/260 when last checked. The announced submission deadline is **30 December, noon Singapore time**. Preserve enough time to inspect and submit a verified package. The user asked to keep improving and has paused submission for now. Do not upload or submit without checking that instruction again.

## What is running and what scored

| Evidence set | Variant | Observed score | Interpretation |
|---|---|---:|---|
| 20 development starts | r18, combined pickup and wipe | 240/260, 11 full runs | Best completed development total recorded in the focus report |
| 20 development starts | r10 | 235/260, 11 full runs | Earlier reference |
| 10 separate package starts | r08, sensing | 117/130, 3 full runs, all five wipes on all 10 | Strongest completed package comparison recorded |
| 10 separate package starts | r18 | 105/130, 2 full runs | Development gain failed to transfer |
| 10 separate package starts | r19 | 106/130, 4 full runs | More full runs, lower total than r08 |
| 10 separate package starts | r20 | 106/130, 2 full runs | Completed after the earlier focus report. Still lower than r08 |
| 20 development starts | r20, final-wall restraint | 215/260, 5 full runs | Regression against r08 and r18 |
| 20 development starts | r21, calibrated return | 216/260, 7 full runs | Regression against r08 and r18. No matched package run found |

The r20 development and matched package runs have completed. The r21 development run has completed. The opening correction passed replay tests but has no autonomous score. Package tests call the unpacked runtime through gRPC. A launch inside the official container runtime remains unverified. `out/recheck/hybrid-release/r07` is the prior uploaded package. Later releases are local candidates. Do not silently change the official package.

## Architecture and evidence

GR00T supplies learned visual features and trained skill models predict motions for the base, arms and grippers. A controller uses permitted camera, wrist, joint and gripper observations for stage checks, bounded corrections and recovery. Do not read simulator state, scorer flags, episode seed, demo trajectory, or an answer key during autonomous control. The current runtime contains hand-written safety and recovery rules, so describe it honestly as a hybrid policy.

The robust sequence is base alignment, lid opening, old-part pickup and placement, sponge pickup, five wipe surfaces, replacement pickup and seating, then lid closure. A point can be earned before the next camera check succeeds. Distinguish a scored physical event from controller permission or a requested retry. A retry is physical only when a second contact occurs.

What has helped locally includes spatial grounding, absolute wrist targets for opening, movement history, and sponge centering. Phase prompts alone, ACT smoothing and the tested loss sampling gave no convincing gain. The recent r18 development gain was driven by better sponge pickup, withdrawal time and moving-tip checks. Its package regression is the reason to select on independent starts.

## Main failures and next experiments

1. **Final wipe wall.** On r18 development runs, three first misses at the last wall cost 12 downstream points. Check whether a repeat is actually reached before tuning the detector. r20 uses finger load and wrist bend to guard a repeat. r21 measures the unloaded return pose in separate stationary windows. Compare complete pairs on the same starts and reject regressions.
2. **Replacement and closure.** One r18 run lost replacement lift and five lost only lid closure. Among 255 archived development withdrawals, 21 of 28 timeouts showed a second finger load after the fingers first opened. A regularized predictor from permitted observations had 0.921 area under the curve when withholding each starting position. It caught 12 of 16 gated predictions, including seven timeout cases. A proposed controller can shorten horizontal wrist demand by at most 2.5 mm per update, three updates maximum. Replays checked bounds and trigger decisions. **No score improvement has been shown for it yet.** Run an isolated full development comparison before packaging it.
3. **Starting position.** Base alignment changes traded gains for losses across 20 matched starts. Do not promote a single good video. Test the same starts, count timeouts, and check lid, pickup, wipe, replacement and closure separately.

## Prior agent findings to retain

The independent architecture and review work is in `outputs/GalBot-architecture.md`, `outputs/GalBot-decisions.md`, `outputs/GalBot-methods.md`, `outputs/GalBot-final-plan.md`, and `outputs/GalBot-panel-hourly.md` in the Codex workspace. Their dates matter because later results supersede earlier snapshots.

The three GR00T 20,000-step fine-tunes finished, but short matched previews reached a best simulator score of only 3/13. The phase-based hybrid achieved complete 13/13 runs, and is the current score frontier. Do not substitute a GR00T-only checkpoint based on training loss. A local future-image model, inspired by JEPA, retained 4/7 assisted grasps versus 3/7 with direct three-view prediction. That is small assisted evidence, not an autonomous improvement. The SuperSONIC-style hand predictor was also a local adaptation, not a reproduction of the published system. No official INTACT weights, full SERF map, or complete dense-reset method is in the runtime. DAgger and HG-DAgger need expert corrective labels that have not been collected. A restored mid-carry state moved an object 24.38 mm, so mid-task resets cannot be treated as clean counterfactuals. See those reports before reviving any of these approaches.

The base-alignment agent tested four variants on matched starts. The full and heading-only alignment each gained some lids and lost others. The repeat dropped stable lids from 8 to 4 on its matched set. A single v3 case gained one lid but did not lift the part. This does not justify switching the release. The separate generalist preview panel reported 192 saved starts, 80 stable lids, 18 packed parts, 5 sponge pickups and 4 runs with any wipe, with a maximum of 8/13. Its short horizon differs from the complete 13-point trials above.

**Current decision.** r08 is the strongest independently checked local candidate at 117/130. r18's 240/260 development result did not transfer. r20's completed 106/130 confirms that its last-wall adjustment is a regression. r21's 216/260 development result does not justify a package comparison given the remaining time. Preserve r08 as the release candidate. The previous private upload is r07, so a new submission would require a deliberate release and upload step.

Use one change per candidate and two levels of evidence. First run the development starts and inspect failed phases and videos. Then package promising candidates and run the same 10 independent starts as r08. Select the highest verified package score, including all assigned timeouts. Keep the 20 reserved starts for one final predeclared release. Do not tune after seeing reserved outcomes. A score or video from one start is diagnostic only. Time check (corrected): the deadline is **12:00 noon Singapore time (SGT) on 30 December**. The cluster clock runs on UTC, so convert with `TZ=Asia/Singapore date`. At 08:47 SGT, about 3 h 13 min remained. An earlier version of this guide wrongly implied that less than 20 minutes remained, which was a timezone mistake. The launcher safety stop `LIMIT` in `iteration/hybrid_launch.py` is an engineering buffer, not a challenge rule. It is now **11:00 SGT** (moved from 10:00 SGT for the reserved r08 panel). New submissions need 51 minutes of headroom. Tasks use `--time=50` with that `--deadline`, so no GPU task can start after roughly 10:10 SGT. Within 20 minutes of the noon deadline, prioritize the r08 handoff over any experiment.

## Commands and locations

Run from `~/work/cook/embodied_ai_2027`. Activate `source iteration/env.sh`. Check `squeue --me` and `sacct` before scheduling. The account-wide cap is **10 GPUs including other projects**, and all Slurm jobs should be named `htx`. Keep experiments under `zellij` and verify the job ID, frozen plan and output. Never let a failed launch masquerade as a running experiment.

The development launch is `python iteration/hybrid_launch.py whole-NAME whole-NAME N 46`, where `N` is the number of concurrent two-start GPU workers. Inspect `iteration/hybrid_launch.py` and the exact plan before using it. The release comparison code is `iteration/feedback_pack_panel.py`. Its matched and reserved starts have different purposes. Current reports are in the Codex workspace at `outputs/GalBot-focus.md`, `outputs/GalBot-live-status.md` and `outputs/GalBot-package-matched-r07-r20.md`. The decision history is `log.md`. The previous package is `out/recheck/hybrid-release/r07`. The local r20 and r21 releases are under the same parent.

## Immediate handoff

Check the clock and deadline first. Inspect current `squeue`, `sacct`, Zellij, r08 packaging, and the latest report. Select r08 based on 117/130 over 10 matched package starts unless a stronger *complete* independent test appears. Verify its archive, checksum and container instructions. Record the exact selected release, hash, completed scores and known runtime caveat. Do not claim 260/260 or top 50 without official evidence. Keep a brief hourly status with a video when one is available. The user said to pause submission, so ask only if a concrete, ready package can be offered before the deadline.

## Exact report paths

The current experiment reports are in `/home/htx_joseph_wong/Documents/Codex/2026-12-24/ok-u-read-the-dikai-ssh/outputs/`. Read `GalBot-focus.md`, `GalBot-architecture.md`, `GalBot-decisions.md`, `GalBot-methods.md`, `GalBot-final-plan.md`, `GalBot-panel-hourly.md`, and `GalBot-package-matched-r07-r20.json` there. The output directory is outside this Git checkout. Avoid a filesystem-wide search. The current Git checkout is `/tier1/htx_joseph_wong/cook/embodied_ai_2027`.

## Final consolidation

Experiments stopped at the user’s direction on 30 December. The final r08 reserved panel completed all 20 episodes with 218/260 points (83.85%) and five full runs. This is a separate set from the development r08 total of 218/260, which had eight full runs. All final seed and archive checks passed. Replacement lift was credited on 12/20, seating on 11/20, and closure on 5/20. Do not tune on these reserved outcomes.

r08 was uploaded and verified at https://huggingface.co/ecm061-team/ecm2027-policy/tree/8c2f9675ca95c040f02c91ff133484bbf879ad1d. The FormSG receipt and organizer acceptance remain unconfirmed here. No GalBot training or evaluation is left running by this consolidation.

The structured project record is https://app.notion.com/p/40274ba041de80d183b8e8622ba6c384. It contains results, failure analysis, architecture, research decisions and the runbook. The earlier Notion planning notes are archived on that page.

The opening-load correction is experimental, disabled by default and absent from the selected r08 archive. Replay and guard checks passed, but no full autonomous evaluation established a score gain. Historical scripts under iteration/ are preserved without moving them because imports and frozen manifests use those paths. Their presence is not evidence that every method worked.
