# GalBot hybrid development plan

Updated 29 December, Singapore time. See log.md for the sequence of changes, job IDs, evidence and failures.

**Decision.** Advance the hybrid from reset. Continue the supervised GR00T N1.7 comparison in parallel. The hybrid uses learned motion models, geometric feedback, written checks and bounded recovery. A staged demonstration player is excluded. Report standalone GR00T, hybrid from reset, assisted continuation and recorded-data analysis separately.

## What transfers from BEHAVIOR

The [2026 winning report, sections 4–6](https://arxiv.org/html/2612.35965v1) selects a policy or program for a task instance from evidence about its requirements, prior results and failure cases. A program can then coordinate its own tools. The authors refined candidates across ten training instances per task and used successful runs for policy training. In their experiment, adding a second general training epoch had limited effect. A single chamber task needs no language-model router between arm updates. Use short, reviewed skill descriptions and continuous sensor checks. Treat timeout and failed grasp as errors with causes. Verify edited controllers away from the examples that inspired them.

The [2026 runner-up](https://arxiv.org/html/2611.13818v1) couples a large model to visual history and progress information, with gripper rules. Preserve state over long intervals, especially which surfaces have been attempted and whether the sponge remains loaded. The [2025 winner](https://arxiv.org/html/2512.06951v1) observed a 2.2× Q-score in a 39-episode comparison across 13 tasks. Its reopening intervention was conditioned on grasp history. Our adaptation requires empty jaws and corroborating wrist observations before one retry. A previously secure grip vetoes that retry. The paper's figure supplies no local effect estimate.

[Mobile ALOHA](https://arxiv.org/html/2401.02117v1) motivates joint arm and base action prediction. [Mobi-π](https://arxiv.org/html/2505.23692v2) motivates viewpoint alignment. Our system has no reconstructed Gaussian scene or Nav2 map. Public wrist poses and joint kinematics locate the base, while cameras localize moving objects. Demonstrations brake before contact and then move again, so locking the base globally can lose reach. [Walden's deployment study](https://www.waldenrobotics.com/news/lbm-2-0-accelerating-learning-in-deployment) uses actual human interventions. Our feedback corrections lack such labels. Keep successful autonomous corrections distinct from DAgger and report their origin.

## Skill decisions and failure checks

| Skill and score | Controller | Evidence required before moving on | Response to uncertainty |
|---|---|---|---|
| Approach and open, 2 | Spatial models over GR00T features, camera landmarks, wrists and base history | Settled visual lid plus an opening transition | Keep the right gripper open. Test TRAIN fingertip-height corrections while approaching. Never infer opening from elapsed time. |
| Lift original part, 1 | Learned wrist target, visual recentering and grip check | Measured retained load and lift after a close on the inner part | Exclude a hook or accidental lift before the grasp from verified success. |
| Pack, 1 | Learned carry and release with tray-rim feedback | Opening jaw, hand withdrawal, stable visible handle inside registered tray | Check two tray references and temporal continuity. No blind second release. Re-evaluate every false permit and veto. |
| Pick sponge, 1 | Learned approach and wrist feedback with head-view localization | A fresh load retained after raising the hand | Reopen once only after corroborated empty closure. Verify physical opening before re-aiming. Halt on loss after transfer. |
| Wipe floor and four walls, 5 | Learned W12 transport, measured contact and stroke feedback, optional reorientation | Fresh grip, contact proxy, measured stroke and unloaded clearance on each surface | Compare direct contact, one guarded reorientation, and prealignment. Keep a surface history. An attempt is distinct from official coverage. |
| Clear sponge, lift and seat fresh part, 2 | Downstream integration in development | Clear chamber, measured release, distinct replacement, retained lift, visible seating after release | Never route a replacement from an unverified wipe. Isolate late-stage checks from reset claims. |
| Close lid, 1 | Downstream integration in development | Verified seating, hand clearance, lid closure | Stop on occlusion or failed seating. Require the official final event. |

Only public cameras, joint positions, gripper and end-effector observations, and current-episode command history may inform the controller. Keep scene identifiers, event records, score flags, evaluator time and simulator state outside the action loop. The simulation harness chooses development starts. It checks each accepted action after termination. Scoring and visual review are independent.

## How we decide what to keep

1. Reserve six GPUs for the three two-GPU GR00T training runs. Use up to four for independent simulation and checkpoint tests, including at least one from-reset run whenever resources permit. Count pending reservations toward the user-approved limit of ten. Keep manual Slurm submissions finite, source pinned and visible in the existing Codex Zellij session.
2. Run quick comparisons on common development starts, then broaden. Identical start seeds can produce different RGB images and early trajectories. Compare eligibility, intervention, first divergence and downstream success separately. A change that never activated gets no credit for an upstream improvement.
3. Record both official events and command order. A valid chain needs stable opening before the original grasp, a measured carry, release before packing, pack before sponge permission and a supported grip during wiping. Penalize unsupported transitions. Include every attempt, failure, timeout and invalid run with its reason. Report the best preview, repeated success counts, and complete 45,000-step or simulator-terminated episodes separately.
4. For isolated wiping, use the hybrid's own accepted controls to reach a prior handoff in a separate training harness. Reject lost-load or mismatched starts. The continuation gets new public observations. Never mix these assisted results with autonomous reset trials.
5. Compare saved GR00T policies on the same 49 development demonstrations and separate reset scenes. Track right-hand position and rotation, base motion and gripper transitions, then verify actual contacts. Keep 802 training demonstrations in the training split. A clean training run retains the three cameras, 77 public joints and all base, wrist and jaw commands. Test 6D rotation and opening reweighting alongside the native representation.
6. Train on corrected runs only after checking every transition and provenance. Reserve evaluation-only episodes and untouched trials for independent checks. Freeze the winning version before using the sealed panel. Do not submit or publish recordings.

## Starting evidence

Hybrid development run 97059/0 scored five points in a 3,100-tick preview. The lid settled at 13.66 s, the original part lifted at 20.42 s and packed at 27.04 s, the camera allowed the sponge at 28 s, and sponge pickup scored at 34.84 s. The hand remained loaded through 62 s with no wipe point. The other three previews in that mixed batch scored 0, 4 and 3. Standalone GR00T has a separate 1/13 completed reference. Record later revisions in log.md.
