# Agent handoff for the ECM 2027 simulation track

## Start here

The goal is a standalone GR00T N1.7 policy controlling the mobile base, both arms and grippers from reset through chamber closure. Keep hand-authored trajectories out of policy evaluation. Only permitted observations enter the policy. Human interventions, point labels, simulator state and score flags can inform training or analysis when allowed. Never feed the scorer or the correct phase into an autonomous rollout.

Read [server setup](README.md), [experiment details](iteration/README.md) and [the latest offline results](iteration/final/test.json). Run `bash iteration/launch.sh status` first. Inspect `iteration/latest-run`, the corresponding `run.log`, `training.json`, `summary.json`, per-trial metrics and camera recordings. If a run is active, follow its progress before starting another. The experiment lock protects against duplicate launchers. Keep each result directory intact.

**Next experiment** — Run `bash iteration/launch.sh` in a GPU-capable shell after preflight. It trains eight ridge regressions plus an AdamW decoder on frozen GR00T features. It compares three policies for 75 simulated seconds each, then tests two more execution prefixes on the winner. The gate for the full episode is stable lid opening. A preview is a partial diagnostic. Only count a finished episode as a complete benchmark. Record the seed, configuration, checkpoint, model variant, prefix, completion flag, score and point breakdown. Never submit or publish recordings without explicit authorization.

## Evidence and limits

- The original policy scored **1/13** in one 45,000-step episode. An independent scripted experiment scored 5/13 and is excluded from learned results. No new closed-loop score has been established for the refit.
- Original commands changed yaw sign 74 times in the first five seconds after ignoring magnitudes up to 0.1 rad/s. All 16 demonstrations had zero such reversals. Median wrist target changes were 715 mm versus 1.55 mm. These describe commands, not measured motion. Within-chunk changes were as large as boundary changes. See [the audit](research/audit.json).
- The step-1000 run used 500 warmup steps because the inner policy budget was 10,000. The training scripts now match the two budgets. Verify the scheduler in the saved config before attributing any improvement to this change.
- The new decoder's mean wrist error was 54.7 mm versus 554.9 mm for the original sampler on 32 opening windows. Holding the current wrists scored 55.1 mm. Right-gripper accuracy rose from 47.9% to 93.6%. Check actual approach and stopping before interpreting this as successful manipulation.
- The original fine-tune used 16 episodes and 81,824 frames. Decoder training uses episodes 0–9, selection uses 12–13 and testing uses 10, 11, 14 and 15. The reserved four were seen by the original checkpoint. Use separate new episodes or simulator seeds to establish generalization. Keep the test split out of parameter selection.

## Implementation map

| Component | Location and invariant |
|---|---|
| Policy loading | [eval_galbot.py](eval_galbot.py) uses the local 1,000-step checkpoint plus NVIDIA assets. LeRobot is pinned in [requirements-train.txt](requirements-train.txt). The new embodiment is category 10. |
| Observations | [train_galbot.py](train_galbot.py) pads the head image to match the two wrist images. Preserve RGB order, camera keys, the instruction and 77 default-relative joint positions. |
| Geometry | [iteration/geometry.py](iteration/geometry.py) restores joint defaults and computes wrist frames in the robot root frame. The decoder uses chunk-start-relative position and rotation, with two matrix rows per rotation. Check encode/decode round trips after changes. |
| Actions | The simulator expects absolute left and right XYZ + XYZW poses, two gripper values (negative closes) and four recorded base channels. Keep this 20D format. The 19D interface needs a different velocity conversion and adds smoothing. |
| Inference | [iteration/policy.py](iteration/policy.py) folds the trained map into the native decoder. The pilot uses a deterministic one-step prediction from zero. The original model uses four flow steps with a native horizon of 40. Revalidate export and raw images after changing the sampler. |
| Timing | [iteration/benchmark.py](iteration/benchmark.py) maps 30 Hz targets to 50 Hz simulation ticks. A 16-action prediction can execute 4, 8 or 16 targets before observing again. Wall-clock delays do not advance this synchronous simulator. |
| Training | [iteration/expand.py](iteration/expand.py) samples whole episodes and more examples during approach and grip changes. [iteration/gradient.py](iteration/gradient.py) tunes the two decoder layers. [iteration/select_decoder.py](iteration/select_decoder.py) records offline selection. The full flow model stays frozen during decoder adaptation. |

The original data revision is `b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59` from [the challenge dataset](https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data). [GR00T N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) was cached at `373d34e2723d928870157d07dc216a19a624b5bb`. The Cosmos tokenizer assets were cached at `9ce19a195e423419c349abfc86fd07178b230561`. Regenerate features into a new directory after changing transforms, weights, instruction, decoder inputs or source episodes. Do not silently reuse stale `iteration/dense-v1` data.

## Research decisions

All **100 sources** are listed with links, priorities and per-item notes in [the CSV](research/GR00T-100.csv) and [searchable review](research/GR00T-review.html). The review covers 82 papers or reports and 18 software or model pages. Screening depth varies. Results on other robots do not establish ECM success rates. Update [research100.tsv](research100.tsv) and [the builder](research/build.py) together when changing the catalog, since priority and alias mappings currently depend on row order.

| Method | Current use or trigger for a trial |
|---|---|
| [REAL-I, Table 3](https://arxiv.org/pdf/2609.13679#page=6) | Test predicting 16 and executing 8 against 4 and 16. The original team used a different robot and action representation. |
| [Rotation 6D](https://arxiv.org/abs/1812.07035) | Implemented. The demonstrations contained 503 adjacent antipodal quaternion pairs. Compare orientation error in degrees. |
| [NVIDIA embodiment guide](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/finetune_new_embodiment.md) and [data configuration](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/data_config.md) | Use when changing the horizon or relative targets. Recompute affected statistics and check masks, camera order and state normalization. |
| [HG-DAgger](https://arxiv.org/abs/1810.02890) and [Twin-DAgger](https://arxiv.org/abs/2612.33920) | Next if the policy drifts from a recoverable approach. Capture takeover boundaries and successful correction targets. Mask failed actions and resets. Generate nearby training perturbations if feasible. |
| [ATLAS](https://arxiv.org/abs/2604.26637) and [MimicGen](https://arxiv.org/abs/2310.17596) | Annotate phase boundaries with synchronized video and joints. Check physical feasibility of synthetic demonstrations. |
| [Grounded 3D point injection](https://arxiv.org/abs/2606.27663), [MOKA](https://arxiv.org/abs/2403.03174) and [HAMSTER](https://arxiv.org/abs/2502.05485) | If the robot reaches the wrong grip point, label two finger contacts and approach orientation offline. Two image clicks leave depth ambiguous. Learn grounding autonomously. The cited GR00T point experiment used N1.6. |
| [SAM 2](https://github.com/facebookresearch/sam2) and [CoTracker](https://github.com/facebookresearch/co-tracker) | Candidate offline tools for handle masks and tracking fingertip drift. |
| [Live Imitation](https://arxiv.org/abs/2612.16126) | Consider after reliable teleoperation and batch correction. Measure refresh cost before introducing asynchronous weight updates. |
| [REPAIR](https://arxiv.org/abs/2611.02777), [PLD](https://arxiv.org/abs/2511.00091) and [RRL-AC](https://arxiv.org/abs/2612.01035) | For repeatable insertion or wiping failures, evaluate specialist teachers and distill successful corrections into GR00T. Report any residual-assisted deployment separately. |
| [DEPO](https://arxiv.org/abs/2612.15351), [RECAP](https://arxiv.org/abs/2511.14759) and [ARFM](https://arxiv.org/abs/2509.04063) | Revisit when the baseline works in-domain but fails under variation. Check whether dynamics, reward and value estimates are reliable. |
| [PICES](https://arxiv.org/abs/2610.19656), [VLA-Corrector](https://arxiv.org/abs/2607.01804) and [RTC](https://arxiv.org/abs/2506.07339) | Only after measuring late-chunk drift or latency. Fixed prefixes provide the comparison. |
| [DiffGR00T](https://arxiv.org/abs/2611.32665), [LIFT](https://arxiv.org/abs/2607.14236) and [CR-DAgger](https://arxiv.org/abs/2506.16685) | Defer. The present interface lacks SONIC whole-body control, wrist force streams and physical compliance interventions. |
| [RAPID](https://arxiv.org/abs/2611.41658) and [CL-SFT](https://arxiv.org/abs/2612.29249) | A compact student changes the deployment policy. The corrector paper evaluates driving. Treat both as research leads. |

## How to decide the next change

Start with stable opening, ideally across at least five independent resets. If approach fails, inspect early yaw, base braking and visual alignment. If the grasp fails, inspect both wrists at first contact and right-gripper timing. Measure the first failed stage, then train on that failure while retaining earlier demonstrations. Track lid lift and stable opening (2), extraction (1), packing (1), sponge pickup and five wipe surfaces (6), replacement lift and seating (2), and closure (1). Report full-run scores out of 13 separately from staged tests.

Use [the workflow tests](iteration/test_workflow.py) and the raw-frame parity check in [the experiment guide](iteration/README.md). Keep model weights, generated features, private documents, host paths, credentials, simulator assets and recordings out of commits. Do not modify the upstream competition checkout to change scoring.
