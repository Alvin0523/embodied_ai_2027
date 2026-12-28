# GR00T whole-task experiments for GalBot

This is a source snapshot of ongoing research. The policy still misses handle contact. The best completed unassisted episode in the project log earned 1 of 13 points. Several shorter previews reached a stable opening. There is no verified full-task solution in this snapshot.

## What runs on the robot

One GR00T N1.7 policy takes the full instruction, three camera views, robot measurements and prior accepted action. It predicts both wrists, both grippers and four wheel commands together. The policy gets neither the scorer nor the current task phase. The checkpoint and its observation encoder stay fixed throughout an episode.

The experiment uses a frozen vision-language feature cache for training. The optimizer updates the learned observation features and native action projections. The plan can also select the final transformer block and positional embeddings. Serving builds visual features online. Auxiliary labels such as future wrist poses, contact and movement style belong to training and diagnostics.

| Question | Entry points | Comparison |
|---|---|---|
| Do training coordinates round-trip? | [Action encoding](generalist_codec.py), [pose history](generalist_odopublic_codec.py), [tests](test_generalist_core.py) | Check XYZW rotations, all wheel channels, both tools and command timing. |
| Can the policy absorb a displaced start? | [Public sensors](generalist_public.py), [training](night_generalist_public_fit.py), [two-scene evaluation](night_generalist_pair17.py) | Compare the two-tool estimate of mobile-base pose against a masked input with the same network. |
| Does averaging different demonstrations cause a miss? | [Route model](generalist_route.py), [labels and loss](generalist_route_train.py), [training](night_generalist_route_fit.py) | Compare expert movement families, unsupervised clusters and one shared family. The model uses a single training-set prior at inference. |
| Does shift augmentation help? | [Pair construction](generalist_warpstudy_build.py), [plan](generalist_alignment_plan.py), [continuation](night_generalist_alignment_fit.py) | Compare matched original and shifted free-motion examples, with the same rehearsal samples from the full task. |
| Does the model retain a grasp after an expert start? | [Separate diagnostic](night_generalist_handoff.py), [sensor checks](generalist_demo_late_handoff_isaac.py) | Use isolated restored states and record all actions. Keep these results separate from unassisted rollouts. |

## Data and timing

The pilot checkpoint used 16 episodes. The whole-task feature manifest contains 802 training and 49 development episodes with unique action hashes. For the measured-pose study these yield 366,173 training windows. Development comparisons use 11,495 selected windows. Repeated use for model selection makes these development results unsuitable as a final test.

Each command is associated with one simulator tick at 50 Hz. Match demonstration video frames by their ordinal even when the media header says 30 fps. At observation t the prior command comes from t−1. The reset prior is zero. Read joint and tool history at lags 4, 12, 32 and 64. The model predicts a 16-tick chunk, and the paired experiments execute its first four ticks before getting new images.

## Running the checks

Follow the [project setup](../README.md) to install dependencies and generate the local kinematics with [the exporter](export_kinematics.py). Then run these commands from the repository root.

```bash
source iteration/env.sh
.train-env/bin/python -B iteration/test_generalist_core.py -v
```

The three synthetic tests need the local kinematics. They use CPU tensors and require no weights, simulator process or demonstration. The older workflow test also needs the pilot refit files and a matching checkpoint.

## Reproducing the experiments

The public dataset is [ecm2027_sim_data](https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data). See the [simulator](https://github.com/rocochallenge/ecm2027_sim_track/tree/9759226b84e46bb157df43878368c5a8b226f6b5) and [GR00T weights](https://huggingface.co/nvidia/GR00T-N1.7-3B) for the upstream requirements. Download assets through their original projects.

The scripts preserve the research run layout. A fresh clone alone cannot recreate the full run. In particular, the job planners expect the following local inputs.

- The pilot checkpoint selected by `ECM_CHECKPOINT` or `pilot/latest-checkpoint` and the corresponding dataset metadata.
- The local split file `out/anchor-check/manifest.csv`, matched source recordings, validated views and joint features. The manifest is checked in [generalist_data.py](generalist_data.py).
- Aligned observation caches, their statistics and a checksum-pinned measured-pose training plan under `out/recheck`. The [sensor plan](generalist_public_plan.py) and [route plan](generalist_route_plan.py) extend that plan. The latter also requires movement labels constructed only from training episodes.
- Experiment-specific Slurm resources and deadlines. [The dispatcher](night_start.py) retains the original run limit and fails closed after it expires. The [worker template](../scripts/galbot_worker.sh) belongs at `pilot/night.sh` for that scheduler. Review the site configuration and regenerate plans for a new run. The dispatch guard checks the plan and worker before starting.

Review [the experiment record](GENERALIST_RESULTS.md) for evidence and known failures. Generated files, recordings, complete runtime logs, site paths, the simulator checkout and all weights stay local. For a local report set `ECM_REPORT_WORKSPACE` to a directory you control. Only the explicit `--save` option writes a report and a copy of the local log.
