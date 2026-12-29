# GalBot participant and local comparison tools

This branch contains two separate inference paths. The [G1 client](README.md) predicts mobile-base, arm and gripper commands with a single learned policy. The **hybrid** uses a GR00T N1.7 model, learned contact and visual estimators, and explicit feedback controllers. A single score for the hybrid cannot be attributed to GR00T alone.

## What runs in the hybrid image

The [entrypoint](hybrid_main.py) connects to the endpoint supplied by the evaluator. [Session](client.py) requests a four-action chunk from [Hybrid](hybrid_backend.py) when the slot's queue is empty and sends one action per environment on each step. The client clears state and commands for a slot on either normal termination or truncation. Weights can be shared. Progress history, queues, guards and random streams are separate.

[Chain](../iteration/hybrid_chain.py) coordinates the learned opening and pickup stack, verified placement, the sponge, five wiping surfaces, replacement and closure. The controller uses the robot's observations and its own history. Developer-only programs select starting conditions, join evaluator logs and score finished episodes. Do not copy those programs or their inputs into the participant image.

## Reproducing an experiment

Start with the [project setup](../README.md) and the official [simulator checkout](https://github.com/rocochallenge/ecm2027_sim_track). The protocol was tested at commit `9759226b84e46bb157df43878368c5a8b226f6b5`. Model files, fitted profiles, all experiment output directories, data and simulator assets are local dependencies. A source checkout alone does not reconstruct a trained submission.

The cluster wrappers are versioned under [scripts/galbot](../scripts/galbot). The launchers expect local copies under the ignored `pilot` directory. From the root, inspect existing local wrappers before installing missing copies.

```bash
mkdir -p pilot
for file in scripts/galbot/*.sh
do
  if test ! -e "pilot/${file##*/}"
  then
    install -m 0755 "$file" pilot/
  fi
done
```

The Slurm launchers use the shared account budget including other experiments. They have time windows, source pins and stop flags for the original campaign. Review the scheduler, data and time settings for a different cluster. The output of a launch includes a plan, its independent source snapshot, the source digest and a job ID. Keep those together. [feedback_paired.py](../iteration/feedback_paired.py) checks the first episode's events and participant flags against the plan. [feedback_residual_report.py](../iteration/feedback_residual_report.py) reports paired pilots and distinguishes assigned cases from actual interventions. The two programs require their original result directories.

| Trial | Selection and use |
|---|---|
| `whole-system` | A fixed coordinated configuration on 20 known development starts |
| `demo-down` | Matched test of an early downward adjustment fitted on demonstrations |
| `finger-sense` | Matched finger and jaw feedback comparison |
| `wrist-load` | Once the first attempt has withdrawn, use shaft deflection and depth to decide if one more attempt is warranted |
| `recheck-pairs` | Grouped comparison of late floor load, a wall slip retry and a stalled release response |
| `rl-wall-a` and `rl-wall-b` | Randomized training collection for one bounded lateral choice |
| `rl-wall-eval` | Separate paired assessment of frozen decisions, conditional on training |
| `whole-sensing` | Fixed integrated candidate, requiring a separate evaluation |

Each paired trial starts its two independent simulator processes at the same nominal reset. Small earlier trajectory differences can affect later contact. Report actual interventions, full-task totals and completions for both arms. The 20-start development comparison was 170/260 in 101426 and 205/260 in 101674, with six full completions in 101674. These are local diagnostics on reused starts. There was no RL component in 101674. A separate untouched panel is reserved for the final candidate.

## Verification and packaging

Run CPU client tests with the training environment active and the checkout, policy dependencies and official protobuf modules on the Python path.

```bash
PYTHONPATH="$PWD:$PWD/ecm2027_sim_track:$PWD/out/recheck/g1/client-deps" \
  python -B -m unittest discover -s galbot_client -t . -v
```

Native GR00T tests require the matching NVIDIA environment and local fixtures. Some post-run regression tests require recorded observations. A skipped test provides no evidence for that path.

[hybrid_export.py](hybrid_export.py) reads a uniform participant plan, checks its frozen source inventory and extracts reachable Python code. The inputs `GALBOT_HYBRID_COLLECTION` and `GALBOT_HYBRID_DIGEST` identify an earlier evaluated run and its reviewed source digest. A mixed pilot cannot be exported as a single policy. [hybrid_release.py](hybrid_release.py) resolves the runtime artifacts. [hybrid_package.py](hybrid_package.py) builds the image on a CPU allocation using the existing pinned base, interpreter, runtime packages and selected weights. [The prototype guide](PACKAGING.md) describes the underlying image tools. Keep the receipt, inventory, local source hashes and evaluator recordings private.

Check archive formats and hashes, perform an offline startup probe and run the unpacked participant through [the local service](../iteration/feedback_image_trial.py). The unpacked GPU test exercises the loader, imports, inference and gRPC. Docker runtime isolation and the evaluator's actual scheduling still require separate checks. Include the CPU, GPU and GPU-memory requirements, third-party notices and dataset acknowledgement with any authorized image delivery.
