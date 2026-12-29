# Galbot generalist client

`run` opens the evaluator's `ECM27_EVAL_ENDPOINT` and uses one GR00T policy for all environments. Inference consumes three public RGB views, the 77 default-relative joint positions and the one TRAIN instruction. The learned network supplies every arm, gripper and mobile base target. The transport contains no motion controller, demonstration reader or task progression logic.

## Wiring

```python
from galbot_client import run
from galbot_client.g1 import G1

policy = G1("checkpoint", device="cuda:0", seed=2027)
run(policy, prefix=4, wire_dim=20)
```

Use the complete saved training checkpoint. The processor metadata, normalization statistics, embodiment index, strict masks and model weights belong together. `G1` uses the native NVIDIA `Gr00tPolicy` loader and `get_action` from Isaac-GR00T commit `83485ee431d67abd90f3d7032e917df368bef05f`. Calling the lower-level `processor.process_observation` directly would stack the raw 480×640 and 224×224 views too early. The native policy transforms each view separately before batching. The G1 training checkpoint must have letterboxing enabled.

Keep the local Cosmos assets available as `nvidia/Cosmos-Reason2-2B` relative to the working directory. The pinned Transformers tokenizer can attempt a model metadata lookup for a repository name even when cache files exist. A local directory with that name avoids the lookup. Set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `NO_ALBUMENTATIONS_UPDATE=1` and `TOKENIZERS_PARALLELISM=false` before startup. Include `grpcio`, `protobuf`, NumPy and NVIDIA inference dependencies, plus the four official files listed in the [policy Docker example](https://github.com/rocochallenge/ecm2027_sim_track/blob/main/examples/policy_docker/Dockerfile). The simulator is unnecessary for the policy process.

`steps=None` uses the saved number of flow integration steps. Passing a positive `steps` overrides that count for a benchmark. `prefix` controls how many 50 Hz commands execute from each 16-command prediction. These two controls are independent. The default seeded batched sampler follows NVIDIA's standard draw sequence. Reproducing it requires the same call order and batch sizes. Optional `slot_rng=True` replaces only the pinned initial Gaussian draw with one generator per slot, seeded by the benchmark seed plus stable slot index. A reset restarts only that slot's stream. This option checks for exactly one recognized draw at runtime and should be retested after any NVIDIA revision.

## Client contract

A compatible backend exposes `predict(obs, states)` and returns a finite float32 array `[B,H,20]` with `H >= prefix`. `B` includes only slots whose action queues are empty. Each dictionary in `states` starts empty and remains specific to its episode. Slot identity is stable through compaction of the due batch. Each `obs` entry is an array with a leading batch dimension and the official field shape. The default keys match the [participant interface](https://github.com/rocochallenge/ecm2027_sim_track#observation-fields) exactly. G1 only maps the fields used in training.

The [official protocol](https://github.com/rocochallenge/ecm2027_sim_track/blob/main/robofinals/distributed/policy_v1.proto) allows homogeneous 19D or 20D batches. Both produce linear and angular base velocities through the [official action term](https://github.com/rocochallenge/ecm2027_sim_track/blob/main/robofinals/core/mdp/actions/galbot_base_velocity_action.py). The direct 20D path preserves decoded wheels. The evaluator projects their three velocity components and bypasses smoothing. The optional 19D path computes the inverse of native smoothing from the last confirmed processed velocity. A projected request outside ±10 raises before submission. It cannot reproduce such a transition exactly in one native tick. No value is silently clipped.

`obs["actions"]` always contains the actual 19D server echo before native smoothing. Backends trained with feedback from the legacy format can opt into `run(..., include_processed=True)` and read `obs["processed_actions"]`, which copies the reported arms and grippers and replaces the last three channels with the reconstructed processed velocity. Both are zero on reset. Native 19D mode requires a fresh connection at reset because one raw echo cannot recover prior smoothing history.

An accepted `Step` consumes one queued command per slot. A termination or truncation clears that slot's queue, history and velocity before using its replacement observation. A wall-time rejection causes `GetObservation` and preserves unfinished peer queues and histories without advancing. The [official client](https://github.com/rocochallenge/ecm2027_sim_track/blob/main/robofinals/distributed/grpc_policy.py) retries only the known pre-execution busy rejection on `Step`. A lost reply can follow actual execution. Ambiguous failures propagate without resending, as the protocol has no request IDs. Invalid outputs, zero quaternions and schema violations also stop the request. The adapter does not substitute a hand-authored action.

## Checks

From the project root, the CPU-only transport checks use the simulator checkout's test helper and a loopback endpoint.

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/ecm2027_sim_track"
.train-env/bin/python -Bu -m unittest -v galbot_client.test_client
```

To include the saved smoke processor and real N1.7 solver, start at the project root with the preceding CPU environment. The tests use small synthetic networks in place of learned dense layers. They load TRAIN camera frames and joints when `G1_DATASET` is set.

```bash
P="$PWD"
R="$P/out/recheck/g1"
export PYTHONPATH="$P:$P/ecm2027_sim_track:$R/client-deps"
export LD_LIBRARY_PATH="$R/codec/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
export HF_HOME="$P/.cache/hf" HF_HUB_CACHE="$P/.cache/hub"
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export G1_TEST_CHECKPOINT="$R/runs/smoke1/model/smoke1/checkpoint-2"
export G1_DATASET="$P/out/recheck/g1-data/train-v2"
cd "$R/runs/smoke1"
"$R/Isaac-GR00T/.venv/bin/python" -Bu -m unittest -v galbot_client.test_client galbot_client.test_g1
```

For a separate allocated-device check, run `python -Bu -m galbot_client.exercise /absolute/checkpoint --device cuda:0 --seed 2027 --steps 4 --dataset /absolute/train-v2` in the NVIDIA environment with the device visible. The command loads actual weights, repeats one fixed input in batches of 1, 2 and 4, and injects staggered resets through the adapter. It reports times and memory as JSON. It never contacts a simulator. A successful exercise establishes interface behavior only. Evaluate manipulation in separate live episodes.
