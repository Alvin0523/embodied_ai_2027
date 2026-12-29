# Local Galbot policy image

This directory contains tools for a private packaging prototype. They write to a fresh local directory and never call a Docker daemon or registry. The archive includes the selected model. Keep the evaluation references, inventory, build log, unpacked directory and verification tools separate from the archive.

## Evaluator contract

The [official participant interface](https://github.com/rocochallenge/ecm2027_sim_track/blob/9759226b84e46bb157df43878368c5a8b226f6b5/README.md#participant-policy-interface) specifies Linux on AMD64. The evaluator provides the network and `ECM27_EVAL_ENDPOINT` as `host:port`. It launches the default command with no arguments. The [official FAQ](https://docs.google.com/document/d/1BhqCn5QO8kWDkaibk2TsQPP3jNJ4uTyVRjx2UktMkZA) names Ubuntu and an RTX 5090 or equivalent for evaluation. The public interface asks for CPU, GPU and GPU memory requirements with the image. Neither document gives a numerical archive size or host RAM limit. Check the actual submission form separately before release.

The image starts `/opt/python/bin/python3.12 -Bu -m galbot_client` in `/app` as uid and gid 65532. Its network access during operation is the gRPC connection to the evaluator. The model, tokenizer and installed Python libraries are local. The policy uses the evaluator's 20D wheel compatibility transport by default. The [official gRPC implementation](https://github.com/rocochallenge/ecm2027_sim_track/blob/9759226b84e46bb157df43878368c5a8b226f6b5/robofinals/distributed/grpc_policy.py) projects those requests to base velocity. Read [README.md](README.md) for the 19D option and reset semantics.

An operator with an existing compatible GPU Docker environment could run a private local test with these commands. This example assumes a reachable service named `simulator` on the evaluator network and a preloaded local image.

```bash
docker run --rm --pull=never --gpus all --network evaluator-network \
  -e ECM27_EVAL_ENDPOINT=simulator:50000 galbot-policy:local-prototype
```

## Inputs

- Use the selected checkpoint directory with all SafeTensors shards, the weight index, processor and model configurations, embodiment ID and statistics. Only those files enter the image. The pinned build reads training metadata for validation.
- Use Isaac-GR00T `83485ee431d67abd90f3d7032e917df368bef05f` and the official protocol checkout `9759226b84e46bb157df43878368c5a8b226f6b5`. The inference client uses the four files from the [example Dockerfile](https://github.com/rocochallenge/ecm2027_sim_track/blob/9759226b84e46bb157df43878368c5a8b226f6b5/examples/policy_docker/Dockerfile). The source checker compares the included upstream files against Git objects.
- The local GR00T N1.7 3B base revision is `373d34e2723d928870157d07dc216a19a624b5bb`. The Cosmos Reason2 2B revision is `9ce19a195e423419c349abfc86fd07178b230561`. Only the Cosmos files required by the local model and tokenizer are staged beside the fine-tuned checkpoint. Legal notices and the data acknowledgement are in `/app`.
- Use a local Ubuntu 24.04 Linux AMD64 OCI layout pinned to manifest `sha256:2cdbdced2e493da98397988c0b9d4da21e8d4e4294a9bda51ee17d2df95e246a`. The builder verifies the manifest, config, compressed layer and uncompressed layer digest.
- The standalone CPython 3.12 interpreter and selected wheel files come from the NVIDIA environment and isolated gRPC dependencies. Each selected distribution file is verified against its installed RECORD. This checks consistency with the installation. It does not authenticate the publisher independently.
- A 24D D6 checkpoint requires full-range action normalization and includes `iteration/g1d6_codec.py` as `/app/g1d6_codec.py`. Its evaluation plan must pin the codec. The 20D G1 package omits this file. Both emit the same 20D commands.

The wheel allowlist lives in `image.py`. The G1B prototype includes 85 distributions. It omits the full editable SDK installation, DeepSpeed, W&B, PEFT, ONNX, TorchCodec, Gymnasium and the Hugging Face datasets library. NVIDIA's model registry still imports data modules that need pandas, PyArrow and scientific imaging libraries. Keep these dependencies and the CUDA runtime wheels. The deployment plan omits dataset videos, replay code and simulator assets. Test files, installer metadata that records origin URLs, editable paths, optimizer files, shell history and user caches are excluded. Some upstream native libraries contain their publishers' generic build search paths. The dependency audit checks which files are actually loaded.

## Rebuild with a selected checkpoint

Run from the checkout root in a CPU allocation. The read-only planning command reports the included file counts and bytes.

```bash
C=out/recheck/g1/selected/galbot-g1b/checkpoint-1000
python3 -Bu galbot_client/image.py --checkpoint "$C"
```

For an audited build, set `D` to a new private directory. Supply the matching pinned `eval-reference.json` from the evaluation plan and `train-reference.json` from the corresponding training run. Populate `$D/base` from the verified Ubuntu OCI layout and `$D/tools` with the checked `skopeo` and `umoci` executables. Freeze these inputs before starting the job. Verify that the training index SHA-256 matches the selected training reference. Keep original experiment pins unchanged.

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$PWD/ecm2027_sim_track"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
export TMPDIR="$PWD/$D/work"
mkdir -m 700 "$TMPDIR"
python3 -Bu galbot_client/package_worker.py "$D"
python3 -Bu galbot_client/package_verify.py "$D" verify
.train-env/bin/python -Bu galbot_client/package_runtime.py "$D"
```

All application directories carry mode `0755` in a dedicated OCI layer. This keeps the package accessible to uid 65532 when the extractor uses a restrictive umask. The image can still be stored inside a private parent directory. All regular files have mode `0644` or `0755`.

The pinned worker uses four compression threads, seed 2027, direct 20D transport, and the evaluation plan's prefix and solver step count. The bundled loopback fixture checks prefix four. It runs with the extracted Ubuntu dynamic loader, empty model cache and hidden GPUs. It imports FlashAttention, opens the real SafeTensors metadata, checks the imported Python module paths and executable mappings, and exercises staggered resets and rejected steps with the saved processor and a synthetic CPU network. The 20D G1B prototype has an additional entrypoint test.

```bash
.train-env/bin/python -Bu galbot_client/package_verify.py "$D" smoke
```

To run the independent CPU builder tests, use `python3 -B galbot_client/test_image.py -v`. These tests exercise deterministic generation, directory modes, unsafe paths, content changes, symlinks, credential patterns and malformed weight metadata.

The lower-level `image.py` command supports an explicit `--base` and a fresh `--output`, plus `--tag`, `--seed`, `--steps`, `--prefix`, `--wire-dim` and `--layout-only`. Prefer the pinned worker for provenance and independent verification.

## Evidence

The [OCI layout](https://github.com/opencontainers/image-spec/blob/v1.1.1/image-layout.md) is in `build/oci`. The single `build/policy.tar` also carries Docker load metadata. `receipt.json` records the archive SHA-256, size, manifest, config and layer sizes. `inventory.json` specifies the expected digest and length of every file added to Ubuntu. `provenance.json` records the model, source pins and inventory digest.

`package_verify.py` validates both formats with Skopeo, unpacks the OCI layout with rootless umoci, and verifies the unpacked file set against the inventory. It searches for private checkout paths and common credential patterns. Treat a clean targeted scan as evidence within its stated scope. `verification.json`, `entrypoint.json` and `runtime.json` describe independent checks. These checks cover image structure, loader dependencies, configuration, processing and transport. Full network inference on the target GPU, the Docker engine's load path, resource use and live policy quality need separate measurements.

