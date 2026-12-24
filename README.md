# ECM 2027 • GalBot chamber service with GR00T N1.7

This repository trains and evaluates a learned controller for the GalBot mobile manipulator in the ECM simulation track. The current experiment adapts the GR00T action decoder using synchronized head and wrist views, joint positions and a language instruction. The simulator, models, demonstrations and recordings stay outside Git.

**Current result** — The original 1,000-step checkpoint earned 1/13 in one complete local episode. It lifted the lid 1 cm. The replacement decoder has offline results only. See [the experiment log](iteration/README.md), [agent handoff](AGENTS.md), [100 sources](research/GR00T-100.csv) and [interactive review](research/GR00T-review.html). Open the HTML locally for search and filtering.

## Move the experiment to another GPU server

Use Linux x86-64 with Python 3.12 and venv, a CUDA-capable NVIDIA driver, Git LFS, rsync, SSH, Zellij and the graphics libraries in the [simulator installation guide](https://github.com/rocochallenge/ecm2027_sim_track/blob/9759226b84e46bb157df43878368c5a8b226f6b5/README.md). Allow room for both virtual environments, simulator assets, model inputs and future recordings. The training environment is pinned to the source machine's CUDA 13 packages. Check hardware and driver compatibility before a long install.

### 1. Clone the code

```bash
git clone git@github.com:Alvin0523/embodied_ai_2027.git
cd embodied_ai_2027
```

A Git bundle can also seed this checkout. Use `git clone /path/to/embodied_ai_2027.bundle embodied_ai_2027` and set the remote with `git remote set-url origin git@github.com:Alvin0523/embodied_ai_2027.git` from that checkout.

### 2. Install the two environments

```bash
bash scripts/setup.sh
```

This clones the pinned simulator separately, installs its own environment and the LeRobot training environment, then generates local configuration and kinematics. Review the simulator and model licenses first. The supplied simulator launcher sets `OMNI_KIT_ACCEPT_EULA=YES` for headless execution. To reuse environments you have already installed at the expected paths, run `bash scripts/configure.sh` instead.

### 3. Transfer the private inputs

From the **new** server, replace the SSH source below with the trusted machine and absolute project path. The source must have the same run inputs and the destination must be authorized to use them.

```bash
python3 scripts/artifacts.py pull user@source-host:/absolute/path/to/ecm2027
python3 scripts/preflight.py
```

The pull copies only the paths listed in [the manifest](scripts/artifacts.json) and checks SHA-256 digests and symlink targets. It may update files at those paths. Use a clean clone. It leaves unrelated files alone. Add `--dry-run` to preview or use `python3 scripts/artifacts.py verify` to recheck the full transfer. The snapshot is 18.98 GiB and includes the merged episodes, checkpoint, model cache, and small decoder and feature files. Never copy a private SSH key or Hugging Face credential into the checkout.

A code-only clone is sufficient for reading and rebuilding the research guide. To reproduce the saved experiment you also need the locally trained checkpoint. The public NVIDIA model alone cannot replace it.

### 4. Test, then run

```bash
source iteration/env.sh
.train-env/bin/python iteration/test_workflow.py
bash iteration/launch.sh
```

The launcher creates a detached Zellij session when launched from an ordinary terminal. Inside Zellij it runs in the current pane. The default GPU index is 0. Inspect progress from another terminal with `bash iteration/launch.sh status`. Results live under `out/groot-trials-*/`. The launcher runs one bounded experiment and never submits to the competition. See [experiment details](iteration/README.md) for the preview and full-run criteria.

## Rebuild the research guide without a GPU

```bash
python3 research/build.py
node research/test.js
```

The builder reads [the annotated source list](research100.tsv) and [the recorded audit](research/audit.json). The optional filter test uses Node.js. The historical simulator events needed to rerun the audit are separate from the training inputs.
