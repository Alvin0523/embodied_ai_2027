# GR00T N1.7 autonomous local experiment

Run from the project root in a GPU-enabled terminal after following the [server setup](../README.md).

```bash
bash iteration/launch.sh
```

The launcher starts a detached Zellij session, or stays in the current pane if already in Zellij. The printed attach command lets you watch. Use Ctrl+C in the run pane to stop. Query the most recent run from another terminal with the command below.

```bash
bash iteration/launch.sh status
```

The job defaults to GPU 0 and respects a pre-existing CUDA_VISIBLE_DEVICES setting. It uses the installed virtual environments and local weights. No Docker, upload, submission, or persistent change to Codex permissions is involved. The job lock prevents two copies of this launcher running at once.

## What runs

1. Verify CUDA, storage and raw-image inference against three local examples.
2. Cache additional frozen GR00T features across whole episodes, sampling more densely near early approach and gripper transitions. Completed episode caches are reused from `iteration/dense-v1` on reruns. Use a fresh cache directory if changing the underlying checkpoint, transforms or dataset.
3. Fit eight ridge variants and an AdamW decoder. The native category-10 decoder produces a deterministic prediction with one Euler step from zero. Wrist positions are relative to forward kinematics, rotations use two rows of a relative rotation matrix, and grippers and the four legacy base channels are learned absolute outputs. This changes the decoder and sampling method. The existing step-1000 model is loaded read-only. No scripted robot actions or simulator scorer observations are used for prediction.
4. Compare the best expanded ridge decoder, the expanded AdamW decoder and the CPU pilot. Give each 75 simulated seconds with an eight-action prefix. Try the best one's four- and sixteen-action prefixes on the same scene. Ties favor the expanded policy and earlier trial. Only run a 900-second evaluation if at least one preview has a stable open lid. These trials are for selecting an approach on one local configuration. They do not measure performance across randomized scenes.
5. Read `iteration/latest-run` for the current output directory. It holds the run log, trained decoder files, offline ranking, simulator logs, recordings and `summary.json`. Only entries with `complete=true` represent finished episodes. A stopped preview can have points but is a partial episode. Running again creates a new output directory.

## Local findings before the GPU run

The CPU fit used ten episodes, selected hyperparameters on two, and reserved four episodes for the decoder comparison. All sixteen were available during the original step-1000 fine-tune. The four are only held out from the decoder refit. Data consist of 12 selected observation windows per episode, with 16 commands per window.

| Opening windows on four reserved episodes | Mean wrist error | Right gripper accuracy |
|---|---:|---:|
| Original four-step sampler | 554.9 mm | 47.9% |
| Matching the sampler to 16 actions | 557.0 mm | 47.5% |
| Four steps starting from zero | 218.9 mm | 37.5% |
| Holding current wrists, grippers open | 55.1 mm | 62.5% |
| Selected one-step decoder | 54.7 mm | 93.6% |

The stationary reference is only an offline diagnostic. The small wrist improvement over that reference is a warning that the robot may still fail to approach. On the extra driving windows the selected decoder reduced average XY velocity error from the stationary reference's 0.333 to 0.168 m/s. See `final/test.json`, `final/selection.json` and the raw-frame test below. No new Isaac score is implied.

## Local verification

From the project directory run `source iteration/env.sh` followed by `.train-env/bin/python iteration/test_workflow.py`. This checks the 30-to-50 Hz schedule, both weight export paths, and the preview gate using synthetic scores. It does not start a GPU job. The raw-frame CPU check is `.train-env/bin/python iteration/policy.py iteration/final/decoder.pt cpu`.
