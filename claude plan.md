# ECM 2027 simulation round: plan

Written 29 December 2026, 01:10 SGT, against commit `1dde814` and simulator commit `9759226`. Audited against the source and updated the same night. Section 13 lists what changed.
Submission closes **30 December 2026, 12:00 SGT**.

## 1. Decision

1. **Submit a staged controller that replays demonstration segments anchored to the world frame.** It uses the cameras only for the objects that move between episodes.
2. **Train GR00T N1.7 on spare GPUs only.** It replaces a stage only when it beats the replay on the same seeds.
3. **Get a safe submission in before improving it.** The most recent submission is the one that counts, so never replace a tested image with an untested one.

This differs from `AGENTS.md`, which keeps hand-authored trajectories out of policy evaluation. That is this project's own research rule. The [organisers' FAQ](https://docs.google.com/document/d/1BhqCn5QO8kWDkaibk2TsQPP3jNJ4uTyVRjx2UktMkZA/edit) allows perception-and-planning control. Keep the learned and replay results in separate tables.

**Status of this plan.** The repo, simulator source, rules and papers were read. Nothing was run in Isaac Sim. Items marked **[verify]** are assumptions with a test attached. Clock times are targets.

## 2. Rules that shape the design

| Rule | Consequence |
|---|---|
| 20 episodes per submission, 13 points each, 900 simulated seconds each | Reliability matters more than a best run |
| Up to 5 valid submissions, latest counts. The FAQ calls a submission valid once its results are returned. Feedback takes 5 to 10 working days | Do not expect feedback before the deadline. Local testing is the only signal |
| Submissions received before the deadline count even if evaluated later | A submission on 30 December morning is fine |
| Ties are broken by shorter completion time, over fully completed episodes only | Ignore speed until full completions are common |
| Cameras and proprioception only. No simulator object poses | Privileged states may be used offline to choose segments, never in the client |
| Official evaluation controls the base by velocity only | Send the 19-value action, not the 20-value wheel format |
| Evaluator picks the number of environments (protocol allows 1 to 27) | The client must batch and keep separate state per environment |
| Sponge and packing box move by centimetres. Chamber is fixed | Perception is needed for the sponge and both boxes |
| No internet during evaluation | Everything goes in the image |

Ask on the ECM Discord today: **"Is replaying segments of the released demonstrations, retargeted from live perception and proprioception, allowed as a perception-and-planning method?"** The FAQ says perturbations exist to stop models memorising demonstrations, so get a written answer. Carry on building meanwhile.

### Scorer conditions, with our own margins

From `robofinals_tasks/chamber_service_task.py`. A stage is only assessed after every point of the previous stage is credited.

| Point | Official condition | Our target |
|---|---|---|
| 1a Lid lifted | Front edge up 1 cm | Passes on the way to 1b |
| 1b Lid open | Opening ≥ 40% (36°), under 0.1 rad/s, for 1 s | ≥ 45%, still for 1.5 s |
| 2 Old part lifted | 1 cm above its resting pose | 5 cm |
| 3 Part in box | Centre within ±17.5 cm of the box centre, below the rim, under 5 cm/s for 1 s | Within ±8 cm, wait 1.5 s after release |
| 4a Sponge lifted | 1 cm | 5 cm, grip confirmed |
| 4b Five faces | 0.5 s continuous contact, sponge centre within 8 cm of that face, and that face is the nearest | 1 s per face, away from corners |
| 5a New part lifted | 1 cm | 5 cm |
| 5b New part placed | Centre within 5 cm of the old part's original pose, under 5 cm/s for 1 s | Within 2 cm, wait 1.5 s |
| 6 Lid closed | Opening ≤ 0.5%, still for 1 s | Press down 2 s, then release |

- Points latch. If the lid falls later, 1b stays credited, but the lid must be reopened to continue.
- 0.5% opening is about 5.5 mm at the lid's front edge. "Nearly closed" scores nothing.
- The five faces can be wiped in any order, but all five are needed before stage 5.

### Why reliability comes first

Expected score if every point has the same independent success rate:

| Per-point rate | Expected score | Full completion |
|---:|---:|---:|
| 80% | 4.2 / 13 | 6% |
| 90% | 7.2 / 13 | 25% |
| 95% | 9.6 / 13 | 51% |
| 98% | 11.5 / 13 | 77% |

A demonstration lasts about 100 simulated seconds on average (4.5M rows over 900 episodes at 50 Hz). The limit is 900 s. **There is time for several retries per episode, so retries are the cheapest way to raise these rates.**

## 3. Where the project stands

| Track | Best evidence | Location |
|---|---|---|
| Single GR00T policy | 1/13 in a full episode. 2/13 in short previews. Latest version: 0 stable openings in 2 previews | This branch |
| Staged learned controller, runs C29 to C55 | `packing_variants.py` lists 17 runs from reset that reached release of the old part. Placement counts are not in git | HTX cluster, `out/`, `pilot/` |
| Scripted controller | 5/13 once, run interactively. Not yet repeated from reset | Workstation. Files such as `lid.py`, `wipe.py` and `service.py` are git-ignored |

### Why the single policy fails, most likely cause first

1. **Little of the model is trained.** `joint_model.setup` exposes the embodiment projections and the last transformer block. The 802-episode runs add small context modules and positional embeddings, and make one pass. They start from a checkpoint trained for 1,000 steps at batch size 1 on 16 episodes. NVIDIA's [simulation recipe](https://docs.nvidia.com/learning/physical-ai/gr00t-e2e-workflow/latest/simulation-workflow/groot-fine-tuning-sim.html) tunes the visual backbone, projector and whole diffusion model for 20,000 steps.
2. **The loss pulls towards an average.** In `generalist_balance.py` and `generalist_public_train.py`, `noise[::2]=0; t[::2]=0` makes half of each batch regress straight from zero, and inference starts from zero. With several demonstrated styles this favours their mean, which may match none of them.
3. **The stage is hidden.** History covers 64 ticks (1.28 s) and the instruction never changes. Which walls are already wiped cannot be known from that.
4. **Starts are off-distribution.** All 802 training episodes start at one base pose. Evaluation varies it by ±10 cm and ±10°.
5. **Feedback is faster than the arm.** The policy replans every 4 ticks (80 ms). Arm damping over stiffness is 320/1400 = 0.229 s, and the audit measured about 10 frames of lag. New observations barely differ from the last ones.
6. **Comparisons are too small.** 3 of 4 successes has a 95% interval of 30% to 95%.

These are diagnoses from code, ranked by judgement. Section 9 tests them.

## 4. Rescue work first (before 03:00)

- [ ] Copy the ignored scripted controllers off the workstation (`/mnt/raid/wm_data/ecm2027`). The list is at the end of `.gitignore`.
- [ ] Copy these launchers and the policy modules they call off the HTX cluster: `pilot/approach-confirm.sh`, `contact-eval.sh`, `contact-fit.sh`, `mv-matched.sh`, `packing-eval-python.sh`, `packing-replay.sh`, `wipe-trial.sh`, `night.sh`.
- [ ] Save `GalBot-current.md`, `GalBot-current.json`, `log.md`, and the C29 to C55 plans and summaries.
- [ ] Check for private paths, credentials and HTX restrictions before committing any of it. Commit code only, on its own branch.
- [ ] Read the C29 to C55 placement counts and write them in section 11. They decide the fallback in section 8.
- [ ] Deal with the job cut-offs. `night_start.py` refuses work after **29 December 19:45 SGT**. `evening_budget.py` expired on 28 December. `confirm_watch.py` reads `out/galbot-live/deadline`. Use a new launcher for this work instead of editing the old ones, and get approval for the extra cluster time if it is needed.

## 5. The replay controller

### 5.1 Main idea

The chamber is fixed, and the robot's base pose can be recovered from public observations. Existing checks in this repo support both points:

- `generalist_codec_open.py` asserts that the recorded chamber position stays within 0.01 mm of one value through every opening demo it processes.
- `generalist_odopublic_verified.py` asserts that the base pose from public sensors matches the simulator's root within 0.02 mm, over all 802 training episodes.

So a demonstrated hand path can be stored in the world frame and converted to the robot's current frame at every tick. The random start then only affects the drive to the chamber.

A simplified motion model with the official start randomisation, base smoothing and arm lag gave these hand errors at the grasp:

| Method | Median | 95th percentile |
|---|---:|---:|
| Replay raw commands | 128 mm | 263 mm |
| Drive the base to the demonstrated pose and re-anchor the hand | about 0 mm | about 0 mm |

That model has no contact, slip or sensor noise. It shows the start offset can be removed, not that the task succeeds.

**What can still move.** The table is a movable body in the default CPU setup (`KEEP_TABLE_STATIC = False`). A hard bump could shift the table and what rests on it. Keep the base and forearms clear of it, and relocalise the sponge and boxes just before each grasp.

### 5.2 Files to create

```
anchored/
  frames.py      base pose, frame conversion, forward kinematics
  base.py        base servo and command smoothing inverse
  demos.py       load a demo, convert to world frame, cut into segments
  player.py      demo clock, target interpolation, stage execution
  gates.py       grip, lid and progress checks
  vision.py      sponge and box localisation
  controller.py  per-environment stage machine with retries
  client.py      batched gRPC client
  data/          selected segments (.npz) and kinematics.json
  tests/         frame, smoothing, reset and batching tests
docker/Dockerfile
tools/rank_segments.py   offline ranking in the simulator
tools/run_eval.py        seeded evaluation and summary table
```

The client needs only NumPy, SciPy, OpenCV and gRPC. With no GR00T stage it needs no GPU and no model weights.

### 5.3 Frames

- `eef_pos` and `eef_quat` are world-frame, relative to the environment origin, quaternions in `xyzw`.
- The observed hand frame differs from USD `arm_link7` by a half-turn about local X. Forward kinematics gives `arm_link7`.
- Arm commands are absolute `arm_link7` targets in the robot root frame, with no half-turn. In `galbot.py` the controller body is `arm_link7` with an identity offset. Only the observed frame carries the half-turn. T1 confirms this live.
- `joint_pos` is relative to the defaults. `geometry.fk` adds them back. `iteration/kinematics.json` is generated by `export_kinematics.py` and is git-ignored, so ship a copy inside the image.
- `geometry.fk` uses PyTorch. For a small client, copy the NumPy `transform` from `tray_geometry.py` and check that both agree on 100 recorded poses. Do not import that file: it loads `out/finish/head.json`, which is not in the repo. Package its default joint values with the client.
- Head camera pose also needs the leg and head joints. Extend `export_kinematics.py` with that chain.

These functions passed a synthetic round-trip test:

```python
import numpy as np
from scipy.spatial.transform import Rotation as R

X180 = np.diag([1., -1., -1.])

def se3(p, rot):
    t = np.eye(4); t[:3, :3] = rot; t[:3, 3] = p
    return t

def base_pose(eef_pos, eef_quat, fk_link7):
    """World pose of base_link from both arms."""
    est = [se3(eef_pos[i], R.from_quat(eef_quat[i]).as_matrix() @ X180) @ np.linalg.inv(fk_link7[i]) for i in (0, 1)]
    gap = np.linalg.norm(est[0][:3, 3] - est[1][:3, 3])
    if gap > 1e-3:
        raise ValueError(f'left/right base estimates disagree by {gap*1000:.2f} mm')
    return est[0]

def pose7(t):
    return np.r_[t[:3, 3], R.from_matrix(t[:3, :3]).as_quat()]

def to_root(base_live, target_world):
    return pose7(np.linalg.inv(base_live) @ target_world)
```

In the submitted client, replace the exception with "keep the last good estimate and log it". A crash would lose every environment.

### 5.4 Preparing a demonstration

For each tick `t`:

1. Compute the demo base pose `B[t]` from `obs/eef_pos[t]`, `obs/eef_quat[t]` and `obs/joint_pos[t]`.
2. Store the commanded hands in the world frame: `W_cmd[t] = B[t] @ A_cmd[t]`.
3. Store the measured hands in the world frame, `W_meas[t]`. The clock uses these.
4. Store grippers and base pose. Decode wheels to body velocity with the simulator README formula.

Timing details that are easy to get wrong:

- One action is one 50 Hz tick, even though the video header says 30 fps.
- `states[t-1]` in the HDF5 matches observation `t`. Use `obs/` for the robot and shift `states/` by one for objects.
- **Do not use the HDF5 `gripper_pos`.** Older recordings store two right-hand fingers there. Read the driven joints from `joint_pos` instead, index 65 (left) and 69 (right). The live `gripper_pos` is correct.
- LeRobot copies of batches may start several rows after the HDF5. Episode 1 starts at row 8.
- The LeRobot files lack `eef_pos`, so use the HDF5 files. 216 training episodes have full measured object states locally. Some of the recovered archives are partial.

### 5.5 Moving the base

The simulator smooths native base commands with `v = 0.9 v + 0.1 a`. Demo wheel values are already smoothed. Invert it:

```python
class BaseCommand:
    def __init__(self, alpha=.1, limit=10.):
        self.alpha, self.limit, self.v = alpha, limit, np.zeros(3)
    def reset(self): self.v[:] = 0
    def __call__(self, want):
        a = np.clip((want - (1 - self.alpha) * self.v) / self.alpha, -self.limit, self.limit)
        self.v = (1 - self.alpha) * self.v + self.alpha * a
        return a
```

- Wanted velocity = demo velocity scaled by the clock rate, plus 1.5 × pose error, expressed in the live body frame.
- Start with caps of 0.6 m/s and 0.6 rad/s. Demonstrations reach about 0.7 m/s at the 95th percentile.
- Call `reset()` when that environment resets.
- Drive to the demo's parking pose with the hands in the demo's travel pose. The first scripted approach hit the workspace with low arms, so keep the demonstrated order of raising the hands and moving sideways.

### 5.6 The demo clock

Let demo time slow down or pause when the robot falls behind. This is the main protection against contact delays.

```python
class Clock:
    def __init__(self, n, slow=.015, stop=.040, rate=1.):
        self.n, self.slow, self.stop, self.rate, self.s = n, slow, stop, rate, 0.
    def step(self, err):
        k = np.clip((self.stop - err) / (self.stop - self.slow), 0, 1)
        self.s = min(self.s + self.rate * k, self.n - 1)
        return self.s
```

- `err` is live hand against `W_meas[s]`, **not** against `W_cmd[s]`. Commands lead the hand by about 0.23 s by design, so comparing with commands would stall the clock.
- Interpolate positions linearly and rotations by slerp. Take gripper values from the nearest earlier tick.
- Never skip a gripper change. Hold the clock for 0.4 s at each close or open so the fingers finish moving.
- If the clock pauses for more than 3 s, the stage has failed. Go to its retry. Do not count deliberate gripper holds or the end of a segment as a stall.
- Run contact segments at `rate=0.7` first. Time is plentiful.

### 5.7 Choosing segments

1. Cut every candidate at scorer events, by replaying the scoring logic on the recorded object states.
2. Discard candidates with regrasps, dropped objects, early lid falls or long pauses.
3. Prefer **one demonstration for stages 1 to 3**, so the arms, lid and part stay consistent. The left hand's lid support and the right hand's grasp belong together.
4. Replay the best 40 in the simulator from random starts. Rank by success over seeds, then by smallest clock pause.
5. Keep the top 3 per stage. The first is the default and the others are retry options.

`generalist_demo_late_handoff_isaac.py` already restores a recorded state and checks the readback. Use it to test later stages without first solving earlier ones. Restored tests have no warm start for contacts, so confirm every winner in a run from reset.

**Joining segments from different demos.** The end of one demo's segment rarely matches the start of the next, and a straight line between them can hit the open lid. Between stages:

1. Finish the demo's own retreat before switching.
2. Move the hands to a tucked pose clear of the lid's sweep, then move the base, then approach.
3. Check each join in the simulator from 5 starts before using it.
4. Prefer switching at only one place, the sponge pick. Every extra join is another way to fail.

### 5.8 Stage details

| Stage | Anchor | Notes |
|---|---|---|
| 1 Open lid | World | Previous failures: the lid fell when the hands left, and the base was pulled backwards by the arc. Use a demo that advances the base as the hands rise. Do not release until the open check passes |
| 2 Extract | World | Same demo as stage 1. Keep lid support if the demo does |
| 3 Pack | Empty box | Shift the release point by the measured box offset. ±17.5 cm is generous, but the rim can still be hit |
| 4a Pick sponge | Sponge | See below |
| 4b Wipe | World | Five short segments, one per face. Finish each before starting the next, and record which are done |
| 5 Replace | Full box for the pick, world for the place | The pick needs the box offset. The place must be within 5 cm |
| 6 Close | World | Pushing is accepted. Press at the front edge, hold 2 s, then retreat upwards and away |

**Sponge.** It starts within ±5 cm with any yaw.

- Choose the demo whose recorded sponge pose is nearest, weighting yaw most. Hundreds of demos should leave only a small correction. **[verify]** Check yaw coverage first.
- Treat a 180° turn as equivalent only if the grasp and black-side-down wipe allow it.
- Let `D = sponge_live @ inv(sponge_demo)`. Apply `D` to the hand targets through approach, grasp and lift. Fade back to the original path after the lift, before entering the chamber. The hand and sponge then match the demo inside the chamber.
- Blend the two **hand poses**, not `D` itself. `D` rotates about the world origin, so fading `D` swings the hand along a wide arc. Use this:

```python
from scipy.spatial.transform import Slerp

def blend(a, b, w):
    """Hand pose moving from a (w=0) to b (w=1)."""
    rot = Slerp([0, 1], R.from_matrix([a[:3, :3], b[:3, :3]]))(w).as_matrix()
    return se3((1 - w) * a[:3, 3] + w * b[:3, 3], rot)

# hand = blend(D @ W_cmd[t], W_cmd[t], w)
```

- Previous failure: the rising lid struck the sponge during reopening. Open the lid fully and confirm it before the sponge comes near.

**Wiping.** This is 5 of the 13 points and depends on the sponge staying in the grip.

- Aim for a sponge centre 3 to 5 cm from the face, at least 12 cm from any other face, moving slowly for 1 s. The cavity half-widths are 34.4 and 34.7 cm, and the floor is 18.3 cm below the old part's resting centre.
- For the four walls, keep the sponge centre 12 to 25 cm above the floor. Lower than that, the floor may count as the nearest face. Above 30 cm nothing counts.
- If contact is weak, push the target 1 cm further into the wall. Tune that offset offline using the contact sensor.
- Do the easiest faces first, since any order counts.

### 5.9 Checks the client can make

| Check | Signal | Starting threshold |
|---|---|---|
| Holding an object | Driven gripper joint after a close command | 0.85 to 1.665 rad for 6 checks in a row |
| Closed on nothing | Same joint | Above 1.665 rad (fully closed is 1.703) |
| Lost an object | Joint jumps to fully closed while carrying | Change above 0.20 rad |
| Lid open | Hand height while in contact, plus the image check in `lid_guard.py` | Hand height for 45% opening |
| Lid closed | Hand height at the front edge while pressing, plus an image check | Within 3 mm of the demo's closed height |
| Stage stalled | Demo clock | Paused for 3 s |

The gripper thresholds come from this repo's audits. Refit them per object from recorded demos. `lid_guard.py` needs `lid-evidence-v1.npz` from the cluster.

### 5.10 Retries

| Failure | Response |
|---|---|
| Lid did not open | Retreat along the approach path, reset the hands, try again. After two failures, switch demo |
| Lid fell later | If carrying the sponge, put it down clear of the lid sweep, reopen, then resume at the first unfinished step |
| Missed grasp | Open, retreat 10 cm, relocalise, retry with a 1 cm offset pattern |
| Sponge dropped on the table | Relocalise and repeat 4a |
| Sponge dropped in the chamber | Look from above with the wrist camera and pick it up. If it cannot be found after two tries, repeat the last face motion once, then stop |
| Replacement misplaced | Regrasp from its current position if visible |
| 850 s reached | Hold still. Do not disturb a placed part or a closed lid |

Allow up to 4 tries per stage. The client never sees the score, so its own record of finished steps must be conservative. When unsure, repeat steps that are safe to repeat: opening, wiping, pressing the lid shut. Never repeat an extraction or placement without first confirming by camera where the part is.

## 6. Vision

Use the head camera, colour segmentation and a ray-to-table intersection. No depth network is needed.

- [ ] **Fix the principal point first.** `galbot.py` specifies (343.1, 226.8), while `tray_geometry.py` uses (320, 240). That 23-pixel difference is about 12 cm sideways at 1 m. Project known chamber corners into a recorded image and keep whichever matches. **[verify]**
- [ ] Take the sponge's resting height from recorded states. It spawns around 0.85 m and drops.
- [ ] Average 10 frames after 1 s of settling, before the arms block the view. Relocalise just before the grasp.
- [ ] Fit a rectangle for sponge yaw. Resolve the 180° ambiguity only if the grasp needs it.
- [ ] Estimate both boxes from their rims. Reuse `tray_geometry.py`. If detection fails or the offset exceeds 8 cm, use the nominal position.
- [ ] Acceptance on at least 100 recorded starts: 95% of sponge positions within 1.5 cm and yaw within 8°.

The public simulator does not move the boxes. Make a **separate test copy** of the scene with box offsets of ±3 cm. Do not change the official checkout or its scoring.

## 7. Tests, in order

| ID | Test | Pass condition |
|---|---|---|
| T1 | Hold: command the current hand poses for 5 s | Drift under 5 mm, no rotation jump. Confirms the command frame |
| T2 | Base pose in the live client | Both arms agree within 1 mm. The offline version already passes in this repo, so this only checks the new code |
| T3 | Drive to the parking pose from 20 random starts | All within 1 cm and 1°, no collisions |
| T4 | Replay one demo from its own recorded start | Reaches at least the stable lid |
| T5 | Stage 1 from 20 random starts | At least 18 of 20 |
| T6 | Stages 1 to 3 from 20 random starts | At least 16 of 20 |
| T7 | Sponge pick from restored states and from reset | At least 18 of 20 |
| T8 | Each wiped face separately | At least 18 of 20 per face |
| T9 | Stages 5 and 6 from restored states | At least 16 of 20 each |
| T10 | Full episodes, 20 fresh seeds | Record mean score and first failed point |
| T11 | Same image with 1, 2 and 4 environments, ending at different times | No state shared between environments |
| T12 | T10 again with shifted boxes | No large drop in mean score |

T4 matters most. Earlier open-loop replays opened the lid stably in 1 of 3 episodes, so expect some demos to fail even with correct frames. **If fewer than 3 of the best 40 pass T4, stop tuning and check the frame conversion and timing before anything else.**

**Simulator time is the tightest limit.** The cluster scripts allowed 180 minutes for a 45,000-tick episode, which implies at least 4.2 ticks per second for each environment. Measure the real rate in T1. At 4.2:

| Test length | Ticks | Time for one run |
|---|---:|---:|
| Lid opening | 1,700 | 7 min |
| One demo-length episode | 5,000 | 20 min |
| Local episode capped at 300 s | 15,000 | 60 min |
| Full 900 s | 45,000 | 3 h |

- Cap local full tests at 300 simulated seconds. Twenty episodes on 8 GPUs then take about 3 hours, or 2 hours with two simulators per GPU, plus start-up. `generalist_parallel.py` already runs pairs.
- That allows roughly one development sweep and one final sweep tonight. Spend them carefully.
- Run the full 900 s at least twice before submitting, to check timeouts and long retries.
- Stop a test early once it cannot meet its pass condition.

Rules for results:

- Fix 20 development seeds and 20 final seeds now. Never tune on the final seeds.
- `offsets(seed)` in `generalist_audit_seeds.py` gives a seed's start offset without running the simulator, for one environment. Use it to include the extreme corners in the development seeds. Draw the final seeds at random and do not inspect them.
- Compare versions on the same seeds.
- Report the mean score, each point's rate, and the first failed point.
- Keep replay, staged-learned and single-policy results in separate tables.

## 8. Timeline and decision points

| Time (SGT) | Work | Decision |
|---|---|---|
| 29 Dec 01:00–03:00 | Section 4. Ask the Discord question. T1 and T2 | Frames confirmed |
| 03:00–08:00 | Batched client and Docker around a do-nothing policy. Demo conversion. T3 and T4 on 8 GPUs | Is there a demo that opens the lid? |
| 08:00–12:00 | T5 and T6. Sponge vision offline | **12:00: choose the base.** The T6 target is 16 of 20. Continue with replay at 12 or more. Below that, use the C29 to C55 opener and pickup, or the scripted controller, whichever repeats best from reset. The learned option also needs GR00T weights and a GPU in the image |
| 12:00–16:00 | T7 and T8 | Which faces are reliable? |
| 16:00–19:00 | T9, retries, T11 | |
| 19:00–20:00 | **Safe submission**, whatever works end to end | Submit if it beats the best repeatable local result |
| 20:00–02:00 | T10 on development seeds. Fix the most common first failure only. T12 only if a GPU is idle | |
| 30 Dec 02:00–07:00 | Freeze features. Final 20 seeds on the built image | |
| 07:00–09:00 | **Final submission**, only if better on the same seeds | |
| 09:00–12:00 | Buffer for upload problems | No code changes |

If work splits across people or agents: one on frames, player and client, one on segment ranking and simulator jobs, one on vision and grip checks, one on Docker and evaluation.

If time runs short, drop work in this order: GR00T training, box perturbation test, stage 6, stage 5, extra wipe faces. Never drop batching, per-environment reset or the final container test.

### Container

A starting point for the replay client, based on the official example. It has not been built yet.

```dockerfile
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir grpcio==1.85.3 protobuf==7.36.2 numpy==2.3.1 scipy opencv-python-headless
COPY robofinals/__init__.py robofinals/__init__.py
COPY robofinals/distributed/chamber_schema.py robofinals/distributed/grpc_policy.py robofinals/distributed/policy_v1_pb2.py robofinals/distributed/
COPY anchored/ anchored/
ENTRYPOINT ["python", "-u", "-m", "anchored.client"]
```

Pin the SciPy and OpenCV versions after the first working build. Build with `--platform linux/amd64`. The three `robofinals` files come from the simulator checkout, so copy them into the build context first.

### Submission checklist

- [ ] Linux `amd64` image. The default entrypoint starts the client with no arguments.
- [ ] Reads `ECM27_EVAL_ENDPOINT` and waits for the server.
- [ ] Sends 19 finite values per environment, unit quaternions, positions within ±10 m, velocities within ±10.
- [ ] Handles `FAILED_PRECONDITION` by calling `GetObservation`. Never blindly resends a `Step` that timed out.
- [ ] Resets base smoothing, clock, stage, vision and retry counts for each finished environment.
- [ ] Catches errors per environment and holds position, so one failure cannot stop the batch.
- [ ] Runs with networking restricted to the simulator.
- [ ] Runs well inside the 300-minute wall-clock limit per episode.
- [ ] CPU, GPU and memory needs are stated, and the dataset is acknowledged.
- [ ] A person on the team approves and sends each submission.

## 9. GR00T track

### Before the deadline, on spare GPUs only

**G1. Standard fine-tune as a control.** This tests cause 1 directly.

- Start from clean `nvidia/GR00T-N1.7-3B`, not the 16-episode checkpoint.
- Use NVIDIA's own training script. Tune the projector and the full diffusion model, keep the language model frozen, and tune the visual backbone if memory allows.
- 802 training episodes, 20,000 steps, batch size 32 or more, standard noise sampling.
- Add no extra losses or context modules. Fix the action horizon and use the same value in evaluation.
- Evaluate on 20 seeds for stage 1 only.

Do not start another variant of the current frozen-feature design before G1 finishes.

### Should the policy change?

Not before the deadline. No model has been given a standard fine-tune on this data yet, so changing it would not show whether the model was the problem.

| Policy | Evidence found | Cost to try | Decision |
|---|---|---|---|
| GR00T N1.7 | Second in REAL-I with 69.1, against 71.0 for the winning π0.5 team | Data pipeline exists | Run G1 first |
| π0.5 | Base of the top BEHAVIOR 2025 entries | Over 70 GB for a full fine-tune, over 22.5 GB for LoRA ([openpi](https://github.com/Physical-Intelligence/openpi)) | Second model after the deadline |
| MolmoAct2 | Open weights, code and data | About 48 GiB at batch size 8 ([LeRobot](https://huggingface.co/docs/lerobot/main/en/molmoact2)) | Third |
| Small Diffusion Policy for one stage | Got the only full score on a single task in the REAL-I final, after 625,000 steps from scratch | Small model, long training | Good candidate for wiping or the lid |
| JEPA policies | Many recent papers. No challenge winner found in this search | GalBot integration from scratch | Research interest, not for this round |
| World action models | BEHAVIOR 2026 runner-up, 16B parameters | Too large for this schedule | Later, if at all |

**Switch rule.** If G1 opens the lid in fewer than 10 of 20 starts, train π0.5 on the same data, split and seeds. If both fail in the same way, the cause is data or interface, so do G2 to G5 rather than trying a third model.

### After the deadline

| Step | Change | Tests cause |
|---|---|---|
| G2 | Add the current stage and a five-bit record of wiped faces as inputs. Predict the stage and smooth it by voting | 3 |
| G3 | Train on one consistent style per stage, and restore normal noise sampling | 2 |
| G4 | Express hand state and actions in the chamber frame, using the recovered base pose | 4 |
| G5 | Generate 1,000 or more successes with the replay controller from random starts. Add small action noise that the controller corrects | 4 |
| G6 | Compare executing 4, 8 and 16 ticks per prediction | 5 |
| G7 | Correct the policy's own failures, using the replay controller as teacher | Remaining drift |

Change one thing at a time, with at least 20 matched seeds. G5 is the link between the tracks: the controller built for this deadline becomes the data generator and teacher.

### DAgger with the replay controller as teacher (details for G5 and G7)

[Code as DAgger](https://arxiv.org/abs/2612.10332) uses a program instead of a person as the corrector. It raised mean success from 25.7% to 59.3% over six simulated tasks. Its recipe, adapted here:

1. **Teacher.** Freeze the replay controller once a stage passes at least 95% of seeds, both from normal starts and after disturbances. Below that, it teaches mistakes.
2. **Find failures.** Roll out the policy from G1. Collect about 10 failed videos per stage and note the first wrong moment in each.
3. **Disturb there.** Shift the base, hand or sponge just before that moment. Start with ±3 cm and ±10°. This is the useful idea in Twin-DAgger: generate data where and when the policy fails.
4. **Correct.** Let the teacher recover and finish the stage. Record from the moment correction starts. Exclude the disturbance itself, and keep only runs that succeed.
5. **Amount.** The paper used 1,000 recovery runs per task and condition. Start with 300 for stage 1 and check for a gain before scaling.
6. **Train.** Sample original demonstrations and recoveries equally. Recompute normalisation. The paper used 20,000 updates at batch size 384.
7. **Correct the policy's own states.** Let the policy drive, label its states with the teacher's action, retrain, and repeat at most three rounds.

The teacher may use simulator object poses while collecting. The policy's inputs must stay public. The teacher must pause its demo clock and re-anchor before labelling, or its labels will chase the wrong point in time.

### The team's method list, reviewed

Papers marked † were judged only from this repo's own notes, not read for this plan.

| Method | Listed as | Verdict | Why |
|---|---|---|---|
| GR00T flow fine-tuning | P0 | **Do first (G1)** | Only partly done so far. The GR00T N1.7 team in REAL-I trained one checkpoint per task for 20,000 to 25,000 steps at batch size 64 |
| MimicGen / ATLAS† | P1 | **Do now** | MimicGen's segment transform is the core of section 5. Scorer events can cut the segments, so manual annotation is not needed first |
| Twin-DAgger | P1 | **After the deadline**, with the code teacher | Matched ordinary DAgger with 15% of the human corrections in its tests |
| Grounded 3D point injection | P1 | **After G1. Best fit among the model changes** | Raised GR00T N1.6 from 28.1% to 60.2% when object positions moved. It normally needs depth, but here the handle and wall points follow from the base pose, and the sponge from the table plane |
| REAL-I short horizons | P0 | Already tried | Prefixes of 4, 8 and 16 are in the repo. The paper lists each team's settings and does not compare horizons. Revisit in G6 |
| Rotation 6D | P0 | Done, keep | In `geometry.py` and the later codecs |
| Relative actions | P0 | Done, extend | Already relative to the hand or base. The next step is the chamber frame (G4) |
| HG-DAgger† | P1 | Only if a VR rig is ready | Costs operator time. In one BEHAVIOR 2026 report, 70 human recovery segments moved the score from 0.267 to 0.367, which was not statistically significant |
| Residual RL / PLD | P2 | Later | Strong results, but it needs many rollouts and a base policy that already gets close. Best for wiping or final placement |
| REPAIR | P2 | Later | It distils specialists that must be trained first |
| Live Imitation† | P2 | Skip for now | It speeds up a correction loop that does not exist yet |
| DEPO†, PICES† | P3 | Skip for now | They refine a policy that already works |

The finals use a real robot, where object poses and contacts will not match these replays. The learned policy and the vision work are what carry over, so G1 to G7 matter if the team qualifies.

## 10. Evidence behind the choice

| Source | Relevant finding | Limit |
|---|---|---|
| [BEHAVIOR 2026 champion](https://arxiv.org/abs/2612.35965) (21 Dec 2026) | A coding agent built and refined programs from perception, planning and control, and routed between them and learned policies. It beat its own learned-only versions on nearly all tasks. The program runs were then used as extra training data. This is the closest match to this plan | 100 household tasks, with depth cameras and many refinement rounds. Most scores fell on hidden instances |
| [BEHAVIOR 2026 runner-up](https://arxiv.org/abs/2611.13818) | The strongest mainly learned entry: 0.615 score and 41.2% full success. Used a 16B world action model, visual history, progress inputs and skill-specific adapters | Too large to build in this time |
| [BEHAVIOR 2026, 9th place](https://arxiv.org/abs/2611.14432) | One learned policy. On 14 tasks an online agent averaged 0.639 against 0.108 for the policy | The agent needs a large online model, which is not allowed here |
| [Code as DAgger](https://arxiv.org/abs/2612.10332) | A program as corrector raised success from 25.7% to 59.3% | Six shorter tasks. The program must work first |
| [Mixture of Policies, BEHAVIOR-1K 2026](https://arxiv.org/abs/2612.00939) | On 15 tasks, task-specific code around a frozen policy raised successes from 11 to 81 of 150. The best trained policies reached 56 | Different robot and tasks. Ranked 8th |
| [BEHAVIOR 2025 winner](https://arxiv.org/abs/2512.06951) | Tracked stages with voting. A rule that reopens a failed grasp gave 2.2 times the score on 13 tasks | 39 episodes. The authors say ablations are limited |
| [MimicGen](https://arxiv.org/abs/2310.17596) | Object-relative demo segments can be transformed and replayed. Its data generation success varied from 22% to 74% on the two tasks checked here (Square and Threading) | Uses object poses. Mobile base support is basic |
| [Agentic Data Curation](https://arxiv.org/abs/2612.06252) | Better demo data and training recipes raised mean success from 31.3% to 98.0% on 11 single tasks. Pauses, mixed strategies and missing recovery data were common causes | Shorter tasks than this one |
| [STAGE](https://arxiv.org/abs/2611.35981) | Policy plus code reached 53.75%, against 45% for the policy alone and 16.25% for code alone | Uses a large online planner, which is not possible here |

STAGE is a useful warning: code alone did worst there, on unseen tasks. This task has a fixed chamber, a fixed order and hundreds of demonstrations, which is why replay is a reasonable bet here. T4 to T6 decide whether that holds.

## 11. Results log

Fill in as work proceeds. Record failures too.

| Time | Version | Test | Seeds | Result | First failed point | Next action |
|---|---|---|---|---|---|---|
| 29 Dec 01:46 SGT | C29–C55 | [Scorer audit](out/recheck/claude-evidence/staged.json) across 24 campaigns | 122 distinct, 364 trials | 230 brief lifts, 152 stable openings, 57 part lifts, 17 credited placements in 14 starts. 15 credits followed release | Two placements were credited with a closed gripper. C46–48 were absent | Do not treat this pool of different controllers and reused starts as a success rate for a single policy |
| 29 Dec 01:49 SGT | G1 data | Native three-view train and evaluation processor | 802 train demonstrations | Default camera stacking failed. Built-in letterboxing passed on the head and both wrists. No changes to original weights | Unequal image sizes | Use the same letterbox configuration for training and inference |
| 29 Dec 01:52 SGT | G1 smoke 96644 | Two optimizer steps from NVIDIA 373d34e, full action model, vision and projector | Training data only | Train loss 1.290 and checkpoint written | No rollout yet | Validate the saved checkpoint through the batched interface |
| 29 Dec 01:53 SGT | G1a / G1b | NVIDIA sampler audit at effective batch 32 | Train only | The 20,000-step schedule at default 0.10 visits 654 of 802, whereas 0.02 visits 802 of 802 in 640,000 windows | 148 demonstrations would have been missed | G1b job 96664 uses the broader schedule. Check actual throughput and evaluation scores separately |
| 29 Dec 01:53 SGT | Batched client | CPU transport and reset checks | Synthetic only | Ten tests passed, including asynchronous resets, transient failures, and 27 terminal slots | GPU model plus container pending | Run the checkpoint on the official simulator |
| | Scripted | Repeat of 5/13 from reset | | | | |
| 29 Dec 02:08 SGT | G1A | Early control with stock sampling | Projected 75 episodes at step 1,000 | Saved model and both optimizer partitions verified before allocating its two slots to D6 | Would cover only 654 episodes at 20k | Compare the early checkpoint |
| 29 Dec 02:08 SGT | D6 | Roundtrip and native loader | All 4,064,520 train rows | Maximum quaternion component error 1.2e−7. Full range and continuous rotation columns verified | Different normalization from G1B | Compare physical errors and scorer outcomes, job 96775 |
| 29 Dec 02:10 SGT | GPU batch adapter | G1A step 1,000 weights on 1, 2, 4 environments with staggered resets | Training fixture | 96782 failed before model load. Explicit CUDA initialization fixed memory accounting. 96787 passed 240 predicted actions over seven slot resets | Full packaged simulator test pending | Check independent development resets |
| 29 Dec 02:11 SGT | V17 Euler-1 | 1,700 ticks each from reset | 20 development | 10 brief lifts, 4 stable openings, 2 part-height credits, 0 placements. Mean 0.80 in 34-second previews | No controlled pickup. Both credits on starts 3869 and 9666 with both hands commanded open | Compare the broader G1B checkpoint on identical starts |
| 29 Dec 02:30 | G1-D6 1k | 96900 + 96902 | 2 nominal + DEV | 0/2 lid. Right angle 34.29°, right XYZ error 224.90 mm | Base drift, no lift | Give it past warmup. Separate angle, position and stability |
| 29 Dec 02:31 | G1B 2k | 96919 | 49 DEV episodes | Right 126.09 mm, 40.25°, base 175.95 mm/s. 19/690 grip edges | Grip timing lags | Check actual approach 96941 |
| 29 Dec 02:31 | G3 opening sampler | 96952 | 802 TRAIN | Started 2 GPUs on D6, 23.56% extra opening windows | Pending real results | Compare to D6 under the same start and clock |
| 29 Dec 02:43 | G1B 3k | 49 DEV, 3,519 windows | Same four-step execution | Right wrist 101.39 mm, grip transitions 38/690 | Precise contact unproven | Check the next saved weights in simulation |
| 29 Dec 02:45 | Hybrid from reset | 97059 | Four previews, three starts | 5, 0, 4 and 3 points. First run raised the sponge after verified packing | No wipe point. One early hooked part | Keep assisted wipe work separate |
| 29 Dec 02:52 | Opening and seat variants | 97149 and 97167 | Two paired starts | Scores 0/0 and 2/4. Early trajectories and images differed | No causal estimate for the later checks | Compare archived visual decisions on identical observations |
| 29 Dec 03:09 | Registered tray and guided sponge | 97351/0 | 1217 development repeat | Packed at 21.24 s then picked up sponge at 25.62 s | Wiping pending | Recheck support after transport, and repeat elsewhere |

## 12. Open questions

1. Has a valid submission been made, and how many of the five are used?
2. Is demonstration replay confirmed as allowed?
3. Can code developed on the HTX cluster be committed to this repo and included in a submission?
4. Which GPUs are free until 30 December 09:00?

## 13. Audit log

Checked on 29 December against this branch and the simulator source.

| Item | Result |
|---|---|
| Arm command frame | Confirmed from `galbot.py`. No longer an open assumption |
| Base pose and fixed chamber | Already asserted by checks in this repo, now cited |
| HDF5 `gripper_pos` | **Trap found.** Wrong fingers in older recordings. Use joints 65 and 69 |
| Fading the sponge correction | **Error fixed.** Blend hand poses, not the transform |
| Joining segments from different demos | **Gap filled** in 5.7 |
| Movable table | **Risk added** in 5.1 |
| Wall wiping height | **Gap filled** in 5.8 |
| Simulator time | **Gap filled** in section 7. The schedule now fits about two full sweeps |
| Repeating uncertain steps | **Fixed.** Extraction and placement must not be repeated blindly |
| Motion-model numbers | Corrected to the values at the reach: 128 mm and 263 mm |
| Policy choice | Added to section 9 |

Still unverified: whether replay is allowed under the rules, the camera's principal point, sponge yaw coverage in the demos, the real simulator speed, and everything in T1 to T12.
