"""TRAINING ONLY. Assisted wipe branch from one retained policy execution.

This harness has no role in autonomous evaluation or in the submission client.
The prefix commands come from the policy's own accepted action log. The
live continuation receives new public sensors and only the last accepted
command, the newly observed anchor, and grip evidence from this new rollout.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SOURCE = Path("out/recheck/hybrid/restore-a/97059/0")
CUT = 1832
STRIDE = 4
MARKERS = (976, 1296, 1708)
PREFIX_DIGEST = "20e46b0479a6adee64ebc77b1b61363a2e88c0d63e6511353e9ca61f5daf1078"
SCENE_DIGEST = "92fc92a91ba811236c3c43ae3428f1d55c2262b408aca402cbdc9baeea4c5ba6"
LAYOUT_DIGEST = "6c74de657bbfac498630550deca0f4a00d5dd9716a4301ab6b9db3fc808adb89"
CAMS = ("first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb")
KEYS = ("joint_pos", "eef_pos", "eef_quat", "gripper_pos", "actions")
ARRAYS = ("q", "p", "r", "g", "prev")
LABEL = dict(training_only=True, assisted=True, development=True,
             eligible_for_autonomous_metrics=False, branch_tick=CUT)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=jsonable)
        f.write("\n")


def choose_source(name):
    global SOURCE,CUT,MARKERS,PREFIX_DIGEST,SCENE_DIGEST,LABEL
    if name=="97059":
        require(SOURCE.parent.name==name,"one branch per process")
    elif name=="100816":
        SOURCE=Path("out/recheck/hybrid/mix-calibrated/100816/0")
        MARKERS=(576,872,1208)
        CUT=1332
        PREFIX_DIGEST="293e0c44047afcb7ba9b4a6c8c36ab5dec843a5db23cd7ebdcdaa06e1920315c"
        SCENE_DIGEST="69db24df7dbcbf722c7c4d141b84719b56f11e9eeabf53e9f7f7fd75c8a28698"
    elif name=="100976":
        SOURCE=Path("out/recheck/hybrid/mix-curve/100976/0")
        MARKERS=(620,896,1220)
        CUT=1344
        PREFIX_DIGEST="c6f329ebeb5056cdeadccfc54aa9355ceb46dd13dacf726384f04ea48ffffeec"
        SCENE_DIGEST="17c11cda6363c08aaad2e98e3114a9e9deea8cb7dbf7c66125e731a03dea68c1"
    elif name=="99876":
        SOURCE=Path("out/recheck/hybrid/dock-full/99876/16")
        MARKERS=(744,1100,1324)
        CUT=1448
        PREFIX_DIGEST="be05dc0a719f9d7e4aa706a68987095406eb026ce1bd7b89933da776cd740c77"
        SCENE_DIGEST="8593ba410126a404bb1a9b91988c1a3297baeee1487e289dc0f1211b846f0c28"
    elif name=="97736":
        SOURCE=Path("out/recheck/hybrid/panel-release/97736/25")
        MARKERS=(668,968,1300)
        CUT=1424
        PREFIX_DIGEST="6e0f05eb35fd301854ea7c06247c61cd2479da618180f26791e9e1b54dd02225"
        SCENE_DIGEST="b1f33f46d14568e73f48023a328b9c419a3804242f143322495a87c57e1d19a2"
    else:
        require(name=="97351","unknown verified source")
        SOURCE=Path("out/recheck/hybrid/regturn-0/97351/0")
        MARKERS=(680,1004,1264)
        CUT=1388
        PREFIX_DIGEST="93fcbee85d6c6ae0d1cbf7a2d41434511812f2872c3e32fd66da71e6f1b6622f"
        SCENE_DIGEST="e8551fa0a6eb57eea42202db644991d9e094845c6d47b86835c7102b3749d3a6"
    LABEL.update(branch_tick=CUT,prior_job=name)

def source_setup():
    with np.load(SOURCE / "trace.npz", allow_pickle=False) as file:
        prefix = file["cmd"][:CUT].copy()
    require(prefix.dtype == np.float32 and prefix.shape == (CUT, 20) and
            digest(prefix) == PREFIX_DIGEST, "incorrect source command prefix")
    closed = prefix[:, 15] < 0
    edges = np.flatnonzero(closed != np.r_[False, closed[:-1]])
    require(tuple(edges) == MARKERS and np.all(edges % STRIDE == 0), "unexpected hand edges")
    raw = (SOURCE / "run/local-scene.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SCENE_DIGEST, "source scene changed")
    scene = json.loads(raw)
    current = json.loads(Path("chamber_server.local.json").read_text())
    seed = int(scene.pop("seed"))
    current.pop("seed")
    scene.pop("layout")
    layout = Path(current.pop("layout"))
    require(scene == current, "local simulator settings differ")
    require(hashlib.sha256(layout.read_bytes()).hexdigest() == LAYOUT_DIGEST, "layout changed")
    prefix.setflags(write=False)
    return prefix, seed


class Reject(Exception):
    """The physical handoff failed. Do not send another action."""


class ObservedBackbone:
    """Check that GR00T consumes the current camera and joint samples."""

    def __init__(self, model):
        self.model = model
        self.calls = []
        self.expected = None

    def build(self, images, raw):
        require(self.expected is not None, "feature request outside observation")
        tick, obs = self.expected
        require(set(images) == set(CAMS), "unexpected camera keys")
        for name in CAMS:
            require(np.array_equal(images[name], obs[name][None]), "stale image " + name)
        require(np.array_equal(raw.detach().cpu().numpy(), obs["joint_pos"][None]), "stale joints")
        self.calls.append(dict(tick=tick, camera_sha256=[digest(obs[k]) for k in CAMS],
                               state_sha256=digest(obs["joint_pos"])))
        return self.model.build(images, raw)


def construct(variant, backbone, anchor, previous, measured, gate):
    # The policy's clock origin is the newly observed sponge close. No
    # pre-grasp step count, source observations or source commands are passed.
    if variant=="after":
        from hybrid_wipe_v3 import LiveWipe
        return LiveWipe(backbone,anchor,0,previous,measured,gate=gate,prealign=True,order=())
    if variant in ("tilt","light","deep","swing","flex","retain","steady","combined","corridor","edge","incline","reach","offset","tight","probe","soft","adaptive","pressure","wheel"):
        from hybrid_wipe_v3 import LiveWipe
        from feedback_wipe import install
        return install(LiveWipe(backbone,anchor,0,previous,measured,gate=gate,prealign=True),variant)
    if variant in ("park","park_early"):
        from hybrid_wipe_v3 import LiveWipe
        from hybrid_floor_park import install
        agent=LiveWipe(backbone,anchor,0,previous,measured,gate=gate,prealign=variant=="park_early")
        install(agent)
        return agent
    if variant in ("roll","roll_early"):
        from hybrid_wipe_v3 import LiveWipe
        return LiveWipe(backbone, anchor, 0, previous, measured, gate=gate,prealign=variant=="roll_early")
    if variant == "w12":
        from frontier_chain import LiveWipe
        return LiveWipe(backbone, anchor, 0, previous, measured)
    if variant == "hybrid":
        from hybrid_wipe import LiveWipe
        return LiveWipe(backbone, anchor, 0, previous, measured, gate=gate)
    if variant in ("retry", "prealign"):
        from hybrid_wipe_v2 import LiveWipe
        return LiveWipe(backbone, anchor, 0, previous, measured, gate=gate,
                        prealign=variant == "prealign")
    raise ValueError("unknown diagnostic variant")


class Diagnostic:
    def __init__(self, prefix, variant, backbone):
        from frontier_wipe import GripGate
        from hybrid_wipe import make_anchor
        self.prefix = prefix
        self.variant = variant
        self.backbone = ObservedBackbone(backbone)
        self.gate = GripGate(0)
        self.anchor = make_anchor(0)
        self.rows, self.issued, self.history = [], [], []
        self.decisions = []
        self.continuation = None
        self.follow=None
        if variant in ('tilt','light','deep','swing','flex','retain','steady','combined','corridor','edge','incline','after'):
            from feedback_late_probe import Branch
            self.follow=Branch()
        self.tick = 0

    def observe(self, obs):
        self.rows.append(tuple(np.asarray(obs[key]).copy() for key in KEYS))
        age = self.tick - MARKERS[-1]
        if age >= -STRIDE and not (self.follow and self.follow.released()):
            self.gate.observe(age, obs)

    def live_inputs(self):
        if not (self.tick == CUT and self.anchor.grips == 2 and self.anchor.first is not None
                and hasattr(self.anchor, "interior") and self.gate.retained()):
            raise Reject("current public observation does not establish a retained grip")
        if not all(x["fresh"] and x["aligned"] and .85 < x["angle"] < 1.665
                   for x in self.gate.samples[-6:]):
            raise Reject("stale or inconsistent handoff evidence")
        require(len(self.history) * STRIDE == CUT - MARKERS[-1], "wrong grip history")
        previous = [None] * (len(self.history) - 1)
        previous.append(self.issued[-1].copy())
        return previous, list(self.history)

    def predict(self, obs):
        self.observe(obs)
        t = self.tick
        if t < CUT:
            from hybrid_wipe import remember
            # Preserve all four accepted commands. Some chunks vary internally.
            chunk = self.prefix[t:t + STRIDE].copy()
            if self.follow is not None:self.follow.observe(obs,chunk)
            if t == MARKERS[0]:
                remember(self.anchor, obs)
            if t in MARKERS:
                self.anchor.observe(obs, chunk)
                # Reconstruct the same visual reference from this live run.
                if t==MARKERS[0] and SOURCE.parent.name in ('97736','100976'):
                    from hybrid_seated import Seated
                    ref=Seated(self.anchor.interior,obs)
                    if ref.center is not None:
                        delta=ref.center[:2]-self.anchor.interior[:2]
                        if np.linalg.norm(delta)<.098:
                            self.anchor.interior[:2]+=delta
                            self.anchor.first[:2]+=delta
            if t >= MARKERS[-1]:
                self.history.append((float(obs["gripper_pos"][1]), float(obs["eef_pos"][1, 2])))
        else:
            if self.continuation is None:
                previous, measured = self.live_inputs()
                self.prefix = None
                self.continuation = construct(self.variant, self.backbone, self.anchor,
                                              previous, measured, self.gate)
                print("ASSISTED TRAINING DIAGNOSTIC live handoff", t, self.variant, flush=True)
            model = self.continuation
            count = len(model.cmd)
            self.backbone.expected = (t, obs)
            try:
                later=bool(self.follow and model.done)
                chunk = self.follow.subsequent(model,obs) if later else model.predict(obs)
            finally:
                self.backbone.expected = None
            require(len(model.cmd) == count + 1 and np.array_equal(chunk, model.cmd[-1]),
                    "live policy did not produce its action chunk")
            require(t != CUT or self.backbone.calls, "missing live backbone at handoff")
            self.decisions.append(dict(tick=t, phase='downstream' if later else getattr(model, "phase", "w12"),
                                       sha256=digest(chunk)))
        require(chunk.shape == (4, 20) and chunk.dtype == np.float32 and np.isfinite(chunk).all(),
                "invalid 50 Hz command chunk")
        self.issued.append(chunk.copy())
        self.tick += STRIDE
        return chunk

    def preview_reason(self, accepted):
        require(accepted == self.tick, "accepted command count drifted")
        model = self.continuation
        if model is not None:
            if model.failed is not None:
                return getattr(model, "reason", None) or "live grip or motion failure"
            if self.follow and self.follow.failure:return self.follow.failure['reason']
            if not self.follow and getattr(model, "done", False):
                return "live withdrawal completed"
            if self.gate.samples[-1]["state"] == "lost" and not (self.follow and self.follow.released()):
                return "lost measured grip"
        return None

    def arrays(self):
        return dict(zip(ARRAYS, map(np.stack, zip(*self.rows)), strict=True))


def validation(prefix):
    """CPU-only preflight. Use the recorded observations strictly as test inputs."""
    import av
    import hybrid_diag_wipe_audit as audit
    robot, _ = audit.source_evidence(SOURCE)
    video_path, = (SOURCE / "run").rglob("right_hand_camera_rgb.mp4")
    frames = {}
    start = MARKERS[-1] - STRIDE
    with av.open(str(video_path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        video.seek(int(start / 50 / stream.time_base), stream=stream, backward=True)
        for frame in video.decode(video=0):
            tick = round(frame.pts * stream.time_base * 50)
            if tick > CUT:
                break
            if tick >= start and tick % STRIDE == 0:
                frames[tick] = frame.to_ndarray(format="rgb24")
    require(set(frames) == set(range(start, CUT + 1, STRIDE)), "incomplete wrist recording")
    driver = Diagnostic(prefix, "hybrid", None)
    if SOURCE.parent.name in ('97736','100976'):
        from feedback_seat_cache import video,cv2
        camera=video(SOURCE,MARKERS[0],'first_person')
        ok,img=camera.read()
        assert ok
        first=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        camera.release()
    for tick in range(0, CUT + 1, STRIDE):
        obs = {key: robot[name][tick // STRIDE] for key, name in zip(KEYS, ARRAYS)}
        if tick==MARKERS[0] and SOURCE.parent.name in ('97736','100976'):obs[CAMS[0]]=first
        if tick in frames:
            obs[CAMS[2]] = frames[tick]
        if tick < CUT:
            driver.predict(obs)
        else:
            driver.observe(obs)
    prior, measured = driver.live_inputs()
    require(all(p is None for p in prior[:-1]) and np.array_equal(prior[-1], prefix[-STRIDE:]),
            "handoff exposed older command history")
    require(np.array_equal(np.concatenate(driver.issued), prefix), "prefix output drift")
    require(len(measured) == len(prior) == (CUT - MARKERS[-1]) // STRIDE, "wrong handoff length")
    check = audit.preflight(SOURCE, prefix, MARKERS, driver.arrays(), driver.gate.samples)
    print(json.dumps(dict(**LABEL, preflight="passed", accepted_prefix_sha256=PREFIX_DIGEST,
                          measured=check["observed"], gate_samples=len(driver.gate.samples)),
                     default=jsonable), flush=True)


def execute(prefix, seed, variant, folder, steps, insertion=None):
    # Load the training environment before adding Isaac's own dependencies.
    from joint_features import Whole
    from hybrid_benchmark import run
    folder = folder.resolve()
    require(not folder.is_relative_to(Path("out/recheck/hybrid").resolve()),
            "keep assisted diagnostics outside autonomous records")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(folder / "TRAINING_ONLY.json", dict(**LABEL, variant=variant, steps=steps,
                                            accepted_prefix_sha256=PREFIX_DIGEST))
    print("TRAINING ONLY assisted wipe diagnostic", variant, flush=True)
    driver = Diagnostic(prefix, variant, Whole())
    if insertion:driver.follow.later.insertion=insertion
    reason = None
    try:
        # The stock local harness creates a separate scene directory and
        # terminates the simulator before returning. Only it sees the seed.
        result = run(driver, folder / "run", STRIDE, steps, rate=50, local_scene_seed=seed)
        reason = result.get("early_stop")
    except Reject as error:
        reason = str(error)
    finally:
        if driver.rows:
            np.savez(folder / "diagnostic_robot.npz", stride=STRIDE, **driver.arrays())
        if driver.issued:
            np.savez(folder / "diagnostic_commands.npz", cmd=np.concatenate(driver.issued))
        model = driver.continuation
        save(folder / "diagnostic_control.json", dict(
            **LABEL, variant=variant, gate=driver.gate.samples, decision_chunks=driver.decisions,
            downstream=driver.follow.report() if driver.follow else None,partial_surface_probe=variant=='after',
            backbone_calls=driver.backbone.calls, events=getattr(model, "events", []),
            park_events=getattr(getattr(model,"parker",None),"events",[]),
            park_log=getattr(getattr(model,"parker",None),"log",[]),
            near=getattr(getattr(model,"near",None),"log",[]),shaft_log=getattr(model, "shaft_log", []),stage_log=getattr(model, "log", []), turn_log=getattr(model, "turn_log", []),
            face_log=getattr(getattr(model, "sides", None), "faces", []),
            final_phase=getattr(model, "phase", None), failure=getattr(model, "reason", None)))
    import hybrid_diag_wipe_audit as audit
    verification = audit.evaluate(folder, SOURCE, prefix, MARKERS, np.concatenate(driver.issued),
                                  driver.arrays(), driver.gate.samples, driver.decisions,
                                  driver.backbone.calls)
    verification.update(LABEL)
    verification.update(variant=variant, stop_reason=reason,
                        usable_diagnostic=bool(verification.get("publicly_comparable")
                                               and verification.get("live_coverage")))
    save(folder / "diagnostic.json", verification)
    print("TRAINING ONLY", json.dumps(verification, default=jsonable), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("after","tilt","light","deep","swing","flex","retain","steady","combined","corridor","edge","incline","reach","offset","tight","probe","soft","adaptive","pressure","wheel","park","park_early","roll","roll_early","w12", "hybrid", "retry", "prealign"), default="hybrid")
    parser.add_argument("--output", type=Path, help="new private diagnostic directory")
    parser.add_argument("--steps", type=int, default=4200, help="total 50 Hz steps including assisted prefix")
    parser.add_argument("--preflight", action="store_true", help="offline CPU checks only")
    parser.add_argument("--source",choices=("97059","97351","97736","99876","100816","100976"),default="97059")
    args = parser.parse_args()
    choose_source(args.source)
    require(CUT < args.steps <= 45000 and args.steps % STRIDE == 0, "expected a full live chunk")
    prefix, seed = source_setup()
    if args.preflight:
        validation(prefix)
    else:
        if args.output is None:
            parser.error("live diagnostics require --output")
        execute(prefix, seed, args.variant, args.output, args.steps)


if __name__ == "__main__":
    main()
