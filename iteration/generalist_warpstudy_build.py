"""Build matched TRAIN-only SE(2) examples. CPU and no environment stepping.

For small local checks use --check. Full runs are finite Slurm jobs. All output
is kept in a new warpstudy-* directory. The pair reader imports only torch.
"""
import argparse
import json
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from generalist_odopublic_verified import SOURCE, DEST, PIN as VERIFIED
from generalist_odopublic_train_data import table
from generalist_codec_recover_snapshot import Overlay, PILOT, RECOVERY, PRIOR
from generalist_codec_expand_sources import h5py, read, load, allowed, ROOT as DATA
from generalist_codec_sync_data import published, emit, npdigest
from generalist_codec_audit import normstats, CHECK
from generalist_trajectory_data import files
from generalist_trajectory_codec import T
from generalist_codec_tracks import odometry
from generalist_codec import encode, previous, accepted, wheel_coordinates, wheel_commands
from generalist_data import history, LAGS, WIDTH
from generalist_odopublic_codec import reading, sequence
from geometry import fk, mat, quat
from generalist_warpstudy import ROOT, PIN, FORMAT, COMMON, PAIRED, Bank, sha
from generalist_warpstudy_motion import (MIN_TICKS, MAX_TICKS, HZ, GAP, WHEEL, LIMIT,
    measure_bounds, hand_tracks, clearance, zmat, counterfactual, residual_check)

COARSE = DATA/"targets-v1"
COARSE_PIN = "04699ba68782f9c5fc1f3cd46f4b2c30a8e56ecfd48dda37bbef7374696238dc"
PUB_PIN = "52ea0152e4eb39013ea6fb4684d3cd0559c571b525e26ca1df60db71dfcb3d62"
SEED = 271828
N = MAX_TICKS+49
L = (4, 16, 48)
FIELDS = (0,)+LAGS
CPU = {}


def top(t):
    t = torch.as_tensor(t)
    return float(t.abs().max())


def check(x, y, eps=2.e-6):
    assert x.shape == y.shape, (x.shape, y.shape)
    err = top(x-y)
    assert err < eps, (err, eps)
    return err


def initialize(bounds, output):
    torch.set_num_threads(1)
    ds = Overlay([PILOT, RECOVERY, RECOVERY/"retry"])
    assert VERIFIED == PIN == sha(SOURCE/"index.json")
    assert sha(DEST/"index.json") == PUB_PIN and sha(COARSE/"index.json") == COARSE_PIN
    assert sha(DATA/"sync-v15/index.json") == PRIOR["sync"] and allowed(output)
    def records(path):
        return {r["episode"]: r for r in read(path/"index.json")["records"]}
    rec = records(SOURCE)
    pub = table()
    old = records(DATA/"sync-v15")
    coarse = records(COARSE)
    assert set(rec) == set(pub) == set(ds.rows) == set(ds.available())
    assert len(rec) == 802 and len(old) == 732 and len(coarse) == 216
    assert set(old) < set(rec) and set(coarse) == set(ds.old)
    assert all(rec[i]["action_hash"] == r["action_hash"] and
               rec[i]["ix_sha256"] == r["ix_sha256"] for i, r in old.items())
    cache = {i: [] for i in rec}
    for row, view, meta, name in files(list(ds.rows.values()), ("dense", "edges", "approach")):
        cache[int(row["episode"])].append((view, meta, name))
    s = normstats()
    lo, hi = (torch.tensor(s["observation.state."+k], dtype=torch.float32) for k in ("min", "max"))
    CPU.update(ds=ds, rec=rec, pub=pub, coarse=coarse, cache=cache, lo=lo, hi=hi,
               output=output, bounds=bounds)


def sensor_state(q):
    lo, hi = CPU["lo"], CPU["hi"]
    z = torch.where(lo == hi, 0., 2*(q-lo)/(hi-lo)-1).clamp(-1, 1)
    return torch.nn.functional.pad(z, (0, 132-77))


def get_source(i):
    ds = CPU["ds"]
    r = CPU["rec"][i]
    name = f"{i:03}.pt"
    path = SOURCE/"train"/name
    public = DEST/"train"/name
    assert sha(path) == r["sha256"] and sha(public) == CPU["pub"][i]["sha256"]
    s, p = load(path), load(public)
    old = load(T/"train"/name)
    assert s["measured"] and tuple(s["leads"]) == tuple(range(1, 17))
    assert torch.equal(s["ix"], p["ix"]) and npdigest(s["ix"].numpy()) == r["ix_sha256"]
    world = old
    if i in CPU["coarse"]:
        f = COARSE/"train"/name
        assert sha(f) == CPU["coarse"][i]["sha256"]
        world = load(f)
    for record in (s, p, old, world, r, CPU["pub"][i]):
        assert record["episode"] == i and record["split"] == "train"
        assert record["action_hash"] == ds.rows[i]["action_hash"]
    assert tuple(world["leads"]) == L
    raw, source = ds.raw(i)
    assert source == r["source"]
    path, ref, again = ds.source(i, verify=False)
    assert source == again
    with h5py.File(path, "r") as f:
        j = ref["offset"]
        a = torch.from_numpy(f["data/demo_0/actions"][j:j+N])
    assert a.shape == (N, 20)
    q, wrist, orientation = [torch.from_numpy(raw[k][:N]) for k in ("q", "wrist", "orientation")]
    # All transforms are derived from public fields. Truth only checks the derivation.
    now, pos, rot = reading(q, wrist, orientation, check=True)
    b = pos.double().mean(1).numpy()
    B = Rotation.from_matrix(rot.double().mean(1).numpy()).as_matrix()
    truth = torch.from_numpy(raw["root"][:N])
    e1 = check(pos, truth[:, None, :3].expand_as(pos), 2.e-5)
    e2 = check(rot, mat(truth[:, None, 3:]).expand_as(rot), 2.e-5)
    assert torch.equal(previous(a, torch.arange(N)), old["feedback"][:N])
    return dict(raw=raw, q=q, wrist=wrist, orientation=orientation, pos=b, rot=B,
                a=a, sync=s, public=p, world=world, measured=i in CPU["coarse"],
                root_check=max(e1, e2), reference=old)


def free_prefix(source):
    raw = source["raw"]
    a = source["a"].numpy()
    b, B = source["pos"][:MAX_TICKS+1], source["rot"][:MAX_TICKS+1]
    hand = hand_tracks(raw, a, b, B)
    gaps = clearance(hand, b, b, zmat(np.zeros(len(b))), CPU["bounds"])
    # Check the nominal approach as a continuous prefix. End before any hinge
    # motion, grip command, missing fixture, or incursion into the safety margin.
    j = np.arange(len(b))
    fixture = raw["fixture"][j]
    bad = (abs(raw["angle"][j]) > .001) | (~raw["fixture_valid"][j])
    bad |= (a[j, 14:16] <= 0).any(1)
    bad |= np.max(abs(raw["q"][j][:, [65, 69]]), axis=1) > .08
    nominal = np.array([-.5224076032, -.2583825187, .9883208702])
    bad |= abs(fixture[:, :3]-nominal).max(1) > .001
    bad |= abs(fixture[:, 3:6]).max(1) > .0005
    bad[:-1] |= gaps < GAP
    first = np.flatnonzero(bad)
    n = int(first[0]-6) if len(first) else MAX_TICKS
    if n < MIN_TICKS:
        return None
    v = (a[:n, 16:] @ WHEEL.T/4)[:, :3]
    if np.linalg.norm(v[:, :2], axis=1).max() < .1:
        return None
    return n, hand, float(gaps[:n].min()), v


def variants(source, free, rng):
    n, hand, _, v = free
    p, B = source["pos"][:n+1], source["rot"][:n+1]
    baseline = residual_check(p, B, v)
    zero = counterfactual(p, B, v, np.zeros(3))
    assert np.array_equal(zero[0], p) and np.array_equal(zero[2], v) and not zero[1].any()
    # Keep mirror pairs together to avoid teaching only one sign of feasible
    # correction when one lateral command is close to saturation.
    for k in range(24):
        scale = 1. if k < 16 else .45
        step = rng.uniform(-1., 1., size=3)*np.array([.10, .10, np.pi/18])*scale
        if np.linalg.norm(step) < .025:
            continue
        results = []
        for sign in (-1., 1.):
            shift = sign*step
            solved = counterfactual(p, B, v, shift)
            if solved is None:
                break
            b, angle, u = solved
            turn = zmat(angle)
            gaps = clearance(hand, p, b, turn, CPU["bounds"])
            if gaps.min() < GAP:
                break
            err = check(residual_check(b, turn @ B, u), baseline, 1.e-7)
            check(b[-1], p[-1], 1.e-9)
            check(u[-1], v[-1], 1.e-9)
            check(b[0, :2]-p[0, :2], shift[:2], 1.e-9)
            assert abs(angle[0]-shift[2]) < 1.e-10 and angle[-1] == 0.
            results.append((b, turn, u, dict(shift=shift.tolist(), gap=float(gaps.min()),
                    residual=err, attempts=k+1, correction_peak=abs(u-v).max(0).tolist())))
        if len(results) == 2:
            return results
    return []


def transformed(src, change):
    """Relabel the full causal prefix, including previous actions and wheel feedback."""
    b, turn, u, metrics = change
    n = len(u)
    q, a, w, r = (src[k].clone() for k in ("q", "a", "wrist", "orientation"))
    p, B = src["pos"].copy(), src["rot"].copy()
    p[:n] = b[:n]
    B[:n] = turn[:n] @ B[:n]
    w[:n] = torch.from_numpy(b[:n, None] + np.einsum("nij,nhj->nhi", turn[:n],
                                 w[:n].double().numpy()-src["pos"][:n, None])).float()
    r[:n] = quat(torch.tensor(turn[:n, None]) @ mat(r[:n].double())).float()
    old = wheel_coordinates(a[:n, 16:].double())
    new = torch.from_numpy(u)
    # Preserve the fourth (unobserved) wheel projection and exact endpoints.
    delta = wheel_commands(torch.cat((new-old[:, :3], torch.zeros(n, 1, dtype=torch.float64)), 1))
    a[:n, 16:] = (a[:n, 16:].double()+delta).float()
    # Driven wheels have a 0.01 command gain. Integrate only the change and
    # retain the recorded tracking residual. Passive roller slip is unmodelled.
    q[1:, 1:5] += ((a[:, 16:]-src["a"][:, 16:]).double().cumsum(0)*(.01/HZ))[:-1].float()
    code = wheel_coordinates(a[:n, 16:])
    check(code[:, :3].double(), new, 1.e-6)
    check(code[:, 3].double(), old[:, 3], 1.e-6)
    assert torch.equal(a[:, :16], src["a"][:, :16])
    assert torch.equal(a[n-1:], src["a"][n-1:]) and torch.equal(a[0], src["a"][0])
    assert torch.equal(q[:, 5:], src["q"][:, 5:]) and torch.equal(q[:, 0], src["q"][:, 0])
    assert torch.equal(q[0], src["q"][0])
    assert torch.equal(w[n:], src["wrist"][n:]) and torch.equal(r[n:], src["orientation"][n:])
    physical = accepted(a[:n])[:, 16:].double().numpy()
    nominal = accepted(src["a"][:n])[:, 16:].double().numpy()
    err = check(residual_check(p[:n+1], B[:n+1], physical),
                residual_check(src["pos"][:n+1], src["rot"][:n+1], nominal), 2.e-6)
    stick = (physical[1:]-.9*physical[:-1])/.1
    assert (abs(physical) <= LIMIT+1.e-6).all() and (abs(stick) <= LIMIT+4.e-5).all()
    metrics.update(roundtrip=err, peak=abs(physical).max(0).tolist(), input_peak=abs(stick).max(0).tolist())
    return dict(q=q, a=a, wrist=w, orientation=r, pos=p, rot=B, measured=src["measured"])

def displacement(p, R, xyz, t, j):
    change = R[t, None].transpose(-1, -2)
    wrists = torch.einsum("nlij,nlhj->nlhi", change, xyz[j]-xyz[t, None])
    base = (change @ (p[j]-p[t, None])[..., None])[..., 0]
    theta = change @ R[j]
    yaw = torch.atan2(theta[..., 1, 0], theta[..., 0, 0])
    return wrists.flatten(2).float(), base[..., :2].float(), yaw[..., None].float()


def labels(source, t):
    q, a = source["q"], source["a"]
    p, R = torch.from_numpy(source["pos"]), torch.from_numpy(source["rot"])
    measured = source["wrist"].double()
    dense = t[:, None]+torch.arange(1, 17)
    delta, _, _ = displacement(p, R, measured, t, dense)
    j = t[:, None]+torch.tensor(L)
    assert j.max() < len(a)
    if not source["measured"]:
        # Match generalist_trajectory_data.pack for episodes without the
        # spatial attachment. Its coarse teacher uses integrated commands.
        R, p = odometry(a)
        local = fk(q)[:, 0, :, :3, 3].double()
        measured = p[:-1, None]+torch.einsum("nij,nhj->nhi", R[:-1], local)
    change, base, turn = displacement(p, R, measured, t, j)
    world = torch.cat((change, base, turn, -a[j, 14:16]), 2)
    return world, delta


def pair_fields(src, t):
    q, a = src["q"], src["a"]
    context = history(q, a, t)
    feedback = previous(a, t)
    target = encode(a[t[:, None]+torch.arange(16)])
    odom, rows, base, rot = sequence(q, src["wrist"], src["orientation"], t)
    e1 = check(base.double(), torch.from_numpy(src["pos"])[rows, None].expand_as(base), 2.e-5)
    e2 = check(rot.double(), torch.from_numpy(src["rot"])[rows, None].expand_as(rot), 2.e-5)
    # Independently unwind every lag and compare to the underlying past
    # measurements. The reset path repeats row 0 and has zero prior command.
    x = context.unflatten(1, (len(FIELDS), WIDTH))
    y = odom.unflatten(1, (len(FIELDS), 10))
    recovered = torch.cat((x[:, :1], x[:, :1]-x[:, 1:]), 1)
    truth = torch.cat((y[:, :1], y[:, :1]-y[:, 1:]), 1)
    index = (t[:, None]-torch.tensor(FIELDS)).clamp_min(0)
    expected = torch.cat((torch.zeros(1, 3), accepted(a)[:, 16:]), 0)
    check(recovered[:, :, 18:95], q[index], 1.e-5)
    check(recovered[:, :, 95:98], expected[index], 1.e-6)
    computed = fk(q)[:, 0]
    check(recovered[:, :, :6], computed[index, :, :3, 3].flatten(2))
    check(recovered[:, :, 6:18], computed[index, :, :2, :3].flatten(2))
    check(truth[:, :, 4:], src["wrist"][index].flatten(2))
    odom_pose = torch.cat((torch.tensor(src["pos"][:, :2]), torch.tensor(src["rot"][:, :2, 0])), 1)
    check(truth[:, :, :4].double(), odom_pose[index], 2.e-5)
    assert torch.equal(feedback[:, 16:], context[:, 95:98])
    assert not feedback[t == 0].any() and not context[t == 0, WIDTH:].any()
    assert not odom[t == 0, 10:].any()
    future, delta = labels(src, t)
    output = dict(state=sensor_state(q[t]), context=context, target=target, feedback=feedback,
                  odometry=odom, future=future, delta=delta)
    assert set(output) == PAIRED and all(v.isfinite().all() for v in output.values())
    return output, max(e1, e2)


def compare_cache(i, src, t, values):
    sync, public = src["sync"], src["public"]
    j = torch.searchsorted(sync["ix"], t)
    assert torch.equal(sync["ix"][j], t) and sync["mask"][j].all()
    assert torch.equal(public["ix"][j], t)
    check(values["odometry"], public["features"][j])
    check(values["delta"], sync["delta"][j], 2.e-5)
    assert src["world"]["mask"][t].all()
    check(values["future"], src["world"]["world"][t], 2.e-5)
    check(values["context"][:, :6], sync["origin"][j])
    check(values["feedback"], src["reference"]["feedback"][t])
    # Use the exact reference tensors on controls, including their precision.
    values["delta"] = sync["delta"][j]
    values["future"] = src["world"]["world"][t]
    values["odometry"] = public["features"][j]
    layout = None
    covered = torch.zeros(len(t), dtype=torch.int32)
    for view, path, _ in CPU["cache"][i]:
        meta = load(path)
        ix = meta["ix"]
        assert not meta["dev"].any() and (meta["episode"] == i).all()
        pos = torch.searchsorted(ix, t).clamp_max(len(ix)-1)
        idx, = torch.where(ix[pos] == t)
        if not len(idx):
            continue
        k = pos[idx]
        v = load(view)
        assert torch.equal(ix, v["ix"]) and torch.equal(v["episode"], meta["episode"])
        assert (v["image"][k].sum(1) == 192).all()
        if layout is None:
            layout = {a: v[a][k[0]].clone() for a in ("image", "att")}
        for name in layout:
            assert torch.equal(v[name][k], layout[name].expand(len(k), -1))
        check(v["state"][k], values["state"][idx])
        assert torch.equal(v["raw"][k], src["q"][t[idx]])
        assert torch.equal(v["y"][k], src["a"][t[idx, None]+torch.arange(16)])
        for name in ("target", "context"):
            check(meta[name][k], values[name][idx])
        assert not meta["edge"][k].any()
        covered[idx] += 1
    assert (covered == 1).all(), (i, t, covered)
    return layout


def build(i):
    assert allowed(CPU["output"]) and allowed(DATA.parent/"generalist")
    rng = np.random.default_rng([SEED, i])
    src = get_source(i)
    rec = CPU["rec"][i]
    info = dict(episode=i, split="train", action_hash=rec["action_hash"], pairs=0,
                root_error=src["root_check"], batch=CPU["ds"].rows[i]["batch"])
    free = free_prefix(src)
    if free is None:
        return dict(info, reason="no_clear_drive"), None
    n, _, gap, _ = free
    changes = variants(src, free, rng)
    if not changes:
        return dict(info, reason="no_feasible_mirror", ticks=n, gap=gap), None
    t = src["sync"]["ix"]
    t = t[t+16 <= n].long()
    if len(t) > 16:
        t = t[torch.linspace(0, len(t)-1, 16).round().long()]
    assert len(t) >= 2 and t[0] == 0 and t.diff().min() >= 1
    base, err = pair_fields(src, t)
    layout = compare_cache(i, src, t, base)
    altered = []
    for change in changes:
        d = transformed(src, change)
        variant, drift = pair_fields(d, t)
        change[3]["kinematic"] = drift
        # Every wrist and signed grip target, including all 16 leads.
        assert torch.equal(base["target"][:, :, :18], variant["target"][:, :, :18])
        assert torch.equal(base["target"][:, :, 21:23], variant["target"][:, :, 21:23])
        assert torch.equal(base["feedback"][:, :16], variant["feedback"][:, :16])
        check(base["target"][:, :, 23], variant["target"][:, :, 23], 1.e-6)
        assert torch.equal(base["future"][:, :, 9:], variant["future"][:, :, 9:])
        assert torch.equal(base["context"][:, :6], variant["context"][:, :6])
        assert torch.equal(base["state"][:, 5:], variant["state"][:, 5:])
        check(base["context"].reshape(len(t), 5, 98)[:, :, :18],
              variant["context"].reshape(len(t), 5, 98)[:, :, :18])
        assert (base["target"][:, :, 18:21]-variant["target"][:, :, 18:21]).abs().max() > 1.e-5
        altered.append(variant)
    nrows = len(t)*len(changes)
    shared = dict(episode=torch.full((nrows,), i, dtype=torch.long), ix=t.repeat(len(changes)),
                  edge=torch.zeros(nrows, dtype=torch.bool), has_odo=torch.ones(nrows, dtype=torch.bool),
                  valid=torch.ones(nrows, 3, dtype=torch.bool),
                  # The optional dense branch was trained on physically measured
                  # supervision only. Do not declare surrogate poses measured.
                  delta_mask=torch.zeros(nrows, 16, dtype=torch.bool))
    pairs = {k: torch.stack((torch.cat([base[k]]*len(changes)), torch.cat([v[k] for v in altered])))
             for k in sorted(PAIRED)}
    assert set(shared) == COMMON
    return dict(info, pairs=nrows, reason="accepted", ticks=n, gap=gap, control_error=err,
                mirrored=[c[3] for c in changes], queries=t.tolist()), dict(common=shared, paired=pairs, layout=layout)


def join(items):
    layout = items[0]["layout"]
    assert all(torch.equal(d["layout"][name], layout[name]) for d in items for name in layout)
    shared = {k: torch.cat([d["common"][k] for d in items]) for k in sorted(COMMON)}
    pairs = {k: torch.cat([d["paired"][k] for d in items], 1) for k in sorted(PAIRED)}
    return dict(common=shared, paired=pairs, layout=layout)


def test_reader(output):
    bank = Bank(output)
    ids = torch.tensor([0, len(bank)//3, len(bank)-1])
    at = torch.tensor([1, 3, 4])
    template = dict(bank.common, **{k: v[0] for k, v in bank.paired.items()})
    d = {k: v[:6].clone() for k, v in template.items()}
    d.update(vl=torch.ones(6, 231, 2048, dtype=torch.bfloat16), observed=torch.ones(6, 3, dtype=torch.bool),
             interactive=torch.ones(6, 3, 30), spatial=torch.ones(6, 3),
             adjacent=torch.tensor(True), aug={"base": torch.ones(2, 3)})
    d.update({k: v.expand(6, -1).clone() for k, v in bank.layout.items()})
    for mode in (False, True):
        z = {k: v.clone() if torch.is_tensor(v) else v for k, v in d.items()}
        assert bank.substitute(z, at, ids, warped=mode) is z
        for key, x in z.items():
            if key in ("adjacent", "aug"):
                continue
            assert torch.equal(x[[0, 2, 5]], d[key][[0, 2, 5]])
            if key in PAIRED:
                assert torch.equal(x[at], bank.paired[key][int(mode), ids])
            if key in COMMON:
                assert torch.equal(x[at], bank.common[key][ids])
        assert not any(z[k][at].any() for k in ("vl", "spatial", "observed", "interactive"))
        assert (z["image"][at].sum(1) == 192).all() and z["att"][at].all()
        assert z["has_odo"][at].all() and z["adjacent"] and z["aug"] is d["aug"]
    for bad in ([0], [2], [1, 1], [-1], [6]):
        try:
            bank.substitute(d, bad, torch.zeros(len(bad), dtype=torch.long), warped=True)
        except ValueError:
            continue
        raise AssertionError("Should protect slots and reject duplicates")

def process(i):
    # Transfer CPU arrays as NumPy buffers to avoid accumulating mmap handles
    # or shared-memory descriptors in the long-lived parent process.
    import traceback
    try:
        report, item = build(i)
        if item is not None:
            item = {k: {x: t.numpy() for x, t in v.items()} for k, v in item.items()}
        return report, item
    except Exception:
        return dict(episode=i, reason="build_error", split="train", pairs=0,
                    traceback=traceback.format_exc()), None


def publish(folder, reports, items, bounds, check_only, start):
    from collections import Counter
    successful = [e for e in reports if e["reason"] == "accepted"]
    histogram = dict(Counter(e["reason"] for e in reports))
    totals = sum(e["pairs"] for e in reports)
    print("Outcomes", histogram, "total pairs", totals, flush=True)
    assert "build_error" not in histogram
    assert len({r["episode"] for r in reports}) == len(reports)
    assert all(r["split"] == "train" for r in reports)
    assert len(items) == len(successful) and totals > 6
    pack = join(items)
    common, paired = pack["common"], pack["paired"]
    assert all(x.shape[:2] == (2, totals) for x in paired.values())
    assert all(len(x) == totals for x in common.values())
    assert all(x.isfinite().all() for x in paired.values())
    assert torch.equal(paired["context"][:, :, 95:98], paired["feedback"][:, :, 16:19])
    assert torch.equal(paired["target"][0, ..., :18], paired["target"][1, ..., :18])
    assert torch.equal(paired["target"][0, ..., 21:23], paired["target"][1, ..., 21:23])
    assert not paired["feedback"][:, common["ix"] == 0].any()
    assert common["has_odo"].all() and not common["delta_mask"].any()
    assert common["ix"].max() <= MAX_TICKS-16
    paths = [x for item in successful for x in item["mirrored"]]
    offsets = np.array([r["shift"] for r in paths])
    assert abs(offsets[::2]+offsets[1::2]).max() == 0.
    summary = dict(episodes=len(reports), usable=len(successful),
                   by_batch=dict(Counter(e["batch"] for e in successful)),
                   rejected=histogram, pairs=totals, resets=int((common["ix"] == 0).sum()),
                   min_clearance=min([x["gap"] for x in successful]+[x["gap"] for x in paths]),
                   prefix_quantiles=np.percentile([x["ticks"] for x in successful], [0, 50, 100]),
                   offset_abs_p50_p95_max=np.percentile(abs(offsets), [50, 95, 100], axis=0),
                   max_kinematic=max(x["kinematic"] for x in paths),
                   max_measured_pose_error=max(x["root_error"] for x in reports),
                   max_velocity_residual=max(x["roundtrip"] for x in paths),
                   max_body=np.max([x["peak"] for x in paths], axis=0),
                   max_stick=np.max([x["input_peak"] for x in paths], axis=0),
                   max_body_change=np.max([x["correction_peak"] for x in paths], axis=0),
                   applied_body_delta_rms=paired["target"].diff(dim=0)[0, :, :, 18:21]
                            .square().mean((0, 1)).sqrt().tolist())
    assert summary["min_clearance"] >= GAP
    assert (summary["max_stick"] <= LIMIT+4.e-5).all()
    assert (summary["max_body"] <= LIMIT+1.e-6).all()
    assert summary["max_velocity_residual"] < 2.e-6 and summary["max_kinematic"] < 2.e-5
    if not check_only:
        assert len(reports) == 802 and len(successful) >= 100 and totals >= 1000
    assert allowed(folder)
    staging = folder/"verified-candidate"
    staging.mkdir()
    digest = published(staging/"pairs.pt", pack)
    scripts = [Path("iteration")/(x+".py") for x in (
        "generalist_warpstudy", "generalist_warpstudy_motion", "generalist_warpstudy_build",
        "generalist_odopublic_codec", "generalist_odopublic_verified", "generalist_codec",
        "generalist_data", "generalist_codec_tracks", "generalist_trajectory_data",
        "generalist_codec_recover_check", "generalist_codec_expand_sources", "geometry")]
    normfile = next(CHECK.glob("policy_preprocessor*.safetensors"))
    hashes = {str(p): sha(p) for p in scripts+[Path("iteration/kinematics.json"), normfile]}
    index = dict(format=FORMAT, source=PIN, prior=PRIOR["sync"], raw_odometry=PUB_PIN,
                 spatial_source=COARSE_PIN, split="train", verified=True, pairs=totals,
                 check_only=check_only, sha256=digest, records=reports, summary=summary,
                 seed=SEED, files=hashes, lags=LAGS, leads=L, horizon=16, bounds=bounds,
                 sensor_origin="Bilateral public q + world wrist, tool X180. Root used for checks only.",
                 checks="Both signs pass measured/commanded finger and wheel envelopes, endpoint and slew tests.",
                 masking="Same zero contextualized VL and masked camera-only supervision on both branches.",
                 limits="Geometric screening only. Passive roller and slip response are not simulated.",
                 job=os.environ.get("SLURM_JOB_ID"), wall_seconds=time.monotonic()-start)
    emit(staging/"index.json", index)
    test_reader(staging)
    for k in ("pairs.pt", "index.json"):
        assert not (folder/k).exists()
        (staging/k).replace(folder/k)
    staging.rmdir()
    print("Summary", summary, flush=True)
    print("PASS", folder, "index", sha(folder/"index.json"),
          "pairs", digest, "bytes", (folder/"pairs.pt").stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES", "")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    folder = ROOT if not args.name else DATA/args.name
    assert folder.parent == DATA and folder.name.startswith("warpstudy-")
    if args.check:
        assert folder != ROOT
    else:
        assert "SLURM_JOB_ID" in os.environ and int(os.environ["SLURM_CPUS_PER_TASK"]) == 6
        assert not os.environ.get("SLURM_JOB_GPUS")
    assert not (folder/"index.json").exists() and not (folder/"pairs.pt").exists()
    folder.mkdir(parents=True, exist_ok=True)
    assert allowed(folder) and allowed(DATA.parent/"generalist")
    bounds = measure_bounds()
    episodes = read(SOURCE/"index.json")["episodes"]
    assert len(episodes) == len(set(episodes)) == 802
    reports, items = [], []
    def collect(results):
        for record, obj in results:
            reports.append(record)
            if record["reason"] == "build_error":
                print("Failed", record["episode"], record["traceback"], flush=True)
            if obj is not None:
                items.append({k: {x: torch.from_numpy(a) for x, a in v.items()} for k, v in obj.items()})
            if len(reports)%40 == 0 or len(reports) == len(episodes):
                assert allowed(folder)
                print("Checked", len(reports), "accepted", len(items), "pairs",
                      sum(r["pairs"] for r in reports), "s", round(time.monotonic()-start, 1), flush=True)
    if args.check:
        initialize(bounds, folder)
        picks = [0, 1, 67, 183, 893] + [episodes[k] for k in (250, 480, 562, 759)]
        episodes = sorted(set(picks))
        collect(map(process, episodes))
    else:
        with ProcessPoolExecutor(max_workers=5, initializer=initialize,
                                 initargs=(bounds, folder), mp_context=mp.get_context("spawn")) as executor:
            collect(executor.map(process, episodes, chunksize=6))
    assert [r["episode"] for r in reports] == episodes
    emit(folder/"coverage.json", dict(train_only=True, records=reports))
    publish(folder, reports, items, bounds, args.check, start)


if __name__ == "__main__":
    main()
