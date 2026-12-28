"""Independent CPU checks of serialized training pairs and V17/V18 substitution."""
import json
import os
from pathlib import Path
import torch
from generalist_codec import encode, wheel_commands
from generalist_data import LAGS, WIDTH
from generalist_trajectory_data import pack, load
from generalist_odopublic_train_data import table, attach_world, PATH
from generalist_spatial_train import attach, LABELS
from generalist_codec_audit import train_rows
from generalist_warpstudy import Bank, ROOT, PAIRED, COMMON, sha

INDEX = "a961aa604faf6e6a84fc93b37ea09570100cad600189d5ff0831381a2dbd0628"


def discrepancy(a, b, tolerance=2.e-6):
    assert a.shape == b.shape
    err = float((a-b).abs().max())
    assert err < tolerance, (err, tolerance)
    return err


def overlap(bank):
    z = bank.paired
    c = bank.common
    # Reconstruct the row order from the index, keeping mirrored paths distinct.
    curve, all_ticks, episodes, mirror = [], [], [], []
    prev, curr = [], []
    for record in bank.meta["records"]:
        if not record["pairs"]:
            continue
        ticks = record["queries"]
        offset, n = len(curve), len(ticks)
        assert record["pairs"] == 2*n
        for k in range(2):
            curve.extend([len(mirror)*2+k]*n)
            all_ticks.extend(ticks)
            episodes.extend([record["episode"]]*n)
            first = offset+k*n
            prev.extend(range(first, first+n-1))
            curr.extend(range(first+1, first+n))
        mirror.extend(zip(range(offset, offset+n), range(offset+n, offset+2*n)))
    assert torch.equal(c["ix"], torch.tensor(all_ticks))
    assert torch.equal(c["episode"], torch.tensor(episodes))
    left, right = torch.tensor(mirror).T
    for k in PAIRED:
        assert torch.equal(z[k][0, left], z[k][0, right])
    # A pair's signed reset is balanced around the observed pose, including yaw.
    odo = z["odometry"]
    reset = (c["ix"][left] == 0)
    L, R = left[reset], right[reset]
    center = discrepancy(odo[1, L, :2]+odo[1, R, :2], 2*odo[0, L, :2], 8.e-6)
    yaw = torch.atan2(odo[..., 3], odo[..., 2])
    yaw_err = discrepancy(yaw[1, L]+yaw[1, R], 2*yaw[0, L], 8.e-6)
    lookup = {(j, x): i for i, (j, x) in enumerate(zip(curve, all_ticks))}
    assert len(lookup) == len(bank)
    lag_counts = {}
    history_max = 0.
    for k, lag in enumerate(LAGS, 1):
        use = [(i, lookup[j, x-lag]) for i, (j, x) in enumerate(zip(curve, all_ticks))
               if (j, x-lag) in lookup]
        now, past = torch.tensor(use).T
        for key, stride in (("context", WIDTH), ("odometry", 10)):
            v = z[key].unflatten(-1, (5, stride))
            err = discrepancy(v[:, now, 0]-v[:, now, k], v[:, past, 0], 1.e-5)
            history_max = max(history_max, err)
        lag_counts[str(lag)] = len(use)
    # Independently encode feedback and compare to the previous query's
    # command at the exact same absolute time. Test every overlapping lead.
    p, t = torch.tensor(prev), torch.tensor(curr)
    spacing = c["ix"][t]-c["ix"][p]
    targets, feedback = z["target"], z["feedback"]
    checked = 0
    rolling = 0
    peak = 0.
    for distance in spacing.unique().tolist():
        if distance > 16:
            continue
        i, j = p[spacing == distance], t[spacing == distance]
        if distance < 16:
            assert torch.equal(targets[:, i, distance:], targets[:, j, :16-distance])
            checked += len(i)*(16-distance)
        a = feedback[:, j]
        wheels = wheel_commands(torch.nn.functional.pad(a[..., 16:], (0, 1)))
        code = encode(torch.cat((a[..., :16], wheels), -1))
        peak = max(peak, discrepancy(code[..., :23], targets[:, i, distance-1, :23]))
        rolling += len(i)
    assert checked > 0 and rolling > 0
    return dict(matched_resets=len(L), reset_xy_max_m=center, reset_yaw_max_rad=yaw_err,
                lag_comparisons_per_branch=lag_counts, history_max=history_max,
                overlapping_commands_per_branch=checked, previous_checks_per_branch=rolling,
                previous_code_max=peak)


def loader(bank):
    # Read a thin selection from the real VL caches. Populate public data for
    # all episode ticks before selecting the aligned subset, as in training.
    rows = {int(r["episode"]): r for r in train_rows()}
    subset = [rows[i] for i in (0, 1, 67, 893)]
    full = {}
    for r in subset:
        i = int(r["episode"])
        f = PATH/"train"/f"{i:03}.pt"
        assert sha(f) == table()[i]["sha256"]
        full[i] = load(f)["ix"]
    x = dict(episode=torch.cat([torch.full_like(t, i) for i, t in full.items()]),
             ix=torch.cat(list(full.values())))
    assert attach_world(x, subset) == len(x["ix"])
    ref = pack(subset, ("dense", "edges", "approach"), thin=24, device="cpu", check=True)
    pins = {str(LABELS/"train"/f"{r['episode']:03}.pt"): r["sha256"]
            for r in json.loads((LABELS/"index.json").read_text())["records"]}
    observed = attach(ref, subset, pins)
    idx = {(i, t): k for k, (i, t) in enumerate(zip(x["episode"].tolist(), x["ix"].tolist()))}
    actual = list(zip(ref["episode"].tolist(), ref["ix"].tolist()))
    ix = torch.tensor([idx[k] for k in actual])
    ref["odometry"] = x["odometry"][ix]
    ref["has_odo"] = x["has_odo"][ix]
    ids = {(i, t): k for k, (i, t) in enumerate(
        zip(bank.common["episode"].tolist(), bank.common["ix"].tolist()))}
    pos, rows = torch.tensor([(i, ids[key]) for i, key in enumerate(actual) if key in ids]).T
    assert len(pos) >= len(subset)
    errors = {}
    for k in ("feedback", "target", "odometry", "context", "state", "future"):
        errors[k] = discrepancy(ref[k][pos], bank.paired[k][0, rows])
    for k in ("has_odo", "episode", "ix", "edge", "valid"):
        assert torch.equal(ref[k][pos], bank.common[k][rows])
    slots = [1, 4, 5, 6]
    take = torch.arange(24)
    baseline = {k: v[take] for k, v in ref.items()}
    out = []
    for variant in (False, True):
        d = {k: v[take] for k, v in ref.items()}
        bank.substitute(d, slots, rows[:4], warped=variant)
        for k, v in d.items():
            assert torch.equal(v[[0, 2]], baseline[k][[0, 2]])
        assert torch.equal(d["context"][:, 95:98], d["feedback"][:, 16:19])
        assert not d["vl"][slots].any() and not d["observed"][slots].any()
        assert (d["image"].sum(1) == 192).all() and d["att"].all()
        assert d["has_odo"][slots].all()
        out.append(d)
    for k in ("vl", "att", "image", "valid", "observed", "episode", "ix", "has_odo"):
        assert torch.equal(out[0][k], out[1][k])
    assert not torch.equal(out[0]["odometry"], out[1]["odometry"])
    assert not torch.equal(out[0]["target"], out[1]["target"])
    return dict(episodes=list(full), pack_rows=len(actual), spatial_rows=observed,
                matched=len(pos), max_control_difference=errors)


def main():
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES", "")
    torch.set_num_threads(1)
    bank = Bank(index_hash=INDEX)
    for p, digest in bank.meta["files"].items():
        assert sha(p) == digest, p
    report = dict(split="train", index=INDEX, pairs=len(bank), overlap=overlap(bank), loader=loader(bank))
    dst = ROOT/"audit.json"
    if dst.exists():
        assert json.loads(dst.read_text()) == report
    else:
        with dst.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    print("PASS", report, flush=True)


if __name__ == "__main__":
    main()
