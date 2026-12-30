"""Offline-only validation of an assisted wipe diagnostic.

Never imported by the controller. Read the source observations and simulator
events only in CPU preflight or after the new episode has stopped.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


ROBOT = "92a405e16b83ce1e57a6b934808d15bcb532d28e746c682c9a5bb9f57ba0f133"
GATE = "18fe07f419f458d5fc7ebddb5e240205088bb32eb6d26d7caa806a524b1ea9fe"
TOLERANCE = dict(max_position_m=.025, p95_position_m=.007, marker_position_m=.010,
                 marker_angle_rad=.080, marker_grip_rad=.055, handoff_position_m=.006,
                 handoff_angle_rad=.045, handoff_grip_rad=.035, handoff_joint_rms=.025,
                 wrist_center_px=4., wrist_area_fraction=.25, echo_peak=.00005)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def source_evidence(source):
    robot_sha,gate_sha=ROBOT,GATE
    if source.parent.name=='97736' and source.name=='25':
        robot_sha='2e86f88d4f4a74aa002d38b7c94061be6da7b5b93ffdafd129d07252525a571b'
        gate_sha='b9966cf5486abd0822cf7627f76b177d8735d871880e4420dca922cb9e3f0e2c'
    if source.parent.name=='99876' and source.name=='16':
        robot_sha='88d673af357fb1bd5ceb5aa81563b3b0f54992142246d4c9cb67455601e07acc'
        gate_sha='0e82f3ee0d5cf05e3bffe31863a8b726f46302fe5c0bf04c61834958b0cffc55'
    if source.parent.name=='100816' and source.name=='0':
        robot_sha='3998a4f2d13741e394353274a0497c320ae2becb74af021a11183d20682dbd55'
        gate_sha='638f675f5099a91f5652e0ae79b2b3d3831679e8afa7a2f341aa7efa1a7519d1'
    if source.parent.name=='100976' and source.name=='0':
        robot_sha='42a351638016ae64056ea6dd97d706ff30cf48d6082bff46085039f3ec45bc0a'
        gate_sha='2c86e4598da0709791996f8c596cf09a58201dfd023d2fb149458cc78a9d8d07'
    if source.parent.name=='97351':
        robot_sha='109318c3022f5ed5c355cfdb2c0d0a77a5175a916bc4ee2fdf739f945a61aa62'
        gate_sha='972128eaa070e5fdb1305097576671ed4f3998c0db7a7938ac23c8352b0ecac7'
    for name, expected in (("robot.npz", robot_sha), ("handoff.json", gate_sha)):
        require(hashlib.sha256((source / name).read_bytes()).hexdigest() == expected,
                "changed diagnostic source " + name)
    with np.load(source / "robot.npz", allow_pickle=False) as reader:
        require(int(reader["stride"]) == 4, "incorrect public sensor stride")
        robot = {k: reader[k] for k in ("q", "p", "r", "g", "prev")}
    samples=json.loads((source / "handoff.json").read_text())["gate"]
    if source.parent.name=='99876' and source.name=='16':
        # This source predates reporting the 48-tick visual docking prefix
        # in every field. Align the archived samples to the accepted actions.
        assert samples[0]['tick']==1276
        samples=[dict(x,tick=x['tick']+48) for x in samples]
    return robot,samples


def actions(folder):
    files = list(Path(folder).rglob("events.jsonl"))
    require(len(files) == 1, "expected one evaluator recording")
    raw, observations = [], []
    with files[0].open() as events:
        for line in events:
            message = json.loads(line)
            if message["type"] == "action":
                raw.append(message["values"])
            elif message["type"] == "score_point":
                observations.append((message["point"], float(message["sim_time_s"])))
    return np.asarray(raw, dtype=np.float32).reshape(-1, 20), observations


def _angular(a, b):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    cosine = np.abs((x * y).sum(axis=-1)) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1))
    return 2 * np.arccos(np.clip(cosine, 0., 1.))


def _checks(reference, live, a, b, cut, markers):
    n = cut // 4 + 1
    old = {k: np.asarray(v[:n], dtype=np.float64) for k, v in reference.items()}
    new = {k: np.asarray(live[k][:n], dtype=np.float64) for k in reference}
    require(all(new[k].shape == old[k].shape and np.isfinite(new[k]).all() for k in old),
            "incomplete or invalid prefix observations")
    ix = np.array(markers, dtype=int) // 4
    pos = np.linalg.norm(new["p"] - old["p"], axis=-1)
    rotation = _angular(new["r"], old["r"])
    grip = np.abs(new["g"] - old["g"])
    close = markers[-1]
    ref = [row for row in a if close <= row["tick"] <= cut][-6:]
    actual = [row for row in b if 0 <= row["tick"] <= cut-close][-6:]
    support = bool(len(actual) == len(ref) == 6 and all(
        x["fresh"] and x["aligned"] and x["state"] == "held" and x["detection"] is not None
        for x in ref + actual))
    if support:
        d1 = np.stack([x["detection"] for x in ref])
        d2 = np.stack([x["detection"] for x in actual])
        center = np.median(np.linalg.norm(d1[:, :2] - d2[:, :2], axis=1))
        area = np.median(np.abs(d1[:, 2] - d2[:, 2]) / d1[:, 2])
    else:
        center = area = None
    measured = dict(max_position_m=pos.max(), p95_position_m=np.percentile(pos, 95),
                    marker_position_m=pos[ix].max(), marker_angle_rad=rotation[ix].max(),
                    marker_grip_rad=grip[ix].max(), handoff_position_m=pos[-1].max(),
                    handoff_angle_rad=rotation[-1].max(), handoff_grip_rad=grip[-1].max(),
                    handoff_joint_rms=np.sqrt(np.mean((new["q"][-1] - old["q"][-1])**2)),
                    wrist_center_px=center, wrist_area_fraction=area,
                    echo_peak=np.max(np.abs(old["prev"] - new["prev"])))
    failures = [k for k, cap in TOLERANCE.items() if measured[k] is None or measured[k] > cap]
    if not support:
        failures.append("raised_grip_support")
    return dict(publicly_comparable=not failures, failures=failures, limits=TOLERANCE,
                observed=measured, samples=n, raised_grip_support=support,
                marker_ticks=markers, relative_marker_positions_m=pos[ix].tolist(),
                measured_rise_m=float(new["p"][-1, 1, 2] - new["p"][ix[-1], 1, 2]))


def preflight(source, prefix, markers, measured, samples):
    accepted, _ = actions(source / "run")
    cut = len(prefix)
    require(np.array_equal(prefix, accepted[:cut]), "source differs from accepted commands")
    ref, gate = source_evidence(source)
    check = _checks(ref, measured, gate, samples, cut, markers)
    require(check["publicly_comparable"], "reference did not pass public handoff checks")
    altered = {k: v.copy() for k, v in measured.items()}
    altered["p"][-1, 1, 0] += .030
    require(not _checks(ref, altered, gate, samples, cut, markers)["publicly_comparable"],
            "position negative control should be rejected")
    require(not _checks(ref, measured, gate, samples[:-6] + [dict(x, aligned=False) for x in samples[-6:]],
                        cut, markers)["publicly_comparable"], "alignment negative control should be rejected")
    return check


def evaluate(folder, source, prefix, markers, issued, measured, samples, decisions, feature_calls):
    cut = len(prefix)
    original, _ = actions(source / "run")
    require(np.array_equal(original[:cut], prefix), "source command mismatch")
    sent, events = actions(folder / "run")
    n = len(sent)
    require(n <= len(issued) and len(issued) - n < 4, "incomplete accepted command log")
    require(np.array_equal(sent, issued[:n]), "logged action differs from model output")
    require(np.array_equal(sent[:cut], prefix[:n]), "accepted prefix mismatch")
    result = dict(accepted_steps=n, prefix_equal=bool(n >= cut), accepted_sha256=digest(sent),
                  branch_steps=max(0, n - cut), release_tick=cut, policy_calls=len(decisions),
                  fresh_backbone_calls=len(feature_calls), publicly_comparable=False,
                  experimental_only=True, eligible_for_autonomous_metrics=False)
    if n < cut or len(measured["q"]) < cut // 4 + 1:
        result.update(reason="stopped before handoff")
        return result
    ref, gate = source_evidence(source)
    check = _checks(ref, measured, gate, samples, cut, markers)
    result.update(check)
    if n == cut:
        result.update(reason="no accepted live continuation")
        return result
    require([item["tick"] for item in decisions] == list(range(cut, n, 4)),
            "model call coverage mismatch")
    require(feature_calls and feature_calls[0]["tick"] == cut, "missing live backbone call at handoff")
    for item in decisions:
        start = item["tick"]
        require(item["sha256"] == digest(issued[start:start+4]), "post-release chunk mismatch")
    result["live_coverage"] = True
    result["post_release_sha256"] = digest(sent[cut:])
    stop = min(n, len(original))
    if stop > cut:
        different = np.flatnonzero(np.any(np.abs(original[cut:stop] - sent[cut:stop]) > 1e-6, axis=1))
        result["first_departure_from_source"] = cut + int(different[0]) if len(different) else None
    # Physical comparability is independent of the simulator's evaluation record.
    after = []
    by_tick = {row["tick"] + markers[-1]: row for row in samples}
    for name, seconds in events:
        if not name.startswith("4b_wipe_") or seconds * 50 < cut:
            continue
        center = int(round(seconds * 50 / 4.)) * 4
        rows = [by_tick.get(i) for i in range(center - 24, center + 25, 4)]
        support = sum(bool(x and x["fresh"] and x["aligned"] and .85 < x["angle"] < 1.665)
                      for x in rows)
        after.append(dict(contact=name, simulator_seconds=seconds, aligned_loaded=support,
                          window=13, complete_support=support == 13))
    result["offline_contacts"] = after
    result["fresh_at_end"] = bool(len(samples) >= 6 and all(
        row["state"] == "held" and row["fresh"] and row["aligned"] for row in samples[-6:]))
    return result
