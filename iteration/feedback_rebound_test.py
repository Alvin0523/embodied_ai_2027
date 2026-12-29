"""Regression tests for recovering visual placement confirmation."""
from pathlib import Path
import json
import numpy as np
from feedback_seat_live import Rebound


def trial(skip=None, constant=False, hide=None, delta=0.):
    p = Path("out/recheck/hybrid/whole-motion/102749/2")
    h = json.loads((p/"handoff.json").read_text())
    summary = json.loads((p/"summary.json").read_text())
    release = summary.get("policy_release_tick") or summary["release"]
    views = {x["elapsed"]: x for x in h["seat_events"]}
    frames = {x[0]-release: x for x in h["finish"]}
    check = Rebound()
    opened = ready = 0
    for original in h["seat_multiview"]:
        row = dict(original)
        u = row["elapsed"]
        if u not in frames or u > 956:
            continue
        f = frames[u]
        opened = opened + 1 if f[1] < .6 else 0
        if u == skip or not row.get("deteriorating"):
            ready = 0
            continue
        e = dict(views.get(u, {}))
        if row.get("scores") is not None:
            row["scores"] = np.clip(np.asarray(row["scores"])+delta, 0, 1)
            if constant:
                row["scores"][1] = .34
        if hide is not None:
            e[hide] = False
        stable = opened >= 12 and 0. < f[5] < 6.
        vote = check.vote(e, row, f[1], stable)
        ready = ready + 1 if vote else 0
        if ready >= 4:
            return u
    return None


def main():
    result = trial()
    assert result == 448, result
    assert trial(constant=True) is None
    assert trial(hide="edge") is None and trial(hide="centered") is None
    assert trial(delta=-.020) is None
    for lost in range(388, 449, 4):
        assert trial(skip=lost) is None
    print("First corroborated handoff", result, "ticks after release. All 16 dropped-view tests denied.")


if __name__ == "__main__":
    main()
