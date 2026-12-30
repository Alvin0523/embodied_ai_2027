"""Lock the 20 development scenes and the independent final sample once.
Only the evaluator may consume these lists. No seed is a policy feature.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import secrets

import numpy as np

from generalist_audit_seeds import OUT as REFERENCE, offsets, prior_scenes

DEST = Path("out/recheck/g1/scenes")
DEV = DEST / "development.json"
FINAL = DEST / "final-sealed.json"


def freeze():
    DEST.mkdir(parents=True, exist_ok=True)
    if DEV.exists():
        document = json.loads(DEV.read_text())
        assert document["final_sha256"] == sha256(FINAL.read_bytes()).hexdigest()
        assert document["reference_sha256"] == sha256(REFERENCE.read_bytes()).hexdigest()
        return document
    if FINAL.exists():
        raise RuntimeError("Orphaned sealed sample, inspect manifest before proceeding")
    history = json.loads(REFERENCE.read_text())
    previous = history["diagnostics"]
    diagnostics = [int(s) for ids in previous.values() for s in ids]
    assert len(diagnostics) == 8
    blocked = set(prior_scenes()) | set(history["excluded_ids"]) | set(history["confirmation"])
    blocked.update(diagnostics)
    pool = [s for s in range(10001) if s not in blocked]
    # Freeze the uniform final sample before calling the initial-pose estimator.
    final = secrets.SystemRandom().sample(pool, 20)
    pool = np.asarray(sorted(set(pool) - set(final)))
    pos = np.stack([offsets(s) for s in pool])
    corners = []
    for signs in product((-1., 1.), repeat=3):
        target = np.asarray(signs) * 0.9
        idx = np.linalg.norm(pos - target, axis=1).argmin()
        corners.append(int(pool[idx]))
    pool = np.setdiff1d(pool, np.asarray(corners))
    extra = np.random.default_rng(202612290139).choice(pool, 4, replace=False).tolist()
    scenes = diagnostics + corners + extra
    assert len(scenes) == len(set(scenes)) == 20 and len(set(final + scenes)) == 40
    assert not (set(scenes + final) & set(history["confirmation"]))
    with os.fdopen(os.open(FINAL, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
        json.dump(final, out)
    data = dict(
        registered=datetime.now(timezone.utc).isoformat(),
        reference_sha256=sha256(REFERENCE.read_bytes()).hexdigest(),
        final_sha256=sha256(FINAL.read_bytes()).hexdigest(),
        original=previous,
        corners=corners,
        extra=extra,
        scenes=scenes,
        final_size=20,
        procedure="Evaluate every selected start with the same horizon. Count failures. Reserve the final sample for the frozen candidate.",
    )
    with DEV.open("x") as dst:
        json.dump(data, dst, indent=2)
    return data


if __name__ == "__main__":
    result = freeze()
    print("Development", result["scenes"])
    print("Final size", result["final_size"], "sealed digest", result["final_sha256"])
