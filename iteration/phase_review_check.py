"""Offline wire-format audit. Does not run a model or issue robot commands."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ecm2027_sim_track"))
from phase_client import _chunk
from phase_seating_manifest import build, DEST


def prior_actions(commands):
    # ECM converts four wheels to unsmoothed base velocity and normalizes
    # both quaternions before returning the 19D previous-action observation.
    c = commands.astype(np.float64)
    for col in (3, 10):
        q = c[:, col:col+4]
        q /= np.linalg.norm(q, axis=1)[:, None]
    a, b, d, e = c[:, 16:].T
    return np.column_stack((c[:, :16], (a+b+d+e)/4, (-a+b+d-e)/4, (-a+b-d+e)/4))


def check():
    manifest = build()
    if json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n" != (ROOT / DEST).read_text():
        raise ValueError("manifest rebuild mismatch")
    records = []
    for n in (66, 67, 68):
        folder = ROOT / 'out/approach-study/confirm' / f'guardedC{n}'
        paths = sorted(folder.glob("*/summary.json"))
        assert len(paths) == 8
        for f in paths:
            d = json.loads(f.read_text())
            with np.load(f.parent / 'trace.npz') as trace, np.load(f.parent / 'robot.npz') as sensors:
                cmd = trace['cmd']
                past = sensors['prev']
                assert int(sensors['stride']) == 4 and cmd.shape == (3800, 20)
                assert past.shape == (950, 19) and not np.any(past[0])
                chunks = cmd.reshape(-1, 4, 20)
                for block in chunks:
                    np.testing.assert_array_equal(_chunk(block), block.astype(np.float32))
                expected = prior_actions(chunks[:-1, -1])
                errors = np.abs(expected - past[1:])
                assert np.isfinite(errors).all()
                records.append(dict(trial=f"C{n}-{d['k']}", chunks=len(chunks),
                                    prior_samples=len(expected), max_error=float(errors.max()),
                                    max_base_error=float(errors[:, 16:].max())))
    return dict(records=records, trials=len(records), checked_blocks=sum(x['chunks'] for x in records),
                prior_samples=sum(x['prior_samples'] for x in records),
                max_error=max(x['max_error'] for x in records),
                max_base_error=max(x['max_base_error'] for x in records))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    report = check()
    print({k:v for k,v in report.items() if k != 'records'})
    (ROOT / DEST.parent / "command-parity.json").write_text(json.dumps(report, indent=2)+"\n")
    if report['max_error'] > 1e-5:
        raise SystemExit("Prior command mismatch")
