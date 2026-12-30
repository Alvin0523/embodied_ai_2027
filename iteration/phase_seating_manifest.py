"""Build offline seating labels from public local trials, without running any policies.

Run python3 -B iteration/phase_seating_manifest.py from the project. The split is
by scene, including every replay of every release. Only camera frames through
the feature cutoff are model inputs. IDs, scores and geometry are audit data.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIRM = Path("out/approach-study/confirm")
PACK = Path("out/recheck/packing-loop")
DEST = Path("out/recheck/phase-review/seat-manifest.json")
POINT = "3_part_in_box_stable"
HZ = 50
WINDOW = HZ * 2


def read(path):
    return json.loads((ROOT / path).read_text())


def geometry(path, tick, result):
    """Measure dwell independently of point timing, including early-credit cases."""
    trace = [json.loads(line) for line in (ROOT / path).read_text().splitlines()]
    samples = [s for s in trace if s[0] > tick]
    assert len(samples) == result["samples"] >= WINDOW
    assert all(s[0] == tick + i and s[1] == 1 / HZ
               for i, s in enumerate(samples, 1))
    run = best = 0
    at_two = None
    for i, s in enumerate(samples, 1):
        # packing_observe.py records prerequisite, inside and speed separately.
        run = run + 1 if s[6] and s[7] and s[5] <= .05 else 0
        best = max(run, best)
        if i == WINDOW:
            at_two = run >= HZ
    assert best / HZ == result["hold"]
    return dict(trace=str(path), longest_hold_s=best / HZ,
                ever_stable=best >= HZ, stable_at_2s=at_two,
                stable_at_end=run >= HZ,
                rim_clearance_mm_at_2s=round(samples[WINDOW - 1][4] * 1000, 3))


def release_row(path, batch, key, scene, tick, credit, remaining, mode=None,
                physical=None, duplicate=False):
    assisted = physical is not None
    cams = {}
    for cam in ("first_person", "right_hand"):
        videos = list((ROOT / path.parent / "run").rglob(cam + "_camera_rgb.mp4"))
        assert len(videos) == 1 and videos[0].stat().st_size > 0, path
        cams[cam] = str(videos[0].relative_to(ROOT))
    post = credit is not None and credit >= tick / HZ
    event_by_two = post and credit <= (tick + WINDOW) / HZ
    ambiguous = []
    if credit is not None and not post:
        ambiguous.append("point_before_release")
    if post and credit < (tick + HZ) / HZ:
        ambiguous.append("point_window_overlaps_release")
    if remaining <= WINDOW:
        ambiguous.append("short_horizon")
    if assisted:
        if physical["ever_stable"] != post:
            ambiguous.append("post_release_point_and_dwell_disagree")
        if physical["stable_at_2s"] != event_by_two:
            ambiguous.append("point_and_geometry_disagree_at_2s")
    # An audit reuses the source commands. Count the event only on the original.
    # Physical targets use one trace per (source, mode), never the parent frames.
    eligible = remaining > WINDOW and not duplicate
    rim = (ROOT / path.parent / "rim.npy").is_file() if not assisted else None
    return dict(batch=batch, source=key, scene=scene, fold=scene % 5,
                origin="assisted" if assisted else "autonomous", mode=mode,
                summary=str(path), cameras=cams, release_tick=tick,
                cutoff_tick=tick + WINDOW, remaining_ticks=remaining,
                rim_record=rim,
                official_event_s=credit, official_event=credit is not None,
                post_release_event=post, post_release_event_by_2s=event_by_two,
                geometry=physical, ambiguity=ambiguous, repeat=duplicate,
                eligible=dict(event_by_2s=eligible and not assisted and not ambiguous,
                              rim_event_by_2s=eligible and bool(rim) and not ambiguous,
                              geometry_at_2s=eligible and assisted))


def counts(rows):
    return dict(releases=len(rows), scenes=len({r["scene"] for r in rows}),
                sources=len({r["source"] for r in rows}),
                official_events=sum(r["official_event"] for r in rows),
                post_release_events=sum(r["post_release_event"] for r in rows),
                ambiguous=sum(bool(r["ambiguity"]) for r in rows),
                repeat=sum(r["repeat"] for r in rows),
                known_geometry=sum(r["geometry"] is not None for r in rows),
                stable_at_2s=sum(r["geometry"]["stable_at_2s"] for r in rows if r["geometry"]),
                event_eligible=sum(r["eligible"]["event_by_2s"] for r in rows),
                rim_event_eligible=sum(r["eligible"]["rim_event_by_2s"] for r in rows),
                geometry_eligible=sum(r["eligible"]["geometry_at_2s"] for r in rows))


def build():
    source, batches = {}, {}
    for number in range(14, 69):
        batch = f"C{number}"
        stage = CONFIRM / ("guarded" + batch)
        plan = stage.with_suffix(".json")
        if not (ROOT / plan).exists():
            assert not list((ROOT / stage).glob("*/summary.json"))
            batches[batch] = None
            continue
        expected = read(plan)
        seen = set()
        for p in sorted((ROOT / stage).glob("*/summary.json")):
            path = p.relative_to(ROOT)
            r = read(path)
            i = r["k"]
            assert i not in seen and r["stage"] == stage.name and not r.get("assisted")
            assert expected[i]["scene_seed"] == r["scene_seed"]
            assert r["steps"] == r["limit"] or r["complete"]
            seen.add(i)
            t = r.get("release_tick")
            if t is not None:
                key = f"{batch}-{i}"
                source[key] = release_row(path, batch, key, r["scene_seed"], t,
                                          r["scores"].get(POINT), r["steps"] - t)
        assert seen == set(range(len(expected))), f"{batch} incomplete; rerun after export"
        batches[batch] = len(seen)

    assisted, seen = [], set()
    planned, found = set(), set()
    for batch in ("A15", "A15R", "A16", "A17", "A18"):
        group = "A15" if batch == "A15R" else batch
        for item in read(PACK / batch / "plan.json"):
            planned.add((group, item["key"], item["mode"]))
        for p in sorted((ROOT / PACK / batch).glob("*/result.json")):
            path = p.relative_to(ROOT)
            r = read(path)
            pair = r["key"], r["mode"]
            assert (group, *pair) not in found
            found.add((group, *pair))
            parent = source[r["key"]]
            assert r["seed"] == parent["scene"] and r["original"] == parent["post_release_event"]
            t = round(r["release"] * HZ)
            g = geometry(path.with_name("packing.jsonl"), t, r)
            row = release_row(path, batch, r["key"], r["seed"], t, r["credit"],
                              r["samples"], r["mode"], g, pair in seen)
            assert row["post_release_event"] == r["placement"]
            assisted.append(row)
            seen.add(pair)

    assert found == planned, "Missing or unexpected assisted releases"
    autonomous = list(source.values())
    rows = autonomous + assisted
    assert all(r["fold"] == source[r["source"]]["fold"] for r in rows)
    return dict(schema=1, hz=HZ, cutoff_after_release_ticks=WINDOW,
                split="Scene modulo 5. Validate on fold k and fit on all others. Offline analysis only.",
                masks="Use eligible flags after splitting. Event is a weak official label. "
                      "Geometry is a separate replay target even for early points. "
                      "Never use IDs, geometry, masks, or point timing as features.",
                counts=dict(autonomous=counts(autonomous), assisted=counts(assisted)),
                autonomous_trials=batches, total_autonomous_trials=sum(n or 0 for n in batches.values()),
                by_batch={k: counts([r for r in rows if r["batch"] == k])
                          for k in sorted(set(batches) | {r["batch"] for r in assisted})},
                by_fold={k: counts([r for r in rows if r["fold"] == k]) for k in range(5)},
                releases=rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep validation active")
    manifest = build()
    dst = ROOT / DEST
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(DEST, json.dumps(manifest["counts"], indent=2))
