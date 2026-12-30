"""Reindex the TRAIN-only GalBot v3 recordings for stock GR00T 83485ee.

Run from the project root with .train-env/bin/python -Bu iteration/g1_data.py.
No source dataset, split, action value or timestamp is changed. MP4s are symlinks.
Only publish the v2.1 root after complete readback, header and split checks.
"""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("out/recheck/g1-data")
DATASET = ROOT / "train-v2"
MANIFEST = Path("out/anchor-check/manifest.csv")
TRAIN_LOCK = "366722ebc0cb959a1a50f18b69b9846da3681930504d03c59cb67f3394cd6d12"
REVISION = "b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59"
N = 4_064_520
DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
Q, ACT = "observation.state", "action"
VIEWS = {
    "head": "observation.images.first_person_camera_rgb",
    "left_wrist": "observation.images.left_hand_camera_rgb",
    "right_wrist": "observation.images.right_hand_camera_rgb",
}
MODALITY = {
    "video": {name: {"original_key": src} for name, src in VIEWS.items()},
    "state": {"joint_pos": {"start": 0, "end": 77, "original_key": Q}},
    "action": {"control": {"start": 0, "end": 20, "original_key": ACT}},
    "annotation": {"human.task_description": {"original_key": "task_index"}},
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def js(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def rows():
    require(Path("pilot/revision").read_text().strip() == REVISION, "revision")
    with MANIFEST.open() as file:
        selected = [(int(r["episode"]), int(r["frames"]), r["action_hash"])
                    for r in csv.DictReader(file) if r["split"] == "train"]
    require(sha(json.dumps(selected).encode()) == TRAIN_LOCK, "unexpected TRAIN split")
    require(len(set(x[0] for x in selected)) == 802 == len(set(x[2] for x in selected)), "ids")
    require(sum(x[1] for x in selected) == N, "row count")
    ans, start = [], 0
    for index, (ep, frames, sig) in enumerate(selected):
        ans.append((index, ep, start, frames, sig))
        start += frames
    return ans


def source(row):
    i, ep, start, n, sig = row
    rec = js(Path(f"out/galbot-live/validated/{ep:03d}.json"))
    require((rec["split"], rec["episode"], rec["frames"], rec["signature"], rec["fps"])
            == ("train", ep, n, sig, 30), ep)
    location = Path(rec["path"])
    require("Roco_ChamberTask_LeRobot_v30" in location.parts, ep)
    return location


def vector(table, name, width):
    c = table[name].combine_chunks()
    require(pa.types.is_fixed_size_list(c.type) and c.type.list_size == width and
            c.type.value_type == pa.float32() and not c.null_count and not c.values.null_count, name)
    a = c.values.to_numpy().reshape(len(c), width)
    require(np.isfinite(a).all(), name)
    return a


def fingerprint(key, feature):
    item = dict(feature=key, dtype=feature["dtype"], shape=feature["shape"])
    return "sha256:" + sha(json.dumps(item, sort_keys=True, separators=(",", ":")).encode())


def prepare(row, info, task, stage, values):
    i, ep, start, n, sig = row
    path = source(row)
    own = js(path / "meta/info.json")
    require(own["codebase_version"] == "v3.0" and own["total_episodes"] == 1
            and own["fps"] == 30 and own["total_frames"] == n and own["total_tasks"] == 1, ep)
    for key, x in info["features"].items():
        y = own["features"][key]
        require(x["dtype"] == y["dtype"] and x["shape"] == y["shape"], (ep, key))
    cols = pq.ParquetFile(path / "meta/tasks.parquet").read(use_threads=False).to_pylist()
    require(cols == [task], (ep, cols))
    table = pq.ParquetFile(path / "data/chunk-000/file-000.parquet").read(use_threads=False)
    require(len(table) == n and set(table.column_names) == set(info["features"])-set(VIEWS.values()), ep)
    a, q = vector(table, ACT, 20), vector(table, Q, 77)
    require(sha(a.tobytes()) == sig, ep)
    qsig = sha(q.tobytes())
    require(np.isin(a[:, 14:16], (-1.0, 1.0)).all(), ep)
    for j in (3, 10):
        require(abs(np.linalg.norm(a[:, j:j+4], axis=1)-1).max() < 1e-5, ep)
    idx = np.arange(n, dtype=np.int64)
    ts = table["timestamp"].to_numpy()
    err = float(abs(ts*30-idx).max())
    require(err < 0.01 and np.array_equal(table["frame_index"].to_numpy(), idx), ep)
    require(np.array_equal(table["index"].to_numpy(), idx), ep)
    require(all(np.all(table[k].to_numpy() == 0) for k in ("episode_index", "task_index")), ep)
    video_bytes = 0
    for key in VIEWS.values():
        src = path / "videos" / key / "chunk-000/file-000.mp4"
        with av.open(str(src)) as media:
            s = media.streams.video[0]
            require(s.average_rate == 30 and s.frames == n and s.start_time == 0 and
                    [s.height, s.width, 3] == info["features"][key]["shape"], (ep, key))
        video_bytes += src.stat().st_size
        target = stage / VIDEO.format(episode_chunk=0, episode_index=i, video_key=key)
        target.symlink_to(os.path.relpath(src, target.parent))
        require(target.samefile(src), (ep, key))
    for key, data in (("episode_index", np.full(n, i, dtype=np.int64)), ("index", start+idx)):
        table = table.set_column(table.schema.get_field_index(key), key, pa.array(data))
    out = stage / DATA.format(episode_chunk=0, episode_index=i)
    pq.write_table(table, out, compression="zstd", compression_level=1, use_dictionary=False)
    after = pq.ParquetFile(out).read(use_threads=False)
    require(after.equals(table) and sha(vector(after, ACT, 20).tobytes()) == sig and
            sha(vector(after, Q, 77).tobytes()) == qsig, ep)
    if values is not None:
        for k, val in ((Q, q), (ACT, a), ("timestamp", ts.reshape(-1, 1))):
            values[k][start:start+n] = val
    return dict(episode_index=i, source_episode=ep, source=str(path), split="train",
                first_index=start, frames=n, action_hash=sig, state_hash=qsig, clock_error=err,
                video_bytes=video_bytes, data_bytes=out.stat().st_size, data_hash=sha(out.read_bytes()))


def statistics(values, info, pool):
    # Same reductions and schema fingerprints as gr00t/data/stats.py. Slice by
    # coordinate for low-memory exact quantiles instead of transposing all rows.
    stats = {"__fingerprints__": {}}
    for key, array in values.items():
        print("stock statistics", key, array.shape, flush=True)
        stats[key] = {k: getattr(np, k)(array, axis=0).tolist() for k in ("mean","std","min","max")}
        def quantile(j):
            return np.quantile(array[:, j].copy(), [0.01, 0.99], overwrite_input=True)
        low, high = np.array(list(pool.map(quantile, range(array.shape[1])))).T
        stats[key].update(q01=low.tolist(), q99=high.tolist())
        stats["__fingerprints__"][key] = fingerprint(key, info["features"][key])
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="stage three training records in a disposable tree")
    ap.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = ap.parse_args()
    started = monotonic()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    selected = rows()
    ROOT.mkdir(parents=True, exist_ok=True)
    if not args.check:
        require(not DATASET.exists(), "dataset already published")
    first = source(selected[0])
    info = js(first / "meta/info.json")
    task, = pq.ParquetFile(first / "meta/tasks.parquet").read(use_threads=False).to_pylist()
    require(task["task_index"] == 0 and task["task"].strip(), task)
    info.update(codebase_version="v2.1", total_episodes=802, total_frames=N, chunks_size=1000,
                total_chunks=1, total_videos=2406, splits={"train":"0:802"}, data_path=DATA,
                video_path=VIDEO)
    info.pop("data_files_size_in_mb", None)
    info.pop("video_files_size_in_mb", None)
    values = None
    if args.check:
        import tempfile
        scratch = tempfile.TemporaryDirectory(dir=ROOT)
        stage = Path(scratch.name)
        selected = [selected[0], selected[400], selected[-1]]
    else:
        stage = ROOT / f".building-{os.environ.get('SLURM_JOB_ID','local')}-{os.getpid()}"
        stage.mkdir()
        values = {k: np.empty((N, d), np.float32) for k,d in ((Q,77),(ACT,20),("timestamp",1))}
    for child in ["meta", "data/chunk-000"] + [f"videos/chunk-000/{k}" for k in VIEWS.values()]:
        (stage / child).mkdir(parents=True)
    print("staging", stage, task, len(selected), "episodes", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        work = lambda row: prepare(row, info, task, stage, values)
        results = []
        for rec in pool.map(work, selected):
            results.append(rec)
            if len(results) % 50 == 0 or args.check:
                print("verified", len(results), "through", rec["source_episode"],
                      round(monotonic()-started, 2), flush=True)
        if args.check:
            scratch.cleanup()
            return
        require(len(set(r["source"] for r in results)) == 802, "source uniqueness")
        stats = statistics(values, info, pool)
    meta = stage / "meta"
    for name, obj in (("stats", stats), ("info", info), ("modality", MODALITY)):
        write(meta / (name+".json"), obj)
    (meta / "tasks.jsonl").write_text(json.dumps(task)+"\n")
    with (meta / "episodes.jsonl").open("x") as f:
        for rec in results:
            f.write(json.dumps(dict(episode_index=rec["episode_index"], tasks=[task["task"]],
                                    length=rec["frames"]))+"\n")
    summary = dict(revision=REVISION, source_lock=TRAIN_LOCK, split="train", episodes=len(results),
                   frames=N, media_hz=30, physics_hz=50, horizon=16, videos=len(results)*3,
                   original_video_bytes=sum(r["video_bytes"] for r in results),
                   parquet_bytes=sum(r["data_bytes"] for r in results),
                   max_clock_error_frames=max(r["clock_error"] for r in results),
                   seconds=round(monotonic()-started, 2),
                   meta_sha256={p.name:sha(p.read_bytes()) for p in sorted(meta.iterdir())},
                   scripts={p:sha(Path(p).read_bytes()) for p in
                            ("iteration/g1_data.py","iteration/g1_data_modality.py")})
    write(stage / "train-index.json", dict(**summary, records=results))
    print(json.dumps(summary), flush=True)
    require(not DATASET.exists(), "dataset target became occupied")
    stage.rename(DATASET)
    print("published", DATASET.resolve(), sha((DATASET/"train-index.json").read_bytes()), flush=True)


if __name__ == "__main__":
    main()
