"""Finite offline G1 image and action checks. Never connects to an evaluator."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.chamber_schema import OBSERVATION_SCHEMA

from .actions import accepted
from .client import Session
from .g1 import CAMERAS, G1, HORIZON, TASK


def fixture(dataset=None):
    """Use one fixed image for each resolution and the same joints in every slot."""
    fields = {k: np.zeros(shape, dtype=dtype) for k, dtype, shape in OBSERVATION_SCHEMA}
    fields["eef_quat"][:, 3] = 1
    if dataset is None:
        for i, (key, (h, w, _)) in enumerate(CAMERAS.values()):
            y, x = np.ogrid[:h, :w]
            fields[key][:, :, 0] = (x + 7 * i) % 256
            fields[key][:, :, 1] = (y + 13 * i) % 256
            fields[key][:, :, 2] = ((x + y) // 2 + 43 * i) % 256
        return fields

    import pyarrow.parquet as pq
    from torchcodec.decoders import VideoDecoder

    dataset = Path(dataset)
    if json.loads((dataset / "meta/tasks.jsonl").read_text())["task"] != TASK:
        raise ValueError("instruction mismatch")
    table = pq.ParquetFile(dataset / "data/chunk-000/episode_000000.parquet")
    q = table.read(columns=["observation.state"], use_threads=False)["observation.state"][0]
    fields["joint_pos"] = np.array(q.as_py(), np.float32)
    for key, shape in CAMERAS.values():
        path = dataset / "videos/chunk-000" / f"observation.images.{key}" / "episode_000000.mp4"
        decoder = VideoDecoder(str(path), device="cpu", dimension_order="NHWC",
                               num_ffmpeg_threads=1)
        fields[key] = decoder[0].numpy().copy()
        if fields[key].shape != shape or fields[key].dtype != np.uint8:
            raise ValueError(f"unexpected TRAIN camera format for {key}")
    return fields


def _transition(source, echo, done=None):
    n = len(echo)
    ended = [i == done for i in range(n)]
    flags = [False] * n
    obs = []
    for row in echo:
        frame = {**source, "actions": row}
        obs.append(pb.Observation(**{key: arr.tobytes() for key, arr in frame.items()}))
    terminal = []
    if done is not None:
        terminal = list(obs)
        obs[done] = pb.Observation(**{key: arr.tobytes() for key, arr in source.items()})
    return pb.Transition(observations=obs,
                         terminated=ended if done is not None and done % 2 == 0 else flags,
                         truncated=ended if done is not None and done % 2 == 1 else flags,
                         final_observations=terminal)


class _Meter:
    def __init__(self, backend):
        self.backend = backend
        self.seconds = []
        self.batch = []
        self.chunks = []

    def predict(self, obs, states):
        if len(states) != len(obs["joint_pos"]):
            raise AssertionError("misaligned batch")
        for i, state in enumerate(states):
            fresh = not np.any(obs["actions"][i])
            if fresh != (not state):
                raise AssertionError("history was carried across a reset or cleared too soon")
            state["probe"] = True
        start = time.perf_counter()
        plans = self.backend.predict(obs, states)
        self.seconds.append(time.perf_counter() - start)  # predict returns CPU arrays
        self.batch.append(len(states))
        if plans.shape != (len(states), HORIZON, 20) or plans.dtype != np.float32:
            raise AssertionError("unexpected control shape or dtype")
        for item in (slice(3, 7), slice(10, 14)):
            np.testing.assert_allclose(np.linalg.norm(plans[:, :, item], axis=-1),
                                       1, rtol=0, atol=2e-6)
        accepted(plans.reshape(-1, 20))
        self.chunks.append(plans.copy())
        return plans


def exercise(backend, source, *, prefix=4):
    """Run B=1/2/4, force staggered terminations, then replan after each reset."""
    reports = []
    for n in (1, 2, 4):
        meter = _Meter(backend)
        previous = np.zeros((n, 19), dtype=np.float32)
        session = Session(meter, _transition(source, previous), prefix=prefix)
        expected = [[] for _ in range(n)]
        for step in range(n + 2):
            due = [i for i in range(n) if not expected[i]]
            calls = len(meter.batch)
            request = session.request()
            if len(meter.batch) != calls + bool(due):
                raise AssertionError("wrong replan timing")
            if due:
                if meter.batch[-1] != len(due):
                    raise AssertionError("wrong replan batch size")
                for i, chunk in zip(due, meter.chunks[-1], strict=True):
                    expected[i] = list(chunk[:prefix])
            wire = np.asarray([a.values for a in request.actions], dtype=np.float32)
            np.testing.assert_array_equal(wire, np.stack([q.pop(0) for q in expected]))
            previous = accepted(wire)
            done = step if step < n else None
            transition = _transition(source, previous, done)
            if done is not None:
                expected[done] = []
                previous[done] = 0
            session.receive(transition, advanced=True)
            np.testing.assert_array_equal(session.echo, previous)
        if meter.batch[0] != n:
            raise AssertionError("first batch must include every environment")
        reports.append({"envs": n, "replanned": meter.batch,
                        "predict_ms": [round(t * 1000, 2) for t in meter.seconds],
                        "resets": n, "actions_checked": sum(meter.batch) * HORIZON})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--prefix", type=int, default=4, choices=range(1, HORIZON + 1))
    parser.add_argument("--slot-rng", action="store_true")
    args = parser.parse_args()
    source = fixture(args.dataset)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        print("CUDA",torch.cuda.device_count(),torch.cuda.get_device_name(device),flush=True)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    backend = G1(args.checkpoint, device=args.device, seed=args.seed, steps=args.steps,
                 slot_rng=args.slot_rng)
    loaded = time.perf_counter() - start
    reports = exercise(backend, source, prefix=args.prefix)
    memory = {}
    if device.type == "cuda":
        memory = {"max_allocated": torch.cuda.max_memory_allocated(device),
                  "max_reserved": torch.cuda.max_memory_reserved(device)}
    print(json.dumps({"status": "PASS", "checkpoint": str(args.checkpoint),
                      "device": args.device, "seed": args.seed, "steps": backend.steps,
                      "slot_rng": args.slot_rng, "prefix": args.prefix,
                      "dataset": str(args.dataset) if args.dataset else "synthetic",
                      "load_seconds": round(loaded, 3), "batches": reports, **memory}),
          flush=True)


if __name__ == "__main__":
    main()
