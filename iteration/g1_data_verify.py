"""Read-only NVIDIA dataset, vocabulary, 16x20 mask and stock processor checks on TRAIN."""
import argparse
import hashlib
import json
import os
from time import perf_counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from gr00t.data.dataset.fast_sharded_dataset import FastShardedSingleStepDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.stats import check_stats_validity
from gr00t.data.state_action.state_action_processor import StateActionProcessor
from g1_data_modality import galbot_config as cfg

ROOT = Path("out/recheck/g1-data")
D = ROOT / "train-v2"
LOCK = "5511d668af0291d5e0c746087d4a57d996046c7639072868f2519fc978ce91f6"
E = EmbodimentTag.NEW_EMBODIMENT
tag = E.value


def read_json(path):
    return json.loads(path.read_text())


def check():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--cwd", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    assert __debug__
    assert hashlib.sha256((D/"train-index.json").read_bytes()).hexdigest() == LOCK
    index = read_json(D/"train-index.json")
    assert check_stats_validity(D, ["observation.state", "action", "timestamp"])
    ds = FastShardedSingleStepDataset(dataset_path=D, embodiment_tag=E, modality_configs=cfg)
    loader = ds.episode_loader
    assert len(loader) == len(index["records"]) == 802
    assert sum(loader.episode_lengths) == 4064520
    covered = [np.zeros(n-15, dtype=np.uint8) for n in loader.episode_lengths]
    for shard in ds.sharded_episodes:
        for i, ix in shard:
            np.add.at(covered[i], ix, 1)
    assert all(np.all(count == 1) for count in covered)
    print("schedule", len(covered), sum(map(len, covered)), "starts", len(ds.sharded_episodes), "shards")
    stats = loader.get_dataset_statistics()
    norm = StateActionProcessor({tag:cfg}, {tag:stats}, use_percentiles=True,
                                clip_outliers=True, use_relative_action=True)
    for k, group in (("action", "control"), ("state", "joint_pos")):
        low, high = [np.asarray(stats[k][group][f]) for f in ("q01", "q99")]
        print(k, group, "constant channels", np.flatnonzero(low == high).tolist())
        if k == "action":
            assert np.all(low < high)
            assert (low[14:16] == -1).all() and (high[14:16] == 1).all()
    chosen = []
    for i in (0,400,801):
        rec = index["records"][i]
        assert rec["split"] == "train" and rec["episode_index"] == i
        n = rec["frames"]
        sel = [0, n//2, n-16]
        batch = ds.load_split((i,np.array(sel)))
        source = pq.ParquetFile(Path(rec["source"]) / "data/chunk-000/file-000.parquet").read()
        a, q = [source[k].combine_chunks().values.to_numpy().reshape(n, -1)
                for k in ("action", "observation.state")]
        for item, step in zip(batch, sel, strict=True):
            assert item.text == loader.tasks_map[0]
            assert np.array_equal(item.states["joint_pos"], q[step:step+1])
            assert np.array_equal(item.actions["control"], a[step:step+16])
            assert [x[0].shape for x in item.images.values()] == [(480,640,3),(224,224,3),(224,224,3)]
            norm_action = norm.apply_action(item.actions, tag, item.states)
            output = norm.unapply_action(norm_action, tag, item.states)["control"]
            p = norm.norm_params[tag]["action"]["control"]
            target = np.clip(a[step:step+16], p["min"], p["max"])
            assert np.allclose(output, target, atol=1e-6)
        print("verified", i, "source", rec["source_episode"], "steps", sel,
              "native views", list(batch[0].images))
        chosen.append(batch[0])
    if not args.data_only:
        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
        path = args.checkpoint or next(Path(".cache/hub/models--nvidia--GR00T-N1.7-3B/snapshots").iterdir())
        print("loading processor only", path)
        model_name = str(next(Path(".cache/hub/models--nvidia--Cosmos-Reason2-2B/snapshots").iterdir()).resolve())
        if args.cwd:
            fixture = ROOT/"cwd-test/nvidia"
            fixture.mkdir(parents=True, exist_ok=True)
            link = fixture/"Cosmos-Reason2-2B"
            if not link.is_symlink():
                link.symlink_to(model_name, target_is_directory=True)
            assert link.samefile(model_name)
            loader.dataset_path = D.resolve()
            path = path.resolve()
            model_name = "nvidia/Cosmos-Reason2-2B"
            os.chdir(fixture.parent)
            print("CWD", Path.cwd(), model_name, Path(model_name).resolve())
        processor = Gr00tN1d7Processor.from_pretrained(
            path, modality_configs={tag:cfg}, local_files_only=True, model_name=model_name,
            strict_action_padding_mask=True)
        processor.set_statistics({tag:stats}, override=True)
        print("processor", processor.train_image_transform)
        ds.processor = processor
        processor.train()
        for item in chosen:
            data = ds.process_split_item(item)
            print("output", {k:list(v.shape) for k,v in data.items() if hasattr(v, "shape")})
            mask = data["action_mask"].numpy()
            expected = np.zeros((40,132))
            expected[:16, :20] = 1
            assert np.array_equal(mask, expected)
            assert np.allclose(data["action"].numpy()[:16,:20],
                               norm.apply_action(item.actions,tag,item.states)["control"])
            assert data["state"].shape == (1,132)
            assert data["embodiment_id"] == 10
        grouped = processor.collator([ds.process_split_item(item) for item in chosen])
        print("collated", {k:list(v.shape) for k,v in grouped.items() if hasattr(v,"shape")})
        if args.bench:
            from gr00t.data.dataset.fast_sharded_dataset import FastShardedMixtureDataset
            mix = FastShardedMixtureDataset([ds],[1.0],processor,override_pretraining_statistics=True)
            first = mix.shard_sampling_schedule[0][1]
            ep, indices = ds.get_shard_splits(first)[0]
            t = perf_counter()
            split = ds.load_split((ep,indices))
            decode_cost = perf_counter()-t
            t = perf_counter()
            n = min(len(indices)//8,8)*8
            for i in range(0,n,8):
                processor.collator([ds.process_split_item(x) for x in split[i:i+8]])
            elapsed = perf_counter()-t
            print("benchmark", ep, len(indices), round(decode_cost,3), "decode steps/s",
                  round(len(indices)/decode_cost,2), n, round(elapsed,3), "preprocess steps/s",
                  round(n/elapsed,2))
        processor.eval()
        for item in chosen:
            data = ds.process_split_item(item)
            assert np.isfinite(data["state"].numpy()).all()
        print("processor train/eval success, 16x20 contributing mask per row")
    print("PASS")


if __name__ == "__main__":
    check()
