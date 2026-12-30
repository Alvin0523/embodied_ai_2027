"""Replay the installed stock G1 sampler with row IDs in place of video payloads."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from gr00t.data.dataset.fast_sharded_dataset import (
    FastShardedMixtureDataset as Mix, FastShardedSingleStepDataset as Dataset,
)
from gr00t.data.embodiment_tags import EmbodimentTag
from g1_data_modality import galbot_config as CFG

ROOT = Path("out/recheck/g1-data")
D = ROOT / "train-v2"
LOCK = "5511d668af0291d5e0c746087d4a57d996046c7639072868f2519fc978ce91f6"
N = 640000
# From independent TRAIN-only q[t=0] audit. Indexed by the new contiguous IDs.
RESET = np.array([51,55,63,65,69,73,77,83,87,95,99,101,105,109,113,117,119,123,135,137,141,145,153,155,159,167,173,177,185,189,191,195,199,209,217,221,227,231,245,253,267,271,275,279,281,285,289,297,299,311,315,317,333,335,339,343,361,375,379,387,393,397,405,411,415,423,425,429,433,437,442,445,448,454,461,467,470,473,476,480,483,489,492,495,496,499,502,508,511,521,524,527,534,549,553,559,562,565,572,575,578,594,597,603,604,607,610,613,616,626,629,635,638,642,657,658,667,673,677,683,686,692,694,696,704,708,710,718,720,728,730])


class Noop:
    def set_statistics(self, *a, **kw):
        pass


def replay(ds, mix, gpus, workers, n):
    per = n//(gpus*workers)
    assert per*gpus*workers == n
    ids = []
    for rank in range(gpus):
        for worker in range(workers):
            mix.rank, mix.world_size = rank, gpus
            mix.worker_id = mix.num_workers = None
            info = SimpleNamespace(id=worker, num_workers=workers)
            with patch("gr00t.data.dataset.sharded_mixture_dataset.get_worker_info",return_value=info):
                stream = iter(mix)
                ids.append(np.fromiter(islice(stream, per), dtype=np.int64, count=per))
                stream.close()
    return np.array(ids)


def report(x, selected, gpus, workers):
    assert np.unique(x).size == N
    ep, start = np.divmod(x.ravel(), 100000)
    counts = np.bincount(ep,minlength=802)
    fresh = np.isin(ep,RESET)
    zero = np.unique(ep[fresh & (start == 0)])
    first = ep[fresh & (start > 0) & (start < 16)]
    first_episodes = np.unique(first)
    any_early = np.unique(ep[fresh & (start < 16)])
    hist = []
    for updates in [500,1000,2000,5000,10000,15000,20000]:
        size = 32 * updates // (workers*gpus)
        sub = x[:,:size].ravel()//100000
        hist.append([updates, int(np.unique(sub).size)])
    return dict(gpus=gpus, workers=workers, episodes=int(np.count_nonzero(counts)),
                starts=len(ep), unique_starts=int(np.unique(x).size),
                progress=hist, counts=counts.tolist(), min_med_max=np.percentile(counts,[0,50,100]).tolist(),
                exact_zero_t0=len(zero), exact_zero_t1_15_starts=len(first),
                exact_zero_t1_15_episodes=len(first_episodes), exact_zero_t0_15_episodes=len(any_early),
                exact_zero_t0_ids=zero.tolist(),
                missing=[selected[i]["source_episode"] for i in np.flatnonzero(counts==0)],
                all_t0=int((start==0).sum()), all_t0_15=int(np.unique(ep[start<16]).size))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--splits",type=int,nargs="+",default=[10,50,64,100])
    ap.add_argument("--world",type=int,nargs="+",default=[1,2,4])
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--decode",action="store_true")
    args=ap.parse_args()
    assert __debug__ and hashlib.sha256((D/"train-index.json").read_bytes()).hexdigest()==LOCK
    selected=json.loads((D/"train-index.json").read_text())["records"]
    assert all(r["split"]=="train" for r in selected)
    assert len(RESET) == 131 and len(set(RESET)) == 131
    for k in args.splits:
        ds=Dataset(dataset_path=D, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                   modality_configs=CFG, seed=42, episode_sampling_rate=1/k, shard_size=1024)
        assert int(1/(1/k))==k and all(n<100000 for n in ds.episode_loader.episode_lengths)
        mix=Mix(datasets=[ds], weights=[1.], processor=Noop(), seed=42,
                num_shards_per_epoch=100000, override_pretraining_statistics=True)
        if args.decode:
            # Single thread, real camera outputs. Compare rates on identical TRAIN episodes.
            summary=[]
            for i in (0,400,801):
                ids = next(ix for shard in ds.sharded_episodes for j,ix in shard if j==i)
                tic=perf_counter()
                got=ds.load_split((i,ids))
                seconds=perf_counter()-tic
                assert len(got) == len(ids)
                summary.append((i,len(ids),seconds))
                print("decode", k, i, len(ids), round(seconds,3), "steps/s", round(len(ids)/seconds,2))
                del got
            (ROOT/f"decode-{k}.json").write_text(json.dumps(summary)+"\n")
            continue
        # Replace only the expensive episode payload and identity action. The actual
        # NVIDIA generators, RNGs, worker partitions, buffers and iterators run verbatim.
        ds.load_split=lambda pair: pair[0]*100000+pair[1]
        ds.process_split_item=lambda code: code
        for world in args.world:
            ids=replay(ds,mix,world,args.workers,N)
            result=report(ids,selected,world,args.workers)
            print(k,world,{a:b for a,b in result.items() if a not in ("counts","missing","exact_zero_t0_ids")})
            out=ROOT/f"coverage-{k}-{world}-{args.workers}.json"
            out.write_text(json.dumps(dict(index_sha256=LOCK, seed=42, episode_sampling_rate=1/k,
                                         **result),indent=2)+"\n")


if __name__=="__main__":
    main()
