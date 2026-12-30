"""Checkpoint-level exposure for fresh G1A and G1B, 2 ranks and 2 workers each.

No actual video or dataset payload loading. This projects the submitted sampler
on TRAIN by substituting row IDs. It does not measure gradient or success.
"""
import csv
import hashlib
import json
import numpy as np

from g1_data_coverage import D, LOCK, ROOT, RESET, N, CFG, Dataset, Mix, Noop, replay, EmbodimentTag


def checkpoint(rate, plan):
    assert plan["gpus"] == 2 and plan["micro"] == 8 and plan["accumulation"] == 2
    assert plan["steps"] == 20000 and plan.get("episode_sampling_rate", 0.1) == rate
    assert plan["dataset_sha256"] == LOCK
    ds = Dataset(dataset_path=D, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                 modality_configs=CFG, seed=42, episode_sampling_rate=rate, shard_size=1024)
    mix = Mix(datasets=[ds], weights=[1.], processor=Noop(), seed=42,
              num_shards_per_epoch=100000, override_pretraining_statistics=True)
    ds.load_split = lambda pair: pair[0]*100000+pair[1]
    ds.process_split_item = lambda code: code
    worker = replay(ds,mix,2,2,N)
    # Each rank consumes two microbatches of eight per update. The workers
    # alternate, so each supplies exactly eight rows per update.
    per_step = worker.reshape(4, 20000, 8).transpose(1,0,2).reshape(-1)
    assert np.unique(per_step).size == N
    ep, t = np.divmod(per_step, 100000)
    use = np.isin(ep, RESET)
    seen = np.full(802, 20001, dtype=np.int64)
    np.minimum.at(seen,ep,np.arange(N)//32+1)
    return ep, t, use, seen


def main():
    assert __debug__ and hashlib.sha256((D/"train-index.json").read_bytes()).hexdigest() == LOCK
    src = json.loads((D/"train-index.json").read_text())["records"]
    for name, rate in (("galbot-g1a",0.10),("galbot-g1b",0.02)):
        plan=json.loads((ROOT.parent/"g1"/"runs"/name/"train.json").read_text())
        ep,t,use,seen = checkpoint(rate,plan)
        rows = []
        for step in [100,500,*range(1000,20001,1000)]:
            n = 32*step
            counts = np.bincount(ep[:n],minlength=802)
            q0 = use[:n]
            zero = t[:n] == 0
            early = t[:n] < 16
            rows.append(dict(step=step, starts=n, episodes=int((counts>0).sum()),
                             episodes_ge64=int((counts>=64).sum()), episodes_ge128=int((counts>=128).sum()),
                             all_t0=int(zero.sum()), exact_q_t0=int((zero&q0).sum()),
                             exact_q_t1_15=int((early&q0&~zero).sum()),
                             exact_q_episodes_t0_15=len(np.unique(ep[:n][early&q0])),
                             min_count=int(counts.min()), median_count=float(np.median(counts)),
                             max_count=int(counts.max())))
        with (ROOT/(name+"-projection.csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with (ROOT/(name+"-arrivals.csv")).open("w") as f:
            w = csv.writer(f)
            w.writerow(["episode_index","source_episode","first_update","seen_by_20k","exact_reset"])
            for i,rec in enumerate(src):
                assert rec["split"]=="train"
                w.writerow([i,rec["source_episode"],int(seen[i]) if counts[i] else "",counts[i],int(i in RESET)])
        print(name, rows[-1], "last seen", int(seen[seen<=20000].max()), flush=True)


if __name__=="__main__":
    main()
