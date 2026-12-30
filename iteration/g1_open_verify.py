"""Bounded two-rank Gloo CPU replay of NVIDIA's proposed G1 Train loader."""
import argparse
from datetime import timedelta
from itertools import islice
import json
import os
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.distributed as dist
import torch.multiprocessing as mp

from g1_open_schedule import (
    ROOT, BASE, P, R, W, TAG, NAMES, N, build, verify, projection, setup_ids, stream_hash, js, sha
)

K,ALPHA,SIZE=100,.5,256
SCHEDULE=ROOT/f"schedule-{K}-{ALPHA}-{SIZE}.json"


def matrix(x):
    return np.array(x,dtype=np.int64)


def load_examples(mix,index,rank):
    # Compare pixels, public q, unchanged prompt, actions and the last valid chunk.
    # Select the first and last source on each rank and one interior example.
    rows=[]
    for k,name in enumerate(NAMES):
        spec=index["roots"][name]
        ds=mix.datasets[k]
        n=len(spec["train_ids"])
        j=(0,n-1)[rank]
        main_id=spec["train_ids"][j]
        last=spec["starts"][j]-1
        ix=np.array([0,last//2,last])
        actual=ds.load_split((j,ix))
        reference=mix.datasets[0].load_split((main_id,ix))
        for x,y in zip(actual,reference,strict=True):
            assert x.text==y.text and x.embodiment==y.embodiment
            assert np.array_equal(x.actions["control"],y.actions["control"])
            assert x.actions["control"].shape==(16,24)
            assert np.array_equal(x.states["joint_pos"],y.states["joint_pos"])
            assert x.states["joint_pos"].shape==(1,77)
            for key in ("head","left_wrist","right_wrist"):
                assert np.array_equal(x.images[key][0],y.images[key][0])
        schedule=mix.shard_sampling_schedule
        splits=[ds.get_shard_splits(shard)[0] for d,shard in schedule[rank*W::R*W] if d==k][:4]
        tic=monotonic()
        query_count=sum(len(ds.load_split(split))for split in splits)
        seconds=monotonic()-tic
        rows.append(dict(name=name,main_id=main_id,verified=ix.tolist(),splits=len(splits),
                         samples=query_count,seconds=seconds,decode_per_second=query_count/seconds))
    return rows


def worker(rank,tmp):
    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"]="lo"
    dist.init_process_group("gloo",rank=rank,world_size=R,init_method="file://"+str(tmp/"rendezvous"),
                            timeout=timedelta(seconds=180))
    try:
        index=verify()
        mix=build(index,K,ALPHA,SIZE)
        assert mix.rank==rank and mix.world_size==2
        checks=load_examples(mix,index,rank)
        print("real examples verified",rank,checks,flush=True)
        # ID replay swaps only expensive payloads. Native iterator, prefetch queue,
        # PyTorch worker process IDs and rank filtering remain exactly as trained.
        setup_ids(mix,index)
        loader=DataLoader(mix,batch_size=8,num_workers=W,collate_fn=matrix,
                          multiprocessing_context="fork",persistent_workers=True)
        local=np.empty((N//R//8,8),dtype=np.int64)
        tic=monotonic()
        for i,micro in enumerate(islice(loader,len(local))):
            local[i]=micro
        del loader
        local=local.reshape(-1,16)
        h=stream_hash(local)
        assert h==js(SCHEDULE)["rank_sha256"][rank],(rank,h)
        print("rank verified",rank,h,monotonic()-tic,flush=True)
        np.save(tmp/f"rank-{rank}.npy",local)
        (tmp/f"rank-{rank}.json").write_text(json.dumps(checks))
        if rank==0:
            stats=mix.global_stats[TAG]
            (tmp/"mix-stats.json").write_text(json.dumps(stats,sort_keys=True))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES","")==""
    torch.set_num_threads(1)
    args=js(SCHEDULE)
    with tempfile.TemporaryDirectory(dir=ROOT)as path:
        tmp=Path(path).resolve()
        mp.start_processes(worker,args=(tmp,),nprocs=2,start_method="fork",join=True)
        data=[np.load(tmp/f"rank-{rank}.npy") for rank in range(2)]
        x=np.concatenate(data,axis=1)
        assert x.shape==(20000,32) and stream_hash(x)==args["stream_sha256"]
        checkpoints=projection(verify(),x)
        assert checkpoints==args["checkpoints"]
        result=dict(verification="CPU Gloo two ranks, two real fork DataLoader workers each, row-ID schedule",
            actual_decode=[js(tmp/f"rank-{rank}.json")for rank in range(2)],schedule=sha(SCHEDULE),
            rank_sha256=[stream_hash(a) for a in data],stream_sha256=stream_hash(x),
            native_statistics_sha256=sha(tmp/"mix-stats.json"),checkpoints=checkpoints)
        (ROOT/"mix-stats.json").write_bytes((tmp/"mix-stats.json").read_bytes())
        (ROOT/"verified.json").write_text(json.dumps(result,indent=2)+"\n")
        print("PASS",result["stream_sha256"],flush=True)


if __name__=="__main__":
    main()
