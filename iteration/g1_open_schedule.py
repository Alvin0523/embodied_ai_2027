"""Read only TRAIN data and project the native rank/worker G1 prefix schedule."""
import argparse
from itertools import islice
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from gr00t.configs.base_config import get_default_config
from gr00t.data.dataset.factory import DatasetFactory
from gr00t.data.dataset.fast_sharded_dataset import FastShardedMixtureDataset
from gr00t.data.embodiment_tags import EmbodimentTag

from g1d6_modality import galbot_config

P=Path(__file__).resolve().parents[1]
ROOT=P/"out/recheck/g1-open"
BASE=ROOT/"roots"
SRC=P/"out/recheck/g1-data/train-d6"
EVIDENCE=P/"out/recheck/claude-evidence/right-first.json"
ID="a43ce37b6d06732fb1ce3fd6539d186b76b25ade607e4d94f6b509f986a04451"
REFER="1a0fa128f0955fc149e7568f2af72659292ca777e98e8a4f1b22c71e3b1a487c"
NAMES=("main","open","reset")
TAG=EmbodimentTag.NEW_EMBODIMENT.value
W=2
R=2
N=640000
SHIFTEP=100000
SHIFTDS=100000000


def js(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    assert __debug__ and sha(BASE/"index.json")==ID and sha(EVIDENCE)==REFER
    index=js(BASE/"index.json")
    assert index["split"]=="train" and index["source"]==sha(SRC/"train-index.json")
    ref=js(EVIDENCE)
    original=js(SRC/"train-index.json")["records"]
    assert ref["split"]=="train" and ref["n"]==483 and len(original)==802
    assert index["roots"]["open"]["train_ids"]==[r["train_id"]for r in ref["records"]]
    assert index["roots"]["reset"]["train_ids"]==[r["train_id"]for r in ref["records"]if r["true_reset"]]
    for r in ref["records"]:
        src=index["episodes"][r["train_id"]]
        assert src["mode"]==1
        for k in ("source_id","train_id","frames","source_offset","true_reset","onset","mid","stable_tick"):
            assert src[k]==r[k],(k,src,r)
        raw=original[r["train_id"]]
        assert raw["split"]=="train" and raw["action_hash"]==r["d6_action_sha256"]
        assert raw["state_hash"]==r["state_sha256"] and raw["source_action_hash"]==r["source_action_sha256"]
    for name,spec in index["roots"].items():
        for k,h in spec["meta_sha256"].items():assert sha(BASE/name/"meta"/k)==h
    return index


class Stats:
    def set_statistics(self,statistics,override=False):
        self.stats=statistics


def build(index,k,alpha,shard_size,processor=None):
    paths=os.pathsep.join(str(BASE/name)for name in NAMES)
    cfg=get_default_config().load_dict(dict(data=dict(download_cache=False,datasets=[
        dict(dataset_paths=paths.split(os.pathsep),mix_ratio=1.0,embodiment_tag=TAG)])))
    cfg.data.loader="fast"
    cfg.data.fast_loader=dict(decode_threads=2,ffmpeg_threads=1,shuffle_buffer=0,min_fill=0)
    cfg.data.ds_weights_alpha=alpha
    cfg.data.episode_sampling_rate=1/k
    cfg.data.shard_size=shard_size
    cfg.data.num_shards_per_epoch=100000
    assert cfg.data.seed==42 and not cfg.data.allow_padding
    cfg.training.eval_strategy="no"
    assert cfg.data.modality_configs[TAG]==galbot_config
    mix,_=DatasetFactory(cfg).build(processor if processor is not None else Stats())
    assert isinstance(mix,FastShardedMixtureDataset) and len(mix.datasets)==3
    lens=np.array([len(ds)for ds in mix.datasets],float)
    np.testing.assert_allclose(mix.weights,(lens/lens[0])**alpha,atol=1e-10,rtol=1e-10)
    reference=js(SRC/"meta/stats.json")
    combined=mix.global_stats[TAG]
    for field,key,src in (("state","joint_pos","observation.state"),("action","control","action")):
        for bound in ("min","max"):
            assert np.array_equal(reference[src][bound],combined[field][key][bound])
    for ds,name in zip(mix.datasets,NAMES,strict=True):
        assert ds.action_horizon==16
        assert [ds.get_effective_episode_length(i) for i in range(len(ds.episode_loader))]==index["roots"][name]["starts"]
    return mix


def setup_ids(mix,index):
    for source,(ds,name) in enumerate(zip(mix.datasets,NAMES,strict=True)):
        mapping=np.array(index["roots"][name]["train_ids"])
        ds.load_split=lambda pair,r=source,ids=mapping:r*SHIFTDS+ids[pair[0]]*SHIFTEP+pair[1]
        ds.process_split_item=lambda code:code


def rank_stream(mix,rank):
    from torch.utils.data import DataLoader
    assert mix.rank==rank and mix.world_size==R
    # Lightweight check in the schedule sweep. The final two-rank verification
    # separately uses real torch worker processes and native DataLoader iteration.
    workers=[]
    for worker in range(W):
        mix.worker_id=mix.num_workers=None
        info=SimpleNamespace(id=worker,num_workers=W)
        with patch("gr00t.data.dataset.sharded_mixture_dataset.get_worker_info",return_value=info):
            rows=iter(mix)
            total=N//(W*R)
            workers.append(np.fromiter(islice(rows,total),dtype=np.int64,count=total))
            rows.close()
    return np.stack(workers).reshape(W,-1,8).transpose(1,0,2).reshape(-1,16)


def projection(index,x):
    assert x.shape==(20000,32)
    r=x.ravel()
    root,ident=np.divmod(r,SHIFTDS)
    ep,t=np.divmod(ident,SHIFTEP)
    assert ep.min()>=0 and ep.max()<802 and t.min()>=0
    attrs={key:np.array([v[key]for v in index["episodes"]])[ep] for key in
           ("mode","true_reset","onset","mid","stable_tick","frames")}
    assert np.all(t+16<=attrs["frames"])
    focus=attrs["mode"]==1
    true=attrs["true_reset"]
    open_phase=t<attrs["stable_tick"]+50
    assert np.all((root==0)|(focus&open_phase)) and np.all((root!=2)|(true&(t<128)))
    assert len(np.unique(ident[root==0]))==(root==0).sum()
    masks={"main":root==0,"open":root==1,"reset":root==2,
           "all_opening":open_phase,"right_base_first_opening":focus&open_phase,
           "all_post_open":~open_phase,"exact_t0":true&(t==0),"preferred_t0":true&focus&(t==0),
           "preferred_t1_15":true&focus&(t>0)&(t<16),
           "preferred_t16_127":true&focus&(t>=16)&(t<128),
           "preferred_before_onset":focus&(t<attrs["onset"]),
           "preferred_near_onset":focus&(abs(t-attrs["onset"])<=16),
           "preferred_lifting":focus&(t>=attrs["onset"])&(t<attrs["mid"]),
           "preferred_mid_to_stable":focus&(t>=attrs["mid"])&(t<attrs["stable_tick"]),
           "preferred_after_stable":focus&(t>=attrs["stable_tick"])&open_phase,
           "retained_nonpreferred_post":(~focus)&(~open_phase)}
    report=[]
    for step in (1000,3000,5000,10000,15000,20000):
        n=step*32
        counts={}
        for name,sel in masks.items():
            group=sel[:n]
            counts[name]=dict(starts=int(group.sum()),episodes=int(len(np.unique(ep[:n][group]))))
        full=np.bincount(ep[:n],minlength=802)
        exact=np.bincount(ep[:n][masks["preferred_t0"][:n]],minlength=802)
        exact=exact[np.array(index["roots"]["reset"]["train_ids"])]
        report.append(dict(step=step,total=n,episodes=int(np.count_nonzero(full)),
            unique=int(len(np.unique(ident[:n]))),additional_mass=float((root[:n]!=0).mean()),
            preferred_opening_fraction=float(counts["right_base_first_opening"]["starts"]/counts["all_opening"]["starts"]),
            starts_min_median_max=np.percentile(full,[0,50,100]).tolist(),
            preferred_t0_min_median_max=np.percentile(exact,[0,50,100]).tolist(),by_group=counts))
    return report


def stream_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype="<i8").tobytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--splits",type=int,nargs="+",default=[50,64,100])
    ap.add_argument("--alpha",type=float,default=.5)
    ap.add_argument("--shard",type=int,default=1024)
    args=ap.parse_args()
    index=verify()
    for k in args.splits:
        mix=build(index,k,args.alpha,args.shard)
        setup_ids(mix,index)
        mix.world_size=2
        ranks=[]
        for rank in range(R):
            mix.rank=rank
            ranks.append(rank_stream(mix,rank))
        x=np.concatenate(ranks,axis=1)
        result=projection(index,x)
        sizes=[len(ds)for ds in mix.datasets]
        print("coverage",k,[(r["step"],r["episodes"],r["by_group"]["main"]["episodes"],
              r["by_group"]["all_post_open"]["episodes"],r["by_group"]["preferred_t0"]["episodes"],
              round(r["additional_mass"],3))for r in result],flush=True)
        report=dict(split="train",root=ID,manifest=REFER,episode_sampling_rate=1/k,
                    ds_weights_alpha=args.alpha,shard_size=args.shard,seed=42,shards=sizes,
                    weights=mix.weights,rank_sha256=[stream_hash(r)for r in ranks],
                    stream_sha256=stream_hash(x),checkpoints=result)
        (ROOT/f"schedule-{k}-{args.alpha}-{args.shard}.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
