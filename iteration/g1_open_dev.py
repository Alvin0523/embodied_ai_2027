"""Strict D6 mixed-root DEV diagnostics. Same labels, inference path and output as g1_dev."""
import argparse
import os
import random
import re
import time
from pathlib import Path

import numpy as np

from g1_dev import (
    PROJECT, ROOT, DATA, LOCK, G1, TAG, batch, commands, load_data, selftest
)
from g1_dev_metrics import report
from g1_dev_prepare import LANGUAGE, VIEWS, read, sha, dump

MIX = PROJECT / "out/recheck/g1-open"
MIX_STATS = "77ff5488edb815fad73a24f1b6e143264ab74cc3ace982b764a2d6e96e216c7f"
MIX_INDEX = "a43ce37b6d06732fb1ce3fd6539d186b76b25ade607e4d94f6b509f986a04451"


def verify_mixed(proc_dir):
    assert sha(MIX/"mix-stats.json")==MIX_STATS
    assert sha(MIX/"roots/index.json")==MIX_INDEX
    reference=read(MIX/"mix-stats.json")
    train=read(G1/"train-d6/meta/stats.json")
    proc=read(proc_dir/"processor_config.json")["processor_kwargs"]
    assert proc["use_percentiles"] is False and not proc.get("use_mean_std",False)
    params=read(proc_dir/"statistics.json")[TAG]
    for k,name,field,n in (("action","control","action",24),("state","joint_pos","observation.state",77)):
        for key in ("min","max","q01","q99","mean","std"):
            value=params[k][name][key]
            assert len(value)==n and np.array_equal(reference[k][name][key],value),(k,key)
            if key in ("min","max"):
                assert np.array_equal(train[field][key],value),(field,key)
    return 24


def checkpoint(c):
    proc_dir=c if (c/"processor_config.json").is_file() else c/"processor"
    config=read(c/"config.json")
    assert config["strict_action_padding_mask"] and config["strict_vl_padding_mask"]
    proc=read(proc_dir/"processor_config.json")["processor_kwargs"]
    assert proc["letter_box_transform"] and not proc["exclude_state"] and proc["strict_action_padding_mask"]
    cfg=proc["modality_configs"][TAG]
    expected={"action":["control"],"state":["joint_pos"],"video":list(VIEWS),"language":[LANGUAGE]}
    for k,keys in expected.items():
        assert cfg[k]["modality_keys"]==keys
        assert cfg[k]["delta_indices"]==(list(range(16))if k=="action"else [0])
    act,=cfg["action"]["action_configs"]
    assert act["rep"].lower()=="absolute" and act["type"].lower()=="non_eef"
    width=verify_mixed(proc_dir)
    index=c/"model.safetensors.index.json"
    shards=sorted(set(read(index)["weight_map"].values())) if index.exists() else ["model.safetensors"]
    sizes={name:(c/name).stat().st_size for name in shards}
    assert all(n>1000 for n in sizes.values())
    metadata=[c/"config.json",proc_dir/"processor_config.json",proc_dir/"statistics.json",
              proc_dir/"embodiment_id.json"]
    if index.exists():metadata.append(index)
    if (c/"trainer_state.json").exists():metadata.append(c/"trainer_state.json")
    return dict(path=str(c),processor=str(proc_dir),width=width,codec="D6" if width==24 else "XYZW",
                use_percentiles=proc["use_percentiles"],sizes=sizes,
                metadata_sha256={p.name:sha(p) for p in metadata},
                step=read(c/"trainer_state.json")["global_step"] if (c/"trainer_state.json").exists() else None)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",required=True,type=Path)
    ap.add_argument("--check",action="store_true",help="CPU processor and metric controls only")
    ap.add_argument("--name",help="Unique output identifier")
    ap.add_argument("--batch",type=int,default=8)
    ap.add_argument("--seed",type=int,default=2519)
    ap.add_argument("--flow-steps",type=int)
    ap.add_argument("--quick",action="store_true")
    args=ap.parse_args()
    assert __debug__ and 1<=args.batch<=64 and 0<=args.seed<2**32
    assert args.flow_steps is None or args.flow_steps>=1
    if not args.check:
        assert args.name and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,90}",args.name)
        path=ROOT/"scores"/args.name
        assert not path.exists(),path
    for flag in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_DATASETS_OFFLINE","NO_ALBUMENTATIONS_UPDATE"):
        os.environ[flag]="1"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    if args.check:os.environ["CUDA_VISIBLE_DEVICES"]=""
    c=checkpoint(args.checkpoint.resolve(strict=True))
    arrays,task,ids=load_data(args.quick)
    print("Verified",len(ids),c["codec"],"checkpoint step",c["step"],flush=True)
    os.chdir(G1/"cwd-test")
    assert Path("nvidia/Cosmos-Reason2-2B").is_dir()
    if args.check:
        selftest(c,arrays,task,ids)
        return
    import torch
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy import Gr00tPolicy
    path.mkdir(parents=True)
    policy=Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT,c["path"],device="cuda:0",strict=True)
    head=policy.model.action_head
    if args.flow_steps is not None:head.num_inference_timesteps=args.flow_steps
    random.seed(args.seed);np.random.seed(args.seed)
    torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    outputs=[]
    started=time.monotonic()
    with torch.inference_mode():
        for j in range(0,len(ids),args.batch):
            ix=ids[j:j+args.batch]
            result,_=policy.get_action(batch(arrays,ix,task))
            control=result["control"]
            assert control.shape==(len(ix),16,c["width"]) and np.isfinite(control).all()
            outputs.append(control)
            if j%(args.batch*20)==0:
                print(j+len(ix),"/",len(ids),round(time.monotonic()-started,1),"s",flush=True)
    seconds=time.monotonic()-started
    raw=np.concatenate(outputs)
    pred=commands(raw)
    np.savez(path/"predictions.npz",rows=ids,raw=raw,command=pred)
    print("scoring",len(pred),"predicted windows",flush=True)
    metrics=report(DATA,ids,pred,path)
    info=dict(split="dev",evaluation_only=True,dev_lock=LOCK,batch=args.batch,seed=args.seed,
              mixture_stats=MIX_STATS,mixture_index=MIX_INDEX,quick=args.quick,flow_steps=int(head.num_inference_timesteps),inference_seconds=seconds,
              checkpoint=c,inference_hz=len(ids)/seconds,metrics=metrics,
              scripts={name:sha(PROJECT/"iteration"/name) for name in
                       ("g1_open_dev.py","g1_dev.py","g1_dev_metrics.py","g1_dev_prepare.py","g1d6_codec.py")},
              artifact_sha256={p.name:sha(p)for p in path.iterdir()if p.is_file()})
    dump(path/"summary.tmp",info)
    (path/"summary.tmp").rename(path/"summary.json")
    print("complete",path/"summary.json",metrics["grip_onsets"][0],flush=True)


if __name__=="__main__":
    main()
