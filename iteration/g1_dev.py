"""Independent, offline 49-episode GR00T development diagnostic. No simulator or control calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
import time

import numpy as np
from g1_dev_prepare import VIEWS, LANGUAGE, read, sha, dump
from g1_dev_metrics import report
from g1d6_codec import decode, encode

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/"out/recheck/g1-dev"
DATA=ROOT/"eval-only"
LOCK="2ccb4f91da4bb116a323d1151724802f080e18bf34e967519b497969a1bf2e46"
G1=PROJECT/"out/recheck/g1-data"
TAG="new_embodiment"


def batch(arrays,ix,task):
    # Do not add phase labels, timestamps, previous actions or metadata here.
    return dict(video={k:np.ascontiguousarray(arrays[k][ix,None])for k in VIEWS},
                state={"joint_pos":np.ascontiguousarray(arrays["joint_pos"][ix,None])},
                language={LANGUAGE:[[task]for _ in ix]})


def load_data(quick):
    assert sha(DATA/"index.json")==LOCK
    meta=read(DATA/"index.json")
    assert meta["split"]=="dev" and meta["evaluation_only"] and meta["episodes"]==49
    for name,digest in meta["hashes"].items():
        assert sha(DATA/name)==digest, name
    arrays={k:np.load(DATA/"inputs"/(k+".npy"),mmap_mode="r")for k in (*VIEWS,"joint_pos")}
    n=meta["queries"]
    for k,(_,shape) in VIEWS.items():
        assert arrays[k].dtype==np.uint8 and arrays[k].shape==(n,*shape)
    assert arrays["joint_pos"].shape==(n,77) and arrays["joint_pos"].dtype==np.float32
    language=read(DATA/"inputs/language.json")["task"]
    assert language==read(G1/"train-v2/meta/tasks.jsonl")["task"]
    if quick:
        selected=np.array([i for i,r in enumerate(read(DATA/"diagnostic/windows.json")) if r["quick"]])
    else:
        selected=np.arange(n)
    assert len(selected)==(meta["quick"] if quick else n)
    return arrays,language,selected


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
    params=read(proc_dir/"statistics.json")[TAG]
    width=len(params["action"]["control"]["min"])
    assert width in (20,24)
    reference=read(G1/("train-d6" if width==24 else "train-v2")/"meta/stats.json")
    for k,name,field in (("action","control","action"),("state","joint_pos","observation.state")):
        for p in ("min","max","q01","q99"):
            assert np.array_equal(reference[field][p],params[k][name][p]),(k,p)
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


def commands(control):
    x=np.asarray(control,dtype=np.float32)
    assert x.ndim==3 and x.shape[1]==16 and x.shape[-1] in (20,24) and np.isfinite(x).all()
    if x.shape[-1]==24:return decode(x)
    result=x.copy()
    for j in (3,10):
        q=x[...,j:j+4].astype("d")
        length=np.linalg.norm(q,axis=-1,keepdims=True)
        assert np.all(length>1e-10),"invalid zero quaternion"
        result[...,j:j+4]=q/length
    return result


def selftest(c,arrays,task,selected):
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType, VLAStepData
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    prep=Gr00tN1d7Processor.from_pretrained(c["processor"],local_files_only=True)
    prep.eval()
    sample=batch(arrays,selected[[0,len(selected)//2,-1]],task)
    assert set(sample)=={"video","state","language"}
    tensors=[]
    for i in range(3):
        item=VLAStepData(images={k:v[i]for k,v in sample["video"].items()},
                         states={"joint_pos":sample["state"]["joint_pos"][i]},
                         actions={},text=sample["language"][LANGUAGE][i][0],
                         embodiment=EmbodimentTag.NEW_EMBODIMENT)
        tensors.append(prep([dict(type=MessageType.EPISODE_STEP.value,content=item)]))
    pack=prep.collator(tensors)["inputs"]
    assert pack["state"].shape==(3,1,132) and pack["image_grid_thw"].shape==(9,3)
    assert "action" not in pack
    assert np.all(pack["action_mask"].numpy().sum((1,2))==16*c["width"])
    print("Processor checked",c["step"],c["codec"],{k:list(v.shape)for k,v in pack.items()})
    truth=np.load(DATA/"diagnostic/action.npy")[selected]
    with tempfile.TemporaryDirectory(dir=ROOT)as tmp:
        tmp=Path(tmp)
        for mode in (20,24):
            p=tmp/str(mode)
            p.mkdir()
            transformed=commands(truth if mode==20 else encode(truth))
            z=report(DATA,selected,transformed,p)
            k=z["window_mean"]
            assert z["episodes"]==49 and k["right_geodesic_deg"]<1e-4 and k["left_xyz_mm"]<1e-6
            assert all(row["exact"]==1. for row in z["grip_onsets"] if row["group"]=="all")
            print("metric reference test",mode,len(selected),z["grip_onsets"][0])
        bad=truth.copy()
        bad[...,0]+=.01
        bad[...,3:7]=np.stack((-truth[...,4],truth[...,3],-truth[...,6],truth[...,5]),axis=-1)
        bad[...,14:16]*=-1
        bad[...,16:20]+=.1
        p=tmp/"perturbed"
        p.mkdir()
        z=report(DATA,selected,bad,p)
        metric=z["window_mean"]
        assert abs(metric["left_xyz_mm"]-10)<.001 and abs(metric["xy_mm_s"]-100)<.001
        assert metric["left_geodesic_deg"]>179.99 and metric["right_grip_sign_error"]==1.
        print("negative controls detected",metric["left_xyz_mm"],metric["xy_mm_s"],
              metric["left_geodesic_deg"],metric["right_grip_sign_error"])
    print("CPU PASS. No model predictions were produced.")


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
              quick=args.quick,flow_steps=int(head.num_inference_timesteps),inference_seconds=seconds,
              checkpoint=c,inference_hz=len(ids)/seconds,metrics=metrics,
              scripts={name:sha(PROJECT/"iteration"/name) for name in
                       ("g1_dev.py","g1_dev_metrics.py","g1_dev_prepare.py","g1d6_codec.py")},
              artifact_sha256={p.name:sha(p)for p in path.iterdir()if p.is_file()})
    dump(path/"summary.tmp",info)
    (path/"summary.tmp").rename(path/"summary.json")
    print("complete",path/"summary.json",metrics["grip_onsets"][0],flush=True)


if __name__=="__main__":
    main()
