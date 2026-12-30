"""Offline G4 action errors on fixed public development observations.

Policy inputs contain current q, EEF-derived transforms, three RGB frames and
a single instruction. The inverse at +k uses the demonstrated public root at
that tick only AFTER inference. Thus +0 is unconditional at the given input.
+1 through +15 are conditional on the expert base path. This measures action
error and cannot establish closed-loop success. See query_base_contrast for
the result of freezing the inverse at the query pose for the same predictions.
"""
import argparse
import os
from pathlib import Path
import random
import re
import tempfile
import time

import numpy as np

from g1_dev import PROJECT, DATA, LOCK, G1, TAG, batch, load_data as load_reference
from g1_dev_metrics import report, geo, wrist, norm
from g1_dev_prepare import LANGUAGE, VIEWS, read, sha, dump
from g1_world_codec import encode, decode

ROOT=PROJECT/"out/recheck/g1-world"
TRAIN=ROOT/"train-world"
DEV=ROOT/"development-only"
TRAIN_PIN="a586806325e21eb47759b8e3e5ffba767d8868d691dd13b2b8e1a311a1a72299"
DEV_PIN="bbc183e63c78899ba5a239b387e1b03da3ab97d2653cd9dd5c27ce9f9b4c4537"
NOTE=("Inputs use public sensors at the query only. Metrics use the expert's per-tick "
      "public base estimate for postprocessing. Leads >0 are conditional on that "
      "base path. Frozen-query-base is a conversion control on the same predictions. "
      "Neither score measures autonomous execution.")


def verify_stats(proc_dir):
    assert sha(TRAIN/"train-index.json")==TRAIN_PIN
    index=read(TRAIN/"train-index.json")
    assert index["split"]=="train" and index["episodes"]==802 and index["frames"]==4064520
    assert sha(TRAIN/"meta/stats.json")==index["meta_sha256"]["stats.json"]
    for name in ("g1_world_codec.py","kinematics.json","g1d6_codec.py","g1_world_modality.py"):
        assert sha(PROJECT/"iteration"/name)==index["scripts"]["iteration/"+name]
    proc=read(proc_dir/"processor_config.json")["processor_kwargs"]
    assert proc["use_percentiles"] is False and not proc.get("use_mean_std",False)
    params=read(proc_dir/"statistics.json")[TAG]
    ref=read(TRAIN/"meta/stats.json")
    for k,name,field,n in (("action","control","action",24),("state","joint_pos","observation.state",99)):
        for key in ("min","max","q01","q99","mean","std"):
            value=params[k][name][key]
            assert len(value)==n and np.array_equal(value,ref[field][key]),(k,key)
    return 24


def load_data(quick):
    arrays,task,selected=load_reference(quick)
    assert sha(DEV/"index.json")==DEV_PIN
    index=read(DEV/"index.json")
    assert index["reference_lock"]==LOCK and index["evaluation_only"] and index["split"]=="dev"
    assert index["episodes"]==49 and index["frames"]==233289 and index["queries"]==3519
    assert sha(DATA/"diagnostic/windows.json")==index["windows"]
    assert sha(PROJECT/"iteration/g1_world_codec.py")==index["codec"]
    assert sha(PROJECT/"iteration/g1_world_dev_prepare.py")==index["preparation"]
    assert sha(DEV/"inputs/joint_pos.npy")==index["hashes"]["inputs/joint_pos.npy"]
    state=np.load(DEV/"inputs/joint_pos.npy",mmap_mode="r")
    assert state.shape==(3519,99) and state.dtype==np.float32 and np.isfinite(state).all()
    assert np.array_equal(state[:,:77],arrays["joint_pos"])
    arrays["joint_pos"]=state
    assert set(arrays)==set(VIEWS)|{"joint_pos"}
    return arrays,task,selected


def postprocess(raw,ids):
    """Called after the policy returns. No future poses enter any query."""
    assert sha(DEV/"index.json")==DEV_PIN
    index=read(DEV/"index.json")
    assert sha(DEV/"diagnostic/base.npy")==index["hashes"]["diagnostic/base.npy"]
    base=np.load(DEV/"diagnostic/base.npy",mmap_mode="r")[ids]
    assert base.shape==(len(ids),16,4,4) and np.isfinite(base).all()
    assert raw.shape==(len(ids),16,24) and np.isfinite(raw).all()
    raw=np.asarray(raw,dtype=np.float32)
    conditional=decode(raw,base)
    frozen=decode(raw,np.broadcast_to(base[:,:1],base.shape))
    assert np.array_equal(conditional[:,0],frozen[:,0])
    assert np.array_equal(conditional[...,14:],frozen[...,14:])
    truth=np.load(DATA/"diagnostic/action.npy",mmap_mode="r")[ids]
    contrasts={}
    for t in (0,3):
        gt,ang=wrist(truth[:,t].astype("d"))
        motion=1000*norm(base[:,t,:3,3]-base[:,0,:3,3])
        result={}
        for group,mask in (("all",np.ones(len(ids),bool)),("moved_gt5mm",motion>5.)):
            if not mask.any():continue
            summary=dict(n=int(mask.sum()))
            for key,cmd in (("current_base",conditional),("query_base",frozen)):
                xyz,rot=wrist(cmd[:,t].astype("d"))
                err=norm(xyz-gt)*1000
                angle=geo(rot,ang)
                summary[key]={side+"_xyz_mm":float(err[mask,j].mean())for j,side in enumerate(("left","right"))}
                summary[key].update({side+"_deg":float(angle[mask,j].mean())for j,side in enumerate(("left","right"))})
            summary["query_minus_current_mm"]={side:summary["query_base"][side+"_xyz_mm"]-
                    summary["current_base"][side+"_xyz_mm"] for side in ("left","right")}
            result[group]=summary
        contrasts["t"+str(t)]=result
    return conditional,contrasts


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
    width=verify_stats(proc_dir)
    index=c/"model.safetensors.index.json"
    shards=sorted(set(read(index)["weight_map"].values())) if index.exists() else ["model.safetensors"]
    sizes={name:(c/name).stat().st_size for name in shards}
    assert all(n>1000 for n in sizes.values())
    metadata=[c/"config.json",proc_dir/"processor_config.json",proc_dir/"statistics.json",
              proc_dir/"embodiment_id.json"]
    if index.exists():metadata.append(index)
    if (c/"trainer_state.json").exists():metadata.append(c/"trainer_state.json")
    return dict(path=str(c),processor=str(proc_dir),width=width,codec="G4-WORLD-D6",
                use_percentiles=proc["use_percentiles"],sizes=sizes,
                metadata_sha256={p.name:sha(p) for p in metadata},
                step=read(c/"trainer_state.json")["global_step"] if (c/"trainer_state.json").exists() else None)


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
    assert not pack["state"][:,:,99:].numpy().any()
    truth=np.load(DATA/"diagnostic/action.npy")[selected]
    base=np.load(DEV/"diagnostic/base.npy")[selected]
    pred,contrast=postprocess(encode(truth,base),selected)
    assert np.max(abs(pred-truth))<5.e-7
    assert max(abs(v)for v in contrast["t0"]["all"]["query_minus_current_mm"].values())<1.e-9
    assert contrast["t3"]["moved_gt5mm"]["query_base"]["right_xyz_mm"]>1.
    with tempfile.TemporaryDirectory(dir=ROOT)as tmp:
        z=report(DATA,selected,pred,Path(tmp))
        k=z["window_mean"]
        assert z["episodes"]==49 and k["right_geodesic_deg"]<1.e-4 and k["left_xyz_mm"]<.001
        assert all(row["exact"]==1. for row in z["grip_onsets"] if row["group"]=="all")
        if len(selected)==3519:
            assert sum(r["events"] for r in z["grip_onsets"] if r["group"]=="all" and r["lead"]==8)==690
        print("reference",len(selected),z["grip_onsets"][0],contrast,flush=True)
        bad=truth.copy()
        bad[...,0]+=.01
        bad[...,3:7]=np.stack((-truth[...,4],truth[...,3],-truth[...,6],truth[...,5]),axis=-1)
        bad[...,14:16]*=-1
        bad[...,16:20]+=.1
        p=Path(tmp)/"perturbed"
        p.mkdir()
        changed,_=postprocess(encode(bad,base),selected)
        metric=report(DATA,selected,changed,p)["window_mean"]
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
    pred,contrast=postprocess(raw,ids)
    np.savez(path/"predictions.npz",rows=ids,raw=raw,command=pred)
    print("scoring",len(pred),"predicted windows",flush=True)
    metrics=report(DATA,ids,pred,path)
    info=dict(split="dev",evaluation_only=True,dev_lock=LOCK,batch=args.batch,seed=args.seed,
              quick=args.quick,flow_steps=int(head.num_inference_timesteps),inference_seconds=seconds,
              checkpoint=c,world_dev_lock=DEV_PIN,train_lock=TRAIN_PIN,conditional_note=NOTE,
              query_base_contrast=contrast,inference_hz=len(ids)/seconds,metrics=metrics,
              scripts={name:sha(PROJECT/"iteration"/name) for name in
                       ("g1_world_dev.py","g1_world_dev_prepare.py","g1_world_codec.py","kinematics.json","g1_dev.py","g1_dev_metrics.py","g1_dev_prepare.py","g1d6_codec.py")},
              artifact_sha256={p.name:sha(p)for p in path.iterdir()if p.is_file()})
    dump(path/"summary.tmp",info)
    (path/"summary.tmp").rename(path/"summary.json")
    print("complete",path/"summary.json",metrics["grip_onsets"][0],flush=True)


if __name__=="__main__":
    main()
