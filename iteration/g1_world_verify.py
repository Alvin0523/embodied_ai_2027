"""Read-only CPU verification of the G4 world data path with the installed NVIDIA loader."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from gr00t.data.dataset.fast_sharded_dataset import FastShardedMixtureDataset, FastShardedSingleStepDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.stats import check_stats_validity
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

from g1_world_codec import observe, decode, encode
from g1_world_modality import galbot_config

E = EmbodimentTag.NEW_EMBODIMENT
ROOT = Path("out/recheck/g1-data").resolve()
SRC = ROOT / "train-v2"
D = ROOT.parent / "g1-world/train-world"
B = ROOT / "clean-d6"
Q = "observation.state"
COSMOS = Path(".cache/hub/models--nvidia--Cosmos-Reason2-2B/snapshots/9ce19a195e423419c349abfc86fd07178b230561").resolve()
G1 = "5511d668af0291d5e0c746087d4a57d996046c7639072868f2519fc978ce91f6"


def js(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vectors(t, name, width):
    return t[name].combine_chunks().values.to_numpy().reshape(-1, width)


def test():
    assert __debug__
    index = js(D/"train-index.json")
    assert index["source_index_sha256"] == sha(SRC/"train-index.json") == G1
    assert index["split"] == "train" and index["episodes"] == 802 and index["frames"] == 4064520
    assert all(sha(Path(p))==v for p,v in index["scripts"].items())
    assert all(sha(D/"meta"/p)==v for p,v in index["meta_sha256"].items())
    assert all(sha(B/p)==v for p,v in index["base_config_sha256"].items())
    assert check_stats_validity(D, [Q,"action","timestamp"])
    assert sha(D/"train-index.json") == "a586806325e21eb47759b8e3e5ffba767d8868d691dd13b2b8e1a311a1a72299"
    for k in ("min","max","q01","q99"):
        assert js(SRC/"meta/stats.json")[Q][k]==js(D/"meta/stats.json")[Q][k][:77]
    for p in ("episodes.jsonl","tasks.jsonl"):
        assert sha(D/"meta"/p)==sha(SRC/"meta"/p)
    for file in ("model-00001-of-00002.safetensors","model-00002-of-00002.safetensors",
                 "model.safetensors.index.json","statistics.json","embodiment_id.json"):
        assert (B/file).samefile(ROOT/"clean-letterbox"/file)
    for file in ("config.json","processor_config.json"):
        old=js(ROOT/"clean-letterbox"/file)
        flags=old if file=="config.json" else old["processor_kwargs"]
        flags["use_percentiles"]=False
        assert old==js(B/file)
    os.chdir(ROOT/"cwd-test")
    assert Path("nvidia/Cosmos-Reason2-2B").samefile(COSMOS)
    ds=FastShardedSingleStepDataset(dataset_path=D,embodiment_tag=E,modality_configs=galbot_config,
                                    seed=42,episode_sampling_rate=0.02,shard_size=1024)
    assert len(ds.episode_loader)==802 and sum(ds.shard_lengths)==4052490
    processor=Gr00tN1d7Processor.from_pretrained(
        B, modality_configs={E.value:galbot_config}, local_files_only=True,
        model_name="nvidia/Cosmos-Reason2-2B", strict_action_padding_mask=True)
    assert processor.letter_box_transform and not processor.use_percentiles
    mix=FastShardedMixtureDataset([ds],[1.],processor,seed=42,override_pretraining_statistics=True)
    assert len(mix.shard_sampling_schedule)==100000
    normalizer=processor.state_action_processor
    assert not normalizer.use_percentiles
    stats=normalizer.norm_params[E.value]
    for k,name in (("state","joint_pos"),("action","control")):
        assert np.all(stats[k][name]["max"]>stats[k][name]["min"])
    assert np.all(stats["action"]["control"]["min"][18:20]==-1)
    assert np.all(stats["action"]["control"]["max"][18:20]==1)
    max_deg=max_linear=max_encoded=0.
    n_checks=0
    for i in (0,51,400,730,801):
        r=index["records"][i]
        assert r["episode_index"]==i and r["split"]=="train"
        raw=pq.ParquetFile(SRC/f"data/chunk-000/episode_{i:06}.parquet").read()
        labels=vectors(raw,"action",20)
        joints=vectors(raw,Q,77)
        n=r["frames"]
        starts=np.array([0,n//2,n-16])
        items=ds.load_split((i,starts))
        processor.train()
        data=processor.collator([ds.process_split_item(item)for item in items])["inputs"]
        assert data["action"].shape==(3,40,132) and data["state"].shape==(3,1,132)
        assert data["image_grid_thw"].shape==(9,3)
        assert np.all(data["embodiment_id"].numpy()==10)
        mask=np.zeros((3,40,132))
        mask[:,:16,:24]=1
        assert np.array_equal(data["action_mask"].numpy(),mask)
        control=processor.decode_action(data["action"].numpy(), E)["control"]
        assert control.shape==(3,16,24)
        # Independently reconstruct the public sensor quaternion from the two
        # corrected columns and verify the native numeric state and inverse.
        world_table=pq.ParquetFile(D/f"data/chunk-000/episode_{i:06}.parquet").read()
        recorded=vectors(world_table,Q,99)
        x=recorded[starts[:,None]+np.arange(16)]
        hand=x[...,77:95].reshape(3,16,2,9).astype("d")
        u,v=hand[...,3:6],-hand[...,6:9]
        mat=np.stack((u,v,np.cross(u,v)),axis=-1)
        sensor=Rotation.from_matrix(mat.reshape(-1,3,3)).as_quat().reshape(3,16,2,4)
        paired,base=observe(x[...,:77],hand[...,:3],sensor)
        assert np.max(abs(paired-x))<1e-6
        assert not data["state"][:,:,99:].numpy().any()
        sent=decode(control,base)
        raw_control=vectors(world_table,"action",24)
        assert np.array_equal(recorded[:,:77],joints)
        assert sent.shape==(3,16,20)
        processor.eval()
        for j,(start,item) in enumerate(zip(starts,items,strict=True)):
            packed=ds.process_split_item(item)
            assert np.isfinite(packed["state"].numpy()).all()
            assert [v[0].shape for v in item.images.values()]==[(480,640,3),(224,224,3),(224,224,3)]
            truth=labels[start:start+16]
            assert np.array_equal(item.states["joint_pos"], recorded[start:start+1])
            assert np.array_equal(item.actions["control"], raw_control[start:start+16])
            assert np.allclose(item.actions["control"], encode(truth,base[j]),atol=1.e-6,rtol=0)
            assert item.text==ds.episode_loader.tasks_map[0]
            max_encoded=max(max_encoded,float(abs(control[j]-raw_control[start:start+16]).max()))
            ids=[0,1,2,7,8,9,14,15,16,17,18,19]
            max_linear=max(max_linear,float(abs(sent[j][:,ids]-truth[:,ids]).max()))
            for q,d in ((3,3),(10,12)):
                expert=Rotation.from_quat(truth[:,q:q+4])
                estimate=Rotation.from_quat(sent[j,:,q:q+4])
                max_deg=max(max_deg,float(np.rad2deg((estimate.inv()*expert).magnitude()).max()))
                columns=(base[j,:,:3,:3]@expert.as_matrix())[:,:,:2].transpose(0,2,1).reshape(-1,6)
                assert np.allclose(control[j,:,d:d+6],columns,atol=5e-7)
            n_checks+=1
        print("verified",i,"source",r["source_episode"],"windows",starts.tolist(),flush=True)
    assert max_encoded<1e-6 and max_linear<1e-6 and max_deg<1e-4
    print(json.dumps(dict(index_sha256=sha(D/"train-index.json"),windows=n_checks,
                          max_linear_error=max_linear,max_24d_error=max_encoded,
                          max_degrees=max_deg,normalized_shape=list(data["action"].shape),
                          active_per_sample=int(mask[0].sum()),state_shape=list(data["state"].shape))))
    print("PASS")


if __name__=="__main__":
    test()
