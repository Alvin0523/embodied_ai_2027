"""Stage and validate the 802 TRAIN-only G1-D6 files. Never modify G1-A/G1-B.

Use the project-root .train-env Python on CPU. Every old identity and non-action
column is verified byte-for-byte. Only the two XYZW orientations are recoded.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from g1_data import ACT, DATA, MODALITY, N, Q, VIDEO, VIEWS, js, require, sha, statistics, vector, write
from g1d6_codec import FIELDS, decode, encode

ROOT = Path("out/recheck/g1-data")
SRC = ROOT/"train-v2"
DST = ROOT/"train-d6"
BASE = ROOT/"clean-d6"
LOCK = "5511d668af0291d5e0c746087d4a57d996046c7639072868f2519fc978ce91f6"
PRETRAIN = Path(".cache/hub/models--nvidia--GR00T-N1.7-3B/snapshots/373d34e2723d928870157d07dc216a19a624b5bb")
CODES = ("iteration/g1d6_codec.py","iteration/g1d6_data.py","iteration/g1d6_modality.py")


def prepare_base(dst):
    dst.mkdir()
    hashes={}
    for name in ("model-00001-of-00002.safetensors","model-00002-of-00002.safetensors",
                 "model.safetensors.index.json","statistics.json","embodiment_id.json"):
        src = PRETRAIN/name
        target = dst/name
        target.symlink_to(os.path.relpath(src,dst))
        require(target.samefile(src),name)
    for name in ("processor_config.json","config.json"):
        data = js(PRETRAIN/name)
        cfg = data if name=="config.json" else data["processor_kwargs"]
        require(cfg["letter_box_transform"] is False and cfg["use_percentiles"] is True,name)
        cfg.update(letter_box_transform=True,use_percentiles=False)
        write(dst/name,data)
        hashes[name]=sha((dst/name).read_bytes())
    return hashes


def convert(r,stage,raw):
    i,n = r["episode_index"],r["frames"]
    s=r["first_index"]
    require(r["split"]=="train",i)
    rel=DATA.format(episode_chunk=0,episode_index=i)
    p=SRC/rel
    data=p.read_bytes()
    require(sha(data)==r["data_hash"], i)
    table=pq.ParquetFile(pa.BufferReader(data)).read(use_threads=False)
    require(len(table)==n,i)
    require(np.all(table["episode_index"].to_numpy()==i),i)
    require(np.array_equal(table["index"].to_numpy(),np.arange(s,s+n)),i)
    action=vector(table,ACT,20)
    require(sha(action.tobytes())==r["action_hash"],i)
    control=encode(action)
    restored=decode(control)
    raw[s:s+n]=control
    require(np.array_equal(restored[:,[0,1,2,7,8,9]],action[:,[0,1,2,7,8,9]]),i)
    require(np.array_equal(restored[:,14:],action[:,14:]),i)
    max_error=0.
    for j in (3,10):
        a,b=action[:,j:j+4],restored[:,j:j+4]
        err=np.minimum(abs(a-b).max(axis=1),abs(a+b).max(axis=1)).max()
        max_error=max(max_error,float(err))
    require(max_error<5e-7,i)
    m=table.schema.metadata.copy()
    hf=json.loads(m[b"huggingface"])
    hf["info"]["features"][ACT]["length"]=24
    hf.pop("fingerprint", None)
    m[b"huggingface"]=json.dumps(hf).encode()
    arrow=pa.FixedSizeListArray.from_arrays(pa.array(control.ravel(),type=pa.float32()),24)
    new=table.set_column(table.schema.get_field_index(ACT),ACT,arrow).replace_schema_metadata(m)
    p=stage/rel
    pq.write_table(new,p,compression="zstd",compression_level=1,use_dictionary=False)
    packed=p.read_bytes()
    out=pq.ParquetFile(pa.BufferReader(packed)).read(use_threads=False)
    require(out.drop([ACT]).equals(table.drop([ACT])),i)
    require(np.array_equal(vector(out,ACT,24), control),i)
    require(sha(vector(out,Q,77).tobytes())==r["state_hash"],i)
    for key in VIEWS.values():
        rel=VIDEO.format(episode_chunk=0,episode_index=i,video_key=key)
        old=SRC/rel
        new=stage/rel
        require(old.is_symlink(),i)
        new.symlink_to(os.readlink(old))
        require(new.samefile(old),i)
    return dict(**{k:v for k,v in r.items() if k not in ("data_bytes","data_hash","action_hash")},
                source_action_hash=r["action_hash"], action_hash=sha(control.tobytes()),
                data_hash=sha(packed),data_bytes=len(packed),max_xyzw_sign_error=max_error)


def main():
    start=monotonic()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    require(not DST.exists() and not BASE.exists(),"already published")
    require(sha((SRC/"train-index.json").read_bytes())==LOCK,"unexpected source")
    old=js(SRC/"train-index.json")
    require(old["split"]=="train" and old["episodes"]==802 and old["frames"]==N,"split")
    for k,v in old["meta_sha256"].items():
        require(sha((SRC/"meta"/k).read_bytes())==v,k)
    stage=ROOT/f".d6-{os.getpid()}"
    base=ROOT/f".base-d6-{os.getpid()}"
    stage.mkdir()
    for child in ["meta","data/chunk-000"]+[f"videos/chunk-000/{k}" for k in VIEWS.values()]:
        (stage/child).mkdir(parents=True)
    for name in ("episodes.jsonl","tasks.jsonl"):
        (stage/"meta"/name).write_bytes((SRC/"meta"/name).read_bytes())
    info=js(SRC/"meta/info.json")
    info["features"][ACT].update(shape=[24],names=FIELDS)
    write(stage/"meta/info.json",info)
    modality=js(SRC/"meta/modality.json")
    require(modality==MODALITY,"unexpected source modality")
    modality["action"]["control"]["end"]=24
    write(stage/"meta/modality.json",modality)
    values=np.empty((N,24),dtype=np.float32)
    records=[]
    offset=0
    for i,r in enumerate(old["records"]):
        require(r["episode_index"]==i and r["first_index"]==offset,i)
        records.append(convert(r,stage,values))
        offset+=r["frames"]
        if (i+1)%100==0:
            print("verified",i+1,offset,round(monotonic()-start,2),flush=True)
    require(offset==N and len(records)==802,"coverage")
    stats=js(SRC/"meta/stats.json")
    with ThreadPoolExecutor(max_workers=1) as pool:
        action=statistics({ACT:values},info,pool)
    stats[ACT]=action[ACT]
    stats["__fingerprints__"][ACT]=action["__fingerprints__"][ACT]
    low,high=[np.array(stats[ACT][k])for k in ("min","max")]
    require(np.all(low<high),"constant D6")
    require(np.all(low[18:20]==-1) and np.all(high[18:20]==1),"grip")
    write(stage/"meta/stats.json",stats)
    config_hashes=prepare_base(base)
    summary=dict(source_index_sha256=LOCK, revision=old["revision"],source_lock=old["source_lock"],
                 split="train",episodes=len(records),frames=N,horizon=16,media_hz=30,physics_hz=50,
                 control=FIELDS,rotation="first two columns of active rotation matrix from XYZW per wrist",
                 normalization="TRAIN min/max for state and action",letter_box_transform=True,
                 base_config_sha256=config_hashes, videos=2406, original_video_bytes=old["original_video_bytes"],
                 parquet_bytes=sum(r["data_bytes"]for r in records),
                 max_xyzw_sign_error=max(r["max_xyzw_sign_error"]for r in records),
                 meta_sha256={p.name:sha(p.read_bytes())for p in sorted((stage/"meta").iterdir())},
                 scripts={p:sha(Path(p).read_bytes())for p in CODES},seconds=round(monotonic()-start,2))
    write(stage/"train-index.json",dict(**summary,records=records))
    print(json.dumps(summary),flush=True)
    require(not DST.exists() and not BASE.exists(),"publication conflict")
    base.rename(BASE)
    stage.rename(DST)
    print("published",DST,sha((DST/"train-index.json").read_bytes()),flush=True)


if __name__=="__main__":
    main()
