"""Private TRAIN-only roots for native GR00T prefix sampling. No actor behavior."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from g1_data import ACT, DATA, Q, VIDEO, VIEWS, js, sha, statistics, vector, write

ROOT=Path("out/recheck/g1-open")
BASE=ROOT/"roots"
MAIN=Path("out/recheck/g1-data/train-d6")
D6_HASH="a07b58b65f05e29a4dbc638057ff2c71bc128484b9bcfc7caeee73a57a5ba52e"
BAR=Path("out/recheck/generalist-render/bar-v18/index.json")
BAR_HASH="0a35daa0d215fb1d9e2a930d286858cfbcf3c0afe396f3cd1f2e02c740994611"
ID=Path("out/recheck/generalist-audit/opening-modes-train-v18.npz")
ID_HASH="9dcb39914b2f625d124c04281a200ed7135c3ba341b6a1079361ba5df45d5aa1"
META=("info.json","modality.json","tasks.jsonl","episodes.jsonl","stats.json")
NAMES=("main","open","reset")


def scenes():
    assert __debug__ and sha((MAIN/"train-index.json").read_bytes())==D6_HASH
    assert sha(BAR.read_bytes())==BAR_HASH and sha(ID.read_bytes())==ID_HASH
    train=js(MAIN/"train-index.json")
    assert train["split"]=="train" and train["frames"]==4064520
    for k,v in train["meta_sha256"].items():
        assert sha((MAIN/"meta"/k).read_bytes())==v
    with np.load(ID,allow_pickle=False)as data:
        styles=dict(zip(data["episode"].tolist(),data["mode"].tolist(),strict=True))
    bars={v["episode"]:v for v in js(BAR)["records"]}
    rows=[]
    for j,src in enumerate(train["records"]):
        i=src["source_episode"]
        rec=bars[i]
        assert rec["split"]==src["split"]=="train" and rec["measured"]
        assert src["frames"]==rec["frames"] and src["source_action_hash"]==rec["action_hash"]
        assert src["episode_index"]==j
        style=styles[i]
        start=rec["source"]["source_offset"]
        assert start in (0,8,9)
        if style==1:
            assert rec["active_valid"] and rec["active"]==1
            assert 128<=rec["onset"]<rec["mid"]<=rec["stable_tick"]<src["frames"]-65
        rows.append(dict(source_id=i,train_id=j,frames=src["frames"],mode=style,
          source_offset=start,true_reset=start==0,onset=rec["onset"],mid=rec["mid"],
          stable_tick=rec["stable_tick"],parquet_sha256=src["data_hash"]))
    assert len(rows)==len(bars)==len(styles)==802
    assert len({v["source_id"]for v in rows})==802
    assert sum(v["mode"]==1 for v in rows)==483 and sum(v["mode"]==1 and v["true_reset"]for v in rows)==75
    assert sum(v["true_reset"]for v in rows)==131
    return rows


def pathrel(i):
    return DATA.format(episode_chunk=0,episode_index=i)


def main_alias(stage,rows):
    dest=stage/"main"
    (dest/"meta").mkdir(parents=True)
    for item in ("data","videos"):
        (dest/item).symlink_to(os.path.relpath(MAIN/item,dest),target_is_directory=True)
        assert (dest/item).samefile(MAIN/item)
    # Stock generate_rel_stats can write a new cache sidecar, hence private metadata.
    for name in META:
        (dest/"meta"/name).write_bytes((MAIN/"meta"/name).read_bytes())
    return dict(train_ids=[v["train_id"]for v in rows],starts=[v["frames"]-15 for v in rows],
                data_bytes=0,meta_sha256={k:sha((dest/"meta"/k).read_bytes())for k in META})


def prefix(stage,rows,name):
    reset=name=="reset"
    focus=[r for r in rows if r["mode"]==1 and (not reset or r["true_reset"])]
    starts=[128 if reset else r["stable_tick"]+50 for r in focus]
    frames=sum(starts)+15*len(focus)
    dest=stage/name
    for item in ["data/chunk-000","meta"]+[f"videos/chunk-000/{key}"for key in VIEWS.values()]:
        (dest/item).mkdir(parents=True)
    for file in ("tasks.jsonl","modality.json"):
        (dest/"meta"/file).write_bytes((MAIN/"meta"/file).read_bytes())
    info=js(MAIN/"meta/info.json")
    info.update(total_episodes=len(focus),splits={"train":f"0:{len(focus)}"},
                total_frames=frames,total_videos=3*len(focus))
    write(dest/"meta/info.json",info)
    values={k:np.empty((frames,width),np.float32)for k,width in ((Q,77),(ACT,24),("timestamp",1))}
    language=js(MAIN/"meta/tasks.jsonl")["task"]
    offset=0
    hashes=[]
    nbytes=0
    with (dest/"meta/episodes.jsonl").open("x")as manifest:
        for j,(scene,count)in enumerate(zip(focus,starts,strict=True)):
            i=scene["train_id"]
            length=count+15
            data=(MAIN/pathrel(i)).read_bytes()
            assert sha(data)==scene["parquet_sha256"]
            source=pq.ParquetFile(pa.BufferReader(data)).read(use_threads=False).slice(0,length)
            assert len(source)==length and np.all(source["episode_index"].to_numpy()==i)
            assert np.array_equal(source["frame_index"].to_numpy(),np.arange(length))
            assert np.all(source["task_index"].to_numpy()==0)
            table=source
            for k,v in (("episode_index",np.full(length,j,dtype=np.int64)),
                        ("index",np.arange(length,dtype=np.int64)+offset)):
                table=table.set_column(table.schema.get_field_index(k),k,pa.array(v))
            file=dest/pathrel(j)
            pq.write_table(table,file,compression="zstd",compression_level=1,use_dictionary=False)
            output=file.read_bytes()
            parsed=pq.ParquetFile(pa.BufferReader(output)).read(use_threads=False)
            assert parsed.equals(table) and parsed.drop(["index","episode_index"]).equals(
                source.drop(["index","episode_index"]))
            hashes.append(sha(output))
            nbytes+=len(output)
            q,a=vector(parsed,Q,77),vector(parsed,ACT,24)
            assert (not q[0].any())==scene["true_reset"]
            for k,v in ((Q,q),(ACT,a),("timestamp",parsed["timestamp"].to_numpy()[:,None])):
                values[k][offset:offset+length]=v
            for key in VIEWS.values():
                def file_of(t):
                    return VIDEO.format(episode_chunk=0,episode_index=t,video_key=key)
                src=MAIN/file_of(i)
                target=dest/file_of(j)
                target.symlink_to(os.path.relpath(src.resolve(strict=True),target.parent))
                assert target.samefile(src)
            manifest.write(json.dumps(dict(episode_index=j,tasks=[language],length=length))+"\n")
            offset+=length
    assert offset==frames
    with ThreadPoolExecutor(max_workers=1)as pool:
        stats=statistics(values,info,pool)
    write(dest/"meta/stats.json",stats)
    print(name,len(focus),sum(starts),frames,nbytes,flush=True)
    return dict(train_ids=[r["train_id"]for r in focus],starts=starts,data_bytes=nbytes,
                parquet_sha256=hashes,meta_sha256={k:sha((dest/"meta"/k).read_bytes())for k in META})


def main():
    assert not BASE.exists() and __debug__
    start=time.monotonic()
    rows=scenes()
    stage=ROOT/f".staging-{os.getpid()}"
    stage.mkdir(parents=True)
    specs=dict(main=main_alias(stage,rows))
    for name in ("open","reset"):
        specs[name]=prefix(stage,rows,name)
    write(stage/"index.json",dict(split="train",source=D6_HASH,bar=BAR_HASH,mode=ID_HASH,episodes=rows,
        roots=specs,code=sha(Path(__file__).read_bytes()),seconds=time.monotonic()-start))
    assert not BASE.exists()
    stage.rename(BASE)
    print("verified",sha((BASE/"index.json").read_bytes()),time.monotonic()-start,flush=True)


if __name__=="__main__":
    main()
