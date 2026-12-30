"""Stage G4 from the frozen G1 TRAIN-only tree plus matched public EEF.
Run from the project root in .train-env. --check verifies just four episodes.
Public obs and commands are the sole sources of training values. Recorded
simulator root poses are used in a separate parity assertion after encoding.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from g1_data import ACT, DATA, MODALITY, N, Q, VIDEO, VIEWS, js, require, sha, statistics, vector, write
from g1d6_data import SRC, LOCK, BASE
from g1_world_codec import STATE_FIELDS, ACTION_FIELDS, encode, decode, observe, _matrix
from generalist_codec_recover_snapshot import Overlay, PILOT, RECOVERY
from generalist_codec_expand_sources import h5py

ROOT = Path("out/recheck/g1-world")
DST = ROOT/"train-world"
SYNC = Path("out/recheck/generalist-render/sync-v18/index.json")
SYNC_PIN = "b8d46827039316ee30169282d9be26c173265d5ad69e5cf04514db47381bd0b8"
D6_PIN = "a07b58b65f05e29a4dbc638057ff2c71bc128484b9bcfc7caeee73a57a5ba52e"
CODES = ["iteration/"+name for name in ("g1_world_codec.py","g1_world_data.py",
         "g1_world_modality.py","kinematics.json","g1d6_codec.py","g1_data.py","g1d6_data.py")]


def norm(x):
    return np.linalg.norm(x, axis=-1)


def parity(q,p,r,a):
    state, b, sides, rot = observe(q,p,r,return_sides=True)
    control = encode(a,b)
    restored = decode(control,b)
    require(state.shape==(len(q),99) and np.array_equal(state[:,:77],q),"state")
    require(np.array_equal(control[:,18:],a[:,14:]) and np.array_equal(restored[:,14:],a[:,14:]),"nonpose")
    req = np.concatenate([a[:,:7,None],a[:,7:14,None]],axis=-1).transpose(0,2,1)
    rec = restored[:,:14].reshape(-1,2,7)
    xyz = norm(req[:,:,:3]-rec[:,:,:3])
    u,v=req[:,:,3:],rec[:,:,3:]
    qdiff=np.minimum(norm(u-v),norm(u+v))
    xyz_sides=norm(sides[:,1]-sides[:,0])
    rot_sides=abs(rot[:,1]-rot[:,0])
    peaks=dict(xyz_m=float(xyz.max()),quat_norm=float(qdiff.max()),
               bilateral_m=float(xyz_sides.max()),bilateral_matrix=float(rot_sides.max()))
    require(max(peaks.values())<2e-5 and max(peaks["xyz_m"],peaks["quat_norm"])<1.e-6,peaks)
    require(np.allclose(observe(q[0],p[0],r[0])[1],b[0],atol=2e-12,rtol=0),"single")
    return state,control,b,peaks


def item(r, ds, sensors, stage, values):
    e,i,n,s = r["source_episode"],r["episode_index"],r["frames"],r["first_index"]
    entry = sensors[e]
    require(entry["split"]==r["split"]=="train" and entry["action_hash"]==r["action_hash"],i)
    require(n==entry["frames"],i)
    rel = DATA.format(episode_chunk=0,episode_index=i)
    buf = (SRC/rel).read_bytes()
    require(sha(buf)==r["data_hash"],i)
    table = pq.ParquetFile(pa.BufferReader(buf)).read(use_threads=False)
    q,a=vector(table,Q,77),vector(table,ACT,20)
    require(len(q)==n and np.all(table["episode_index"].to_numpy()==i),i)
    require(np.array_equal(table["index"].to_numpy(),np.arange(s,s+n)),i)
    require(sha(a.tobytes())==r["action_hash"] and sha(q.tobytes())==r["state_hash"],i)
    path,info,src = ds.source(e,verify=False)
    require(src==entry["source"] and n==info["frames"],e)
    with path.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==src["hdf5_sha256"],e)
    sl = slice(info["offset"],info["offset"]+n)
    with h5py.File(path,"r") as f:
        d=f["data/demo_0"]
        require(np.array_equal(d["obs/joint_pos"][sl],q) and np.array_equal(d["actions"][sl],a),i)
        p,rot = d["obs/eef_pos"][sl], d["obs/eef_quat"][sl]
        key="articulation/robot/root_pose"
        root = np.concatenate((d["initial_state/"+key][()],d["states/"+key][()]))[sl]
    state, control, b, peaks = parity(q,p,rot,a)
    # Negative control: shifting the reference by one row must degrade parity in motion.
    peaks["root_m"] = float(norm(b[:,:3,3]-root[:,:3]).max())
    peaks["root_matrix"] = float(abs(b[:,:3,:3]-_matrix(root[:,3:].astype("d"))).max())
    require(max(peaks.values())<2.e-5,(i,peaks))
    moving = norm(np.diff(root[:,:3],axis=0))>.001
    shifted = norm(b[:-1,:3,3]-root[1:,:3])[moving]
    require(np.all(shifted>.0009),i)
    if stage is None:
        print("smoke",i,e,n,peaks,flush=True)
        return
    meta=table.schema.metadata.copy()
    hf=json.loads(meta[b"huggingface"])
    new=table
    for key, array in ((Q,state),(ACT,control)):
        length=array.shape[-1]
        hf["info"]["features"][key]["length"]=length
        values[key][s:s+n]=array
        packed=pa.FixedSizeListArray.from_arrays(pa.array(array.ravel(),type=pa.float32()),length)
        new=new.set_column(new.schema.get_field_index(key),key,packed)
    hf.pop("fingerprint",None)
    meta[b"huggingface"]=json.dumps(hf).encode()
    pq.write_table(new.replace_schema_metadata(meta),stage/rel,compression="zstd",compression_level=1,
                   use_dictionary=False)
    packed=(stage/rel).read_bytes()
    after=pq.ParquetFile(pa.BufferReader(packed)).read(use_threads=False)
    require(after.drop([Q,ACT]).equals(table.drop([Q,ACT])),i)
    require(np.array_equal(vector(after,Q,99),state) and np.array_equal(vector(after,ACT,24),control),i)
    for key in VIEWS.values():
        video=VIDEO.format(episode_chunk=0,episode_index=i,video_key=key)
        old,new=SRC/video,stage/video
        require(old.is_symlink(),str(old))
        new.symlink_to(os.path.relpath(old.resolve(strict=True),new.parent.resolve()))
        require(new.samefile(old),str(new))
    return dict(**{k:v for k,v in r.items() if k not in ("action_hash","state_hash","data_bytes","data_hash")},
                source_action_hash=r["action_hash"],source_state_hash=r["state_hash"],sensors=src,
                action_hash=sha(control.tobytes()),state_hash=sha(state.tobytes()),
                data_hash=sha(packed),data_bytes=len(packed),peaks=peaks,
                moved_rows=int(moving.sum()),shift_m_sum=float(shifted.sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--workers",type=int,choices=[1,2,3,4],default=3)
    args=parser.parse_args()
    start=monotonic()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    require(sha((SRC/"train-index.json").read_bytes())==LOCK and sha(SYNC.read_bytes())==SYNC_PIN,"TRAIN pin")
    require(sha((SRC.parent/"train-d6/train-index.json").read_bytes())==D6_PIN,"D6 pin")
    old=js(SRC/"train-index.json")
    base=js(SRC.parent/"train-d6/train-index.json")["base_config_sha256"]
    for k,v in base.items():require(sha((BASE/k).read_bytes())==v,k)
    for k,v in old["meta_sha256"].items():require(sha((SRC/"meta"/k).read_bytes())==v,k)
    sensors={x["episode"]:x for x in js(SYNC)["records"]}
    ds=Overlay([PILOT,RECOVERY,RECOVERY/"retry"])
    rows=old["records"]
    require(set(ds.available())==set(sensors)=={x["source_episode"] for x in rows},"coverage")
    require(len(sensors)==len(rows)==802 and old["frames"]==N and old["split"]=="train","size")
    if args.check:
        for j in (0,51,400,801):
            item(rows[j],ds,sensors,None,None)
        return
    ROOT.mkdir(exist_ok=True,parents=True)
    require(not DST.exists(),"tree exists")
    stage=ROOT/f".stage-{os.getpid()}"
    stage.mkdir()
    code={p:sha(Path(p).read_bytes())for p in CODES}
    for child in ["meta","data/chunk-000"]+[f"videos/chunk-000/{k}" for k in VIEWS.values()]:
        (stage/child).mkdir(parents=True)
    for name in ("episodes.jsonl","tasks.jsonl"):
        (stage/"meta"/name).write_bytes((SRC/"meta"/name).read_bytes())
    info=js(SRC/"meta/info.json")
    info["features"][Q].update(shape=[99],names=STATE_FIELDS)
    info["features"][ACT].update(shape=[24],names=ACTION_FIELDS)
    write(stage/"meta/info.json",info)
    modality=js(SRC/"meta/modality.json")
    require(modality==MODALITY,"source modality")
    modality["action"]["control"]["end"]=24
    modality["state"]["joint_pos"]["end"]=99
    write(stage/"meta/modality.json",modality)
    offset=0
    for i,r in enumerate(rows):
        require(i==r["episode_index"] and offset==r["first_index"] and r["frames"]>16,i)
        offset+=r["frames"]
    require(offset==N,"intervals")
    values={Q:np.empty((N,99),"f"),ACT:np.empty((N,24),"f")}
    records=[]
    convert=partial(item,ds=ds,sensors=sensors,stage=stage,values=values)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,r in enumerate(pool.map(convert,rows)):
            records.append(r)
            if i%50==0:print("TRAIN verified",len(records),round(monotonic()-start,2),flush=True)
        require(len(records)==802,"records")
        stats=js(SRC/"meta/stats.json")
        new=statistics(values,info,pool)
    for k in (Q,ACT):
        stats[k]=new[k]
        stats["__fingerprints__"][k]=new["__fingerprints__"][k]
        require(np.all(np.array(stats[k]["max"])>np.array(stats[k]["min"])),k)
    orig=js(SRC/"meta/stats.json")
    for m in ("min","max","q01","q99"):
        require(np.array_equal(stats[Q][m][:77],orig[Q][m]),("q",m))
        require(np.array_equal(stats[ACT][m][18:],orig[ACT][m][14:]),("grip and base",m))
    write(stage/"meta/stats.json",stats)
    peaks={k:max(r["peaks"][k]for r in records)for k in records[0]["peaks"]}
    moved=sum(r["moved_rows"] for r in records)
    summary=dict(split="train",revision=old["revision"],source_index_sha256=LOCK,
              sensor_index_sha256=SYNC_PIN,source_lock=old["source_lock"],episodes=len(records),frames=N,
              horizon=16,media_hz=30,physics_hz=50,control=ACTION_FIELDS,state=STATE_FIELDS,
              pose="Environment world XYZ and first two rotation columns per wrist. Decode at execution.",
              normalization="TRAIN min/max for state and action",letter_box_transform=True,
              base_config_sha256=base,videos=len(records)*3,original_video_bytes=old["original_video_bytes"],
              parquet_bytes=sum(r["data_bytes"] for r in records),peaks=peaks,moved_rows=moved,
              shifted_motion_mean_mm=1000*sum(r["shift_m_sum"]for r in records)/moved,
              meta_sha256={p.name:sha(p.read_bytes())for p in sorted((stage/"meta").iterdir())},
              scripts=code,seconds=round(monotonic()-start,2))
    require(all(sha(Path(k).read_bytes())==v for k,v in code.items()),"source files changed")
    write(stage/"train-index.json",dict(**summary,records=records))
    require(not DST.exists(),"publication conflict")
    stage.rename(DST)
    print(json.dumps({k:v for k,v in summary.items()if k not in ("control","state","scripts")}),flush=True)
    print("PASS",DST,sha((DST/"train-index.json").read_bytes()),flush=True)


if __name__=="__main__":
    main()
