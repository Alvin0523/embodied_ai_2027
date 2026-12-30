"""Lock a stratified development-only snapshot. No inference, training or simulation."""
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("out/recheck/g1-dev")
DST = ROOT / "eval-only"
MANIFEST = Path("out/anchor-check/manifest.csv")
SENSORS = Path("out/recheck/generalist-render/public-dev-v17/evaluation-only/index.json")
LABELS = Path("out/recheck/generalist-demo/segments/labels.json")
SPLIT_LOCK = "4f9354d4f3886758567354ba6a62229401c8e427e6309792629af37c9cd61a51"
PUBLIC_LOCK = "852ebdc2b8f317a6337fd5ee6ffa3323197dde3bae856629d8dda2bdd49ff40c"
LABEL_LOCK = "9376d6fc3977f75fd4704715132afd878f07499b9944a602b767c5fe982c3256"
VIEWS = {"head":("first_person_camera_rgb",(480,640,3)),
         "left_wrist":("left_hand_camera_rgb",(224,224,3)),
         "right_wrist":("right_hand_camera_rgb",(224,224,3))}
LANGUAGE = "annotation.human.task_description"


def sha(p):
    digest=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""):
            digest.update(block)
    return digest.hexdigest()


def arrhash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def dump(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def sources():
    with MANIFEST.open() as f:
        selected=sorted((int(r["episode"]),int(r["frames"]),r["action_hash"])
                        for r in csv.DictReader(f) if r["split"]=="dev")
    assert len(selected)==49 and sum(x[1]for x in selected)==233289
    assert hashlib.sha256(json.dumps(selected).encode()).hexdigest()==SPLIT_LOCK
    assert sha(SENSORS)==PUBLIC_LOCK and sha(LABELS)==LABEL_LOCK
    index=read(SENSORS)
    assert index["split"]=="dev" and index["evaluation_only"] is True
    public={r["episode"]:r for r in index["records"]}
    labels={r["episode"]:r for r in read(LABELS)["episodes"]}
    assert set(labels)==set(public)=={e for e,n,h in selected}
    for e,n,h in selected:
        r=read(f"out/galbot-live/validated/{e:03}.json")
        c=public[e]
        assert r["episode"]==e and r["split"]==c["split"]=="dev"
        assert r["signature"]==c["action_hash"]==h
        assert r["fps"]==30 and r["frames"]==n==labels[e]["frames"]==c["frames"]
        p=Path(r["path"])
        assert p.name in c["source"]["archive"]
        data=p/"data/chunk-000/file-000.parquet"
        table=pq.ParquetFile(data).read(use_threads=False)
        task,=pq.ParquetFile(p/"meta/tasks.parquet").read(use_threads=False).to_pylist()
        assert task["task_index"]==0 and np.all(table["task_index"].to_numpy()==0)
        assert np.array_equal(table["frame_index"].to_numpy(),np.arange(n))
        assert np.max(abs(table["timestamp"].to_numpy()*30-np.arange(n))) < 0.01
        q,a=[table[k].combine_chunks().values.to_numpy().reshape(n,-1)
             for k in ("observation.state","action")]
        assert q.shape==(n,77) and a.shape==(n,20) and q.dtype==a.dtype==np.float32
        assert np.isfinite(q).all() and np.isfinite(a).all() and np.isin(a[:,14:16],[-1.,1.]).all()
        assert arrhash(q)==c["q_sha256"] and arrhash(a)==h
        assert c["offset"] in (0,8) and (c["offset"]==0)==(not q[0].any())
        meta=dict(episode=e,split="dev",path=str(p),frames=n,offset=c["offset"],action_hash=h,
                  state_sha256=c["q_sha256"],parquet_sha256=sha(data))
        yield meta,labels[e],q,a,task["task"]


def measured_hinge(r,a):
    # Only the two already local full DEV captures have the recorded lid angle.
    # It retrospectively anchors the diagnostic and never enters the model inputs.
    e=r["episode"]
    if e not in (541,601):
        return None
    sys.path.append("ecm2027_sim_track/.venv/lib/python3.12/site-packages")
    import h5py
    path=Path(f"out/recheck/generalist-dev-original/{e}")
    meta=read(path/"source.json")
    assert meta["episode"]==e and meta["split"]=="dev" and meta["action_hash"]==r["action_hash"]
    name="galbot_success.hdf5"
    assert sha(path/name)==meta["files"][name]["sha256"] and r["offset"]==0
    with h5py.File(path/name,"r") as f:
        data=f["data/demo_0"]
        assert np.array_equal(data["actions"][:len(a)],a)
        angle=-data["states/articulation/Chamber001_01/joint_position"][:,0]
    # HDF5 states represent end-of-tick measurements, corresponding to observation t+1.
    angle=np.r_[0.,angle[:len(a)-1]]
    first=int(np.flatnonzero(angle>.62)[0])
    onset=int(np.flatnonzero(angle[:first]<np.arcsin(.01/.698))[-1]+1)
    late=int(np.flatnonzero(angle>.62)[-1])
    return dict(first_cm=onset,opening_062=first,last_062=late,file_sha256=meta["files"][name]["sha256"])


def select(r,label,q,a):
    e,n=r["episode"],len(q)
    peak=label["intervals"]["approach"][1]-1
    s=label["sponge_candidate"]; w=label["first_sponge_release"]
    g=label["first_grasp"]; release=label["first_release"]
    pick=label["replacement_candidate"]; place=label["replacement_release"]
    assert 0<peak<g<release<s<w<=pick<place<n
    marks={g:"part_grip",release:"part_release",s:"sponge_grip",w:"sponge_release",
           pick:"replacement_grip",place:"replacement_release"}
    assert len(marks)==6 and all(a[t,15]!=a[t-1,15] for t in marks)
    labels={}
    def add(t,phase,kind,weak=False,quick=False):
        t=int(t)
        if 0<=t<=n-16:
            z=labels.setdefault(t,dict(episode=e,tick=t,phase=phase,anchors=[],weak=bool(weak),quick=False))
            z["anchors"].append(kind)
            z["quick"] |= bool(quick)
    def seg(t):
        return next(k for k,(start,end) in label["intervals"].items() if start<=t<end)
    events=[]
    for hand in (0,1):
        for t in (np.flatnonzero(np.diff(a[:,14+hand]))+1).tolist():
            close=bool(a[t,14+hand]<0)
            name=(marks.get(t) if hand else None) or ("left" if not hand else "right")+("_close" if close else "_open")
            known=name in marks.values()
            weak=bool(label["flags"][seg(t)])
            isolated=bool(t>=8 and t+8<=n and np.all(a[t-8:t,14+hand]==a[t-1,14+hand])
                          and np.all(a[t:t+8,14+hand]==a[t,14+hand]))
            for lead in ([8,4,2,0] if known or hand==0 else [8,2]):
                if not 0<=t-lead<=n-16:continue
                add(t-lead,name if known else "edge_"+seg(t),f"{name}_minus_{lead}",weak,
                    quick=known and lead in (8,2))
                events.append(dict(episode=e,tick=t,query=t-lead,lead=lead,hand=hand,close=close,
                                   marker=name,phase=seg(t),isolated=isolated,weak=weak,primary=known))
    add(0,"reset" if r["offset"]==0 else "cropped_start","first_recorded",quick=True)
    for t in (4,16,48,96):
        add(t,"approach","early_approach",quick=t==48)
    # Commanded rise before the early maximum is a broad approach proxy only.
    # The final grip at the two measured sources can lag first lid motion substantially.
    z=np.maximum(a[:peak+1,2],a[:peak+1,9])
    candidates=np.flatnonzero(z>1.27)
    rise=int(candidates[0]) if len(candidates) else int(peak*.5)
    center=max(64,min(peak-16,rise))
    for t in (center-24,center-8,center,center+16,center+48):
        if 96<t<peak:
            add(t,"lid_contact_proxy","pre_peak_wrist_rise",weak=True,quick=t==center)
    for t in (peak//3,peak//2,2*peak//3):
        if 96<t<peak:
            add(t,"lid_contact_proxy","pre_peak_span",weak=True,quick=t==peak//2)
    for t in ((peak+center)//2,peak-8,peak):
        add(t,"lid_lift_proxy","wrist_peak",weak=True,quick=t==peak-8)
    hinge=measured_hinge(r,a)
    if hinge:
        for key,t in list(hinge.items())[:3]:
            for delta in (-8,0,8):
                add(t+delta,"lid_motion" if key!="last_062" else "lid_lowering",
                    f"hinge_{key}_{delta:+d}",quick=delta==0)
    for phase,lo,hi,kind,quality in (
        ("part_transport",g+12,release-20,"first_grip_transport","part"),
        ("sponge_pickup",s+12,label["intervals"]["wipe"][0]-1,"sponge_lift","sponge_pickup"),
        ("wipe",label["intervals"]["wipe"][0]+16,w-24,"first_sponge_interval","wipe"),
        ("replacement_transport",pick+12,place-20,"replacement_carry","replace"),
        ("closure",place+24,n-16,"post_replacement_tail","close"),
    ):
        if hi<lo:continue
        idx=np.arange(lo,hi+1)
        if phase=="wipe":
            moving=np.linalg.norm(a[idx+4,7:10]-a[idx,7:10],axis=1)>.001
            supported=(a[idx,15]<0)&(q[idx,69]>.85)&(q[idx,69]<1.665)
            low=a[idx,9]<=np.median(a[idx,9])
            idx=idx[moving&supported&low]
            if not len(idx):continue
        for j,k in enumerate(np.linspace(0,len(idx)-1,5 if phase=="wipe"else 3).astype(int)):
            add(idx[k],phase,kind,weak=bool(label["flags"][quality]),quick=j==(2 if phase=="wipe"else 1))
    r.update(hinge=hinge,weak_label_flags=label["flags"],intervals=label["intervals"])
    return [labels[t]for t in sorted(labels)],events


def main():
    assert __debug__ and not DST.exists()
    start=time.monotonic()
    all_rows=[];events=[];scenes=[];proprio=[];targets=[];priors=[];language=None
    for r,label,q,a,text in sources():
        if language is None:language=text
        assert text==language
        selected,changes=select(r,label,q,a)
        ix=np.array([v["tick"]for v in selected])
        assert len(np.unique(ix))==len(selected)
        r.update(first_row=len(all_rows),queries=len(selected))
        all_rows.extend(selected);events.extend(changes);scenes.append(r)
        proprio.append(q[ix]);targets.append(a[ix[:,None]+np.arange(16)])
        priors.append(a[np.maximum(ix-1,0)])
    print("plan",len(all_rows),"quick",sum(v["quick"] for v in all_rows),flush=True)
    print("phases",Counter(v["phase"]for v in all_rows),flush=True)
    print("edges",Counter((v["hand"],v["lead"])for v in events),flush=True)
    if "--plan" in sys.argv:return
    from gr00t.utils.video_utils import _build_decoder
    from numpy.lib.format import open_memmap
    ROOT.mkdir(exist_ok=True,parents=True)
    restart="--recover" in sys.argv
    if restart:
        staging,=ROOT.glob(".build-*")
        assert staging.is_dir() and not staging.is_symlink()
        assert not any((staging/"diagnostic").iterdir())
        assert {p.name for p in (staging/"inputs").iterdir()}=={k+".npy" for k in VIEWS}
    else:
        staging=ROOT/f".build-{os.getpid()}"
        staging.mkdir()
    inputs=staging/"inputs"
    truth=staging/"diagnostic"
    inputs.mkdir(exist_ok=restart);truth.mkdir(exist_ok=restart)
    arrays={name:open_memmap(inputs/(name+".npy"),mode="r+" if restart else "w+",dtype="uint8",shape=(len(all_rows),*shape))
            for name,(_,shape)in VIEWS.items()}
    for key,(_,shape) in VIEWS.items():
        assert arrays[key].dtype==np.uint8 and arrays[key].shape==(len(all_rows),*shape)
    for r in scenes:
        s=r["first_row"];n=r["queries"]
        idx=np.array([x["tick"]for x in all_rows[s:s+n]])
        max_pts_error=0.
        r["view_hashes"]={}
        for key,(name,shape) in VIEWS.items():
            p=Path(r["path"])/"videos"/("observation.images."+name)/"chunk-000/file-000.mp4"
            decoder=_build_decoder(str(p),{"num_ffmpeg_threads":1})
            assert len(decoder)==r["frames"] and abs(decoder.metadata.average_fps-30)<1e-5
            media=decoder.get_frames_at(indices=idx)
            frame=media.data.numpy()
            assert frame.dtype==np.uint8 and frame.shape==(n,*shape)
            max_pts_error=max(max_pts_error,float(np.max(np.abs(media.pts_seconds.numpy()*30-idx))))
            arrays[key][s:s+n]=frame
            r["view_hashes"][key]=arrhash(frame)
            del decoder,media,frame
        assert max_pts_error<1e-4
        r["max_pts_error_frames"]=max_pts_error
        print("decoded",r["episode"],s+n,round(time.monotonic()-start,1),flush=True)
    for a in arrays.values():a.flush()
    np.save(inputs/"joint_pos.npy",np.concatenate(proprio))
    dump(inputs/"language.json",{"task":language})
    np.save(truth/"action.npy",np.concatenate(targets))
    np.save(truth/"prior.npy",np.concatenate(priors))
    dump(truth/"events.json",events)
    dump(truth/"windows.json",all_rows)
    dump(truth/"scenes.json",scenes)
    meta=dict(split="dev",evaluation_only=True,episodes=len(scenes),frames=233289,queries=len(all_rows),
              quick=sum(v["quick"]for v in all_rows),split_lock=SPLIT_LOCK,source_lock=PUBLIC_LOCK,
              label_lock=LABEL_LOCK,horizon=16,physics_hz=50,media_hz=30,
              seconds=round(time.monotonic()-start,2),preparation=sha(__file__),
              hashes={str(p.relative_to(staging)):sha(p)for d in (inputs,truth)for p in sorted(d.iterdir())})
    dump(staging/"index.json",meta)
    assert not DST.exists()
    staging.rename(DST)
    print("ready",sha(DST/"index.json"),meta,flush=True)


if __name__=="__main__":
    main()
