"""Pair 49 existing development-only camera windows with current public EEF.

Only inputs/joint_pos.npy is actor input. diagnostic/base.npy is an independent
postprocessing reference for teacher-forced action-error comparisons. It is
never available for a live query. The live inverse always uses current B[t].
"""
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from g1_dev_prepare import SENSORS, PUBLIC_LOCK, sha, read, sources, dump
from g1_world_codec import encode, decode, observe, _matrix

ROOT=Path("out/recheck/g1-world")
DST=ROOT/"development-only"
REF=Path("out/recheck/g1-dev/eval-only")
LOCK="2ccb4f91da4bb116a323d1151724802f080e18bf34e967519b497969a1bf2e46"


def describe(values):
    return dict(n=len(values),mean=float(values.mean()),median=float(np.median(values)),
                p90=float(np.percentile(values,90)),max=float(values.max()),
                above10=float(np.mean(values>10.)))


def stale_errors(actions,base):
    world=encode(actions,base)
    rec=decode(world,base)
    assert np.array_equal(rec[...,14:],actions[...,14:]) and np.max(abs(rec-actions))<5.e-7
    stale=decode(world,np.broadcast_to(base[:,:1],base.shape))
    truth,guess=[z[:,:,:14].reshape(len(z),16,2,7).astype("d")for z in (actions,stale)]
    errs=1000*np.linalg.norm(guess[...,:3]-truth[...,:3],axis=-1)
    delta=np.linalg.norm(base[:,:,:3,3]-base[:,:1,:3,3],axis=-1)*1000
    relative=base[:,:1,:3,:3].swapaxes(-2,-1)@base[:,:,:3,:3]
    degrees=np.rad2deg(Rotation.from_matrix(relative.reshape(-1,3,3)).magnitude()).reshape(delta.shape)
    stats={}
    for t in (1,3,7,15):
        moved=delta[:,t]>5
        stats[t]={"moved_windows":int(moved.sum()),"all_wrist_mm":describe(errs[:,t].ravel()),
                  "moved_wrist_mm":describe(errs[moved,t].ravel()),"moved_angle_deg":describe(degrees[moved,t])}
    return stats


def main():
    if not __debug__:raise RuntimeError("enable checks")
    start=monotonic()
    assert not DST.exists()
    assert sha(REF/"index.json")==LOCK and sha(SENSORS)==PUBLIC_LOCK
    ref=read(REF/"index.json")
    assert ref["evaluation_only"] and ref["split"]=="dev" and ref["queries"]==3519
    for path in ("inputs/joint_pos.npy","diagnostic/windows.json","diagnostic/action.npy"):
        assert sha(REF/path)==ref["hashes"][path]
    windows=read(REF/"diagnostic/windows.json")
    actu=np.load(REF/"diagnostic/action.npy")
    joints=np.load(REF/"inputs/joint_pos.npy")
    expected={v["episode"]:v for v in read(SENSORS)["records"]}
    assert len(expected)==49 and {w["episode"]for w in windows}==set(expected)
    state=np.empty((len(windows),99),"f")
    bases=np.empty((len(windows),16,4,4),"d")
    valid=np.zeros(len(windows),dtype=bool)
    series=[]
    total=0
    for row,label,q,a,task in sources():
        i=row["episode"]
        meta=expected[i]
        obs=SENSORS.parent.parent/"observations"/f"{i:03}.pt"
        assert sha(obs)==meta["sensors_sha256"]
        data=torch.load(obs,map_location="cpu",weights_only=True)
        assert data["episode"]==i and data["split"]=="dev" and row["action_hash"]==data["action_hash"]
        assert np.array_equal(q,data["joint_pos"].numpy())
        pos,rot=[data[k].numpy()for k in ("eef_pos","eef_quat")]
        st,b,side,rs=observe(q,pos,rot,return_sides=True)
        w=encode(a,b)
        reconstructed=decode(w,b)
        assert np.array_equal(a[:,14:],reconstructed[:,14:])
        err=float(np.max(abs(a-reconstructed)))
        assert err<5.e-7
        xy=float(np.max(np.linalg.norm(side[:,0]-side[:,1],axis=-1)))
        re=float(np.max(abs(rs[:,0]-rs[:,1])))
        assert max(xy,re)<2e-5
        # Optional independent measured root comparison, only for the two
        # available full dev examples. Values cannot enter the model tensors.
        root_check=None
        if i in (541,601):
            import sys
            sys.path.append("ecm2027_sim_track/.venv/lib/python3.12/site-packages")
            import h5py
            source=Path(f"out/recheck/generalist-dev-original/{i}")
            sig=read(source/"source.json")
            assert sig["episode"]==i and sig["split"]=="dev" and sig["action_hash"]==row["action_hash"]
            name="galbot_success.hdf5"
            assert sha(source/name)==sig["files"][name]["sha256"] and row["offset"]==0
            with h5py.File(source/name,"r")as f:
                d=f["data/demo_0"]
                key="articulation/robot/root_pose"
                root=np.concatenate((d["initial_state/"+key][()],d["states/"+key][()]))[:len(a)]
            root_check=dict(meters=float(np.max(np.linalg.norm(b[:,:3,3]-root[:,:3],axis=-1))),
                matrix=float(np.max(abs(b[:,:3,:3]-_matrix(root[:,3:].astype("d"))))))
            assert max(root_check.values())<2.e-5
        ix=np.array([j for j,w in enumerate(windows)if w["episode"]==i])
        ticks=np.array([windows[j]["tick"]for j in ix])
        all_t=ticks[:,None]+np.arange(16)
        assert len(ix)>0 and not valid[ix].any()
        assert np.array_equal(q[ticks],joints[ix]) and np.array_equal(a[all_t],actu[ix])
        state[ix]=st[ticks]
        bases[ix]=b[all_t]
        valid[ix]=True
        total+=len(a)
        series.append(dict(episode=i,frames=len(a),queries=len(ix),sensors_sha256=meta["sensors_sha256"],
                           action_hash=row["action_hash"],joint_hash=row["state_sha256"],offset=row["offset"],
                           round_trip=err,side_m=xy,side_rot=re,root_check=root_check))
    assert len(series)==49 and total==233289 and valid.all() and np.isfinite(state).all() and np.isfinite(bases).all()
    assert np.array_equal(state[:,:77],joints)
    stale=stale_errors(actu,bases)
    out=ROOT/f".dev-{os.getpid()}"
    (out/"inputs").mkdir(parents=True)
    (out/"diagnostic").mkdir()
    hashes={}
    for k,d in (("inputs/joint_pos.npy",state),("diagnostic/base.npy",bases)):
        np.save(out/k,d,allow_pickle=False)
        assert np.array_equal(d,np.load(out/k))
        hashes[k]=sha(out/k)
    index=dict(split="dev",evaluation_only=True,episodes=49,frames=total,queries=len(state),horizon=16,
                reference_lock=LOCK,public_lock=PUBLIC_LOCK,hashes=hashes,windows=ref["hashes"]["diagnostic/windows.json"],
                codec=sha("iteration/g1_world_codec.py"),preparation=sha(__file__),records=series,
                state_shape=list(state.shape),base_shape=list(bases.shape),max_command_error=max(r["round_trip"]for r in series),
                max_bilateral_m=max(r["side_m"]for r in series),stale_base_error=stale,seconds=round(monotonic()-start,2))
    dump(out/"index.json",index)
    assert not DST.exists()
    out.rename(DST)
    print("DEV",len(series),total,len(state),index["max_command_error"],index["max_bilateral_m"])
    print("stale base errors",stale)
    print("PASS",sha(DST/"index.json"))


if __name__=="__main__":
    main()
