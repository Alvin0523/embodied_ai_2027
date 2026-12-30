"""Paired dispersion of absolute root and public world commands around lid motion.
Training only. Hinge-derived landmarks are diagnostic labels, never policy inputs.
"""
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from g1_world_codec import observe, encode, d6
from g1_data import require, js, write, sha
from generalist_codec_recover_snapshot import Overlay, PILOT, RECOVERY
from generalist_codec_expand_sources import h5py

ROOT = Path("out/recheck/g1-world")
BAR = Path("out/recheck/generalist-render/bar-v18/index.json")
RIGHT = Path("out/recheck/claude-evidence/right-first.json")


def dispersion(a):
    p, r = a[:,:3], Rot.from_quat(a[:,3:])
    err = np.linalg.norm(p-p.mean(0), axis=-1)*1000
    theta = (r.mean().inv()*r).magnitude()*180/np.pi
    return {"xyz_rms_mm":float(np.mean(err**2)**.5), "xyz_med_mm":float(np.median(err)),
            "xyz_90_mm":float(np.percentile(err,90)), "rot_rms_deg":float(np.mean(theta**2)**.5),
            "xyz_std_mm":(p.std(0)*1000).tolist()}


def main():
    started = monotonic()
    require(sha(BAR.read_bytes())=="0a35daa0d215fb1d9e2a930d286858cfbcf3c0afe396f3cd1f2e02c740994611","bar source")
    require(sha(RIGHT.read_bytes())=="1a0fa128f0955fc149e7568f2af72659292ca777e98e8a4f1b22c71e3b1a487c","group")
    right = {v["source_id"]:v for v in js(RIGHT)["records"]}
    ds = Overlay([PILOT,RECOVERY,RECOVERY/"retry"])
    catalog = js(BAR)["records"]
    require(len(catalog)==802 and len(right)==483,"size")
    groups = defaultdict(list)
    labels = ["start","onset_m64","onset_m32","onset_m16","onset","onset_p16","onset_p48","mid","stable"]
    for j,r in enumerate(catalog):
        i = r["episode"]
        if not j%100:
            print("TRAIN",j,"elapsed",round(monotonic()-started,2),flush=True)
        require(r["split"]=="train" and r["action_hash"]==ds.rows[i]["action_hash"],i)
        if not r["active_valid"]:continue
        side = r["active"]
        path,info,src = ds.source(i,verify=False)
        require(src==r["source"] and info["frames"]==r["frames"],i)
        ticks = np.array([0,*[r["onset"]+k for k in (-64,-32,-16,0,16,48)],r["mid"],r["stable_tick"]])
        require(ticks.min()>=0 and ticks.max()<r["frames"],(i,ticks))
        which, inv = np.unique(ticks+info["offset"],return_inverse=True)
        with h5py.File(path,"r") as f:
            data = f["data/demo_0"]
            q,p,quat,a = [data[k][which][inv] for k in ("obs/joint_pos","obs/eef_pos","obs/eef_quat","actions")]
        state,b = observe(q,p,quat)
        world = d6.decode(encode(a,b))
        pose = np.stack([a,world])[:,:,7*side:7*side+7].astype("d")
        groups[("left","right")[side]].append(pose)
        if i in right:
            m=right[i]
            require(side==1 and m["onset"]==r["onset"] and m["source_action_sha256"]==r["action_hash"],i)
            groups["right_first"].append(pose)
            if m["true_reset"]:groups["right_first_reset"].append(pose)
    out = dict(split="train",labels=labels,bar_sha256=sha(BAR.read_bytes()),right_sha256=sha(RIGHT.read_bytes()),groups={})
    for name,samples in groups.items():
        a=np.stack(samples)
        result=out["groups"][name]=dict(episodes=len(samples))
        print(name,len(samples),flush=True)
        for h,label in enumerate(labels):
            result[label] = pair = {k:dispersion(a[:,j,h]) for j,k in enumerate(("local","world"))}
            print(label, *[round(p[m],2)for m in ("xyz_rms_mm","rot_rms_deg")for p in pair.values()],flush=True)
    require(len(groups["right_first"])==483 and len(groups["right_first_reset"])==75,"group coverage")
    write(ROOT/"dispersion.json",out)


if __name__=="__main__":
    main()
