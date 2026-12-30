"""Independent sensor-frame and changing-base parity checks, using only public development rows.
No localization, controller, model predictions or simulator calls.
"""
from pathlib import Path
import json
from time import perf_counter_ns

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from g1_dev_prepare import SENSORS, PUBLIC_LOCK, sha, read, sources, dump
from g1_world_codec import observe, encode, decode

ROOT=Path("out/recheck/g1-world")


def rot(q):
    return R.from_quat(q.reshape(-1,4)).as_matrix().reshape(q.shape[:-1]+(3,3))


def quat(m):
    return R.from_matrix(m.reshape(-1,3,3)).as_quat().reshape(m.shape[:-2]+(4,))


def main():
    assert __debug__ and sha(SENSORS)==PUBLIC_LOCK
    dev={e["episode"]:e for e in read(SENSORS)["records"]}
    row,_,q,action,_=next(x for x in sources()if x[0]["episode"]==541)
    obs=SENSORS.parent.parent/"observations/541.pt"
    assert sha(obs)==dev[541]["sensors_sha256"] and row["offset"]==0
    data=torch.load(obs,map_location="cpu",weights_only=True)
    p,u=[data[k].numpy().astype("d")for k in ("eef_pos","eef_quat")]
    assert np.array_equal(q,data["joint_pos"].numpy())
    state,b=observe(q,p,u)
    target=encode(action,b)
    # Independent SciPy check of world pose conversion.
    local=action[:,:14].reshape(-1,2,7)
    truth_p=b[:,None,:3,3]+(b[:,None,:3,:3]@local[:,:,:3,None])[...,0]
    truth_R=b[:,None,:3,:3]@rot(local[:,:,3:])
    aligned=target[:,:18].reshape(-1,2,9)
    direct_error=float(np.max(abs(truth_p-aligned[:,:,:3])))
    column_error=float(np.max(abs(truth_R[:,:,:,:2]-aligned[:,:,3:].reshape(-1,2,2,3).swapaxes(-1,-2))))
    assert max(direct_error,column_error)<5e-7
    # Negative control. Reinterpreting the upstream sensor as identity
    # (instead of X180) creates mutually inconsistent base estimates.
    _,_,bad,_=observe(q,p,quat(rot(u)*np.array([1,-1,-1])),return_sides=True)
    clash=float(np.median(np.linalg.norm(bad[:,0]-bad[:,1],axis=1)))
    assert clash>.01
    known=np.load(ROOT/"development-only/diagnostic/base.npy",mmap_mode="r")
    windows=read("out/recheck/g1-dev/eval-only/diagnostic/windows.json")
    ids=np.array([j for j,r in enumerate(windows)if r["episode"]==541])
    ticks=np.array([windows[j]["tick"]for j in ids])
    assert np.allclose(known[ids],b[ticks[:,None]+np.arange(16)],rtol=0,atol=1.e-10)
    # A synthetic coordinate change per tick, arbitrary 6-DoF, verifies that
    # neither arm nor the base trajectory is frozen at the start of a chunk.
    rng=np.random.default_rng(2519)
    transform=R.random(len(q),random_state=rng).as_matrix()
    trans=rng.normal(size=(len(q),3))
    moved_p=(transform[:,None]@p[...,None])[...,0]+trans[:,None]
    moved_u=quat(transform[:,None]@rot(u))
    moved_state,moved_b=observe(q,moved_p,-moved_u)
    moved_w=encode(action,moved_b)
    moved_local=decode(moved_w,moved_b)
    assert np.max(abs(moved_local-action))<6.e-7
    assert np.array_equal(moved_state[:,:77],q)
    assert np.allclose(moved_b[:,:3,:3],transform@b[:,:3,:3],atol=1e-12,rtol=0)
    assert np.allclose(moved_b[:,:3,3],(transform@b[:,:3,3:4])[...,0]+trans,atol=1e-12,rtol=0)
    xyz=moved_w[:,:18].reshape(-1,2,9)[:,:,:3]
    rigid_error=float(np.max(abs(xyz-((transform[:,None]@truth_p[...,None])[...,0]+trans[:,None]))))
    assert rigid_error<5.e-7
    try:
        decode(target[:16],b[0])
    except ValueError:
        pass
    else:
        raise RuntimeError("the inverse must require one pose per command")
    timing={}
    for n in [1,4,8]:
        elapsed=[]
        for j in range(256):
            x=slice(j,j+n)
            t=perf_counter_ns()
            current,base=observe(q[x],p[x],u[x])
            commands=decode(target[x],base)
            elapsed.append((perf_counter_ns()-t)/1.e6)
            assert np.array_equal(current,state[x]) and np.max(abs(commands-action[x]))<5.e-7
        timing[n]=dict(median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)))
    report=dict(split="dev",episode=541,rows=len(q),codec=sha("iteration/g1_world_codec.py"),
                scipy_world_xyz_max_m=direct_error,scipy_col_max=column_error,
                omitted_x180_median_bilateral_gap_m=clash,
                changed_basis_xyz_max_m=rigid_error,synchronous_observe_decode=timing)
    dump(ROOT/"coordinate-checks.json",report)
    print(json.dumps(report))
    print("PASS")


if __name__=="__main__":
    main()
