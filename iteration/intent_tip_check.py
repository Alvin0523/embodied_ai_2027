"""Independent development checks for fusion2 wrist/TCP translation proposals."""
import ast
import json
import os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from intent_tip import DIR, TCP, OPEN_HALF, ROOT_PROXY, THRESHOLD, CAP, pose, point, bounded, Tip
from geometry import decode, mat, fk

torch.set_num_threads(1)


def geometry_check():
    # USD uses scalar-first quaternions and composes child transforms in parent space.
    folder = Path("ecm2027_sim_track/robofinals/data/assets/galbot_one_golf_description/usd/payloads")
    text = (folder/"base.usda").read_text()
    def transform(label):
        chunk = text.split('def Xform "'+label+'"')[1][:550]
        def parse(k):
            return np.array(ast.literal_eval(chunk.split("xformOp:"+k+" = ")[1].splitlines()[0]))
        out = np.eye(4)
        out[:3,:3] = Rotation.from_quat(parse("orient")[[1,2,3,0]]).as_matrix()
        out[:3,3] = parse("translate")
        return out
    result = {}
    for side in ("left","right"):
        wrist = transform(side+"_arm_link7")
        tcp = np.eye(4)
        for part in ("arm_end_effector_mount","gripper_flange","gripper_base","gripper_tcp"):
            tcp = tcp @ transform(side+"_"+part+"_link")
        local = [np.linalg.inv(wrist) @ transform(side+"_gripper_"+key+"_finger_link")
                 for key in ("l","r")]
        links = np.stack([v[:3,3] for v in local])
        np.testing.assert_allclose(tcp[:3,3],[-TCP,0,0],atol=2e-6)
        np.testing.assert_allclose(links,[[-.2091,OPEN_HALF,0],[-.2091,-OPEN_HALF,0]],atol=.0001)
        result[side] = dict(asset_tcp_mm=(tcp[:3,3]*1000).round(3).tolist(),
                            nominal_finger_origins_mm=(links*1000).round(3).tolist())
    return result


def stats(err):
    return dict(mean_mm=err.mean(0).tolist(), p90_mm=err.quantile(.9,dim=0).tolist())


def paired(err, other, episodes):
    # Aggregate by recording first. Adjacent frames within a demonstration overlap.
    ids = episodes.unique()
    delta = torch.stack([(err-other)[episodes==e].mean() for e in ids])
    g = torch.Generator().manual_seed(1832)
    idx = torch.randint(len(ids),(5000,len(ids)),generator=g)
    ci = delta[idx].mean(1).quantile(torch.tensor([.025,.975]))
    return dict(episodes=len(ids),lower_error=int((delta<0).sum()),
                mean_delta_mm=delta.mean().item(),bootstrap_95_mm=ci.tolist())


def metrics(d, sel, shifts):
    target, original = d["target"][sel], d["y"][sel,0]
    observed = d["arm"][sel]
    raised = d["prob"][sel] >= THRESHOLD
    wanted = point(target).mean(1)
    now = point(observed)
    direction = wanted-now
    moving = direction.norm(dim=-1)>.010
    xyz, rot = pose(original)
    rx = pose(target)[1][...,:,0].mean(1)
    lever = TCP*(rot[...,:,0]-rx)
    report = dict(windows=int(sel.sum()),episodes=int(d["ep"][sel].unique().numel()),
                  enabled=int(raised.sum()),lever_error=stats(lever.norm(dim=-1)*1000),methods={})
    errors = {}
    for name, shift in shifts.items():
        delta = shift[sel]
        tip = point(original) + delta
        e = (tip-wanted).norm(dim=-1)*1000
        errors[name] = e
        def err(length,side=0.):
            return (point(original,length,side)+delta-point(target,length,side).mean(1)).norm(dim=-1)*1000
        jaw = (err(TCP,OPEN_HALF)+err(TCP,-OPEN_HALF))*.5
        motion = tip-now
        wrong = ((motion*direction).sum(-1)<0)&moving
        report["methods"][name]=dict(wrist=stats(err(0.)), tcp=stats(e),
            proxy=stats(err(ROOT_PROXY)), jaw_pair=stats(jaw),
            opposite_when_expert_moves=int(wrong.sum()),moving_hands=int(moving.sum()),
            mean_correction_mm=float(delta.norm(dim=-1).mean()*1000),
            limited_hands=int((delta.norm(dim=-1)>=CAP-1e-6).sum()))
    report["tcp_vs"]= {k:paired(errors["tcp"],errors[k],d["ep"][sel]) for k in
                       ("baseline","wrist","measured_pull")}
    return report


@torch.no_grad()
def main():
    assert __debug__ and not torch.cuda.is_initialized()
    blob = torch.load(DIR/"dev.pt",weights_only=True,map_location="cpu")
    d,pred = blob["data"],blob["pred"]
    assert d["dev"].all() and len(d["ep"].unique())==49
    # Independently decode the two raw orientation rows via the deployed action conversion.
    for k in ("y","target","arm"):
        xyz,rot=pose(d[k])
        y=decode(d[k],None,"absolute6")[...,:14].unflatten(-1,(2,7))
        torch.testing.assert_close(xyz,y[...,:3])
        torch.testing.assert_close(rot,mat(y[...,3:]),atol=1e-6,rtol=1e-5)
    shifts={"baseline":torch.zeros_like(pred["tcp-331"])}
    shifts["measured_pull"]=bounded(point(d["arm"])-point(d["y"][:,0]),d["prob"])
    for key,q in pred.items():
        shifts[key]=bounded(q,d["prob"])
    count=0
    for mode in ("wrist","tcp"):
        raw = (pred[mode+"-331"]+pred[mode+"-332"])/2
        shifts[mode] = bounded(raw,d["prob"])
        tested = Tip(mode)
        for i in range(len(d["ep"])):
            measured = torch.eye(4).expand(1,2,4,4).clone()
            measured[:,:,:3,3],measured[:,:,:3,:3] = pose(d["arm"][i:i+1])
            current=d["y"][i]
            new = tested(measured,d["body"][i:i+1],current,float(d["prob"][i]),int(d["idx"][i]))
            torch.testing.assert_close(new[0,:6]-current[0,:6], shifts[mode][i].flatten(),
                                       atol=1e-6,rtol=1e-4)
            assert torch.equal(new[1:],current[1:]) and torch.equal(new[0,6:],current[0,6:])
            assert torch.equal(tested(measured,d["body"][i:i+1],current,1.,0),current)
            count+=1
    # Spot-check actual measured joint FK against the paired order/axes in the input cache.
    checked=0
    for e in d["ep"].unique()[::9].tolist():
        f=torch.load(f"out/joint-pilot/features/{e:03d}.pt",mmap=True,map_location="cpu",weights_only=True)
        m=d["ep"]==e
        rows=torch.searchsorted(f["ix"],d["idx"][m])
        assert torch.equal(f["ix"][rows],d["idx"][m])
        w=fk(f["raw"][rows])[:,0]
        torch.testing.assert_close(w[...,:3,3]-TCP*w[...,:3,0],point(d["arm"][m]),atol=2e-6,rtol=1e-5)
        checked+=len(rows)
    report=dict(scope="Offline, teacher-forced first four command rows on existing dev split, no simulator",
        interpretation="Open-jaw offsets are geometric proxies. Targets are expert commands, not observed contact.",
        train_episodes=802,train_windows=blob["train_windows"],dev_episodes=49,dev_windows=len(d["ep"]),
        checked_online_rows=count,checked_measured_fk=checked,geometry=geometry_check(),
        cap_m=CAP,probability_min=THRESHOLD,used_gpu=torch.cuda.is_initialized())
    # Approximate onset includes 48 ticks before the training label through 36 after.
    first = torch.full((900,),100000,dtype=torch.long)
    first.scatter_reduce_(0,d["ep"][d["up"]].long(),d["idx"][d["up"]].long(),"amin")
    t=d["idx"]-first[d["ep"].long()]
    for k,sel in dict(lift=d["up"],onset=(t>=-48)&(t<=36),approach=~d["up"],
                      all_late=d["dev"]).items():
        r=metrics(d,sel,shifts)
        report[k]=r
        print(k,r["windows"],r["enabled"],"TCP mm",
              {key:round(np.mean(item["tcp"]["mean_mm"]),2) for key,item in r["methods"].items()})
        print("TCP minus wrist",r["tcp_vs"]["wrist"])
    assert not report["used_gpu"]
    (DIR/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
