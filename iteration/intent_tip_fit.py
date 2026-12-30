"""Fit two matched CPU residuals with identical inputs and varying wrist/TCP losses.

Use the existing 802/49 split. All dev windows are excluded from every fit.
Fusion2 itself has previously been selected with this dev set.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from torch.nn import functional as F

from intent_tip import DIR, TCP, point, signals, network
from landing_model import point_features, Landing, cfg

torch.set_num_threads(1)


def read(p):
    return torch.load(p, map_location="cpu", mmap=True, weights_only=True)


@torch.no_grad()
def data():
    d = read("out/landing/combined.pt")
    f = read("out/approach-study/front/inside/cache.pt")
    # The early approach cache has no measured orientation before row 72.
    # Live inference bypasses that prefix. Never fill missing state from targets.
    idx = d["ix"]>=72
    d = {k:v[idx] for k,v in d.items()}
    keys,order = (f["episode"].long()*100000+f["ix"]).sort()
    assert (keys.diff()>0).all()
    i = order[torch.searchsorted(keys,d["episode"]*100000+d["ix"])]
    for key in ("episode","ix","dev","target","body"):
        assert torch.equal(d[key],f[key][i]), key
    arm = f["arm"][i]
    torch.testing.assert_close(arm[:,:6],d["arm"])
    assert (d["target"][:,:,22]>0).all()
    x = torch.cat([d[k] for k in ("vis","arm","body")],1)
    p = point_features(d["points"])[0]
    branches = []
    for k in (4,5):
        z = read(f"out/landing/models/land-fusion-{k}.pt")
        assert z["info"]["config"]==cfg(k)
        net = Landing(True)
        net.load_state_dict(z["net"])
        net.eval()
        outputs, phase = [], []
        for b in torch.arange(len(x)).split(128):
            u = ((x[b]-z["mx"])/z["sx"]).clamp(-5,5)
            pred,goal,_ = net(d["images"][b].float()/127.5-1,u,p[b])
            outputs.append(pred[:,:,:21]*z["sy"]+z["my"])
            phase.append(goal[:,9].sigmoid())
        branches.append((torch.cat(outputs),torch.cat(phase)))
        print("Frozen head completed",k,len(x),flush=True)
    y,prob = [torch.stack(z).mean(0) for z in zip(*branches)]
    obs = signals(arm,d["body"],y,prob)
    # The deployed controller repeats the first decoded command for four ticks.
    # Average the expert's physical points, avoiding averaging quaternion signs.
    targets = d["target"][:,:4,:18]
    return dict(x=obs,ep=d["episode"],idx=d["ix"],dev=d["dev"],up=d["up"].bool(),
                target=targets,y=y,prob=prob,arm=arm,body=d["body"])


def fit(d,mode,seed):
    train = ~d["dev"]
    x = d["x"]
    mean = x[train].mean(0)
    std = x[train].std(0).clamp_min(.01)
    z = ((x-mean)/std).clamp(-5.,5.)
    length = TCP if mode=="tcp" else 0.
    delta = (point(d["target"],length).mean(1)-point(d["y"][:,0],length)).flatten(1)
    ids = torch.where(train)[0]
    target = (delta/.025).clamp(-5.,5.)
    torch.manual_seed(seed)
    net = network(z.shape[1])
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    for epoch in range(18):
        if epoch==14:
            opt.param_groups[0]["lr"] = .0005
        for b in ids[torch.randperm(len(ids))].split(512):
            loss = F.smooth_l1_loss(net(z[b]),target[b],beta=.4)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    torch.save(dict(net=net.state_dict(), mean=mean,std=std,mode=mode,seed=seed),
               DIR/f"{mode}-{seed}.pt")
    with torch.no_grad():
        return net.eval()(z).reshape(-1,2,3)*.025


def main():
    assert __debug__ and not torch.cuda.is_initialized()
    DIR.mkdir(parents=True,exist_ok=True)
    d=data()
    assert torch.isfinite(d["x"]).all()
    tr,dev = ~d["dev"],d["dev"]
    ids = [set(d["ep"][m].tolist()) for m in (tr,dev)]
    assert len(ids[0])==802 and len(ids[1])==49 and ids[0].isdisjoint(ids[1])
    pred = {}
    for seed in (331,332):
        for mode in ("wrist","tcp"):
            pred[f"{mode}-{seed}"] = fit(d,mode,seed)[dev]
            print("Fitted",mode,seed,flush=True)
    # Only compact dev recommendations and command values for repeatable reporting.
    torch.save(dict(data={k:v[dev] for k,v in d.items() if k!="x"},pred=pred,
                    train_windows=int(tr.sum())),DIR/"dev.pt")
    assert not torch.cuda.is_initialized()


if __name__=="__main__":
    main()
