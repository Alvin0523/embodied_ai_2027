"""CPU translation residual for frozen fusion2 on the initial approach to the lid.

No trial state or score inputs. This module never changes rotation, grip, base,
role, phase or permission. The output is for isolated development tests only.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DIR = Path("out/recheck/intent-tip")
TCP = .25572
ROOT_PROXY = .210
OPEN_HALF = .0687
CAP = .012
THRESHOLD = .35


def pose(code):
    """Decode the same pair of 6-D rotation row vectors used by geometry.decode."""
    xyz = code[..., :6].unflatten(-1, (2, 3))
    r, v = code[..., 6:18].unflatten(-1, (2, 2, 3)).unbind(-2)
    r = F.normalize(r, dim=-1)
    w = F.normalize(torch.linalg.cross(r, v), dim=-1)
    rot = torch.stack([r, torch.linalg.cross(w, r), w], dim=-2)
    return xyz, rot


def point(code, length=TCP, side=0.):
    xyz, rot = pose(code)
    return xyz - length * rot[..., :, 0] + side * rot[..., :, 1]


def signals(measurement, body, prediction, probability):
    """All four proposed rows originate from the current forward call."""
    xyz, rot = pose(measurement)
    y, r = pose(prediction)
    gap = y - xyz[:, None]
    lever = TCP * (r[..., :, 0] - rot[:, None, ..., :, 0])
    return torch.cat((measurement, body, gap.flatten(1), lever.flatten(1),
                      (gap-lever).flatten(1), prediction[:, :, 18:21].flatten(1),
                      probability[:, None]), dim=1)


def network(n):
    return nn.Sequential(nn.Linear(n, 96), nn.SiLU(), nn.Linear(96, 64),
                         nn.SiLU(), nn.Linear(64, 6))


def bounded(delta, probability):
    norm = delta.norm(dim=-1, keepdim=True).clamp_min(CAP)
    return (delta * (CAP / norm)) * (probability >= THRESHOLD)[:, None, None]


class Tip:
    """Apply to the arithmetic mean of both fusion2 proposals, before decoding.

    Call only on the opener, before the existing handoff. Pass measured FK
    wrists [1, 2, 4, 4], the standard 12 odometry features, first-step to
    fourth-step proposals [4, 21], average lift probability and past row count.
    """
    def __init__(self, mode="tcp"):
        if mode not in ("tcp", "wrist"):
            raise ValueError(mode)
        self.pairs = []
        for seed in (331, 332):
            state = torch.load(DIR/f"{mode}-{seed}.pt", map_location="cpu", weights_only=True)
            assert state["mode"] == mode and state["seed"] == seed
            model = network(len(state["mean"]))
            model.load_state_dict(state["net"])
            self.pairs.append((model.eval(), state))

    @torch.no_grad()
    def __call__(self, fk_wrists, body, y, probability, count):
        if count < 72 or probability < THRESHOLD:
            return y
        assert y.shape == (4, 21) and body.shape == (1, 12) and fk_wrists.shape == (1,2,4,4)
        measured = torch.cat([fk_wrists[:,:,:3,3].flatten(1),
                              fk_wrists[:,:,:2,:3].flatten(1)],1)
        prob = y.new_tensor([float(probability)])
        x = signals(measured, body, y[None], prob)
        pred = [net(((x-z["mean"])/z["std"]).clamp(-5.,5.)) for net,z in self.pairs]
        delta = bounded(torch.stack(pred).mean(0).view(1,2,3)*.025, prob)[0]
        out = y.clone()
        out[0,:6] += delta.flatten()
        assert torch.isfinite(out).all() and torch.equal(out[:,6:],y[:,6:])
        assert (delta.norm(dim=-1) <= CAP+1e-6).all()
        return out
