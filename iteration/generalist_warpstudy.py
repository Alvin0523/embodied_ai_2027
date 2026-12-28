"""Training-only paired free-motion substitutions. Never imported by a live actor.

Use a separate CPU generator for IDs to keep the training order matched.
After select(ds, minibatch_indices), before loss:

    bank = Bank(device=ds['ix'].device)  # once for the experiment
    slots = [1, 4, 5, 6]  # leave the pair in slots 0 and 2 alone
    ids = torch.randint(len(bank), (nsteps, len(slots)), generator=warp_rng)
    ids = ids.to(ds['ix'].device)
    d = bank.substitute(d, slots, ids[k], warped=experiment_flag)

The call updates the already sliced minibatch in place. Never pass the source
dataset itself or a storage-sharing slice. Both branches remove the whole
contextualized VL sequence and use the same attention and camera layout.
"""
from pathlib import Path
import hashlib
import json
import torch

ROOT = Path("out/recheck/generalist-render/warpstudy-v1")
PIN = "b8d46827039316ee30169282d9be26c173265d5ad69e5cf04514db47381bd0b8"
FORMAT = "train-se2-v1"
COMMON = frozenset(("episode", "ix", "edge", "has_odo", "valid", "delta_mask"))
PAIRED = frozenset(("context", "feedback", "target", "state", "odometry", "future", "delta"))
MASKED = ("observed", "interactive", "spatial", "vl")
REQUIRED = {"state", "target", "context", "feedback", "future", "valid",
            "vl", "image", "att", "has_odo"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Bank:
    """Pinned, train-only substitution pairs. No simulator or dataset runtime reads."""

    def __init__(self, root=ROOT, *, device="cpu", public_key="odometry", index_hash=None):
        root = Path(root)
        if index_hash is not None and sha(root/"index.json") != index_hash:
            raise ValueError("Unexpected warpstudy manifest")
        self.meta = json.loads((root/"index.json").read_text())
        path = root/"pairs.pt"
        if (self.meta["format"] != FORMAT or self.meta["source"] != PIN
                or self.meta["split"] != "train" or not self.meta["verified"]
                or sha(path) != self.meta["sha256"]):
            raise ValueError("Unverified or inconsistent training pair bank")
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.public_key = public_key
        self.common = {k: v.to(device) for k, v in raw["common"].items()}
        self.paired = {k: v.to(device) for k, v in raw["paired"].items()}
        self.layout = {k: v.to(device) for k, v in raw["layout"].items()}
        self.device = self.common["ix"].device
        self._slots = {}
        if set(self.paired) != PAIRED or set(self.common) != COMMON:
            raise ValueError("Unexpected pair schema")
        if (set(self.layout) != {"image", "att"} or len(self) < 1
                or any(len(v) != len(self) for v in self.common.values())
                or any(v.shape[:2] != (2, len(self)) for v in self.paired.values())):
            raise ValueError("Invalid bank dimensions")

    def __len__(self):
        return self.meta["pairs"]

    @torch.no_grad()
    def substitute(self, d, slots, pair_ids, *, warped):
        """Same IDs select matched rows. Protect the independent temporal loss."""
        if type(warped) is not bool:
            raise TypeError("Set warped to a Python bool for a whole run")
        if not REQUIRED.issubset(d) or self.public_key not in d:
            raise KeyError((REQUIRED | {self.public_key}) - set(d))
        if d["target"].device != self.device:
            raise ValueError("Move Bank to the same device as training before substitution")
        if torch.is_tensor(slots):
            slots = slots.detach().cpu().tolist()
        key = tuple(int(i) for i in slots)
        if (len(set(key)) != len(key) or {0, 2}.intersection(key)
                or any(i < 0 or i >= len(d["target"]) for i in key)):
            raise ValueError("Use distinct valid substitution slots excluding 0 and 2")
        if key not in self._slots:
            self._slots[key] = torch.tensor(key, device=self.device, dtype=torch.long)
        at = self._slots[key]
        ids = torch.as_tensor(pair_ids, device=self.device, dtype=torch.long)
        if ids.shape != at.shape:
            raise ValueError("Expected one pair ID per substitution slot")
        if ids.device.type == "cpu" and ((ids < 0).any() or (ids >= len(self)).any()):
            raise IndexError("Pair index outside bank")
        records = dict(self.common)
        records.update({k: v[int(warped)] for k, v in self.paired.items()})
        if self.public_key != "odometry":
            records[self.public_key] = records.pop("odometry")
        for key, data in records.items():
            if key not in d:
                continue
            val = data.index_select(0, ids)
            if key == "has_odo" and d[key].ndim == 2:
                val = val[:, None]
            if d[key].shape[1:] != val.shape[1:]:
                raise ValueError(f"Incompatible field {key}")
            d[key].index_copy_(0, at, val.to(d[key].dtype))
        for key in MASKED:
            if key in d:
                d[key].index_fill_(0, at, 0)
        for key, data in self.layout.items():
            d[key].index_copy_(0, at, data.to(d[key].dtype).expand(len(at), -1))
        return d
