"""Build a local prototype from a pinned eval reference. Run on CPU only."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from archive import UBUNTU, build
from image import (BASE_REVISION, CLIENT, COSMOS_REVISION, GROOT_MODULES, NVIDIA, PROJECT,
                   PROTOCOL, WHEELS, plan)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, indent=2)
        f.write("\n")


def repository(source, expected, paths):
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True)
    require(head.strip() == expected, "upstream revision mismatch")
    # Read each tracked file directly from its pinned commit.
    for name in paths:
        original = subprocess.check_output(["git", "-C", str(source), "show", expected + ":" + name])
        require((source / name).read_bytes() == original, f"changed upstream source {name}")


def package(folder):
    train = json.loads((folder / "train-reference.json").read_text())
    ref = json.loads((folder / "eval-reference.json").read_text())
    cfg = ref["base"]
    pinned = ref["weights"]
    ck = Path(cfg["checkpoint"])
    digest = hashlib.sha256(json.dumps(pinned, sort_keys=True).encode()).hexdigest()
    require(digest == cfg["sha256"], "selected weight pin mismatch")
    require(ck.parts[:4] == ("out", "recheck", "g1", "selected") and ".." not in ck.parts,
            "expected a pinned local checkpoint")
    state = json.loads((ck / "trainer_state.json").read_text())
    require(ck.name == f"checkpoint-{state['global_step']}", "step mismatch")
    require(train["model"] == BASE_REVISION, "unexpected source model")
    require(train["nvidia"] == "83485ee431d67abd90f3d7032e917df368bef05f", "unexpected SDK")
    repository(NVIDIA, train["nvidia"],
               [f"gr00t/{k}.py" for k in GROOT_MODULES] + ["LICENSE", "ATTRIBUTIONS.md"])
    sim = "9759226b84e46bb157df43878368c5a8b226f6b5"
    repository(PROJECT / "ecm2027_sim_track", sim, [f"robofinals/{k}" for k in PROTOCOL] + ["LICENSE"])
    width, groups = plan(ck)
    client = [f"galbot_client/{n}" for n in CLIENT]
    if width == 24:
        client.append("iteration/g1d6_codec.py")
    for name in client:
        require(sha(PROJECT / name) == ref["sources"][name], f"client revision mismatch {name}")
    for name, digest_file in pinned.items():
        p = Path(name)
        require(p.parent == ck and p.is_file() and not p.is_symlink(), "untrusted checkpoint input")
        if p.suffix != ".safetensors":
            require(sha(p) == digest_file, f"metadata mismatch {p.name}")
    # Weight shards are verified as they stream into the layer.
    for i, item in enumerate(groups["checkpoint"]):
        source = str(ck / Path(item.name).name)
        groups["checkpoint"][i] = replace(item, sha256="sha256:" + pinned[source])

    inventory = {}
    for group, items in groups.items():
        for i, item in enumerate(items):
            expected = item.sha256
            if not expected:
                expected = "sha256:" + (hashlib.sha256(item.source).hexdigest()
                                       if isinstance(item.source, bytes) else sha(item.source))
                items[i] = replace(item, sha256=expected)
            require(item.name not in inventory, "duplicate file")
            inventory[item.name] = [item.size, expected]
    print("verified revisions and metadata", cfg["variant"], digest, "width", width, flush=True)
    print("planned bytes", {k: sum(m.size for m in v) for k, v in groups.items()}, flush=True)
    save(folder / "inventory.json", inventory)
    source = {"status": "local packaging prototype",
              "checkpoint_digest": digest, "training_step": state["global_step"],
              "variant": cfg["variant"], "action_width": width,
              "dataset_index_sha256": train["dataset_sha256"], "simulator": sim,
              "nvidia": train["nvidia"], "base_model": BASE_REVISION, "cosmos": COSMOS_REVISION,
              "image_base": UBUNTU, "client": {k: ref["sources"][k] for k in client},
              "inventory_sha256": sha(folder / "inventory.json"),
              "distributions": sorted(WHEELS), "prefix": cfg["prefix"],
              "seed": 2027, "wire_dim": 20, "flow_steps": cfg["flow_steps"]}
    save(folder / "provenance.json", source)
    return groups, source


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only packaging requires hidden GPUs")
    folder = Path(sys.argv[1]).resolve(strict=True)
    os.chdir(PROJECT)
    groups, provenance = package(folder)
    receipt = build(folder / "base", folder / "build", groups.values(),
                    tag="local-prototype", prefix=provenance["prefix"],
                    seed=provenance["seed"], steps=provenance["flow_steps"],
                    wire_dim=20, workers=4, level=1)
    save(folder / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
