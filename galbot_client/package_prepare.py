"""Prepare a private CPU build from a pinned evaluation and local base assets."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from archive import UBUNTU, MANIFEST, TAG_KEY, _base, _blob
from image import BASE_REVISION, G1_DIR, PROJECT
from package_worker import require, save, sha


TOOLS = {
    "skopeo": "1802f4706bb0f3f5a7a43e61c6ecef2adcfff567d454eb0052aeb5769885302c",
    "umoci": "1d322e1f1d8b5c23991b76c390fc35d1cabbbac06cd553d0a4eaf37510c75cb8",
}


def prepare(assets, evaluation, output):
    require(re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", evaluation), "invalid evaluation name")
    eval_data = (G1_DIR / "eval" / evaluation / "plan.json").read_bytes()
    reference = json.loads(eval_data)
    selected = reference["base"]
    checkpoint = Path(selected["checkpoint"])
    run = checkpoint.parent.name
    require(re.fullmatch(r"[a-z][a-z0-9-]*", run), "invalid training run")
    require(re.fullmatch(r"checkpoint-[0-9]+", checkpoint.name), "invalid step")
    require(PROJECT / checkpoint == G1_DIR / "selected" / run / checkpoint.name,
            "unknown selected checkpoint")
    upstream = G1_DIR / "runs" / run
    require(PROJECT / selected["source_checkpoint"] == upstream / "model" / run / checkpoint.name,
            "mismatched training run")
    weights = json.dumps(reference["weights"], sort_keys=True).encode()
    require(hashlib.sha256(weights).hexdigest() == selected["sha256"], "checkpoint pin mismatch")
    train_data = (upstream / "train.json").read_bytes()
    train = json.loads(train_data)
    require(train["model"] == BASE_REVISION, "base model mismatch")
    recipe = train.get("recipe", "g1")
    require(recipe in ("g1", "d6", "full-range"), "unknown data recipe")
    dataset = "train-d6" if recipe == "d6" else "train-v2"
    index = G1_DIR.parent / "g1-data" / dataset / "train-index.json"
    require(sha(index) == train["dataset_sha256"], "TRAIN index mismatch")
    require(("iteration/g1d6_codec.py" in reference["sources"]) or recipe != "d6",
            "D6 codec pin missing")
    output.mkdir(mode=0o700, exist_ok=False)
    base = output / "base"
    (base / "blobs/sha256").mkdir(parents=True)
    _base(assets / "base", base)
    raw = (assets / "base" / _blob(UBUNTU)).read_bytes()
    for digest in (UBUNTU, json.loads(raw)["config"]["digest"]):
        path = _blob(digest)
        shutil.copyfile(assets / "base" / path, base / path)
        require("sha256:" + sha(base / path) == digest, "base metadata changed")
    save(base / "oci-layout", {"imageLayoutVersion": "1.0.0"})
    save(base / "index.json", {"schemaVersion": 2, "manifests": [
        {"mediaType": MANIFEST, "digest": UBUNTU, "size": len(raw),
         "annotations": {TAG_KEY: "ubuntu-24.04"}}]})
    (output / "tools").mkdir()
    for name, expected in TOOLS.items():
        tool = output / "tools" / name
        shutil.copyfile(assets / "tools" / name, tool)
        require(sha(tool) == expected, "verification tool mismatch")
        tool.chmod(0o700)
    (output / "eval-reference.json").write_bytes(eval_data)
    (output / "train-reference.json").write_bytes(train_data)
    inputs = sorted(x for x in output.rglob("*") if x.is_file())
    with (output / "inputs.sha256").open("x") as stream:
        for name in inputs:
            stream.write(f"{sha(name)}  {name.relative_to(output)}\n")
    return {"variant": selected["variant"], "checkpoint": selected["sha256"],
            "dataset": train["dataset_sha256"], "recipe": recipe,
            "inputs": sha(output / "inputs.sha256")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(prepare(**vars(parser.parse_args()))))
