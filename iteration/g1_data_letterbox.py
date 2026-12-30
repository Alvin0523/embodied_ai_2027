"""Expose NVIDIA's supported square-padding transform without touching a base file."""
import hashlib
import json
import os
from pathlib import Path

SRC = Path(".cache/hub/models--nvidia--GR00T-N1.7-3B/snapshots/373d34e2723d928870157d07dc216a19a624b5bb")
ROOT = Path("out/recheck/g1-data")
DST = ROOT / "clean-letterbox"


def build():
    temp = ROOT / f".letterbox-{os.getpid()}"
    assert not DST.exists() and __debug__
    temp.mkdir()
    for name in ("model-00001-of-00002.safetensors","model-00002-of-00002.safetensors",
                 "model.safetensors.index.json","statistics.json","embodiment_id.json"):
        src = SRC/name
        dst = temp/name
        dst.symlink_to(os.path.relpath(src, temp))
        assert dst.samefile(src)
    for name in ("config.json","processor_config.json"):
        data = json.loads((SRC/name).read_text())
        section = data if name == "config.json" else data["processor_kwargs"]
        assert section["letter_box_transform"] is False
        section["letter_box_transform"] = True
        (temp/name).write_text(json.dumps(data, indent=2)+"\n")
        print(name, hashlib.sha256((temp/name).read_bytes()).hexdigest())
    temp.rename(DST)


if __name__ == "__main__":
    build()
