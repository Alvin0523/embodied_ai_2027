"""Audit the packaged ELF loader and the dependency paths used by CPU inference.

Run after package_verify.py verify with the outer test interpreter. The probe uses
the unmodified entrypoint, substituting only the neural network on CPU. It does
not create namespaces, mount filesystems, require a daemon or start a GPU.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from package_worker import require, save


# The only code added to the child is an offline audit, outside the image.
PROBE = """
import json, sys
from pathlib import Path
import flash_attn_2_cuda
from safetensors import safe_open

bundle = Path.cwd().parent.resolve()
index = json.loads(Path("checkpoint/model.safetensors.index.json").read_text())["weight_map"]
shapes = {}
for name in sorted(set(index.values())):
    with safe_open("checkpoint/" + name, framework="pt", device="cpu") as weights:
        keys = weights.keys()
        assert set(keys) == {k for k, v in index.items() if v == name}
        for key in keys:
            shapes[key] = weights.get_slice(key).get_shape()
assert len(shapes) == len(index)

modules = set()
for mod in tuple(sys.modules.values()):
    filename = getattr(mod, '__file__', None)
    if filename and not filename.startswith("<"):
        modules.add(Path(filename).resolve())
unbundled = {p.name for p in modules if not p.is_relative_to(bundle)}
assert not unbundled, sorted(unbundled)

maps = set()
for raw in Path('/proc/self/maps').read_text().splitlines():
    fields = raw.split(maxsplit=5)
    if len(fields) == 6 and 'x' in fields[1] and fields[5].startswith('/'):
        maps.add(Path(fields[5]).resolve())
foreign = {p.name for p in maps if not p.is_relative_to(bundle)}
driver = {n for n in foreign if n.startswith(('libcuda.so.', 'libnvidia-'))}
assert not foreign - driver, sorted(foreign - driver)
assert any(p.name == "ld-linux-x86-64.so.2" for p in maps)
assert any(p.name.startswith("flash_attn_2_cuda.") for p in maps)
print("AUDIT", json.dumps({"tensors": len(shapes), "mapped_executables": len(maps),
                          "external_driver_objects": sorted(driver), "module_files": len(modules)}))
"""


def check(folder):
    from galbot_client.test_entrypoint import _CHILD, _FiniteEvaluator, _loopback
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only probe")
    require(__debug__, "assertions must be active")
    receipt = json.loads((folder / "receipt.json").read_text())
    verification = json.loads((folder / "verification.json").read_text())
    source = json.loads((folder / "provenance.json").read_text())
    require(verification["archive_sha256"] == receipt["sha256"], "unexpected archive")
    require(verification["status"] == "verified", "verify inventory first")
    cfg = folder / "build/oci/blobs/sha256" / receipt["config"][7:]
    settings = json.loads(cfg.read_text())["config"]
    require(settings["User"] == "65532:65532", "expected nonroot image")
    root = folder / "bundle/rootfs"
    lib = root / "usr/lib/x86_64-linux-gnu"
    command = [str(lib / "ld-linux-x86-64.so.2"), "--inhibit-cache", "--library-path",
               f"{lib}:{root}/opt/python/lib", str(root / "opt/python/bin/python3.12"), "-Bu"]
    env = dict(item.split("=", 1) for item in settings["Env"])
    env.update(CUDA_VISIBLE_DEVICES="", PATH=f"{root}/opt/python/bin:{root}/usr/bin")
    width = source["action_width"]
    require(width in (20, 24), "unknown checkpoint encoding")
    require(source["prefix"] == 4 and source["wire_dim"] == 20, "loopback fixture needs 4 and 20")
    require(_CHILD.count("320*b") == 1, "unexpected entrypoint test revision")
    child = _CHILD.replace("320*b", f"{16 * width}*b") + PROBE
    if width == 24:
        # Keep the synthetic two-column rotation representation nondegenerate.
        blank = "torch.zeros(b, 40, 132, dtype=torch.bfloat16)"
        require(child.count(blank) == 1, "unexpected CPU mock revision")
        child = child.replace(blank, "torch.nn.functional.one_hot(torch.tensor([3, 7, 12, 16]), "
                              "132).sum(0).to(torch.bfloat16).expand(b, 40, 132) * 0.75")
    evaluator = _FiniteEvaluator(4, {2: [1]})
    with tempfile.TemporaryDirectory(dir=folder) as home, _loopback(evaluator):
        env.update(HOME=home, HF_HOME=home + "/hf", TMPDIR=home,
                   ECM27_EVAL_ENDPOINT=os.environ["ECM27_EVAL_ENDPOINT"])
        out = subprocess.run([*command, "-c", child], cwd=root / "app", env=env,
                             text=True, capture_output=True, timeout=300)
    if out.returncode:
        print(out.stderr, flush=True)
        raise RuntimeError("bundled dynamic linker check failed")
    require(len(evaluator.plant.sent) == 5 and evaluator.gets == 2, "unexpected step count")
    require(all(x.shape == (4, 20) for x in evaluator.plant.sent), "unexpected output shape")
    summary, = [json.loads(row[6:]) for row in out.stdout.splitlines() if row.startswith("AUDIT ")]
    summary.update(status="passed", action_width=width, loader="bundled Ubuntu",
                   device="CPU", network="stand-in", archive_sha256=receipt["sha256"])
    save(folder / "runtime.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(strict=True))
