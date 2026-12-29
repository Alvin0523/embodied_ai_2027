"""Check a local OCI prototype against its approved inventory and gRPC contract."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

from package_worker import require, save, sha


TOKEN = re.compile(
    rb"(?:\bhf_[a-zA-Z0-9]{28,}|\bgh[pousr]_[a-zA-Z0-9]{30,}|\bAKIA[A-Z0-9]{16}\b|"
    rb"-----BEGIN [A-Z ]*PRIVATE KEY|https?://[^/\s]+:[^/\s]+@|"
    rb"[?&](?:access_token|token|X-Amz-Signature)=[A-Za-z0-9_-]{16,})", re.I)
PRIVATE = tuple(x.encode() for x in (str(Path.home()), str(Path.cwd().resolve()),
                                      "/tier1/" + os.environ["USER"], "/home/" + os.environ["USER"]))


def _stored(path, metadata):
    require(path.is_file() and not path.is_symlink(), "unexpected runtime link")
    attributes = path.stat()
    mode = attributes.st_mode & 0o7777
    require(mode in (0o644, 0o755), f"unexpected file mode for {path.name}")
    if path.name == "python3.12":
        require(mode == 0o755, "interpreter must be executable")
    require(attributes.st_size == metadata[0], f"size mismatch {path.name}")
    h = hashlib.sha256()
    overlap = b""
    text = path.suffix.lower() in {".py", ".json", ".txt", ".md", ".yaml", ".cfg", ".ini", ".sh"}
    with path.open("rb") as stream:
        while raw := stream.read(2 << 20):
            h.update(raw)
            buf = overlap + raw
            require(not any(x in buf for x in PRIVATE), f"private path in {path.name}")
            if text:
                require(TOKEN.search(buf) is None, f"credential-like token in {path.name}")
            overlap = buf[-512:]
    require("sha256:" + h.hexdigest() == metadata[1], f"wrong content {path.name}")
    return metadata[0]


def verify(folder):
    build = folder / "build"
    archive = build / "policy.tar"
    result = json.loads((folder / "receipt.json").read_text())
    inventory = json.loads((folder / "inventory.json").read_text())
    source = json.loads((folder / "provenance.json").read_text())
    require(sha(folder / "inventory.json") == source["inventory_sha256"], "changed inventory")
    require("sha256:" + sha(archive) == result["sha256"], "archive hash mismatch")
    with tarfile.open(archive, "r:") as f:
        keys = f.getnames()
        standard = {"manifest.json", "index.json", "oci-layout", "blobs", "blobs/sha256"}
        require(len(set(keys)) == len(keys), "duplicate archive member")
        require(all(k in standard or re.fullmatch("blobs/sha256/[a-f0-9]{64}", k)
                    for k in keys), "unexpected archive member")
        docker, = json.load(f.extractfile("manifest.json"))
        index, = json.load(f.extractfile("index.json"))["manifests"]
        require(index["digest"] == result["manifest"], "OCI manifest mismatch")
        manifest_name = "blobs/sha256/" + result["manifest"][7:]
        manifest = json.load(f.extractfile(manifest_name))
        require(docker["RepoTags"] == [result["image"]], "unexpected Docker tag")
        require(docker["Config"] == "blobs/sha256/" + result["config"][7:], "wrong config")
        require(manifest["config"]["digest"] == result["config"], "config mismatch")
        expected = ["blobs/sha256/" + layer["digest"][7:] for layer in manifest["layers"]]
        require(expected == docker["Layers"], "inconsistent layer descriptors")
        require(set(keys) == standard | set(expected) | {manifest_name, docker["Config"]},
                "unreferenced blob")
        config = json.load(f.extractfile(docker["Config"]))
    require(config["architecture"] == "amd64" and config["os"] == "linux", "wrong platform")
    require(config["config"]["Entrypoint"] ==
            ["/opt/python/bin/python3.12", "-Bu", "-m", "galbot_client"], "entrypoint drift")
    require(config["config"]["WorkingDir"] == "/app", "working directory drift")
    for medium in ("docker-archive:" + str(archive), "oci:" + str(build / "oci") + ":local-prototype"):
        # Pretty output drops the empty Cmd array. Raw output allows a byte-for-byte pin.
        inspected = subprocess.check_output([str(folder / "tools/skopeo"), "inspect",
                                             "--config", "--raw", medium])
        require("sha256:" + hashlib.sha256(inspected).hexdigest() == result["config"],
                "reader config digest mismatch")
        data = json.loads(inspected)
        require(data["config"] == config["config"], "reader config mismatch")
        require(data["rootfs"] == config["rootfs"], "reader layers mismatch")
    print("both archive readers verified", result["sha256"], flush=True)
    if not (folder / "readers.json").exists():
        save(folder / "readers.json", {"archive_sha256": result["sha256"], "config": result["config"],
                                       "docker_archive": "verified", "oci": "verified"})
    bundle = folder / "bundle"
    if not bundle.exists():
        subprocess.run([str(folder / "tools/umoci"), "unpack", "--rootless",
                        "--image", str(build / "oci") + ":local-prototype", str(bundle)], check=True)
    root = bundle / "rootfs"
    seen = set()
    count = 0
    for sub in ("app", "opt/python"):
        for base, dirs, names in os.walk(root / sub):
            require(Path(base).stat().st_mode & 0o7777 == 0o755, "package directory mode mismatch")
            count += 1
            for name in dirs:
                require(not (Path(base) / name).is_symlink(), "unexpected directory link")
            seen.update(str((Path(base) / name).relative_to(root)) for name in names)
    require(seen == set(inventory), "unexpected or absent packaged files")
    print("unpacked", len(seen), "files, validating their contents", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        size = sum(pool.map(lambda k: _stored(root / k, inventory[k]), sorted(seen)))
    report = {"status": "verified", "files": len(seen), "bytes": size,
              "manifest": result["manifest"], "archive_sha256": result["sha256"],
              "formats": ["docker-archive", "oci"], "rootless_unpack": True,
              "inventory_match": True, "directories_0755": count, "credential_pattern_matches": 0,
              "private_path_matches": 0}
    print(json.dumps(report), flush=True)
    save(folder / "verification.json", report)


def smoke(folder):
    # Import the loopback driver only in the outer test interpreter.
    from galbot_client.test_entrypoint import _CHILD, _FiniteEvaluator, _loopback
    root = folder / "bundle/rootfs"
    exe = str(root / "opt/python/bin/python3.12")
    env = {"CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1", "PATH": "/usr/bin:/bin",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "NO_ALBUMENTATIONS_UPDATE": "1", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    with tempfile.TemporaryDirectory(dir=folder) as home:
        env["HOME"] = home
        outcome = subprocess.run([exe, "-Bu", "-m", "galbot_client"], cwd=root / "app",
                                 env=env, capture_output=True, text=True, timeout=90)
        require(outcome.returncode != 0 and "ECM27_EVAL_ENDPOINT must contain" in outcome.stderr,
                "wrong no-argument entrypoint")
        evaluator = _FiniteEvaluator(4, {2: [1]})
        with _loopback(evaluator):
            env["ECM27_EVAL_ENDPOINT"] = os.environ["ECM27_EVAL_ENDPOINT"]
            completed = subprocess.run([exe, "-Bu", "-c", _CHILD], cwd=root / "app",
                                       env=env, capture_output=True, text=True, timeout=300)
        print(completed.stdout, flush=True)
        if completed.returncode:
            print(completed.stderr, flush=True)
            raise RuntimeError("offline packaged entrypoint failed")
        require(len(evaluator.plant.sent) == 5 and evaluator.gets == 2,
                "staggered reset or rejection mismatch")
        require(all(a.shape == (4, 20) for a in evaluator.plant.sent), "wrong wire dimension")
        report = {"status": "passed", "observed_batch": 4, "steps": 5, "get_observation": 2,
                  "network": "CPU stand-in", "transport": "real loopback gRPC",
                  "processor": "packaged", "cache": "empty"}
        save(folder / "entrypoint.json", report)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    {"verify": verify, "smoke": smoke}[sys.argv[2]](Path(sys.argv[1]).resolve(strict=True))
