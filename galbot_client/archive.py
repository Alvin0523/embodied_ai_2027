"""Build an offline linux/amd64 OCI layout and Docker load archive without a daemon."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile


# Linux/amd64 manifest of the Ubuntu 24.04 Docker Official Image.
UBUNTU = "sha256:2cdbdced2e493da98397988c0b9d4da21e8d4e4294a9bda51ee17d2df95e246a"
OCI = "application/vnd.oci.image."
MANIFEST = OCI + "manifest.v1+json"
CONFIG = OCI + "config.v1+json"
LAYER = OCI + "layer.v1.tar"
TAG_KEY = "org.opencontainers.image.ref.name"
BLOCK = 2 << 20


def _json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def _digest(value):
    return "sha256:" + hashlib.sha256(value).hexdigest()


def _blob(digest):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("expected a SHA256 descriptor")
    return Path("blobs/sha256") / digest[7:]


def _safe(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts or name != path.as_posix()
            or "\\" in name or "\x00" in name or path.name.startswith(".wh.")):
        raise ValueError("unsafe layer member")
    return name


def _header(name, size, executable=False):
    item = tarfile.TarInfo(_safe(name))
    item.size = size
    item.mode = 0o755 if executable else 0o644
    item.uid = item.gid = item.mtime = 0
    return item


@dataclass(frozen=True)
class Member:
    """One approved regular file or immutable payload, with no source metadata."""

    name: str
    source: Path | bytes
    executable: bool = False
    size: int | None = None
    sha256: str | None = None

    def __post_init__(self):
        _safe(self.name)
        if self.size is None:
            size = len(self.source) if isinstance(self.source, bytes) else self.source.stat().st_size
            object.__setattr__(self, "size", size)
        if self.sha256 is not None:
            _blob(self.sha256)

    def add(self, tar):
        if isinstance(self.source, bytes):
            stream = io.BytesIO(self.source)
        else:
            if not self.source.is_file() or self.source.is_symlink():
                raise ValueError(f"expected an approved regular file for {self.name}")
            stream = self.source.open("rb")
        with stream:
            reader = _Reader(stream) if self.sha256 else stream
            tar.addfile(_header(self.name, self.size, self.executable), reader)
            if stream.read(1):
                raise ValueError(f"size changed for {self.name}")
            if self.sha256 and reader.digest() != self.sha256:
                raise ValueError(f"source hash differs for {self.name}")


@dataclass(frozen=True)
class _Directory:
    name: str

    def add(self, tar):
        info = _header(self.name, 0, executable=True)
        info.type = tarfile.DIRTYPE
        tar.addfile(info)


def _directories(names):
    # A restrictive unpack umask can otherwise hide implicitly created parents
    # from the unprivileged entrypoint. Carry each mode in a dedicated layer.
    parents = set()
    for name in names:
        if not _safe(name).startswith(("app/", "opt/python/")):
            raise ValueError("unexpected layer destination")
        parents.update(p.as_posix() for p in PurePosixPath(name).parents
                       if p.as_posix() not in (".", "opt"))
    if parents.intersection(names):
        raise ValueError("file shadows directory")
    return [_Directory(name) for name in sorted(parents)]


class _Reader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size):
        chunk = self.stream.read(size)
        self.hash.update(chunk)
        return chunk

    def digest(self):
        return "sha256:" + self.hash.hexdigest()


class _Writer:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def write(self, data):
        self.hash.update(data)
        return self.stream.write(data)

    def flush(self):
        self.stream.flush()

    def digest(self):
        return "sha256:" + self.hash.hexdigest()


def _copy_blob(base, layout, descriptor):
    src = base / _blob(descriptor["digest"])
    target = layout / _blob(descriptor["digest"])
    with src.open("rb") as raw, target.open("xb") as dest:
        reader = _Reader(raw)
        while part := reader.read(BLOCK):
            dest.write(part)
    if reader.digest() != descriptor["digest"] or descriptor["size"] != target.stat().st_size:
        raise ValueError("base blob digest or size mismatch")


def _base(base, layout):
    raw = (base / _blob(UBUNTU)).read_bytes()
    if _digest(raw) != UBUNTU:
        raise ValueError("wrong Ubuntu manifest")
    manifest = json.loads(raw)
    if manifest["mediaType"] != MANIFEST:
        raise ValueError("expected an OCI manifest")
    config = manifest["config"]
    data = (base / _blob(config["digest"])).read_bytes()
    if _digest(data) != config["digest"] or len(data) != config["size"]:
        raise ValueError("base image config mismatch")
    config = json.loads(data)
    if (config["os"], config["architecture"]) != ("linux", "amd64"):
        raise ValueError("wrong base platform")
    layers = list(manifest["layers"])
    for layer, diff_id in zip(layers, config["rootfs"]["diff_ids"], strict=True):
        _copy_blob(base, layout, layer)
        if layer["mediaType"] != LAYER + "+gzip":
            raise ValueError("unsupported base layer")
        with gzip.open(layout / _blob(layer["digest"]), "rb") as f:
            if "sha256:" + hashlib.file_digest(f, "sha256").hexdigest() != diff_id:
                raise ValueError("base DiffID mismatch")
    return layers, config


def _layer(layout, files, level, index):
    temporary = layout / f"layer-{index}.tmp"
    with ExitStack() as stack:
        dest = _Writer(stack.enter_context(temporary.open("xb")))
        if level:
            compressed = stack.enter_context(gzip.GzipFile(
                filename="", mode="wb", fileobj=dest, compresslevel=level, mtime=0))
        stream = _Writer(compressed if level else dest)
        with tarfile.open(fileobj=stream, mode="w|", bufsize=BLOCK,
                          format=tarfile.PAX_FORMAT, copybufsize=BLOCK) as tar:
            for member in sorted(files, key=lambda x: x.name):
                member.add(tar)
    digest = dest.digest()
    path = layout / _blob(digest)
    temporary.rename(path)
    print(f"layer {index} has {len(files)} files and {path.stat().st_size} bytes", flush=True)
    return ({"mediaType": LAYER + ("+gzip" if level else ""),
             "digest": digest, "size": path.stat().st_size}, stream.digest())


def _object(layout, media, obj):
    raw = _json(obj)
    digest = _digest(raw)
    (layout / _blob(digest)).write_bytes(raw)
    return {"mediaType": media, "digest": digest, "size": len(raw)}


def build(base, dest, groups, *, tag="g1", prefix=4, seed=0, steps=None, wire_dim=20,
          level=1, layout_only=False, workers=1):
    """Create a new local directory. Reuse and mutation of prior builds are refused."""
    if not re.fullmatch("[a-z0-9][a-z0-9._-]{0,63}", tag):
        raise ValueError("invalid local image tag")
    if not 0 <= level <= 9 or not 1 <= prefix <= 16 or wire_dim not in (19, 20):
        raise ValueError("invalid compression, prefix or command dimension")
    if not 0 <= seed < 2**64 or (steps is not None and steps < 1):
        raise ValueError("invalid seed or integration step count")
    groups = [list(g) for g in groups]
    names = [m.name for group in groups for m in group]
    if len(names) != len(set(names)):
        raise ValueError("duplicate layer path")
    if not names or any(not g for g in groups):
        raise ValueError("empty layer")
    groups.insert(0, _directories(names))
    dest = Path(dest)
    dest.mkdir(exist_ok=False)
    layout = dest / "oci"
    (layout / "blobs/sha256").mkdir(parents=True)
    layers, config = _base(Path(base), layout)
    config = {key: config[key] for key in ("architecture", "os", "created", "history", "rootfs")}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_layer, layout, group, level, i) for i, group in enumerate(groups)]
        for future in futures:
            descriptor, diff = future.result()
            layers.append(descriptor)
            config["rootfs"]["diff_ids"].append(diff)
            config["history"].append({"created": config["created"],
                                      "created_by": "Add Galbot policy resources"})
    env = ["PATH=/opt/python/bin:/usr/local/bin:/usr/bin:/bin",
           "PYTHONNOUSERSITE=1", "PYTHONUTF8=1", "PYTHONDONTWRITEBYTECODE=1",
           "HOME=/tmp", "HF_HOME=/tmp/huggingface", "TOKENIZERS_PARALLELISM=false",
           "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "HF_DATASETS_OFFLINE=1",
           "NO_ALBUMENTATIONS_UPDATE=1", "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
           "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
           f"GALBOT_PREFIX={prefix}", f"GALBOT_SEED={seed}", f"GALBOT_WIRE_DIM={wire_dim}"]
    if steps is not None:
        env.append(f"GALBOT_STEPS={steps}")
    config["config"] = {
        "Env": env, "WorkingDir": "/app",
        "Entrypoint": ["/opt/python/bin/python3.12", "-Bu", "-m", "galbot_client"],
        "Cmd": [], "User": "65532:65532",
        "Labels": {"org.opencontainers.image.title": "Galbot GR00T N1.7",
                   "org.opencontainers.image.base.digest": UBUNTU},
    }
    return _finish(dest, config, layers, tag, layout_only)


def _finish(dest, config, layers, tag, layout_only=False):
    layout = dest / "oci"
    cfg = _object(layout, CONFIG, config)
    manifest = _object(layout, MANIFEST, {"schemaVersion": 2, "mediaType": MANIFEST,
                                           "config": cfg, "layers": layers})
    manifest["annotations"] = {TAG_KEY: tag}
    manifest["platform"] = {"os": "linux", "architecture": "amd64"}
    index = {"schemaVersion": 2, "manifests": [manifest]}
    (layout / "oci-layout").write_bytes(_json({"imageLayoutVersion": "1.0.0"}))
    (layout / "index.json").write_bytes(_json(index))
    result = {"image": f"galbot-policy:{tag}", "manifest": manifest["digest"],
              "config": cfg["digest"], "layers": [a["size"] for a in layers]}
    if layout_only:
        return result
    docker = [{"Config": _blob(cfg["digest"]).as_posix(), "RepoTags": [result["image"]],
               "Layers": [_blob(item["digest"]).as_posix() for item in layers]}]
    with (dest / "policy.tar").open("xb") as f:
        archive = _Writer(f)
        with tarfile.open(fileobj=archive, mode="w|", bufsize=BLOCK,
                          format=tarfile.PAX_FORMAT, copybufsize=BLOCK) as tar:
            for name in ("blobs", "blobs/sha256"):
                directory = _header(name, 0, executable=True)
                directory.type = tarfile.DIRTYPE
                tar.addfile(directory)
            Member("manifest.json", _json(docker)).add(tar)
            for name in ("oci-layout", "index.json"):
                Member(name, layout / name).add(tar)
            for path in sorted((layout / "blobs/sha256").iterdir()):
                Member(path.relative_to(layout).as_posix(), path,
                       sha256="sha256:" + path.name).add(tar)
    result.update(bytes=(dest / "policy.tar").stat().st_size, sha256=archive.digest())
    return result

