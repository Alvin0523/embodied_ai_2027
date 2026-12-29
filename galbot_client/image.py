"""Offline Galbot image file planner. A build requires explicit --base and --output."""

import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re

if __package__:
    from .archive import Member, build
else:
    from archive import Member, build


PROJECT = Path(__file__).resolve().parents[1]
G1_DIR = PROJECT / "out/recheck/g1"
NVIDIA = G1_DIR / "Isaac-GR00T"
BASE_REVISION = "373d34e2723d928870157d07dc216a19a624b5bb"
COSMOS_REVISION = "9ce19a195e423419c349abfc86fd07178b230561"
COSMOS_WEIGHTS = "sha256:fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede"
HUB = PROJECT / ".cache/hub"
COSMOS = HUB / "models--nvidia--Cosmos-Reason2-2B/snapshots" / COSMOS_REVISION
BASE_MODEL = HUB / "models--nvidia--GR00T-N1.7-3B/snapshots" / BASE_REVISION
CLIENT = ("__init__.py", "__main__.py", "actions.py", "client.py", "g1.py")
PROTOCOL = ("__init__.py", "distributed/chamber_schema.py",
            "distributed/grpc_policy.py", "distributed/policy_v1_pb2.py")
PYLIB = "opt/python/lib/python3.12"
SITE = PYLIB + "/site-packages"
WHEELS = frozenset("""
absl-py accelerate albucore albumentations annotated-types attrs certifi charset-normalizer
cloudpickle diffusers dill dm-tree docstring-parser einops eval-type-backport filelock
flash-attn fsspec grpcio huggingface-hub idna imageio importlib-metadata jinja2 lazy-loader
markdown-it-py markupsafe mdurl mpmath networkx numpy nvidia-cublas-cu12 nvidia-cuda-cupti-cu12
nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12
nvidia-cufile-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12
nvidia-cusparselt-cu12 nvidia-nccl-cu12 nvidia-nvjitlink-cu12 nvidia-nvshmem-cu12
nvidia-nvtx-cu12 opencv-python-headless packaging pandas pillow protobuf psutil pyarrow
pydantic pydantic-core pygments python-dateutil pytz pyyaml regex requests rich safetensors
scikit-image scipy setuptools shtab six sympy termcolor tifffile tokenizers torch torchvision
tqdm transformers triton typeguard typing-extensions typing-inspection tyro tzdata urllib3
wrapt zipp
""".split())
# This subset includes the data modules pulled in by the NVIDIA model registry.
# Deliberately exclude replay policies, rollout tools and all experiment scripts.
GROOT_MODULES = """
__init__ configs/__init__ configs/base_config configs/data/__init__
configs/data/data_config configs/data/embodiment_configs configs/model/__init__
configs/model/gr00t_n1d7 configs/training/__init__ configs/training/training_config
data/__init__ data/collator/__init__ data/collator/collators data/dataset/__init__
data/dataset/factory data/dataset/fast_sharded_dataset data/dataset/lerobot_episode_loader
data/dataset/sharded_mixture_dataset data/dataset/sharded_single_step_dataset
data/embodiment_tags data/interfaces data/state_action/action_chunking
data/state_action/pose data/state_action/state_action_processor data/stats data/types
data/utils model/__init__ model/base/model_pipeline model/gr00t_n1d7/__init__
model/gr00t_n1d7/gr00t_n1d7 model/gr00t_n1d7/image_augmentations
model/gr00t_n1d7/processing_gr00t_n1d7 model/gr00t_n1d7/setup model/modules/__init__
model/modules/dit model/modules/embodiment_conditioned_mlp model/modules/qwen3_backbone
model/registry policy/__init__ policy/gr00t_policy policy/policy
utils/dist_utils utils/initial_actions utils/video_utils
""".split()
NOTICE = b"""Galbot chamber service policy.
Trained on the Singapore Embodied AI Challenge for Manufacturing ECM 2027 simulation data.
Dataset https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data
Dataset revision b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59
Fine-tuned from NVIDIA GR00T N1.7 3B for the Galbot embodiment.
Vision and language backbone NVIDIA Cosmos Reason2 2B.
See bundled licenses and notices.
"""


def _check_content(data, label):
    explicit = [str(PROJECT).encode(), str(Path.home()).encode(), b"/tier1/", b"file:///"]
    if any(x in data for x in explicit) or re.search(
        rb"(?:\bhf_[a-zA-Z0-9]{24,}|\bgh[pousr]_[a-zA-Z0-9]{24,}|"
        rb"-----BEGIN [A-Z ]*PRIVATE KEY|https?://[^/\s]+:[^/\s]+@|"
        rb"[?&](?:access_token|token|X-Amz-Signature)=)", data, re.I
    ):
        raise ValueError(f"local path or credential-like material in {label}")


def _source(dest, path):
    # Materialize small files immediately so checks and packaging use the same bytes.
    data = Path(path).read_bytes()
    _check_content(data, dest)
    return Member(dest, data)


def _weight(dest, path, digest=None):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"expected regular SafeTensors file for {dest}")
    with path.open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        if not 1 <= n <= 100_000_000:
            raise ValueError("invalid SafeTensors metadata length")
        header = stream.read(n)
        _check_content(header, dest)
        tensors = json.loads(header)
    spans = sorted(v["data_offsets"] for k, v in tensors.items() if k != "__metadata__")
    offset = 0
    for start, stop in spans:
        if start != offset or stop < start:
            raise ValueError("non-contiguous SafeTensors data")
        offset = stop
    if not spans or path.stat().st_size != 8 + n + offset:
        raise ValueError(f"incorrect SafeTensors file size for {dest}")
    return Member(dest, path, sha256=digest), set(tensors) - {"__metadata__"}


def checkpoint(path):
    path = Path(path)
    files = []
    fields = {}
    for name in ("config.json", "processor_config.json", "embodiment_id.json",
                 "statistics.json", "model.safetensors.index.json"):
        member = _source("app/checkpoint/" + name, path / name)
        fields[name] = json.loads(member.source)
        files.append(member)
    config = fields["config.json"]
    processor = fields["processor_config.json"]["processor_kwargs"]
    stats = fields["statistics.json"]["new_embodiment"]
    width = len(stats["action"]["control"]["mean"])
    if (width not in (20, 24) or len(stats["state"]["joint_pos"]["mean"]) != 77
            or fields["embodiment_id.json"]["new_embodiment"] != 10
            or config["model_name"] != "nvidia/Cosmos-Reason2-2B"
            or processor["model_name"] != config["model_name"]
            or not processor["letter_box_transform"]
            or not processor["strict_action_padding_mask"]
            or not config["strict_action_padding_mask"] or not config["strict_vl_padding_mask"]):
        raise ValueError("incompatible G1 checkpoint metadata")
    if width == 24 and (config["use_percentiles"] or processor["use_percentiles"]):
        raise ValueError("D6 requires full-range control normalization")
    weights = fields["model.safetensors.index.json"]["weight_map"]
    if not weights:
        raise ValueError("missing weights")
    for shard in sorted(set(weights.values())):
        if not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", shard):
            raise ValueError("unexpected weight shard name")
        item, names = _weight("app/checkpoint/" + shard, path / shard)
        if names != {k for k, v in weights.items() if v == shard}:
            raise ValueError("weight index and shard disagree")
        files.append(item)
    return files, width


def cosmos():
    files = []
    for name in ("chat_template.json", "config.json", "generation_config.json",
                 "merges.txt", "model.safetensors", "preprocessor_config.json",
                 "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json",
                 "vocab.json"):
        dest = "app/nvidia/Cosmos-Reason2-2B/" + name
        src = (COSMOS / name).resolve(strict=True)
        if not src.is_relative_to((COSMOS.parent.parent / "blobs").resolve()):
            raise ValueError("unexpected Cosmos source")
        if name == "model.safetensors":
            item, _ = _weight(dest, src, COSMOS_WEIGHTS)
        else:
            item = _source(dest, src)
            actual = hashlib.sha1(b"blob " + str(item.size).encode() + b"\0" + item.source).hexdigest()
            if actual != src.name:
                raise ValueError("Cosmos tokenizer blob has changed")
        files.append(item)
    return files


def application(width):
    result = [_source(f"app/galbot_client/{n}", PROJECT / "galbot_client" / n) for n in CLIENT]
    if width == 24:
        result.append(_source("app/g1d6_codec.py", PROJECT / "iteration/g1d6_codec.py"))
    result.extend(_source("app/robofinals/" + name, PROJECT / "ecm2027_sim_track/robofinals" / name)
                  for name in PROTOCOL)
    result.extend(_source(f"app/gr00t/{module}.py", NVIDIA / f"gr00t/{module}.py")
                  for module in GROOT_MODULES)
    result.append(Member("app/NOTICE.txt", NOTICE))
    for label, path in (
            ("simulator.LICENSE", PROJECT / "ecm2027_sim_track/LICENSE"),
            ("Isaac-GR00T.LICENSE", NVIDIA / "LICENSE"),
            ("Isaac-GR00T.ATTRIBUTIONS.md", NVIDIA / "ATTRIBUTIONS.md"),
            ("GR00T.LICENSE", BASE_MODEL / "LICENSE"),
            ("GR00T.NOTICE", BASE_MODEL / "NOTICE")):
        result.append(_source("app/licenses/" + label, path))
    card = (COSMOS / "README.md").read_bytes()
    header = b"# NVIDIA Open Model License Agreement"
    text = card[card.index(header):card.index(b"\nextra_gated_fields:")].replace(b"\n  ", b"\n")
    _check_content(text, "Cosmos terms")
    result.append(Member("app/licenses/Cosmos-Reason2-2B.LICENSE", text + b"\n"))
    return result


def interpreter():
    executable = (NVIDIA / ".venv/bin/python").resolve(strict=True)
    if executable.name != "python3.12" or not executable.parent.parent.name.startswith("cpython-3.12."):
        raise ValueError("expected the standalone Python 3.12 environment")
    items = [Member("opt/python/bin/python3.12", executable, executable=True)]
    lib = executable.parent.parent / "lib"
    items.append(Member("opt/python/lib/libpython3.12.so.1.0", lib / "libpython3.12.so.1.0"))
    stdlib = lib / "python3.12"
    excluded = {"__pycache__", "site-packages", "dist-packages", "test", "tests",
                "idlelib", "ensurepip", "tkinter", "turtledemo", "venv"}
    for base, folders, names in os.walk(stdlib):
        folders[:] = [n for n in folders if n not in excluded and not n.startswith("config-")]
        for name in names:
            if not (name.endswith((".py", ".so", ".txt")) or name == "LICENSE"):
                continue
            source = Path(base) / name
            if source.is_symlink():
                raise ValueError("unexpected standard library symlink")
            dest = f"{PYLIB}/{source.relative_to(stdlib)}"
            if name.startswith("_sysconfigdata") and name.endswith(".py"):
                # uv records the install prefix in CPython's generated dictionary.
                data = source.read_bytes()
                for prefix in {executable.parent.parent, Path.home() / ".local/share/uv/python" /
                               executable.parent.parent.name}:
                    data = data.replace(str(prefix).encode(), b"/opt/python")
                _check_content(data, dest)
                compile(data, dest, "exec")
                items.append(Member(dest, data))
            else:
                items.append(Member(dest, source))
    return items


def distributions():
    remaining = set(WHEELS)
    owners = {}
    files = []
    versions = []
    for base in (NVIDIA / ".venv/lib/python3.12/site-packages", G1_DIR / "client-deps"):
        for metadata in sorted(base.glob("*.dist-info")):
            dist, version = metadata.name.removesuffix(".dist-info").split("-", 1)
            dist = dist.lower().replace("_", "-")
            if dist not in WHEELS:
                continue
            remaining.remove(dist)
            versions.append(dist + "==" + version)
            with (metadata / "RECORD").open(newline="") as records:
                for name, digest, size in csv.reader(records):
                    p = PurePosixPath(name)
                    if (".." in p.parts or p.is_absolute() or not p.name
                            or set(p.parts) & {"__pycache__", "tests", "test", "benchmarks"}
                            or name.endswith((".pyc", ".pyo", ".pth"))
                            or name.startswith(("torch/bin/protoc", "hopper/"))
                            or p.name in {"direct_url.json", "INSTALLER", "REQUESTED", "RECORD"}):
                        continue
                    if not digest.startswith("sha256=") or not size.isdigit():
                        raise ValueError(f"missing wheel hash for {name}")
                    if name in owners:
                        if owners[name] != (digest, size):
                            raise ValueError(f"conflicting runtime file {name}")
                        continue
                    owners[name] = (digest, size)
                    sha = base64.urlsafe_b64decode(digest[7:] + "==").hex()
                    files.append(Member(f"{SITE}/{name}", base / name,
                                        executable="/bin/" in name, size=int(size),
                                        sha256="sha256:" + sha))
    if remaining:
        raise ValueError(f"missing inference distributions {sorted(remaining)}")
    files.append(Member("app/licenses/runtime-versions.txt",
                        ("\n".join(sorted(versions)) + "\n").encode()))
    return files


def plan(path):
    saved, width = checkpoint(path)
    groups = {"python": interpreter(), "libraries": distributions(),
              "cosmos": cosmos(), "checkpoint": saved, "application": application(width)}
    return width, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="verified Ubuntu 24.04 linux/amd64 OCI layout")
    parser.add_argument("--output", type=Path, help="new local directory for OCI and policy.tar")
    parser.add_argument("--tag", default="g1")
    parser.add_argument("--prefix", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--wire-dim", type=int, choices=(19, 20), default=20)
    parser.add_argument("--level", type=int, choices=range(10), default=1)
    parser.add_argument("--layout-only", action="store_true")
    args = parser.parse_args()
    if bool(args.base) != bool(args.output):
        parser.error("to build, specify both --base and --output")
    width, groups = plan(args.checkpoint)
    print(json.dumps({"action_width": width, "plan": {
        name: {"files": len(files), "bytes": sum(x.size for x in files)}
        for name, files in groups.items()}}), flush=True)
    if args.output:
        receipt = build(args.base, args.output, groups.values(), tag=args.tag,
                        prefix=args.prefix, seed=args.seed, steps=args.steps,
                        wire_dim=args.wire_dim, level=args.level, layout_only=args.layout_only)
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()

