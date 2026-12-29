"""Explicit inventory for the frozen C68 fusion2 runtime candidate. No image build.

Run from the project root with .train-env/bin/python -B iteration/frontier_bundle.py.
This reads allowlisted files and streams their hashes. It does not copy weights.
The separate CPU checks run with iteration/frontier_bundle_checks.py.
"""
from pathlib import Path
import ast
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/recheck/frontier-bundle"
REFERENCE = Path("out/recheck/phase-full/92907/plan.json")
CK = Path("pilot/batch-1798098725/checkpoints/001000/pretrained_model")
FIT = Path("out/approach-study/confirm/fit/0-85260")
GROOT = "373d34e2723d928870157d07dc216a19a624b5bb"
COSMOS = "9ce19a195e423419c349abfc86fd07178b230561"
MODULES = """
additional_lid aim_data aim_model aim_policy approach_confirm approach_jump
approach_tracking benchmark carry_data carry_events carry_model carry_policy
contact_eval contact_frames contact_model finish_data finish_model finish_pack
finish_policy front_data front_eval front_fit geometry ground_data ground_native
guarded_pickup inside_data inside_fit joint_data joint_eval joint_features
joint_model landing_frames landing_left landing_model landing_points landing_policy
lid_guard live_model mv_fit mv_pick opening_trial pack_gate packing_continuity
packing_live packing_variants phase_client phase_open_fit phase_prompt_test
policy progress_watch rim_anchor rim_follow rim_policy rim_track runtime_paths
seat_check seat_guard settled_lid sponge_contact sponge_fit sponge_follow
sponge_motion temporal_pick tray_geometry
""".split()
WEIGHTS = """
out/approach-study/front/front.pt out/approach-study/phase/short.pt
out/contact-policy/models/alltrain-1.pt
out/landing/models/land-fusion-4.pt out/landing/models/land-fusion-5.pt
out/finish/aim/6.pt out/finish/aim/7.pt
out/finish/multiview/models/0.pt out/finish/multiview/models/1.pt
out/carry/events/4.pt out/carry/events/5.pt
out/finish/models/6.pt out/finish/models/7.pt
""".split()
CALIBRATION = """
iteration/kinematics.json out/finish/head.json out/finish/occupied.npy
out/finish/lid/prototypes.npy out/approach-study/confirm/lid-evidence-v1.npz
out/finish/rim-fit.npz out/finish/rim-drive.npz out/finish/marker.npz
out/finish/sponge-motion.npz out/finish/sponge-contact.npz
""".split()
# These are startup requirements in the current research checkout. None of
# these incidental inputs should be shipped as a data or host path dependency.
BLOCKERS = {
    "out/approach-study/phase/instruction.json": "opening_trial.py checks the phase prompt. Use inference.json instead",
    "out/contact-policy/models/alltrain-0.json": "contact_eval.py checks paired draw hash and seed. Use inference.json instead",
    "out/contact-policy/models/alltrain-1.json": "contact_eval.py checks paired draw hash and seed. Use inference.json instead",
    str(FIT / "ready.json"): "approach_confirm.py checks step. Pin checkpoint_step from inference.json",
    "pilot/lid-root": "live_model.py reads a local path on import",
    "out/galbot-live/report-path": "progress_watch.py reads a local report path on import",
    "pilot/batch1_16/meta/tasks.parquet": "eval_galbot.py reads the task on import. Use inference.json instead",
    "out/carry/data.pt": "pack_gate.py recomputes percentiles from training data. Use inference.json instead",
    "out/anchor-check/manifest.csv": "Joint.check needs dev examples. Keep parity check outside live initialization",
    "out/joint-pilot/features/": "development features for Joint.check",
    "out/joint-pilot/frames/": "development camera fixture for Joint.check"
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(rel):
    return json.loads((ROOT / rel).read_text())


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / name
    data = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temp = dst.with_name(dst.name + "." + str(os.getpid()) + ".pending")
    temp.write_text(data)
    temp.replace(dst)


def reference():
    conf = read(REFERENCE)
    expected = read("out/approach-study/confirm/guardedC68.json")[0]
    del expected["scene_seed"]
    spec = conf["reference"]
    require(conf["stage"] == "guardedC68" and spec == expected, "C68 provenance mismatch")
    require(spec["fit"] == str(FIT) and spec["approach"] == "fusion2" and
            spec["aim"] == "mv-direct" and spec["carry_pair"] == 2 and spec["event_study"] and
            spec["finish_pair"] == 3 and spec["sponge_followup"] == "confirm" and
            spec["track_rule"] == "continuous" and spec["pack_mode"] == "original" and
            spec["sponge_method"] == "aligned-central" and spec["extra_lid"] and
            not spec["pickup_correction"], "unexpected policy variant")
    require(read(FIT/"ready.json")["step"] == 13832, "unexpected adapter")
    require(read(CK/"config.json")["base_model_path"] == "nvidia/GR00T-N1.7-3B", "base changed")
    return spec


def hub(name, rev, files):
    rel = Path(".cache/hub") / ("models--nvidia--" + name)
    ref = rel/"refs/main"
    require((ROOT/ref).read_text().strip() == rev, f"{name} revision mismatch")
    return [ref] + [rel/"snapshots"/rev/path for path in files]


def groups():
    groot = hub("GR00T-N1.7-3B", GROOT, [
        "config.json", "model.safetensors.index.json",
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "LICENSE", "NOTICE"])
    require(set(read(groot[2])["weight_map"].values()) == {groot[3].name,groot[4].name},
            "unexpected GR00T shard names")
    cosmos = hub("Cosmos-Reason2-2B", COSMOS, [
        "chat_template.json", "config.json", "merges.txt", "preprocessor_config.json",
        "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json"])
    local = [CK / x for x in ("config.json", "model.safetensors", "policy_preprocessor.json",
             "policy_postprocessor.json", "policy_postprocessor_step_0_groot_action_unpack_unnormalize_v2.safetensors",
             "policy_preprocessor_step_2_groot_n1_7_pack_inputs_v1.safetensors")]
    for pipeline in local[2:4]:
        for step in read(pipeline)["steps"]:
            if "state_file" in step:
                require(CK/step["state_file"] in local, "processor required unlisted state file")
    interface = Path("ecm2027_sim_track/robofinals")
    return {
        "base": groot, "tokenizer": cosmos, "checkpoint": local,
        "specialist": [FIT/"0-13832.pt", *map(Path, WEIGHTS)],
        "calibration": list(map(Path, CALIBRATION)),
        "client": [interface/"__init__.py", interface/"distributed/chamber_schema.py",
                   interface/"distributed/grpc_policy.py", interface/"distributed/policy_v1_pb2.py"],
        "prototype": [Path("iteration/frontier_bundle.py"), Path("iteration/frontier_bundle_client.py")],
        "code_for_review": [Path("iteration")/(name + ".py") for name in MODULES]
            + [Path("eval_galbot.py"), Path("train_galbot.py"),
               Path("ecm2027_sim_track/examples/policy_docker/example_policy.py")],
    }


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fin:
        for chunk in iter(lambda: fin.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory():
    reference()
    records = []
    seen = set()
    for role, paths in groups().items():
        for path in paths:
            require(not path.is_absolute() and ".." not in path.parts and path not in seen,
                    f"invalid path {path}")
            seen.add(path)
            src = ROOT/path
            # Do not traverse trees, inspect arbitrary new symlinks, or package link targets.
            resolved = src.resolve(strict=True)
            if not resolved.is_relative_to(ROOT):
                track = (ROOT/"ecm2027_sim_track").resolve()
                roots = {"base": track.parent/"weights",
                         "tokenizer": Path.home()/".cache/huggingface/hub/models--nvidia--Cosmos-Reason2-2B",
                         "client": track, "code_for_review": track}
                require(role in roots and path.parts[0] in {".cache", "ecm2027_sim_track"} and
                        resolved.is_relative_to(roots[role]), f"unrecognized external file {path}")
            require(resolved.is_file() and src.stat().st_size > 0, f"not a regular asset {path}")
            if path.suffix == ".py":
                ast.parse(src.read_text(), filename=str(path))
            before = src.stat()
            digest = sha(src)
            after = src.stat()
            require((before.st_size, before.st_mtime_ns, before.st_ino) ==
                    (after.st_size, after.st_mtime_ns, after.st_ino), f"asset changed during read {path}")
            records.append(dict(role=role, path=str(path), size=after.st_size, sha256=digest,
                                dereference=resolved != src))
        print(role, len(paths), "checked", flush=True)
    return records


def fingerprint(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    records = inventory()
    result = dict(format=1, source="guardedC68", checkpoint_step=13832,
                  purpose="Offline manifest for local review. Not a Docker context or standalone certificate.",
                  ready_for_submission=False, mandatory_refactors=BLOCKERS,
                  total_bytes=sum(r["size"] for r in records), records=records,
                  manifest_fingerprint=fingerprint(records))
    save("manifest.json",result)
    print(len(records),result["total_bytes"],result["manifest_fingerprint"])

