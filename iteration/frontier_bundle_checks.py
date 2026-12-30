"""Offline CPU preflight of the pinned inventory and wire protocol.

Run after frontier_bundle.py. All outputs go under out/recheck/frontier-bundle.
Runs in the research checkout. It is not a container or policy inference test.
"""
from pathlib import Path
import os
import sys
from frontier_bundle import (BLOCKERS, CK, FIT, MODULES, OUT, ROOT, WEIGHTS,
                             fingerprint, groups, read, reference, require, save, sha)

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  HF_HUB_CACHE=str(ROOT/".cache/hub"), TRANSFORMERS_OFFLINE="1",
                  ECM_CHECKPOINT=str(CK), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT/"iteration"), str(ROOT/"ecm2027_sim_track"),
                str(ROOT/".cache/tree-libs")]

import importlib
import importlib.metadata as md
import json
import io
import unittest


def verify_inventory():
    manifest = read(OUT/"manifest.json")
    expected = {(role,str(p)) for role,paths in groups().items() for p in paths}
    records = manifest["records"]
    require(fingerprint(records)==manifest["manifest_fingerprint"] and
            manifest["total_bytes"]==sum(r["size"] for r in records) and
            manifest["mandatory_refactors"]==BLOCKERS, "stale manifest")
    require(len(records) == len(expected) and
            {(r["role"], r["path"]) for r in records} == expected, "unexpected file list")
    for row in records:
        path = ROOT/row["path"]
        require(path.is_file() and path.stat().st_size == row["size"], f"size mismatch {path}")
        require(sha(path) == row["sha256"], f"hash mismatch {path}")
    return manifest


def wire_tests():
    """Use actual protobuf serialization and the published Python client without sockets."""
    import phase_client
    import test_phase_client
    from robofinals.distributed.grpc_policy import PolicyClient
    from unittest.mock import Mock
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_phase_client)
    results = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    require(results.testsRun >= 9 and results.wasSuccessful() and not results.skipped, stream.getvalue())
    # Neither the adapter nor the upstream stub should depend on a live server here.
    calls = []
    def rpc(name, request_serializer, response_deserializer, **kwargs):
        def handle(request, **kw):
            payload = request_serializer(request)
            calls.append(name)
            if name.endswith("/Step"):
                decoded = phase_client.pb.ActionBatch.FromString(payload)
                require(len(decoded.actions)==2 and all(len(a.values)==20 for a in decoded.actions),
                        "wrong action batch on wire")
            return response_deserializer(test_phase_client.reply().SerializeToString())
        return handle
    channel = Mock()
    channel.unary_unary.side_effect = rpc
    client = PolicyClient(channel)
    ctx = phase_client.BatchAdapter(client, lambda i: test_phase_client.Context(i, object()))
    require(ctx.step() and len(calls)==2, "wire protocol did not issue a single batch step")
    require(calls==['/ecm27.policy.v1.Policy/GetObservation','/ecm27.policy.v1.Policy/Step'],
            f"unexpected RPC service {calls}")
    return {"tests_passed":results.testsRun,"wire_methods":calls,
            "transport":"serialized protobuf with in-process fake channel, no sockets"}


def specialist_checks():
    """Strict CPU state-dict shape checks. No model output or GPU initialization."""
    import torch
    import numpy as np
    from contact_model import Contact
    from carry_model import Carry
    from finish_model import Finish
    from front_fit import Front
    from inside_fit import Inside
    from landing_model import Landing
    from aim_model import Aim
    from mv_fit import MultiView
    from pack_gate import Release
    from additional_lid import MoreViews
    from sponge_follow import Sponge
    from rim_follow import VisualFinish
    from packing_continuity import ContinuousSeat
    from safetensors import safe_open
    from eval_galbot import task, ck
    from phase_prompt_test import OPEN
    require(ck == str(CK) and task == read("out/approach-study/phase/instruction.json")["original"],
            "unexpected task prompt or checkpoint path")
    require(OPEN == read("out/approach-study/phase/instruction.json")["opening"], "prompt drift")
    require(not torch.cuda.is_initialized(), "unexpected CUDA initialization")
    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    def strict(net, state):
        net.load_state_dict(state, strict=True)
        require(all(torch.isfinite(x).all().item() for x in net.state_dict().values()),
                "nonfinite specialist parameters")
    spec = reference()
    controller = load(FIT/"0-13832.pt")
    require(controller["info"]["step"] == 13832 and controller["info"]["mode"] == "projection",
            "unexpected adapter metadata")
    strict(torch.nn.Sequential(torch.nn.Linear(24,192),torch.nn.SiLU(),torch.nn.Linear(192,1536)),
           controller["adapter"])
    nets = [Front, Inside, lambda: Contact("wrist"), lambda: Landing(True), lambda: Landing(True),
            Aim, Aim, MultiView, MultiView, Carry, Carry, Finish, Finish]
    for path, ctor in zip(WEIGHTS, nets, strict=True):
        blob = load(path)
        strict(ctor(), blob if "alltrain-1" in path else blob["net"])
    with safe_open(str(CK/"model.safetensors"), framework="pt", device="cpu") as m:
        keys = m.keys()
        for name, head in controller["heads"].items():
            matches = [key for key in keys if key.endswith("action_head."+name)]
            require(len(matches)==1,f"cannot identify head {name}")
            shape=m.get_slice(matches[0]).get_shape()
            require(shape[0]>10 and list(head.shape)==shape[1:], f"incompatible head {name}")
    # Force reads of named CPU calibration files. The active RimRelease disables
    # body-distance gates. Preserve finite raw bounds, then apply overrides at runtime.
    guard = MoreViews()
    VisualFinish(spec['center_drive'],spec['upper_drop'])
    Sponge(True,True)
    ContinuousSeat()
    gate = Release()
    bounds = np.stack([gate.lo,gate.hi])
    require(bounds.shape == (2,5) and np.isfinite(bounds).all() and (bounds[0]<=bounds[1]).all(),
            "invalid release bounds")
    require(not torch.cuda.is_initialized(), "unexpected CUDA initialization")
    contact = [read(f"out/contact-policy/models/alltrain-{k}.json") for k in (0,1)]
    require(contact[0]["draw_hash"] == contact[1]["draw_hash"] and
            contact[0]["seed"]==contact[1]["seed"]==27, "contact model pairing")
    # Export only task and finite constants. No development features or scene identifiers.
    save("inference.json", dict(reference=spec, task=str(task), opening=OPEN,
                                release_bounds=bounds.tolist(), rim_disable_body_bounds=True,
                                contact_draw_hash=contact[0]["draw_hash"], contact_seed=27,
                                checkpoint_step=13832, command_prefix=4, control_hz=50))
    return {"checked_cpu_specialists":len(nets), "adapter_loaded":True,
            "verified_head_shapes":len(controller["heads"]), "checkpoint_tensor_headers":len(keys),
            "lid_bank_shape":list(guard.bank.shape),"cuda_initialized":torch.cuda.is_initialized(),
            "runtime_forward_tested":False, "release_bounds_exported":True}


def main():
    require(Path.cwd().resolve()==ROOT and __debug__,"run from project root with assertions enabled")
    def offline(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.bind"}:
            raise RuntimeError("preflight forbids network activity")
    sys.addaudithook(offline)
    manifest=verify_inventory()
    print("Allowlist checked",flush=True)
    report={"manifest_fingerprint":manifest["manifest_fingerprint"],
            "ready_for_submission":False, "working_tree_required":True,
            "blockers":BLOCKERS, "tested_gpu":False, "image_built":False}
    search_path=sys.path.copy()
    try:
        report["rpc"]=wire_tests()
    finally:
        # The wire tests put the upstream checkout first, which shadows iteration/policy.py.
        sys.path[:]=search_path
    print(report["rpc"],flush=True)
    for name in MODULES:
        importlib.import_module(name)
    import approach_confirm
    import policy
    require(Path(policy.__file__).resolve()==ROOT/"iteration/policy.py", "wrong policy module")
    require(callable(approach_confirm.build_policy), "missing frozen controller constructor")
    report["imports"]=len(MODULES)
    print("Project imports",len(MODULES),flush=True)
    report["specialists"]=specialist_checks()
    report["inference_sha256"]=sha(OUT/"inference.json")
    report["remaining"]=[
        "Validate frontier_bundle_client.py with the actual backbone, batch resets and evaluator RPC.",
        "Measure serial lane latency and peak memory under the maximum environment batch.",
        "Replace project and training reads in blockers with inference.json or remove development checks.",
        "Run isolated multi-environment and GPU forward tests in an authorized image builder environment."
    ]
    report["local_versions"]={k:md.version(k) for k in
        ("grpcio","protobuf","numpy","torch","lerobot","transformers","safetensors","huggingface-hub",
         "pandas","pyarrow","scipy","av")}
    save("preflight.json",report)
    print("Verified",report["specialists"],flush=True)


if __name__ == "__main__":
    main()
