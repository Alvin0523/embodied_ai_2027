"""HTX-only C68 RPC prototype. Launch only against an authorized evaluator.

Use the project root, the same environment as phase-full.sh and no arguments.
The offline test has its own entry point and never calls main().
"""
from copy import deepcopy
from pathlib import Path
import os
import sys

from frontier_bundle import CK, OUT, ROOT, read, require, sha

# Local policy.py must win over the upstream policy package.
sys.path[:0] = [str(ROOT/"iteration"), str(ROOT), str(ROOT/".cache/tree-libs"),
                str(ROOT/"ecm2027_sim_track")]
sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  HF_HUB_CACHE=str(ROOT/".cache/hub"), ECM_CHECKPOINT=str(CK))

import numpy as np
from phase_client import BatchAdapter, _chunk


class Episode:
    """Stage a proposal once, then advance command history only on confirmed Step.

    Other private caches can advance when predict runs. BatchAdapter keeps
    unaffected proposals across a confirmed pre-execution failure and discards
    the whole episode on reset. A partial block must never be replanned.
    """
    def __init__(self, policy):
        self.policy = policy
        self.accepted = 0
        self._staged = None

    def predict(self, obs):
        p = self.policy
        require(self._staged is None and self.accepted == 4*len(p.cmd),
                "incomplete command block")
        result = _chunk(p.predict(obs))
        require(4*len(p.cmd) == self.accepted + 4, "unexpected command history")
        # The research controller appends its first four rows speculatively.
        # Withhold this exact tensor until every one of those rows was accepted.
        self._staged = p.cmd.pop()
        require(np.array_equal(self._staged.numpy(), result), "proposal differs from C68 history")
        return result

    def on_accepted(self, row):
        index = self.accepted % 4
        require(self._staged is not None and np.array_equal(row, self._staged[index].numpy()),
                "accepted a row outside the current proposal")
        self.accepted += 1
        if self.accepted % 4 == 0:
            self.policy.cmd.append(self._staged)
            self._staged = None


class C68Factory:
    """One pristine controller. Each episode receives independent mutable state.

    Share only the stateless Whole.build path, inference modules, projection,
    loaded tensor dictionaries and normalizers. Spatial.step uses the original
    prompt, so the opening-only global prompt switch is never entered in C68.
    BatchAdapter invokes the controllers serially in a single thread.
    """
    def __init__(self, p):
        require(not p.cmd and not p.trace and not p.authorized and not p.guard_log and
                p.transfer is None and p.carry_tick is None and p.release_tick is None and
                p.finish.allow_tick is None and p.finish.close_tick is None and
                p.spatial is not None and not hasattr(p.spatial,"history") and
                p.wrist.mode=="veto" and p.wrist.local is None and p.smooth is None and
                p.pack_mode=="original" and p.finish.sponge.confirm_wrist,
                "expected pristine C68 fusion2")
        self._original = p
        items = [p.m, p.proj, p.stats, p.z, p.spec]
        models = [p.m.net, p.h, p.ad, p.net, p.opener, *p.wrist.old.models]
        for bank in (p.spatial.variants, p.ensemble, p.finish.models, p.wrist.aim.ensemble):
            require(len(bank)==2, "invalid specialist pair")
            for net, weights in bank:
                models.append(net)
                items.append(weights)
        for net in models:
            net.eval().requires_grad_(False)
        self._shared = {id(x): x for x in items + models}

    def __call__(self, index):
        # Each deepcopy must start with a NEW memo. The lane index never enters inference.
        p = deepcopy(self._original, dict(self._shared))
        require(p.m is self._original.m and p.finish is not self._original.finish and
                p.guard is not self._original.guard and p.cmd is not self._original.cmd,
                "mutable controller was shared")
        return Episode(p)


def load_factory():
    require(__debug__ and Path.cwd().resolve()==ROOT, "require assertions and project cwd")
    report = read(OUT/"preflight.json")
    require(sha(OUT/"inference.json")==report["inference_sha256"], "inference export changed")
    cfg = read(OUT/"inference.json")
    require(cfg["command_prefix"]==4 and cfg["control_hz"]==50 and
            cfg["reference"]["approach"]=="fusion2", "wrong configuration")
    from approach_confirm import build_policy
    from joint_features import task
    require(task==cfg["task"], "unexpected task prompt")
    # Intentionally retain the exact local research constructor. This still
    # runs Joint.check and requires the fixtures listed in preflight.json.
    p, step = build_policy("guardedC68",0,[cfg["reference"]])
    require(step==cfg["checkpoint_step"]==13832,"wrong checkpoint")
    bounds = np.array(cfg["release_bounds"])
    require(np.array_equal(np.stack([p.drop_gate.lo,p.drop_gate.hi])[:,:3], bounds[:,:3]) and
            np.isneginf(p.drop_gate.lo[3:]).all() and np.isposinf(p.drop_gate.hi[3:]).all(),
            "release bounds changed")
    return C68Factory(p)


def main():
    import grpc
    from robofinals.distributed.grpc_policy import PolicyClient
    endpoint = os.environ["ECM27_EVAL_ENDPOINT"]
    require(bool(endpoint.strip()), "missing evaluator endpoint")
    factory = load_factory()
    with grpc.insecure_channel(endpoint, options=[("grpc.max_receive_message_length",64<<20)]) as channel:
        grpc.channel_ready_future(channel).result(timeout=300*60)
        batch = BatchAdapter(PolicyClient(channel), factory)
        while True:
            batch.step()


if __name__ == "__main__":
    main()
