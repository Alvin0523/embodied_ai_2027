"""CPU-only integration of real C68 specialist initialization with stub GR00T.

The C68 controller and its trained landing heads process synthetic observations
and zero GR00T features. No live endpoint, simulator, GPU or scored evaluation.
Run .train-env/bin/python -B iteration/frontier_bundle_client_test.py.
"""
import os
import sys
from unittest.mock import Mock, patch
from contextlib import ExitStack
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1")
os.environ.pop("ECM27_EVAL_ENDPOINT",None)


def offline(event, args):
    if event in {"socket.connect","socket.getaddrinfo","socket.bind"}:
        raise RuntimeError("network operation forbidden in CPU test")


sys.addaudithook(offline)
from frontier_bundle_client import load_factory, BatchAdapter, np, require
from frontier_bundle import save, sha, OUT
from phase_client import decode
import torch
import grpc


class ZeroWhole:
    def __init__(self):
        self.net = torch.nn.Identity()

    def build(self, cameras, raw):
        return {"vl":torch.zeros((1,192,2048)), "image":torch.ones((1,192),dtype=torch.bool)}


def init_stub(p, *args, **kwargs):
    p.m = ZeroWhole()
    p.h = p.m.net
    p.ad = torch.nn.Identity()
    p.stats = {}
    p.trace = []


def exercise():
    from joint_eval import Joint
    local_path = sys.path[:]
    try:
        from test_phase_client import observation, reply, Error
    finally:
        sys.path[:] = local_path
    # CUDA device transfers and full GR00T initialization are the only model stubs.
    orig_to = torch.nn.Module.to
    def cpu_to(self, *args, **kwargs):
        if args and args[0]=="cuda":
            args = ("cpu", *args[1:])
        return orig_to(self,*args,**kwargs)
    with ExitStack() as tests:
        tests.enter_context(patch.object(grpc,"insecure_channel",side_effect=AssertionError("no channel")))
        tests.enter_context(patch.object(Joint,"__init__",init_stub))
        tests.enter_context(patch.object(Joint,"check",lambda self: None))
        tests.enter_context(patch.object(torch.Tensor,"cuda",lambda self: self))
        tests.enter_context(patch.object(torch.nn.Module,"cuda",lambda self: self))
        tests.enter_context(patch.object(torch.nn.Module,"to",cpu_to))
        factory = load_factory()
        print("Loaded C68 with zero GR00T stub", flush=True)
        lanes = [factory(i) for i in range(27)]
        fields = ["cmd","trace","guard","guard.history","guard.patches","guard.recent",
                  "guard.audit","guard_log","transition","probs","spatial","spatial.log",
                  "wrist","wrist.aim","wrist.aim.history","wrist.old","wrist.old.buffer",
                  "finish","finish.log","finish.sponge","finish.sponge.views",
                  "finish.seat","finish.seat.history","rim","rim.tracker","rim.tracker.log",
                  "drop_gate","grip_history","carry_log"]
        def field(x, path):
            node = x.policy
            for key in path.split("."):
                node = getattr(node,key)
            return node
        for name in fields:
            require(len({id(field(x,name)) for x in lanes})==27, "state alias: "+name)
        for lane in lanes:
            p = lane.policy
            original = factory._original
            require(p.m is original.m and p.proj is original.proj and
                    p.wrist.old.models[0] is original.wrist.old.models[0] and
                    p.wrist.aim.ensemble[0][0] is original.wrist.aim.ensemble[0][0] and
                    p.spatial.variants[0][0] is original.spatial.variants[0][0] and
                    p.finish.models[0][0] is original.finish.models[0][0] and
                    p.ensemble[0][0] is original.ensemble[0][0], "duplicate weights")
        exemplar = lanes[0]
        obs = decode(observation())
        direct = factory(1).policy
        for _ in range(3):
            expected = direct.predict(obs)[:4]
            proposal = exemplar.predict(obs)
            np.testing.assert_array_equal(proposal,expected)
            for j,row in enumerate(proposal):
                exemplar.on_accepted(row)
                require(4*len(exemplar.policy.cmd)==exemplar.accepted-(j+1)%4,
                        "speculative command history leaked")
        print("Three blocks match serial C68", flush=True)
        require(all(not x.policy.cmd and not x.policy.transition for x in lanes[1:]), "lane interference")
        try:
            lanes[1].predict(obs)
            lanes[1].predict(obs)
        except ValueError as exc:
            require(str(exc)=="incomplete command block","unexpected exception")
        else:
            raise RuntimeError("replanned partial proposal")
        # A reset in slot zero after a failed Step discards its pending block
        # but must leave slot one's pending row and private caches untouched.
        instances = []
        def make_slot(i):
            ctx = factory(i)
            instances.append(ctx)
            return ctx
        client = Mock()
        client.get_observation.side_effect = [reply(),reply(expired=(0,))]
        client.step.side_effect = [reply(),Error(grpc.StatusCode.FAILED_PRECONDITION),
                                   reply(),reply(),reply(),reply(ended=(1,)),reply()]
        batch = BatchAdapter(client,make_slot)
        require(batch.step() and not batch.step(), "unexpected precondition behavior")
        require([x.accepted for x in instances]==[1,1,0],"rejected row was committed")
        require(not any(x.policy.cmd for x in instances), "incomplete block committed")
        for _ in range(5):
            require(batch.step(),"unexpected rejection")
        require([x.accepted for x in instances]==[1,5,5,1],"incorrect interleaved reset")
        require([len(x.policy.cmd) for x in instances]==[0,1,1,0],"incorrect completed block count")
        sent = [c.args[0] for c in client.step.call_args_list]
        require(sent[1].actions[1]==sent[2].actions[1],"unchanged slot lost pending row")
        require(not factory._original.cmd and not factory._original.trace and
                not factory._original.guard.audit,"template mutated")
        require(not torch.cuda.is_initialized(),"CUDA initialized")
        return dict(private_lanes=27, distinct_state_fields=len(fields), verified_serial_rows=12,
                    shared_models=True, accepted_rows=[x.accepted for x in instances],
                    confirmed_rejection_retried=True, incomplete_block_replan_blocked=True,
                    cpu_landing_forward=True, synthetic_observations=True, zero_gr00t_features=True,
                    real_gr00t_forward=False, real_endpoint=False, gpu=False, ready_for_submission=False,
                    client_sha256=sha(Path(__file__).with_name("frontier_bundle_client.py")),
                    inference_sha256=sha(OUT/"inference.json"))


if __name__ == "__main__":
    info = exercise()
    save("client-test.json",info)
    print(info)
