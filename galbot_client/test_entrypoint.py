"""Launch the entrypoint in a fresh interpreter with only the deployment files."""

from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import grpc

from .test_client import _Evaluator, _loopback

PROTOCOL = ("__init__.py", "distributed/chamber_schema.py",
            "distributed/grpc_policy.py", "distributed/policy_v1_pb2.py")
CLIENT = ("__init__.py", "__main__.py", "actions.py", "client.py", "g1.py")
ROOT = Path(__file__).resolve().parents[1]


class _FiniteEvaluator(_Evaluator):
    def step(self, payload, context):
        if len(self.plant.sent) == 5:
            context.abort(grpc.StatusCode.CANCELLED, "end of finite fixture")
        return super().step(payload, context)


# Only the large network is substituted. The checkpoint processor, native
# Gr00tPolicy, actual server handlers and both sides of gRPC run unchanged.
_CHILD = """
import importlib.util
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch
import grpc
import torch
import gr00t.model
from transformers import AutoConfig, AutoModel
from robofinals.distributed import grpc_policy
from robofinals.distributed import chamber_schema, policy_v1_pb2
import galbot_client

for module in (galbot_client, grpc_policy, chamber_schema, policy_v1_pb2):
    assert Path(module.__file__).resolve().is_relative_to(Path.cwd()), module
assert importlib.util.find_spec('robofinals.tests') is None
assert importlib.util.find_spec('galbot_client.test_client') is None

class Tiny:
    def __init__(self):
        self.config = AutoConfig.from_pretrained('checkpoint', local_files_only=True)
        self.action_head = SimpleNamespace(num_inference_timesteps=4)
        self.calls = []
    def eval(self):
        return self
    def to(self, *, device, dtype):
        assert device == 'cuda:0' and dtype == torch.bfloat16
        return self
    def get_action(self, inputs):
        b = inputs['state'].shape[0]
        assert inputs['image_grid_thw'].shape == (3*b,3)
        assert inputs['action_mask'].sum().item() == 320*b
        self.calls.append(b)
        return {'action_pred': torch.zeros(b, 40, 132, dtype=torch.bfloat16)}

net = Tiny()
with patch.object(AutoModel, 'from_pretrained', return_value=net):
    try:
        runpy.run_module('galbot_client', run_name='__main__')
    except grpc.RpcError as error:
        assert error.code() == grpc.StatusCode.CANCELLED
        assert error.details() == 'end of finite fixture'
    else:
        raise AssertionError('entrypoint stopped before evaluator')
assert net.calls == [4, 1, 1, 1, 2, 1], net.calls
print('stripped client passed', net.calls, flush=True)
"""


class EntrypointTests(unittest.TestCase):
    def stage(self, root):
        for source, target, names in (
                (ROOT / "ecm2027_sim_track/robofinals", "robofinals", PROTOCOL),
                (ROOT / "galbot_client", "galbot_client", CLIENT)):
            for name in names:
                dest = root / target / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(source / name, dest)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("GALBOT_") and k != "ECM27_EVAL_ENDPOINT"}
        env["PYTHONPATH"] = str(Path(grpc.__file__).resolve().parents[1])
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   NO_ALBUMENTATIONS_UPDATE="1", TOKENIZERS_PARALLELISM="false")
        return env

    def test_minimal_default_command_validates_endpoint(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "galbot_client") as tmp:
            env = self.stage(Path(tmp))
            out = subprocess.run([sys.executable, "-Bu", "-m", "galbot_client"],
                                 cwd=tmp, env=env, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("ECM27_EVAL_ENDPOINT must contain", out.stderr)

    @unittest.skipUnless(os.getenv("G1_TEST_CHECKPOINT"), "set G1_TEST_CHECKPOINT for the CPU entrypoint test")
    def test_four_files_and_offline_inference(self):
        evaluator = _FiniteEvaluator(4, {2: [1]})
        with tempfile.TemporaryDirectory(dir=ROOT / "galbot_client") as tmp:
            root = Path(tmp)
            env = self.stage(root)
            (root / "checkpoint").symlink_to(Path(os.environ["G1_TEST_CHECKPOINT"]).resolve())
            (root / "nvidia").mkdir()
            cosmos = Path("nvidia/Cosmos-Reason2-2B").resolve(strict=True)
            (root / "nvidia/Cosmos-Reason2-2B").symlink_to(cosmos)
            # Ensure an empty cache is enough when Cosmos assets are mounted locally.
            env.update(HF_HOME=str(root / "empty"), HF_HUB_CACHE=str(root / "empty/hub"))
            with _loopback(evaluator):
                env["ECM27_EVAL_ENDPOINT"] = os.environ["ECM27_EVAL_ENDPOINT"]
                result = subprocess.run([sys.executable, "-Bu", "-c", _CHILD],
                                        cwd=root, env=env, capture_output=True,
                                        text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("stripped client passed", result.stdout)
            self.assertEqual(len(evaluator.plant.sent), 5)
            self.assertEqual(evaluator.gets, 2)
            self.assertTrue(all(a.shape == (4, 20) for a in evaluator.plant.sent))


if __name__ == "__main__":
    unittest.main()
