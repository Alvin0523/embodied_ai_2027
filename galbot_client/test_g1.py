"""CPU checkpoint processor and real N1.7 solver checks with synthetic networks."""

from copy import copy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .client import _State


class _Network:
    """Replace dense networks only. Run native flow sampling and mask logic."""

    def __init__(self, config):
        self.config = config
        head_config = copy(config)
        head_config.add_pos_embed = False
        self.action_head = SimpleNamespace(
            config=head_config, action_dim=config.max_action_dim,
            action_horizon=config.action_horizon,
            num_inference_timesteps=config.num_inference_timesteps,
            num_timestep_buckets=config.num_timestep_buckets,
            action_encoder=self.encode, model=self.model, action_decoder=lambda z, e: z,
        )
        self.inputs = []
        self.steps = []
        self.noise = []

    def eval(self):
        return self

    def to(self, *, device, dtype):
        if device != "cpu" or dtype != torch.bfloat16:
            raise AssertionError("expected CPU bfloat16")
        return self

    def encode(self, values, times, embodiment_id):
        self.steps.append(times.tolist())
        if not torch.any(times):
            self.noise.append(values.clone())
        return values

    @staticmethod
    def model(hidden_states, **kwargs):
        return torch.zeros_like(hidden_states)

    def get_action(self, inputs):
        from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
        self.inputs.append(inputs)
        batch = inputs["state"].shape[0]
        backbone = torch.zeros(batch, 1, self.config.max_action_dim, dtype=torch.bfloat16)
        outputs = SimpleNamespace(image_mask=None, backbone_attention_mask=inputs["attention_mask"])
        return Gr00tN1d7ActionHead.get_action_with_features(
            self.action_head, backbone, inputs["state"], inputs["embodiment_id"],
            outputs, inputs,
        )


@unittest.skipUnless(os.environ.get("G1_TEST_CHECKPOINT"), "set G1_TEST_CHECKPOINT for NVIDIA tests")
class G1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gr00t.model  # register NVIDIA model classes
        from transformers import AutoConfig, AutoModel
        from .exercise import fixture
        from .g1 import G1
        cls.path = Path(os.environ["G1_TEST_CHECKPOINT"])
        cls.config = AutoConfig.from_pretrained(cls.path, local_files_only=True)
        cls.net = _Network(cls.config)
        cls.source = fixture(os.getenv("G1_DATASET"))
        with patch.object(AutoModel, "from_pretrained", return_value=cls.net):
            cls.backend = G1(cls.path, device="cpu", seed=47, steps=3)

    def setUp(self):
        self.net.inputs.clear()
        self.net.noise.clear()
        self.net.steps.clear()
        self.backend.slot_rng = False

    def packet(self, n):
        return {k: np.stack([v] * n) for k, v in self.source.items()}

    def test_native_batch_rng_exact_mask_and_horizon(self):
        for n in (1, 2, 4):
            obs = self.packet(n)
            torch.manual_seed(47)
            result = self.backend.predict(obs, [_State(i) for i in range(n)])
            self.assertEqual(result.shape, (n, 16, 20))
            self.assertEqual(self.net.steps[-3:], [[0] * n, [333] * n, [666] * n])
            packet = self.net.inputs[-1]
            self.assertEqual(tuple(packet["image_grid_thw"].shape), (3 * n, 3))
            self.assertEqual(packet["embodiment_id"].tolist(), [10] * n)
            self.assertEqual(tuple(packet["state"].shape), (n, 1, 132))
            self.assertTrue(torch.isfinite(packet["state"]).all())
            mask = torch.zeros((n, 40, 132), dtype=torch.bfloat16)
            mask[:, :16, :20] = 1
            torch.testing.assert_close(packet["action_mask"], mask)
            expected = torch.randn((n, 40, 132), dtype=torch.bfloat16,
                                   generator=torch.Generator().manual_seed(47))
            torch.testing.assert_close(self.net.noise[-1], expected * mask, atol=0, rtol=0)

    def test_slot_rng_matches_native_singletons_and_staggered_resets(self):
        self.backend.slot_rng = True
        states = [_State(i) for i in range(4)]
        first = self.backend.predict(self.packet(4), states)
        original_noise = self.net.noise[-1].clone()
        for i in range(4):
            expected = torch.randn((1, 40, 132), dtype=torch.bfloat16,
                                   generator=torch.Generator().manual_seed(47 + i))
            torch.testing.assert_close(original_noise[i, :16, :20], expected[0, :16, :20],
                                       rtol=0, atol=0)
        # Replan a subset, reset just slot 1 and leave slots 0 and 2 alone.
        self.backend.predict(self.packet(2), [states[1], states[3]])
        states[1] = _State(1)
        after = self.backend.predict(self.packet(4), states)
        np.testing.assert_array_equal(first[1], after[1])
        for i, count in enumerate([2, 1, 2, 3]):
            generator = torch.Generator().manual_seed(47 + i)
            for _ in range(count):
                target = torch.randn((1, 40, 132), dtype=torch.bfloat16, generator=generator)
            torch.testing.assert_close(self.net.noise[-1][i, :16, :20], target[0, :16, :20],
                                       rtol=0, atol=0)

    def test_rgb_order_and_public_inputs_only(self):
        from .g1 import CAMERAS, LANGUAGE, TASK, _inputs
        obs = self.packet(2)
        for i, (key, _) in enumerate(CAMERAS.values()):
            obs[key][:] = [33 + i, 150, 100 - i]
        x = _inputs(obs, 2)
        self.assertEqual(set(x), {"state", "video", "language"})
        self.assertEqual(list(x["video"]), ["head", "left_wrist", "right_wrist"])
        self.assertEqual(x["language"][LANGUAGE], [[TASK], [TASK]])
        self.assertEqual(set(x["state"]), {"joint_pos"})
        np.testing.assert_array_equal(x["state"]["joint_pos"], obs["joint_pos"][:, None])
        for i, batch in enumerate(x["video"].values()):
            np.testing.assert_array_equal(batch[1, 0, 0, 0], [33 + i, 150, 100 - i])
        before = self.backend.predict(obs, [_State(0), _State(1)])
        self.assertEqual(before.dtype, np.float32)
        other = self.packet(2)
        self.backend.predict(other, [_State(0), _State(1)])
        self.assertFalse(torch.equal(self.net.inputs[-2]["pixel_values"],
                                     self.net.inputs[-1]["pixel_values"]))

    def test_normalization_preserves_every_non_rotation_channel(self):
        from .g1 import _unit_controls
        controls = np.random.default_rng(28).uniform(-0.8, 0.8, (4, 16, 20)).astype(np.float32)
        prior = controls.copy()
        result = _unit_controls(controls, 4)
        keep = [0, 1, 2, 7, 8, 9, 14, 15, 16, 17, 18, 19]
        np.testing.assert_array_equal(result[..., keep], controls[..., keep])
        np.testing.assert_array_equal(prior, controls)
        for section in (slice(3, 7), slice(10, 14)):
            np.testing.assert_allclose(np.linalg.norm(result[..., section], axis=-1), 1,
                                       atol=2e-7, rtol=0)
        controls[0, 0, 3:7] = 0
        with self.assertRaisesRegex(ValueError, "zero quaternion"):
            _unit_controls(controls, 4)

    def test_exercise(self):
        from .exercise import exercise
        reports = exercise(self.backend, self.source)
        self.assertEqual([r["replanned"][0] for r in reports], [1, 2, 4])
        self.assertEqual([r["resets"] for r in reports], [1, 2, 4])


if __name__ == "__main__":
    unittest.main()
