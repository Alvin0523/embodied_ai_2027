"""CPU checks for the measurement and action conventions of the whole-task policy.

Run in the training environment after exporting the local robot kinematics.
No demonstration, network request, model weights or simulator process are needed.
"""
import unittest

import torch
from torch.testing import assert_close

from generalist_codec import accepted, decode, encode, previous
from generalist_data import LAGS, context, history, measure
from generalist_odopublic_codec import bilateral, reading, sequence
from generalist_odopublic_codec import history as world_history
from geometry import fk, mat, quat


class GalBotTest(unittest.TestCase):
    def setUp(self):
        random = torch.Generator().manual_seed(9187)
        self.q = torch.randn(81, 77, generator=random) * 0.15
        self.a = torch.randn(81, 20, generator=random)
        for start in (3, 10):
            quat_slice = self.a[:, start:start+4]
            quat_slice.div_(quat_slice.norm(dim=1, keepdim=True))

    def test_pose_and_all_wheel_channels(self):
        origin = fk(self.q[:5])[:, 0]
        actions = self.a[:80].reshape(5, 16, 20)
        for mode in ('absolute6', 'relative6'):
            with self.subTest(mode=mode):
                z = encode(actions, origin, mode)
                self.assertEqual(z.shape, (5, 16, 24))
                predicted = decode(z, origin, mode)
                # Antipodal unit quaternions describe the same rotation.
                for start in (0, 7):
                    assert_close(predicted[..., start:start+3], actions[..., start:start+3])
                    assert_close(mat(predicted[..., start+3:start+7]), mat(actions[..., start+3:start+7]))
                assert_close(predicted[..., 14:], actions[..., 14:])

    def test_previous_and_history_are_causal(self):
        t = torch.tensor([0, 4, 12, 32, 64, 68])
        prior = previous(self.a, t)
        self.assertFalse(prior[0].any())
        assert_close(prior[1:], accepted(self.a[t[1:] - 1]))
        inputs = history(self.q, self.a, t)
        modified = self.a.clone()
        modified[68:] *= -1
        assert_close(history(self.q, modified, t), inputs, rtol=0, atol=0)
        self.assertEqual(tuple(LAGS), (4, 12, 32, 64))
        idx = (t[:, None] - torch.tensor([0, 4, 12, 32, 64])).clamp_min(0)
        observations = measure(self.q, previous(self.a, torch.arange(len(self.q)))[:, 16:])
        assert_close(inputs, context(observations[idx]))

    def test_both_tools_recover_a_moving_base(self):
        # Place the FK links in independently constructed planar base poses.
        t = torch.linspace(-0.8, 0.8, len(self.q))
        zeros, ones = torch.zeros_like(t), torch.ones_like(t)
        c, s = t.cos(), t.sin()
        rot = torch.stack([c, -s, zeros, s, c, zeros, zeros, zeros, ones], 1).view(-1, 3, 3)
        xyz = torch.stack([t.square(), t * 1.7, zeros], 1)
        link = fk(self.q)[:, 0]
        p = xyz[:, None] + (rot[:, None] @ link[:, :, :3, 3:4]).squeeze(-1)
        tool_frame = torch.diag(torch.tensor([1., -1., -1.]))
        r = quat(rot[:, None] @ link[:, :, :3, :3] @ tool_frame)
        measured, axes = bilateral(self.q, p, r)
        assert_close(measured, xyz[:, None].expand_as(measured))
        assert_close(axes, rot[:, None].expand_as(axes))
        ticks = torch.tensor([0, 4, 64, 68])
        actual = sequence(self.q, p, r, ticks)[0]
        self.assertEqual(actual.shape, (len(ticks), 50))
        idx = (ticks[:, None] - torch.tensor([0, 4, 12, 32, 64])).clamp_min(0)
        assert_close(actual, world_history(reading(self.q, p, r)[idx]))
        self.assertFalse(actual[0, 10:].any())
        p[69:] += 5
        assert_close(sequence(self.q, p, -r, ticks)[0], actual)


if __name__ == '__main__':
    unittest.main()
