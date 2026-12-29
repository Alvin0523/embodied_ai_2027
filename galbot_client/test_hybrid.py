"""Exercise admission, independent histories, accepted echoes and episode restarts."""
import random
import unittest
import numpy as np
import torch

from .client import run
from .hybrid_backend import Hybrid, Profile
from .test_client import _Evaluator, _loopback, _commands


class Probe:
    def __init__(self):
        self.owner = None
        self.tick = 0
        self.block = None

    def predict(self, row):
        slot, ep, t = row['joint_pos'][:3].astype(int)
        if self.owner is None:
            self.owner = (slot, ep)
        assert self.owner == (slot, ep) and t == self.tick
        self.tick += 4
        return _commands(slot, ep, np.arange(t, t + 4))


class HybridTests(unittest.TestCase):
    def test_reset_isolation(self):
        runner = _Evaluator(4, {5:[0], 6:[1], 9:[2]})
        with _loopback(runner):
            session = run(Hybrid(factory=Probe), max_steps=12, timeout=30)
        np.testing.assert_array_equal(session.echo, runner.plant.echo)
        calls = runner.attempts
        np.testing.assert_array_equal(calls[4][1:], calls[5][1:])
        np.testing.assert_array_equal(calls[5][2:], calls[6][2:])
        self.assertEqual(len(runner.plant.sent), 12)

    def test_rng_streams(self):
        class Noise:
            def predict(self, row):
                m = _commands(0, 0, np.arange(4))
                m[:, 0:3] = [random.random(), np.random.random(), float(torch.rand(()))]
                return m

        model = Hybrid(seed=4007, factory=Noise)
        obs = dict(x=np.zeros((27, 2)))
        slots = [{} for i in range(27)]
        rng = random.getstate()
        tor = torch.get_rng_state()
        before = model.predict(obs, slots)
        after = model.predict(obs, slots)
        self.assertEqual(random.getstate(), rng)
        self.assertTrue(torch.equal(tor, torch.get_rng_state()))
        self.assertFalse(np.array_equal(before, after))
        np.testing.assert_array_equal(after[0], after[-1])
        slots[10] = {}
        third = model.predict(obs, slots)
        np.testing.assert_array_equal(third[10], before[10])
        np.testing.assert_array_equal(third[2], third[11])

    def test_held_profile_and_strict_options(self):
        for v in ('margin','pivot','center','balance','reserve','combine','floor'):
            p=Profile(wall=v,turn='align_track',insertion='reactive',
                      brake_margin=True,verify_trend=True,verify_again=True,release_guard='both',reach_forecast=True,
                      transport_forecast=True)
            self.assertEqual(p.wall,v)
            self.assertTrue(p.reach_forecast and p.transport_forecast and p.brake_margin)
            self.assertEqual(p.release_guard,'both')
        for bad in (dict(verify_again=True),dict(brake_margin=1),dict(release_guard='both'),
                    dict(reach_forecast=True),dict(transport_forecast=True),
                    dict(transport_forecast='true'),dict(release_guard='magic')):
            with self.assertRaises(ValueError):
                Profile(**bad)

    def test_single_bad_pose_does_not_stop_peer(self):
        class Sensor(Probe):
            def predict(self, row):
                if row['fault']:
                    raise ValueError(row['fault'])
                return super().predict(row)

        for fault in ("inconsistent dual-arm public frame","Inconsistent public wrist frames"):
            model = Hybrid(factory=Sensor)
            states = [{}, {}]
            def step(t, err=None):
                obs = dict(joint_pos=np.array([[0,0,t],[1,0,t]]),fault=[err,None])
                return model.predict(obs,states)
            initial = step(0)
            follow = step(4, fault)
            np.testing.assert_array_equal(follow[0,:,:16],np.tile(initial[0,-1,:16],(4,1)))
            self.assertFalse(follow[0,:,16:].any())
            self.assertEqual(states[0]["agent"].block,dict(tick=4,reason=fault))
            np.testing.assert_array_equal(follow[1],_commands(1,0,np.arange(4,8)))
            later = step(8)
            np.testing.assert_array_equal(later[0],follow[0])
            np.testing.assert_array_equal(later[1],_commands(1,0,np.arange(8,12)))
            states[0].clear()
            reset = model.predict(dict(joint_pos=np.array([[0,1,0]]),fault=[None]),states[:1])
            np.testing.assert_array_equal(reset[0],_commands(0,1,np.arange(4)))
            with self.assertRaisesRegex(ValueError,"unrelated"):
                step(12, "unrelated")
            states[0].clear()
            with self.assertRaisesRegex(ValueError,fault):
                step(0, fault)

    def test_stopped_environment(self):
        class Stop:
            def predict(self, row):
                self.block = True
                a = _commands(0, 0, np.zeros(4))
                a[:, 16:] = 0
                return a

        h = Hybrid(factory=Stop)
        states, obs = [{}], dict(x=np.zeros((1, 1)))
        a = h.predict(obs, states)
        self.assertIn("hold", states[0])
        b = h.predict(obs, states)
        np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            h.predict(obs, states*2)
        with self.assertRaises(ValueError):
            Profile(wall='unknown')

if __name__ == '__main__':
    unittest.main()
