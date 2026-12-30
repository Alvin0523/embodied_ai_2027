import unittest

from phase_sponge_hold import SpongeHold


class TestSpongeHold(unittest.TestCase):
    def setUp(self):
        self.monitor = SpongeHold()

    def step(self, n, **overrides):
        sample = dict(attempt_id='grasp1', tick=n * 4, close=True, gripper=1.2,
                      wrist_z=1.0 if n == 0 else 1.1, wrist_aligned=True)
        sample.update(overrides)
        return self.monitor.update(**sample)

    def lifted(self):
        self.assertEqual(self.step(0, gripper=0.), 'uncertain')
        for n in range(1, 6):
            self.assertEqual(self.step(n), 'test_lift')
        self.assertEqual(self.step(6), 'held')

    def test_lift_requires_height_and_load(self):
        for n in range(10):
            self.assertEqual(self.step(n, wrist_z=1.), 'test_lift')
        for n in range(10, 13):
            self.assertEqual(self.step(n, gripper=1.70), 'uncertain')

    def test_lift_and_freshness(self):
        self.lifted()
        self.assertEqual(self.monitor.status(27), 'held')
        self.assertEqual(self.monitor.status(28), 'uncertain')
        self.assertEqual(self.step(8), 'test_lift')
        for n in range(9, 16):
            self.assertNotEqual(self.step(n), 'held')

    def test_wrist_evidence_must_be_continuous(self):
        self.lifted()
        self.assertEqual(self.step(7, wrist_aligned=None), 'uncertain')
        self.assertEqual(self.step(8, wrist_aligned=False), 'uncertain')
        for n in range(9, 14):
            self.assertEqual(self.step(n), 'test_lift')
        self.assertEqual(self.step(14), 'held')

    def test_loss_persists_only_for_current_grasp(self):
        self.lifted()
        for n in range(7, 10):
            self.assertEqual(self.step(n, gripper=1.70), 'uncertain')
        self.assertEqual(self.step(10, gripper=1.70), 'lost')
        self.assertEqual(self.step(11), 'lost')
        self.assertEqual(self.step(12, attempt_id='grasp2'), 'test_lift')

    def test_open_or_reset_clears_history(self):
        self.lifted()
        self.assertEqual(self.step(7, close=False), 'uncertain')
        self.assertEqual(self.step(8), 'test_lift')
        self.monitor.reset()
        self.lifted()

    def test_repeated_or_invalid_observations(self):
        self.lifted()
        self.assertEqual(self.step(6), 'uncertain')
        self.assertEqual(self.step(7, gripper=float('nan')), 'uncertain')
        self.assertEqual(self.step(8, wrist_z=float('inf')), 'uncertain')
        self.assertEqual(self.step(9), 'test_lift')

    def test_repeated_empty_close_never_proves_load(self):
        for n in range(10):
            self.assertEqual(self.step(n, gripper=1.70), 'uncertain')


if __name__ == '__main__':
    unittest.main()
