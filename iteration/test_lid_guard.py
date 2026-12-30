"""CPU checks for the live interlock, with no simulator, training data or checkpoints."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import lid_guard
from temporal_pick import Ensemble
from contact_transition import Aligned,PeakAligned,thumb

class LidTests(unittest.TestCase):
    def test_admission_and_relock(self):
        rng=np.random.default_rng(51)
        yes=rng.integers(256,size=(480,640,3),dtype=np.uint8)
        no=np.zeros_like(yes)
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'bank.npz'
            np.savez(file,prototypes=lid_guard.visual(yes)[None])
            with patch.object(lid_guard,'FILE',file):
                guard=lid_guard.Evidence()
        for i in range(2):
            self.assertFalse(guard.update(no)[1])
            for _ in range(35):self.assertFalse(guard.update(yes)[1])
            self.assertTrue(guard.update(yes)[1])
        self.assertFalse(guard.update(no)[1])

    def test_approach_alignment(self):
        rgb=np.random.default_rng(3).integers(256,size=(480,640,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'bank.npz'
            np.savez(file,prototypes=thumb(rgb)[None])
            with patch('contact_transition.FILE',file):
                m=Aligned()
        self.assertFalse(m.ready(np.zeros_like(rgb),True))
        for _ in range(5):self.assertFalse(m.ready(rgb,False))
        self.assertTrue(m.ready(rgb,False))

    def test_brief_match_before_backing_away(self):
        m=PeakAligned()
        m.bank=np.array([[1.]])
        for score,expected in [(.72,False),(.91,False),(.93,False),(.91,True)]:
            with patch('contact_transition.thumb',return_value=np.array([score])):
                self.assertEqual(m.ready(None,False),expected)
        with patch('contact_transition.thumb',return_value=np.array([.1])):
            self.assertFalse(m.ready(None,True))

    def test_ensemble_matches_execution_ticks_and_preserves_new_gripper(self):
        mixer=Ensemble()
        for i in range(10):
            a=np.zeros((16,20),dtype='f')
            a[:,[6,13,15]]=(-1)**i
            a[:,0]=np.arange(16)+4*i
            result=mixer(a)
            np.testing.assert_allclose(result,a)
        mixer.history.clear()
        a[:,0]+=20
        np.testing.assert_allclose(mixer(a),a)

if __name__=='__main__':unittest.main()
