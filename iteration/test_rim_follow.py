"""Check motion authorization, recovery and bounded pickup corrections."""
import numpy as np,unittest
from unittest.mock import patch
from aim_policy import PickupCorrection
from settled_lid import SettledEvidence
from rim_policy import RimRelease
class SafetyTests(unittest.TestCase):
    def test_new_motion_gate(self):
        m=SettledEvidence(min_quiet=10);m.min_mean=.76
        with patch('settled_lid.motion',return_value=.077):
            for i in range(42):
                self.assertFalse(m.check(.84,np.array([i]))[1])
        with patch('settled_lid.motion',return_value=.046):
            for i in range(3):self.assertFalse(m.check(.84,np.array([i]))[1])
            self.assertTrue(m.check(.84,np.array([3]))[1])
        self.assertFalse(m.check(.1,np.array([4]))[1])
        self.assertFalse(m.settled_now())
    def test_correction(self):
        m=PickupCorrection();r=np.random.default_rng(19)
        for _ in range(3):
            x=r.normal(size=(16,20)).astype('f');a=x.copy()
            m.adjust(x,r.normal(size=19),r.normal(size=11))
            np.testing.assert_array_equal(x[:,:7],a[:,:7])
            np.testing.assert_array_equal(x[:,10:],a[:,10:])
            self.assertTrue(np.all(np.abs(a[:,7:10]-x[:,7:10])<=m.bound+1e-6))
    def test_grip_loss(self):
        for finger in (.2,1.7,1.59):
            m=RimRelease();m.peak=1.3
            for i in range(6):
                ready=m.update(finger,[.35,-.38,1.01],[i,1.,0.,0.,0.,0.,0.,0.,.35,-.38,1.01])
            self.assertEqual(ready,finger==1.59)
if __name__=='__main__':unittest.main()
