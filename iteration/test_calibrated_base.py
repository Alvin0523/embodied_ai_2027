import unittest
from calibrated_base import torch,base,odom,calibrated

class TestCalibration(unittest.TestCase):
    def test_unchanged_without_correction(self):
        a=torch.randn(344,20,generator=torch.Generator().manual_seed(22))
        for n in (0,1,4,80,204,344):
            torch.testing.assert_close(calibrated(base(a[:n]),torch.zeros(9,3)),odom(a[:n]))
    def test_prefix_and_correction_horizon(self):
        g=torch.Generator().manual_seed(17)
        v=torch.randn(316,3,generator=g)
        w=torch.randn(9,3,generator=g)
        p=calibrated(v,w)
        torch.testing.assert_close(p[0],torch.zeros(3))
        for n in (0,4,144,199,200,288):
            torch.testing.assert_close(p[n],calibrated(v[:n],w)[-1])
        diff=p-calibrated(v,w*0)
        torch.testing.assert_close(diff[200:],diff[200].expand_as(diff[200:]))
    def test_lag_is_past_only(self):
        w=torch.zeros(9,3);w[6,0]=1
        v=torch.zeros(10,3);v[2,0]=4
        dx=(calibrated(v,w)-calibrated(v,w*0))[:,0]
        torch.testing.assert_close(dx,torch.tensor([0.,0.,0.,1.,1.,1.,1.,0.,0.,0.,0.]))
