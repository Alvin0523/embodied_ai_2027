"""Tests of label frame convention, split isolation and fail-closed visual admission."""
import numpy as np
import unittest
import torch
from unittest.mock import patch
from settled_lid import SettledEvidence
from hand_intent import targets,rot,Intent

class TestLidMotion(unittest.TestCase):
    def test_blank_frozen_moving(self):
        with patch('lid_guard.np.load') as mocked:
            guard=SettledEvidence()
        patch0=np.ones((24,42),'f')*.8
        for _ in range(44):self.assertFalse(guard.check(.98,patch0)[1])
        for i in range(45):self.assertFalse(guard.check(.99,patch0*(1+i%4))[1])
        for i in range(40):guard.check(.98,patch0*(.995+.001*(i%3)))
        self.assertTrue(guard.enabled)
        self.assertFalse(guard.check(0.,patch0*0)[1])
        for i in range(35):self.assertFalse(guard.check(.92,patch0*(.995+.001*(i%3)))[1])
        self.assertTrue(guard.check(.94,patch0*.99)[1])
        self.assertFalse(guard.check(float('nan'),patch0)[1])
    def test_outage(self):
        with patch('lid_guard.np.load'):
            m=SettledEvidence()
        for i in range(49):m.check(.92,np.ones((2,2))*.001*i)
        self.assertTrue(m.enabled)
        for _ in range(2):m.check(.92,np.ones((2,2))*.048)
        self.assertFalse(m.enabled)
    def test_demo_retrieval_waits_for_both_views(self):
        from arrival import backup,nearest
        np.testing.assert_allclose(nearest(np.array([1.,0.]),np.array([[1.,0.],[2.,0.],[3.,0.],[4.,0.]])),3.)
        self.assertFalse(backup([.90]*20,[.93]*20))
        self.assertFalse(backup([.89]*21,[.12]*21))
        self.assertFalse(backup([.2]*5+[.89]*16,[.93]*21))
        self.assertTrue(backup([.89]*21,[.93]*21))
    def test_goal_frames(self):
        yaw=torch.tensor([np.pi/2])
        self.assertTrue(torch.allclose((rot(yaw)@torch.tensor([1.,0.])),torch.tensor([[0.,1.]]),atol=1e-6))
        d=dict(ix=torch.tensor([0,12,24,36,0,12,24,36]),episode=torch.arange(2).repeat_interleave(4),
               body=torch.zeros(8,12),arm=torch.zeros(8,18),offset=torch.full((8,),-48),
               phase=torch.zeros(8),target=torch.ones(8,16,23))
        d['phase'][3]=2
        d['body'][1,2]=np.pi/2
        d['body'][1,0]=2.
        # Rotating (1,1) to (-1,1) and translating by (2,0) leaves the wrist in place.
        y,v=targets(d,torch.tensor([0,1]))
        self.assertTrue(torch.allclose(y[0,0],y[0,1],atol=1e-5))
        self.assertEqual(v[0].tolist(),[True,True,False])
        self.assertFalse(v[3].any())
        d['target'][4:]=50.
        yp,vp=targets(d,torch.tensor([0,1]))
        self.assertTrue(torch.equal(y[:3][v[:3]],yp[:3][vp[:3]]))
        self.assertTrue(torch.isfinite(y).all())
    def test_policy_uses_no_goal_labels(self):
        m=Intent().eval()
        x=torch.randn(2,798)
        a=m(x)
        b=m(x,report=True)
        self.assertEqual(b[-1].shape,(2,3,6))
        for result,train in zip(a,b[:3]):torch.testing.assert_close(result,train)
if __name__=='__main__':unittest.main()
