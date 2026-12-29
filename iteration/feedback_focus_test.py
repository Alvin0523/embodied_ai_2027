"""Test optional center evidence without accessing the live simulator."""
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch
import sys
from pathlib import Path
import numpy as np
import torch
from hybrid_lid import FocusedLid,Supplemental
from hybrid_launch import plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile


def plan():
    rows=plan_for('whole-focus')
    assert rows==[dict(r,focus_lid=True) for r in plan_for('whole-cleaning')]
    assert len(rows)==len({r['scene'] for r in rows})==20
    for i in range(10):assert cases(rows,i)==(2*i,2*i+1)
    assert Profile(focus_lid=True).focus_lid and not Profile().focus_lid
    for value in (1,'yes',None):
        try:Profile(focus_lid=value)
        except ValueError:continue
        raise AssertionError(value)


def synthetic():
    rng=np.random.default_rng(32)
    v=rng.normal(size=42*38)
    bank=np.stack([v])
    g=FocusedLid(bank)
    off=v.copy().reshape(42,38)
    off[:,:9]=42
    off[:,29:]=-7
    np.testing.assert_allclose(g.crop(off.ravel()),g.crop(v))
    assert not g.crop(np.ones_like(v)).any()
    parent=SimpleNamespace(quiet=12,repeat=0,settled_now=lambda:True)
    ok=[(.99,True,.72)]*28
    def see(x=v,full=.72,recent=ok,orig=.70):
        return g.observe(x,full,recent,parent,orig)
    for _ in range(35):assert not see()
    assert see()
    assert not see(recent=ok[:19])
    assert not see(recent=ok[:-20]+[(.984,True,.72)]+ok[-19:])
    assert not see(recent=ok[:-1]+[(.99,False,.72)])
    assert not see(orig=.64)
    parent.repeat=1
    assert not see()
    parent.repeat=0
    parent.quiet=11
    assert not see()
    parent.quiet=12
    parent.settled_now=lambda:False
    assert not see()
    parent.settled_now=lambda:True
    assert see() and not see(-v)
    for _ in range(35):assert not see()
    assert see() and not see(full=.68)
    for _ in range(36):assert not see(full=.79)
    assert not see(full=float('nan'))

    class Guard:
        prototypes=bank
        repeat=0
        quiet=12
        delta=.01
        enabled=False
        def __init__(self):
            self.audit=[]
            self.log=[]
        def update(self,rgb):
            self.audit.append([.70])
            self.log.append(.72)
            return .72,self.enabled
        def settled_now(self):
            return True

    for active in [False,True]:
        p=SimpleNamespace(guard=Guard(),transfer=None,authorized=False)
        m=lambda x:torch.tensor([8.])
        s=Supplemental(p,[m,m])
        if active:s.enable_focus()
        with patch('hybrid_lid.visual',return_value=v),patch('hybrid_lid.reduce',side_effect=lambda x:x),patch('hybrid_lid.crop',return_value=np.zeros(1)):
            for _ in range(40):assert not s.update(None)[1]
            assert s.focus_events==[]
            p.transfer=0
            assert s.update(None)[1]==active and len(s.focus_events)==int(active)
            p.authorized=True
            s.update(None)
            assert not s.recent and (not active or not s.focus.history)


def matched(root):
    with np.load(root/'GalBot-lid-matched-95.npz') as f:points=f['points']
    with np.load('out/approach-study/confirm/lid-evidence-v1.npz') as z:bank=z['prototypes']
    g=FocusedLid(bank)
    assert len(points)==40
    idx=np.arange(42*38)%38
    def reference(x):
        v=x[...,(idx>=9)&(idx<29)]
        v=v-v.mean(-1,keepdims=True)
        return v/np.maximum(1.e-7,np.linalg.norm(v,axis=-1,keepdims=True))
    check=reference(points)@reference(bank).T
    scores=g.crop(points)@g.bank.T
    np.testing.assert_allclose(scores,check,rtol=1.e-5,atol=3.e-6)
    print('Paired central similarity',scores.shape)


if __name__=='__main__':
    plan()
    synthetic()
    if len(sys.argv)>1:matched(Path(sys.argv[1]))
    print('Lid focus, window, image freshness, transfer and profile checks passed.')
