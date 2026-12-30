"""CPU checks on recorded camera input only. No motion outcomes are inferred."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
from phase_advance_run import source
from phase_advance import FinalDescent, np, torch, CAMS

def verify(i):
    folder, seed, release, _ = source(i)
    history = np.load(folder / 'approach-sponge.npy')
    robot = np.load(folder / 'robot.npz')
    commands = np.load(folder / 'trace.npz')['cmd']
    begin = int(history[0,0])-24
    streams = {key:cv2.VideoCapture(str(next(folder.rglob(key+'.mp4')))) for key in (CAMS[0], CAMS[2])}
    for video in streams.values():
        assert abs(video.get(5)-50)<.001
        video.set(1, begin)
    sponge = FinalDescent()
    policy = SimpleNamespace(close_tick=None, close=0)
    for t in range(begin, len(commands), 4):
        obs = {'gripper_pos':robot['g'][t//4]}
        for key, video in streams.items():
            ok, frame = video.read()
            assert ok
            obs[key] = frame[:,:,::-1].copy()
            for _ in range(3):
                video.grab()
        raw = torch.tensor(robot['q'][t//4]).float()[None]
        prev = out[-1:].clone() if sponge.pinned is not None else torch.tensor(commands[t-1:t]).float()
        args = (policy, obs, raw, prev, t, torch.zeros(4,21), torch.zeros(4,5))
        out = sponge.act(*args)
        assert out.shape==(16,20) and torch.isfinite(out).all()
        if sponge.pinned is not None:
            assert (out[:,16:]==0).all()
            if len(sponge.audit) == 1:
                # A stale wrist image cannot support continued descent or closure.
                from copy import deepcopy
                stale = deepcopy(sponge)
                p = deepcopy(policy)
                held = stale.act(p,obs,raw,out[-1:],t+4,torch.zeros(4,21),torch.zeros(4,5))
                assert p.close_tick is None and (held[:,15]>0).all()
                assert stale.audit[-1][1]=='abstain' and held[0,9]==out[0,9]
                # A conflict with fresh head evidence must also force abstention.
                bad = deepcopy(sponge)
                bad.last_image[:] = 0
                with patch('phase_advance.detect',return_value=(sponge.pinned+.1,0.)):
                    conflict=bad.act(p,obs,raw,out[-1:],t+4,torch.zeros(4,21),torch.zeros(4,5))
                assert bad.audit[-1][1]=='abstain' and (conflict[:,15]>0).all()
        if policy.close_tick is not None or (sponge.used and sponge.pinned is None):
            break
    for video in streams.values():
        video.release()
    print(seed, 'recorded observations, detector only', sponge.audit)
    assert sponge.used
    assert len(sponge.audit) <= sponge.max_updates+2
    assert all(a[3] >= sponge.start_z-sponge.max_depth-1e-6 for a in sponge.audit)
    return True

if __name__=='__main__':
    cv2.setNumThreads(1)
    for index in (0, 2):
        verify(index)
