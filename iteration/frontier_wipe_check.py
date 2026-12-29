"""CPU preflight using only archived public observations from the two assisted starts."""
import cv2
import numpy as np
from types import SimpleNamespace
from frontier_wipe import source, GripGate, ordered, Transfer, STRIDE, CAMS


def check():
    cv2.setNumThreads(1)
    for i in (0,2):
        folder, summary, spec, prefix = source(i)
        partner, _, other, second = source(i+1)
        assert folder==partner and spec['seed']!=other['seed'] and np.array_equal(prefix,second)
        cut = len(prefix)
        close = summary['next_grip']
        fake_hits = dict(summary['scores'], **{'4a_sponge_picked_up':close/50})
        assert not ordered(summary,fake_hits,cut)
        gate = GripGate(close)
        video = cv2.VideoCapture(str(next(folder.rglob('right_hand_camera_rgb.mp4'))))
        assert abs(video.get(5)-50)<.001
        video.set(1,close-STRIDE)
        with np.load(folder/'robot.npz') as data:
            p,g = data['p'],data['g']
            assert int(data['stride'])==STRIDE
            for tick in range(close-STRIDE,cut+1,STRIDE):
                valid,frame=video.read()
                assert valid
                obs = {CAMS[2]:frame[:,:,::-1].copy(), 'gripper_pos':g[tick//4], 'eef_pos':p[tick//4]}
                if tick < cut:
                    gate.observe(tick,obs)
                for _ in range(STRIDE-1):
                    video.grab()
        video.release()
        from copy import deepcopy
        for fault in ('none', 'stale', 'empty', 'extra_close'):
            mock = SimpleNamespace(close=close,cut=cut,cmd=prefix.reshape(-1,4,20),
                                   anchor=SimpleNamespace(grips=2,first=np.ones(3)),failed=None,log=[])
            mock.predict=lambda obs: np.repeat(prefix[-1:],STRIDE,axis=0).copy()
            probe = Transfer(mock)
            probe.gate = deepcopy(gate)
            sample = deepcopy(obs)
            if fault == 'stale':
                sample[CAMS[2]] = gate.previous
            if fault == 'empty':
                sample['gripper_pos'][1] = 1.70
            if fault == 'extra_close':
                mock.anchor.grips = 3
            probe.predict(sample)
            assert probe.passed == (fault == 'none')
            assert (mock.failed is None) == probe.passed
        print('Passed',summary['scene'],'pair',i,i+1,'sponge close',close,'live handoff',cut)


if __name__ == '__main__':
    check()
