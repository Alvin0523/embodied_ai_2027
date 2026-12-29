"""Check that extra time on the first withdrawal requires real progress."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from feedback_exit import Progress


def permitted(phase, end, sample_at, distance_at, corrupt=None):
    check = Progress([])
    for t in range(end-80, end+1, 4):
        frame = dict(sample_at(t))
        if corrupt and t == end-20:
            frame.update(corrupt)
        allowed = check.moving(phase, t, distance_at(t), 1.15, True, frame)
    return allowed


def recorded():
    for name, leg in [("whole-motion/102749/3","exit"),
                      ("wrist-load/102397/6","exit"),
                      ("whole-support/102642/12","clear_x"),
                      ("whole-next/101674/9","clear_x")]:
        path = Path("out/recheck/hybrid")/name
        h = json.loads((path/"handoff.json").read_text())
        with np.load(path/"robot.npz") as z:
            tips = z["p"][:,1]-.21*Rotation.from_quat(z["r"][:,1]).as_matrix()[:,:,0]
        if leg == "exit":
            # Recover the original pre-contact coordinate from logged public
            # hand geometry and the remaining clearance.
            last = h["egress"][-1]
            base = tips[last["tick"]//4,0]-last["remaining"]
            distance = tips[:,0]-base
            age = 524
        else:
            inner = np.asarray(h["seat_reference"]["center"])[:2]+[.155,-.18]
            distance = np.linalg.norm(tips[:,:2]-inner, axis=1)
            age = 264
        gate = {a["tick"]: a for a in h["gate"]}
        end = h["wipe"][-1][0]
        def sample(t):
            return gate[end-age+t]
        def gap(t):
            return float(distance[(end-age+t)//4])
        assert permitted(leg, age, sample, gap), name
        assert not permitted(leg, age, sample, lambda _: gap(age))
        for change in (dict(state="lost"), dict(fresh=False), dict(aligned=False),
                       dict(angle=1.17), dict(tick=-1)):
            assert not permitted(leg, age, sample, gap, change)
        print(name, "moving at timeout", leg, "remaining mm", round(1000*gap(age), 2))


def main():
    for leg, stop in (("clear_x",640), ("exit",840)):
        def sample(t):
            return dict(state="held", tick=t, angle=1.15, fresh=True, aligned=True)
        assert not permitted(leg, stop+4, sample, lambda t: .016+(stop-t)*.0001)
    recorded()


if __name__ == "__main__":
    main()
