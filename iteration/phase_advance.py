"""One bounded final descent after visual seating. Experimental assisted branch only."""
from sponge_follow import Sponge, detect, green, transform, arms, CAMS, torch, np, decode, wheels, encode


def aligned(wrist, screen):
    # Same wrist-local condition as the original close veto.
    return bool(wrist is not None and abs(wrist[0]-screen[1, 0]) < 10
                and abs(wrist[1]-screen[1, 1]) < 10 and wrist[2] > .60*screen[0, 2])


class FinalDescent(Sponge):
    """Hold the last stable XY for one short descent, with a live wrist veto.

    The ordinary policy sometimes drives away or loses the head view just
    before reaching contact. Enable this branch once per attempt. It preserves
    the two consecutive observations and measured height required to close.
    """
    max_updates = 8
    max_missing = 10
    max_depth = .030
    step_z = .005

    def __init__(self):
        super().__init__(True, True)
        self.confirm_wrist = True
        self.pinned = None
        self.used = False
        self.audit = []
        self.last_image = None

    def _start(self, t, wrist):
        if self.used or len(self.history) < 2 or len(self.views) < 3:
            return False
        before, row = self.history[-2:]
        if (row[0] != t or before[0] != t - 4 or self.missing > 7 or
                not aligned(before[12:15], self.screen) or not aligned(wrist, self.screen)):
            return False
        center = np.array(row[1:3])
        views = np.array([v[0] for v in self.views])
        return bool(np.linalg.norm(views-center, axis=1).max() < .022
                    and np.linalg.norm(row[4:6]-center) < .046
                    and .040 <= row[6]-self.z < .080
                    and np.linalg.norm(row[10:12]) < .040
                    and np.linalg.norm(before[10:12]) < .040)

    @torch.inference_mode()
    def act(self, policy, obs, raw, prev, t, y, flag):
        if self.pinned is None or policy.close_tick is not None:
            cmd = super().act(policy, obs, raw, prev, t, y, flag)
            if policy.close_tick is None and not self.used and self._start(t, green(obs[CAMS[2]])):
                # Start on the next observation. Keep the current proposal.
                self.pinned = np.array(self.history[-1][1:3])
                self.start_t = t
                self.start_z = float(cmd[0, 9])
                self.last_image = obs[CAMS[2]].copy()
                self.used = True
                policy.close = 0
                self.audit.append([t, 'start', self.missing, self.start_z])
            return cmd

        q = raw[0].numpy()
        pose = transform(q, arms[1])
        cur = pose[:3, 3] + pose[:3, :3] @ self.offset
        last = encode(prev, None, 'absolute6')[0].numpy()
        hand = last[3:6].copy()
        wrist = green(obs[CAMS[2]])
        head = detect(obs[CAMS[0]], q, self.pinned)
        self.missing = self.missing + 1 if head is None else 0
        fresh = not np.array_equal(self.last_image, obs[CAMS[2]])
        self.last_image = obs[CAMS[2]].copy()
        gap = cur[2] - self.z
        ok = bool(t == self.log[-1][0] + 4 and t-self.start_t <= 4*self.max_updates
                  and self.missing <= self.max_missing and fresh
                  and aligned(wrist, self.screen) and float(obs['gripper_pos'][1]) < .45
                  and np.linalg.norm(cur[:2]-self.pinned) < .046
                  and -.040 < gap < .080
                  # Require agreement with the same stable median used for
                  # closure. A single noisy pixel estimate cannot replace it.
                  and (head is None or np.linalg.norm(head[0]-self.pinned) < .022))
        if ok:
            # Do not relax the measured 40 mm contact gate. Stop descending
            # inside it and require two observations while the base stays put.
            if gap >= .040:
                hand[2] = max(self.lo[2], self.start_z-self.max_depth, hand[2]-self.step_z)
            policy.close = policy.close + 1 if abs(gap) < .040 else 0
            if policy.close >= 2:
                policy.close_tick = t
                self.approach = hand.copy()
            event = 'close' if policy.close_tick is not None else 'settle'
        else:
            # Never continue using stale XY. The ordinary policy must rebuild
            # its head track before moving or attempting a close.
            self.pinned = None
            policy.close = 0
            self.views.clear()
            event = 'abstain'
        self.audit.append([t, event, self.missing, float(hand[2]), float(gap)])
        y[:, 3:6] = torch.as_tensor(hand)
        y[:, 12:18] = torch.as_tensor(last[12:18])
        grip = torch.where(flag[:, :2] > 0, -1., 1.)
        grip[:, 1] = 1. if policy.close_tick is None else -1.
        base = torch.zeros_like(y[:, 18:21])
        self.log.append([t, len(self.views), self.missing, *hand, 0., 0., 0., int(policy.close_tick is not None)])
        return decode(torch.cat([y[:, :18], grip, wheels(base)], 1), None, 'absolute6').repeat_interleave(4, 0)
