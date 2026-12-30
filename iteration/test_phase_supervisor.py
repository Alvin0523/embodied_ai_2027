import unittest
import numpy as np

from phase_supervisor import FACES, RULE, Phase, Sample, Supervisor


class Workflow(unittest.TestCase):
    def setUp(self):
        self.s = Supervisor()
        self.t = 0

    def drive(self, face=None, extra=None, supply=True, frame=None):
        s = self.s
        e = dict.fromkeys(RULE[s.phase][0], True) if supply else {}
        if extra:
            e.update(extra)
        x = Sample(s.episode, s.attempt, self.t, self.t if frame is None else frame, e, face)
        self.t += 4
        return s.update(x)

    def advance(self, face=None):
        for _ in range(16):
            d = self.drive(face)
            if d.result == "advance":
                self.assertTrue(d.flush)
                return
        self.fail(str(d))

    def reach(self, phase):
        for _ in range(20):
            if self.s.phase == phase:
                return
            if self.s.phase == Phase.WIPE:
                self.advance(next(f for f in FACES if f not in self.s.faces))
            else:
                self.advance()
        self.fail("unreachable phase")

    def test_whole_order_requires_all_five_faces(self):
        self.reach(Phase.WIPE)
        for f in FACES:
            self.advance(f)
            if f != FACES[-1]:
                for i in range(9):
                    self.assertEqual(self.drive(f).result, "wait")
        self.assertEqual(self.s.phase, Phase.CLEAR)
        self.reach(Phase.DONE)
        self.assertEqual(self.s.faces, set(FACES))

    def test_reset_mid_block_is_slot_local(self):
        self.reach(Phase.WIPE)
        self.advance("floor")
        other = Supervisor()
        old = self.s.episode
        self.s.reset()
        self.assertIsNone(self.s.anchor_attempt)
        self.assertFalse(self.s.faces)
        self.assertEqual(self.s.update(Sample(old, 0, 42, 42, {})).result, "discard")
        self.assertEqual(other.phase, Phase.APPROACH)
        self.assertEqual(other.episode, 0)
        self.t = 0
        self.advance()

    def test_pre_lid_right_close_never_sufficient(self):
        self.reach(Phase.OPEN)
        for _ in range(20):
            d = self.drive(extra={"right_free": False, "old_held": True})
            self.assertEqual(d.phase, Phase.OPEN)
        self.advance()

    def test_duplicate_missing_and_interrupted_observations(self):
        self.reach(Phase.OPEN)
        for _ in range(13):
            self.assertEqual(self.drive().result, "wait")
        self.assertEqual(self.drive(frame=self.t - 4).result, "discard")
        for _ in range(13):
            self.assertEqual(self.drive().result, "wait")
        self.t += 4
        self.assertEqual(self.drive().result, "wait")
        self.assertEqual(self.drive(extra={"lid_open": None}).result, "wait")
        self.advance()

    def test_drop_blocks_motion_until_reset(self):
        for p in (Phase.CARRY, Phase.WIPE, Phase.INSTALL):
            self.s.reset()
            self.reach(p)
            self.assertEqual(self.drive(extra={"load_lost": True}).result, "hold")
            self.assertEqual(self.drive().result, "hold")

    def test_air_grasp_retry_does_not_own_anchor(self):
        self.reach(Phase.OLD)
        s = self.s
        old = s.attempt
        self.assertEqual(self.drive(extra={"failure_confirmed": True}).result, "inspect")
        self.assertIsNone(s.anchor_attempt)
        self.assertEqual(self.drive().result, "inspect")
        s.inspected(s.episode, old, self.t)
        self.assertEqual(s.update(Sample(s.episode,old,self.t,self.t,{})).result, "discard")
        self.advance()
        self.assertEqual(s.anchor_attempt, old + 1)
        self.assertEqual(s.phase, Phase.CARRY)

    def test_timeout_requires_new_evidence_and_limits_retries(self):
        self.reach(Phase.SEAT)
        s = self.s
        for expected in ("inspect", "hold"):
            self.drive(extra={"awaiting_verdict": True}, supply=False)
            self.t += 160
            d = self.drive(extra={"awaiting_verdict": True}, supply=False)
            self.assertEqual(d.result, expected)
            if expected == "inspect":
                s.inspected(s.episode, s.attempt, self.t)
        self.assertEqual(self.drive().result, "hold")

    def test_never_approve_perched_or_unknown(self):
        self.reach(Phase.SEAT)
        for value in (False, None):
            for _ in range(16):
                self.assertEqual(self.drive(extra={"below_rim": value}).result, "wait")
        self.advance()
        self.assertEqual(self.drive(extra={"seating_current": False}).result, "hold")

    def test_contact_timer_cannot_span_faces(self):
        self.reach(Phase.WIPE)
        for face in FACES:
            for _ in range(7):
                self.assertEqual(self.drive(face).result, "wait")
        self.assertFalse(self.s.faces)
        self.assertEqual(self.drive("floor", {"face_contact": False}).result, "wait")
        self.advance("floor")
        self.assertEqual(self.s.faces, {"floor"})

    def test_observed_loss_overrides_release_or_pending(self):
        for phase in (Phase.CARRY, Phase.LIFT, Phase.WIPE, Phase.INSTALL):
            for inspect in (False, True):
                self.s.reset()
                self.reach(phase)
                if inspect:
                    self.assertEqual(self.drive(extra={"failure_confirmed": True}).result, "inspect")
                d = self.drive(frame=self.t-4, extra={"load_lost": np.bool_(True)})
                self.assertEqual(d.result, "hold")

    def test_unknown_prerequisite_flushes_chunk(self):
        self.reach(Phase.SPONGE)
        self.assertTrue(self.drive(extra={"seating_current": None}).flush)
        with self.assertRaises(TypeError):
            self.drive(extra={"seating_current": 1.0})

    def test_inspection_and_stale_camera_timeout(self):
        self.reach(Phase.OLD)
        self.drive(frame=0)
        self.t += 160
        self.assertEqual(self.drive(frame=0).result, "inspect")
        self.t += 160
        self.assertEqual(self.drive(frame=0).result, "hold")

    def test_no_timeout_during_motion(self):
        self.reach(Phase.OLD)
        for _ in range(50):
            self.drive(extra={"old_held": False})
        self.assertEqual(self.drive(extra={"awaiting_verdict": True, "old_held": None}).result, "wait")

    def test_one_tick_release_needs_continuous_free_hand(self):
        self.reach(Phase.CARRY)
        self.drive()
        self.drive(extra={"released_from_load": False, "right_free": False})
        self.assertEqual(self.drive(extra={"released_from_load": False}).result, "wait")
        self.drive()
        self.assertEqual(self.drive(extra={"released_from_load": False}).phase, Phase.SEAT)

    def test_delayed_open_is_a_separate_observation(self):
        for p, edge in ((Phase.CARRY, "released_from_load"), (Phase.INSTALL, "released_from_load"),
                        (Phase.CLEAR, "sponge_released")):
            self.s.reset()
            self.reach(p)
            self.assertEqual(self.drive(extra={"right_free": False, "hand_clear": False}).result, "wait")
            self.assertEqual(self.drive(extra={edge: False}).result, "wait")
            self.assertEqual(self.drive(extra={edge: False}).result, "advance")

    def test_earlier_release_cannot_certify_new_grasp_or_lost_target(self):
        self.reach(Phase.CARRY)
        for problem in ({"at_tray": False}, {"regrasp": True}):
            self.drive(extra={"right_free": False})
            self.drive(extra={"released_from_load": False, **problem})
            for _ in range(3):
                self.assertEqual(self.drive(extra={"released_from_load": False}).result, "wait")
        self.drive(extra={"right_free": False})
        for _ in range(14):
            self.drive(extra={"released_from_load": False, "right_free": False})
        self.assertEqual(self.drive(extra={"released_from_load": False}).result, "wait")

    def test_rebound_clears_closure_timer(self):
        self.reach(Phase.CLOSE)
        for _ in range(12):
            self.drive()
        self.drive(extra={"lid_closed": False})
        self.assertEqual(self.drive().phase, Phase.CLOSE)
        self.advance()
        self.assertEqual(self.s.phase, Phase.DONE)


if __name__ == "__main__":
    unittest.main()
