"""CPU checks against the released server, protobufs and action processing methods."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import grpc
import numpy as np
import torch

from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.chamber_schema import OBSERVATION_SCHEMA
from robofinals.distributed.grpc_policy import (
    GrpcPolicyServer, PendingWallTimeout, PolicyClient, _observation,
)
from robofinals.tests.test_galbot_action_formats import make_term

from .actions import accepted, encode, processed_base
from .client import Session, run, serve


def _commands(slot, episode, time):
    """Distinct, deterministic test fingerprints for slot, generation and row."""
    data = np.zeros((len(time), 20), dtype=np.float32)
    data[:, 0] = slot / 100
    data[:, 7] = episode / 100
    data[:, 8] = time / 100
    data[:, 3:7] = [2, -3, 1, 4]
    data[:, 10:14] = [0, 0, 0, -3]
    data[:, 14] = np.where(time % 2, 0.71, -0.41)
    data[:, 15] = -data[:, 14]
    data[:, 16:] = np.array([0.35, -0.13, 0.27, -0.18]) + time[:, None] * 0.001
    data[:, 17] += slot * 0.003
    data[:, 19] -= episode * 0.01
    return data


class _Plant:
    """Synthetic public observations plus the real CPU action adapter and reset."""

    def __init__(self, count):
        self.count = count
        self.base = make_term(count)
        self.slot = np.arange(count)
        self.episode = np.zeros(count, dtype=int)
        self.time = np.zeros(count, dtype=int)
        self.echo = np.zeros((count, 19), np.float32)
        self.sent = []
        self.processed = []
        self.rgb = {}
        for k, (name, kind, shape) in enumerate(OBSERVATION_SCHEMA[:3]):
            pixel = np.array([31 + k, 70 + k, 151 + k], dtype=kind)
            self.rgb[name] = np.broadcast_to(pixel, (count, *shape))

    def observe(self):
        packet = self.rgb.copy()
        for name, kind, shape in OBSERVATION_SCHEMA[3:]:
            packet[name] = np.zeros((self.count, *shape), dtype=kind)
        packet["joint_pos"][:, :3] = np.stack((self.slot, self.episode, self.time), axis=1)
        packet["eef_pos"][:, 0, 1] = self.slot + 0.5
        packet["eef_quat"][:, :, 3] = 1
        packet["actions"][:] = self.echo
        return {"policy": packet}

    def reset(self, ids):
        self.episode[ids] += 1
        self.time[ids] = 0
        self.echo[ids] = 0
        self.base.reset(ids)

    def step(self, action):
        self.sent.append(action.numpy().copy())
        with self.base.adapt_full_action(action) as adapted:
            self.base.process_actions(adapted[:, 16:])
            self.echo[:] = adapted.numpy()
        self.processed.append(self.base._processed_actions.numpy().copy())
        self.time += 1
        counter = len(self.sent)
        terminated = (self.slot % 2 == 0) & (counter == self.slot + 2)
        truncated = (self.slot % 2 == 1) & (counter == self.slot + 2)
        if counter == 10:
            truncated[:] = True
        info = {}
        if (terminated | truncated).any():
            info["final_obs"] = self.observe()
            self.reset(np.flatnonzero(terminated | truncated).tolist())
        return self.observe(), None, terminated, truncated, info


class _Evaluator:
    """Drive the actual released handlers without Isaac or GPU initialization."""

    def __init__(self, n, wall_events=None):
        self.plant = _Plant(n)
        self.server = GrpcPolicyServer(None, None)
        s = self.server
        s._n = n
        s._env = self.plant
        s._episode_started = [0.0] * n
        s._pending_wall_timeout = [False] * n
        s._pending_final = [None] * n
        s._transition = pb.Transition(observations=_observation(self.plant.observe()),
                                      terminated=[False] * n, truncated=[False] * n)
        self.wall_events = wall_events or {}
        self.attempts = []
        self.gets = 0

    def _handle(self, method, payload, context):
        msg = SimpleNamespace(method=method, payload=payload, context=context)
        self.server._handle(msg)
        return msg.result

    def get(self, payload, context):
        self.gets += 1
        return self._handle("GetObservation", payload, context)

    def step(self, payload, context):
        self.attempts.append(np.asarray([r.values for r in payload.actions], dtype="f4"))
        ids = self.wall_events.get(len(self.attempts))
        if ids:
            s = self.server
            final = _observation(self.plant.observe())
            self.plant.reset(ids)
            s._last_raw_observation = self.plant.observe()
            for i in ids:
                s._pending_wall_timeout[i] = True
            s._transition = pb.Transition(observations=_observation(s._last_raw_observation),
                                          terminated=[False] * s._n,
                                          truncated=s._pending_wall_timeout,
                                          final_observations=final)
        try:
            return self._handle("Step", payload, context)
        except PendingWallTimeout as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))


@contextmanager
def _loopback(evaluator):
    """Exercise protobuf serialization, actual channel, endpoint and policy stub."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        server = grpc.server(pool, options=(("grpc.max_send_message_length", 64 << 20),))
        handlers = {}
        for method, handler, request in (("GetObservation", evaluator.get, pb.Empty),
                                          ("Step", evaluator.step, pb.ActionBatch)):
            handlers[method] = grpc.unary_unary_rpc_method_handler(
                handler, request_deserializer=request.FromString,
                response_serializer=pb.Transition.SerializeToString)
        server.add_generic_rpc_handlers(
            (grpc.method_handlers_generic_handler("ecm27.policy.v1.Policy", handlers),))
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            with patch.dict(os.environ, ECM27_EVAL_ENDPOINT=f"127.0.0.1:{port}"):
                yield
        finally:
            server.stop(0).wait(timeout=5)


class _Probe:
    """Record the policy boundary, keeping history exclusively in adapter states."""

    def __init__(self, prefix=4, processed=False):
        self.prefix = prefix
        self.processed = processed
        self.calls = []
        self.rows = []

    def predict(self, obs, states):
        fields = {key for key, _, _ in OBSERVATION_SCHEMA}
        if self.processed:
            fields.add("processed_actions")
        if set(obs) != fields or len({id(s) for s in states}) != len(states):
            raise AssertionError("shared history or unexpected policy inputs")
        for k, (key, dtype, shape) in enumerate(OBSERVATION_SCHEMA):
            if obs[key].shape != (len(states), *shape) or obs[key].dtype != np.dtype(dtype):
                raise AssertionError(f"incorrect input {key}")
            if k < 3:
                np.testing.assert_array_equal(obs[key][0, 0, 0], [31 + k, 70 + k, 151 + k])
        triples = obs["joint_pos"][:, :3].astype(int)
        self.calls.append(triples[:, 0].tolist())
        plans = []
        for i, ((slot, episode, t), state) in enumerate(zip(triples, states)):
            if not state:
                state.update(owner=(slot, episode), count=0)
            if state["owner"] != (slot, episode) or state["count"] * self.prefix != t:
                raise AssertionError("wrong owner, stale reset or duplicate history append")
            state["count"] += 1
            if obs["eef_pos"][i, 0, 1] != slot + 0.5:
                raise AssertionError("wrong sensor row")
            self.rows.append(((slot, episode, t), obs["actions"][i].copy(),
                              obs.get("processed_actions", obs["actions"])[i].copy()))
            plans.append(_commands(slot, episode, t + np.arange(self.prefix + 3)))
        return np.stack(plans)


class ClientTests(unittest.TestCase):
    def exercise(self, n, dim, *, wall=None, steps=12, prefix=4, processed=True):
        evaluator = _Evaluator(n, wall)
        policy = _Probe(prefix=prefix, processed=processed)
        with _loopback(evaluator):
            session = run(policy, prefix=prefix, wire_dim=dim,
                          include_processed=processed, timeout=20, max_steps=steps)
        plant = evaluator.plant
        self.assertEqual(evaluator.gets, 1 + len(wall or {}))
        self.assertEqual(len(plant.sent), steps)
        self.assertEqual(len(evaluator.attempts), steps + len(wall or {}))
        self.assertEqual(policy.calls[0], list(range(n)))
        self.assertEqual(len({id(s.state) for s in session.slots}), n)
        np.testing.assert_array_equal(session.echo, plant.echo)
        np.testing.assert_array_equal(session.velocity, plant.base._processed_actions.numpy())
        seen = set()
        for key, echo, feedback in policy.rows:
            self.assertNotIn(key, seen)
            seen.add(key)
            slot, episode, t = key
            if t == 0:
                np.testing.assert_array_equal(echo, np.zeros(19))
                np.testing.assert_array_equal(feedback, np.zeros(19))
                continue
            expected = accepted(_commands(slot, episode, np.array([t - 1])))[0]
            np.testing.assert_array_equal(echo[:16], expected[:16])
            np.testing.assert_array_equal(feedback[:16], expected[:16])
            if dim == 20:
                np.testing.assert_array_equal(echo, expected)
            else:
                self.assertGreater(np.max(np.abs(echo[16:] - expected[16:])), 0.001)
            if processed:
                np.testing.assert_allclose(feedback, expected, rtol=0, atol=1e-7)
        for row, velocity in zip(plant.sent, plant.processed):
            self.assertEqual(row.shape, (n, dim))
            # Recover the synthetic generation and tick encoded in the wrists.
            # Validate all fields and every slot, including rows between replans.
            for i in range(n):
                self.assertAlmostEqual(float(row[i, 0]), i / 100, places=6)
                episode, t = np.rint(row[i, 7:9] * 100).astype(int)
                expected = accepted(_commands(i, episode, np.array([t])))[0]
                np.testing.assert_array_equal(row[i, :16], expected[:16])
                np.testing.assert_allclose(velocity[i], expected[16:], rtol=0, atol=1e-7)
        return evaluator, policy

    def test_t11_staggered_slots_and_echo(self):
        for n in (1, 2, 4):
            with self.subTest(count=n):
                direct, dp = self.exercise(n, 20)
                native, npolicy = self.exercise(n, 19)
                self.assertEqual(dp.calls, npolicy.calls)
                np.testing.assert_allclose(direct.plant.processed, native.plant.processed,
                                           rtol=0, atol=1e-7)
                np.testing.assert_array_equal(np.asarray(direct.plant.sent)[:, :, :16],
                                              np.asarray(native.plant.sent)[:, :, :16])
                for i in range(n):
                    ages = np.rint(np.asarray(direct.plant.sent)[:, i, 8] * 100).astype(int)
                    expected = list(range(i + 2)) + list(range(8 - i)) + [0, 1]
                    self.assertEqual(ages.tolist(), expected)

    def test_t11_wall_reset_preserves_pending_and_processed_peers(self):
        # Attempts 5 and 6 fail back-to-back on a replan. Affected peers reset
        # separately and the other queues and EMA must stay at the same time.
        for dim in (19, 20):
            with self.subTest(wire=dim):
                handler, _ = self.exercise(4, dim, wall={5: [0], 6: [1], 9: [2]})
                calls = handler.attempts
                np.testing.assert_array_equal(calls[4][1:], calls[5][1:])
                np.testing.assert_array_equal(calls[5][[0, 2, 3]], calls[6][[0, 2, 3]])
                np.testing.assert_array_equal(calls[8][[0, 1, 3]], calls[9][[0, 1, 3]])
                self.assertFalse(np.array_equal(calls[4][0], calls[5][0]))

    def test_official_fields_only_and_large_terminal_reply(self):
        # 27 concurrent current and final observations fit the 64 MiB limit.
        self.exercise(27, 20, wall={1: list(range(27))}, steps=1, processed=False)

    def test_single_tick_prefix(self):
        self.exercise(2, 20, steps=5, prefix=1, processed=False)


class ActionTests(unittest.TestCase):
    def test_arbitrary_wheels_and_native_lerp(self):
        rng = np.random.default_rng(2791)
        n = 1024
        rows = rng.uniform(-0.45, 0.45, (n, 20)).astype(np.float32)
        direct = make_term(n)
        native = make_term(n)
        last = np.zeros((n, 3), dtype=np.float32)
        for tick in range(6):
            rows[:, 16:] = rng.uniform(-0.45, 0.45, (n, 4))
            if tick == 3:
                native.reset([0, 17, 90])
                last[[0, 17, 90]] = 0
            legacy = encode(rows, last, wire_dim=20)
            wire = encode(rows, last, wire_dim=19)
            np.testing.assert_array_equal(legacy, rows)
            np.testing.assert_array_equal(wire[:, :16], rows[:, :16])
            with direct.adapt_full_action(torch.from_numpy(legacy)) as adapted:
                direct.process_actions(adapted[:, 16:])
            with native.adapt_full_action(torch.from_numpy(wire)) as adapted:
                native.process_actions(adapted[:, 16:])
            last = processed_base(last, accepted(wire), wire_dim=19)
            np.testing.assert_array_equal(last, native._processed_actions.numpy())
            np.testing.assert_array_equal(accepted(rows)[:, 16:], direct._processed_actions.numpy())
            np.testing.assert_allclose(last, direct._processed_actions.numpy(), atol=1e-7, rtol=0)

    def test_basis_null_and_gripper_sign(self):
        rows = _commands(1, 3, np.arange(4))
        rows[:, 16:] = np.array([[1, 1, 1, 1], [-1, 1, 1, -1],
                                 [-1, 1, -1, 1], [1, 1, -1, -1]])
        echo = accepted(rows)
        np.testing.assert_array_equal(echo[:, 16:], np.eye(4, 3))
        np.testing.assert_array_equal(echo[:, 14:16], rows[:, 14:16])
        native = encode(rows, np.zeros((4, 3)), wire_dim=19)
        np.testing.assert_array_equal(native[:, 16:], np.eye(4, 3) * 10)

    def test_reject_invalid_and_unreachable_commands(self):
        rows = _commands(0, 0, np.arange(2))
        for ix, x in [(1, 10.01), (9, -11), (15, np.inf), (3, np.nan),
                      (slice(3, 7), 0), (slice(10, 14), 1e-7),
                      (17, 30.01), (slice(16, 20), -11)]:
            with self.subTest(column=ix):
                bad = rows.copy()
                bad[1, ix] = x
                with self.assertRaisesRegex(ValueError, r"rows \[1\]"):
                    accepted(bad)
        rows[1, 16:] = 1.1
        with self.assertRaisesRegex(ValueError, r"inverse EMA exceeds ±10 in rows \[1\]"):
            encode(rows, np.zeros((2, 3)), wire_dim=19)
        np.testing.assert_array_equal(encode(rows, None, wire_dim=20), rows)
        for shape in [(0, 20), (1, 18), (1, 21), (20,)]:
            with self.assertRaises(ValueError):
                accepted(np.zeros(shape))


class _Error(grpc.RpcError):
    def __init__(self, code, reason):
        self.status = code
        self.reason = reason

    def code(self):
        return self.status

    def details(self):
        return self.reason


class _FaultChannel:
    """Count wire attempts independently of the official stub's retry loop."""

    def __init__(self, *, reads=None, failures=None, execute_first=False):
        self.evaluator = _Evaluator(1)
        self.reads = list(reads or [])
        self.failures = list(failures or [])
        self.execute_first = execute_first
        self.attempts = []
        self.gets = 0

    def unary_unary(self, path, **kwargs):
        def rpc(request, timeout):
            context = SimpleNamespace(is_active=lambda: True)
            if path.endswith("/GetObservation"):
                self.gets += 1
                if self.reads:
                    raise self.reads.pop(0)
                return self.evaluator.get(request, context)
            self.attempts.append(request.SerializeToString())
            if self.failures:
                if self.execute_first:
                    self.evaluator.step(request, context)
                raise self.failures.pop(0)
            return self.evaluator.step(request, context)
        return rpc


class TransportTests(unittest.TestCase):
    def test_safe_reads_and_explicit_busy_rejection_only(self):
        busy = _Error(grpc.StatusCode.RESOURCE_EXHAUSTED, "another request is in progress")
        unavailable = _Error(grpc.StatusCode.UNAVAILABLE, "not connected")
        channel = _FaultChannel(reads=[unavailable], failures=[busy, busy])
        backend = _Probe()
        with patch("time.sleep"):
            serve(PolicyClient(channel), backend, max_steps=1)
        self.assertEqual(channel.gets, 2)
        self.assertEqual(len(channel.attempts), 3)
        self.assertEqual(len(set(channel.attempts)), 1)
        self.assertEqual(len(channel.evaluator.plant.sent), 1)
        self.assertEqual(len(backend.calls), 1)

    def test_lost_step_reply_can_follow_execution(self):
        for status in (grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.UNAVAILABLE,
                       grpc.StatusCode.CANCELLED, grpc.StatusCode.RESOURCE_EXHAUSTED,
                       grpc.StatusCode.INTERNAL, grpc.StatusCode.INVALID_ARGUMENT):
            with self.subTest(status=status):
                executed = status != grpc.StatusCode.INVALID_ARGUMENT
                channel = _FaultChannel(failures=[_Error(status, "unknown failure")],
                                        execute_first=executed)
                with self.assertRaises(_Error):
                    serve(PolicyClient(channel), _Probe(), max_steps=1)
                self.assertEqual(len(channel.attempts), 1)
                self.assertEqual(len(channel.evaluator.plant.sent), int(executed))

    def test_invalid_schema_echo_and_stale_request(self):
        initial = _Evaluator(1).server._transition
        state = Session(_Probe(), initial)
        state.request()
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            state.request()
        with self.assertRaisesRegex(RuntimeError, "expected echo"):
            state.receive(initial, advanced=True)
        with self.assertRaisesRegex(RuntimeError, "without a reset"):
            state.receive(initial, advanced=False)
        initial.observations[0].actions = bytes(75)
        with self.assertRaisesRegex(ValueError, "byte count"):
            Session(_Probe(), initial)
        initial = _Evaluator(1).server._transition
        initial.observations[0].left_hand_camera_rgb = bytes(100)
        with self.assertRaisesRegex(ValueError, "byte count"):
            Session(_Probe(), initial).request()
        del initial.terminated[:]
        with self.assertRaisesRegex(ValueError, "flag count"):
            Session(_Probe(), initial)


if __name__ == "__main__":
    unittest.main()
