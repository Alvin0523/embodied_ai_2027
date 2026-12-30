"""Offline protocol checks using real ECM wire messages and fake RPC results."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import grpc
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ecm2027_sim_track'))
from phase_client import BatchAdapter, OBSERVATION_SCHEMA, pb


def observation(prior=0):
    values = {key: bytes(np.dtype(dtype).itemsize * int(np.prod(shape)))
              for key, dtype, shape in OBSERVATION_SCHEMA}
    values['actions'] = np.full(19, prior, dtype='<f4').tobytes()
    return pb.Observation(**values)


def reply(n=2, *, ended=(), expired=(), prior=0):
    reset = set(ended) | set(expired)
    return pb.Transition(
        observations=[observation(0 if i in reset else prior) for i in range(n)],
        terminated=[i in ended for i in range(n)],
        truncated=[i in expired for i in range(n)],
        final_observations=[observation(99) for _ in range(n)] if reset else [])


class Error(grpc.RpcError):
    def __init__(self, status):
        self.status = status

    def code(self):
        return self.status


class Context:
    def __init__(self, index, weights):
        self.index = index
        self.weights = weights
        self.seen = []
        self.accepted = []

    def predict(self, obs):
        self.seen.append(obs['actions'].copy())
        chunk = np.zeros((16 if self.index else 4, 20), dtype=np.float32)
        chunk[:, (6, 13)] = 1
        chunk[:, 0] = self.index / 10
        chunk[:4, 1] = len(self.seen) + np.arange(4)
        chunk[:, 19] = 2
        return chunk

    def on_accepted(self, row):
        self.accepted.append(row.copy())


class TestBatchAdapter(unittest.TestCase):
    def setUp(self):
        self.rpc = Mock()
        self.rpc.get_observation.return_value = reply()
        self.weights = object()
        self.instances = []

        def factory(index):
            ctx = Context(index, self.weights)
            self.instances.append(ctx)
            return ctx

        self.adapter = BatchAdapter(self.rpc, factory, timeout=4)

    def rows(self):
        return [[list(a.values) for a in call.args[0].actions]
                for call in self.rpc.step.call_args_list]

    def test_interleaved_ends_and_four_tick_queue(self):
        self.rpc.step.side_effect = [reply(ended=(0,), prior=1), reply(expired=(1,), prior=2),
                                     reply(prior=3), reply(prior=4), reply(prior=5), reply()]
        for _ in range(6):
            self.assertTrue(self.adapter.step())
        self.assertEqual([[a[1] for a in b] for b in self.rows()],
                         [[1, 1], [1, 2], [2, 1], [3, 2], [4, 3], [2, 4]])
        self.assertEqual([len(ctx.accepted) for ctx in self.instances], [1, 2, 5, 4])
        self.assertTrue(all(c.weights is self.weights for c in self.instances))
        for ctx in self.instances:
            np.testing.assert_array_equal(ctx.seen[0], np.zeros(19))
        np.testing.assert_array_equal(self.instances[2].seen[1], np.full(19, 5))
        for batch in self.rows():
            self.assertTrue(all(len(a) == 20 and a[19] == 2 for a in batch))

    def test_invalidate_one_slot_only(self):
        self.rpc.step.return_value = reply(prior=1)
        self.adapter.step()
        self.adapter.invalidate(1)
        self.adapter.step()
        self.assertEqual([len(c.seen) for c in self.instances], [1, 2])
        np.testing.assert_array_equal(self.instances[1].seen[1], np.ones(19))

    def test_timeout_reset_does_not_advance_unaffected_slot(self):
        self.rpc.get_observation.side_effect = [reply(), reply(expired=(1,))]
        self.rpc.step.side_effect = [reply(), Error(grpc.StatusCode.FAILED_PRECONDITION), reply()]
        self.assertTrue(self.adapter.step())
        self.assertFalse(self.adapter.step())
        self.assertTrue(self.adapter.step())
        self.assertEqual([[a[1] for a in b] for b in self.rows()], [[1, 1], [2, 2], [2, 1]])
        self.assertEqual([len(c.accepted) for c in self.instances], [2, 1, 1])
        self.assertEqual([len(c.seen) for c in self.instances], [1, 1, 1])

    def test_rejection_on_first_proposal_does_not_repredict(self):
        self.rpc.get_observation.side_effect = [reply(), reply(expired=(0,))]
        self.rpc.step.side_effect = [Error(grpc.StatusCode.FAILED_PRECONDITION), reply()]
        self.assertFalse(self.adapter.step())
        self.assertTrue(self.adapter.step())
        self.assertEqual([len(c.accepted) for c in self.instances], [0, 1, 1])
        self.assertEqual([len(c.seen) for c in self.instances], [1, 1, 1])

    def test_ambiguous_timeout_never_replayed(self):
        self.rpc.step.side_effect = Error(grpc.StatusCode.DEADLINE_EXCEEDED)
        with self.assertRaises(Error):
            self.adapter.step()
        with self.assertRaises(RuntimeError):
            self.adapter.step()
        self.assertEqual(self.rpc.step.call_count, 1)
        self.assertEqual(self.rpc.get_observation.call_count, 1)
        self.assertFalse(any(c.accepted for c in self.instances))

    def test_bad_command_stays_local(self):
        for index, bad in [(0, 11), (2, np.nan), (6, 0), (19, 31), (19, 20)]:
            with self.subTest(index=index, bad=bad):
                row = Context(0, self.weights).predict({'actions': np.zeros(19)})
                row[0, index] = bad
                if bad == 20:
                    row[0, 16:] = 20  # all wheels valid individually, decoded speed invalid
                adapter = BatchAdapter(self.rpc, lambda i: Mock(predict=Mock(return_value=row)))
                with self.assertRaises(ValueError):
                    adapter.step()
        self.rpc.step.assert_not_called()

    def test_protocol_batch_extremes(self):
        for n in (1, 27):
            with self.subTest(n=n):
                rpc = Mock()
                rpc.get_observation.return_value = rpc.step.return_value = reply(n)
                adapter = BatchAdapter(rpc, lambda index: Context(index, self.weights))
                self.assertTrue(adapter.step())
                batch = rpc.step.call_args.args[0]
                self.assertEqual(len(batch.actions), n)
                for i, action in enumerate(batch.actions):
                    self.assertAlmostEqual(action.values[0], i/10, places=6)

    def test_shared_mutable_slot_context_rejected(self):
        singleton = Context(0, self.weights)
        adapter = BatchAdapter(self.rpc, lambda _: singleton)
        with self.assertRaises(ValueError):
            adapter.step()
        self.rpc.step.assert_not_called()

    def test_malformed_flags_rejected(self):
        self.rpc.get_observation.return_value = pb.Transition(observations=[observation()])
        with self.assertRaises(ValueError):
            self.adapter.step()
        self.rpc.step.assert_not_called()


if __name__ == '__main__':
    unittest.main()
