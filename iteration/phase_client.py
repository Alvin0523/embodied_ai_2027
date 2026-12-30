"""Synchronous ECM client adapter. Import robofinals from the evaluator client package.

Construct BatchAdapter(PolicyClient(channel), factory), then call step() repeatedly.
The factory receives the slot index. It must provide fresh episode state and can
close over shared read-only weights. Each context predicts a (4,20) or (16,20)
array from one decoded observation. Only the first four commands are queued.
Record executed motion in optional on_accepted(row) rather than in predict().
"""
from collections import deque

import grpc
import numpy as np
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.chamber_schema import OBSERVATION_SCHEMA


def decode(observation):
    """Preserve the server's 19 floats of previous action, including reset zeros."""
    return {
        name: np.frombuffer(getattr(observation, name), np.dtype(dtype).newbyteorder('<'))
        .reshape(shape).copy()
        for name, dtype, shape in OBSERVATION_SCHEMA
    }


def _chunk(prediction):
    a = np.asarray(prediction, dtype=np.float32)
    if a.shape not in ((4, 20), (16, 20)):
        raise ValueError('expected four or sixteen legacy 20-value targets')
    a = a[:4].copy()
    if not np.isfinite(a).all() or (np.abs(a[:, (0, 1, 2, 7, 8, 9)]) > 10).any():
        raise ValueError('non-finite command or invalid arm coordinate')
    for q in (a[:, 3:7], a[:, 10:14]):
        if (np.linalg.norm(q.astype(np.float64), axis=1) < 1e-6).any():
            raise ValueError('invalid quaternion')
    w1, w2, w3, w4 = a[:, 16:].astype(np.float64).T
    base = np.array([w1+w2+w3+w4, -w1+w2+w3-w4, -w1+w2-w3+w4]) / 4
    if (np.abs(a[:, 16:]) > 30).any() or (np.abs(base) > 10).any():
        raise ValueError('invalid legacy wheel command or decoded velocity')
    return a


class BatchAdapter:
    """One call per batch, with no replay after uncertain transport failures."""

    def __init__(self, client, factory, timeout=300*60):
        self.client = client
        self.factory = factory
        self.timeout = timeout
        self._contexts = []
        self._queues = []
        self._observations = None
        self._blocked = False

    def _receive(self, transition):
        obs = transition.observations  # final_observations belong to the previous episode
        n = len(obs)
        if not 1 <= n <= 27 or len(transition.terminated) != n or len(transition.truncated) != n:
            raise ValueError('malformed environment batch')
        if not self._contexts:
            self._contexts = [None] * n
            self._queues = [deque() for _ in range(n)]
        if n != len(self._contexts):
            raise ValueError('evaluator environment count changed')
        for i in range(n):
            if self._contexts[i] is None or transition.terminated[i] or transition.truncated[i]:
                self._queues[i].clear()
                self._contexts[i] = self.factory(i)
        if len({id(ctx) for ctx in self._contexts}) != n:
            raise ValueError('slots must not share a mutable policy context')
        self._observations = obs

    def invalidate(self, index):
        """Discard only this slot's remaining rows after a state change."""
        self._queues[index].clear()

    def step(self):
        """Return True on acceptance, False on a confirmed pre-execution rejection.

        On any other failure the caller receives the exception and this adapter
        cannot send further requests. No attempt is made to guess whether a
        timed-out Step was executed.
        """
        if self._blocked:
            raise RuntimeError('batch state is no longer synchronized')
        self._blocked = True
        if self._observations is None:
            self._receive(self.client.get_observation(pb.Empty(), timeout=self.timeout))
        request = pb.ActionBatch()
        for i, (ctx, pending) in enumerate(zip(self._contexts, self._queues)):
            if not pending:
                pending.extend(_chunk(ctx.predict(decode(self._observations[i]))))
            request.actions.add(values=pending[0].tolist())
        try:
            transition = self.client.step(request, timeout=self.timeout)
        except grpc.RpcError as exc:
            if exc.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
            # No action applied in any slot. Keep unaffected proposals intact.
            transition = self.client.get_observation(pb.Empty(), timeout=self.timeout)
            if not any(transition.truncated):
                raise RuntimeError('rejected Step lacked a timeout reset') from exc
            self._receive(transition)
            self._blocked = False
            return False
        for ctx, pending in zip(self._contexts, self._queues):
            row = pending.popleft()
            hook = getattr(ctx, 'on_accepted', None)
            if hook is not None:
                hook(row)
        self._receive(transition)
        self._blocked = False
        return True
