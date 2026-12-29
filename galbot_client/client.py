"""Synchronous, per-environment GR00T action queues for the official gRPC API."""

from collections import deque
from dataclasses import dataclass, field
import os
from typing import Protocol

import grpc
import numpy as np

from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.chamber_schema import OBSERVATION_SCHEMA
from robofinals.distributed.grpc_policy import PolicyClient

from .actions import accepted, encode, processed_base


class Backend(Protocol):
    def predict(self, obs: dict[str, np.ndarray], states: list[dict]) -> np.ndarray:
        """Predict [B,H,20] legacy commands for exactly the B due environments."""
        ...


class _State(dict):
    """Empty episode data carrying the stable batch index for optional RNG streams."""

    def __init__(self, index):
        super().__init__()
        self.index = index


@dataclass
class _Slot:
    state: dict
    pending: deque = field(default_factory=deque)


def _read(row, key, dtype, shape):
    data = getattr(row, key)
    kind = np.dtype(dtype).newbyteorder("<")
    if len(data) != kind.itemsize * int(np.prod(shape)):
        raise ValueError(f"invalid byte count for {key}")
    result = np.frombuffer(data, dtype=kind).reshape(shape)
    if kind.kind == "f" and not np.isfinite(result).all():
        raise ValueError(f"non-finite {key} observation")
    return result


def _observations(rows):
    return {
        key: np.stack([_read(row, key, dtype, shape) for row in rows])
        for key, dtype, shape in OBSERVATION_SCHEMA
    }


def _parse(transition, expected):
    n = len(transition.observations)
    if not 1 <= n <= 27 or (expected is not None and n != expected):
        raise ValueError(f"unexpected environment count {n}")
    if len(transition.terminated) != n or len(transition.truncated) != n:
        raise ValueError("invalid termination flag count")
    ended = np.logical_or(transition.terminated, transition.truncated)
    # Only the new observation is consumed. Terminal data never goes to GR00T.
    echo = np.stack([_read(row, "actions", "float32", (19,))
                     for row in transition.observations])
    if np.any(echo[ended] != 0):
        raise ValueError("expected zero previous command on reset")
    return ended, echo


class Session:
    """One connection. A request stays pending until the server confirms a step."""

    def __init__(self, backend: Backend, initial, *, prefix=4, wire_dim=20,
                 include_processed=False):
        if not isinstance(prefix, int) or prefix < 1:
            raise ValueError("prefix must be a positive integer")
        if wire_dim not in (19, 20):
            raise ValueError("wire_dim must be 19 or 20")
        _, self.echo = _parse(initial, None)
        if wire_dim == 19 and self.echo.any():
            raise ValueError("native inverse EMA requires an initial reset observation")
        self.backend = backend
        self.prefix = prefix
        self.wire_dim = wire_dim
        self.include_processed = include_processed
        self.slots = [_Slot(_State(i)) for i in range(len(self.echo))]
        self.velocity = self.echo[:, 16:].copy()
        self.transition = initial
        self._expected = None

    def request(self):
        """Plan only empty queues. Peek at the current command without consuming it."""
        if self._expected is not None:
            raise RuntimeError("unresolved Step, refusing to resend")
        due = [i for i, slot in enumerate(self.slots) if not slot.pending]
        if due:
            obs = _observations([self.transition.observations[i] for i in due])
            if self.include_processed:
                feedback = obs["actions"].copy()
                feedback[:, 16:] = self.velocity[due]
                obs["processed_actions"] = feedback
            states = [self.slots[i].state for i in due]
            plans = np.asarray(self.backend.predict(obs, states), dtype=np.float32)
            if (plans.ndim != 3 or plans.shape[0] != len(due)
                    or plans.shape[1] < self.prefix or plans.shape[2] != 20):
                raise ValueError(f"backend returned {plans.shape}, expected "
                                 f"[{len(due)},H,20] with H >= {self.prefix}")
            for i, plan in zip(due, plans):
                self.slots[i].pending.extend(plan[:self.prefix].copy())
        legacy = np.stack([slot.pending[0] for slot in self.slots])
        wire = encode(legacy, self.velocity, wire_dim=self.wire_dim)
        self._expected = accepted(wire)
        return pb.ActionBatch(actions=[pb.Action(values=row) for row in wire])

    def receive(self, transition, *, advanced):
        """Commit a Step or consume the reset fetched after FAILED_PRECONDITION."""
        if self._expected is None:
            raise RuntimeError("no Step awaiting acknowledgement")
        ended, echo = _parse(transition, len(self.slots))
        keep = ~ended
        expected = self._expected if advanced else self.echo
        if not np.allclose(echo[keep], expected[keep], rtol=0, atol=2e-6):
            raise RuntimeError("server previous command differs from the expected echo")
        if advanced:
            self.velocity = processed_base(self.velocity, echo, wire_dim=self.wire_dim)
            for slot in self.slots:
                slot.pending.popleft()
        elif not np.any(transition.truncated):
            raise RuntimeError("wall-time rejection without a reset observation")
        # On a wall-time rejection, unfinished peers retain both the head of
        # their queue and the history append made while predicting that head.
        for i in np.flatnonzero(ended):
            self.slots[i] = _Slot(_State(int(i)))
            self.velocity[i] = 0
        self.echo = echo
        self.transition = transition
        self._expected = None


def serve(client, backend: Backend, *, prefix=4, wire_dim=20, include_processed=False,
          timeout=300 * 60, max_steps=None):
    """Use official PolicyClient retries only. max_steps is for finite tests."""
    initial = client.get_observation(pb.Empty(), timeout=timeout)
    session = Session(backend, initial, prefix=prefix, wire_dim=wire_dim,
                      include_processed=include_processed)
    steps = 0
    while max_steps is None or steps < max_steps:
        request = session.request()
        try:
            transition = client.step(request, timeout=timeout)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                # A transport failure may follow execution. No safe retry token
                # exists, and identical commands can have identical echoes.
                raise
            transition = client.get_observation(pb.Empty(), timeout=timeout)
            session.receive(transition, advanced=False)
        else:
            session.receive(transition, advanced=True)
            steps += 1
    return session


def run(backend: Backend, *, prefix=4, wire_dim=20, include_processed=False,
        timeout=300 * 60, max_steps=None):
    """Connect to the evaluator and use one learned backend for every environment."""
    options = (("grpc.max_receive_message_length", 64 * 1024 * 1024),
               ("grpc.enable_retries", 0))
    with grpc.insecure_channel(os.environ["ECM27_EVAL_ENDPOINT"], options=options) as channel:
        grpc.channel_ready_future(channel).result(timeout=timeout)
        return serve(PolicyClient(channel), backend, prefix=prefix, wire_dim=wire_dim,
                     include_processed=include_processed, timeout=timeout,
                     max_steps=max_steps)
