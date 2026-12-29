"""NVIDIA GR00T N1.7 policy for the Galbot G1 checkpoint."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy import Gr00tPolicy

from .actions import accepted


# Exact single instruction from the TRAIN tasks.jsonl.
TASK = ("Lift the chamber top, extract the large part, pack it into the box, wipe the chamber, "
        "unbox and place the replacement, then close and lock the chamber.")
LANGUAGE = "annotation.human.task_description"
CAMERAS = {
    "head": ("first_person_camera_rgb", (480, 640, 3)),
    "left_wrist": ("left_hand_camera_rgb", (224, 224, 3)),
    "right_wrist": ("right_hand_camera_rgb", (224, 224, 3)),
}
HORIZON = 16


def _check_policy(policy):
    expected = {"video": (list(CAMERAS), [0]), "state": (["joint_pos"], [0]),
                "language": ([LANGUAGE], [0]), "action": (["control"], list(range(HORIZON)))}
    config = policy.get_modality_config()
    for key, (fields, times) in expected.items():
        if config[key].modality_keys != fields or config[key].delta_indices != times:
            raise ValueError(f"unexpected G1 {key} modality")
    action, = config["action"].action_configs
    if (action.rep.value, action.type.value, action.format.value) != ("absolute", "non_eef", "default"):
        raise ValueError("expected absolute 20D controls in the original representation")
    processor = policy.processor
    tag = EmbodimentTag.NEW_EMBODIMENT.value
    stats = processor.state_action_processor.norm_params[tag]
    if (int(stats["state"]["joint_pos"]["dim"]) != 77
            or int(stats["action"]["control"]["dim"]) not in (20, 24)
            or processor.embodiment_id_mapping[tag] != 10):
        raise ValueError("mismatched G1 state/action statistics or embodiment")
    if not processor.letter_box_transform or processor.exclude_state:
        raise ValueError("G1 requires the trained letterbox transform and public joint state")
    model = policy.model.config
    if not (model.strict_action_padding_mask and model.strict_vl_padding_mask):
        raise ValueError("G1 requires the training checkpoint's strict action and VL masks")
    width = int(stats["action"]["control"]["dim"])
    if width == 24 and (model.use_percentiles or processor.use_percentiles):
        raise ValueError("D6 must use the full range for the 24-D control encoding")
    return width


def _inputs(obs, n):
    q = obs["joint_pos"]
    if q.dtype != np.float32 or q.shape != (n, 77) or not np.isfinite(q).all():
        raise ValueError("expected finite float32 [B,77] joint positions")
    video = {}
    for name, (key, shape) in CAMERAS.items():
        frames = obs[key]
        if frames.dtype != np.uint8 or frames.shape != (n, *shape):
            raise ValueError(f"invalid {key} RGB frames")
        # Keep three different native shapes. Gr00tPolicy transforms each view
        # through the checkpoint processor before stacking tensorized frames.
        video[name] = frames[:, None]
    return {"video": video, "state": {"joint_pos": q[:, None]},
            "language": {LANGUAGE: [[TASK] for _ in range(n)]}}


def _unit_controls(values, n):
    controls = np.array(values, dtype=np.float32, copy=True)
    if controls.shape != (n, HORIZON, 20) or not np.isfinite(controls).all():
        raise ValueError("invalid G1 control chunk")
    for section in (slice(3, 7), slice(10, 14)):
        quat = controls[..., section].astype(np.float64)
        norm = np.linalg.norm(quat, axis=-1, keepdims=True)
        if (norm == 0).any():
            raise ValueError("zero quaternion has no predicted orientation")
        controls[..., section] = quat / norm
    accepted(controls.reshape(-1, 20))  # Validate wire bounds without clipping.
    return controls


class _SlotNoise(torch.overrides.TorchFunctionMode):
    """Optional independent RNGs for the one pinned N1.7 Gaussian action draw."""

    def __init__(self, states, head, seed):
        self.states = states
        self.seed = seed
        self.size = (len(states), head.config.action_horizon, head.action_dim)
        self.draws = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if (func is torch.randn and not args and set(kw) == {"size", "dtype", "device"}
                and tuple(kw["size"]) == self.size):
            self.draws += 1
            rows = []
            for i, state in enumerate(self.states):
                if "flow_rng" not in state:
                    index = getattr(state, "index", i)
                    state["flow_rng"] = torch.Generator(device=kw["device"]).manual_seed(
                        (self.seed + index) % (1 << 64))
                rows.append(func(size=(1, *self.size[1:]), device=kw["device"],
                                 dtype=kw["dtype"], generator=state["flow_rng"]))
            return torch.cat(rows, dim=0)
        return func(*args, **kw)


class G1:
    """A single native model. The adapter supplies independent per-slot state."""

    def __init__(self, checkpoint, *, device="cuda:0", seed=0, steps=None, slot_rng=False):
        if steps is not None and (not isinstance(steps, int) or steps < 1):
            raise ValueError("steps must be positive")
        if not isinstance(seed, int) or not 0 <= seed < 1 << 64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        self.seed = seed
        self.slot_rng = slot_rng
        self.policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT,
                                  str(Path(checkpoint).resolve(strict=True)),
                                  device=device, strict=True)
        self.width = _check_policy(self.policy)
        head = self.policy.model.action_head
        if steps is not None:
            head.num_inference_timesteps = steps
        self.steps = head.num_inference_timesteps
        # Seed after model construction. The standard path consumes the native
        # batched Gaussian draw. No episode data is stored on the shared model.
        if not slot_rng:
            torch.manual_seed(seed)

    @torch.inference_mode()
    def predict(self, obs, states):
        n = len(states)
        if n == 0 or len({id(s) for s in states}) != n:
            raise ValueError("expected a distinct state per observation")
        inputs = _inputs(obs, n)
        noise = (_SlotNoise(states, self.policy.model.action_head, self.seed)
                 if self.slot_rng else nullcontext())
        with noise:
            actions, _ = self.policy.get_action(inputs)
        if self.slot_rng and noise.draws != 1:
            raise RuntimeError("expected one pinned N1.7 Gaussian draw")
        predictions = np.asarray(actions["control"])
        if predictions.shape != (n, HORIZON, self.width):
            raise ValueError(f"Unexpected native GR00T action shape {predictions.shape}")
        self.last_prediction = predictions.copy()
        if self.width == 24:
            # The deterministic inverse of the representation used to build train-d6.
            from g1d6_codec import decode
            predictions = decode(predictions)
        return _unit_controls(predictions, n)
