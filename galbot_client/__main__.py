"""No-argument policy image entrypoint for the official evaluator."""

import os

from .client import run


def main():
    if not os.environ.get("ECM27_EVAL_ENDPOINT"):
        raise ValueError("ECM27_EVAL_ENDPOINT must contain the evaluator's host and port")
    prefix = int(os.getenv("GALBOT_PREFIX", "4"))
    if prefix not in range(1, 17):
        raise ValueError("GALBOT_PREFIX must be between 1 and 16")
    wire_dim = int(os.getenv("GALBOT_WIRE_DIM", "20"))
    if wire_dim not in (19, 20):
        raise ValueError("GALBOT_WIRE_DIM must be 19 or 20")
    steps = os.getenv("GALBOT_STEPS")
    # Set offline mode before importing the model libraries.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
                      TOKENIZERS_PARALLELISM="false")
    from .g1 import G1

    backend = G1(os.getenv("GALBOT_CHECKPOINT", "checkpoint"),
                 device=os.getenv("GALBOT_DEVICE", "cuda:0"),
                 seed=int(os.getenv("GALBOT_SEED", "0")),
                 steps=int(steps) if steps is not None else None)
    run(backend, prefix=prefix, wire_dim=wire_dim)


if __name__ == "__main__":
    main()
