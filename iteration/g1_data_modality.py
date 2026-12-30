"""GalBot's original public 77-state, absolute 20-D command and three camera streams."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

# Non-EEF/DEFAULT preserves each scalar, including the two original XYZW quaternions.
# No relative or pose conversion. The state and action have different semantics.
galbot_config = {
    "video": ModalityConfig(
        delta_indices=[0], modality_keys=["head", "left_wrist", "right_wrist"]
    ),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["joint_pos"]),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=["control"],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            )
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0], modality_keys=["annotation.human.task_description"]
    ),
}

register_modality_config(galbot_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
