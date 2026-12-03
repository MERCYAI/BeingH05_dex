"""Register the explicit custom native mapping in Being-H05 without editing it.

Training tables MUST use converted state_native (22/44 rotvec dimensions),
not the original DexJoCo observation.state (23/46 quaternion dimensions).
Actions are the official DexJoCo policy action vectors (22/44 absolute dims).
"""

from configs.data_config import BaseDataConfig, DATA_CONFIG_MAP, ModalityDef
from BeingH.dataset.transform.base import ComposedModalityTransform
from BeingH.dataset.transform.state_action import StateActionToTensor, StateActionTransform

from .contract import layout


def _make_config(robot_type):
    spec = layout(robot_type)

    class DexJoCoNativeConfig(BaseDataConfig):
        VIDEO_KEYS = ["video." + name for name in spec["camera_keys"]]
        VIDEO_SOURCE_COLUMNS = {"video." + name: "observation.images." + name for name in spec["camera_keys"]}
        STATE_KEYS = ["state." + name for name, _, _ in spec["components"]]
        ACTION_KEYS = ["action." + name for name, _, _ in spec["components"]]
        LANGUAGE_KEYS = ["language.instruction"]
        UNIFIED_MAPPING = {k: tuple(v) for k, v in spec["unified_mapping"].items()}
        state_normalization_modes = {key: "min_max" for key in spec["unified_mapping"] if key.startswith("state.")}
        action_normalization_modes = {key: "min_max" for key in spec["unified_mapping"] if key.startswith("action.")}

        def define_modalities(self):
            modalities = {"language.instruction": ModalityDef(source_column="task_index", start=0, end=0)}
            for modality, column in (("state", "state_native"), ("action", "action")):
                for name, (start, end), _ in spec["components"]:
                    modalities[modality + "." + name] = ModalityDef(
                        source_column=column, start=start, end=end, absolute=True,
                        rotation_type="axis_angle" if name.endswith("rotation") else None,
                    )
            return self.add_video_modality(modalities)

        def get_transforms(self):
            return ComposedModalityTransform(transforms=[
                StateActionToTensor(apply_to=self.STATE_KEYS),
                StateActionTransform(apply_to=self.STATE_KEYS, normalization_modes=self.state_normalization_modes),
                StateActionToTensor(apply_to=self.ACTION_KEYS),
                StateActionTransform(apply_to=self.ACTION_KEYS, normalization_modes=self.action_normalization_modes),
            ])

        def get_feature_meta(self):
            return {
                modality + "." + name: ("absolute native " + name, end - start)
                for modality in ("state", "action")
                for name, (start, end), _ in spec["components"]
            }

    DexJoCoNativeConfig.__name__ = "DexJoCo" + ("Dual" if robot_type == "dual_arm" else "Single") + "NativeConfig"
    return DexJoCoNativeConfig


DexJoCoSingleNativeConfig = _make_config("single_arm")
DexJoCoDualNativeConfig = _make_config("dual_arm")


def register():
    DATA_CONFIG_MAP[layout("single_arm")["data_config"]] = DexJoCoSingleNativeConfig
    DATA_CONFIG_MAP[layout("dual_arm")["data_config"]] = DexJoCoDualNativeConfig


register()
