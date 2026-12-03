"""Training/inference contract; this is a custom native-coordinate adaptation.

It is NOT an official Allegro pretrained mapping or the DexJoCo-X FAAS setup.
The exact mapping, normalization and camera order must also be used for training.
"""

REPRESENTATION = "dexjoco_allegro_native_v1"
INSTRUCTION_TEMPLATE = (
    "According to the instruction '{task_description}', "
    "what's the micro-step actions in the next {k} steps?"
)
EMBODIMENT_TAG = "new_embodiment"


def layout(robot_type):
    if robot_type not in ("single_arm", "dual_arm"):
        raise ValueError("robot_type must be single_arm or dual_arm")
    dual = robot_type == "dual_arm"
    # Preserve native Allegro order. The split reserves 12 ordinary hand slots
    # plus 4 extension slots per hand, avoiding overlap with other modalities.
    components = [
        ("eef_position", (0, 3), (0, 3)),
        ("eef_rotation", (3, 6), (3, 6)),
        ("hand_primary", (6, 18), (20, 32)),
        ("hand_extra", (18, 22), (76, 80)),
    ]
    if dual:
        components += [
            ("left_eef_position", (22, 25), (9, 12)),
            ("left_eef_rotation", (25, 28), (12, 15)),
            ("left_hand_primary", (28, 40), (32, 44)),
            ("left_hand_extra", (40, 44), (80, 84)),
        ]
    keys = ["base", "wrist_left", "wrist_right"] if dual else ["base", "wrist"]
    mapping = {
        f"{modality}.{name}": list(slots)
        for modality in ("state", "action")
        for name, _, slots in components
    }
    return {
        "robot_type": robot_type,
        "data_config": "dexjoco_allegro_" + ("dual" if dual else "single") + "_native_v1",
        "state_dim": 46 if dual else 23,
        "policy_dim": 44 if dual else 22,
        "camera_keys": keys,
        "components": components,
        "unified_mapping": mapping,
    }


def manifest_template(robot_type, dataset_name="dexjoco", action_chunk_length=16):
    """Return an UNVERIFIED training artifact template, never an eval-ready claim."""
    spec = layout(robot_type)
    return {
        "schema_version": 1,
        "benchmark": "dexjoco",
        "representation": REPRESENTATION,
        "data_config": spec["data_config"],
        "robot_type": robot_type,
        "dataset_name": dataset_name,
        "embodiment_tag": EMBODIMENT_TAG,
        "action_representation": "absolute_xyz_rotvec_allegro16",
        "quaternion_order": "wxyz",
        "action_chunk_length": action_chunk_length,
        "camera_keys": spec["camera_keys"],
        "unified_mapping": spec["unified_mapping"],
        "normalization": "min_max",
        "image_preprocessing": "rgb_full_frame_resize_bilinear_224_imagenet_v1",
        "instruction_template": INSTRUCTION_TEMPLATE,
        "metadata_sha256": "REPLACE_WITH_SHA256_OF_ACTUAL_TRAINING_METADATA",
        "fine_tuned_on_dexjoco": False,
    }
