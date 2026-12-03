"""Per-task hand normalization carried alongside every packed action chunk."""
import torch

FIELDS = ("hand_action_min", "hand_action_max")


def hand_bounds_from_metadata(metadata, robot_type):
    if robot_type not in ("single_arm", "dual_arm"):
        raise ValueError("Unknown robot layout")
    if hasattr(metadata, "model_dump"):
        metadata = metadata.model_dump()
    statistics = metadata["statistics"]["action"]
    names = [("hand_primary", 12), ("hand_extra", 4)]
    if robot_type == "dual_arm":
        names += [("left_hand_primary", 12), ("left_hand_extra", 4)]
    output = {}
    for field, stat in zip(FIELDS, ("min", "max")):
        values = []
        for name, dimension in names:
            vector = statistics[name][stat]
            if len(vector) != dimension:
                raise ValueError(f"Wrong statistics dimension: {name}.{stat}")
            values.extend(vector)
        output[field] = torch.tensor(values, dtype=torch.float32)
    validate_bounds(output)
    return output


def validate_bounds(sample):
    if any(name not in sample for name in FIELDS):
        raise ValueError("Missing per-task hand action min/max for fingertip geometry")
    minimum, maximum = (sample[name] for name in FIELDS)
    if (not torch.is_tensor(minimum) or not torch.is_tensor(maximum)
            or minimum.ndim != 1 or minimum.shape != maximum.shape
            or minimum.numel() not in (16, 32)):
        raise ValueError("Sample hand action bounds must be matching 16/32-dimensional vectors")
    if not torch.isfinite(minimum).all() or not torch.isfinite(maximum).all() or (maximum < minimum).any():
        raise ValueError("Nonfinite or reversed per-task hand normalization statistics")


def append_hand_metadata(sequence_status, sample):
    validate_bounds(sample)
    for field in FIELDS:
        sequence_status.setdefault(field, []).append(sample[field])


def pack_hand_metadata(sequence_status, num_action_chunks):
    result = {}
    for field in FIELDS:
        values = sequence_status.get(field, [])
        if len(values) != num_action_chunks or not values:
            raise ValueError("Hand normalization metadata does not align with packed action chunks")
        if len({tuple(value.shape) for value in values}) != 1:
            raise ValueError("Single-arm and dual-arm samples cannot share a packed batch")
        result[field] = torch.stack(values)
    return result
