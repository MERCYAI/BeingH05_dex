"""Differentiable FK of the exact DexJoCo Allegro collision-tip centers.

The frame is each robot's attachment_site (the controller TCP), not world.
This is a command-geometry objective, not a contact or dynamics model.
"""
import json
import math
from pathlib import Path
import torch
from torch import nn


class FingertipGeometry(nn.Module):
    def __init__(self, robot_type, asset_path=None, length_scale_m=0.1):
        super().__init__()
        if robot_type not in ("single_arm", "dual_arm"):
            raise ValueError("robot_type must be single_arm or dual_arm")
        if not math.isfinite(length_scale_m) or length_scale_m <= 0:
            raise ValueError("length_scale_m must be finite and positive")
        path = Path(asset_path) if asset_path else Path(__file__).resolve().parents[1] / "assets/allegro_kinematics.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data.get("schema_version") != 1 or data.get("length_unit") != "meter"
                or data.get("angle_unit") != "radian" or data.get("frame") != "attachment_site"):
            raise ValueError("Unexpected Allegro geometry units/schema/frame")
        self.robot_type = robot_type
        self.num_hands = 1 if robot_type == "single_arm" else 2
        self.hand_dim = 16 * self.num_hands
        self.length_scale_m = float(length_scale_m)
        keys = ["single_right"] if robot_type == "single_arm" else ["dual_right", "dual_left"]
        self._models = [data["models"][key] for key in keys]
        for model in self._models:
            if len(model["joint_order"]) != 16 or len(model["fingers"]) != 4:
                raise ValueError("Expected four fingers and sixteen joints per hand")
        # Immutable constants are rebuilt once per device/working dtype from the
        # JSON values, so model.bfloat16()/FSDP buffer casting cannot quantize FK.
        # They are not learned state; the asset hash is part of the run contract.
        self._constant_cache = {}

    def _constants(self, device, dtype):
        key = (device.type, device.index, dtype)
        if key not in self._constant_cache:
            tensor = lambda value: torch.tensor(value, device=device, dtype=dtype)
            models = []
            for source in self._models:
                model = {"site_rotation": tensor(source["root_site_rotation"]),
                         "site_position": tensor(source["root_site_position"]), "fingers": []}
                for f in source["fingers"]:
                    chain = []
                    for node in f["chain"]:
                        converted = {"position": tensor(node["position"]), "rotation": tensor(node["rotation"])}
                        if "joint" in node:
                            joint = node["joint"]
                            axis = tensor(joint["axis"])
                            if not torch.isclose(torch.linalg.vector_norm(axis), axis.new_tensor(1.)).item():
                                raise ValueError("MuJoCo joint axis must be unit length")
                            converted["joint"] = {"index": joint["index"], "axis": axis,
                                                   "position": tensor(joint["position"]),
                                                   "reference": joint["reference"]}
                        chain.append(converted)
                    model["fingers"].append({"chain": chain, "tip": tensor(f["tip_point"])})
                models.append(model)
            self._constant_cache[key] = models
        return self._constant_cache[key]

    @staticmethod
    def _rotate(axis, angle):
        x, y, z = axis.unbind()
        zero = x * 0
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
        eye = torch.eye(3, device=angle.device, dtype=angle.dtype)
        outer = axis[:, None] * axis[None, :]
        cosine = angle.cos()[..., None, None]
        sine = angle.sin()[..., None, None]
        return cosine * eye + (1 - cosine) * outer + sine * skew

    def forward(self, joints):
        if not torch.is_tensor(joints):
            raise TypeError("joints must be a floating-point tensor")
        # q.float() alone is insufficient: the surrounding training autocast
        # would otherwise execute the FK matrix products in BF16.
        with torch.autocast(device_type=joints.device.type, enabled=False):
            return self._forward_impl(joints)

    def _forward_impl(self, joints):
        if not torch.is_tensor(joints) or not joints.is_floating_point() or joints.ndim < 1:
            raise TypeError("joints must be a floating-point tensor")
        if joints.shape[-1] != self.hand_dim:
            raise ValueError(f"Expected {self.hand_dim} physical-radian joint commands")
        dtype = torch.float64 if joints.dtype == torch.float64 else torch.float32
        q = joints.to(dtype=dtype)
        models = self._constants(q.device, dtype)
        hands = []
        for hand_index, model in enumerate(models):
            points = []
            for finger in model["fingers"]:
                rotation = model["site_rotation"].T
                position = -(rotation @ model["site_position"])
                for node in finger["chain"]:
                    position = position + (rotation @ node["position"].unsqueeze(-1)).squeeze(-1)
                    rotation = rotation @ node["rotation"]
                    if "joint" in node:
                        joint = node["joint"]
                        angle = q[..., hand_index * 16 + joint["index"]] - joint["reference"]
                        motion = self._rotate(joint["axis"], angle)
                        anchor = joint["position"]
                        offset = anchor - (motion @ anchor.unsqueeze(-1)).squeeze(-1)
                        position = position + (rotation @ offset.unsqueeze(-1)).squeeze(-1)
                        rotation = rotation @ motion
                points.append(position + (rotation @ finger["tip"].unsqueeze(-1)).squeeze(-1))
            hands.append(torch.stack(points, dim=-2))
        return torch.stack(hands, dim=-3)

    def denormalize(self, normalized, minimum, maximum):
        if normalized.ndim != 3 or normalized.shape[-1] != self.hand_dim:
            raise ValueError("Normalized hand actions must be [B,H,D_hand]")
        expected = (normalized.shape[0], self.hand_dim)
        if minimum is None or maximum is None or tuple(minimum.shape) != expected or tuple(maximum.shape) != expected:
            raise ValueError("Per-sample hand min/max must be [B,D_hand]")
        dtype = torch.float64 if normalized.dtype == torch.float64 else torch.float32
        minimum, maximum = minimum.to(device=normalized.device, dtype=dtype), maximum.to(device=normalized.device, dtype=dtype)
        if not torch.isfinite(minimum).all() or not torch.isfinite(maximum).all() or (maximum < minimum).any():
            raise ValueError("Invalid hand normalization statistics")
        # Matches native Normalizer.inverse, including constant min==max dims.
        return (normalized.to(dtype=dtype) + 1) * 0.5 * (maximum - minimum).unsqueeze(1) + minimum.unsqueeze(1)

    def loss(self, pred_clean_norm, target_clean_norm, minimum, maximum):
        if pred_clean_norm.shape != target_clean_norm.shape:
            raise ValueError("Prediction/target action shapes must match")
        predicted = self(self.denormalize(pred_clean_norm, minimum, maximum))
        with torch.no_grad():
            target = self(self.denormalize(target_clean_norm, minimum, maximum))
        return ((predicted - target) / self.length_scale_m).square().mean()
