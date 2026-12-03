"""Arm/hand composition, gradient routing and grouped flow/geometric losses."""
import torch
from torch import nn

from .expert import HandActionExpert, HandExpertConfig, flow_time_vector


def scale_gradient(value, scale):
    """Identity in the forward pass, multiplicative scale only in backward."""
    return value.detach() + scale * (value - value.detach())


class JointHandBranch(nn.Module):
    def __init__(self, config, geometry):
        super().__init__()
        if not isinstance(config, HandExpertConfig):
            raise TypeError("config must be HandExpertConfig")
        if not isinstance(geometry, nn.Module) or not callable(getattr(geometry, "loss", None)):
            raise TypeError("geometry must be an nn.Module exposing loss(pred,target,min,max)")
        self.config = config
        self.expert = HandActionExpert(config)
        self.geometry = geometry
        arm = list(range(6))
        hand = list(range(20, 32)) + list(range(76, 80))
        position, rotation = [0, 1, 2], [3, 4, 5]
        if config.num_hands == 2:
            arm += list(range(9, 15))
            hand += list(range(32, 44)) + list(range(80, 84))
            position += [9, 10, 11]
            rotation += [12, 13, 14]
        for name, values in (("arm_indices", arm), ("hand_indices", hand),
                             ("position_indices", position), ("rotation_indices", rotation)):
            self.register_buffer(name, torch.tensor(values, dtype=torch.long), persistent=True)
        input_mask = torch.ones(200)
        input_mask[hand] = 0
        self.register_buffer("arm_input_mask", input_mask, persistent=True)
        expected_valid = torch.zeros(200, dtype=torch.bool)
        expected_valid[arm + hand] = True
        self.register_buffer("expected_action_valid", expected_valid, persistent=True)

    def encode_arm_input(self, full_x):
        """Do not expose hand action targets/noise to the native arm encoder.

        This deliberate input convention is identical in training and sampling.
        It does not mask the observed state and does not change inactive slots
        outside the hand representation.
        """
        if full_x.shape[-1] != 200:
            raise ValueError("Native action input must have 200 dimensions")
        return full_x * self.arm_input_mask.to(dtype=full_x.dtype)

    def decode(self, arm_hidden, arm_velocity_full, noisy_full, flow_time,
               state_full, visual_tokens, visual_padding_mask=None):
        if noisy_full.ndim != 3 or noisy_full.shape[1:] != (self.config.horizon, 200):
            raise ValueError("noisy_full must be [B,16,200]")
        if arm_velocity_full.shape != noisy_full.shape or state_full.shape != (noisy_full.shape[0], 200):
            raise ValueError("Native velocity/state shape mismatch")
        time = flow_time_vector(flow_time, noisy_full.shape[0], noisy_full).view(-1, 1, 1)
        arm_velocity = arm_velocity_full.index_select(-1, self.arm_indices)
        arm_plan = noisy_full.index_select(-1, self.arm_indices) + (1.0 - time) * arm_velocity
        hand_velocity = self.expert(
            noisy_full.index_select(-1, self.hand_indices), flow_time,
            state_full.index_select(-1, self.hand_indices),
            scale_gradient(arm_hidden, self.config.arm_gradient_scale),
            scale_gradient(arm_plan, self.config.arm_gradient_scale),
            visual_tokens, visual_padding_mask)
        composed = torch.zeros_like(arm_velocity_full)
        composed = composed.index_copy(-1, self.arm_indices, arm_velocity)
        return composed.index_copy(-1, self.hand_indices, hand_velocity)

    def forward(self, *args, **kwargs):
        return self.decode(*args, **kwargs)

    def validate_action_mask(self, valid_mask, reference):
        if valid_mask.shape != reference.shape:
            raise ValueError("valid_mask must exactly match [B,16,200]")
        expected = self.expected_action_valid.reshape(1, 1, 200).expand_as(reference)
        if not torch.equal(valid_mask.to(dtype=torch.bool), expected):
            raise ValueError("Action mask differs from the configured homogeneous arm/hand layout")
        if not torch.equal(valid_mask, valid_mask.to(dtype=torch.bool).to(dtype=valid_mask.dtype)):
            raise ValueError("Action mask must contain only zero/one values")

    def loss(self, pred_velocity, noisy_full, velocity_target, target_full,
             flow_time, valid_mask, hand_action_min, hand_action_max):
        if noisy_full.ndim != 3 or noisy_full.shape[1:] != (self.config.horizon, 200):
            raise ValueError("Flow loss tensors must be [B,16,200]")
        if any(value.shape != noisy_full.shape for value in (pred_velocity, velocity_target, target_full)):
            raise ValueError("Flow prediction, target and noisy action shapes must match")
        self.validate_action_mask(valid_mask, noisy_full)
        expected_bounds = (noisy_full.shape[0], self.config.hand_dim)
        if hand_action_min is None or hand_action_max is None or hand_action_min.shape != expected_bounds or hand_action_max.shape != expected_bounds:
            raise ValueError("Geometry requires task-specific hand action min/max for every packed sample")
        # Accumulate supervised errors in fp32 even when the experts use bf16.
        error = (pred_velocity.float() - velocity_target.float()).square()
        position_loss = error.index_select(-1, self.position_indices).mean()
        rotation_loss = error.index_select(-1, self.rotation_indices).mean()
        hand_loss = error.index_select(-1, self.hand_indices).mean()
        time = flow_time_vector(flow_time, noisy_full.shape[0], noisy_full).float().view(-1, 1, 1)
        hand_clean = (noisy_full.index_select(-1, self.hand_indices).float()
                      + (1.0 - time) * pred_velocity.index_select(-1, self.hand_indices).float())
        geometry_loss = self.geometry.loss(hand_clean, target_full.index_select(-1, self.hand_indices).float(),
                                           hand_action_min.float(), hand_action_max.float())
        if geometry_loss.ndim != 0:
            raise ValueError("Fingertip geometry loss must be a scalar")
        total = position_loss + rotation_loss + hand_loss + self.config.geometry_weight * geometry_loss
        return {"action_loss": total, "arm_position_fm": position_loss.detach(),
                "arm_rotation_fm": rotation_loss.detach(), "hand_fm": hand_loss.detach(),
                "fingertip_geometry": geometry_loss.detach()}
