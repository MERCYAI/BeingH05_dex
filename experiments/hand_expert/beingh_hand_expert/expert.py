"""Randomly initialized conditional flow expert for one or two Allegro hands.

Each token represents one hand at one position within the action chunk. Both
hands of a bimanual sample share attention; different batch samples never do.
Flow time is embedded separately from position within the action chunk.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class HandExpertConfig:
    robot_type: str
    width: int = 512
    layers: int = 4
    heads: int = 8
    horizon: int = 16
    arm_context_dim: int = 1024
    visual_dim: int = 2048
    arm_gradient_scale: float = 0.1
    geometry_weight: float = 0.01

    def __post_init__(self):
        if self.robot_type not in ("single_arm", "dual_arm"):
            raise ValueError("robot_type must be single_arm or dual_arm")
        for name in ("width", "layers", "heads", "horizon", "arm_context_dim", "visual_dim"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width < 8 or self.width % 2 or self.width % self.heads:
            raise ValueError("width must be even, at least 8, and divisible by heads")
        if self.horizon != 16 or self.arm_context_dim != 1024 or self.visual_dim != 2048:
            raise ValueError("This experiment requires native H16, arm width1024, vision width2048")
        for name in ("arm_gradient_scale", "geometry_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 < self.arm_gradient_scale <= 1:
            raise ValueError("arm_gradient_scale must be in (0, 1]; arm/hand training remains joint")
        if self.geometry_weight < 0:
            raise ValueError("geometry_weight must be nonnegative")

    @property
    def num_hands(self):
        return 1 if self.robot_type == "single_arm" else 2

    @property
    def hand_dim(self):
        return self.num_hands * 16

    @property
    def arm_dim(self):
        return self.num_hands * 6

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


def flow_time_vector(flow_time, batch_size, reference):
    """Convert a scalar or one scalar per sample without detaching gradients."""
    time = torch.as_tensor(flow_time, device=reference.device, dtype=reference.dtype)
    if time.numel() == 1:
        return time.reshape(1).expand(batch_size)
    if time.numel() != batch_size:
        raise ValueError("Flow time must be scalar or one value per sample; per-token RTC is unsupported")
    return time.reshape(batch_size)


class _HandBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.arm_norm = nn.LayerNorm(width)
        self.arm_attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.visual_norm = nn.LayerNorm(width)
        self.visual_attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, tokens, arm_context, visual_context, visual_padding_mask):
        normalized = self.self_norm(tokens)
        tokens = tokens + self.self_attention(normalized, normalized, normalized, need_weights=False)[0]
        tokens = tokens + self.arm_attention(self.arm_norm(tokens), arm_context, arm_context, need_weights=False)[0]
        tokens = tokens + self.visual_attention(self.visual_norm(tokens), visual_context, visual_context,
                                               key_padding_mask=visual_padding_mask, need_weights=False)[0]
        return tokens + self.ff(self.ff_norm(tokens))


class HandActionExpert(nn.Module):
    """Conditional flow velocity in native Allegro joint order, never residuals."""
    def __init__(self, config):
        super().__init__()
        if not isinstance(config, HandExpertConfig):
            raise TypeError("config must be HandExpertConfig")
        self.config = config
        w = config.width
        self.hand_input = nn.Linear(32, w)  # noisy action16 + currently observed joint16
        self.time_mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        self.position_embedding = nn.Parameter(torch.empty(config.horizon, w))
        self.side_embedding = nn.Parameter(torch.empty(config.num_hands, w))
        self.arm_context_projection = nn.Linear(config.arm_context_dim, w)
        self.arm_plan_projection = nn.Linear(config.arm_dim, w)
        self.visual_projection = nn.Linear(config.visual_dim, w)
        self.blocks = nn.ModuleList([_HandBlock(w, config.heads) for _ in range(config.layers)])
        self.output_norm = nn.LayerNorm(w)
        self.output = nn.Linear(w, 16)
        nn.init.normal_(self.position_embedding, std=0.02)
        nn.init.normal_(self.side_embedding, std=0.02)
        # A full hand generator has no pretrained identity to preserve. A small
        # nonzero head lets all expert layers receive gradient immediately.
        nn.init.normal_(self.output.weight, std=0.002)
        nn.init.zeros_(self.output.bias)

    def _time_embedding(self, time):
        half = self.config.width // 2
        frequency = torch.exp(torch.arange(half, device=time.device, dtype=torch.float32)
                              * (-math.log(10000.0) / max(1, half - 1)))
        phases = time.float().unsqueeze(-1) * frequency.unsqueeze(0) * 1000.0
        embedding = torch.cat((phases.sin(), phases.cos()), dim=-1).to(dtype=time.dtype)
        return self.time_mlp(embedding)

    def forward(self, noisy_hand, flow_time, current_hand, arm_context, arm_plan,
                visual_tokens, visual_padding_mask=None):
        c = self.config
        if noisy_hand.ndim != 3 or tuple(noisy_hand.shape[1:]) != (c.horizon, c.hand_dim):
            raise ValueError("noisy_hand must have shape [B,16,16 or 32] for the configured robot")
        batch = noisy_hand.shape[0]
        if batch < 1 or current_hand.shape != (batch, c.hand_dim):
            raise ValueError("current_hand must contain the actual current joint state for every sample")
        if arm_context.shape != (batch, c.horizon, c.arm_context_dim):
            raise ValueError("arm_context must be [B,16,1024], not an anatomical slice of latent channels")
        if arm_plan.shape != (batch, c.horizon, c.arm_dim):
            raise ValueError("arm_plan must match this model's arm count")
        if visual_tokens.ndim != 3 or visual_tokens.shape[0] != batch or visual_tokens.shape[2] != c.visual_dim or visual_tokens.shape[1] < 1:
            raise ValueError("visual_tokens must contain per-sample visual tokens [B,N,2048]")
        if visual_padding_mask is not None:
            if visual_padding_mask.dtype != torch.bool or visual_padding_mask.shape != visual_tokens.shape[:2]:
                raise ValueError("visual_padding_mask must be boolean [B,N], True for padding")
            if visual_padding_mask.all(dim=1).any():
                raise ValueError("Every sample must have at least one unmasked visual token")
        time = flow_time_vector(flow_time, batch, noisy_hand)
        noisy = noisy_hand.reshape(batch, c.horizon, c.num_hands, 16)
        current = current_hand.reshape(batch, 1, c.num_hands, 16).expand(-1, c.horizon, -1, -1)
        tokens = self.hand_input(torch.cat((noisy, current), dim=-1))
        tokens = tokens + self.position_embedding[None, :, None, :] + self.side_embedding[None, None, :, :]
        tokens = tokens + self._time_embedding(time)[:, None, None, :]
        tokens = tokens.reshape(batch, c.horizon * c.num_hands, c.width)
        arm = self.arm_context_projection(arm_context) + self.arm_plan_projection(arm_plan)
        arm = arm + self.position_embedding[None, :, :]
        visual = self.visual_projection(visual_tokens)
        for block in self.blocks:
            tokens = block(tokens, arm, visual, visual_padding_mask)
        return self.output(self.output_norm(tokens)).reshape(batch, c.horizon, c.hand_dim)
