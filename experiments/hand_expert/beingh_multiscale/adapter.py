"""Residual temporal feature adaptation for the native Being-H0.5 action head.

Attach only after loading the original model weights and before constructing the
optimizer or applying distributed wrappers. The original decoder remains the
same module object under ``action_decoder.base_decoder``. Both the native
training forward and ``get_action`` therefore use the same adapter.
"""

from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AdapterConfig:
    """Configuration of the selected native H=16, D=1024 experiment.

    The native dimensions are deliberately fixed. A different action horizon or
    decoder width needs a separately reviewed experiment rather than a silent
    reshape. ``bottleneck_dim`` may be reduced for CPU unit tests.
    """

    hidden_dim: int = 1024
    bottleneck_dim: int = 256
    action_horizon: int = 16
    action_dim: int = 200
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        for name in ("hidden_dim", "bottleneck_dim", "action_horizon", "action_dim"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an int, not {type(getattr(self, name)).__name__}")
        for name, expected in (("hidden_dim", 1024), ("action_horizon", 16), ("action_dim", 200)):
            if getattr(self, name) != expected:
                raise ValueError(f"native Being-H0.5 requires {name}={expected}")
        if not 2 <= self.bottleneck_dim < self.hidden_dim:
            raise ValueError("bottleneck_dim must be at least 2 and smaller than hidden_dim")
        if isinstance(self.norm_eps, bool) or not isinstance(self.norm_eps, Real):
            raise TypeError("norm_eps must be a finite positive real number")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError("norm_eps must be a finite positive real number")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "AdapterConfig":
        # Dataclass construction rejects unknown keys instead of ignoring them.
        return cls(**dict(values))


class _Downsample(nn.Module):
    def __init__(self, width: int, norm_eps: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(width, width, kernel_size=3, stride=2, padding=1)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(width, eps=norm_eps)

    def forward(self, features: Tensor) -> Tensor:
        features = self.conv(features.transpose(1, 2)).transpose(1, 2)
        return self.norm(self.activation(features))


class _Upsample(nn.Module):
    def __init__(self, width: int, norm_eps: float) -> None:
        super().__init__()
        self.fuse = nn.Linear(2 * width, width)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(width, eps=norm_eps)

    def forward(self, features: Tensor, skip: Tensor) -> Tensor:
        features = F.interpolate(
            features.transpose(1, 2), size=skip.shape[1], mode="nearest"
        ).transpose(1, 2)
        return self.norm(self.activation(self.fuse(torch.cat((features, skip), dim=-1))))


class MultiscaleFeatureAdapter(nn.Module):
    """Return ``hidden + delta(hidden)`` with temporal sizes 16 -> 8 -> 4 -> 8 -> 16.

    LayerNorm always acts on channels, and Conv1d acts on time. No operation
    mixes independent batch items. The final projection starts at exactly zero,
    so attachment initially preserves the original hidden states and head output.
    """

    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        if not isinstance(config, AdapterConfig):
            raise TypeError("config must be an AdapterConfig")
        self.config = config
        width = config.bottleneck_dim
        self.input_norm = nn.LayerNorm(config.hidden_dim, eps=config.norm_eps)
        self.input_proj = nn.Linear(config.hidden_dim, width)
        self.down1 = _Downsample(width, config.norm_eps)
        self.down2 = _Downsample(width, config.norm_eps)
        self.up1 = _Upsample(width, config.norm_eps)
        self.up2 = _Upsample(width, config.norm_eps)
        self.output_proj = nn.Linear(width, config.hidden_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        if not isinstance(hidden, Tensor):
            raise TypeError("hidden must be a torch.Tensor")
        expected = (self.config.action_horizon, self.config.hidden_dim)
        if hidden.ndim != 3 or tuple(hidden.shape[1:]) != expected or hidden.shape[0] < 1:
            raise ValueError(f"hidden must have shape [B, {expected[0]}, {expected[1]}] with B > 0; got {tuple(hidden.shape)}")
        if not hidden.is_floating_point():
            raise TypeError("hidden must be a floating-point tensor")
        full = self.input_proj(self.input_norm(hidden))
        half = self.down1(full)
        quarter = self.down2(half)
        decoded_half = self.up1(quarter, half)
        decoded_full = self.up2(decoded_half, full)
        return hidden + self.output_proj(decoded_full)


def _validate_base_decoder(base_decoder: nn.Module, config: AdapterConfig) -> Tensor:
    if not isinstance(base_decoder, nn.Module):
        raise TypeError("base_decoder must be an nn.Module")
    if isinstance(base_decoder, AdaptedActionDecoder):
        raise ValueError("action_decoder already has a multiscale adapter; refusing to attach twice")
    linears = [module for module in base_decoder.modules() if isinstance(module, nn.Linear)]
    dimensions = [(module.in_features, module.out_features) for module in linears]
    expected = [(config.hidden_dim, config.hidden_dim), (config.hidden_dim, config.action_dim)]
    if dimensions != expected:
        raise ValueError(f"expected native SimpleMLP Linear dimensions {expected}; got {dimensions}")
    reference = linears[0].weight
    if reference.is_meta:
        raise ValueError("load/materialize the native decoder before attaching the adapter")
    for parameter in base_decoder.parameters():
        if parameter.device != reference.device or parameter.dtype != reference.dtype:
            raise ValueError("native decoder parameters must share one device and dtype before attachment")
    return reference


class AdaptedActionDecoder(nn.Module):
    """Wrap the existing SimpleMLP without copying or reinitializing its weights."""

    def __init__(self, base_decoder: nn.Module, config: AdapterConfig) -> None:
        super().__init__()
        if not isinstance(config, AdapterConfig):
            raise TypeError("config must be an AdapterConfig")
        reference = _validate_base_decoder(base_decoder, config)
        self.base_decoder = base_decoder
        self.adapter = MultiscaleFeatureAdapter(config).to(device=reference.device, dtype=reference.dtype)
        # Preserve the original module and all its child modes as supplied.
        self.training = base_decoder.training
        self.adapter.train(base_decoder.training)

    def forward(self, hidden: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        return self.base_decoder(self.adapter(hidden), *args, **kwargs)


def attach_adapter(model: nn.Module, config: AdapterConfig) -> AdaptedActionDecoder:
    """Install one adapter on an unwrapped native Being-H0.5 model.

    All validation precedes replacing ``model.action_decoder``. Repeated calls
    raise a clear error and leave the already-installed wrapper unchanged.
    Native checkpoints must be loaded before this call; adapted checkpoints must
    be loaded strictly into the already-wrapped architecture.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be an nn.Module")
    if not isinstance(config, AdapterConfig):
        raise TypeError("config must be an AdapterConfig")
    if isinstance(getattr(model, "action_decoder", None), AdaptedActionDecoder):
        raise ValueError("action_decoder already has a multiscale adapter; refusing to attach twice")
    for name, expected in (
        ("action_hidden_size", config.hidden_dim),
        ("action_chunk_length", config.action_horizon),
        ("unified_action_dim", config.action_dim),
    ):
        actual = getattr(model, name, None)
        if type(actual) is not int or actual != expected:
            raise ValueError(f"native model.{name} must be {expected}; got {actual!r}")
    wrapped = AdaptedActionDecoder(getattr(model, "action_decoder", None), config)
    model.action_decoder = wrapped
    return wrapped
