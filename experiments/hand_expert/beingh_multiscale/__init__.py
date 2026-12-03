"""Isolated multiscale feature adapter for the native Being-H0.5 decoder."""

__all__ = ["AdapterConfig", "AdaptedActionDecoder", "MultiscaleFeatureAdapter", "attach_adapter"]


def __getattr__(name):
    # Configuration preparation must not import torch or initialize CUDA.
    if name in __all__:
        from . import adapter
        return getattr(adapter, name)
    raise AttributeError(name)
