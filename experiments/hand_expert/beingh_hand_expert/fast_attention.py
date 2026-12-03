"""Exact document-causal FA2 path for the isolated native MoT attention.

Only the attention kernel changes. Q/K normalization, RoPE, modality scatter,
output projection and gradient ownership remain in the native source. The mask
descriptor is an explicit forward argument so activation recomputation cannot
depend on an expired context variable or a different batch's metadata.
"""
from dataclasses import dataclass
from functools import lru_cache
import os
import warnings

import torch


@dataclass(frozen=True)
class CausalDocumentMask:
    lengths: tuple
    cu_seqlens: torch.Tensor
    max_seqlen: int
    total_tokens: int
    padded_tokens: int


_STATS = {"kernel_calls": 0, "cuda_kernel_calls": 0, "descriptor_calls": 0,
          "fallback_calls": 0, "last_fallback_reason": None}


def backend_statistics():
    return dict(_STATS)


def causal_document_plan(sequence_length, sample_lens, split_lens, attn_modes,
                         model_attn_mode="causal"):
    """Return real document boundaries or None if the mask is not all-causal.

    ``split_lens`` denotes modality blocks and MUST NOT serve as document
    boundaries. Padding is a separate trailing document and never enters FA2.
    This also permits the larger trailing padding produced by packed training.
    """
    if model_attn_mode != "causal":
        return None
    if not isinstance(attn_modes, (list, tuple)) or not attn_modes or any(mode != "causal" for mode in attn_modes):
        return None
    if torch.is_tensor(sample_lens):
        sample_lens = sample_lens.tolist()
    if torch.is_tensor(split_lens):
        split_lens = split_lens.tolist()
    if type(sequence_length) is not int or sequence_length <= 0:
        raise ValueError("Real packed token count must be a positive integer")
    if (not isinstance(sample_lens, (list, tuple)) or not sample_lens
            or not isinstance(split_lens, (list, tuple))
            or len(split_lens) != len(attn_modes)
            or any(type(length) is not int or length < 0 for length in (*sample_lens, *split_lens))
            or sum(sample_lens) != sum(split_lens)):
        raise ValueError("Packed document/split metadata is inconsistent")
    real, offset = [], 0
    for length in sample_lens:
        if offset == sequence_length:
            break
        if length <= 0 or offset + length > sequence_length:
            raise ValueError("Real tokens must end at a complete document boundary")
        real.append(length)
        offset += length
    if offset != sequence_length or len(sample_lens) > len(real) + 1:
        raise ValueError("Expected real documents followed by at most one padding document")
    return tuple(real), sum(sample_lens) - sequence_length


@lru_cache(maxsize=1)
def _load_kernel():
    try:
        from flash_attn.flash_attn_interface import flash_attn_varlen_func
        return flash_attn_varlen_func, None
    except (ImportError, OSError) as error:
        return None, str(error)


def _fallback(reason):
    _STATS["fallback_calls"] += 1
    _STATS["last_fallback_reason"] = reason
    return None


def make_causal_flash_mask(sequence_length, sample_lens, split_lens, attn_modes,
                           reference, model_attn_mode="causal", backend=None):
    """Produce a descriptor when eligible; otherwise preserve native Flex.

    BEINGH_MOT_ATTENTION=auto (default), flex, or flash2. Explicit flash2
    requires a working CUDA FA2 environment but still preserves the native
    fallback for non-causal masks rather than changing their meaning.
    """
    backend = backend or os.environ.get("BEINGH_MOT_ATTENTION", "auto")
    if backend not in ("auto", "flex", "flash2"):
        raise ValueError("BEINGH_MOT_ATTENTION must be auto, flex or flash2")
    if backend == "flex":
        return _fallback("explicit_flex")
    plan = causal_document_plan(sequence_length, sample_lens, split_lens, attn_modes, model_attn_mode)
    if plan is None:
        return _fallback("mask_not_document_causal")
    if reference.device.type != "cuda" or reference.dtype not in (torch.float16, torch.bfloat16):
        if backend == "flash2":
            raise ValueError("Explicit flash2 requires CUDA FP16/BF16 activations")
        return _fallback("activation_device_or_dtype")
    if torch.cuda.get_device_capability(reference.device)[0] < 8:
        if backend == "flash2":
            raise ValueError("This FA2 path requires an Ampere-or-newer CUDA device")
        return _fallback("cuda_architecture")
    kernel, error = _load_kernel()
    if kernel is None:
        if backend == "flash2":
            raise RuntimeError(f"FlashAttention-2 could not be imported: {error}")
        if _STATS["last_fallback_reason"] != "flash2_unavailable":
            warnings.warn("FlashAttention-2 unavailable; preserving native FlexAttention", RuntimeWarning)
        return _fallback("flash2_unavailable")
    lengths, padding = plan
    cumulative = [0]
    for length in lengths:
        cumulative.append(cumulative[-1] + length)
    _STATS["descriptor_calls"] += 1
    return CausalDocumentMask(lengths, torch.tensor(cumulative, device=reference.device, dtype=torch.int32),
                              max(lengths), sequence_length, padding)


def causal_flash_attention(query, key, value, mask, *, _test_kernel=None):
    """Native [token,heads,head_dim] Q/K/V to identically shaped Q output."""
    if not isinstance(mask, CausalDocumentMask):
        raise TypeError("FA2 requires an explicit document-causal mask descriptor")
    if query.ndim != 3 or key.ndim != 3 or key.shape != value.shape:
        raise ValueError("Packed Q/K/V must have compatible three-dimensional shapes")
    if query.shape[0] != mask.total_tokens or key.shape[0] != mask.total_tokens:
        raise ValueError("Attention token counts disagree with the document descriptor")
    if query.shape[-1] != key.shape[-1] or query.shape[1] % key.shape[1] or query.shape[-1] > 256:
        raise ValueError("Unsupported head geometry for FA2 grouped-query attention")
    if query.device != key.device or query.device != value.device or query.device != mask.cu_seqlens.device:
        raise ValueError("Q/K/V and document metadata must use one device")
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError("Q/K/V dtypes differ")
    if _test_kernel is None:
        if query.device.type != "cuda" or query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Real FA2 kernel requires CUDA FP16/BF16")
        kernel, error = _load_kernel()
        if kernel is None:
            raise RuntimeError(f"FA2 was selected but is unavailable: {error}")
    else:
        kernel = _test_kernel
    # Do not catch CUDA/kernel errors: silently retrying another backend would
    # hide a broken fast path and can reuse an invalid CUDA state.
    output = kernel(query.contiguous(), key.contiguous(), value.contiguous(),
                    mask.cu_seqlens, mask.cu_seqlens, mask.max_seqlen, mask.max_seqlen,
                    dropout_p=0.0, softmax_scale=None, causal=True)
    if _test_kernel is None:
        _STATS["kernel_calls"] += 1
        _STATS["cuda_kernel_calls"] += 1
    return output
