"""Opt-in GPU FA2 correctness against explicit FP32 dense attention.

FlexAttention is retained as a reported secondary comparison, not the oracle: an
original short padded GQA probe exhibited an unlocalized Flex dK discrepancy.

Default execution prints the plan and allocates no model/GPU tensors.
Run explicitly: python tests/check_flash_attention_gpu.py --run --device cuda:0
This is a small synthetic kernel probe, not training or a speed claim.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({"status": "not_run", "gpu_allocated": False,
                          "cases": "unequal documents, GQA, padding; Q/K/V gradients", "requires": "--run"}))
        return
    import torch
    from torch.nn import functional as F
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    from beingh_hand_expert.fast_attention import make_causal_flash_mask, causal_flash_attention, backend_statistics
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU parity requires an explicitly available CUDA device")
    compiled_flex = torch.compile(flex_attention)
    import math
    import importlib.metadata
    torch.backends.cuda.matmul.allow_tf32 = False
    reports, flex_failures = [], []
    cases = [(17, [127, 263]), (17, [16]), (17, [213]), (17, [213, 217]),
             (37, [213]), (37, [213, 217]), (17, [384, 392, 213]), (37, [16])]
    for seed, lengths in cases:
        total = sum(lengths)
        padded = ((total + 127) // 128) * 128
        padding = padded - total
        sample_lens = [*lengths, padding]
        torch.manual_seed(seed)
        q = torch.randn(total, 16, 128, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(total, 8, 128, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(total, 8, 128, device=device, dtype=dtype, requires_grad=True)
        q2, k2, v2 = [x.detach().clone().requires_grad_() for x in (q, k, v)]
        mask = make_causal_flash_mask(total, sample_lens, sample_lens,
                                      ["causal"] * len(sample_lens), q, backend="flash2")
        ids = torch.repeat_interleave(torch.arange(len(sample_lens), device=device),
                                      torch.tensor(sample_lens, device=device))

        def mask_mod(b, h, query_index, key_index):
            return (ids[query_index] == ids[key_index]) & (query_index >= key_index)

        block = create_block_mask(mask_mod, B=1, H=16, Q_LEN=padded, KV_LEN=padded,
                                  device=str(device), BLOCK_SIZE=128, _compile=True)
        actual = causal_flash_attention(q, k, v, mask)
        prepared = [F.pad(x.transpose(0, 1), (0, 0, 0, padding))[None] for x in (q2, k2, v2)]
        flex_output = compiled_flex(*prepared, block_mask=block, enable_gqa=True)[0, :, :total].transpose(0, 1)
        upstream = torch.randn_like(actual)
        actual_grads = torch.autograd.grad((actual.float() * upstream.float()).sum(), (q, k, v))
        flex_grads = torch.autograd.grad((flex_output.float() * upstream.float()).sum(), (q2, k2, v2))
        torch.cuda.synchronize(device)

        # Build an independent reference only after both optimized backwards.
        # Quantized BF16 inputs are converted to FP32, TF32 is disabled, and
        # explicit matmul/softmax replaces both Flash and SDPA/Flex kernels.
        dense_inputs = [x.detach().float().requires_grad_() for x in (q, k, v)]
        dq, dk, dv = dense_inputs
        real_ids = ids[:total]
        position = torch.arange(total, device=device)
        allowed = (real_ids[:, None] == real_ids[None, :]) & (position[:, None] >= position[None, :])
        q_heads = dq.transpose(0, 1)
        k_heads = dk.repeat_interleave(2, 1).transpose(0, 1)
        v_heads = dv.repeat_interleave(2, 1).transpose(0, 1)
        logits = (q_heads @ k_heads.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        expected = (logits.masked_fill(~allowed[None], float("-inf")).softmax(-1) @ v_heads).transpose(0, 1)
        dense_grads = torch.autograd.grad((expected * upstream.float()).sum(), dense_inputs)
        torch.cuda.synchronize(device)
        case = {"lengths": lengths, "padding": padding, "seed": seed, "dtype": args.dtype,
                "fa2_vs_fp32_dense": {}, "flex_vs_fp32_dense": {}, "flex_comparison_passed": True}
        for name, a, b, reference in zip(("output", "query_grad", "key_grad", "value_grad"),
                                        (actual, *actual_grads), (flex_output, *flex_grads),
                                        (expected, *dense_grads)):
            for label, candidate in (("fa2_vs_fp32_dense", a), ("flex_vs_fp32_dense", b)):
                difference = candidate.float() - reference
                relative_rms = (difference.square().mean().sqrt() / reference.square().mean().sqrt().clamp_min(1e-8)).item()
                maximum = difference.abs().max().item()
                case[label][name] = {"max_abs_error": maximum, "relative_rms_error": relative_rms}
                max_relative = .01 if name == "output" else .03
                max_absolute = .05 if name == "output" else .15
                failed = not bool(torch.isfinite(candidate).all()) or relative_rms > max_relative or maximum > max_absolute
                if failed and label == "fa2_vs_fp32_dense":
                    raise AssertionError("FA2 failed the independent FP32 oracle: " + json.dumps(case))
                if failed:
                    case["flex_comparison_passed"] = False
        if not case["flex_comparison_passed"]:
            flex_failures.append({"lengths": lengths, "seed": seed})
        reports.append(case)
    print(json.dumps({"status": "fa2_fp32_dense_forward_backward_passed", "cases": reports,
                      "correctness_oracle": "FP32 explicit matmul + masked softmax; TF32 disabled",
                      "flex_failures": flex_failures,
                      "flex_risk": "Original short padded GQA probe failed twice; root cause remains unlocalized. Original logs retained.",
                      "torch_version": torch.__version__, "flash_attn_version": importlib.metadata.version("flash-attn"),
                      "backend_statistics": backend_statistics(), "training_started": False}, indent=2))


if __name__ == "__main__":
    main()
