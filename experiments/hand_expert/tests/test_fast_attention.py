"""Exact CPU semantic checks for native MoT projections + causal varlen FA2."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from beingh_hand_expert.fast_attention import (
    CausalDocumentMask, causal_document_plan, causal_flash_attention,
    make_causal_flash_mask,
)

ROOT = Path(__file__).resolve().parents[1]


def dense_mask(lengths):
    ids = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    order = torch.arange(len(ids))
    return (ids[:, None] == ids[None, :]) & (order[:, None] >= order[None, :])


def dense_attention(query, key, value, allowed):
    groups = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(groups, 1), value.repeat_interleave(groups, 1)
    return F.scaled_dot_product_attention(query.transpose(0, 1)[None], key.transpose(0, 1)[None],
                                         value.transpose(0, 1)[None], attn_mask=allowed[None, None],
                                         dropout_p=0.)[0].transpose(0, 1)


def reference_varlen(query, key, value, cu_q, cu_k, max_q, max_k,
                     dropout_p=0., softmax_scale=None, causal=True):
    assert causal and dropout_p == 0. and softmax_scale is None
    assert torch.equal(cu_q, cu_k)
    lengths = (cu_q[1:] - cu_q[:-1]).tolist()
    assert max_q == max_k == max(lengths)
    pieces = []
    for begin, end in zip(cu_q[:-1].tolist(), cu_q[1:].tolist()):
        pieces.append(dense_attention(query[begin:end], key[begin:end], value[begin:end], dense_mask([end-begin])))
    return torch.cat(pieces)


def descriptor(lengths, padding=0):
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return CausalDocumentMask(tuple(lengths), cu, max(lengths), sum(lengths), padding)


def rotary(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def flex_reference(q, k, v, enable_gqa, block_mask):
    assert enable_gqa
    return dense_attention(q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1), block_mask).transpose(0, 1)[None]


def load_native_mot_forward():
    path = ROOT / "vendor/Being-H05/BeingH/model/llm/qwen3_navit.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PackedAttentionMoT")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward_train")
    namespace = dict(torch=torch, List=List, Tuple=Tuple, CausalDocumentMask=CausalDocumentMask,
                     apply_rotary_pos_emb=rotary, flex_attention=flex_reference,
                     pad_sequence=lambda tensor, amount: F.pad(tensor, (0, 0, 0, amount)),
                     causal_flash_attention=lambda q, k, v, mask: causal_flash_attention(q, k, v, mask, _test_kernel=reference_varlen))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["forward_train"]


class TinyMoT(nn.Module):
    forward = load_native_mot_forward()

    def __init__(self):
        super().__init__()
        self.num_heads, self.num_key_value_heads, self.num_key_value_groups = 4, 2, 2
        self.head_dim = 8
        for suffix, width in (("", 32), ("_mot_gen", 16)):
            for name, out in (("q", 32), ("k", 16), ("v", 16)):
                setattr(self, name+"_proj"+suffix, nn.Linear(width, out))
            setattr(self, "o_proj"+suffix, nn.Linear(32, width))
            setattr(self, "q_norm"+suffix, nn.LayerNorm(8))
            setattr(self, "k_norm"+suffix, nn.LayerNorm(8))


class FlashAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)

    def test_descriptor_uses_documents_and_accepts_large_padding(self):
        self.assertEqual(causal_document_plan(12, [5, 7, 1028], [2, 3, 1, 3, 3, 1028], ["causal"]*6), ((5, 7), 1028))
        self.assertEqual(causal_document_plan(12, [5, 7, 0], [5, 7, 0], ["causal"]*3), ((5, 7), 0))

    def test_noncausal_masks_keep_native_fallback(self):
        for mode in ("full", "actionfull", "unknown"):
            self.assertIsNone(causal_document_plan(4, [4], [4], [mode]))
        self.assertIsNone(causal_document_plan(4, [4], [4], ["causal"], "full"))
        self.assertIsNone(make_causal_flash_mask(4, [4], [4], ["causal"], torch.ones(4), backend="auto"))

    def test_incomplete_or_mismatched_documents_fail(self):
        for lengths, splits in (([5, 8], [13]), ([4, 4], [8]), ([5, 7, 0, 3], [15])):
            with self.assertRaises(ValueError):
                causal_document_plan(12, lengths, splits, ["causal"]*len(splits))

    def test_varlen_matches_dense_output_gradient_and_document_isolation(self):
        q = torch.randn(12, 4, 8, dtype=torch.float64, requires_grad=True)
        k = torch.randn(12, 2, 8, dtype=torch.float64, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        actual = causal_flash_attention(q, k, v, descriptor([5, 7]), _test_kernel=reference_varlen)
        expected = dense_attention(q, k, v, dense_mask([5, 7]))
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        weights = torch.randn_like(actual)
        actual_grad = torch.autograd.grad((actual*weights).sum(), (q,k,v), retain_graph=True)
        expected_grad = torch.autograd.grad((expected*weights).sum(), (q,k,v), retain_graph=True)
        for a, e in zip(actual_grad, expected_grad):
            torch.testing.assert_close(a, e, atol=1e-12, rtol=1e-12)
        only_first = torch.autograd.grad(actual[:5].sum(), (q,k,v))
        self.assertTrue(all(grad[5:].count_nonzero() == 0 for grad in only_first))

    def test_actual_native_mot_projection_rope_and_all_gradients_match(self):
        fast, slow = TinyMoT().double(), TinyMoT().double()
        slow.load_state_dict(fast.state_dict())
        und = torch.tensor([0,1,4,5,6,7,10])
        gen = torch.tensor([2,3,8,9,11])
        und_fast = torch.randn(len(und),32,dtype=torch.float64,requires_grad=True)
        gen_fast = torch.randn(len(gen),16,dtype=torch.float64,requires_grad=True)
        und_slow, gen_slow = und_fast.detach().clone().requires_grad_(), gen_fast.detach().clone().requires_grad_()
        phase = torch.randn(12,4,dtype=torch.float64).repeat(1,2)
        # Actual upstream passes modality splits here; mask descriptor must win.
        args = dict(sample_lens=[1,3,1,2,2,3,3], packed_position_embeddings=(phase.cos(),phase.sin()),
                    packed_und_token_indexes=und, packed_gen_token_indexes=gen)
        actual = fast(und_fast,gen_fast,attention_mask=descriptor([5,7],3),**args)
        expected = slow(und_slow,gen_slow,attention_mask=dense_mask([5,7,3]),**args)
        weights = [torch.randn_like(a) for a in actual]
        for a,e in zip(actual,expected):
            torch.testing.assert_close(a,e,atol=1e-12,rtol=1e-12)
        sum((a*w).sum() for a,w in zip(actual,weights)).backward()
        sum((a*w).sum() for a,w in zip(expected,weights)).backward()
        for a,e in ((und_fast,und_slow),(gen_fast,gen_slow),*zip(fast.parameters(),slow.parameters())):
            torch.testing.assert_close(a.grad,e.grad,atol=1e-10,rtol=1e-10)

    def test_using_modality_splits_as_documents_changes_answer(self):
        q = torch.randn(12,4,8)
        k,v = torch.randn(12,2,8), torch.randn(12,2,8)
        correct = causal_flash_attention(q,k,v,descriptor([5,7]),_test_kernel=reference_varlen)
        wrong = causal_flash_attention(q,k,v,descriptor([2,3,3,4]),_test_kernel=reference_varlen)
        self.assertGreater((correct-wrong).abs().max().item(),.1)


if __name__ == "__main__":
    unittest.main()
