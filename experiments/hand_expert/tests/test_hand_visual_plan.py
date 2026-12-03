"""CPU checks for prevalidated visual packing and its actual collate path."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from beingh_hand_expert.native import build_visual_context_plan, pack_visual_context


ROOT = Path(__file__).resolve().parents[1]


def custom_batch_class():
    path = ROOT / "vendor/Being-H05/BeingH/dataset/base_dataset.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "SimpleCustomBatch")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["SimpleCustomBatch"]


def metadata():
    # Mixed view counts, a text-only document, a zero-length document, trailing
    # padding, and action samples intentionally ordered differently from docs.
    visual = torch.tensor([42, 1, 43, 22, 2, 41])
    state = torch.tensor([44, 3])
    actions = torch.tensor(list(range(45, 61)) + list(range(4, 20)))
    return visual, state, [20, 0, 20, 21, 7], actions


class VisualPlanTests(unittest.TestCase):
    def test_plan_matches_strict_values_and_gradients_with_unequal_views(self):
        args = metadata()
        plan = build_visual_context_plan(*args)
        self.assertEqual(plan["padding"].tolist(), [[False, False, False], [False, False, True]])
        for dtype in (torch.float32, torch.bfloat16):
            values = torch.arange(30, dtype=dtype).reshape(6, 5).requires_grad_()
            planned_values = values.detach().clone().requires_grad_()
            expected, expected_mask = pack_visual_context(values, *args)
            actual, actual_mask = pack_visual_context(planned_values, *args, precomputed_plan=plan)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(actual_mask, expected_mask))
            self.assertEqual(actual[1, 2].count_nonzero().item(), 0)
            weights = torch.arange(actual.numel(), dtype=dtype).reshape_as(actual)
            (expected * weights).sum().backward()
            (actual * weights).sum().backward()
            self.assertTrue(torch.equal(values.grad, planned_values.grad))
            self.assertEqual(planned_values.grad[3].count_nonzero().item(), 0)

    def test_plan_forward_does_not_repeat_metadata_value_operations(self):
        args = metadata()
        plan = build_visual_context_plan(*args)
        with patch("torch.bucketize", side_effect=AssertionError("metadata regrouped")), \
             patch("torch.equal", side_effect=AssertionError("metadata compared")):
            result, padding = pack_visual_context(torch.ones(6, 5), *args, precomputed_plan=plan)
        self.assertEqual(tuple(result.shape), (2, 3, 5))
        self.assertEqual(tuple(padding.shape), (2, 3))

    def test_builder_rejects_invalid_metadata_before_device_transfer(self):
        visual, state, lengths, actions = metadata()
        invalid = [
            (visual, state, [-1, 69], actions),
            (torch.tensor([1, 1]), state, lengths, actions),
            (visual, torch.tensor([3, 4]), lengths, actions),
            (torch.tensor([1]), state, lengths, actions),
            (visual, state, lengths, actions.flip(0)),
            (visual, state, lengths, actions[:-1]),
            (visual, state, lengths, actions + 100),
        ]
        for args in invalid:
            with self.subTest(args=args), self.assertRaises(ValueError):
                build_visual_context_plan(*args)

    def test_plan_shape_dtype_and_batch_mismatch_fail(self):
        args = metadata()
        plan = build_visual_context_plan(*args)
        variants = [dict(plan, gather_rows=plan["gather_rows"].float()),
                    dict(plan, padding=plan["padding"].long()),
                    dict(plan, padding=plan["padding"][:, :1]),
                    dict(plan, visual_count=7), dict(plan, horizon=8)]
        for invalid in variants:
            with self.subTest(keys=invalid.keys()), self.assertRaises(ValueError):
                pack_visual_context(torch.ones(6, 5), *args, precomputed_plan=invalid)

    def test_real_custom_batch_builds_transfers_and_returns_plan(self):
        visual, state, lengths, actions = metadata()
        data = dict(sequence_length=sum(lengths), num_und_samples=1, num_gen_samples=2,
                    sample_lens=lengths, packed_text_ids=torch.zeros(1, dtype=torch.long),
                    packed_text_indexes=torch.zeros(1, dtype=torch.long),
                    packed_position_ids=torch.arange(sum(lengths)), split_lens=lengths,
                    attn_modes=["causal"] * len(lengths), packed_vit_tokens=torch.ones(6, 5),
                    packed_vit_token_indexes=visual, vit_token_seqlens=torch.tensor([2, 1, 3]),
                    padded_action=torch.zeros(32, 200), packed_action_indexes=actions,
                    padded_state=torch.zeros(2, 200), packed_state_indexes=state,
                    hand_action_min=torch.zeros(2, 16), hand_action_max=torch.ones(2, 16))
        batch = custom_batch_class()([data])
        plan = batch.hand_visual_plan
        pinned = []
        def fake_pin(tensor):
            pinned.append(id(tensor))
            return tensor
        # No CUDA device or pinned-memory allocator is required for this test.
        with patch.object(torch.Tensor, "pin_memory", fake_pin):
            batch.pin_memory()
        self.assertIn(id(plan["gather_rows"]), pinned)
        self.assertIn(id(plan["padding"]), pinned)
        result = batch.cuda("cpu").to_dict()["hand_visual_plan"]
        self.assertTrue(torch.equal(result["gather_rows"], plan["gather_rows"]))
        self.assertTrue(torch.equal(result["padding"], plan["padding"]))
        self.assertEqual(result["visual_count"], 6)


if __name__ == "__main__":
    unittest.main()
