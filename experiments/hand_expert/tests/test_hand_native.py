"""Execute the patched native methods on CPU with small stand-in backbone layers.

We compile the actual vendored forward/get_action bodies, not copies of their
logic. This checks the data path without importing Transformers, allocating the
full Being-H model, compiling attention kernels or touching CUDA.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple, Union
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from beingh_hand_expert.expert import HandExpertConfig
from beingh_hand_expert.joint import JointHandBranch
from beingh_hand_expert.native import pack_visual_context


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/Being-H05/BeingH/model/beingvla.py"


def native_methods(source=SOURCE):
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BeingH")
    selected = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in ("forward", "get_action")]
    namespace = {"torch": torch, "F": F, "List": List, "Optional": Optional,
                 "Tuple": Tuple, "Union": Union,
                 "create_block_mask": lambda *args, **kwargs: None,
                 "create_sparse_mask": lambda *args, **kwargs: None}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["forward"], namespace["get_action"]


class Geometry(nn.Module):
    def loss(self, prediction, target, minimum, maximum):
        return (prediction - target).square().mean()


class ActionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(200, 1024)
        self.seen = []

    def forward(self, values, time):
        self.seen.append(values.detach().clone())
        return self.linear(values)


class Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(4, 2048)
        self.gain_mot_gen = nn.Parameter(torch.ones(()))

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward_train(self, packed_sequence_und, packed_sequence_gen, **kwargs):
        return packed_sequence_und, self.gain_mot_gen * packed_sequence_gen


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.LayerNorm(1024)
        self.base_decoder = nn.Linear(1024, 200)

    def forward(self, hidden):
        return self.base_decoder(self.adapter(hidden))


class TinyNative(nn.Module):
    forward, get_action = native_methods()

    def __init__(self, robot_type="single_arm", with_hand=True):
        super().__init__()
        self.config = SimpleNamespace(
            llm_config=SimpleNamespace(hidden_size=2048, num_attention_heads=1),
            use_training_time_rtc=False, use_inference_prefix_overwrite=False,
            simulated_delay=None, use_mpg=False, mpg_lambda=0., attn_mode="causal")
        self.use_expert = self.use_flow_matching = self.mask_invalid_action_dims = True
        self.hidden_size, self.action_hidden_size = 2048, 1024
        self.action_chunk_length, self.unified_action_dim, self.num_inference_timesteps = 16, 200, 4
        self.num_timestep_buckets = 1000
        self.use_mpg, self.mpg = False, None
        self.language_model = Language()
        self.proprio_encoder_robot = nn.Linear(200, 1024)
        self.action_encoder = ActionEncoder()
        self.action_decoder = Decoder()
        if with_hand:
            self.hand_branch = JointHandBranch(HandExpertConfig(robot_type, width=16, layers=1, heads=4), Geometry())

    def extract_feature(self, values):
        # Native ViT+connector emit the model parameter/autocast dtype.
        return values.to(dtype=self.language_model.model.embed_tokens.weight.dtype)

    def sample_time(self, batch, device, dtype):
        return torch.full((batch,), .25, device=device, dtype=dtype)


def batch(model, count=1, training=True):
    # Distinct document lengths/view counts exercise action and vision alignment.
    lengths, text, visual, state, action = [], [], [], [], []
    cursor = 0
    for index in range(count):
        views = index + 2
        lengths.append(18 + views)
        text.append(cursor)
        visual.extend(range(cursor + 1, cursor + 1 + views))
        state.append(cursor + 1 + views)
        action.extend(range(cursor + 2 + views, cursor + 18 + views))
        cursor += 18 + views
    values = dict(sequence_length=cursor, packed_text_ids=torch.zeros(count, dtype=torch.long),
                  packed_text_indexes=torch.tensor(text), sample_lens=lengths,
                  packed_position_ids=torch.arange(cursor), split_lens=lengths, attn_modes=["causal"] * count,
                  packed_vit_tokens=torch.randn(len(visual), 2048), packed_vit_token_indexes=torch.tensor(visual),
                  packed_state_indexes=torch.tensor(state), packed_action_indexes=torch.tensor(action),
                  padded_state=torch.randn(count, 200))
    valid = model.hand_branch.expected_action_valid.float().expand(count, 16, 200).clone()
    if training:
        values.update(padded_action=torch.randn(count * 16, 200) * valid.reshape(-1, 200),
                      padded_action_mask=valid.reshape(-1, 200),
                      hand_action_min=-torch.ones(count, model.hand_branch.config.hand_dim),
                      hand_action_max=torch.ones(count, model.hand_branch.config.hand_dim))
    else:
        values["action_valid_mask"] = valid
    return values


class NativeBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(19)

    def test_visual_packing_isolates_documents_and_preserves_gradient(self):
        values = torch.arange(12.).reshape(6, 2).requires_grad_()
        # Document1 is text-only; action states are in documents0 and2.
        packed, mask = pack_visual_context(values, torch.tensor([1, 2, 11, 21, 22, 23]),
                                           torch.tensor([3, 24]), [10, 10, 10, 0])
        self.assertEqual(tuple(packed.shape), (2, 3, 2))
        self.assertTrue(torch.equal(packed[0, :2], values[:2]))
        self.assertTrue(torch.equal(packed[1], values[3:]))
        self.assertEqual(mask.tolist(), [[False, False, True], [False, False, False]])
        packed[0].sum().backward()
        self.assertEqual(values.grad[2:].count_nonzero().item(), 0)

    def test_visual_packing_rejects_wrong_chunk_order_and_missing_images(self):
        with self.assertRaisesRegex(ValueError, "document order"):
            pack_visual_context(torch.ones(2, 8), [1, 21], [3, 23], [20, 20],
                                list(range(24, 40)) + list(range(4, 20)))
        with self.assertRaisesRegex(ValueError, "own visual"):
            pack_visual_context(torch.ones(1, 8), [1], [3, 23], [20, 20])

    def test_native_training_runs_joint_loss_and_both_gradient_paths(self):
        for robot_type in ("single_arm", "dual_arm"):
            model = TinyNative(robot_type)
            inputs = batch(model, count=2)
            original_state = inputs["padded_state"].clone()
            losses = model(**inputs)
            self.assertEqual(set(losses), {"action_loss", "und_loss", "arm_position_fm", "arm_rotation_fm", "hand_fm", "fingertip_geometry"})
            self.assertTrue(torch.isfinite(losses["action_loss"]))
            losses["action_loss"].backward()
            self.assertGreater(model.language_model.gain_mot_gen.grad.abs().item(), 0.)
            self.assertGreater(sum(p.grad.abs().sum().item() for p in model.hand_branch.expert.parameters() if p.grad is not None), 0.)
            hand = model.hand_branch.hand_indices
            self.assertEqual(model.action_encoder.seen[0].index_select(-1, hand).count_nonzero().item(), 0)
            self.assertTrue(torch.equal(inputs["padded_state"], original_state))

    def test_training_hand_targets_do_not_enter_native_arm_encoder(self):
        model = TinyNative()
        inputs = batch(model)
        torch.manual_seed(80)
        model(**inputs)
        first = model.action_encoder.seen[-1]
        inputs["padded_action"][:, model.hand_branch.hand_indices] += 17
        torch.manual_seed(80)
        model(**inputs)
        self.assertTrue(torch.equal(first, model.action_encoder.seen[-1]))

    def test_euler_calls_hand_expert_four_times_and_keeps_hand_output(self):
        for robot_type in ("single_arm", "dual_arm"):
            model = TinyNative(robot_type)
            calls = []
            hook = model.hand_branch.register_forward_hook(lambda module, inputs, output: calls.append((inputs[3].clone(), output.clone())))
            result = model.get_action(**batch(model, training=False))["action_pred"]
            hook.remove()
            self.assertEqual([time.item() for time, _ in calls], [0., .25, .5, .75])
            self.assertTrue(torch.isfinite(result).all())
            self.assertGreater(result[:, model.hand_branch.hand_indices].abs().sum().item(), 0.)
            self.assertEqual(result[:, ~model.hand_branch.expected_action_valid].count_nonzero().item(), 0)
            self.assertEqual(len(model.action_encoder.seen), 4)
            for encoded in model.action_encoder.seen:
                self.assertEqual(encoded[:, :, model.hand_branch.hand_indices].count_nonzero().item(), 0)

    def test_original_hand_head_rows_cannot_change_generated_hand_actions(self):
        model = TinyNative()
        inputs = batch(model, training=False)
        torch.manual_seed(33)
        first = model.get_action(**inputs)["action_pred"]
        with torch.no_grad():
            model.action_decoder.base_decoder.bias[model.hand_branch.hand_indices] += 1e5
        torch.manual_seed(33)
        second = model.get_action(**inputs)["action_pred"]
        self.assertTrue(torch.equal(first, second))

    def test_bf16_native_inference_accepts_float32_observed_state(self):
        model = TinyNative().to(dtype=torch.bfloat16)
        inputs = batch(model, training=False)
        state = inputs["padded_state"].clone()
        result = model.get_action(**inputs)["action_pred"]
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.equal(inputs["padded_state"], state))

    def test_native_hand_mode_fails_closed_on_rtc_and_missing_metadata(self):
        model = TinyNative()
        inputs = batch(model)
        inputs.pop("hand_action_min")
        with self.assertRaisesRegex(ValueError, "normalization bounds"):
            model(**inputs)
        inputs = batch(model, training=False)
        inputs.pop("action_valid_mask")
        with self.assertRaisesRegex(ValueError, "Explicit"):
            model.get_action(**inputs)
        model.config.use_training_time_rtc = True
        with self.assertRaisesRegex(ValueError, "RTC"):
            model.get_action(**batch(model, training=False))

    def test_native_path_without_hand_branch_matches_unpatched_control(self):
        # The release bundles the independent native-slot baseline source.
        control = ROOT.parents[1] / "baseline/vendor/Being-H05/BeingH/model/beingvla.py"
        control_forward, control_get_action = native_methods(control)
        model = TinyNative()
        training_inputs = batch(model, count=2)
        inference_inputs = batch(model, training=False)
        del model.hand_branch
        torch.manual_seed(91)
        actual = model(**training_inputs)
        torch.manual_seed(91)
        expected = control_forward(model, **training_inputs)
        self.assertTrue(torch.equal(actual["action_loss"], expected["action_loss"]))
        torch.manual_seed(72)
        actual_action = model.get_action(**inference_inputs)["action_pred"]
        torch.manual_seed(72)
        expected_action = control_get_action(model, **inference_inputs)["action_pred"]
        self.assertTrue(torch.equal(actual_action, expected_action))

    def test_fsdp_config_preserves_root_inputs_and_bf16_forward_keeps_bounds(self):
        tree = ast.parse((ROOT / "vendor/Being-H05/BeingH/train/fsdp_utils.py").read_text(encoding="utf-8"))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "MixedPrecision"]
        self.assertEqual(len(calls), 1)
        arguments = {keyword.arg: keyword.value for keyword in calls[0].keywords}
        self.assertIs(ast.literal_eval(arguments["cast_root_forward_inputs"]), False)
        self.assertEqual(ast.unparse(arguments["param_dtype"]), "torch.bfloat16")

        # Simulate FSDP's BF16 parameter views with the actual training body's
        # outer autocast. Bounds deliberately contain values BF16 cannot retain.
        model = TinyNative().to(dtype=torch.bfloat16)
        inputs = batch(model, count=2)
        minimum = torch.arange(32, dtype=torch.float32).reshape(2, 16) / 10007. + .1234567
        maximum = minimum + .8765432
        self.assertFalse(torch.equal(minimum, minimum.bfloat16().float()))
        inputs.update(hand_action_min=minimum, hand_action_max=maximum)
        with patch.object(model.hand_branch.geometry, "loss", wraps=model.hand_branch.geometry.loss) as geometry_loss:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                result = model(**inputs)
            result["action_loss"].backward()
            received_minimum, received_maximum = geometry_loss.call_args.args[2:]
            self.assertEqual(received_minimum.dtype, torch.float32)
            self.assertTrue(torch.equal(received_minimum, minimum))
            self.assertTrue(torch.equal(received_maximum, maximum))
            self.assertTrue(torch.isfinite(result["action_loss"]))


if __name__ == "__main__":
    unittest.main()
