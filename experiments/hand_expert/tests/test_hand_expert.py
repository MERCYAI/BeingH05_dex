"""CPU checks for the independent hand expert; no dataset or model training."""
from dataclasses import replace
import unittest

import torch
from torch import nn

from beingh_hand_expert import HandActionExpert, HandExpertConfig, JointHandBranch


class SyntheticGeometry(nn.Module):
    """Differentiable stand-in; actual kinematics has a separate test suite."""
    def loss(self, prediction, target, minimum, maximum):
        predicted = minimum[:, None] + (prediction + 1) * (maximum - minimum)[:, None] / 2
        wanted = minimum[:, None] + (target + 1) * (maximum - minimum)[:, None] / 2
        return (predicted - wanted).square().mean()


class ZeroGeometry(nn.Module):
    def loss(self, prediction, target, minimum, maximum):
        return prediction.sum() * 0


class HandExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)

    def config(self, kind="single_arm", **kwargs):
        return HandExpertConfig(kind, width=32, layers=2, heads=4, **kwargs)

    def branch(self, kind="single_arm", geometry=None, **kwargs):
        return JointHandBranch(self.config(kind, **kwargs), geometry if geometry is not None else SyntheticGeometry())

    def inputs(self, batch=2):
        return [torch.randn(batch, 16, 1024), torch.randn(batch, 16, 200),
                torch.randn(batch, 16, 200), torch.full((batch,), 0.4),
                torch.randn(batch, 200), torch.randn(batch, 5, 2048)]

    def valid_mask(self, model, batch):
        return model.expected_action_valid[None, None].expand(batch, 16, 200).float().clone()

    def bounds(self, model, batch):
        return torch.full((batch, model.config.hand_dim), -1.0), torch.ones(batch, model.config.hand_dim)

    def test_default_config_and_reject_mixed_robot_shape(self):
        c = HandExpertConfig("dual_arm")
        self.assertEqual((c.width, c.layers, c.heads, c.horizon, c.hand_dim), (512, 4, 8, 16, 32))
        self.assertEqual(HandExpertConfig.from_dict(c.to_dict()), c)
        for kwargs in ({"robot_type": "mixed"}, {"robot_type": "single_arm", "width": 31},
                       {"robot_type": "single_arm", "arm_gradient_scale": 0.0},
                       {"robot_type": "single_arm", "geometry_weight": -1},
                       {"robot_type": "single_arm", "horizon": 8}):
            with self.assertRaises(ValueError):
                HandExpertConfig(**kwargs)

    def test_native_hand_inputs_are_zeroed_without_changing_observed_state(self):
        branch = self.branch("dual_arm")
        x = torch.randn(2, 16, 200)
        before = x.clone()
        encoded = branch.encode_arm_input(x)
        self.assertEqual(torch.count_nonzero(encoded[..., branch.hand_indices]).item(), 0)
        torch.testing.assert_close(encoded[..., branch.arm_indices], x[..., branch.arm_indices], rtol=0, atol=0)
        untouched = torch.ones(200, dtype=torch.bool)
        untouched[branch.hand_indices] = False
        torch.testing.assert_close(encoded[..., untouched], x[..., untouched], rtol=0, atol=0)
        torch.testing.assert_close(x, before, rtol=0, atol=0)
        altered = x.clone()
        altered[..., branch.hand_indices] += 1000
        torch.testing.assert_close(branch.encode_arm_input(altered), encoded, rtol=0, atol=0)

    def test_composition_ignores_original_hand_outputs_and_preserves_arm(self):
        branch = self.branch("dual_arm")
        inputs = self.inputs()
        state_before = inputs[4].clone()
        prediction = branch.decode(*inputs)
        self.assertEqual(prediction.shape, (2, 16, 200))
        torch.testing.assert_close(prediction[..., branch.arm_indices], inputs[1][..., branch.arm_indices], rtol=0, atol=0)
        self.assertGreater(prediction[..., branch.hand_indices].abs().sum().item(), 0)
        self.assertEqual(torch.count_nonzero(prediction[..., ~branch.expected_action_valid]).item(), 0)
        inputs[1][..., branch.hand_indices] += 10000
        torch.testing.assert_close(branch.decode(*inputs), prediction, rtol=0, atol=0)
        torch.testing.assert_close(inputs[4], state_before, rtol=0, atol=0)

    def test_hand_conditioning_and_dual_hand_exchange(self):
        branch = self.branch("dual_arm")
        inputs = self.inputs(batch=1)
        initial = branch(*inputs)
        for selected in (0, 4, 5):
            changed = [x.clone() for x in inputs]
            changed[selected] += torch.randn_like(changed[selected]) * 2
            delta = (branch(*changed)[..., branch.hand_indices] - initial[..., branch.hand_indices]).abs().max().item()
            self.assertGreater(delta, 1e-6)
        changed = [x.clone() for x in inputs]
        changed[2][..., branch.hand_indices[:16]] += 3
        # The right hand's state affects the left through shared sample attention.
        left_delta = (branch(*changed)[..., branch.hand_indices[16:]] - initial[..., branch.hand_indices[16:]]).abs().max().item()
        self.assertGreater(left_delta, 1e-6)

    def test_batch_items_and_visual_padding_are_isolated(self):
        branch = self.branch()
        inputs = self.inputs()
        mask = torch.zeros(2, 5, dtype=torch.bool)
        mask[:, -2:] = True
        initial = branch(*inputs, visual_padding_mask=mask)
        altered = [x.clone() for x in inputs]
        for x in altered:
            x[1] += 5
        altered[5][0, -2:] += 1000
        result = branch(*altered, visual_padding_mask=mask)
        torch.testing.assert_close(result[0], initial[0], rtol=0, atol=2e-7)
        bad_mask = mask.clone()
        bad_mask[0] = True
        with self.assertRaises(ValueError):
            branch(*inputs, visual_padding_mask=bad_mask)

    def test_hand_gradients_reach_expert_and_arm_with_controlled_scale(self):
        base = self.branch(arm_gradient_scale=1.0)
        scaled = self.branch(arm_gradient_scale=0.1)
        scaled.load_state_dict(base.state_dict(), strict=True)
        original = self.inputs()
        gradients = []
        for branch in (base, scaled):
            inputs = [x.detach().clone() for x in original]
            inputs[0].requires_grad_()
            inputs[1].requires_grad_()
            prediction = branch(*inputs)
            prediction[..., branch.hand_indices].square().mean().backward()
            self.assertGreater(branch.expert.hand_input.weight.grad.abs().sum().item(), 0)
            self.assertGreater(branch.expert.blocks[0].arm_attention.in_proj_weight.grad.abs().sum().item(), 0)
            self.assertGreater(branch.expert.blocks[0].visual_attention.in_proj_weight.grad.abs().sum().item(), 0)
            self.assertGreater(inputs[0].grad.abs().sum().item(), 0)
            gradients.append((inputs[0].grad.clone(), inputs[1].grad.clone()))
        torch.testing.assert_close(gradients[1][0], gradients[0][0] * 0.1, rtol=1e-5, atol=1e-10)
        torch.testing.assert_close(gradients[1][1], gradients[0][1] * 0.1, rtol=1e-5, atol=1e-10)

    def test_group_losses_have_equal_weight_despite_dimension_counts(self):
        branch = self.branch("dual_arm", geometry=ZeroGeometry())
        velocity = torch.zeros(2, 16, 200, requires_grad=True)
        target = torch.full_like(velocity, 10000)
        target[..., branch.position_indices] = 1
        target[..., branch.rotation_indices] = 2
        target[..., branch.hand_indices] = 3
        losses = branch.loss(velocity, torch.zeros_like(velocity), target, torch.zeros_like(velocity),
                             torch.ones(2), self.valid_mask(branch, 2), *self.bounds(branch, 2))
        self.assertAlmostEqual(losses["action_loss"].item(), 14.0)
        self.assertEqual(losses["arm_position_fm"].item(), 1)
        self.assertEqual(losses["arm_rotation_fm"].item(), 4)
        self.assertEqual(losses["hand_fm"].item(), 9)
        self.assertFalse(losses["hand_fm"].requires_grad)
        losses["action_loss"].backward()
        self.assertEqual(torch.count_nonzero(velocity.grad[..., ~branch.expected_action_valid]).item(), 0)

    def test_geometric_loss_uses_clean_action_estimate_and_has_gradient(self):
        branch = self.branch()
        prediction = torch.zeros(1, 16, 200, requires_grad=True)
        noisy = torch.zeros_like(prediction)
        noisy[..., branch.hand_indices] = 0.3
        losses = branch.loss(prediction, noisy, torch.zeros_like(prediction), torch.zeros_like(prediction),
                             torch.tensor([0.25]), self.valid_mask(branch, 1), *self.bounds(branch, 1))
        self.assertAlmostEqual(losses["fingertip_geometry"].item(), 0.09, places=5)
        losses["action_loss"].backward()
        self.assertGreater(prediction.grad[..., branch.hand_indices].abs().sum().item(), 0)
        self.assertEqual(torch.count_nonzero(prediction.grad[..., branch.arm_indices]).item(), 0)

    def test_mask_and_missing_normalization_rejected(self):
        branch = self.branch()
        x = torch.zeros(1, 16, 200)
        mask = self.valid_mask(branch, 1)
        mask[..., 9] = 1  # A second arm must not enter a single-arm run.
        with self.assertRaises(ValueError):
            branch.loss(x, x, x, x, torch.ones(1), mask, *self.bounds(branch, 1))
        with self.assertRaises(ValueError):
            branch.loss(x, x, x, x, torch.ones(1), self.valid_mask(branch, 1), None, None)
        with self.assertRaises(ValueError):
            branch.decode(*self.inputs(), visual_padding_mask=torch.zeros(1, 5, dtype=torch.bool))

    def test_strict_checkpoint_roundtrip_preserves_predictions(self):
        original = self.branch("dual_arm")
        restored = self.branch("dual_arm")
        restored.load_state_dict(original.state_dict(), strict=True)
        inputs = self.inputs()
        torch.testing.assert_close(original(*inputs), restored(*inputs), rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            self.branch("single_arm").load_state_dict(original.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
