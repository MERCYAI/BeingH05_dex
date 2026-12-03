import json
from pathlib import Path
import unittest
import torch

from beingh_hand_expert.geometry import FingertipGeometry

ASSET = Path(__file__).resolve().parents[1] / "assets/allegro_kinematics.json"


class GeometryTests(unittest.TestCase):
    def test_joint_order_matches_controller_asymmetry(self):
        models = json.loads(ASSET.read_text())["models"]
        for key, suffix in [("single_right", ""), ("dual_right", "_right")]:
            self.assertEqual(models[key]["joint_order"], [f'{f}j{i}{suffix}' for f in ['ff','mf','rf','th'] for i in range(4)])
        self.assertEqual(models['dual_left']['joint_order'], [f'{f}j{i}_left' for f in ['rf','mf','ff','th'] for i in range(4)])

    def test_fk_matches_compiled_mujoco_all_three_hands(self):
        models = json.loads(ASSET.read_text())["models"]
        for kind, names in [("single_arm", ["single_right"]), ("dual_arm", ["dual_right", "dual_left"])]:
            geometry = FingertipGeometry(kind)
            for index in range(10):
                q = torch.tensor(sum((models[n]["mujoco_references"][index]["q"] for n in names), []), dtype=torch.float64)
                expected = torch.tensor([models[n]["mujoco_references"][index]["tips"] for n in names], dtype=torch.float64)
                torch.testing.assert_close(geometry(q), expected, rtol=0, atol=2e-12)

    def test_jacobian_matches_mujoco_and_finite_difference(self):
        models = json.loads(ASSET.read_text())["models"]
        for kind, names in [("single_arm", ["single_right"]), ("dual_arm", ["dual_right", "dual_left"])]:
            geometry = FingertipGeometry(kind)
            reference = [models[n]["mujoco_references"][2] for n in names]
            q = torch.tensor(sum((r["q"] for r in reference), []), dtype=torch.float64, requires_grad=True)
            jacobian = torch.autograd.functional.jacobian(geometry, q)
            for h, r in enumerate(reference):
                expected = torch.tensor(r["jacobian"], dtype=torch.float64)
                torch.testing.assert_close(jacobian[h, ..., h*16:(h+1)*16], expected, rtol=0, atol=2e-12)
                if len(names) == 2:
                    torch.testing.assert_close(jacobian[h, ..., (1-h)*16:(2-h)*16], torch.zeros_like(expected), rtol=0, atol=0)
            direction = torch.linspace(-0.5, 0.5, q.numel(), dtype=q.dtype)
            epsilon = 1e-6
            numerical = (geometry(q + epsilon*direction) - geometry(q - epsilon*direction))/(2*epsilon)
            torch.testing.assert_close(jacobian @ direction, numerical, rtol=2e-6, atol=2e-10)

    def test_normalization_is_per_sample_and_zero_range_is_constant(self):
        geometry = FingertipGeometry("single_arm")
        normalized = torch.zeros(2, 3, 16)
        minimum = torch.stack((torch.zeros(16), torch.ones(16)))
        maximum = minimum + 2
        maximum[:, 0] = minimum[:, 0]
        actual = geometry.denormalize(normalized, minimum, maximum)
        torch.testing.assert_close(actual[0, :, 1:], torch.ones(3, 15))
        torch.testing.assert_close(actual[1, :, 1:], torch.full((3, 15), 2.))
        torch.testing.assert_close(actual[:, :, 0], minimum[:, :1].expand(2, 3))

    def test_geometry_loss_has_finite_nonzero_gradient(self):
        geometry = FingertipGeometry("dual_arm")
        predicted = torch.full((2, 16, 32), 0.2, requires_grad=True)
        target = torch.zeros_like(predicted)
        minimum, maximum = torch.full((2,32), -0.2), torch.full((2,32), 1.4)
        loss = geometry.loss(predicted, target, minimum, maximum)
        loss.backward()
        self.assertGreater(loss.item(), 0)
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertGreater(predicted.grad.abs().sum().item(), 0)
        self.assertEqual(geometry.loss(target, target, minimum, maximum).item(), 0)

    def test_bfloat16_module_conversion_does_not_quantize_fk_constants(self):
        geometry = FingertipGeometry("single_arm").bfloat16()
        q = torch.randn(2, 16)
        torch.testing.assert_close(geometry(q), FingertipGeometry("single_arm")(q), rtol=0, atol=0)
        self.assertEqual(geometry(q.bfloat16()).dtype, torch.float32)

    def test_outer_bfloat16_autocast_cannot_quantize_fk_matmuls(self):
        geometry = FingertipGeometry("dual_arm")
        q = torch.randn(2, 16, 32)
        baseline = geometry(q)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = geometry(q)
            loss = geometry.loss(q, torch.zeros_like(q), torch.zeros(2,32), torch.ones(2,32))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(loss.dtype, torch.float32)
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)

    def test_geometry_validates_shape_bounds_and_units(self):
        geometry = FingertipGeometry("single_arm")
        with self.assertRaises(ValueError): geometry(torch.zeros(32))
        with self.assertRaises(ValueError): geometry.denormalize(torch.zeros(1,16,16), None, None)
        with self.assertRaises(ValueError): geometry.denormalize(torch.zeros(1,16,16), torch.ones(1,16), torch.zeros(1,16))


if __name__ == "__main__":
    unittest.main()
