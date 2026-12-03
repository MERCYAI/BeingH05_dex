"""CPU-only synthetic verification; no dataset, pretrained model, or GPU needed."""

import io
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from beingh_multiscale import AdapterConfig, AdaptedActionDecoder, MultiscaleFeatureAdapter, attach_adapter


class NativeHead(nn.Module):
    """Matches the native SimpleMLP's two Linear dimensions for isolated tests."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 200))

    def forward(self, hidden):
        return self.net(hidden)


class NativeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.action_hidden_size = 1024
        self.action_chunk_length = 16
        self.unified_action_dim = 200
        self.action_decoder = NativeHead()
        self.config = SimpleNamespace(action_chunk_length=16)

    def forward(self, hidden):
        return self.action_decoder(hidden)

    def get_action(self, hidden):
        return self.action_decoder(hidden)


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(42)
        self.config = AdapterConfig(bottleneck_dim=16)

    def test_default_architecture_and_exact_initial_identity(self):
        model = NativeModel().eval()
        base = model.action_decoder
        original_state = {name: value.clone() for name, value in base.state_dict().items()}
        hidden = torch.randn(2, 16, 1024)
        with torch.no_grad():
            expected = model(hidden)
        wrapped = attach_adapter(model, AdapterConfig())
        self.assertIs(wrapped.base_decoder, base)
        self.assertFalse(wrapped.training)
        self.assertFalse(wrapped.adapter.training)
        self.assertEqual(wrapped.adapter.input_proj.out_features, 256)
        sizes = []
        handles = [
            block.register_forward_hook(lambda module, args, output: sizes.append(output.shape[1]))
            for block in (wrapped.adapter.down1, wrapped.adapter.down2, wrapped.adapter.up1, wrapped.adapter.up2)
        ]
        with torch.no_grad():
            adapted_hidden = wrapped.adapter(hidden)
        for handle in handles:
            handle.remove()
        self.assertEqual(sizes, [8, 4, 8, 16])
        self.assertTrue(torch.equal(adapted_hidden, hidden))
        with torch.no_grad():
            self.assertTrue(torch.equal(model(hidden), expected))
            self.assertTrue(torch.equal(model.get_action(hidden), expected))
        self.assertEqual(torch.count_nonzero(wrapped.adapter.output_proj.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(wrapped.adapter.output_proj.bias).item(), 0)
        for name, value in base.state_dict().items():
            self.assertTrue(torch.equal(value, original_state[name]), name)

    def test_zero_initialization_learns_and_preserves_head_and_hidden_gradients(self):
        model = NativeModel()
        wrapped = attach_adapter(model, self.config)
        hidden = torch.randn(2, 16, 1024, requires_grad=True)
        target = torch.randn(2, 16, 200)
        optimizer = torch.optim.SGD(wrapped.adapter.parameters(), lr=0.1)
        (model(hidden) - target).square().mean().backward()
        self.assertGreater(wrapped.adapter.output_proj.weight.grad.abs().sum().item(), 0)
        self.assertGreater(wrapped.adapter.output_proj.bias.grad.abs().sum().item(), 0)
        self.assertEqual(wrapped.adapter.input_proj.weight.grad.abs().sum().item(), 0)
        self.assertGreater(hidden.grad.abs().sum().item(), 0)
        for name, parameter in wrapped.base_decoder.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
        optimizer.step()  # One synthetic CPU update checks the zero-init learning path.
        model.zero_grad(set_to_none=True)
        hidden.grad = None
        (model(hidden) - target).square().mean().backward()
        for name in ("input_proj.weight", "down1.conv.weight", "down2.conv.weight", "up1.fuse.weight", "up2.fuse.weight"):
            parameter = dict(wrapped.adapter.named_parameters())[name]
            self.assertIsNotNone(parameter.grad, name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_batch_items_are_isolated_with_nonzero_adapter(self):
        adapter = MultiscaleFeatureAdapter(self.config).eval()
        with torch.no_grad():
            adapter.output_proj.weight.normal_(std=0.02)
        hidden = torch.randn(2, 16, 1024)
        changed = hidden.clone()
        changed[1] = torch.randn_like(changed[1]) * 50
        with torch.no_grad():
            expected = adapter(hidden)
            actual = adapter(changed)
            alone = adapter(hidden[:1])
        self.assertTrue(torch.equal(expected[0], actual[0]))
        torch.testing.assert_close(expected[:1], alone, rtol=1e-5, atol=1e-6)
        self.assertFalse(torch.equal(expected[1], actual[1]))

    def test_nonzero_adapter_couples_different_time_steps(self):
        adapter = MultiscaleFeatureAdapter(self.config)
        with torch.no_grad():
            adapter.output_proj.weight.normal_(std=0.02)
        hidden = torch.randn(1, 16, 1024, requires_grad=True)
        # A scalar at t=8 depends on other time steps through the temporal branch.
        adapter(hidden)[0, 8, 0].backward()
        gradient_by_time = hidden.grad[0].abs().sum(dim=-1)
        gradient_by_time[8] = 0
        self.assertGreater(torch.count_nonzero(gradient_by_time).item(), 1)

    def test_input_validation(self):
        adapter = MultiscaleFeatureAdapter(self.config)
        for shape in ((1, 15, 1024), (1, 17, 1024), (1, 16, 1023), (16, 1024), (0, 16, 1024)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                adapter(torch.randn(shape))
        with self.assertRaises(TypeError):
            adapter(torch.zeros(1, 16, 1024, dtype=torch.int64))
        with self.assertRaises(TypeError):
            adapter(None)

    def test_config_validation_and_dictionary_roundtrip(self):
        self.assertEqual(AdapterConfig.from_dict(self.config.to_dict()), self.config)
        for values in (
            {"hidden_dim": 512}, {"action_horizon": 8}, {"action_horizon": 15},
            {"action_dim": 32}, {"bottleneck_dim": 0}, {"bottleneck_dim": 1},
            {"bottleneck_dim": 1024}, {"norm_eps": 0}, {"norm_eps": float("nan")},
            {"norm_eps": float("inf")},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                AdapterConfig(**values)
        for values in ({"action_horizon": 16.0}, {"bottleneck_dim": True}, {"norm_eps": "1e-5"}, {"norm_eps": True}):
            with self.subTest(values=values), self.assertRaises(TypeError):
                AdapterConfig(**values)
        with self.assertRaises(TypeError):
            AdapterConfig.from_dict({"unknown": 1})

    def test_strict_full_model_checkpoint_roundtrip(self):
        model = NativeModel()
        wrapped = attach_adapter(model, self.config)
        with torch.no_grad():
            wrapped.adapter.output_proj.weight.normal_(std=0.01)
        hidden = torch.randn(2, 16, 1024)
        state = model.state_dict()
        self.assertTrue(any(key.startswith("action_decoder.base_decoder.") for key in state))
        self.assertTrue(any(key.startswith("action_decoder.adapter.") for key in state))
        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        restored = NativeModel()
        attach_adapter(restored, self.config)
        restored.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True), strict=True)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(hidden), restored(hidden)))
        bad_state = dict(state)
        del bad_state["action_decoder.adapter.output_proj.bias"]
        with self.assertRaises(RuntimeError):
            restored.load_state_dict(bad_state, strict=True)
        with self.assertRaises(RuntimeError):
            NativeModel().load_state_dict(state, strict=True)

    def test_duplicate_attachment_is_rejected_without_mutation(self):
        model = NativeModel()
        wrapped = attach_adapter(model, self.config)
        with self.assertRaisesRegex(ValueError, "already"):
            attach_adapter(model, self.config)
        self.assertIs(model.action_decoder, wrapped)
        with self.assertRaisesRegex(ValueError, "already"):
            AdaptedActionDecoder(wrapped, self.config)

    def test_native_shape_validation_is_atomic(self):
        for attribute, bad_value in (("action_hidden_size", 2048), ("action_chunk_length", 8), ("unified_action_dim", 32)):
            model = NativeModel()
            base = model.action_decoder
            setattr(model, attribute, bad_value)
            with self.subTest(attribute=attribute), self.assertRaises(ValueError):
                attach_adapter(model, self.config)
            self.assertIs(model.action_decoder, base)
        model = NativeModel()
        model.action_decoder = nn.Sequential(nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, 200))
        base = model.action_decoder
        with self.assertRaises(ValueError):
            attach_adapter(model, self.config)
        self.assertIs(model.action_decoder, base)

    def test_decoder_dtype_mode_and_frozen_parameters_are_preserved(self):
        base = NativeHead().double().eval()
        base.net[0].weight.requires_grad_(False)
        original_parameter = base.net[0].weight
        wrapped = AdaptedActionDecoder(base, self.config)
        self.assertIs(wrapped.base_decoder.net[0].weight, original_parameter)
        self.assertFalse(original_parameter.requires_grad)
        self.assertFalse(base.training)
        for parameter in wrapped.adapter.parameters():
            self.assertEqual(parameter.dtype, torch.float64)
            self.assertEqual(parameter.device.type, "cpu")
        hidden = torch.randn(1, 16, 1024, dtype=torch.float64)
        with torch.no_grad():
            self.assertTrue(torch.equal(wrapped(hidden), base(hidden)))


if __name__ == "__main__":
    unittest.main()
