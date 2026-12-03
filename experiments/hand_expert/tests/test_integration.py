"""CPU integration contracts with fake native modules; no BeingH import required."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from beingh_multiscale import AdapterConfig, AdaptedActionDecoder, MultiscaleFeatureAdapter, attach_adapter
from beingh_multiscale import integration


HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


class FakeNativeModel(nn.Module):
    def __init__(self, language=None, vision=None, connector=None, config=None, **kwargs):
        super().__init__()
        self.action_hidden_size = 1024
        self.action_chunk_length = 16
        self.unified_action_dim = 200
        self.action_decoder = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 200))
        self.action_encoder = nn.Linear(4, 1024)
        self.proprio_encoder_robot = nn.Linear(4, 1024)
        self.language_model = nn.ModuleDict({
            "model": nn.ModuleDict({
                "q_proj_mot_gen": nn.Linear(3, 3),
                "mlp_mot_gen": nn.Sequential(nn.Linear(3, 3)),
                "norm_mot_gen": nn.LayerNorm(3),
                "q_proj_mot_und": nn.Linear(3, 3),
                "misleading_mot_gen_suffix": nn.Linear(3, 3),
                "embed_tokens": nn.Embedding(5, 3),
            }),
            "lm_head": nn.Linear(3, 5),
        })
        self.vision_model = nn.Linear(3, 3)
        self.connector = nn.Linear(3, 3)
        self.mpg = nn.Linear(3, 3)
        self.action_to_vlm_proj = nn.Linear(3, 3)
        self.vlm_to_action_proj = nn.Linear(3, 3)
        self.outside_language_mot_gen = nn.Linear(3, 3)
        self.config = config or SimpleNamespace(action_chunk_length=16)

    def forward(self, hidden):
        return self.action_decoder(hidden)


def fake_official_train_modules():
    package = ModuleType("BeingH")
    package.__path__ = []
    train = ModuleType("BeingH.train")
    train.__path__ = []
    fsdp = ModuleType("BeingH.train.fsdp_utils")
    fsdp.FSDP_WRAPPER_CLASSES = {nn.Linear}
    package.train = train
    train.fsdp_utils = fsdp
    return {"BeingH": package, "BeingH.train": train, "BeingH.train.fsdp_utils": fsdp}, fsdp


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(24)
        self.config = AdapterConfig(bottleneck_dim=16)

    def test_trainable_selection_preserves_native_action_and_freezes_vlm_mpg(self):
        model = FakeNativeModel()
        attach_adapter(model, self.config)
        counts = integration.configure_trainable_parameters(model)
        expected = {"native_action": 0, "adapter": 0, "frozen": 0}
        native_prefixes = (
            "action_encoder.", "action_decoder.base_decoder.", "proprio_encoder_robot.",
            "language_model.model.q_proj_mot_gen.",
            "language_model.model.mlp_mot_gen.", "language_model.model.norm_mot_gen.",
        )
        for name, parameter in model.named_parameters():
            if name.startswith("action_decoder.adapter."):
                category = "adapter"
            elif name.startswith(native_prefixes):
                category = "native_action"
            else:
                category = "frozen"
            self.assertEqual(parameter.requires_grad, category != "frozen", name)
            expected[category] += parameter.numel()
        self.assertEqual(counts, expected)
        self.assertTrue(all(count > 0 for count in counts.values()))
        # Repeated selection has no dependency on the previous requires_grad flags.
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.assertEqual(integration.configure_trainable_parameters(model), counts)

    def test_hooks_load_native_keys_before_attachment_and_enable_adapter_gradients(self):
        model = FakeNativeModel()
        native_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        native_state["action_decoder.0.bias"].fill_(0.123)
        base = model.action_decoder
        events = []

        def original_load(resume_from, logger, supplied):
            events.append("native_load")
            self.assertIs(supplied.action_decoder, base)
            self.assertNotIsInstance(supplied.action_decoder, AdaptedActionDecoder)
            self.assertFalse(any("action_decoder.adapter." in key for key in supplied.state_dict()))
            supplied.load_state_dict(native_state, strict=True)
            return supplied

        class FakeCheckpoint:
            try_load_ckpt = staticmethod(original_load)
            fsdp_save_ckpt = staticmethod(Mock())

        train = SimpleNamespace(BeingH=FakeNativeModel, FSDPCheckpoint=FakeCheckpoint)
        modules, fsdp = fake_official_train_modules()
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            integration.install_training_hooks(train, directory, self.config, {"check": "cpu"})
            self.assertIn(MultiscaleFeatureAdapter, fsdp.FSDP_WRAPPER_CLASSES)
            logger = Mock()
            train.apply_model_freezing(model, None, None, None, logger)
            returned = train.FSDPCheckpoint.try_load_ckpt(directory, logger, model)
            self.assertEqual(events, ["native_load"])
            self.assertIs(returned, model)
            self.assertIs(model.action_decoder.base_decoder, base)
            self.assertTrue(torch.equal(base[0].bias, native_state["action_decoder.0.bias"]))
            self.assertEqual(model.config.multiscale_feature_adapter["architecture"], integration.ARCHITECTURE)
            self.assertTrue(all(parameter.requires_grad for parameter in model.action_decoder.adapter.parameters()))
            hidden = torch.randn(1, 16, 1024, requires_grad=True)
            model(hidden).square().mean().backward()
            self.assertGreater(model.action_decoder.adapter.output_proj.weight.grad.abs().sum().item(), 0)
            self.assertGreater(base[0].weight.grad.abs().sum().item(), 0)
            self.assertGreater(hidden.grad.abs().sum().item(), 0)
            self.assertIsNone(model.vision_model.weight.grad)
            self.assertIsNone(model.mpg.weight.grad)
            with self.assertRaisesRegex(RuntimeError, "already"):
                integration.install_training_hooks(train, directory, self.config, {})

    def test_build_hook_uses_released_native_config(self):
        class FakeCheckpoint:
            try_load_ckpt = staticmethod(lambda resume_from, logger, model: model)
            fsdp_save_ckpt = staticmethod(Mock())

        constructor = Mock(return_value=FakeNativeModel())
        train = SimpleNamespace(BeingH=constructor, FSDPCheckpoint=FakeCheckpoint)
        modules, unused_fsdp = fake_official_train_modules()
        released_config = SimpleNamespace(action_chunk_length=16, noise_s=0.999)
        language, vision, connector, runtime = object(), object(), object(), object()
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            integration.install_training_hooks(train, directory, self.config, {})
            with patch.object(integration, "_native_config", return_value=released_config) as load_config:
                result = train.BeingH(language, vision, connector, runtime, use_flash_attn=False)
            load_config.assert_called_once_with(Path(directory).resolve(), language, vision)
            constructor.assert_called_once_with(language, vision, connector, released_config, use_flash_attn=False)
            self.assertIs(result, constructor.return_value)

    def test_native_config_accepts_json_expert_dict_and_preserves_noise(self):
        # Official Qwen3Config forwards expert_config through **kwargs. Before
        # component construction, the nested value from config.json is a dict.
        config = SimpleNamespace(
            use_expert=True, use_flow_matching=True, action_chunk_length=16,
            llm_config=SimpleNamespace(expert_config={"hidden_size": 1024}),
            gen_action_type="action_token", noise_beta_alpha=1.5,
            noise_beta_beta=1.0, noise_s=0.999, num_inference_timesteps=4,
        )
        beingvla = ModuleType("BeingH.model.beingvla")
        load = Mock(return_value=config)
        beingvla.BeingHConfig = SimpleNamespace(from_pretrained=load)
        with patch.dict(sys.modules, {"BeingH.model.beingvla": beingvla}):
            loaded = integration._native_config("fake-checkpoint")
        load.assert_called_once_with("fake-checkpoint", local_files_only=True)
        self.assertIs(loaded, config)
        self.assertEqual(loaded.gen_action_type, "prop_hidden")
        self.assertEqual((loaded.noise_beta_alpha, loaded.noise_beta_beta, loaded.noise_s), (1.5, 1.0, 0.999))
        self.assertEqual(loaded.num_inference_timesteps, 4)

    def test_native_config_rejects_wrong_native_architecture(self):
        valid = SimpleNamespace(
            use_expert=True, use_flow_matching=True, action_chunk_length=16,
            llm_config=SimpleNamespace(expert_config=SimpleNamespace(hidden_size=1024)),
        )
        beingvla = ModuleType("BeingH.model.beingvla")
        load = Mock()
        beingvla.BeingHConfig = SimpleNamespace(from_pretrained=load)
        for name, value in (("use_expert", False), ("use_flow_matching", False), ("action_chunk_length", 8)):
            config = copy.deepcopy(valid)
            setattr(config, name, value)
            load.return_value = config
            with self.subTest(name=name), patch.dict(sys.modules, {"BeingH.model.beingvla": beingvla}):
                with self.assertRaises(ValueError):
                    integration._native_config("fake-checkpoint")

    def test_optimizer_resume_is_rejected_before_hook_mutation(self):
        train = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, "resume"):
            integration.install_training_hooks(train, ".", self.config, {}, resume_checkpoint="old")
        self.assertFalse(hasattr(train, "_multiscale_hooks_installed"))

    def test_save_hook_writes_manifest_after_original_checkpoint(self):
        events = []

        def original_save(**kwargs):
            events.append("original_save")
            output = Path(kwargs["ckpt_dir"]) / f'{kwargs["train_steps"]:07d}'
            self.assertFalse((output / "multiscale_manifest.json").exists())
            output.mkdir(parents=True)

        class FakeCheckpoint:
            try_load_ckpt = staticmethod(lambda resume_from, logger, model: model)
            fsdp_save_ckpt = staticmethod(original_save)

        train = SimpleNamespace(BeingH=FakeNativeModel, FSDPCheckpoint=FakeCheckpoint)
        modules, unused_fsdp = fake_official_train_modules()
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            integration.install_training_hooks(train, directory, self.config, {})
            with patch("torch.distributed.get_rank", return_value=0), patch("torch.distributed.barrier") as barrier:
                train.FSDPCheckpoint.fsdp_save_ckpt(ckpt_dir=directory, train_steps=123)
            manifest, config = integration.read_checkpoint_manifest(Path(directory) / "0000123")
            self.assertEqual(events, ["original_save"])
            self.assertEqual(manifest["training_steps"], 123)
            self.assertEqual(config, self.config)
            barrier.assert_called_once_with()

    def test_manifest_rejects_incompatible_architecture_provenance_or_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multiscale_manifest.json"
            valid = integration.architecture_manifest(self.config, directory)
            path.write_text(json.dumps(valid), encoding="utf-8")
            manifest, config = integration.read_checkpoint_manifest(directory, self.config)
            self.assertEqual(manifest, valid)
            self.assertEqual(config, self.config)
            for name, value in (
                ("architecture", "another_architecture"), ("schema_version", 2),
                ("official_source_revision", "different_source"),
                ("official_weights_revision", "different_weights"),
            ):
                bad = dict(valid, **{name: value})
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    integration.read_checkpoint_manifest(directory)
            path.write_text(json.dumps(valid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                integration.read_checkpoint_manifest(directory, AdapterConfig(bottleneck_dim=32))
            bad = copy.deepcopy(valid)
            bad["adapter"]["action_horizon"] = 8
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                integration.read_checkpoint_manifest(directory)

    def test_strict_state_loader_contract_without_optional_safetensors_backend(self):
        # Fake only the file decoder. Actual torch.load_state_dict(strict=True)
        # executes, so missing keys, unexpected keys and shape mismatches are real.
        safetensors = ModuleType("safetensors")
        contents = {}

        class SafeOpen:
            def __init__(self, filename, framework, device):
                self.state = contents[Path(filename).name]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def keys(self):
                return self.state.keys()

            def get_tensor(self, key):
                return self.state[key]

        safetensors.safe_open = SafeOpen
        source = nn.Linear(3, 2)
        restored = nn.Linear(3, 2)
        valid = {name: tensor.clone() for name, tensor in source.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"safetensors": safetensors}):
            with self.assertRaises(FileNotFoundError):
                integration.load_state_strict(restored, directory)
            (Path(directory) / "model.safetensors").touch()
            contents["model.safetensors"] = valid
            self.assertEqual(integration.load_state_strict(restored, directory), len(valid))
            for name, tensor in source.state_dict().items():
                self.assertTrue(torch.equal(tensor, restored.state_dict()[name]))
            bad_states = (
                {"weight": valid["weight"]},
                dict(valid, unexpected=torch.zeros(1)),
                dict(valid, weight=torch.zeros(9, 3)),
            )
            for index, bad in enumerate(bad_states):
                contents["model.safetensors"] = bad
                with self.subTest(index=index), self.assertRaises(RuntimeError):
                    integration.load_state_strict(restored, directory)
            contents["model.safetensors"] = valid
            contents["duplicate.safetensors"] = {"weight": valid["weight"]}
            (Path(directory) / "duplicate.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                integration.load_state_strict(restored, directory)

    @unittest.skipUnless(HAS_SAFETENSORS, "optional safetensors package is not installed")
    def test_real_safetensors_adapter_checkpoint_roundtrip_and_mismatch(self):
        from safetensors.torch import save_file
        source, restored = FakeNativeModel(), FakeNativeModel()
        attach_adapter(source, self.config)
        attach_adapter(restored, self.config)
        with torch.no_grad():
            source.action_decoder.adapter.output_proj.weight.normal_(std=0.01)
        with tempfile.TemporaryDirectory() as directory:
            state = source.state_dict()
            path = Path(directory) / "model.safetensors"
            save_file(state, str(path))
            self.assertEqual(integration.load_state_strict(restored, directory), len(state))
            hidden = torch.randn(1, 16, 1024)
            with torch.no_grad():
                self.assertTrue(torch.equal(source(hidden), restored(hidden)))
            del state["action_decoder.adapter.output_proj.bias"]
            save_file(state, str(path))
            with self.assertRaises(RuntimeError):
                integration.load_state_strict(restored, directory)


if __name__ == "__main__":
    unittest.main()
