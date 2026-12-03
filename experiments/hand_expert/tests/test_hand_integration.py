"""CPU initialization/checkpoint/optimizer checks using a tiny native stand-in.

The separate metadata audit verifies the real official model's 990 keys. Here
we exercise strict ordering and parameter ownership without building that model.
"""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from beingh_hand_expert import integration
from beingh_hand_expert.expert import HandActionExpert
from beingh_multiscale.adapter import AdaptedActionDecoder, MultiscaleFeatureAdapter


ROOT = Path(__file__).resolve().parents[1]
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


class TinyNative(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.hidden_size = 2048
        self.action_hidden_size = 1024
        self.action_chunk_length = 16
        self.unified_action_dim = 200
        self.action_decoder = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 200))
        self.action_encoder = nn.Linear(3, 3)
        self.proprio_encoder_robot = nn.Linear(3, 3)
        self.language_model = nn.ModuleDict({"model": nn.ModuleDict({
            "q_proj_mot_gen": nn.Linear(3, 3), "norm_mot_gen": nn.LayerNorm(3),
            "q_proj": nn.Linear(3, 3), "embed_tokens": nn.Embedding(4, 3),
            "not_mot_gen_suffix": nn.Linear(3, 3)})})
        self.vit_model = nn.Linear(3, 3)
        self.connector = nn.Linear(3, 3)
        self.mpg = nn.Linear(3, 3)
        self.config = SimpleNamespace(use_training_time_rtc=False, use_inference_prefix_overwrite=False,
                                      mpg_lambda=0., action_chunk_length=16)


class WrappedNames(nn.Module):
    """Replicate the name prefixes introduced by nested FSDP/checkpoint wrappers."""
    def __init__(self, native):
        super().__init__()
        self._fsdp_wrapped_module = nn.Module()
        self._fsdp_wrapped_module._checkpoint_wrapped_module = native


def fake_official_modules():
    package, train, fsdp = (ModuleType(name) for name in ("BeingH", "BeingH.train", "BeingH.train.fsdp_utils"))
    package.__path__ = []
    train.__path__ = []
    package.train, train.fsdp_utils = train, fsdp
    fsdp.FSDP_WRAPPER_CLASSES = {nn.Linear}
    return {"BeingH": package, "BeingH.train": train, "BeingH.train.fsdp_utils": fsdp}, fsdp


class HandIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(111)
        self.config = json.loads((ROOT / "configs/single_arm.json").read_text(encoding="utf-8"))
        self.config["adapter"]["bottleneck_dim"] = 8
        self.config["hand_expert"].update(width=16, layers=1, heads=4)
        self.asset = ROOT / self.config["geometry"]["asset"]
        self.descriptor = integration.make_architecture_manifest(self.config, {
            "robot_type": "single_arm", "training_started": False, "validation_scope": "static"})

    def model(self):
        model = TinyNative()
        integration.attach_hand_model(model, self.descriptor, self.asset)
        return model

    def test_native_state_load_precedes_random_module_registration(self):
        model = TinyNative()
        old_decoder = model.action_decoder
        native_state = {k: v.clone() for k, v in model.state_dict().items()}
        native_state["action_decoder.0.bias"].fill_(0.123)
        seen = []

        def strict_load(source, logger, supplied):
            self.assertFalse(hasattr(supplied, "hand_branch"))
            self.assertIs(supplied.action_decoder, old_decoder)
            self.assertEqual(set(supplied.state_dict()), set(native_state))
            supplied.load_state_dict(native_state, strict=True)
            seen.append("strict_native_loaded")
            return supplied

        checkpoint = type("Checkpoint", (), {"try_load_ckpt": staticmethod(strict_load),
                                               "fsdp_save_ckpt": staticmethod(Mock())})
        train = SimpleNamespace(BeingH=TinyNative, FSDPCheckpoint=checkpoint)
        modules, fsdp = fake_official_modules()
        with patch.dict(sys.modules, modules):
            integration.install_training_hooks(train, "official", self.config, {"robot_type": "single_arm"})
            train.apply_model_freezing(model, None, None, None, Mock())
            result = train.FSDPCheckpoint.try_load_ckpt("official", Mock(), model)
        self.assertIs(result, model)
        self.assertEqual(seen, ["strict_native_loaded"])
        self.assertIs(model.action_decoder.base_decoder, old_decoder)
        self.assertTrue(torch.equal(old_decoder[0].bias, native_state["action_decoder.0.bias"]))
        self.assertTrue(all(p.requires_grad for p in model.hand_branch.expert.parameters()))
        self.assertGreater(model.hand_branch.expert.output.weight.abs().sum().item(), 0)
        self.assertEqual(torch.count_nonzero(model.action_decoder.adapter.output_proj.weight).item(), 0)
        self.assertIn(HandActionExpert, fsdp.FSDP_WRAPPER_CLASSES)
        self.assertIn(MultiscaleFeatureAdapter, fsdp.FSDP_WRAPPER_CLASSES)
        self.assertFalse(any(p.requires_grad for p in model.vit_model.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.mpg.parameters()))

    def test_freezing_and_optimizer_groups_cover_trainables_exactly(self):
        model = self.model()
        counts = integration.configure_trainable_parameters(model)
        self.assertTrue(all(value > 0 for value in counts.values()))
        expected_new, expected_native, frozen = set(), set(), set()
        for name, parameter in model.named_parameters():
            new = name.startswith(("hand_branch.expert.", "action_decoder.adapter."))
            native = name.startswith(("action_encoder.", "action_decoder.base_decoder.", "proprio_encoder_robot.",
                                      "language_model.model.q_proj_mot_gen.", "language_model.model.norm_mot_gen."))
            self.assertEqual(parameter.requires_grad, new or native, name)
            (expected_new if new else expected_native if native else frozen).add(id(parameter))
        for candidate in (model, WrappedNames(model)):
            groups = integration.optimizer_parameter_groups(candidate, 1e-5, 1e-4)
            self.assertEqual([group["lr"] for group in groups], [1e-5, 1e-4])
            self.assertEqual([group["group_name"] for group in groups], ["native_action", "new_modules"])
            actual = [set(map(id, group["params"])) for group in groups]
            self.assertEqual(actual, [expected_native, expected_new])
            self.assertFalse(actual[0] & actual[1])
            self.assertFalse((actual[0] | actual[1]) & frozen)
            self.assertEqual(len(actual[0]) + len(actual[1]), sum(p.requires_grad for p in model.parameters()))

    def test_invalid_optimizer_rates_and_missing_groups_rejected(self):
        model = self.model()
        integration.configure_trainable_parameters(model)
        for native, new in ((0, 1e-4), (-1, 1e-4), (1e-5, float("nan")), (1e-5, float("inf"))):
            with self.assertRaises(ValueError):
                integration.optimizer_parameter_groups(model, native, new)
        for p in model.hand_branch.parameters():
            p.requires_grad_(False)
        for p in model.action_decoder.adapter.parameters():
            p.requires_grad_(False)
        with self.assertRaises(ValueError):
            integration.optimizer_parameter_groups(model, 1e-5, 1e-4)

    def test_attachment_rejects_wrong_asset_and_incompatible_native_flags(self):
        for field, value in (("use_training_time_rtc", True), ("use_inference_prefix_overwrite", True), ("mpg_lambda", 0.1)):
            model = TinyNative()
            setattr(model.config, field, value)
            with self.assertRaises(ValueError):
                integration.attach_hand_model(model, self.descriptor, self.asset)
            self.assertNotIsInstance(model.action_decoder, AdaptedActionDecoder)
        descriptor = copy.deepcopy(self.descriptor)
        descriptor["geometry"]["sha256"] = "wrong"
        model = TinyNative()
        with self.assertRaises(ValueError):
            integration.attach_hand_model(model, descriptor, self.asset)
        self.assertFalse(hasattr(model, "hand_branch"))
        model = self.model()
        with self.assertRaisesRegex(ValueError, "already"):
            integration.attach_hand_model(model, self.descriptor, self.asset)

    def test_manifest_strict_architecture_provenance_and_geometry_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            asset = directory / "allegro_kinematics.json"
            shutil.copyfile(self.asset, asset)
            path = directory / "hand_expert_manifest.json"
            path.write_text(json.dumps(self.descriptor), encoding="utf-8")
            self.assertEqual(integration.read_checkpoint_manifest(directory), self.descriptor)
            for key, value in (("architecture", "other"), ("schema_version", 99), ("source_commit", "other"),
                               ("weights_revision", "other"), ("native_hand_action_output_used", True),
                               ("observed_hand_state", "zero")):
                changed = copy.deepcopy(self.descriptor)
                changed[key] = value
                path.write_text(json.dumps(changed), encoding="utf-8")
                with self.subTest(field=key), self.assertRaises(ValueError):
                    integration.read_checkpoint_manifest(directory)
            path.write_text(json.dumps(self.descriptor), encoding="utf-8")
            asset.write_text(asset.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "geometry"):
                integration.read_checkpoint_manifest(directory)

    def test_save_manifest_matches_embedded_config_and_bundles_geometry(self):
        model = TinyNative()
        saved = []

        def original_save(**kwargs):
            output = Path(kwargs["ckpt_dir"]) / f'{kwargs["train_steps"]:07d}'
            output.mkdir(parents=True)
            (output / "config.json").write_text(json.dumps({"hand_expert_experiment": model.config.hand_expert_experiment}))
            (output / "dexjoco_contract.json").write_text(json.dumps({"schema_version": 2, "robot_type": "mixed"}))
            saved.append("weights_saved")

        checkpoint = type("Checkpoint", (), {"try_load_ckpt": staticmethod(lambda source, logger, supplied: supplied),
                                               "fsdp_save_ckpt": staticmethod(original_save)})
        train = SimpleNamespace(BeingH=TinyNative, FSDPCheckpoint=checkpoint)
        modules, unused_fsdp = fake_official_modules()
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            integration.install_training_hooks(train, "official", self.config, {"training_started": False})
            train.FSDPCheckpoint.try_load_ckpt("official", Mock(), model)
            with patch("torch.distributed.get_rank", return_value=0), patch("torch.distributed.barrier"):
                train.FSDPCheckpoint.fsdp_save_ckpt(ckpt_dir=directory, train_steps=5000)
            output = Path(directory) / "0005000"
            descriptor = integration.read_checkpoint_manifest(output)
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(descriptor, config["hand_expert_experiment"])
            self.assertEqual(descriptor["training_steps"], 5000)
            self.assertTrue(descriptor["experiment"]["training_started"])
            self.assertEqual(integration.file_hash(output / "allegro_kinematics.json"), integration.file_hash(self.asset))
            contract = json.loads((output / "dexjoco_contract.json").read_text())
            self.assertEqual(contract["training_robot_type"], "single_arm")
            self.assertFalse(contract["mixed_arm_training"])
        self.assertEqual(saved, ["weights_saved"])

    def test_resume_rejected_before_any_hook_installation(self):
        train = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, "resume"):
            integration.install_training_hooks(train, ".", self.config, {}, resume_checkpoint="old")
        self.assertFalse(hasattr(train, "_hand_hooks_installed"))

    @unittest.skipUnless(HAS_SAFETENSORS, "optional safetensors package is absent locally; server execution required")
    def test_real_safetensors_roundtrip_and_strict_missing_new_weights(self):
        from safetensors.torch import save_file
        original, restored = self.model(), self.model()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            save_file(original.state_dict(), str(directory / "model.safetensors"))
            integration.load_state_strict(restored, directory)
            self.assertEqual(set(original.state_dict()), set(restored.state_dict()))
            for name, value in original.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
            hidden, noisy, state, visual = torch.randn(1, 16, 1024), torch.randn(1, 16, 200), torch.randn(1, 200), torch.randn(1, 3, 2048)

            def predict(model):
                adapted = model.action_decoder.adapter(hidden)
                velocity = model.action_decoder.base_decoder(adapted)
                return model.hand_branch(adapted, velocity, noisy, torch.tensor([0.3]), state, visual)

            torch.testing.assert_close(predict(original), predict(restored), rtol=0, atol=0)
            incomplete = dict(original.state_dict())
            incomplete.pop("hand_branch.expert.output.weight")
            save_file(incomplete, str(directory / "model.safetensors"))
            with self.assertRaises(RuntimeError):
                integration.load_state_strict(restored, directory)


if __name__ == "__main__":
    unittest.main()
