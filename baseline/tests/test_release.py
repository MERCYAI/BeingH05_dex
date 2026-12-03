"""Fresh-run safeguards and the original baseline's actual training settings."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("baseline_release", ROOT / "train.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class BaselineReleaseTests(unittest.TestCase):
    def test_all11_native_slots_and_external_storage(self):
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            with patch.dict(os.environ, {"BEINGH_CHECKPOINT": str(storage / "base"), "DEXJOCO_DATA_ROOT": str(storage / "data")}):
                config = entry.load_config(ROOT / "configs/all11_rand_obj.json")
            selected = entry.select_datasets(config, entry.read_json(ROOT / "configs/source_data_manifest.json"))
            self.assertEqual(len(selected), 11)
            self.assertEqual(sum(item["robot_type"] == "single_arm" for item in selected), 6)
            self.assertEqual(sum(item["robot_type"] == "dual_arm" for item in selected), 5)
            self.assertEqual(Path(config["source_model"]["base_checkpoint"]), storage / "base")
            self.assertTrue(all(Path(item["path"]).parent == storage / "data" for item in selected))

    def test_prepare_is_stdlib_only_preserves_actual_settings_and_refuses_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "baseline"
            shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns("runs", "__pycache__", "Being-H05", "tests"))
            command = [sys.executable, "-S", str(root / "train.py"), "--run-id", "test-fresh"]
            result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = json.loads(result.stdout)
            self.assertFalse(output["torch_imported"])
            self.assertFalse(output["training_started"])
            run = Path(output["run_dir"])
            arguments = entry.read_json(run / "posttrain_arguments.json")
            values = dict(zip(arguments[::2], arguments[1::2]))
            expected = {"--max_steps": "50000", "--save_steps": "5000", "--learning_rate": "0.0001",
                        "--expected_num_tokens": "10240", "--num_workers": "8",
                        "--freeze_vit": "False", "--freeze_llm": "False", "--freeze_mllm": "False",
                        "--use_gradient_checkpoint": "False", "--save_model_only": "False",
                        "--warmup_steps": "2000", "--lr_scheduler": "cosine", "--resume_model_only": "True"}
            self.assertEqual({key: values[key] for key in expected}, expected)
            data = entry.read_json(run / "dataset.yaml")["dexjoco"]
            self.assertTrue(data["vit_transform_args"]["dexjoco_color_jitter"])
            self.assertEqual(len(data["dataset_names"]), 11)
            repeated = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(repeated.returncode, 0)
            resumed = subprocess.run(command + ["--resume-checkpoint", "unused"], cwd=root, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(resumed.returncode, 0)
            self.assertIn("unrecognized arguments", resumed.stderr)

    def test_training_requires_explicit_four_rank_context(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "torchrun"):
            entry.torchrun_context()
        env = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "4",
               "TORCHELASTIC_RUN_ID": "test", "CUDA_VISIBLE_DEVICES": "4,5,6,7"}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(entry.torchrun_context(), (0, "test"))
        env["CUDA_VISIBLE_DEVICES"] = "0,1,1,3"
        with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
            entry.torchrun_context()
        with self.assertRaises(ValueError):
            entry.run_directory("../old")

    def test_runtime_validation_uses_real_converted_metadata(self):
        spec = importlib.util.spec_from_file_location("release_validation", ROOT / "vendor/dexjoco_training/release_validation.py")
        validation = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(validation)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, base, package, data = (root / name for name in ("source", "base", "package", "data"))
            for relative in ("BeingH/model/beingvla.py", "BeingH/train/fsdp_utils.py"):
                path = source / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# validation fixture\n")
            base.mkdir()
            entry.write_json(base / "config.json", {"action_chunk_length": 16})
            (base / "model.safetensors").write_bytes(b"original")
            (package / "configs").mkdir(parents=True)
            source_model = entry.read_json(ROOT / "configs/all11_rand_obj.json")["source_model"]
            weight_manifest = {"repo_id": source_model["hf_repo_id"], "revision": source_model["hf_revision"],
                               "files": [{"file": name, "bytes": (base / name).stat().st_size,
                                          "sha256": hashlib.sha256((base / name).read_bytes()).hexdigest()}
                                         for name in ("config.json", "model.safetensors")]}
            entry.write_json(package / "configs/base_weights_manifest.json", weight_manifest)
            selected = entry.read_json(ROOT / "configs/source_data_manifest.json")["datasets"][0].copy()
            selected["path"] = str(data)
            (data / "meta").mkdir(parents=True)
            entry.write_json(data / "meta/conversion.json", selected)
            entry.write_json(data / "meta/info.json", {
                "total_frames": selected["frames"], "total_episodes": selected["episodes"],
                "features": {"action": {"shape": [44]}, "state_native": {"shape": [44]}}})
            for filename in ("stats.json", "video_offsets.json", "tasks.jsonl", "episodes.jsonl"):
                (data / "meta" / filename).write_text("{}\n")
            report = validation.check_assets(package, source, base, [selected], source_model=source_model)
            self.assertFalse(report["sample_decoding"])
            wrong = selected.copy()
            wrong["source_revision"] = "different_data"
            entry.write_json(data / "meta/conversion.json", wrong)
            with self.assertRaisesRegex(ValueError, "source_revision"):
                validation.check_assets(package, source, base, [selected], source_model=source_model)
            entry.write_json(data / "meta/conversion.json", selected)
            (base / "model.safetensors").write_bytes(b"finetune")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validation.check_assets(package, source, base, [selected], source_model=source_model)
            (base / "model.safetensors").write_bytes(b"original")
            weight_manifest["revision"] = "another-revision"
            entry.write_json(package / "configs/base_weights_manifest.json", weight_manifest)
            with self.assertRaisesRegex(ValueError, "provenance"):
                validation.check_assets(package, source, base, [selected], source_model=source_model)


if __name__ == "__main__":
    unittest.main()
