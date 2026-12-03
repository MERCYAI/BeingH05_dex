"""CPU-only entry/partition checks; these must never import the model stack."""

from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from beingh_hand_expert.configuration import (
    TASKS, confined_path, load_config, read_json, run_directory,
    select_datasets, validate_partition,
)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("multiscale_entry", ROOT / "train.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.configs = [load_config(ROOT / "configs" / f"{kind}.json", ROOT) for kind in TASKS]
        self.source = read_json(ROOT / "configs" / "source_data_manifest.json")

    def test_partition_is_complete_disjoint_and_homogeneous(self):
        validate_partition(self.configs, self.source)
        selected = [select_datasets(config, self.source) for config in self.configs]
        self.assertEqual([len(items) for items in selected], [6, 5])
        self.assertFalse({item["path"] for item in selected[0]} & {item["path"] for item in selected[1]})
        for config, items in zip(self.configs, selected):
            self.assertEqual({item["robot_type"] for item in items}, {config["robot_type"]})

    def test_external_storage_changes_paths_without_changing_partition(self):
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            environment = {"BEINGH_CHECKPOINT": str(storage / "base"), "DEXJOCO_DATA_ROOT": str(storage / "data")}
            with patch.dict(os.environ, environment):
                config = load_config(ROOT / "configs/single_arm.json", ROOT)
            self.assertEqual(Path(config["source_model"]["base_checkpoint"]), storage / "base")
            selected = select_datasets(config, self.source)
            self.assertEqual({Path(item["path"]).parent for item in selected}, {storage / "data"})
            self.assertEqual({item["task"] for item in selected}, set(TASKS["single_arm"]))

    def test_wrong_type_path_dimension_and_duplicates_are_rejected(self):
        target = self.configs[0]["tasks"][0]
        for field, value in (("robot_type", "dual_arm"), ("path", "/data/other"), ("action_dim", 44), ("complete", False)):
            source = deepcopy(self.source)
            next(item for item in source["datasets"] if item["task"] == target)[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                select_datasets(self.configs[0], source)
        source = deepcopy(self.source)
        source["datasets"].append(deepcopy(next(item for item in source["datasets"] if item["task"] == target)))
        with self.assertRaises(ValueError):
            select_datasets(self.configs[0], source)

    def test_outputs_cannot_escape_experiment(self):
        for run_id in ("../current_run", "/tmp/run", "nested/run", "..", ""):
            with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                run_directory(ROOT, self.configs[0], run_id)
        with self.assertRaises(ValueError):
            confined_path(ROOT, "../existing_experiment")

    def test_original_partition_and_native_adapter_are_required(self):
        for mutation in (lambda c: c["tasks"].append("bimanual_assembly"),
                         lambda c: c["adapter"].update(action_horizon=32),
                         lambda c: c["source_model"].update(code_commit="custom_experts"),
                         lambda c: c["training"].update(freeze_vlm=False),
                         lambda c: c["runtime"].update(output_subdir="../old_run"),
                         lambda c: c.update(continuation={"source_checkpoint": "trained"}),
                         lambda c: c["training"].update(max_steps=20000)):
            config = deepcopy(self.configs[0])
            mutation(config)
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_config(path, ROOT)

    def test_training_requires_explicit_torchrun_context(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "torchrun"):
            entry.torchrun_context()
        environment = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "4", "CUDA_VISIBLE_DEVICES": "0,1,2,3", "TORCHELASTIC_RUN_ID": "isolated-job"}
        with patch.dict(os.environ, environment, clear=True):
            self.assertEqual(entry.torchrun_context(), (0, "isolated-job"))
        environment["DEXJOCO_DEADLINE_UNIX"] = "123"
        with patch.dict(os.environ, environment, clear=True), self.assertRaisesRegex(ValueError, "DEADLINE"):
            entry.torchrun_context()

    def test_prepare_runs_under_python_S_without_torch_and_refuses_reuse(self):
        # -S removes site-packages: preparation cannot accidentally depend on
        # torch, transformers, yaml, numpy or any other external package.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copytree(ROOT / "configs", root / "configs")
            shutil.copytree(ROOT / "assets", root / "assets")
            shutil.copytree(ROOT / "beingh_hand_expert", root / "beingh_hand_expert", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(ROOT / "beingh_multiscale", root / "beingh_multiscale", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(ROOT / "train.py", root / "train.py")
            (root / "vendor" / "entry").mkdir(parents=True)
            shutil.copy(ROOT / "vendor" / "entry" / "posttrain.py", root / "vendor" / "entry" / "posttrain.py")
            shutil.copytree(ROOT / "vendor" / "dexjoco_beingh", root / "vendor" / "dexjoco_beingh", ignore=shutil.ignore_patterns("__pycache__"))
            command = [sys.executable, "-S", str(root / "train.py"), "--config", str(root / "configs" / "single_arm.json"), "--run-id", "static-unit-test"]
            process = subprocess.run(command, capture_output=True, text=True, cwd=root, timeout=30)
            self.assertEqual(process.returncode, 0, process.stderr)
            result = json.loads(process.stdout)
            self.assertFalse(result["training_started"])
            self.assertFalse(result["torch_imported"])
            run_dir = Path(result["run_dir"])
            selected = read_json(run_dir / "selected_data_manifest.json")
            self.assertEqual(len(selected["datasets"]), 6)
            arguments = json.loads((run_dir / "posttrain_arguments.json").read_text())
            values = dict(zip(arguments[::2], arguments[1::2]))
            self.assertEqual(values["--max_steps"], "50000")
            self.assertEqual(float(values["--learning_rate"]), 1e-5)
            self.assertEqual(values["--save_steps"], "5000")
            self.assertEqual(values["--expected_num_tokens"], "4096")
            again = subprocess.run(command, capture_output=True, text=True, cwd=root, timeout=30)
            self.assertNotEqual(again.returncode, 0)
            self.assertTrue((run_dir / "experiment_config.json").is_file())
            resume = subprocess.run(command[:-2] + ["--resume-checkpoint", "/data/old"], capture_output=True, text=True, cwd=root, timeout=30)
            self.assertNotEqual(resume.returncode, 0)
            self.assertIn("Optimizer resume has not been validated", resume.stderr)


if __name__ == "__main__":
    unittest.main()
