#!/usr/bin/env python3
"""Fresh 50k Being-H0.5 slot baseline on all 11 rand_obj tasks.

The default mode only prepares a new run. --train requires four torchrun ranks.
All model imports are deferred until explicit training.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = ROOT.parent
TASKS = ("bimanual_assembly", "bimanual_hanoi", "bimanual_microwave_cook",
         "bimanual_photograph", "bimanual_unlock_ipad", "click_mouse", "fold_glasses",
         "hammer_nail", "pick_bucket", "pinch_tongs", "water_plant")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def configured_path(value, env_name):
    path = Path(os.environ.get(env_name) or value).expanduser()
    return path.resolve() if path.is_absolute() else (REPOSITORY_ROOT / path).resolve()


def source_root():
    return configured_path(os.environ["BEINGH_SOURCE"], "BEINGH_SOURCE") if os.environ.get("BEINGH_SOURCE") else ROOT / "vendor/Being-H05"


def load_config(path):
    config = read_json(path)
    if (config.get("schema_version") != 1 or config.get("experiment") != "beingh05_slot_baseline"
            or config.get("tasks") != list(TASKS) or config.get("regime") != "rand_obj"):
        raise ValueError("Baseline must use exactly all 11 original DexJoCo rand_obj tasks")
    if "continuation" in config:
        raise ValueError("Only fresh 50k runs from official Being-H0.5 weights are provided")
    if config.get("training") != {
        "max_steps": 50000, "save_steps": 5000, "learning_rate": 1e-4,
        "tokens_per_batch": 10240, "num_workers": 8, "gradient_accumulation": 1,
        "gradient_checkpointing": False, "freeze_vit": False,
        "save_model_only": False, "color_jitter": True, "seed": 42,
    }:
        raise ValueError("Baseline hyperparameters differ from the recorded 50k run")
    source = config.get("source_model", {})
    if {k: v for k, v in source.items() if k != "base_checkpoint"} != {
        "repository": "https://github.com/BeingBeyond/Being-H",
        "code_commit": "27ec67b84ac6c8e55f95408205e1ad7ba8bec253",
        "hf_repo_id": "BeingBeyond/Being-H05-2B",
        "hf_revision": "bb31ffcf7d67a8d5ec82d715d5e1678581ef6374",
    }:
        raise ValueError("Base must be the pinned official Being-H0.5 checkpoint")
    source["base_checkpoint"] = str(configured_path(source.get("base_checkpoint", "checkpoints/Being-H05-2B"), "BEINGH_CHECKPOINT"))
    config["dataset_root"] = str(configured_path(config.get("dataset_root", "datasets/beingh_v21"), "DEXJOCO_DATA_ROOT"))
    return config


def select_datasets(config, manifest):
    selected = []
    for task in config["tasks"]:
        matches = [item for item in manifest["datasets"] if item.get("task") == task and item.get("regime") == "rand_obj"]
        if len(matches) != 1:
            raise ValueError(f"Expected one rand_obj dataset: {task}")
        item = deepcopy(matches[0])
        kind = "dual_arm" if task.startswith("bimanual_") else "single_arm"
        dimension = 44 if kind == "dual_arm" else 22
        mapping = "dexjoco_allegro_" + ("dual" if kind == "dual_arm" else "single") + "_native_v1"
        if (item.get("path") != f"datasets/beingh_v21/rand_obj__{task}"
                or item.get("robot_type") != kind or item.get("action_dim") != dimension
                or item.get("state_dim") != dimension or item.get("data_config") != mapping
                or item.get("complete") is not True):
            raise ValueError(f"Dataset has the wrong path/type/native coordinates: {task}")
        item["path"] = str(Path(config["dataset_root"]) / f"rand_obj__{task}")
        selected.append(item)
    return selected


def helper_module():
    sys.path.insert(0, str(ROOT / "vendor"))
    spec = importlib.util.spec_from_file_location("baseline_posttrain", ROOT / "vendor/entry/posttrain.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def torchrun_context():
    try:
        rank, local_rank, world = (int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    except (KeyError, ValueError) as error:
        raise ValueError("--train requires torchrun; use bash baseline/launch.sh --train") from error
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if (world != 4 or rank not in range(4) or local_rank not in range(4)
            or os.environ.get("LOCAL_WORLD_SIZE") != "4" or len(devices) != 4
            or len(set(devices)) != 4 or not all(device.strip() for device in devices)):
        raise ValueError("Training requires one node with four distinct GPUs and four ranks")
    token = os.environ.get("TORCHELASTIC_RUN_ID", "")
    if not token or token == "none":
        raise ValueError("Use torchrun --standalone or a unique rendezvous ID")
    if os.environ.get("DEXJOCO_DEADLINE_UNIX"):
        raise ValueError("Unset DEXJOCO_DEADLINE_UNIX for this 50k training run")
    return rank, token


def run_directory(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("run-id must contain 1-96 letters, digits, underscores or hyphens")
    path = (ROOT / "runs" / run_id).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Run directory must stay within baseline/")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/all11_rand_obj.json")
    parser.add_argument("--run-id")
    parser.add_argument("--check-paths", action="store_true", help="Hash all official weight artifacts and verify converted dataset metadata")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--train", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        manifest_path = ROOT / "configs/source_data_manifest.json"
        selected = select_datasets(config, read_json(manifest_path))
        helper = helper_module()
        rank, token = torchrun_context() if args.train else (0, "static_prepare")
        if args.train and not args.run_id:
            raise ValueError("--train requires a fresh shared --run-id; launch.sh supplies one")
        base = Path(config["source_model"]["base_checkpoint"])
        checks = None
        if args.check_paths or args.train:
            from dexjoco_training.release_validation import check_assets
            checks = check_assets(ROOT, source_root(), base, selected, source_model=config["source_model"])
        if args.verify_only:
            print(json.dumps({"status": "static_configuration_valid", "datasets": len(selected),
                              "tasks": config["tasks"], "training_started": False, "runtime_paths": checks}, indent=2))
            return 0
        run_id = args.run_id or f"prepare-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
        run_dir = run_directory(run_id)
        marker = run_dir / "preparation.json"
        train_args = SimpleNamespace(**config["training"], base_checkpoint=base, resume_checkpoint=None)
        snapshot = ROOT / "configs/base_model_config.json"
        expected = next(item["sha256"] for item in read_json(ROOT / "configs/base_weights_manifest.json")["files"] if item["file"] == "config.json")
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != expected:
            raise ValueError("Local official model configuration hash does not match")
        planned = helper.train_arguments(train_args, read_json(snapshot), run_dir / "dataset.yaml", run_dir)
        if rank == 0:
            run_dir.mkdir(parents=True, exist_ok=False)
            dataset_config = helper.dataset_config(selected)
            dataset_config["dexjoco"]["seed"] = config["training"]["seed"]
            dataset_config["dexjoco"]["vit_transform_args"]["dexjoco_color_jitter"] = config["training"]["color_jitter"]
            write_json(run_dir / "dataset.yaml", dataset_config)
            write_json(run_dir / "experiment_config.json", config)
            write_json(run_dir / "selected_data_manifest.json", {"benchmark": "dexjoco", "datasets": selected})
            write_json(run_dir / "posttrain_arguments.json", planned)
            write_json(marker, {"run_token": token, "training_started": False})
        else:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if marker.is_file() and read_json(marker).get("run_token") == token:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("Rank zero did not prepare the new run within 60 seconds")
        if args.train:
            sys.path.insert(0, str(source_root()))
            helper.register_dataset(selected)
            from dexjoco_training import train_runtime
            from dexjoco_training.fsdp_policy import install_fsdp_policy
            install_fsdp_policy(train_runtime)
            helper.install_base_loader(train_runtime, base, None)
            helper.install_checkpoint_contract(train_runtime, selected, base, run_dir / "selected_data_manifest.json")
            if rank == 0:
                write_json(run_dir / "launch.json", {"training_invoked": True, "completed_updates": 0})
            sys.argv = [str(ROOT / "train.py")] + planned
            train_runtime.main()
        else:
            print(json.dumps({"status": "configuration_prepared", "training_started": False,
                              "torch_imported": "torch" in sys.modules, "datasets": len(selected),
                              "run_dir": str(run_dir), "runtime_paths": checks}, indent=2))
        return 0
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
