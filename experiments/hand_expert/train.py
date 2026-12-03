#!/usr/bin/env python3
"""Prepare an isolated Being-H0.5 arm/hand expert run; training requires --train."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from beingh_hand_expert.configuration import (
    beingh_source, check_runtime_paths, confined_path, load_config, make_manifest, new_run_id,
    read_json, run_directory, select_datasets, validate_partition, write_json,
)

ROOT = Path(__file__).resolve().parent


def baseline_helpers():
    """Load the immutable helper snapshot; its top-level imports are stdlib only."""
    sys.path.insert(0, str(ROOT / "vendor"))
    path = ROOT / "vendor" / "entry" / "posttrain.py"
    spec = importlib.util.spec_from_file_location("multiscale_baseline_posttrain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def torchrun_context() -> tuple[int, str]:
    try:
        rank, local_rank, world_size = (int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    except (KeyError, ValueError) as error:
        raise ValueError("--train requires torchrun; use ./launch.sh single_arm --train") from error
    if world_size != 4 or rank not in range(4) or local_rank not in range(4):
        raise ValueError("This experiment requires one node with four torchrun processes")
    if os.environ.get("LOCAL_WORLD_SIZE") != "4":
        raise ValueError("LOCAL_WORLD_SIZE must be 4")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != 4 or len(set(devices)) != 4 or not all(device.strip() for device in devices):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to four distinct GPUs (default: 0,1,2,3)")
    token = os.environ.get("TORCHELASTIC_RUN_ID", "")
    if not token or token == "none":
        raise ValueError("Use torchrun --standalone or a unique rendezvous ID")
    if os.environ.get("DEXJOCO_DEADLINE_UNIX"):
        raise ValueError("Unset inherited DEXJOCO_DEADLINE_UNIX for this independent 50k-step experiment")
    return rank, token


def prepare_files(run_dir, config, manifest, dataset_config, token, rank):
    marker = run_dir / "preparation.json"
    if rank == 0:
        # Refuse any existing directory, including an earlier preparation.
        run_dir.mkdir(parents=True, exist_ok=False)
        write_json(run_dir / "experiment_config.json", config)
        write_json(run_dir / "experiment_manifest.json", manifest)
        write_json(run_dir / "selected_data_manifest.json", {
            "benchmark": "dexjoco", "selection": {"robot_type": config["robot_type"], "tasks": config["tasks"], "regime": config["regime"]},
            "source_manifest_sha256": manifest["source_dataset_manifest_sha256"], "datasets": manifest["datasets"],
        })
        # JSON is a YAML subset, accepted by the baseline's yaml.safe_load.
        write_json(run_dir / "dataset.yaml", dataset_config)
        write_json(marker, {"run_token": token, "training_started": False, "status": "prepared"})
    else:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if marker.is_file() and read_json(marker).get("run_token") == token:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("Rank zero did not prepare this new run within 60 seconds")


def train(config, selected, manifest, run_dir, helper, rank):
    # This entire branch is reachable only after explicit --train and torchrun
    # validation. No preparation path imports torch, transformers or a model.
    sys.path.insert(0, str(beingh_source(ROOT)))
    base = Path(config["source_model"]["base_checkpoint"]).resolve()
    args = SimpleNamespace(**config["training"], base_checkpoint=base, resume_checkpoint=None)
    base_config = read_json(base / "config.json")
    argv = helper.train_arguments(args, base_config, run_dir / "dataset.yaml", run_dir)
    if rank == 0:
        write_json(run_dir / "posttrain_arguments.json", argv)
    helper.register_dataset(selected)
    from dexjoco_training import train_runtime
    from dexjoco_training.fsdp_policy import install_fsdp_policy
    from beingh_hand_expert.integration import install_training_hooks
    install_fsdp_policy(train_runtime)
    helper.install_base_loader(train_runtime, base, None)
    helper.install_checkpoint_contract(train_runtime, selected, base, run_dir / "selected_data_manifest.json")
    install_training_hooks(train_runtime, base, config, manifest, resume_checkpoint=None)
    if rank == 0:
        write_json(run_dir / "launch.json", {"training_invoked": True, "completed_updates": 0, "argv": argv})
    sys.argv = [str(ROOT / "train.py")] + argv
    train_runtime.main()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "single_arm.json")
    parser.add_argument("--run-id", help="Fresh output name; required with --train, generated for prepare")
    parser.add_argument("--check-paths", action="store_true", help="Verify official artifact hashes and dataset metadata without importing torch or decoding samples")
    parser.add_argument("--resume-checkpoint", type=Path, help="Unsupported: rejected to avoid claiming optimizer resume compatibility")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Explicitly initialize distributed training")
    mode.add_argument("--prepare", action="store_true", help="Write static configuration only (default)")
    mode.add_argument("--verify-only", action="store_true", help="Validate static configuration without writing run files")
    args = parser.parse_args(argv)
    try:
        if args.resume_checkpoint is not None:
            raise ValueError("Optimizer resume has not been validated for the new adapter/FSDP layout; only fresh runs from the pinned official base are supported")
        config = load_config(args.config.resolve(), ROOT)
        source = read_json(confined_path(ROOT, config["source_dataset_manifest"]))
        pair = [load_config(ROOT / "configs" / f"{kind}.json", ROOT) for kind in ("single_arm", "dual_arm")]
        validate_partition(pair, source)
        selected = select_datasets(config, source)
        rank, token = torchrun_context() if args.train else (0, "static_prepare")
        if args.train and not args.run_id:
            raise ValueError("--train requires a fresh --run-id shared by all ranks; launch.sh supplies one")
        checks = check_runtime_paths(ROOT, config, selected) if args.check_paths or args.train else None
        if args.verify_only:
            print(json.dumps({"status": "static_configuration_valid", "robot_type": config["robot_type"], "tasks": config["tasks"], "datasets": len(selected), "partitions_disjoint": True, "training_started": False, "runtime_paths": checks}, indent=2))
            return 0
        run_dir = run_directory(ROOT, config, args.run_id or new_run_id("prepare"))
        manifest = make_manifest(ROOT, config, selected, run_dir)
        if checks:
            manifest["runtime_path_check"] = checks
        helper = baseline_helpers()
        dataset_config = helper.dataset_config(selected)
        dataset_config["dexjoco"]["seed"] = config["training"]["seed"]
        prepare_files(run_dir, config, manifest, dataset_config, token, rank)
        if rank == 0 and not args.train:
            snapshot = confined_path(ROOT, "configs/base_model_config.json")
            base_manifest = read_json(confined_path(ROOT, "configs/base_weights_manifest.json"))
            expected_hash = next(item["sha256"] for item in base_manifest["files"] if item["file"] == "config.json")
            from beingh_hand_expert.configuration import sha256
            if sha256(snapshot) != expected_hash:
                raise ValueError("Local official base configuration snapshot hash does not match")
            training_args = SimpleNamespace(**config["training"], base_checkpoint=Path(config["source_model"]["base_checkpoint"]), resume_checkpoint=None)
            planned_argv = helper.train_arguments(training_args, read_json(snapshot), run_dir / "dataset.yaml", run_dir)
            write_json(run_dir / "posttrain_arguments.json", planned_argv)
        if args.train:
            train(config, selected, manifest, run_dir, helper, rank)
        else:
            print(json.dumps({"status": "configuration_prepared", "training_started": False, "torch_imported": "torch" in sys.modules, "run_dir": str(run_dir), "robot_type": config["robot_type"], "datasets": len(selected), "partitions_disjoint": True, "runtime_paths": checks}, indent=2))
        return 0
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
