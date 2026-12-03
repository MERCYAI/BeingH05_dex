"""Standard-library-only validation and preparation for this isolated experiment."""

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any
import uuid


EXPERIMENT = "beingh_hand_expert_20261126"
UPSTREAM_COMMIT = "27ec67b84ac6c8e55f95408205e1ad7ba8bec253"
HF_REVISION = "bb31ffcf7d67a8d5ec82d715d5e1678581ef6374"
BASE_CHECKPOINT = "checkpoints/Being-H05-2B"
DATASET_ROOT = PurePosixPath("datasets/beingh_v21")
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def configured_path(value, env_name):
    """Resolve repository-relative defaults and optional external storage."""
    path = Path(os.environ.get(env_name) or value).expanduser()
    return path.resolve() if path.is_absolute() else (REPOSITORY_ROOT / path).resolve()


def beingh_source(root):
    return configured_path(os.environ["BEINGH_SOURCE"], "BEINGH_SOURCE") if os.environ.get("BEINGH_SOURCE") else root / "vendor/Being-H05"


TASKS = {
    "single_arm": ("click_mouse", "fold_glasses", "hammer_nail", "pick_bucket", "pinch_tongs", "water_plant"),
    "dual_arm": ("bimanual_assembly", "bimanual_hanoi", "bimanual_microwave_cook", "bimanual_photograph", "bimanual_unlock_ipad"),
}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def confined_path(root: Path, relative: str) -> Path:
    """Resolve even existing symlinks before checking the allowed root."""
    root = root.resolve()
    candidate = (root / relative).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(f"Path must stay inside experiment directory: {relative}")
    return candidate


def load_config(path: Path, root: Path) -> dict[str, Any]:
    config = read_json(path)
    if config.get("schema_version") != 1 or config.get("experiment") != EXPERIMENT:
        raise ValueError("Wrong experiment or unsupported configuration schema")
    kind = config.get("robot_type")
    if kind not in TASKS or config.get("tasks") != list(TASKS[kind]):
        raise ValueError("Each config must select exactly its single-arm or dual-arm task partition")
    if "continuation" in config:
        raise ValueError("This release supports fresh 50k runs from official weights only")
    if config.get("regime") != "rand_obj":
        raise ValueError("This prepared experiment uses only the audited rand_obj datasets")
    if config.get("source_dataset_manifest") != "configs/source_data_manifest.json":
        raise ValueError("Use the experiment's snapshotted dataset manifest")
    source = config.get("source_model", {})
    if {key: value for key, value in source.items() if key != "base_checkpoint"} != {
        "repository": "https://github.com/BeingBeyond/Being-H",
        "code_commit": UPSTREAM_COMMIT,
        "hf_repo_id": "BeingBeyond/Being-H05-2B",
        "hf_revision": HF_REVISION,
    }:
        raise ValueError("Base must be the pinned official Being-H0.5 source and checkpoint")
    source["base_checkpoint"] = str(configured_path(source.get("base_checkpoint", BASE_CHECKPOINT), "BEINGH_CHECKPOINT"))
    config["dataset_root"] = str(configured_path(config.get("dataset_root", str(DATASET_ROOT)), "DEXJOCO_DATA_ROOT"))
    adapter = config.get("adapter", {})
    expected_adapter = {"hidden_dim": 1024, "bottleneck_dim": 256, "action_horizon": 16, "action_dim": 200, "norm_eps": 1e-5}
    if adapter != expected_adapter or any(type(adapter.get(k)) is not int for k in expected_adapter if k != "norm_eps"):
        raise ValueError("Unexpected adapter dimensions or normalization for this experiment")
    hand = config.get("hand_expert", {})
    expected_hand = {"robot_type": kind, "width": 512, "layers": 4, "heads": 8,
                     "horizon": 16, "arm_context_dim": 1024, "visual_dim": 2048,
                     "arm_gradient_scale": 0.1, "geometry_weight": 0.01}
    if hand != expected_hand:
        raise ValueError("Hand expert configuration differs from this audited experiment")
    geometry = config.get("geometry", {})
    if geometry.get("asset") != "assets/allegro_kinematics.json" or geometry.get("length_scale_m") != 0.1:
        raise ValueError("Use the verified DexJoCo Allegro geometry in meters")
    if sha256(confined_path(root, geometry["asset"])) != geometry.get("sha256"):
        raise ValueError("Allegro geometry asset hash mismatch")
    train = config.get("training", {})
    if any(train.get(key) != value for key, value in {
            "max_steps": 50000, "save_steps": 5000,
            "learning_rate": 1e-5, "new_module_learning_rate": 1e-4}.items()):
        raise ValueError("Fresh training requires 50k steps, 5k saves, native LR 1e-5 and new-module LR 1e-4")
    for field in ("max_steps", "save_steps", "tokens_per_batch", "gradient_accumulation", "seed"):
        if type(train.get(field)) is not int or train[field] < (0 if field == "seed" else 1):
            raise ValueError(f"Invalid training integer: {field}")
    if train["save_steps"] > train["max_steps"]:
        raise ValueError("save_steps must not exceed max_steps")
    if type(train.get("num_workers")) is not int or train["num_workers"] < 1:
        raise ValueError("num_workers must be positive for this prefetching data loader")
    rate = train.get("learning_rate")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    for field in ("bf16", "freeze_vlm", "train_native_action_branch", "freeze_vit"):
        if train.get(field) is not True:
            raise ValueError(f"This experiment requires training.{field}=true")
    expected_model_only = True
    if train.get("save_model_only") is not expected_model_only:
        raise ValueError(f"This training plan requires training.save_model_only={str(expected_model_only).lower()}")
    if type(train.get("gradient_checkpointing")) is not bool:
        raise ValueError("training.gradient_checkpointing must be boolean")
    if train.get("attention_implementation") != "flash_attention_2":
        raise ValueError("This experiment requires flash_attention_2")
    if train.get("color_jitter") is not False:
        raise ValueError("Preserve the audited baseline preprocessing")
    runtime = config.get("runtime", {})
    output_subdir = f"runs/{kind}"
    if runtime != {"output_subdir": output_subdir, "gpu_ids": [0, 1, 2, 3], "num_processes": 4, "optimizer_resume_supported": False}:
        raise ValueError("Unexpected launch/output policy")
    confined_path(root, runtime["output_subdir"])
    return config


def select_datasets(config: dict[str, Any], source: dict[str, Any]) -> list[dict[str, Any]]:
    kind, regime = config["robot_type"], config["regime"]
    datasets = source.get("datasets", [])
    selected = []
    for task in config["tasks"]:
        matches = [item for item in datasets if item.get("task") == task and item.get("regime") == regime]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one dataset for {regime}/{task}, found {len(matches)}")
        item = matches[0]
        expected_path = DATASET_ROOT / f"{regime}__{task}"
        if item.get("robot_type") != kind or item.get("complete") is not True:
            raise ValueError(f"Incomplete dataset or mixed robot type: {task}")
        if item.get("path") != str(expected_path):
            raise ValueError(f"Unexpected dataset path: {task}")
        expected_dim = 22 if kind == "single_arm" else 44
        if item.get("action_dim") != expected_dim or item.get("state_dim") != expected_dim:
            raise ValueError(f"Unexpected native state/action dimension: {task}")
        expected_config = "dexjoco_allegro_" + ("single" if kind == "single_arm" else "dual") + "_native_v1"
        if item.get("data_config") != expected_config:
            raise ValueError(f"Unexpected native data mapping: {task}")
        resolved = deepcopy(item)
        resolved["path"] = str(Path(config["dataset_root"]) / f"{regime}__{task}")
        selected.append(resolved)
    if len({item["path"] for item in selected}) != len(selected):
        raise ValueError("Selected dataset paths overlap")
    return selected


def validate_partition(configs: list[dict[str, Any]], source: dict[str, Any]) -> None:
    if {config["robot_type"] for config in configs} != set(TASKS) or len(configs) != 2:
        raise ValueError("Expected separate single_arm and dual_arm configs")
    selections = [select_datasets(config, source) for config in configs]
    if {item["path"] for item in selections[0]} & {item["path"] for item in selections[1]}:
        raise ValueError("Single-arm and dual-arm dataset selections overlap")
    if set().union(*(set(config["tasks"]) for config in configs)) != set().union(*map(set, TASKS.values())):
        raise ValueError("Task partitions do not cover exactly the audited 11 tasks")


def check_runtime_paths(root: Path, config: dict[str, Any], selected: list[dict[str, Any]]) -> dict[str, Any]:
    """Hash official artifacts and check metadata without constructing a model."""
    import sys
    sys.path.insert(0, str(root / "vendor"))
    from dexjoco_training.release_validation import check_assets
    return check_assets(root, beingh_source(root), Path(config["source_model"]["base_checkpoint"]), selected,
                        source_model=config["source_model"])


def new_run_id(mode: str) -> str:
    return f"{mode}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"


def run_directory(root: Path, config: dict[str, Any], run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("run-id must be 1-96 letters, digits, underscores or hyphens")
    parent = confined_path(root, config["runtime"]["output_subdir"])
    return confined_path(parent, run_id)


def make_manifest(root: Path, config: dict[str, Any], selected: list[dict[str, Any]], run_dir: Path) -> dict[str, Any]:
    manifest = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "robot_type": config["robot_type"],
        "regime": config["regime"],
        "source_model": deepcopy(config["source_model"]),
        "adapter": deepcopy(config["adapter"]),
        "hand_expert": deepcopy(config["hand_expert"]),
        "geometry": deepcopy(config["geometry"]),
        "training": deepcopy(config["training"]),
        "run_dir": str(run_dir),
        "source_dataset_manifest_sha256": sha256(confined_path(root, config["source_dataset_manifest"])),
        "datasets": deepcopy(selected),
        "training_started": False,
        "validation_scope": "static_configuration_only",
        "optimizer_resume_supported": False,
    }
    return manifest


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
