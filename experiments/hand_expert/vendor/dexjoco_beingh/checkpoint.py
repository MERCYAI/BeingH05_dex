"""Fail-fast artifact checks before allocating GPU memory."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .contract import EMBODIMENT_TAG, REPRESENTATION, layout, manifest_template


class CheckpointError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise CheckpointError(message)


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"Cannot read {path}: {exc}") from exc


def _finite_vector(value, dimension, label):
    _require(isinstance(value, list) and len(value) == dimension, f"Wrong metadata dimension: {label}")
    _require(all(isinstance(x, (int, float)) and math.isfinite(x) for x in value), f"Nonfinite metadata: {label}")


def validate_checkpoint(checkpoint, robot_type, dataset_name, metadata_variant=None):
    checkpoint = Path(checkpoint).expanduser().resolve()
    spec = layout(robot_type)
    manifest_path = checkpoint / "dexjoco_contract.json"
    metadata_path = checkpoint / f"{dataset_name}_metadata.json"
    missing = [str(p.name) for p in (manifest_path, metadata_path) if not p.is_file()]
    _require(not missing,
        "A DexJoCo fine-tuned checkpoint is required. Missing " + ", ".join(missing)
        + ". Official Being-H05-2B base weights are initialization weights, not a DexJoCo policy. "
        "Do not synthesize normalization statistics or relabel a LIBERO/RoboCasa checkpoint.")
    manifest = _read_json(manifest_path)
    model_config = _read_json(checkpoint / "config.json")
    horizon = model_config.get("action_chunk_length")
    _require(isinstance(horizon, int) and horizon > 0, "Model config must declare action_chunk_length")
    expected = manifest_template(robot_type, dataset_name, horizon)
    selected_dataset = None
    training_datasets = []
    structural_contract = manifest
    if manifest.get("schema_version") == 2:
        for key, value in {"benchmark": "dexjoco", "representation": REPRESENTATION,
                           "robot_type": "mixed", "dataset_name": dataset_name,
                           "action_chunk_length": horizon}.items():
            _require(manifest.get(key) == value, f"Checkpoint contract mismatch for {key}")
        training_datasets = manifest.get("training_datasets")
        _require(isinstance(training_datasets, list) and training_datasets,
                 "Multitask contract requires nonempty training_datasets")
        seen = set()
        for item in training_datasets:
            _require(isinstance(item, dict), "Malformed training_datasets entry")
            task, regime = item.get("task"), item.get("regime")
            variant = item.get("metadata_variant")
            _require(isinstance(task, str) and bool(task) and regime in ("rand_obj", "rand_full"),
                     "Each training dataset must declare task and regime")
            _require(item.get("robot_type") in ("single_arm", "dual_arm"), "Unsupported training robot_type")
            _require(variant == regime + "__" + task and variant not in seen,
                     "Training metadata_variant must be unique and equal regime__task")
            seen.add(variant)
            if variant == metadata_variant:
                selected_dataset = item
        _require(selected_dataset is not None,
                 "Multitask checkpoint requires an explicit task metadata variant; merged/default is not allowed")
        _require(selected_dataset["robot_type"] == robot_type,
                 "Requested robot_type differs from the selected task's checkpoint contract")
        profiles = manifest.get("layouts_by_robot_type", {})
        _require(isinstance(profiles, dict) and robot_type in profiles,
                 "Missing structural layout for selected robot_type")
        structural_contract = profiles[robot_type]
        _require(isinstance(structural_contract, dict), "Malformed robot structural contract")
    elif isinstance(manifest.get("training_task"), str):
        selected_dataset = {"task": manifest["training_task"],
                            "regime": manifest.get("training_regime"), "robot_type": robot_type,
                            "metadata_variant": metadata_variant}
        training_datasets = [selected_dataset]
    for key, value in expected.items():
        if key not in ("metadata_sha256", "fine_tuned_on_dexjoco"):
            _require(structural_contract.get(key) == value, f"Checkpoint contract mismatch for {key}")
    _require(manifest.get("fine_tuned_on_dexjoco") is True,
             "This checkpoint has not been declared fine-tuned using the exact DexJoCo adapter contract")
    _require(manifest.get("metadata_sha256") == hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
             "Training metadata SHA256 does not match dexjoco_contract.json")
    _require(any(p.stat().st_size > 0 for p in checkpoint.glob("*.safetensors")), "No nonempty model safetensors found")
    _require((checkpoint / "tokenizer_config.json").is_file(), "Missing tokenizer_config.json")
    all_metadata = _read_json(metadata_path)
    _require(dataset_name in all_metadata, f"Metadata has no dataset {dataset_name!r}")
    variants = all_metadata.get(dataset_name + "_variants")
    if variants is not None:
        _require(metadata_variant is not None, "Hierarchical metadata requires an explicit --metadata-variant (or merged)")
        _require(metadata_variant == "merged" or metadata_variant in variants,
                 f"Unknown metadata variant {metadata_variant!r}; available: {list(variants)}")
        metadata = all_metadata[dataset_name] if metadata_variant == "merged" else variants[metadata_variant]
    else:
        _require(metadata_variant in (None, "merged"), "Metadata has no named variants")
        metadata = all_metadata[dataset_name]
    _require(metadata.get("embodiment_tag") == EMBODIMENT_TAG,
             "Metadata embodiment must be new_embodiment (metadata ID 31)")
    for modality in ("state", "action"):
        definitions = metadata.get("modalities", {}).get(modality, {})
        statistics = metadata.get("statistics", {}).get(modality, {})
        for name, (start, end), _ in spec["components"]:
            dimension = end - start
            item = definitions.get(name, {})
            _require(item.get("shape") == [dimension], f"Metadata shape mismatch for {modality}.{name}")
            _require(item.get("absolute") is True, f"Expected absolute {modality}.{name}")
            _require(item.get("continuous") is True, f"Expected continuous {modality}.{name}")
            rotation = "axis_angle" if name.endswith("rotation") else None
            _require(item.get("rotation_type") == rotation, f"Wrong rotation convention for {modality}.{name}")
            stats = statistics.get(name, {})
            for field in ("min", "max", "mean", "std", "q01", "q99"):
                _finite_vector(stats.get(field), dimension, f"{modality}.{name}.{field}")
            _require(all(a <= b for a, b in zip(stats["min"], stats["max"])), f"Invalid min/max for {modality}.{name}")
            _require(all(x >= 0 for x in stats["std"]), f"Invalid standard deviation for {modality}.{name}")
    videos = metadata.get("modalities", {}).get("video", {})
    for key in spec["camera_keys"]:
        _require(key in videos, f"Missing video metadata for {key}")
        _require(videos[key].get("channels") == 3, f"Camera {key} must have three RGB channels")
    return {"checkpoint": str(checkpoint), "manifest": manifest, "metadata": metadata,
            "action_horizon": horizon, "selected_dataset": selected_dataset,
            "training_datasets": training_datasets}


def main():
    parser = argparse.ArgumentParser(description="Print an unverified training-contract template")
    parser.add_argument("--template", required=True, choices=["single_arm", "dual_arm"])
    parser.add_argument("--dataset-name", default="dexjoco")
    parser.add_argument("--action-chunk-length", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(manifest_template(args.template, args.dataset_name, args.action_chunk_length), indent=2))


if __name__ == "__main__":
    main()
