"""Read-only checks for the pinned release; standard library only."""
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def check_assets(package_root, source_root, base, selected, *, source_model):
    for relative in ("BeingH/model/beingvla.py", "BeingH/train/fsdp_utils.py"):
        if not (source_root / relative).is_file():
            raise ValueError(f"Missing bundled Being-H source: {source_root / relative}")
    manifest = read_json(package_root / "configs/base_weights_manifest.json")
    if (manifest.get("repo_id") != source_model["hf_repo_id"]
            or manifest.get("revision") != source_model["hf_revision"]):
        raise ValueError("Base weight manifest provenance differs from the configured official source")
    for item in manifest["files"]:
        path = base / item["file"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Missing or wrong-size official base artifact: {path}")
        # Size and config alone cannot distinguish official weights from an
        # equal-sized fine-tuned checkpoint. Verify every artifact, including
        # all model shards, without importing torch or loading model tensors.
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Official base artifact SHA-256 does not match: {path}")
    if read_json(base / "config.json").get("action_chunk_length") != 16:
        raise ValueError("Official base action horizon must be 16")
    # Compare the actual converter output to the pinned data contract. Paths and
    # symlink/hardlink storage may vary; task membership, frame counts and native
    # coordinate conventions must not vary silently.
    contract_fields = ("format", "complete", "task", "regime", "robot_type",
                       "source_repo", "source_revision", "source_info_sha256",
                       "episodes", "frames", "fps", "data_config", "cameras",
                       "state_dim", "action_dim", "action_representation",
                       "evaluation_prompt", "training_prompts")
    for item in selected:
        path = Path(item["path"])
        for required in ("info.json", "stats.json", "tasks.jsonl", "episodes.jsonl", "video_offsets.json", "conversion.json"):
            if not (path / "meta" / required).is_file():
                raise ValueError(f"Converted dataset is incomplete: {path / 'meta' / required}")
        actual = read_json(path / "meta/conversion.json")
        mismatches = [field for field in contract_fields if actual.get(field) != item.get(field)]
        if mismatches:
            raise ValueError(f"Converted dataset differs from pinned contract for {item['task']}: {mismatches}")
        info = read_json(path / "meta/info.json")
        if (info.get("total_frames") != item["frames"] or info.get("total_episodes") != item["episodes"]
                or info.get("features", {}).get("action", {}).get("shape") != [item["action_dim"]]
                or info.get("features", {}).get("state_native", {}).get("shape") != [item["state_dim"]]):
            raise ValueError(f"Converted dataset metadata dimensions/counts differ: {path}")
    return {"status": "source_and_dataset_metadata_paths_valid",
            "weight_files": "all_sizes_and_sha256_checked",
            "data_contract": "each_task_conversion_record_checked", "sample_decoding": False}
