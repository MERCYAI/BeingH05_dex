"""Fixed training-data probes of open-loop H16 actions; never a success rate.

One checkpoint/model load, one observation per forward, task-specific training
statistics, and identical per-sample flow seeds across checkpoints. Only native
22/44 action slots are scored. Raw normalized predictions are captured before
unnormalization, preserving errors in constant training dimensions. Tail padding
is excluded from every metric. TensorBoard publication belongs to the watcher.
"""
import argparse
from collections import OrderedDict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

TASKS = ("bimanual_assembly", "bimanual_hanoi", "bimanual_microwave_cook",
         "bimanual_photograph", "bimanual_unlock_ipad", "click_mouse",
         "fold_glasses", "hammer_nail", "pick_bucket", "pinch_tongs", "water_plant")
HORIZON = 16


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sample_seed(seed, sample_id):
    # Checkpoint identity is deliberately absent: compare the same flow noise.
    digest = hashlib.sha256(f"{seed}\0{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def validate_samples(manifest):
    if (manifest.get("schema_version") != 1 or manifest.get("benchmark") != "dexjoco"
            or manifest.get("action_horizon") != HORIZON
            or manifest.get("action_offsets") != list(range(HORIZON))):
        raise ValueError("Probe manifest must specify DexJoCo H16 with action offsets 0..15")
    if type(manifest.get("seed")) is not int:
        raise ValueError("Probe manifest must declare an integer seed")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Probe manifest has no samples")
    ids, anchors, episodes = set(), set(), {}
    for sample in samples:
        task = sample.get("task")
        identifier = sample.get("sample_id")
        if (not isinstance(identifier, str) or not identifier or identifier in ids
                or task not in TASKS):
            raise ValueError("Probe sample IDs must be nonempty/unique and tasks must be original DexJoCo tasks")
        if (sample.get("probe_set") != "train_probe" or sample.get("data_regime") != "rand_obj"
                or sample.get("normalization_variant") != "rand_obj__" + task):
            raise ValueError("This evaluator accepts only explicitly labeled rand_obj training probes")
        for key in ("episode_index", "frame_index", "episode_length"):
            if type(sample.get(key)) is not int or sample[key] < (1 if key == "episode_length" else 0):
                raise ValueError(f"Invalid {key} for {identifier}")
        if sample["frame_index"] >= sample["episode_length"]:
            raise ValueError(f"Frame lies outside episode: {identifier}")
        anchor = (task, sample["episode_index"], sample["frame_index"])
        if anchor in anchors:
            raise ValueError(f"Duplicate evaluation anchor: {anchor}")
        ids.add(identifier)
        anchors.add(anchor)
        record = episodes.setdefault((task, sample["episode_index"]),
            {"length": sample["episode_length"], "frames": []})
        if record["length"] != sample["episode_length"]:
            raise ValueError(f"Conflicting episode lengths for {identifier}")
        record["frames"].append(sample["frame_index"])
    if {sample["task"] for sample in samples} != set(TASKS):
        raise ValueError("The fixed manifest must cover all 11 original tasks, including for smoke selection")
    if set(episodes) != {(task, episode) for task in TASKS for episode in range(100)}:
        raise ValueError("The fixed probe manifest must cover all 1100 training episodes")
    for key, record in episodes.items():
        expected = np.unique(np.rint(np.linspace(0, max(record["length"] - HORIZON, 0), 4)).astype(int)).tolist()
        if sorted(record["frames"]) != expected:
            raise ValueError(f"Expected four uniformly spaced/deduplicated anchors for {key}")
    if (manifest.get("sample_count") != len(samples) or manifest.get("episode_count") != 1100
            or manifest.get("samples_per_episode_requested") != 4):
        raise ValueError("Fixed manifest counters differ from the complete four-anchor protocol")
    return samples


def select_samples(samples, entries, maximum):
    ordered = sorted(samples, key=lambda item: (item["task"], item["episode_index"], item["frame_index"]))
    if maximum is None:
        return ordered
    if maximum < 1:
        raise ValueError("--max-samples must be positive")
    by_task = OrderedDict()
    for sample in ordered:
        by_task.setdefault(sample["task"], []).append(sample)
    # A 2-sample smoke exercises both layouts; 11 samples cover every task.
    task_order = []
    for robot_type in ("single_arm", "dual_arm"):
        candidate = next((task for task in by_task if entries[task]["robot_type"] == robot_type), None)
        if candidate is not None:
            task_order.append(candidate)
    task_order += [task for task in by_task if task not in task_order]
    selected = []
    index = 0
    while len(selected) < min(maximum, len(ordered)):
        for task in task_order:
            if index < len(by_task[task]):
                selected.append(by_task[task][index])
                if len(selected) == min(maximum, len(ordered)):
                    break
        index += 1
    return selected


def valid_horizon(frame, length):
    indices = frame + np.arange(HORIZON)
    return np.clip(indices, 0, length - 1), indices < length


def metric_sums(normalized_prediction, normalized_target, native_prediction, native_target, valid, robot_type):
    from scipy.spatial.transform import Rotation
    if robot_type not in ("single_arm", "dual_arm"):
        raise ValueError("Unknown native robot layout")
    dimension = 44 if robot_type == "dual_arm" else 22
    arrays = (normalized_prediction, normalized_target, native_prediction, native_target)
    if any(np.asarray(value).shape != (HORIZON, dimension) for value in arrays):
        raise ValueError("Metric arrays must have exact H16 native action shape")
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != (HORIZON,) or not valid.any():
        raise ValueError("Metric horizon mask is empty or malformed")
    if any(not np.isfinite(value[valid]).all() for value in arrays):
        raise ValueError("Nonfinite active prediction or ground-truth action")
    p, t = np.asarray(native_prediction)[valid], np.asarray(native_target)[valid]
    normalized_error = np.asarray(normalized_prediction)[valid] - np.asarray(normalized_target)[valid]
    offsets = (0, 22) if robot_type == "dual_arm" else (0,)
    translations = np.concatenate([p[:, offset:offset + 3] - t[:, offset:offset + 3] for offset in offsets])
    hands = np.concatenate([p[:, offset + 6:offset + 22] - t[:, offset + 6:offset + 22] for offset in offsets])
    angles = np.concatenate([(Rotation.from_rotvec(t[:, offset + 3:offset + 6]).inv()
              * Rotation.from_rotvec(p[:, offset + 3:offset + 6])).magnitude() for offset in offsets])
    distances = np.linalg.norm(translations, axis=1)
    return {
        "normalized_abs": float(np.abs(normalized_error).sum()),
        "normalized_sq": float(np.square(normalized_error).sum()), "normalized_count": int(normalized_error.size),
        "translation_abs": float(np.abs(translations).sum()), "translation_sq": float(np.square(translations).sum()),
        "translation_count": int(translations.size), "position_sum": float(distances.sum()),
        "position_sq": float(np.square(distances).sum()), "position_count": int(distances.size),
        "rotation_sum": float(angles.sum()), "rotation_sq": float(np.square(angles).sum()), "rotation_count": int(angles.size),
        "hand_abs": float(np.abs(hands).sum()), "hand_sq": float(np.square(hands).sum()), "hand_count": int(hands.size),
    }


def add_sums(total, values):
    for key, value in values.items():
        total[key] = total.get(key, 0) + value


def summarize(values):
    return {
        "normalized": {"mse": values["normalized_sq"] / values["normalized_count"],
            "mae": values["normalized_abs"] / values["normalized_count"], "count": values["normalized_count"]},
        "translation": {"mse_m2": values["translation_sq"] / values["translation_count"],
            "mae_m": values["translation_abs"] / values["translation_count"], "count": values["translation_count"],
            "l2_mean_m": values["position_sum"] / values["position_count"],
            "l2_rmse_m": math.sqrt(values["position_sq"] / values["position_count"]), "position_count": values["position_count"]},
        "rotation": {"mean_rad": values["rotation_sum"] / values["rotation_count"],
            "rmse_rad": math.sqrt(values["rotation_sq"] / values["rotation_count"]), "count": values["rotation_count"]},
        "hand": {"mse_rad2": values["hand_sq"] / values["hand_count"],
            "mae_rad": values["hand_abs"] / values["hand_count"], "count": values["hand_count"]},
    }


def macro_average(per_task):
    result = {"task_count": len(per_task)}
    for group in ("normalized", "translation", "rotation", "hand"):
        first = next(iter(per_task.values()))[group]
        result[group] = {metric: float(np.mean([value[group][metric] for value in per_task.values()]))
                         for metric in first if not metric.endswith("count")}
    return result


class ProbeReader:
    """Read immutable converted tables and the training loader's exact decoder."""
    def __init__(self, entries, episode_files):
        self.entries = entries
        self.metadata = {}
        self.episode_files = {}
        for item in episode_files:
            key = (item["task"], item["episode_index"])
            if key in self.episode_files or item.get("data_regime", "rand_obj") != "rand_obj":
                raise ValueError("Duplicate/mismatched fixed episode file")
            self.episode_files[key] = item
        self.cached_key, self.cached_table = None, None
        self.verified_files = {}

    def read(self, sample, spec):
        import pandas as pd
        from dexjoco_training.video import get_frames_pyav
        task, episode = sample["task"], sample["episode_index"]
        root = Path(self.entries[task]["path"]).resolve()
        if task not in self.metadata:
            conversion_path = root / "meta/conversion.json"
            conversion = json.loads(conversion_path.read_text())
            if (conversion.get("complete") is not True or conversion.get("format") != "dexjoco_beingh_v21_shared_video_v1"
                    or conversion.get("task") != task or conversion.get("regime") != "rand_obj"
                    or conversion.get("robot_type") != spec["robot_type"]):
                raise ValueError(f"Invalid completed dataset conversion for {task}")
            info = json.loads((root / "meta/info.json").read_text())
            tasks = {int(item["task_index"]): item["task"] for item in
                     (json.loads(line) for line in (root / "meta/tasks.jsonl").read_text().splitlines() if line.strip())}
            self.metadata[task] = {"info": info, "tasks": tasks, "conversion_sha256": sha256(conversion_path)}
        info = self.metadata[task]["info"]
        chunk = episode // int(info["chunks_size"])
        path = root / info["data_path"].format(episode_chunk=chunk, episode_index=episode)
        identity = self.episode_files.get((task, episode))
        if (identity is None or Path(identity["path"]).resolve() != path.resolve()
                or identity["episode_length"] != sample["episode_length"]):
            raise ValueError(f"Missing/mismatched immutable episode file for {task}/{episode}")
        if self.cached_key != (task, episode):
            raw = path.read_bytes()
            actual_sha = hashlib.sha256(raw).hexdigest()
            if actual_sha != identity["sha256"]:
                raise ValueError(f"Fixed probe episode checksum mismatch: {path}")
            # Decode the exact bytes whose identity was checked, not a second
            # filesystem read that could observe a concurrently replaced file.
            table = pd.read_parquet(io.BytesIO(raw))
            if (len(table) != sample["episode_length"]
                    or not np.array_equal(table["frame_index"].to_numpy(), np.arange(len(table)))
                    or not np.all(table["episode_index"].to_numpy() == episode)):
                raise ValueError(f"Episode length/index mismatch: {path}")
            self.cached_key, self.cached_table = (task, episode), table
            self.verified_files[str(path)] = actual_sha
        table, frame = self.cached_table, sample["frame_index"]
        row = table.iloc[frame]
        state = np.asarray(row["state_native"], dtype=np.float32)
        if state.shape != (spec["policy_dim"],) or not np.isfinite(state).all():
            raise ValueError(f"Malformed native state for {sample['sample_id']}")
        observation = {"state." + name: state[None, start:end].copy() for name, (start, end), _ in spec["components"]}
        for camera in spec["camera_keys"]:
            video = root / info["video_path"].format(episode_chunk=chunk, episode_index=episode,
                    video_key="observation.images." + camera)
            image = get_frames_pyav(video, [float(row["video_timestamp." + camera])])[0]
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Malformed camera frame: {camera}")
            observation["video." + camera] = image[None]
        prompt = self.metadata[task]["tasks"][int(row["task_index"])]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Missing row-specific training instruction")
        observation["language.instruction"] = [prompt]
        indices, valid = valid_horizon(frame, len(table))
        target = np.stack(table["action"].iloc[indices]).astype(np.float32)
        if target.shape != (HORIZON, spec["policy_dim"]) or not np.isfinite(target).all():
            raise ValueError(f"Malformed future action target for {sample['sample_id']}")
        return observation, target, valid


def switch_task(policy, artifact, robot_type, variant):
    from configs.data_config import DATA_CONFIG_MAP
    from dexjoco_beingh.contract import layout
    spec = layout(robot_type)
    model_identity = id(policy.model)
    policy.data_config_name = spec["data_config"]
    policy.data_config = DATA_CONFIG_MAP[spec["data_config"]](embodiment_tag=policy.embodiment_tag,
        use_fixed_view=False, max_view_num=-1, obs_indices=[0], action_indices=list(range(HORIZON)))
    policy.unified_mapping = policy.data_config.UNIFIED_MAPPING
    policy._modality_transform = policy.data_config.get_transforms()
    policy._modality_transform.eval()
    policy.language_key = policy.data_config.LANGUAGE_KEYS[0]
    policy.num_images = len(policy.data_config.VIDEO_KEYS)
    policy.metadata_variant = variant
    policy.stats_selection_mode = "task"
    policy._load_metadata(Path(artifact["checkpoint"]))
    if policy.stats_source != "variant:" + variant or id(policy.model) != model_identity:
        raise ValueError("Task switch did not preserve model/select exact task statistics")
    return spec


def infer_once(policy, observation, target, spec, seed):
    import torch
    from dexjoco_beingh.adapter import convert_action
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    captured = []
    original = policy.model.get_action

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        # Capture before inverse min_max, whose constant dimensions lose their
        # normalized prediction. Do not score the 200-dimensional padding.
        prediction = result["action_pred"].detach().float().cpu().numpy()
        if prediction.size != HORIZON * policy.model.unified_action_dim:
            raise ValueError("Policy violated batch-one H16 model output contract")
        prediction = prediction.reshape(HORIZON, policy.model.unified_action_dim)
        captured.append(np.concatenate([prediction[:, start:end] for key, (start, end)
                        in spec["unified_mapping"].items() if key.startswith("action.")], axis=-1))
        return result

    policy.model.get_action = capture
    try:
        with torch.inference_mode():
            result = policy.get_action(observation)
    finally:
        policy.model.get_action = original
    if len(captured) != 1:
        raise ValueError("Expected exactly one model forward per probe observation")
    native = convert_action(result, spec["robot_type"], HORIZON)
    ground_truth = {"action." + name: target[None, :, start:end].copy()
                    for name, (start, end), _ in spec["components"]}
    transformed = policy._modality_transform(ground_truth)
    normalized_target = np.concatenate([transformed["action." + name].detach().cpu().numpy()[0]
                                      for name, _, _ in spec["components"]], axis=-1)
    return captured[0].astype(np.float64), normalized_target.astype(np.float64), native.astype(np.float64)


def gpu_setup(device, limit_gib):
    import torch
    if device != "cuda:0":
        raise ValueError("Use --device cuda:0 and expose exactly one authorized physical GPU")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in ("0", "1", "2", "3"):
        raise ValueError("CUDA_VISIBLE_DEVICES must be exactly one of 0,1,2,3 for the shared-GPU evaluator")
    torch.cuda.set_device(0)
    capacity = torch.cuda.get_device_properties(0).total_memory
    limit_bytes = int(limit_gib * 2**30)
    if not 0 < limit_bytes <= capacity:
        raise ValueError("GPU allocator limit must be positive and no larger than device memory")
    torch.cuda.set_per_process_memory_fraction(limit_bytes / capacity, 0)
    torch.cuda.reset_peak_memory_stats(0)
    return {"physical_gpu": int(visible), "device": device, "allocator_limit_gib": limit_gib,
            "device_total_gib": capacity / 2**30,
            "limit_scope": "PyTorch allocator; driver/context memory is additional"}


def run(args, report):
    import torch
    from dexjoco_beingh import data_config
    from dexjoco_beingh.checkpoint import validate_checkpoint
    from dexjoco_beingh.contract import EMBODIMENT_TAG, INSTRUCTION_TEMPLATE, layout
    from dexjoco_training.dataset import build_dexjoco_image_transform
    from BeingH.inference.beingh_policy import BeingHPolicy

    fixed = json.loads(args.samples.read_text())
    samples = validate_samples(fixed)
    dataset_hash = sha256(args.dataset_manifest)
    if fixed.get("source_dataset_manifest_sha256") != dataset_hash:
        raise ValueError("Converted dataset manifest differs from the fixed probe manifest")
    manifest = json.loads(args.dataset_manifest.read_text())
    entries = {}
    for entry in manifest["datasets"]:
        if entry["regime"] == "rand_obj":
            if entry["task"] in entries:
                raise ValueError("Duplicate task in converted dataset manifest")
            entries[entry["task"]] = entry
    if set(entries) != set(TASKS):
        raise ValueError("Converted dataset manifest must provide all 11 rand_obj tasks")
    selected = select_samples(samples, entries, args.max_samples)
    artifacts = {task: validate_checkpoint(args.checkpoint, entries[task]["robot_type"], "dexjoco", "rand_obj__" + task)
                 for task in {sample["task"] for sample in selected}}
    contracts = [artifact["manifest"] for artifact in artifacts.values()]
    steps = {contract.get("training_steps") for contract in contracts}
    if len(steps) != 1 or type(next(iter(steps))) is not int or next(iter(steps)) <= 0:
        raise ValueError("A genuinely trained checkpoint with completed training_steps is required")
    report.update(training_steps=next(iter(steps)), probe_manifest_sha256=sha256(args.samples),
        dataset_manifest_sha256=dataset_hash, expected_sample_count=len(samples), selected_sample_count=len(selected),
        checkpoint_metadata_sha256=sha256(args.checkpoint / "dexjoco_metadata.json"),
        checkpoint_contract_sha256=sha256(args.checkpoint / "dexjoco_contract.json"),
        flow_seed_rule="first_4_bytes_big_endian_sha256(manifest_seed + NUL + sample_id)", manifest_seed=fixed["seed"])
    report["gpu"] = gpu_setup(args.device, args.gpu_memory_limit_gib)
    data_config.register()
    first = selected[0]
    spec = layout(entries[first["task"]]["robot_type"])
    policy = BeingHPolicy(model_path=str(args.checkpoint), data_config_name=spec["data_config"],
        dataset_name="dexjoco", embodiment_tag=EMBODIMENT_TAG, instruction_template=INSTRUCTION_TEMPLATE,
        device=args.device, metadata_variant=first["normalization_variant"], stats_selection_mode="task",
        num_inference_timesteps=args.num_inference_timesteps, enable_rtc=False)
    report["model_load_count"] = 1
    report["model_parameter_gib"] = sum(parameter.numel() * parameter.element_size()
                                         for parameter in policy.model.parameters()) / 2**30
    report["model_parameter_dtypes"] = sorted({str(parameter.dtype) for parameter in policy.model.parameters()})
    if policy.action_chunk_length != HORIZON:
        raise ValueError("Expected model action_chunk_length=16")
    policy.image_transform = build_dexjoco_image_transform(is_train=False, image_size=policy.model.config.force_image_size)
    report["num_inference_timesteps"] = policy.model.config.num_inference_timesteps
    reader = ProbeReader(entries, fixed.get("episode_files", []))
    sums, first_sums, counts, per_sample = {}, {}, {}, []
    active_task = None
    started = time.monotonic()
    for index, sample in enumerate(selected):
        task = sample["task"]
        report["current_sample_id"] = sample["sample_id"]
        if active_task != task:
            spec = switch_task(policy, artifacts[task], entries[task]["robot_type"], sample["normalization_variant"])
            active_task = task
            stats = artifacts[task]["metadata"]["statistics"]["action"]
            constants = sum(sum(a == b for a, b in zip(stats[name]["min"], stats[name]["max"]))
                            for name, _, _ in spec["components"])
            counts.setdefault(task, {"samples": 0, "valid_horizon_steps": 0,
                "masked_padding_steps": 0, "native_action_dim": spec["policy_dim"],
                "constant_action_dims": constants, "normalization_variant": sample["normalization_variant"],
                "robot_type": spec["robot_type"]})
            sums.setdefault(task, {})
            first_sums.setdefault(task, {})
            print(json.dumps({"event": "task_selected", "task": task,
                "metadata_variant": sample["normalization_variant"], "completed_samples": index}), flush=True)
        observation, target, valid = reader.read(sample, spec)
        seed = sample_seed(fixed["seed"], sample["sample_id"])
        inference_start = time.monotonic()
        normalized, normalized_target, native = infer_once(policy, observation, target, spec, seed)
        elapsed = time.monotonic() - inference_start
        values = metric_sums(normalized, normalized_target, native, target.astype(np.float64), valid, spec["robot_type"])
        first_valid = np.zeros(HORIZON, dtype=bool)
        first_valid[0] = True
        first_values = metric_sums(normalized, normalized_target, native, target.astype(np.float64), first_valid, spec["robot_type"])
        add_sums(sums[task], values)
        add_sums(first_sums[task], first_values)
        counts[task]["samples"] += 1
        counts[task]["valid_horizon_steps"] += int(valid.sum())
        counts[task]["masked_padding_steps"] += int((~valid).sum())
        per_sample.append({"sample_id": sample["sample_id"], "seed": seed, "valid_horizon_steps": int(valid.sum()),
            "inference_seconds": elapsed, "normalized": summarize(values)["normalized"]})
        report["sample_count"] = index + 1
        if (index + 1) % 100 == 0 or index + 1 == len(selected):
            progress = {"event": "progress", "completed_samples": index + 1, "selected_samples": len(selected),
                "task": task, "elapsed_seconds": time.monotonic() - started,
                "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 2**30,
                "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved(0) / 2**30}
            print(json.dumps(progress), flush=True)
            if args.progress:
                write_json(args.progress, progress)
    per_task = {task: {**summarize(sums[task]), **counts[task], "first_step": summarize(first_sums[task])}
                for task in sorted(sums)}
    macro = macro_average(per_task)
    macro["first_step"] = macro_average({task: item["first_step"] for task, item in per_task.items()})
    report.update(status="complete", sample_count=len(selected), per_task=per_task, macro=macro,
        per_sample=per_sample, verified_episode_files=reader.verified_files,
        verified_conversion_sha256={task: value["conversion_sha256"] for task, value in reader.metadata.items()},
        eligible_for_tensorboard=(args.max_samples is None and len(selected) == len(samples) and set(per_task) == set(TASKS)))
    report["gpu"].update(peak_allocated_gib=torch.cuda.max_memory_allocated(0) / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved(0) / 2**30)
    report.pop("current_sample_id", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-memory-limit-gib", type=float, default=6)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--num-inference-timesteps", type=int)
    args = parser.parse_args()
    if not math.isfinite(args.gpu_memory_limit_gib) or args.gpu_memory_limit_gib <= 0:
        parser.error("--gpu-memory-limit-gib must be finite and positive")
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    if args.num_inference_timesteps is not None and args.num_inference_timesteps < 1:
        parser.error("--num-inference-timesteps must be positive")
    args.checkpoint = args.checkpoint.resolve()
    started = time.monotonic()
    report = {"schema_version": 1, "status": "running", "evaluation_kind": "open_loop_action_prediction",
        "evaluator_sha256": sha256(Path(__file__)),
        "probe_set": "train_probe", "held_out": False, "training_data_overlap": "known_training_trajectories",
        "success_rate_measured": False, "simulator_rollout": False,
        "checkpoint": str(args.checkpoint), "batch_size": 1, "action_horizon": HORIZON,
        "flow_draws_per_sample": 1,
        "action_offsets": list(range(HORIZON)), "is_smoke": args.max_samples is not None,
        "eligible_for_tensorboard": False, "sample_count": 0, "started_at_unix": time.time(),
        "metric_protocol": {"normalized": "raw flow output versus training min_max transformed target; no clamp; constant dimensions retained",
            "native": "absolute xyz (m), SO3 geodesic orientation (rad), Allegro joint coordinates (rad)",
            "padding": "exclude t+k >= episode_length from all metrics",
            "dimension_mask": "only native 22/44 slots; unified unused dimensions excluded",
            "aggregation": "per-task sums / valid scalar counts; macro equal weight per task",
            "first_step": "separate metrics for action[t], in addition to full valid H16 chunk"}}
    code = 0
    try:
        run(args, report)
    except Exception as exc:
        report.update(status="failed", eligible_for_tensorboard=False,
            error_type=type(exc).__name__, error=str(exc))
        traceback.print_exc()
        code = 1
    finally:
        torch = sys.modules.get("torch")
        if "gpu" in report and torch is not None and torch.cuda.is_initialized():
            report["gpu"].update(peak_allocated_gib=torch.cuda.max_memory_allocated(0) / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved(0) / 2**30)
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output, report)
    print(json.dumps({"event": "finished", "status": report["status"], "output": str(args.output),
        "sample_count": report["sample_count"], "eligible_for_tensorboard": report["eligible_for_tensorboard"]}), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
