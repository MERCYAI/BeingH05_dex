"""Prepare Being-H05 episode tables from the official original DexJoCo v3 data.

Run in the isolated model environment with project root on PYTHONPATH:
python -m dexjoco_training.converter --source datasets/lerobot \
  --output datasets/beingh_v21 --dexjoco-repo src/dexjoco

Original source files are read-only. Videos are linked without re-encoding,
camera-specific timestamps preserve v3 offsets, and statistics are computed
from all actual training frames. Use DexJoCoLeRobotIterableDataset to read the
result; the ordinary v2 loader would ignore camera-specific video offsets.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
import yaml

from dexjoco_beingh.contract import layout

FORMAT = "dexjoco_beingh_v21_shared_video_v1"
SOURCE_REPO = "DexJoCo/DexJoCo-Datasets-LeRobot"
SOURCE_REVISION = "5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3"
REGIME_DIRS = {"rand_obj": "dexjoco_lerobot_datasets", "rand_full": "dexjoco_lerobot_datasets_rand_full"}
TASKS = ["bimanual_assembly", "bimanual_hanoi", "bimanual_microwave_cook",
         "bimanual_photograph", "bimanual_unlock_ipad", "click_mouse", "fold_glasses",
         "hammer_nail", "pick_bucket", "pinch_tongs", "water_plant"]


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def jsonl_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    temp.replace(path)


def state_to_native(states, robot_type):
    states = np.asarray(states, dtype=np.float64)
    expected = 46 if robot_type == "dual_arm" else 23
    if states.ndim != 2 or states.shape[1] != expected or not np.isfinite(states).all():
        raise ValueError(f"Expected finite proprioceptive states (N,{expected}), got {states.shape}")
    arm_offsets = [0, 7] if robot_type == "dual_arm" else [0]
    converted_arms = []
    for start in arm_offsets:
        quat = states[:, start + 3:start + 7]
        norms = np.linalg.norm(quat, axis=-1)
        if np.any(np.abs(norms - 1) > 1e-3):
            raise ValueError("State quaternion is not normalized wxyz; wrong data convention")
        rotvec = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_rotvec()
        converted_arms.append(np.concatenate([states[:, start:start + 3], rotvec], axis=-1))
    if robot_type == "dual_arm":
        return np.concatenate([converted_arms[0], states[:, 14:30], converted_arms[1], states[:, 30:46]], axis=-1).astype(np.float32)
    return np.concatenate([converted_arms[0], states[:, 7:23]], axis=-1).astype(np.float32)


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Statistics require nonempty finite matrix")
    return {"min": values.min(0).tolist(), "max": values.max(0).tolist(),
            "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
            "q01": np.quantile(values, 0.01, axis=0).tolist(),
            "q99": np.quantile(values, 0.99, axis=0).tolist(), "count": [len(values)]}


def link_video(source, target, mode):
    source = Path(source).resolve()
    target = Path(target)
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(f"Missing/empty source video: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if not target.exists() or not os.path.samefile(source, target):
            raise FileExistsError(f"Existing video link points to another source: {target}")
        return
    if mode == "hardlink":
        os.link(source, target)
    else:
        target.symlink_to(os.path.relpath(source, target.parent))


def read_tasks(path):
    table = pq.read_table(path)
    rows = table.to_pylist()
    tasks = []
    for row in rows:
        index = row.get("task_index")
        text = row.get("task", row.get("__index_level_0__"))
        if index is None or not isinstance(text, str):
            raise ValueError(f"Unexpected tasks parquet row: {row}")
        tasks.append({"task_index": int(index), "task": text})
    return tasks


def convert_task(source, destination, config_path, regime, revision, link_mode):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    config = yaml.safe_load(Path(config_path).read_text())
    robot_type, task = config["robot_type"], config["env_name"]
    spec = layout(robot_type)
    info_path = source / "meta/info.json"
    original_info = json.loads(info_path.read_text())
    if original_info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected original LeRobot v3.0 data: {source}")
    info_sha = hashlib.sha256(info_path.read_bytes()).hexdigest()
    completed_path = destination / "meta/conversion.json"
    if completed_path.is_file():
        completed = json.loads(completed_path.read_text())
        if (completed.get("format") == FORMAT and completed.get("complete") is True
                and completed.get("source_info_sha256") == info_sha
                and completed.get("source_revision") == revision
                and completed.get("source_path") == str(source)):
            for filename in ("info.json", "stats.json", "tasks.jsonl", "episodes.jsonl", "video_offsets.json"):
                if not (destination / "meta" / filename).is_file():
                    raise FileNotFoundError(f"Missing completed conversion metadata: {filename}")
            saved_episodes = [json.loads(line) for line in (destination / "meta/episodes.jsonl").read_text().splitlines()]
            if len(saved_episodes) != completed["episodes"]:
                raise ValueError("Completed conversion episode index is damaged")
            for episode in saved_episodes:
                index = episode["episode_index"]
                parquet = destination / "data" / f"chunk-{index // 1000:03d}" / f"episode_{index:06d}.parquet"
                if not parquet.is_file():
                    raise FileNotFoundError(f"Missing converted episode: {parquet}")
                for camera in spec["camera_keys"]:
                    video = destination / "videos" / ("observation.images." + camera) / f"chunk-{index // 1000:03d}" / f"episode_{index:06d}.mp4"
                    if not video.is_file():
                        raise FileNotFoundError(f"Missing/broken converted video link: {video}")
            return completed
        raise FileExistsError(f"Existing conversion has a different source/version: {destination}")

    fps = float(original_info["fps"])
    source_camera_keys = {name: "observation.images." + config["camera_mapping"][name]
                          for name in spec["camera_keys"]}
    for camera, key in source_camera_keys.items():
        if key not in original_info["features"]:
            raise ValueError(f"Expected official camera column {key}, available {list(original_info['features'])}")
    original_action_dim = original_info["features"]["action"]["shape"][0]
    original_state_dim = original_info["features"]["observation.state"]["shape"][0]
    action_dim = 44 if robot_type == "dual_arm" else 22
    state_dim = 46 if robot_type == "dual_arm" else 23
    if (original_action_dim, original_state_dim) != (action_dim, state_dim):
        raise ValueError(f"Unexpected native action/state dimensions {(original_action_dim, original_state_dim)}")
    tasks = read_tasks(source / "meta/tasks.parquet")
    task_texts = {row["task_index"]: row["task"] for row in tasks}
    episode_files = sorted((source / "meta/episodes").glob("**/*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"No v3 episode index: {source}")
    episode_records = [row for path in episode_files for row in pq.read_table(path).to_pylist()]
    episode_records.sort(key=lambda row: int(row["episode_index"]))
    if len(episode_records) != original_info["total_episodes"]:
        raise ValueError("Episode index count differs from meta/info.json")
    all_states, all_actions, episode_rows, video_offsets = [], [], [], []
    current_data_path, current_data = None, None
    frame_count = 0
    for episode in episode_records:
        episode_index = int(episode["episode_index"])
        data_relative = original_info["data_path"].format(
            chunk_index=int(episode["data/chunk_index"]), file_index=int(episode["data/file_index"]))
        data_path = source / data_relative
        if current_data_path != data_path:
            current_data = pq.read_table(data_path).to_pandas()
            current_data_path = data_path
        frame = current_data.loc[current_data["episode_index"] == episode_index].copy()
        frame = frame.sort_values("frame_index").reset_index(drop=True)
        length = int(episode["length"])
        if len(frame) != length or not np.array_equal(frame["frame_index"].to_numpy(), np.arange(length)):
            raise ValueError(f"Episode {episode_index} frame count/index mismatch")
        if not len(frame):
            raise ValueError(f"Empty episode {episode_index}")
        timestamp = frame["timestamp"].to_numpy(dtype=np.float64)
        if not np.allclose(timestamp, np.arange(length) / fps, atol=2e-4):
            raise ValueError(f"Unexpected episode-relative timestamps in episode {episode_index}")
        states = state_to_native(np.stack(frame["observation.state"].values), robot_type)
        actions = np.stack(frame["action"].values).astype(np.float32)
        if actions.shape != (length, action_dim) or not np.isfinite(actions).all():
            raise ValueError(f"Malformed action matrix in episode {episode_index}")
        for slc in ([slice(3, 6), slice(25, 28)] if robot_type == "dual_arm" else [slice(3, 6)]):
            if np.any(np.linalg.norm(actions[:, slc], axis=-1) > np.pi + 1e-3):
                raise ValueError("Action orientation is not a principal rotation vector")
        output_columns = {name: frame[name].to_numpy() for name in
                          ("timestamp", "frame_index", "episode_index", "index", "task_index")}
        output_columns["state_native"] = pa.array(states.tolist(), type=pa.list_(pa.float32(), action_dim))
        output_columns["action"] = pa.array(actions.tolist(), type=pa.list_(pa.float32(), action_dim))
        episode_video = {"episode_index": episode_index, "cameras": {}}
        for camera, source_key in source_camera_keys.items():
            prefix = "videos/" + source_key
            start = float(episode[prefix + "/from_timestamp"])
            end = float(episode[prefix + "/to_timestamp"])
            if not (math.isfinite(start) and math.isfinite(end) and start >= 0 and end > start):
                raise ValueError(f"Invalid source video interval for {camera}/{episode_index}")
            if not math.isclose(end - start, length / fps, abs_tol=max(1 / fps + 1e-3, 1e-3)):
                raise ValueError(f"Source video interval and frame count differ for {camera}/{episode_index}")
            relative_video = original_info["video_path"].format(
                video_key=source_key, chunk_index=int(episode[prefix + "/chunk_index"]),
                file_index=int(episode[prefix + "/file_index"]))
            output_video = destination / "videos" / ("observation.images." + camera) / f"chunk-{episode_index // 1000:03d}" / f"episode_{episode_index:06d}.mp4"
            link_video(source / relative_video, output_video, link_mode)
            output_columns["video_timestamp." + camera] = timestamp + start
            episode_video["cameras"][camera] = {"source": relative_video, "start": start, "end": end}
        output_path = destination / "data" / f"chunk-{episode_index // 1000:03d}" / f"episode_{episode_index:06d}.parquet"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp = output_path.with_suffix(".parquet.tmp")
        pq.write_table(pa.table(output_columns), temp, compression="zstd")
        temp.replace(output_path)
        used_tasks = sorted(set(int(x) for x in frame["task_index"]))
        episode_rows.append({"episode_index": episode_index, "tasks": [task_texts[i] for i in used_tasks], "length": length})
        video_offsets.append(episode_video)
        all_states.append(states)
        all_actions.append(actions)
        frame_count += length
    if frame_count != int(original_info["total_frames"]):
        raise ValueError("Converted frame count differs from source total_frames")
    features = {name: copy.deepcopy(original_info["features"][name]) for name in
                ("timestamp", "frame_index", "episode_index", "index", "task_index", "action")}
    features["state_native"] = {"dtype": "float32", "shape": [action_dim]}
    for camera, original_key in source_camera_keys.items():
        features["observation.images." + camera] = copy.deepcopy(original_info["features"][original_key])
        features["video_timestamp." + camera] = {"dtype": "float64", "shape": [1]}
    info = {"codebase_version": "v2.1", "robot_type": "franka_allegro_" + robot_type,
            "total_episodes": len(episode_rows), "total_frames": frame_count,
            "total_tasks": len(tasks), "total_videos": len(episode_rows) * len(source_camera_keys),
            "total_chunks": math.ceil(len(episode_rows) / 1000), "chunks_size": 1000,
            "fps": original_info["fps"], "splits": original_info.get("splits", {}),
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/{video_key}/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.mp4",
            "features": features, "dexjoco_video_storage": "shared_v3_requires_camera_specific_timestamps"}
    json_write(destination / "meta/info.json", info)
    jsonl_write(destination / "meta/tasks.jsonl", tasks)
    jsonl_write(destination / "meta/episodes.jsonl", episode_rows)
    json_write(destination / "meta/stats.json", {
        "state_native": statistics(np.concatenate(all_states)),
        "action": statistics(np.concatenate(all_actions)),
    })
    json_write(destination / "meta/video_offsets.json", video_offsets)
    conversion = {"format": FORMAT, "complete": True, "task": task, "regime": regime,
                  "robot_type": robot_type, "path": str(destination), "source_path": str(source),
                  "source_repo": SOURCE_REPO, "source_revision": revision,
                  "source_info_sha256": info_sha, "episodes": len(episode_rows), "frames": frame_count,
                  "fps": fps, "data_config": spec["data_config"], "cameras": source_camera_keys,
                  "link_mode": link_mode, "state_dim": action_dim, "action_dim": action_dim,
                  "source_proprioception_dim": state_dim, "action_representation": "absolute_xyz_rotvec_native16_hand_joints",
                  "statistics": "exact population moments/min/max and linear q01/q99 over all source training frames",
                  "reader": "dexjoco_training.dataset.DexJoCoLeRobotIterableDataset",
                  "evaluation_prompt": config["prompt"], "training_prompts": list(task_texts.values())}
    json_write(completed_path, conversion)
    return conversion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dexjoco-repo", type=Path, required=True)
    parser.add_argument("--regimes", nargs="+", choices=tuple(REGIME_DIRS), default=list(REGIME_DIRS))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--link-mode", choices=("symlink", "hardlink"), default="symlink")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    started = time.time()
    for regime in args.regimes:
        for task in args.tasks:
            entry = convert_task(args.source / REGIME_DIRS[regime] / task,
                                 args.output / (regime + "__" + task),
                                 args.dexjoco_repo / "configs" / regime / (task + ".yaml"),
                                 regime, args.source_revision, args.link_mode)
            records.append(entry)
            print(f"{regime}/{task}: {entry['episodes']} episodes, {entry['frames']} frames ready", flush=True)
            json_write(args.output / "manifest.json", {"format": FORMAT,
                       "complete": len(records) == len(args.regimes) * len(args.tasks),
                       "source_repo": SOURCE_REPO, "source_revision": args.source_revision,
                       "datasets": records, "elapsed_seconds": round(time.time() - started, 2)})


if __name__ == "__main__":
    main()
