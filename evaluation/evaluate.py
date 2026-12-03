"""Evaluate Being-H05 with hand-only overlap blending floor 0.5.

Adapted from brave-eai/dexjoco commit 8d23b0fab23b17a58c4b55f3942e17013aaf8267,
dexjoco/dexjoco_openpi_client/eval_dexjoco_openpi.py (MIT).
Changes: configurable H/R, inference failure/timeout checks, structured results,
and model metadata preflight. This evaluation additionally raises the new
hand action weight to at least 0.5 during overlap; arm blending is unchanged. R is a nominal replan interval; async latency can
change the observed interval. It is not the action horizon or servo frequency.
"""

import multiprocessing as mp
import argparse
import hashlib
import json
import os
import random
import signal
import time
from collections import deque
from dataclasses import dataclass
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path
from queue import Empty
from typing import Literal

import imageio
import numpy as np
import yaml
from openpi_client import websocket_client_policy, msgpack_numpy
from websockets.sync.client import connect
from scipy.spatial.transform import Rotation as R

from dexjoco_openpi_client.dexjoco_openpi_env import DexJoCoOpenPIEnv

EVALUATION_PROTOCOL = {'id': 'async_h16_r4_flow4_handblend_floor05_v1', 'arm_overlap': 'upstream_linear_xyz_geodesic_rotation', 'hand_overlap': 'linear_with_new_weight_max_0.5_original_ramp', 'hand_new_weight_floor': 0.5, 'action_horizon': 16, 'replan_steps_nominal': 4, 'arm_flow_steps': 4, 'hand_flow_steps': 4, 'seed_rule': 'seed + task-local request index', 'historical_comparison_is_strictly_paired': False, 'success_rate_improvement_verified': False}
HAND_NEW_WEIGHT_FLOOR = 0.5

UPSTREAM_COMMIT = "8d23b0fab23b17a58c4b55f3942e17013aaf8267"


@dataclass
class Observation:
    obs: dict
    timestamp: int
    episode_id: int = 0


@dataclass
class Action:
    action: np.ndarray
    timestamp: int
    episode_id: int = 0


ActionChunk = Action


def validate_action_chunk(actions, horizon, action_dim):
    chunk = np.asarray(actions)
    if chunk.shape != (horizon, action_dim):
        raise ValueError(f"Expected actions shape {(horizon, action_dim)}, got {chunk.shape}")
    if not np.isfinite(chunk).all():
        raise ValueError("Policy returned nonfinite actions")
    return chunk


def validate_server_metadata(metadata, task, regime, robot_type, action_horizon):
    """Reject a different task's normalization/checkpoint before simulation."""
    if robot_type not in ("single_arm", "dual_arm") or metadata.get("evaluation_protocol") != EVALUATION_PROTOCOL:
        raise ValueError("Server does not match the single/dual-arm hand-blending evaluation protocol")
    expected_action_dim = 44 if robot_type == "dual_arm" else 22
    expected = {
        "action_horizon": action_horizon, "robot_type": robot_type,
        "action_dim": expected_action_dim,
    }
    for key, value in expected.items():
        if key not in metadata:
            raise ValueError(f"Policy server lacks required metadata key: {key}")
        if metadata[key] != value:
            raise ValueError(f"Policy server {key}={metadata[key]!r}, expected {value!r}")
    tasks = metadata.get("training_tasks")
    if tasks is None:
        tasks = [metadata.get("training_task")]
    if not isinstance(tasks, list) or task not in tasks:
        raise ValueError(f"Evaluation task {task!r} is absent from checkpoint training_tasks={tasks!r}")
    # A joint checkpoint still needs the selected task's normalization variant.
    # Checking only training_tasks would silently permit using another task's
    # statistics for the same robot dimensions.
    active_task = metadata.get("inference_task", metadata.get("training_task"))
    active_regime = metadata.get("inference_regime", metadata.get("training_regime"))
    if active_task != task or active_regime != regime:
        raise ValueError(
            f"Policy metadata is selected for {active_regime!r}/{active_task!r}; "
            f"evaluation requires {regime!r}/{task!r}")
    return expected_action_dim


def get_latest(q: mp.Queue):
    """Return the newest queued item and discard older buffered items."""
    latest = None
    try:
        while True:
            latest = q.get_nowait()
    except Empty:
        pass
    return latest


def _set_seed(seed: int):
    np.random.seed(seed)
    # torch.manual_seed(seed)
    random.seed(seed)
    # torch.cuda.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


def _interp_rotvec_geodesic(
    rotvec0: np.ndarray, rotvec1: np.ndarray, t: float
) -> np.ndarray:
    """Interpolate rotation vectors on SO(3) instead of component-wise lerp."""
    if t <= 0.0:
        return rotvec0.copy()
    if t >= 1.0:
        return rotvec1.copy()

    r0 = R.from_rotvec(rotvec0)
    r1 = R.from_rotvec(rotvec1)
    relative_rotvec = (r0.inv() * r1).as_rotvec()
    return (r0 * R.from_rotvec(relative_rotvec * t)).as_rotvec()


def _interp_single_arm_action(
    old_action: np.ndarray, new_action: np.ndarray, t: float
) -> np.ndarray:
    """Keep upstream arm interpolation; give new hand targets >=50% weight."""
    if old_action.shape != (22,) or new_action.shape != (22,):
        raise ValueError("This hand blending protocol requires single-arm 22D actions")
    interp_action = (1.0 - t) * old_action + t * new_action
    hand_t = max(HAND_NEW_WEIGHT_FLOOR, t)
    interp_action[6:22] = (1.0 - hand_t) * old_action[6:22] + hand_t * new_action[6:22]
    rotvec_slice = slice(3, 6)
    interp_action[rotvec_slice] = _interp_rotvec_geodesic(
        old_action[rotvec_slice], new_action[rotvec_slice], t
    ).astype(interp_action.dtype, copy=False)
    return interp_action


def _interp_dual_arm_action(
    old_action: np.ndarray, new_action: np.ndarray, t: float
) -> np.ndarray:
    """Preserve both arm blends; apply the same >=50% new weight to both hands."""
    if old_action.shape != (44,) or new_action.shape != (44,):
        raise ValueError("Dual-arm hand blending requires native 44D actions")
    interp_action = (1.0 - t) * old_action + t * new_action
    hand_t = max(HAND_NEW_WEIGHT_FLOOR, t)
    # dexjoco_beingh.contract.layout: right 22D action, then left 22D action.
    for hand_slice in (slice(6, 22), slice(28, 44)):
        interp_action[hand_slice] = (
            (1.0 - hand_t) * old_action[hand_slice] + hand_t * new_action[hand_slice]
        )
    right_rotvec_slice = slice(3, 6)
    left_rotvec_slice = slice(25, 28)
    interp_action[right_rotvec_slice] = _interp_rotvec_geodesic(
        old_action[right_rotvec_slice], new_action[right_rotvec_slice], t
    ).astype(interp_action.dtype, copy=False)
    interp_action[left_rotvec_slice] = _interp_rotvec_geodesic(
        old_action[left_rotvec_slice], new_action[left_rotvec_slice], t
    ).astype(interp_action.dtype, copy=False)
    return interp_action


def inference_process(
    obs_queue: mp.Queue,
    action_queue: mp.Queue,
    stop_event: MpEvent,
    port: int,
    inferencing_event: MpEvent,
    seed: int,
    host: str,
    action_horizon: int,
    action_dim: int,
):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _set_seed(seed)

    # Inference worker: receive observations and query the OpenPI policy server.
    client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)

    while not stop_event.is_set():
        obs: Observation | None = get_latest(obs_queue)
        if obs is None:
            stop_event.wait(0.01)
            continue

        result = client.infer(obs.obs)
        action_chunk = validate_action_chunk(result["actions"], action_horizon, action_dim)

        action_queue.put(ActionChunk(action=action_chunk, timestamp=obs.timestamp,
                                     episode_id=obs.episode_id))
        inferencing_event.clear()


def receive_actions(
    action_queue: mp.Queue,
    actions_buffer: deque,
    now_timestamp: int,
    dual_arm: bool,
    episode_id: int = 0,
):
    """Receive action chunks and merge them into a timestamped action buffer.

    now_timestamp has not been executed yet.
    """
    interp_action_fn = (
        _interp_dual_arm_action if dual_arm else _interp_single_arm_action
    )

    # Drop expired actions that are older than the current timestamp.
    while actions_buffer and actions_buffer[0].timestamp < now_timestamp:
        actions_buffer.popleft()

    while True:
        try:
            action_chunk: ActionChunk = action_queue.get_nowait()

            # multiprocessing.Queue has a feeder thread: an old episode's
            # result may arrive after its completion Event has been cleared.
            # Reject it before checking timestamps or blending any actions.
            if action_chunk.episode_id != episode_id:
                continue

            # Chunk timestamp comes from observation, so it should not exceed now_timestamp.
            assert action_chunk.timestamp <= now_timestamp

            # All timestamp ranges below use half-open intervals: [start, end).
            action_chunk_timestamp_range = (
                now_timestamp,
                action_chunk.timestamp + action_chunk.action.shape[0],
            )
            if action_chunk_timestamp_range[1] <= now_timestamp:
                continue

            action = action_chunk.action[
                (action_chunk_timestamp_range[0] - action_chunk.timestamp) : (
                    action_chunk_timestamp_range[1] - action_chunk.timestamp
                )
            ]

            if actions_buffer:
                buffer_timestamp_range = (
                    actions_buffer[0].timestamp,
                    actions_buffer[-1].timestamp + 1,
                )
                assert buffer_timestamp_range[1] - buffer_timestamp_range[0] == len(
                    actions_buffer
                ), "Buffer timestamps must be continuous"
            else:
                buffer_timestamp_range = (now_timestamp, now_timestamp)

            # Blend overlapping actions already in buffer.
            overlap_range = (
                max(action_chunk_timestamp_range[0], buffer_timestamp_range[0]),
                min(action_chunk_timestamp_range[1], buffer_timestamp_range[1]),
            )
            overlap_len = overlap_range[1] - overlap_range[0]
            for ts in range(overlap_range[0], overlap_range[1]):
                buffer_idx = ts - buffer_timestamp_range[0]
                action_idx = ts - action_chunk_timestamp_range[0]

                # Keep interpolation away from 0/1 endpoints for smoother transitions.
                interp_t = (ts - overlap_range[0] + 1) / (overlap_len + 1)

                interp_action = interp_action_fn(
                    actions_buffer[buffer_idx].action,
                    action[action_idx],
                    interp_t,
                )
                actions_buffer[buffer_idx] = Action(action=interp_action, timestamp=ts)

            # Append non-overlapping tail actions.
            non_overlap_timestamp_range = (
                buffer_timestamp_range[1],
                action_chunk_timestamp_range[1],
            )
            for ts in range(
                non_overlap_timestamp_range[0], non_overlap_timestamp_range[1]
            ):
                action_idx = ts - action_chunk_timestamp_range[0]
                actions_buffer.append(Action(action=action[action_idx], timestamp=ts))
        except Empty:
            break


def _append_video_frames(video_writers: dict, raw_images: dict):
    for cam_name, writer in video_writers.items():
        writer.append_data(raw_images[cam_name])


def main(
    config: Path,
    seed: int = 0,
    rand_full: bool = False,
    randomize_dynamics: bool = False,
    port: int = 8000,
    host: str = "127.0.0.1",
    output: Path | None = None,
    render_mode: Literal["rgb_array", "human"] = "rgb_array",
    action_horizon: int = 16,
    replan_steps: int = 4,
    inference_timeout: float = 60.0,
    episodes: int = 50,
    pad_state_dim46: bool = False,
    record_pressed_digits: bool | None = None,
    record_video: bool = True,
    success_video: bool = False,
    stop_after_first_success: bool = False,
    success_video_count: int = 1,
    stop_after_video_quota: bool = False,
    video_buffer_mib: int = 512,
):
    if render_mode == "rgb_array":
        os.environ.setdefault("MUJOCO_GL", "egl")
    else:
        os.environ.setdefault("MUJOCO_GL", "glfw")
    _set_seed(seed)

    if not 1 <= replan_steps <= action_horizon:
        raise ValueError("Require 1 <= replan_steps <= action_horizon")
    if episodes < 1 or inference_timeout <= 0:
        raise ValueError("episodes and inference_timeout must be positive")
    if stop_after_first_success and not success_video:
        raise ValueError("--stop-after-first-success requires --success-video")
    if success_video_count < 1:
        raise ValueError("success_video_count must be positive")
    if stop_after_video_quota and not success_video:
        raise ValueError("--stop-after-video-quota requires --success-video")
    if success_video_count != 1 and not success_video:
        raise ValueError("--success-video-count requires --success-video")
    if stop_after_first_success and (stop_after_video_quota or success_video_count != 1):
        raise ValueError("--stop-after-first-success requires a single video and no quota-stop flag")
    if video_buffer_mib < 1:
        raise ValueError("video_buffer_mib must be positive")
    if success_video:
        record_video = False  # Selective cached-frame capture replaces inline encoding.

    # Load evaluation configuration.
    with open(config, "r") as f:
        cfg = yaml.safe_load(f)

    env_name = cfg["env_name"]
    camera_mapping = cfg["camera_mapping"]
    robot_type = cfg["robot_type"]
    dual_arm = robot_type == "dual_arm"
    prompt = cfg["prompt"]
    # Check the selected checkpoint's interface before starting a simulation.
    # Read the standard OpenPI WebSocket handshake directly with a bounded wait;
    # WebsocketClientPolicy.__init__ otherwise retries refused connections forever.
    with connect(f"ws://{host}:{port}", compression=None, max_size=None,
                 open_timeout=10, close_timeout=2) as probe:
        server_metadata = msgpack_numpy.unpackb(probe.recv(timeout=10))
    expected_action_dim = validate_server_metadata(
        server_metadata, env_name, "rand_full" if rand_full else "rand_obj",
        robot_type, action_horizon)

    # Record password input only for iPad tasks unless explicitly configured.
    if record_pressed_digits is None:
        record_pressed_digits = env_name == "bimanual_unlock_ipad"

    # Write episode videos under a temporary name before assigning the result suffix.
    if output is None:
        output_dir = (
            Path("outputs")
            / f"{env_name}{'_rand_full' if rand_full else ''}_seed{seed}"
        )
    else:
        output_dir = output
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "run_metadata.json").exists():
        raise FileExistsError(f"Refusing to mix evaluations in existing output: {output_dir}")
    collection_mode = stop_after_first_success or stop_after_video_quota
    evaluation_scope = ("success_video_collection" if stop_after_video_quota else
                        "first_success_collection" if stop_after_first_success else
                        "fixed_episode_evaluation")
    collector = None
    if success_video:
        from success_video import SuccessVideoRecorder
        collector = SuccessVideoRecorder(output_dir, camera_mapping.values(),
                                         video_buffer_mib * 1024**2,
                                         max_videos=success_video_count)
    imported_success_videos = collector.count if collector is not None else 0
    run_metadata = {
        "benchmark": "DexJoCo-original", "upstream_commit": UPSTREAM_COMMIT,
        "config": str(config.resolve()), "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "environment": env_name, "robot_type": robot_type, "seed": seed,
        "regime": "rand_full" if rand_full else "rand_obj",
        "randomize_dynamics": randomize_dynamics,
        "record_video": record_video or success_video,
        "success_video_only": success_video,
        "stop_after_first_success": stop_after_first_success,
        "success_video_count": success_video_count,
        "stop_after_video_quota": stop_after_video_quota,
        "imported_success_videos": imported_success_videos,
        "evaluation_scope": evaluation_scope,
        "video_capture_timing_equivalent_to_no_video": not (record_video or success_video),
        "episodes_requested": episodes, "action_horizon": action_horizon,
        "replan_steps_nominal": replan_steps,
        "replan_condition": "remaining_buffer <= action_horizon - replan_steps, no request pending",
        "execution": "asynchronous timestamp alignment; upstream arm blend; hand new-weight floor 0.5",
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "hand_blend_action_ranges": [[6, 22], [28, 44]] if dual_arm else [[6, 22]],
        "hand_blend_index_semantics": "half-open native action ranges; right hand then left hand",
        "server_metadata": server_metadata,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2) + "\n")

    # Create the DexJoCo environment wrapper used by the OpenPI policy.
    env = DexJoCoOpenPIEnv(
        env_name=env_name,
        camera_mapping=camera_mapping,
        seed=seed,
        rand_full=rand_full,
        randomize_dynamics=randomize_dynamics,
        dual_arm=dual_arm,
        prompt=prompt,
        render_mode=render_mode,
        pad_state_dim46=pad_state_dim46,
        password=cfg.get("password", None),  # Pass password from config if available
    )
    env.start()

    # Queues connect the control loop with the asynchronous inference worker.
    obs_queue = mp.Queue()
    action_queue = mp.Queue()
    stop_event = mp.Event()
    inferencing_event = mp.Event()

    inference_proc = mp.Process(
        target=inference_process,
        args=(obs_queue, action_queue, stop_event, port, inferencing_event, seed, host,
              action_horizon, expected_action_dim),
    )
    video_writers = None
    episode_results = []
    (output_dir / "episodes.json").write_text("[]\n")

    try:
        inference_proc.start()
        num_success = 0

        for ep in range(episodes):
            if collection_mode and collector is not None and collector.quota_reached:
                break
            print(f"Episode {ep + 1}/{episodes}")
            if collector is not None:
                collector.begin_episode(ep)

            # Setup video writers in a temporary episode directory.
            video_dir = output_dir / f"episode_{ep:02d}_temp"
            if record_video:
                video_dir.mkdir(parents=True, exist_ok=True)
            video_writers = {
                cam_name: imageio.get_writer(video_dir / f"{cam_name}.mp4", fps=30)
                for cam_name in camera_mapping.values()
            } if record_video else {}

            env.reset()

            timestamp = 0
            actions_buffer = deque()

            if env_name == "click_mouse":
                # Align with dataset.
                for _ in range(30):
                    # fmt: off
                    env.step(
                        action=np.array([
                            -4.4294e-01, 1.3729e-06, 1.5170e00,
                            -3.14156462e00, -6.91584035e-05, -1.40317984e-03,
                            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                            0, 0, 0.263, 0, 0, 0
                        ])
                    )
                    # fmt: on

            # Send the first observation and mark inference as active before enqueueing it.
            inferencing_event.set()
            obs_queue.put(Observation(env.get_obs(), timestamp, episode_id=ep))
            request_started = time.monotonic()
            hold_steps = 0
            inference_requests = 1

            # Save the reset frame.
            if record_video:
                raw_images = env.get_raw_images()
                _append_video_frames(video_writers, raw_images)
            if collector is not None:
                collector.capture(env.get_raw_images(), timestamp)

            in_stay_state = (
                False  # Track whether the previous step already used stay().
            )
            password = []

            # Episode loop.
            while True:
                if not inference_proc.is_alive():
                    raise RuntimeError(f"Inference worker exited (code {inference_proc.exitcode}); inspect server/client logs")
                if inferencing_event.is_set() and time.monotonic() - request_started > inference_timeout:
                    raise TimeoutError(f"Inference exceeded {inference_timeout}s; aborting instead of recording policy failures")
                receive_actions(action_queue, actions_buffer, timestamp, dual_arm,
                                episode_id=ep)

                # Execute the scheduled action for this timestamp, or hold the pose.
                if actions_buffer:
                    assert actions_buffer[0].timestamp == timestamp, (
                        "Buffer head timestamp must match current timestamp"
                    )
                    action = actions_buffer.popleft().action
                    pressed_digits = env.step(action)
                    in_stay_state = False
                else:
                    pressed_digits = env.stay(continue_stay=in_stay_state)
                    in_stay_state = True
                    hold_steps += 1

                if record_pressed_digits and pressed_digits:
                    password.append(pressed_digits)

                timestamp += 1

                if record_video:
                    raw_images = env.get_raw_images()
                    _append_video_frames(video_writers, raw_images)
                if collector is not None:
                    collector.capture(env.get_raw_images(), timestamp)

                # Do not enqueue an observation from a completed episode.
                if env.is_done:
                    if env.is_success:
                        num_success += 1
                        print("Success!")
                    else:
                        print("Failed")
                    break

                # Request a replan when the buffered action horizon is below threshold
                # and no observation, inference request, or action chunk is pending.
                should_send_obs = (
                    len(actions_buffer) <= action_horizon - replan_steps
                    and obs_queue.empty()  # no observation waiting for inferencing
                    and not inferencing_event.is_set()  # no inferencing observations
                    and action_queue.empty()  # no actions to append to the buffer
                )

                if should_send_obs:
                    inferencing_event.set()
                    obs_queue.put(Observation(env.get_obs(), timestamp, episode_id=ep))
                    request_started = time.monotonic()
                    inference_requests += 1
                    # inferencing_event is cleared in the inference process after inference finishes.

            for writer in video_writers.values():
                writer.close()
            video_writers = None

            # Rename the temporary episode directory with the final result label.
            result_suffix = "success" if env.is_success else "failure"
            if record_pressed_digits:
                if password:
                    password_suffix = "_".join(
                        "".join(str(digit) for digit in digits) for digits in password
                    )
                else:
                    password_suffix = "no_password_input"
                final_video_dir = (
                    output_dir / f"episode_{ep:02d}_{result_suffix}_{password_suffix}"
                )
            else:
                final_video_dir = output_dir / f"episode_{ep:02d}_{result_suffix}"
            if record_video:
                video_dir.rename(final_video_dir)
            episode_results.append({"episode": ep, "success": bool(env.is_success),
                                    "control_steps": timestamp, "hold_steps": hold_steps,
                                    "inference_requests": inference_requests,
                                    "video_directory": str(final_video_dir) if record_video else None,
                                    "pressed_digits": password if record_pressed_digits else None})
            (output_dir / "episodes.json").write_text(json.dumps(episode_results, indent=2) + "\n")

            # Finish any outstanding request before setting the Event for the
            # next episode. Never remove its queued observation: if the worker
            # has not consumed it yet, only that worker can clear the Event.
            while inferencing_event.is_set():
                if not inference_proc.is_alive() or time.monotonic() - request_started > inference_timeout:
                    raise RuntimeError("Inference failed or timed out while draining episode work")
                time.sleep(0.1)
            # A result still in Queue's feeder thread is safe: receive_actions
            # filters episode_id on the next episode. Queue.empty() cannot
            # establish that such a feeder-thread result has been drained.
            if collector is not None:
                saved = collector.finish_episode(bool(env.is_success), env.get_raw_images(), timestamp)
                if saved is not None:
                    episode_results[-1]['success_video'] = saved['path']
                    (output_dir / "episodes.json").write_text(json.dumps(episode_results, indent=2) + "\n")
                if collection_mode and collector.quota_reached:
                    break

        evaluated = len(episode_results)
        if collector is not None:
            collector.finish_task()
        print(
            f"\n{'Successful collection attempts' if collection_mode else 'Success rate'}: "
            f"{num_success}/{evaluated}"
        )
        if not collection_mode:
            (output_dir / f"success_rate_{num_success}_{evaluated}.txt").touch()
        (output_dir / "summary.json").write_text(json.dumps({
            "complete": not stop_after_video_quota or collector.quota_reached,
            "attempt_budget_exhausted": bool(stop_after_video_quota and not collector.quota_reached),
            "successful_episodes": num_success,
            "evaluated_episodes": evaluated,
            "success_rate": None if collection_mode else num_success / evaluated,
            "evaluation_scope": evaluation_scope,
            "episodes_limit": episodes,
            "stop_after_first_success": stop_after_first_success,
            "stop_after_video_quota": stop_after_video_quota,
            "success_videos_collected": collector.count if collector is not None else 0,
            "success_video_quota": success_video_count if success_video else 0,
            "video_quota_reached": collector.quota_reached if collector is not None else False,
            "imported_success_videos": imported_success_videos,
            "stopped_early": evaluated < episodes,
            "seed": seed, "regime": run_metadata["regime"], "task": env_name,
        }, indent=2) + "\n")

    finally:
        # Shut down worker and release multiprocessing resources.
        stop_event.set()
        inference_proc.join(timeout=2)
        if inference_proc.is_alive():
            inference_proc.terminate()
            inference_proc.join(timeout=2)
        obs_queue.cancel_join_thread()
        obs_queue.close()
        action_queue.cancel_join_thread()
        action_queue.close()
        env.close()
        if video_writers is not None:
            for writer in video_writers.values():
                writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--replan-steps", type=int, default=4,
                        help="Nominal executed steps before replanning; async latency changes actual timing")
    parser.add_argument("--inference-timeout", type=float, default=60.0)
    parser.add_argument("--rand-full", action="store_true")
    parser.add_argument("--randomize-dynamics", action="store_true")
    parser.add_argument("--render-mode", choices=("rgb_array", "human"), default="rgb_array")
    parser.add_argument("--no-video", dest="record_video", action="store_false",
                        help="Skip video encoding and files; keep observations and episode results")
    parser.add_argument("--success-video", action="store_true",
                        help="Capture cached frames; encode successful episodes only after they finish")
    parser.add_argument("--success-video-count", type=int, default=1,
                        help="Number of successful videos to keep per task, including imported videos")
    parser.add_argument("--stop-after-video-quota", action="store_true",
                        help="Stop once the requested video count is saved; this is not a fixed-trial score")
    parser.add_argument("--stop-after-first-success", action="store_true",
                        help="Collect a success demonstration within the episode limit, not a fixed-trial score")
    parser.add_argument("--video-buffer-mib", type=int, default=512,
                        help="Frame RAM budget; long episodes are temporally subsampled")
    main(**vars(parser.parse_args()))
