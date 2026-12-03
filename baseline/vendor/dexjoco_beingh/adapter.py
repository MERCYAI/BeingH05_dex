"""Validated conversion between the official DexJoCo client and BeingHPolicy."""

import numpy as np
from scipy.spatial.transform import Rotation

from .contract import layout


def _rotvec(quaternion):
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if np.linalg.norm(quaternion) < 1e-10:
        raise ValueError("Invalid zero-norm wxyz quaternion")
    # Explicit reordering also works with older SciPy releases.
    return Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_rotvec()


def state_to_policy_vector(state, robot_type):
    """Keep only proprioception; reject dimensions containing privileged state."""
    spec = layout(robot_type)
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (spec["state_dim"],) or not np.isfinite(state).all():
        raise ValueError(f"Expected finite proprioceptive state ({spec['state_dim']},), got {state.shape}")
    if robot_type == "single_arm":
        return np.concatenate((state[:3], _rotvec(state[3:7]), state[7:23])).astype(np.float32)
    # Simulator state: R xyz+quat, L xyz+quat, R hand16, L hand16.
    # Policy action: R xyz+rotvec+hand16, L xyz+rotvec+hand16.
    return np.concatenate((
        state[:3], _rotvec(state[3:7]), state[14:30],
        state[7:10], _rotvec(state[10:14]), state[30:46],
    )).astype(np.float32)


def convert_observation(observation, robot_type):
    spec = layout(robot_type)
    state = state_to_policy_vector(observation["state"], robot_type)
    converted = {}
    for name, (start, end), _ in spec["components"]:
        # BeingHPolicy's batch heuristic is order-sensitive. Always put a
        # correctly batched state first, and batch every camera explicitly.
        converted["state." + name] = state[None, start:end].copy()
    for camera in spec["camera_keys"]:
        img = np.asarray(observation[camera])
        if img.ndim != 3 or img.shape[-1] != 3 or img.dtype != np.uint8:
            raise ValueError(f"Camera {camera} must be HWC RGB uint8, got {img.shape}/{img.dtype}")
        converted["video." + camera] = img[None].copy()
    prompt = observation["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty task instruction")
    # The upstream code indexes instructions[0]. A bare string would lose all
    # characters after the first; explicitly provide a batch of one string.
    converted["language.instruction"] = [prompt]
    return converted


def convert_action(result, robot_type, expected_horizon=None):
    chunks = []
    horizon = expected_horizon
    for name, (start, end), _ in layout(robot_type)["components"]:
        key = "action." + name
        chunk = np.asarray(result[key], dtype=np.float32)
        if chunk.ndim == 3 and chunk.shape[0] == 1:
            chunk = chunk[0]
        if chunk.ndim != 2 or chunk.shape[1] != end - start or chunk.shape[0] < 1:
            raise ValueError(f"Malformed action modality {key}: {chunk.shape}")
        if not np.isfinite(chunk).all():
            raise ValueError(f"Nonfinite model output in {key}")
        if horizon is None:
            horizon = chunk.shape[0]
        if chunk.shape[0] != horizon:
            raise ValueError(f"Action horizon mismatch for {key}: {chunk.shape[0]} != {horizon}")
        chunks.append(chunk)
    return np.concatenate(chunks, axis=-1)


class DexJoCoBeingHAdapter:
    def __init__(self, policy, robot_type):
        self.policy = policy
        self.robot_type = robot_type
        layout(robot_type)

    def infer(self, observation):
        result = self.policy.get_action(convert_observation(observation, self.robot_type))
        return {"actions": convert_action(result, self.robot_type, self.policy.action_chunk_length)}

    def reset(self):
        # RTC is disabled; this bridge keeps no episode-dependent state.
        pass
