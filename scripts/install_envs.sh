#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
policy_python="${POLICY_BOOTSTRAP_PYTHON:-python3.10}"
sim_python="${SIM_BOOTSTRAP_PYTHON:-python3.11}"
"$policy_python" scripts/setup_sources.py
if [[ ! -x .venv-policy/bin/python ]]; then
    "$policy_python" -m venv .venv-policy
fi
if [[ ! -x .venv-sim/bin/python ]]; then
    "$sim_python" -m venv .venv-sim
fi
policy=.venv-policy/bin/python
sim=.venv-sim/bin/python
"$policy" -m pip install --upgrade pip setuptools wheel packaging ninja
"$policy" -m pip install 'torch==2.7.1' 'torchvision==0.22.1' --index-url https://download.pytorch.org/whl/cu128
"$policy" -m pip install -r requirements-policy.txt
PYTORCH3D_NO_EXTENSION=1 "$policy" -m pip install --no-build-isolation ./third_party/pytorch3d
MAX_JOBS="${MAX_JOBS:-4}" "$policy" -m pip install 'flash-attn==2.8.3' --no-build-isolation
"$sim" -m pip install --upgrade pip
# Resolve package requirements and pinned simulation versions together. A later
# unconstrained editable install must not replace the compatible NumPy/OpenCV set.
"$sim" -m pip install -r requirements-sim.txt \
    -e ./third_party/dexjoco/dexjoco \
    -e ./third_party/dexjoco/openpi/packages/openpi-client
"$policy" -m pip check
"$sim" -m pip check
"$policy" -c 'import torch; from pytorch3d.transforms import axis_angle_to_matrix; print("Policy imports OK; CUDA:", torch.cuda.is_available())'
PYTHONPATH="$repo_root/baseline/vendor/Being-H05:$repo_root/baseline/vendor" \
    "$policy" -c 'from BeingH.model.beingvla import BeingH; from dexjoco_training import train_runtime; print("Baseline model/training imports OK")'
PYTHONPATH="$repo_root/experiments/hand_expert:$repo_root/experiments/hand_expert/vendor/Being-H05:$repo_root/experiments/hand_expert/vendor" \
    "$policy" -c 'from beingh_hand_expert.integration import load_experiment_checkpoint; from dexjoco_training import train_runtime; print("Expert model/training imports OK")'
"$sim" -c 'import mujoco, gymnasium, dexjoco; from openpi_client import websocket_client_policy; print("Simulation/client imports OK")'
