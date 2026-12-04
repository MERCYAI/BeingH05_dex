# Setup

Use Linux, an NVIDIA GPU, a CUDA 12.8-compatible driver, and the CUDA compiler toolchain. The original configurations use four A100 80GB-class GPUs. Memory use varies with dynamic token packing; other GPU memory sizes have not been validated.

The policy environment uses Python 3.10, PyTorch 2.7.1, BF16, and FlashAttention-2 2.8.3. The simulation environment uses Python 3.11, MuJoCo 3.4.0, and NumPy 1.26.4. Separate environments avoid NumPy version conflicts.

```bash
git clone https://github.com/MERCYAI/BeingH05_dex.git
cd BeingH05_dex
# Requires python3.10, python3.11, git, and the CUDA compiler toolchain.
bash scripts/install_envs.sh
```

The installer creates `.venv-policy`, `.venv-sim`, and `third_party` inside the repository. It does not start training. You can also install from `requirements-policy.txt` and `requirements-sim.txt` manually. PyTorch3D is installed from a pinned official source without compiled extensions, providing the pure-PyTorch rotation transforms used here.

Download the pinned official weights and dataset:

```bash
# About 11.2 GB; file sizes and SHA-256 hashes are checked.
.venv-policy/bin/python scripts/download_assets.py weights
# Downloads only rand_obj from the original DexJoCo, not rand_full.
.venv-policy/bin/python scripts/download_assets.py dataset
.venv-policy/bin/python scripts/prepare_data.py
```

The download script supports `--dry-run` and `--destination`. Data preparation converts the official LeRobot v3 tables into the training reader's v2.1 layout, preserving video offsets and task statistics. Videos are symlinked by default, so keep the original dataset directory.

| Resource | Default path | Override |
|---|---|---|
| Official pretrained model | `checkpoints/Being-H05-2B` | `BEINGH_CHECKPOINT` |
| Converted training data | `datasets/beingh_v21` | `DEXJOCO_DATA_ROOT` |
| Training source | The experiment's `vendor/Being-H05` | `BEINGH_SOURCE` |
| Python interpreter | Current environment | `PYTHON_BIN` |
| Training GPUs | `0,1,2,3` | `CUDA_VISIBLE_DEVICES`; four GPUs required |

Next: [baseline training](../baseline/README.md), [single-arm and dual-arm training](../experiments/hand_expert/README.md), or [closed-loop evaluation](../evaluation/README.md).
