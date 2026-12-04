# Multiscale adapter and hand expert

This directory provides two separate training configurations: `configs/single_arm.json` for 6 single-arm tasks and `configs/dual_arm.json` for 5 dual-arm tasks. Both start from the official Being-H05-2B weights with a randomly initialized hand expert, use `rand_obj` data, and train for 50,000 steps with checkpoints every 5,000 steps. Single-arm and dual-arm data are kept separate.

Native hand action inputs are zeroed while hand state observations are retained. A separate four-layer Transformer flow expert replaces the hand outputs, with cross-attention for arm–hand conditioning. A multiscale adapter sits between the original action expert and action decoder, and a fingertip forward-kinematics (FK) loss provides geometric supervision. The vision-language backbone is frozen; the original action branch and action/state encoders remain trainable. The original branch uses a learning rate of `1e-5`, and new modules use `1e-4`. Both configurations use cosine decay, 2,000 warmup steps, a minimum learning rate of `1e-7`, a packed-token target of 4,096 per GPU, 4 workers, gradient accumulation of 1, BF16, FlashAttention-2, and no gradient checkpointing. There is no separate learnable gate or continuation entry point.

Run from the repository root; replace `single_arm` with `dual_arm` for dual-arm training:

```bash
export PYTHON_BIN="$PWD/.venv-policy/bin/python"
"$PYTHON_BIN" experiments/hand_expert/train.py \
  --config experiments/hand_expert/configs/single_arm.json --verify-only
# Add --check-paths to verify all official weight hashes and data metadata without loading the model.
"$PYTHON_BIN" experiments/hand_expert/train.py \
  --config experiments/hand_expert/configs/single_arm.json --verify-only --check-paths
# Write a new preparation directory only.
bash experiments/hand_expert/launch.sh single_arm --prepare
# Start a fresh four-GPU run; launch each task group separately.
CUDA_VISIBLE_DEVICES=0,1,2,3 bash experiments/hand_expert/launch.sh single_arm --train
```

Outputs go to `runs/single_arm/<run-id>` or `runs/dual_arm/<run-id>` within this experiment directory; existing directories are never overwritten. Configure `BEINGH_CHECKPOINT`, `DEXJOCO_DATA_ROOT`, `BEINGH_SOURCE`, and `PYTHON_BIN` as described in the [setup guide](../../docs/setup.md). The default Being-H05 source is bundled with this experiment, rather than the baseline source.

Model and entry-point tests without weights, data, or a GPU:

```bash
export PYTHON_BIN="$PWD/.venv-policy/bin/python"
(cd experiments/hand_expert && CUDA_VISIBLE_DEVICES= "$PYTHON_BIN" -m unittest discover -s tests -p 'test_*.py' -v)
```

These CPU tests check hand-output replacement, gradient paths, FK and reference Jacobians, the adapter's initial identity mapping, strict checkpoint loading, and task isolation. They do not reproduce full four-GPU training or closed-loop success rates.
