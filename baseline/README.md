# Full-slot baseline

Train jointly on all 11 original DexJoCo `rand_obj` tasks for 50,000 steps, starting from the official `BeingBeyond/Being-H05-2B` weights and saving every 5,000 steps. All arm and hand slots remain active; the vision, language, and action branches are trainable. Defaults are a learning rate of `1e-4`, cosine decay, 2,000 warmup steps, and a minimum learning rate of `1e-7`; a packed-token target of 10,240 per GPU, 8 data workers, gradient accumulation of 1, BF16, no gradient checkpointing, and training-image color jitter.

Run from the repository root:

```bash
export PYTHON_BIN="$PWD/.venv-policy/bin/python"
# Check the static configuration only.
"$PYTHON_BIN" baseline/train.py --verify-only
# Verify weight SHA-256 hashes, conversion provenance, and task metadata without loading the model.
"$PYTHON_BIN" baseline/train.py --verify-only --check-paths
# Create a new preparation directory without starting training.
"$PYTHON_BIN" baseline/train.py --prepare
# Start a separate, fresh four-GPU training run.
CUDA_VISIBLE_DEVICES=0,1,2,3 bash baseline/launch.sh --train
```

`--prepare` and `--train` each create a new `baseline/runs/<run-id>`; training does not reuse a preparation directory. Existing directories are rejected, and no continuation entry point is provided. The default model and data paths are `checkpoints/Being-H05-2B` and `datasets/beingh_v21` at the repository root. Set `BEINGH_CHECKPOINT` and `DEXJOCO_DATA_ROOT` to use external storage. The default source is this directory's `vendor/Being-H05`, overridden only by an explicit `BEINGH_SOURCE`.

CPU checks without weights or data:

```bash
CUDA_VISIBLE_DEVICES= "$PYTHON_BIN" -m unittest discover -s baseline/tests -v
```

This entry point preserves the original baseline training configuration. Optimizer and scheduler states are saved as training outputs; the provided workflow covers only an initial 50k run from the official weights.
