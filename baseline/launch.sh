#!/usr/bin/env bash
# Defaults to static preparation; an explicit --train starts four ranks.
set -euo pipefail
experiment_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python}"
# Resolve relative paths before cd without dereferencing a virtualenv symlink.
case "$python_bin" in
  /*|[[:alpha:]]:/*) ;;
  */*) python_bin="$PWD/$python_bin" ;;
esac
export PYTHONPATH="${BEINGH_SOURCE:-$experiment_root/vendor/Being-H05}:$experiment_root/vendor:$experiment_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export DEXJOCO_VIDEO_THREADS=1
export DEXJOCO_FUSED_ADAMW=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
cd -- "$experiment_root"
train_requested=false
for argument in "$@"; do
  if [[ "$argument" == "--train" ]]; then train_requested=true; fi
done
if [[ "$train_requested" == false ]]; then
  exec "$python_bin" train.py "$@"
fi
if [[ -n "${DEXJOCO_DEADLINE_UNIX:-}" ]]; then
  printf 'Unset DEXJOCO_DEADLINE_UNIX before launching a fresh 50k run.\n' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
run_id="train-$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec "$python_bin" -m torch.distributed.run --standalone --nnodes=1 \
  --nproc-per-node=4 --max-restarts=0 train.py --run-id "$run_id" "$@"
