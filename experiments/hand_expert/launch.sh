#!/usr/bin/env bash
# Default: write static configuration only. Training needs an explicit --train.
set -euo pipefail
experiment_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
robot_type="${1:-single_arm}"
if [[ $# -gt 0 ]]; then shift; fi
case "$robot_type" in
  single_arm|dual_arm) ;;
  *) printf 'Usage: bash launch.sh {single_arm|dual_arm} [--prepare|--verify-only|--check-paths|--train]\n' >&2; exit 2 ;;
esac
train_requested=false
for argument in "$@"; do
  if [[ "$argument" == "--train" ]]; then train_requested=true; fi
done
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
cd -- "$experiment_root"
if [[ "$train_requested" == false ]]; then
  exec "$python_bin" train.py --config "configs/$robot_type.json" "$@"
fi
if [[ -n "${DEXJOCO_DEADLINE_UNIX:-}" ]]; then
  printf 'Unset DEXJOCO_DEADLINE_UNIX before explicitly launching this independent experiment.\n' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export BEINGH_MOT_ATTENTION="${BEINGH_MOT_ATTENTION:-flash2}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
run_id="train-$(date -u +%Y%m%dT%H%M%SZ)-$$"
# No retries, watchers, background services, or automatic process restarts.
exec "$python_bin" -m torch.distributed.run --standalone --nnodes=1 \
  --nproc-per-node=4 --max-restarts=0 \
  train.py --config "configs/$robot_type.json" --run-id "$run_id" "$@"
