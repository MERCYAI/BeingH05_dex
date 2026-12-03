"""Small runtime controls used by the audited DexJoCo training source patch."""
import json
import math
import os
from pathlib import Path
import pickle
import random
import time


def completed_update_count(initial_updates, completed_micro_steps, accumulation_steps):
    if accumulation_steps <= 0 or initial_updates < 0 or completed_micro_steps < 0:
        raise ValueError("Invalid optimizer update counters")
    if completed_micro_steps % accumulation_steps:
        raise ValueError("Optimizer update counter must advance only at an accumulation boundary")
    return int(initial_updates + completed_micro_steps // accumulation_steps)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def persist_rng(directory, rank):
    import numpy as np
    import torch
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"rank{rank:05d}.pkl"
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch_cpu": torch.get_rng_state(),
             "torch_cuda": torch.cuda.get_rng_state(torch.cuda.current_device()) if torch.cuda.is_available() else None}
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def restore_rng(path):
    # Only load a locally produced checkpoint explicitly selected for resume.
    import numpy as np
    import torch
    with Path(path).open("rb") as handle:
        state = pickle.load(handle)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state(state["torch_cuda"], device=torch.cuda.current_device())


def initialize_rng_and_step(output_dir, resume_from, resume_model_only, upstream_step, seed, rank, logger):
    from transformers import set_seed
    step = int(upstream_step)
    set_seed(int(seed) + int(rank))
    if not resume_model_only and resume_from:
        marker = Path(resume_from) / "runtime_state.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved.get("step_semantics") != "completed_optimizer_updates_v1":
                raise ValueError("Unknown runtime checkpoint step semantics")
            if saved.get("optimizer_state_saved") is not True:
                raise ValueError("Full-state resume requires a checkpoint with optimizer and scheduler state")
            step = int(saved["completed_updates"])
            if step != int(Path(resume_from).name):
                raise ValueError("Checkpoint directory and completed-update marker disagree")
            if int(saved["world_size"]) != int(os.environ.get("WORLD_SIZE", "1")):
                raise ValueError("Per-rank RNG resume requires the saved world size")
            rng_path = Path(resume_from) / "rng" / f"rank{rank:05d}.pkl"
            if not rng_path.is_file():
                raise ValueError(f"Missing rank RNG state: {rng_path.name}")
            restore_rng(rng_path)
            logger.info("Restored optimizer/RNG at %d completed updates; iterable data position restarts", step)
        else:
            raise ValueError("Full-state resume requires this runtime's completed-update marker and per-rank RNG files; an unmarked/partial checkpoint has ambiguous step semantics")
    persist_rng(Path(output_dir) / "rng", rank)
    return step


def deadline_from_environment():
    value = os.environ.get("DEXJOCO_DEADLINE_UNIX")
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("DEXJOCO_DEADLINE_UNIX must be a finite positive Unix timestamp")
    return value


def fused_adamw_enabled():
    value = os.environ.get("DEXJOCO_FUSED_ADAMW", "1")
    if value not in ("0", "1"):
        raise ValueError("DEXJOCO_FUSED_ADAMW must be 0 or 1")
    return value == "1"


def distributed_stop_reason(completed_updates, max_steps, deadline, device):
    # All ranks advance the same optimizer-update counter. Without a wall-clock
    # deadline there is no rank-local predicate to reduce: avoid a collective
    # and two CUDA-to-host scalar synchronizations on every training update.
    if deadline is None:
        return "max_steps" if completed_updates >= max_steps else None
    import torch
    import torch.distributed as dist
    flags = torch.tensor([int(completed_updates >= max_steps),
                          int(deadline is not None and time.time() >= deadline)], dtype=torch.int32, device=device)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    if int(flags[0].item()):
        return "max_steps"
    if int(flags[1].item()):
        return "wallclock_deadline"
    return None


def require_finite_across_ranks(value, label, device):
    import torch
    import torch.distributed as dist
    finite = torch.isfinite(torch.as_tensor(value, device=device).detach()).all().to(dtype=torch.int32)
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if int(finite.item()) != 1:
        raise FloatingPointError(f"Nonfinite {label} detected on at least one rank; all ranks abort without optimizer update or automatic retry")


def persist_checkpoint_runtime(checkpoint, output_dir, completed_updates, reason, rank, world_size, optimizer_state_saved):
    import torch.distributed as dist
    persist_rng(Path(checkpoint) / "rng", rank)
    persist_rng(Path(output_dir) / "rng", rank)
    dist.barrier()
    if rank == 0:
        marker = {"step_semantics": "completed_optimizer_updates_v1",
                  "completed_updates": completed_updates, "checkpoint_reason": reason,
                  "world_size": world_size, "optimizer_state_saved": optimizer_state_saved,
                  "saved_at_unix": time.time(),
                  "data_iterator_resume": "Iterable data position restarts; optimizer/RNG restoration does not claim identical sample order"}
        write_json(Path(checkpoint) / "runtime_state.json", marker)
        write_json(Path(output_dir) / "runtime_state.json", marker)
    dist.barrier()
