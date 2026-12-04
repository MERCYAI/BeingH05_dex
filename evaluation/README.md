# Closed-loop evaluation

Evaluate the full-slot baseline or the separately trained single-arm and dual-arm hand experts. Provide a checkpoint that has been post-trained on DexJoCo. The official Being-H05-2B weights are an initialization, and a randomly initialized hand expert is not a trained policy.

## Evaluation protocol

Protocol ID: `async_h16_r4_flow4_handblend_floor05_v1`.

| Parameter | Setting |
|---|---|
| Tasks | Original DexJoCo, `rand_obj`: six single-arm and five dual-arm tasks |
| Episodes | 50 per task by default |
| Action horizon | 16 |
| Replanning | Nominally every four steps; a new prediction requires a remaining buffer of at most 12 actions and no pending observation, action, or inference request |
| Flow matching | Four steps; arm and hand actions are generated in one chunk |
| Arm blending | Linear translation interpolation and SO(3) geodesic rotation interpolation |
| Hand blending | New-action weight `max(0.5, (j+1)/(L+1))`, applied to each hand |
| Precision and attention | BF16; FlashAttention-2 in the original action branch; actual CUDA kernels checked for each request |
| Random seed | Default 0; inference request indices increase within each task and do not reset between episodes |
| RTC / MPG | Disabled |
| Extra dynamics randomization / video | Disabled by default; `--success-video` saves the first successful episode per task |

Here, `L` is the overlap length and `j` starts at zero. The arm uses a new-action weight of `(j+1)/(L+1)`; the hand adds a minimum weight of 0.5. The non-overlapping tail uses the new actions directly.

Predictions are aligned to observation timestamps, and expired prefixes are discarded. Asynchronous latency affects the actual replanning interval: four steps is neither a control frequency nor a guarantee that a new chunk arrives every four control steps.

`evaluate.py` is based on the verified historical client, whose SHA-256 is `043c38eda483ae32fc555fc106750dc89625918081c2832ea34c79f661e8a38b`. This version adds optional success-video collection, early stopping, and result labels while preserving action blending and inference scheduling. It is adapted from the MIT-licensed [DexJoCo](https://github.com/brave-eai/dexjoco) code at commit `8d23b0fab23b17a58c4b55f3942e17013aaf8267`.

The evaluation protocol also retains these behaviors:

- No inference warm-up. Before the first action arrives, `env.stay()` runs and simulation time advances.
- One simulation environment per task, reused through `env.reset()` without assigning independent scene seeds to each episode.
- The inference thread polls for observations every 10 ms. Actions are collected before each control step, without an additional collection after the step.
- The policy server restarts for each task; the inference seed is `seed + task-local request index`.

Synchronous first actions, independent episode seeds, two-step transitions, hard action replacement, and later feedback-delay changes are not enabled. Identical seeds do not make asynchronous runs strictly paired: GPU load can change prediction arrival times and request counts.

## Run

Run from the repository root after installing the policy and simulation environments and the pinned simulation source with `scripts/setup_sources.py`. Replace the checkpoint and Python paths below with your own.

```bash
# Full-slot baseline: one checkpoint trained on all 11 tasks.
python evaluation/run.py \
  --policy baseline --checkpoint /path/to/baseline/0050000 \
  --robot-type all --gpus 0 1 2 3 \
  --policy-python /path/to/beingh-env/bin/python \
  --sim-python /path/to/sim-env/bin/python \
  --output outputs/baseline_method2

# Single-arm expert: six single-arm tasks only.
python evaluation/run.py \
  --policy expert --checkpoint /path/to/single_arm/0050000 \
  --robot-type single_arm --gpus 0 1 \
  --policy-python /path/to/beingh-env/bin/python \
  --sim-python /path/to/sim-env/bin/python \
  --output outputs/expert_single_method2

# Dual-arm expert: five dual-arm tasks only.
python evaluation/run.py \
  --policy expert --checkpoint /path/to/dual_arm/0050000 \
  --robot-type dual_arm --gpus 2 3 \
  --policy-python /path/to/beingh-env/bin/python \
  --sim-python /path/to/sim-env/bin/python \
  --port-base 19010 --output outputs/expert_dual_method2
```

`--gpus` takes physical GPU indices. Tasks are assigned round-robin to GPU queues and run sequentially within each queue. All 50 episodes of a task share one policy server, preserving the continuous task-local random sequence. EGL devices are matched by GPU UUID to avoid mismatched CUDA and rendering device indices.

Simulation requires working **NVIDIA EGL/OpenGL drivers**; CUDA or Mesa alone is insufficient. If NVIDIA GL is installed in a separate directory, set its actual paths before running:

```bash
export __EGL_VENDOR_LIBRARY_FILENAMES=/path/to/nvidia/share/glvnd/egl_vendor.d/10_nvidia.json
export LD_LIBRARY_PATH=/path/to/nvidia/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

These variables are preserved and recorded in `plan.json`. Device matching first uses EGL's CUDA UUID. Without `EGL_NV_device_cuda`, it matches the EGL DRM node's real PCI address under `/sys/class/drm/<node>/device` against `nvidia-smi` PCI/UUID records. It does not assume EGL or DRM indices equal GPU indices. Software EGL devices are rejected; a successful identity match still requires a working driver and renderer.

Use `--tasks bimanual_hanoi` to select a task or `--dexjoco-root /path/to/dexjoco` to use an existing simulation source. `--episodes` and `--seed` override the defaults of 50 and 0; report these changes with the results.

The default interpreters are `.venv-policy/bin/python` and `.venv-sim/bin/python` under the repository root. Omit the interpreter arguments if you used the installer.

`--check-only` validates checkpoint files, training task sets, and configuration, then prints the plan without loading the model or starting simulation. It reads model files to compute SHA-256 hashes, which can take time for large checkpoints.

Single-arm and dual-arm experts need separate checkpoints and cannot be combined with `--robot-type all`. Both policies use the optimized inference runtime at `experiments/hand_expert/vendor/Being-H05`, as in the historical baseline evaluation. The baseline retains its full action slots and rejects checkpoints with an independent hand branch.

For existing checkpoints, `checkpoint_stage_step` is the step within the saved stage, while `checkpoint_step` is the cumulative step. If `continuation.json` exists, the runner checks `base_training_steps + completed_updates == cumulative_training_steps` and includes it and `runtime_state.json` in the SHA-256 identity checks. This supports reading existing inference weights; it does not provide a continuation-training entry point.

## Successful videos

Add `--success-video` to save the first successful episode of each task. Evaluation still runs all 50 episodes, so the success-rate denominator is unchanged. If none succeeds, `success_video.json` records that no successful video was obtained.

```bash
python evaluation/run.py \
  --policy expert --checkpoint /path/to/single_arm/checkpoint \
  --robot-type single_arm --gpus 0 1 --episodes 50 \
  --success-video --output outputs/expert_single_method2_video
```

Each task produces `success_video.mp4` with the configured camera views arranged horizontally. `success_video.json` records the episode, frame count, and sampling stride. Frames come from the environment's existing image cache without extra rendering or policy calls. They remain in CPU memory until the episode ends and pending inference requests are drained, then are encoded. Failed episodes discard their frames without saving a video.

The default buffer is about 512 MiB per task; adjust it with `--video-buffer-mib`. Long episodes repeatedly double the sampling stride while retaining the final frame. Keeping that frame can temporarily require one additional set of camera images.

Recording can change asynchronous timing through CPU and memory copies or concurrent encoding. Control logic, random seeds, and blending remain unchanged, but recorded runs must be labeled and cannot be assumed strictly paired with runs without recording. Metadata records this limitation. Playback timing uses the client's nominal 30 fps and sampling stride, not a measured real-time control frequency.

For demonstration collection, add `--stop-after-first-success`. Each task stops at its first success or the `--episodes` limit. The summary is labeled `first_success_collection` with `success_rate: null`. Do not use this option for fixed 50-episode evaluation.

To collect **three successful videos per task**, use `--success-video --success-video-count 3 --stop-after-video-quota`. Each task stops after its third video; `--episodes` is the attempt cap. `--import-success-videos /path/to/previous_run` can count existing videos toward the quota after verifying checkpoint identity, control protocol, and successful episodes. Source files are preserved, new videos use numbered filenames, and the manifest records provenance and SHA-256 hashes. This mode is labeled `success_video_collection`, does not report a success rate, and is marked `incomplete` if the attempt cap is reached before the quota.

## Outputs and checks

Outputs include `plan.json`, actual GPU/EGL mappings, model hashes, task logs, `episodes.json`, `run_metadata.json`, `summary.json`, and child-process exit records. Overall success is computed from completed episodes. Incomplete runs are not presented as complete scores, and the runner does not import historical best scores or combine best episodes across runs.

The output directory must not already exist. The runner stays in the foreground; Ctrl+C or SIGTERM stops the policy and simulation processes it launched. It does not retry automatically, preempt resources, or stop other users' processes. Use separate output directories and available ports for concurrent runs.

```bash
# CPU checks: blending, stale-prefix trimming, statistics, videos, and checkpoint steps.
python -m unittest discover -s evaluation/tests -v
```

Numerical tests require NumPy and SciPy and are skipped if those dependencies are missing. These checks do not rerun 2B model training or a full GPU evaluation. See the [result notes](../results/README.md) for the scope of the reported historical scores.
