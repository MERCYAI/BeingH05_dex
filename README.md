# Being-H0.5 × DexJoCo

A small experimental project for dexterous manipulation with **Being-H0.5** on the original **DexJoCo** benchmark. It compares a full-slot baseline with an **Action U-Net-inspired multiscale adapter and a separate hand action expert**.

## Model

![Being-H0.5 arm and hand branches, multiscale adapter, and fingertip supervision](docs/architecture.png)

[SVG](docs/architecture.svg)

The hand expert uses arm–hand cross-attention and fingertip geometry supervision. The vision-language backbone is frozen; the original action branch, adapter, and hand expert are trained. Single-arm and dual-arm policies are trained separately, starting from official Being-H0.5 weights and a randomly initialized hand expert.

## Results

| Tasks | Full-slot baseline | Multiscale + hand expert |
|---|---:|---:|
| Single-arm · 6 tasks | 71.0% | **77.7%** |
| Dual-arm · 5 tasks | 40.0% | **45.2%** |
| All · 11 tasks | 56.91% | **62.91%** |

Project-reported success rates with 50 episodes per task. See [per-task results and provenance](results/README.md) for details and reproduction limits.

## Getting started

```bash
git clone https://github.com/MERCYAI/BeingH05_dex.git
cd BeingH05_dex
bash scripts/install_envs.sh
```

Requires Linux, Python 3.10 / 3.11, and a CUDA build toolchain. The repository includes fresh 50k-step training configurations; datasets, model weights, and continuation-training scripts are not included.

- [Setup](docs/setup.md): environments, official weights, and `rand_obj` data.
- [Baseline](baseline/README.md): full-slot training on all 11 tasks.
- [Hand expert](experiments/hand_expert/README.md): separate single-arm and dual-arm training.
- [Evaluation](evaluation/README.md): closed-loop runs and optional success videos.
