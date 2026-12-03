# 环境与数据准备

推荐 Linux、NVIDIA GPU、支持 CUDA 12.8 的驱动及 CUDA 编译工具链。历史训练采用 4 张 GPU；原配置按 A100 80GB 级别资源准备，token 动态打包的显存占用取决于实际样本。提供的配置未在任意显存规格上重新验证。

策略环境采用 Python 3.10、PyTorch 2.7.1、BF16 和 FlashAttention-2 2.8.3；仿真环境采用 Python 3.11、MuJoCo 3.4.0 和 NumPy 1.26.4。两者分开安装以避免 NumPy 版本冲突。

```bash
git clone https://github.com/MERCYAI/BeingH05_dex.git
cd BeingH05_dex
# 需要本机已有 python3.10、python3.11、git 和 CUDA 编译工具链。
bash scripts/install_envs.sh
```

安装脚本只在仓库下创建 `.venv-policy`、`.venv-sim`、`third_party`，不会启动训练。也可按 `requirements-policy.txt` / `requirements-sim.txt` 手动安装。PyTorch3D 使用固定官方源码的无扩展安装，提供本项目需要的纯 PyTorch 旋转变换；不依赖非官方预编译 wheel。

固定的官方模型与数据：

```bash
# 权重约 11.2 GB；脚本按记录的大小和 SHA-256 校验。
.venv-policy/bin/python scripts/download_assets.py weights
# 只下载原版 DexJoCo 的 rand_obj；不下载 rand_full。
.venv-policy/bin/python scripts/download_assets.py dataset
.venv-policy/bin/python scripts/prepare_data.py
```

下载脚本支持 `--dry-run` 和 `--destination`。数据转换将官方 LeRobot v3 表重组为训练 reader 的 v2.1 布局，保留视频偏移和任务统计；默认视频使用符号链接，因此应保留原始数据目录。

默认路径及覆盖变量：

| 内容 | 默认位置 | 覆盖方式 |
|---|---|---|
| 官方预训练模型 | `checkpoints/Being-H05-2B` | `BEINGH_CHECKPOINT` |
| 转换后的训练数据 | `datasets/beingh_v21` | `DEXJOCO_DATA_ROOT` |
| 当前训练源码 | 对应实验的 `vendor/Being-H05` | `BEINGH_SOURCE` |
| 启动 Python | 当前环境 Python | `PYTHON_BIN` |
| 训练 GPU | `0,1,2,3` | `CUDA_VISIBLE_DEVICES`，需 4 张卡 |

安装后可继续阅读[基线训练](../baseline/README.md)、[单臂 / 双臂训练](../experiments/hand_expert/README.md)或[闭环评测](../evaluation/README.md)。
