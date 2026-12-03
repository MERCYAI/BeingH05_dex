# Being-H0.5 × DexJoCo

基于 **Being-H0.5** 的槽位式动作架构，面向原版 **DexJoCo** 开展灵巧手后训练与闭环控制实验。仓库包含完整槽位基线，以及按单臂、双臂分别训练的 **Action U-Net 风格多尺度适配器＋独立手部 Action Expert**。

项目报告的单臂、双臂成功率分别为 **77.7%** 和 **45.2%**；11 个任务的精确总体均值为 **62.91%**。这些是项目最终汇总值，历史结果对应的权重身份与重测选择清单尚未完整随仓库发布，不能据此保证重新训练一次就得到相同分数。详见 [结果与来源](results/README.md)。

本次发布包括三套**从官方预训练权重开始的 50k 后训练**、数据适配、模型实现和历史**评测方式 2**。不包含续训入口、模型权重、数据集和运行日志。

## 模型设计

基线保留 Being-H0.5 的完整臂手动作槽位，11 个 `rand_obj` 任务联合训练。新版本将单臂 6 个任务和双臂 5 个任务分开训练：

```mermaid
flowchart LR
    V[视觉语言特征] --> A[原动作专家]
    A --> M[时序多尺度适配器 16→8→4→8→16]
    M --> D[原 action decoder]
    D --> ARM[机械臂动作]
    M --> C[臂手 cross-attention]
    D --> C
    V --> H[独立手部 Flow expert]
    C --> H
    H --> HAND[灵巧手关节动作]
    HAND --> FK[训练时指尖几何监督]
```

- **多尺度适配器**位于原动作专家与原 `action_decoder` 之间，借鉴 [ActionUNet](https://github.com/Di-Zhu123/ActionUNet) 的时序多尺度思想；这是面向 Being-H0.5 的特征适配实现，不是原论文完整模型的移植。
- **手部 expert** 随机初始化，4 层、512 维、8 个注意力头；读取手部状态、加噪动作和 Flow 时间，并对臂部特征、预测末端轨迹及视觉特征进行注意力交互。
- 原生手部 **action 输入置零**，原生手部 action 输出由 expert 替代；手部 **state 观测保留**。双臂版本由一个联合手部 expert 输出左右手共 32 维动作。
- 指尖几何监督使用 Allegro 正运动学与训练动作目标，权重为 0.01；它不使用闭环评测时的任务真值来修正动作。
- 当前实现通过 cross-attention 和残差连接协调臂手，**没有单独的可学习门控层**。`arm_gradient_scale=0.1` 仅缩放手部损失回传到臂部条件的梯度。
- 多尺度结构用于研究动作时序建模；本仓库未提供独立的动作平滑度统计来证明其改善幅度。

## 结果

每个任务、每个模型评测 50 次，均采用本文定义的方式 2。表中结果为项目报告值。

| 任务 | 完整槽位基线 | 多尺度＋手部 expert |
|---|---:|---:|
| 点击鼠标 | 72% | 78% |
| 折叠眼镜 | 66% | 70% |
| 锤钉子 | 74% | 78% |
| 提桶 | 86% | 88% |
| 夹钳子 | 46% | 64% |
| 浇花 | 82% | 88% |
| **单臂均值** | **71.00%** | **77.67%** |
| 双臂装配 | 10% | 16% |
| 汉诺塔 | 36% | 40% |
| 微波炉烹饪 | 82% | 82% |
| 双臂拍照 | 42% | 52% |
| 解锁 iPad | 30% | 36% |
| **双臂均值** | **40.00%** | **45.20%** |
| **全部 11 个任务** | **56.91%（313/550）** | **62.91%（346/550）** |

总体从各任务原始成功次数汇总，不对已舍入的单臂/双臂均值再次加权。机器可读数据位于 [results/task_results.csv](results/task_results.csv) 和 [results/results.json](results/results.json)。

## 目录

```text
baseline/                  原生完整槽位：11 任务联合 50k
experiments/hand_expert/    单臂 / 双臂分开训练：多尺度、手部 expert、FK
evaluation/                方法 2 客户端、策略服务和多 GPU 调度
scripts/                   固定版本依赖、权重下载、数据转换、仓库检查
configs/                   官方权重文件校验信息
results/                   最终报告结果与来源说明
licenses/                  上游许可证
```

两份 `vendor/Being-H05` 保留真实实验使用的模型与运行时源码快照，详见 [来源说明](THIRD_PARTY_NOTICES.md)。`baseline` 与 `hand_expert` 的训练运行时互相隔离；评测按历史方式 2 使用发布的推理运行时。

## 环境准备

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

## 首次 50k 训练

| 参数 | 基线 | 新单臂 / 新双臂 |
|---|---:|---:|
| 任务数 | 11，联合 | 6 / 5，分开 |
| 初始化 | 官方 Being-H05-2B | 官方 Being-H05-2B＋随机手部 expert |
| 步数 / 保存间隔 | 50,000 / 5,000 | 50,000 / 5,000 |
| 原分支学习率 | 1e-4 | 1e-5 |
| 新模块学习率 | 不适用 | 1e-4 |
| 每卡 token 打包预算 | 10,240 | 4,096 |
| 数据 workers / 梯度累积 | 8 / 1 | 4 / 1 |
| 梯度重计算 | 关闭 | 关闭 |

表中的 token 预算是动态序列打包目标，不等同于固定样本 batch size；硬上限分别为 10,752 和 4,608 tokens。基线训练视觉、语言及动作分支；新版本冻结视觉语言主干，训练原动作分支、动作/状态编码器、多尺度适配器、手部 expert 等模块；完整细节见各实验配置与说明。

```bash
export PYTHON_BIN="$PWD/.venv-policy/bin/python"

# 轻量配置检查，不加载完整模型，也不启动训练。
"$PYTHON_BIN" baseline/train.py --verify-only
"$PYTHON_BIN" experiments/hand_expert/train.py \
  --config experiments/hand_expert/configs/single_arm.json --verify-only
"$PYTHON_BIN" experiments/hand_expert/train.py \
  --config experiments/hand_expert/configs/dual_arm.json --verify-only

# 以下是三个独立作业，按需选择一个运行。
CUDA_VISIBLE_DEVICES=0,1,2,3 bash baseline/launch.sh --train
CUDA_VISIBLE_DEVICES=0,1,2,3 bash experiments/hand_expert/launch.sh single_arm --train
CUDA_VISIBLE_DEVICES=0,1,2,3 bash experiments/hand_expert/launch.sh dual_arm --train
```

入口会检查任务集合、模型和数据，不允许单臂/双臂 expert 混用任务，也不从历史微调 checkpoint 续训。配置准备和完整数据检查命令见 [baseline](baseline/README.md) 与 [hand expert](experiments/hand_expert/README.md)。

## 闭环评测：方式 2

协议 ID：`async_h16_r4_flow4_handblend_floor05_v1`。

- 每次预测 16 步，Flow 推理 4 步；异步执行，缓冲剩余不超过 12 步且无请求在途时重规划，因而 R4 是名义间隔。
- 新动作到达后按观测时间戳裁去过期前缀。重叠长度为 `L` 时，第 `j` 个位置的新动作权重为 `t=(j+1)/(L+1)`。
- 手臂平移按 `t` 线性混合，旋转作 SO(3) 插值；手部新动作权重为 `max(0.5,t)`。双臂两只手使用相同规则。
- 保留历史任务内连续请求随机种子、环境 `reset()`、首次等待时保持姿态并推进仿真、10ms 轮询和 step 前收取动作的时序。
- 每任务 50 次，`rand_obj`，seed 0，不额外随机化动力学、不保存视频。

这套协议不包含后续实验的两步过渡、权重恒 1、逐回合独立种子、首动作同步等待或反馈缓存优化。固定 seed 也不等于跨 GPU 负载的严格逐回合配对。

```bash
# 先填写自己训练所得的 checkpoint 路径；这里的路径是占位示例。
.venv-policy/bin/python evaluation/run.py \
  --policy baseline --checkpoint /path/to/baseline/0050000 \
  --robot-type all --gpus 0 1 2 3 --output outputs/baseline_method2

.venv-policy/bin/python evaluation/run.py \
  --policy expert --checkpoint /path/to/single_arm/0050000 \
  --robot-type single_arm --gpus 0 1 --output outputs/expert_single_method2

.venv-policy/bin/python evaluation/run.py \
  --policy expert --checkpoint /path/to/dual_arm/0050000 \
  --robot-type dual_arm --gpus 2 3 --output outputs/expert_dual_method2
```

仅测汉诺塔可追加 `--tasks bimanual_hanoi`；环境路径可用 `--policy-python`、`--sim-python` 指定。输出目录必须是新目录，不自动挑选较高成功率的回合。评测入口的参数、检查方式和结果格式见 [evaluation/README.md](evaluation/README.md)。

## 验证与复现边界

发布前检查包括配置与任务划分、训练入口、模型 CPU 单元测试、方法 2 的混合与控制循环一致性、结果聚合，以及源码和文档路径检查。发布流程没有重新进行完整 50k 训练或 550 次闭环评测，也没有验证在全新机器安装后的端到端 GPU 运行。

```bash
python scripts/check_repository.py
.venv-policy/bin/python -m unittest discover -s evaluation/tests -v
CUDA_VISIBLE_DEVICES= .venv-policy/bin/python -m unittest discover -s baseline/tests -v
export PYTHON_BIN="$PWD/.venv-policy/bin/python"
(cd experiments/hand_expert && CUDA_VISIBLE_DEVICES= "$PYTHON_BIN" -m unittest discover -s tests -p 'test_*.py' -v)
```

训练检查参见实验目录内说明。所报告的成功率不应被理解为独立门控或动作平滑度改善的消融证据。

## 致谢

感谢 [Being-H](https://github.com/BeingBeyond/Being-H)、[DexJoCo](https://github.com/brave-eai/dexjoco) 和 [ActionUNet](https://github.com/Di-Zhu123/ActionUNet)。代码来源、固定版本和许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
