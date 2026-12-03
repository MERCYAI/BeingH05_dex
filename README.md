# Being-H0.5 × DexJoCo

基于 **Being-H0.5**，面向原版 **DexJoCo** 开展灵巧手后训练与闭环控制实验。保留完整臂手槽位基线，并构建 **Action U-Net 风格多尺度适配器＋独立手部 Action Expert**，通过臂手 cross-attention 与指尖几何监督学习灵巧操作。

## 模型结构

![Being-H0.5 的臂手分支、多尺度适配器与训练时指尖几何监督](docs/architecture.png)

[SVG 源图](docs/architecture.svg)

新版本冻结视觉语言主干，训练原动作分支、多尺度适配器和手部 expert。原生手部 action 槽位置零，手部 state 观测保留；独立 expert 接管手部输出。单臂 6 个任务、双臂 5 个任务分别训练，均从官方权重与随机初始化的手部 expert 开始。当前实现没有独立的可学习门控层。

## 闭环结果

| 任务范围 | 完整槽位基线 | 多尺度＋手部 expert |
|---|---:|---:|
| 单臂 · 6 个任务 | 71.0% | **77.7%** |
| 双臂 · 5 个任务 | 40.0% | **45.2%** |
| 全部 · 11 个任务 | 56.91% | **62.91%** |

以上为项目报告的最终汇总，采用评测方式 2，每任务 50 次；历史 checkpoint 与重测来源尚未逐项核验，详见[逐任务结果与来源说明](results/README.md)。

## 快速开始

```bash
git clone https://github.com/MERCYAI/BeingH05_dex.git
cd BeingH05_dex
bash scripts/install_envs.sh
```

需要 Linux、Python 3.10 / 3.11 和 CUDA 编译工具链；完整硬件与依赖说明见下表。仓库提供从官方预训练权重开始的首次 50k 训练配置，包含模型和数据适配代码，不包含训练数据、模型权重或续训入口。

| 入口 | 内容 |
|---|---|
| [环境与数据准备](docs/setup.md) | 安装、官方权重下载、`rand_obj` 数据转换与路径设置 |
| [基线训练](baseline/README.md) | 完整槽位，11 个任务联合训练 |
| [单臂 / 双臂训练](experiments/hand_expert/README.md) | 独立任务分区、多尺度适配器与手部 expert |
| [闭环评测](evaluation/README.md) | 方式 2、多 GPU 运行与可选成功视频保存 |

## 致谢与许可

感谢 [Being-H](https://github.com/BeingBeyond/Being-H)、[DexJoCo](https://github.com/brave-eai/dexjoco) 和 [ActionUNet](https://github.com/Di-Zhu123/ActionUNet)。多尺度模块借鉴 Action U-Net 的时序建模思想；具体来源与许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [LICENSE](LICENSE)。
