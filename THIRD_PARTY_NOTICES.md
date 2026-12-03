# 来源与许可证

本仓库保留用于 DexJoCo 实验的代码快照，不包含预训练权重、训练数据或仿真网格资产。

| 来源 | 固定版本 | 用途与许可 |
|---|---|---|
| [Being-H](https://github.com/BeingBeyond/Being-H) | `27ec67b84ac6c8e55f95408205e1ad7ba8bec253` | Being-H0.5 模型、训练工具；Apache-2.0，见 `licenses/Being-H-APACHE-2.0.txt` |
| [DexJoCo](https://github.com/brave-eai/dexjoco) | `8d23b0fab23b17a58c4b55f3942e17013aaf8267` | 仿真环境、任务配置、评测客户端；MIT，见 `licenses/DexJoCo-MIT.txt` |
| [Being-H05-2B](https://huggingface.co/BeingBeyond/Being-H05-2B) | `bb31ffcf7d67a8d5ec82d715d5e1678581ef6374` | 官方初始化权重，另行下载，遵守其模型许可 |
| [DexJoCo LeRobot 数据](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot) | `5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3` | 使用 `rand_obj` 的 11 个任务，另行下载，遵守数据许可 |
| [PyTorch3D](https://github.com/facebookresearch/pytorch3d) | `f34104cf6ebefacd7b7e07955ee7aaa823e616ac` | 安装脚本下载其官方源码，以无扩展模式安装旋转变换依赖；许可保留在下载目录 |

`baseline/vendor/Being-H05` 和 `experiments/hand_expert/vendor/Being-H05` 是由上述 Being-H 版本派生的实验快照。它们包含项目使用的兼容性及运行时修改，并非未改动的上游 checkout。分别保留快照是为了避免基线训练和新模型训练相互覆盖。

项目增加的数据适配、训练入口、时序多尺度适配器、手部 expert、几何监督和评测整理代码与这些快照一起发布。评测客户端基于 DexJoCo 客户端扩展；其来源许可不因仓库顶层许可而改变。

多尺度动作特征适配器借鉴 [ActionUNet](https://github.com/Di-Zhu123/ActionUNet) 的多尺度时序建模思想。本仓库在 Being-H0.5 动作专家和原 action decoder 之间实现适配器，未直接移植该项目的完整方法，也不宣称复现其论文结果。
