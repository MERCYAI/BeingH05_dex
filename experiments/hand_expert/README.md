# 多尺度适配器与独立手部 expert

本目录只提供两种独立首训：`configs/single_arm.json` 含 6 个单臂任务，`configs/dual_arm.json` 含 5 个双臂任务。各自从官方 Being-H05-2B 初始化，手部 expert 随机初始化；均使用 `rand_obj`，训练 50,000 步、每 5,000 步保存，不混合单双臂数据。

原生手部 action 输入置零，手部 state 保留，手部输出由独立 4 层 Transformer Flow expert 替代。臂手条件通过 cross-attention 交互，多尺度适配器插入动作专家与原 action decoder 之间，加入指尖 FK 损失。视觉语言主干冻结，原动作分支及动作/状态编码器可训练；原分支学习率 `1e-5`，新增模块 `1e-4`。使用 cosine 衰减、2,000 步 warmup、最低学习率 `1e-7`；每卡 token 打包目标 4,096，4 个 workers，梯度累积 1，BF16 与 FlashAttention-2，单双臂均关闭梯度重计算。不包含独立可学习门控层或续训入口。

从仓库根目录执行；`single_arm` 可替换为 `dual_arm`：

```bash
export PYTHON_BIN="$PWD/.venv-policy/bin/python"
"$PYTHON_BIN" experiments/hand_expert/train.py \
  --config experiments/hand_expert/configs/single_arm.json --verify-only
# 加 --check-paths 校验完整官方权重 SHA-256 和数据 metadata；不加载模型。
"$PYTHON_BIN" experiments/hand_expert/train.py \
  --config experiments/hand_expert/configs/single_arm.json --verify-only --check-paths
# 只写一个新的静态配置目录。
bash experiments/hand_expert/launch.sh single_arm --prepare
# 显式启动四卡新训练，两个任务分区分别启动。
CUDA_VISIBLE_DEVICES=0,1,2,3 bash experiments/hand_expert/launch.sh single_arm --train
```

输出为 `runs/single_arm/<run-id>` 或 `runs/dual_arm/<run-id>`，已有目录不会覆盖。`BEINGH_CHECKPOINT`、`DEXJOCO_DATA_ROOT`、`BEINGH_SOURCE`、`PYTHON_BIN` 的含义与根 README 一致；默认使用此目录附带的 Being-H05 源码，而非基线源码。

无需权重、数据或 GPU 的模型与入口测试：

```bash
export PYTHON_BIN="$PWD/.venv-policy/bin/python"
(cd experiments/hand_expert && CUDA_VISIBLE_DEVICES= "$PYTHON_BIN" -m unittest discover -s tests -p 'test_*.py' -v)
```

这些 CPU 测试检查手部替换、梯度路径、FK 与参考 Jacobian、多尺度初始恒等映射、checkpoint 严格加载和任务隔离，不构成完整四卡训练或闭环成功率的复现。
