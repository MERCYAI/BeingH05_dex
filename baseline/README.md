# 原生槽位基线

从官方 `BeingBeyond/Being-H05-2B` 权重开始，原版 DexJoCo 的 11 个 `rand_obj` 任务联合训练 50,000 步，每 5,000 步保存。完整臂手槽位保留，视觉、语言及动作分支均参与训练。学习率为 `1e-4`，cosine 衰减，warmup 2,000 步，最低学习率 `1e-7`；每卡 token 打包目标 10,240，8 个数据 workers，梯度累积 1，BF16，关闭梯度重计算，启用训练图像 color jitter。

从仓库根目录执行：

```bash
export PYTHON_BIN="$PWD/.venv-policy/bin/python"
# 只检查静态配置。
"$PYTHON_BIN" baseline/train.py --verify-only
# 逐个校验官方权重 SHA-256、数据转换来源及每任务 metadata；不加载模型。
"$PYTHON_BIN" baseline/train.py --verify-only --check-paths
# 创建一个新的静态准备目录，不启动训练。
"$PYTHON_BIN" baseline/train.py --prepare
# 显式启动四卡训练；这是单独的新作业。
CUDA_VISIBLE_DEVICES=0,1,2,3 bash baseline/launch.sh --train
```

`--prepare` 与 `--train` 各自创建新的 `baseline/runs/<run-id>`，训练不会复用准备目录。已有目录会被拒绝；没有续训入口。模型默认来自仓库 `checkpoints/Being-H05-2B`，数据来自 `datasets/beingh_v21`，可用 `BEINGH_CHECKPOINT`、`DEXJOCO_DATA_ROOT` 指向外部存储。代码默认使用本目录的 `vendor/Being-H05`，仅显式设置 `BEINGH_SOURCE` 时覆盖。

无需权重和数据的 CPU 检查：

```bash
CUDA_VISIBLE_DEVICES= "$PYTHON_BIN" -m unittest discover -s baseline/tests -v
```

此入口保留历史基线的完整训练配置。保存的 optimizer/scheduler 是训练产物；本次源码发布仅提供从官方权重开始的首次 50k 训练。
