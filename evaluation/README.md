# 闭环评测：方式 2

入口支持原生完整槽位 baseline，以及分别训练的 single-arm / dual-arm 手部 expert。
必须显式提供已经完成 DexJoCo 后训练的 checkpoint。官方 Being-H05-2B 是初始化权重，不能直接代替任务策略；随机手部 expert 也不能作为已训练模型评测。

## 固定协议

协议 ID：`async_h16_r4_flow4_handblend_floor05_v1`。

| 参数 | 设置 |
|---|---|
| 任务 | 原版 DexJoCo，`rand_obj`，单臂 6 项、双臂 5 项 |
| 回合数 | 默认每任务 50 次 |
| Action horizon | 16 |
| Replan | 名义 4 步；剩余缓冲 ≤12 且没有待处理观测、动作或推理请求才再次预测 |
| Flow Matching | 4 步；臂手共同生成一个动作块 |
| 机械臂混合 | 平移线性插值；旋转 SO(3) 测地线插值 |
| 手部混合 | 新动作权重为 `max(0.5, (j+1)/(L+1))`，左右手分别应用 |
| 精度和 attention | BF16，原动作分支 FlashAttention-2；逐请求检查实际 CUDA kernel |
| 随机种子 | 默认 seed 0；每个任务内推理请求数连续递增，跨回合不重置 |
| RTC / MPG | 关闭 |
| 额外动力学随机化 / 视频 | 默认关闭；`--success-video` 可保留每任务首个成功视频 |

其中 `L` 是新旧动作的重叠长度，`j` 从 0 开始。机械臂新权重为 `(j+1)/(L+1)`；手部仅增加 0.5 下限。新动作块超出旧缓冲的尾部直接使用新动作。

新结果按观测时间戳对齐，已过期的预测前缀被丢弃。异步延迟会影响实际重规划间隔；`4` 不是控制频率，也不保证恰好每 4 个控制步生成一次动作块。

`evaluate.py` 基于经核实的历史客户端，原文件 SHA-256 为
`043c38eda483ae32fc555fc106750dc89625918081c2832ea34c79f661e8a38b`；
发布版仅增加可选成功视频采集、提前结束选项及相应结果标记，动作混合和推理调度条件不变。
它由 [DexJoCo](https://github.com/brave-eai/dexjoco) 的 MIT 代码修改而来，上游版本固定为
`8d23b0fab23b17a58c4b55f3942e17013aaf8267`。

历史方式 2 的以下行为也保留：

- 无推理预热。首个动作未返回时执行 `env.stay()`，仿真时间继续推进。
- 每个任务创建一次仿真环境，回合间复用 `env.reset()`，不重新分配逐回合 scene seed。
- 推理线程用 10 ms 轮询等待观测；每个控制步之前收取一次动作，未加入 step 后再次收取。
- 每任务重启策略服务，推理 seed 为 `seed + task-local request index`。

因此这不是后来的同步首动作、逐回合独立随机种子、两步过渡、硬替换或反馈延迟优化版本。相同 seed 也不代表不同异步运行严格配对；GPU 负载会改变推理到达时机和请求数量。

## 运行

在仓库根目录执行。先按根目录说明安装 Being-H 策略环境和 DexJoCo 仿真环境，并运行 `scripts/setup_sources.py` 安装固定版本仿真源码。以下路径均替换为自己的模型目录和 Python 环境。

```bash
# 原生槽位 baseline：同一个 11 任务 checkpoint 可评测全部任务
python evaluation/run.py \
  --policy baseline --checkpoint /path/to/baseline/0050000 \
  --robot-type all --gpus 0 1 2 3 \
  --policy-python /path/to/beingh-env/bin/python \
  --sim-python /path/to/sim-env/bin/python \
  --output outputs/baseline_method2

# 新单臂 expert：仅 6 个单臂任务
python evaluation/run.py \
  --policy expert --checkpoint /path/to/single_arm/0050000 \
  --robot-type single_arm --gpus 0 1 \
  --policy-python /path/to/beingh-env/bin/python \
  --sim-python /path/to/sim-env/bin/python \
  --output outputs/expert_single_method2

# 新双臂 expert：仅 5 个双臂任务
python evaluation/run.py \
  --policy expert --checkpoint /path/to/dual_arm/0050000 \
  --robot-type dual_arm --gpus 2 3 \
  --policy-python /path/to/beingh-env/bin/python \
  --sim-python /path/to/sim-env/bin/python \
  --port-base 19010 --output outputs/expert_dual_method2
```

`--gpus` 指物理 GPU 编号；任务按顺序轮流分配到各卡队列，每卡按任务依次执行。一个任务的 50 次回合由同一策略服务完成，保持历史任务内连续随机数规则。EGL 按 GPU UUID 解析实际设备，避免 CUDA 与渲染设备编号不一致。

仿真需要可工作的 **NVIDIA EGL/OpenGL 驱动**，仅安装 CUDA 或系统 Mesa 不够。若系统通过私有驱动目录提供 NVIDIA GL，请在运行前设置其实际 `__EGL_VENDOR_LIBRARY_FILENAMES` 和 `LD_LIBRARY_PATH`；例如：

```bash
export __EGL_VENDOR_LIBRARY_FILENAMES=/path/to/nvidia/share/glvnd/egl_vendor.d/10_nvidia.json
export LD_LIBRARY_PATH=/path/to/nvidia/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

默认保留这些运行环境变量，并在 `plan.json` 中记录。设备身份优先使用 EGL 的 CUDA UUID；未提供 `EGL_NV_device_cuda` 时，可通过 EGL 返回的 DRM 节点、`/sys/class/drm/<node>/device` 的真实 PCI 地址和 `nvidia-smi` 的 PCI/UUID 对照精确匹配，绝不假设 EGL/DRM 编号等于 GPU 编号。软件 EGL 设备被拒绝；DRM 身份匹配也不能代替正确驱动和实际渲染能力检查。

可增加 `--tasks bimanual_hanoi` 仅运行某任务，或 `--dexjoco-root /path/to/dexjoco` 指定已安装的仿真源码。默认 50 次和 seed 0 可通过 `--episodes` / `--seed` 修改，但这种结果必须另行标注设置。

默认策略和仿真解释器分别为仓库根目录的 `.venv-policy/bin/python`、`.venv-sim/bin/python`；按根目录安装脚本创建环境时可省略上面两个解释器参数。

增加 `--check-only` 会验证模型文件、训练任务集合、配置并打印计划，**不加载模型、不启动仿真**。它仍会读取模型文件计算 SHA-256，因此大 checkpoint 的检查可能需要一段时间。

单臂和双臂 expert 使用不同 checkpoint；入口拒绝把两者混为一次 `--robot-type all`。推理统一使用 `experiments/hand_expert/vendor/Being-H05` 的已优化 runtime，与历史方式 2 的 baseline 推理相同。baseline 仍保留原生完整槽位，且拒绝加载独立手部分支；不会因为共用 runtime 而自动变成 expert。

读取已有模型时，`checkpoint_stage_step` 表示该阶段保存步数，`checkpoint_step` 表示累计步数。如果模型带有 `continuation.json`，入口核验其中的 `base_training_steps + completed_updates == cumulative_training_steps`，并将该文件和 `runtime_state.json` 一并纳入 SHA-256 身份检查。这只是读取已有推理权重的元数据，不提供续训入口。

## 每任务保留一个成功视频

在上述命令末尾加 `--success-video`。默认仍完成每任务 50 次，成功率分母不变；只保存首次成功回合，之后不再采集图像。若 50 次均失败，`success_video.json` 明确记录未获得成功视频，不伪造演示。

```bash
python evaluation/run.py \
  --policy expert --checkpoint /path/to/single_arm/checkpoint \
  --robot-type single_arm --gpus 0 1 --episodes 50 \
  --success-video --output outputs/expert_single_method2_video
```

每任务输出一个 `success_video.mp4`，横向拼接配置中的相机视角；`success_video.json` 记录回合号、帧数和抽帧步长。图像来自环境已经生成的缓存，不额外调用渲染，也不额外调用策略。帧先保存在 CPU 内存中，回合结束且待处理推理请求排空后才进行编码；失败回合直接释放帧，不产生失败视频。默认每任务采集缓冲约 512 MiB，可用 `--video-buffer-mib` 调整。长回合逐次将抽帧步长加倍，并保留末帧；末帧临时最多额外占用一组相机图像的内存。

**录像不能保证与无录像评测完全相同的异步时序。** 缓存复制消耗 CPU/内存，其他并行任务的编码也可能改变共享资源负载，进而改变预测到达时机。控制逻辑、随机数规则和混合公式保持不变，但有录像的结果须标注录像模式，不能宣称与历史无录像运行严格配对。结果 metadata 会保存这一限制；视频按原客户端名义 30 fps 与抽帧步长换算播放速度，不代表测量到的实时控制频率。

仅采集演示时，可同时增加 `--stop-after-first-success`：每任务最多尝试 `--episodes` 次，首次成功后停止。此时 summary 标为 `first_success_collection`，`success_rate` 为 `null`，不把“试到成功”为止的数据当作固定 50 次成功率。正式 50 次评测不要加这个选项。

若每任务只需 **3 个成功视频**，使用 `--success-video --success-video-count 3 --stop-after-video-quota`。保存第 3 个后立即进入下一任务；`--episodes` 仅为最大尝试数。可加 `--import-success-videos /path/to/previous_run`，核验相同 checkpoint、控制协议及成功回合后，将已有视频计入这 3 个。来源文件保留，新视频使用编号名称，清单记录来源和 SHA-256。此模式标为 `success_video_collection`，不输出成功率；达到尝试上限但未收齐时标记 `incomplete`。

## 输出、停止和验证边界

输出包含 `plan.json`、实际 GPU/EGL 映射、模型 SHA-256、每任务日志、`episodes.json`、`run_metadata.json`、`summary.json` 和子进程退出记录。总成功率从完成回合数求和计算；未完成任务不会生成一份看似完整的总分。不读取历史最佳分，不按回合拼接最高结果。

输出目录必须不存在。脚本以前台方式运行；Ctrl+C 或向主进程发送 SIGTERM 会终止它自己启动的策略和仿真进程。没有自动重试、资源抢占或停止其他用户进程的逻辑。多次评测请使用独立输出目录和空闲端口。

```bash
# CPU 检查：混合、延迟裁剪、统计、成功视频保留及累计 checkpoint 步数
python -m unittest discover -s evaluation/tests -v
```

数值测试需要 NumPy 和 SciPy；缺少时标为跳过。发布检查不等于已重新运行 2B 模型训练或完整 GPU 闭环评测；仓库中的历史/用户汇总结果按根目录的来源说明解释。
