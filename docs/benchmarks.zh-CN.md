# 性能与训练验证

下文保留早期即时执行和同步 GEMM 的版本化基线。新的[计算图实测](gpu-benchmarks.zh-CN.md)分别测量主机计划、设备常驻、全量往返、算子融合和缓冲区复用。现行 Metal 插件由多个源文件组成，请按[后端指南](backends.md)构建。

这份记录回答三个问题。Tensail 的矩阵路径能否用上本机加速，完整训练更新还要花多少时间，训练得到的策略能否由独立框架加载并运行。数字来自同一台机器，不能代表其他硬件、其他矩阵形状或不同版本的排名。

## 环境与方法

- 2026-12-27，Apple M4，10 核 CPU，16 GiB 统一内存，macOS 26.5.2 arm64，Apple Clang 21.0.0。
- `moon 0.1.20261218`，`moonc v1.0.0-rc3+59b6157b9`。Native release。CPU 与 PPO 的三轮基准使用 [3546604](https://github.com/moonbit-community/Tensail/tree/35466047982f965588b9fdcb4c12ec8d1d314a83)，随后 [43dde6e](https://github.com/moonbit-community/Tensail/tree/43dde6e14fe965d2067d3e6dbaa0018f4aa5e144) 改变了 Metal 临时缓冲区管理。下文单列这次 GPU 复测。
- [算子基准](../src/kernels_bench_test.mbt)使用公开 API，输入预建，计时包含结果分配和必要的布局转换。使用 `@bench.T.keep` 消费结果。常规矩阵输入为按行排列的 `(i % 31 - 15) / 16`。除特别说明，均为 F32。Accelerate 由系统管理线程，未强制设置其线程数。
- 依次运行不同包，每项由 MoonBit benchmark 完成 10 组采样。重复三轮，下表报告**每轮均值的中位数**，括号内为三轮均值的最小值与最大值。没有从多次试验中挑最快一轮。CPU 温度、调度和其他进程会影响结果。初次编译与进程启动时间不计。
- `Portable` 表示同一 Native 可执行路径设置 `TENSAIL_BLAS=off`，禁用动态 BLAS、LAPACK、vForce 和 Metal。它与 WebAssembly 或 JS 的运行时间无关。

从仓库根目录逐条运行以下命令，重复三轮。原始实现也在每轮的 CPU 与 PPO 之间运行一次单独的 Metal 基准。

```sh
moon version --all
moon bench --target native --release --deny-warn --jobs 1 -p ZSeanYves/tensail
moon bench --target native --release --deny-warn --jobs 1 -p ZSeanYves/tensail/examples/ppo
TENSAIL_BLAS=off moon bench --target native --release --deny-warn --jobs 1 -p ZSeanYves/tensail
TENSAIL_BLAS=off moon bench --target native --release --deny-warn --jobs 1 -p ZSeanYves/tensail/examples/ppo
```

## CPU 算子

单位均为微秒。除矩阵乘法和另注形状，输入为 256 × 256。第三列的库加速只作用于有对应符号的内核，例如普通逐元素加法在两种设置下使用同一段 MoonBit 代码。

| 工作负载 | Tensail Portable | Tensail + Accelerate | PyTorch CPU 参考 |
| --- | ---: | ---: | ---: |
| 64 阶 GEMM | 22.30 (22.25–22.52) | 1.45 (1.30–1.52) | 1.52 |
| 256 阶 GEMM | 1,150 (1,140–1,190) | 25.61 (25.27–25.70) | 23.11 |
| 256 阶 GEMM，右侧为转置视图 | 1,180 (1,170–1,180) | 27.96 (27.69–28.10) | 25.82 |
| 256 阶 GEMM，F64 | 2,190 (2,180–2,200) | 91.53 (83.79–96.35) | 未测 |
| 512 阶 GEMM | 8,620 (8,600–8,700) | 168.37 (164.61–230.19) | 153.66 |
| 转置视图 | 0.065 (0.064–0.066) | 0.063 (0.062–0.082) | 未测 |
| 转置后打包为连续内存 | 40.82 (40.60–42.34) | 40.86 (40.62–44.09) | 未测 |
| 逐元素相加 | 5.46 (5.41–5.52) | 5.42 (5.39–5.82) | 6.56 |
| 行偏置广播 | 5.56 (5.50–5.58) | 5.59 (5.56–5.63) | 4.88 |
| 沿第 0 维求和 | 10.25 (10.20–10.50) | 10.31 (10.22–10.32) | 3.86 |
| 沿第 1 维求和 | 17.40 (17.31–17.43) | 17.27 (17.26–17.33) | 3.74 |
| tanh | 392.54 (390.45–393.34) | 37.88 (37.77–38.02) | 155.67 |
| exp | 170.09 (169.84–170.18) | 22.84 (22.82–22.87) | 44.86 |
| ReLU | 3.84 (3.74–4.18) | 4.08 (3.75–4.13) | 5.75 |
| 末轴 softmax | 247.96 (246.87–250.03) | 71.76 (71.49–71.96) | 63.49 |
| 末轴 LayerNorm，无仿射层 | 43.22 (43.22–43.90) | 43.49 (43.27–43.95) | 18.14 |
| 卷积 [4,4,64,64] × [32,4,3,3] | 1,650 (1,650–1,660) | 177.40 (175.89–179.10) | 119.59 |
| F64 128 阶求解，8 个右端 | 507.27 (504.84–507.65) | 61.32 (61.04–61.50) | 48.45 |
| F64 128 阶 Cholesky | 266.25 (265.26–266.46) | 44.19 (44.05–44.32) | 26.93 |

**如何看 PyTorch 列。** 另一次独立测量使用 Python 3.11、PyTorch 2.16.0 CPU，构建信息为 `BLAS_INFO=accelerate`，`torch.set_num_threads(1)`。计时器为 [torch.utils.benchmark.Timer](https://docs.pytorch.org/docs/stable/benchmark_utils.html)，`num_threads=1`，`blocked_autorange(min_run_time=1.0)`，列出中位数。相同的形状、精度和周期输入，均不追踪梯度。普通 GEMM 为 `torch.mm(x, y)`，y 是预先克隆的独立矩阵。转置项为 `torch.mm(x, y.T)`，Tensail 提前构造右转置视图。卷积步长 1、无偏置和填充。线性系统为 `A = X Xᵀ + I`。

两个工具的统计口径、调用边界、内存分配器和并行设置有差异。不能从微小差距推出普遍快慢。Tensail 的矩阵乘法在本机接近 PyTorch，同等形状的归约和归一化仍明显慢于 PyTorch。Tensail 为 F32 的归约和归一化使用 Double 累加，运算顺序也会与 PyTorch 不同。卷积的显式列展开会增加临时内存和复制开销。

## 与 MoonBit 其他包的同场测量

[独立工作区](../benchmarks/moon.work)只在运行对照时解析第三方依赖。[代码](../benchmarks/peers/peer_bench_test.mbt)先对同一对方阵执行四次不同实现的乘法，逐元素确认结果一致后才开始计时。输入分别为 `(i % 31 - 15) / 16`、`(i % 27 - 13) / 16`。这些二进制分数在所测长度下的内积可以用 F32 精确表示。

```sh
moon -C benchmarks/peers bench . --target native --release --deny-warn
TENSAIL_BLAS=off moon -C benchmarks/peers bench . --target native --release --deny-warn
```

下表为各次 `moon bench` 直接报告的均值 ± 标准差。第三方库的数据取第一条命令，Portable 取第二条命令。这里单独列出单位。第二次测量的系统负载波动较大，尤其是 Portable 256 项，保留实际波动。

| 被测调用 | 64 阶 | 256 阶 |
| --- | ---: | ---: |
| Tensail 0.1.0，Accelerate | 1.59 ± 0.06 µs | 25.36 ± 0.06 µs |
| Tensail 0.1.0，Portable | 23.01 ± 0.14 µs | 1.80 ± 0.41 ms |
| walkzzz/torch 0.1.373，`ops.matmul` | 50.21 ± 0.57 µs | 2.97 ± 0.007 ms |
| moonbitstack/moonvec 0.2.7，`matmul` | 14.75 ± 0.32 ms | 968.04 ± 18.15 ms |
| moonbitstack/moonggml 0.1.7，CPU 预留图 | 59.56 ± 0.51 µs | 2.28 ± 0.02 ms |

没有启用梯度。Tensail、torch.mbt 和 moonvec 均从公开的 eager 调用返回新结果。torch.mbt 的逻辑精度为 F32，主存储为 `Array[Double]`。moonggml 使用自己的 `mul_mat` 布局，右矩阵预先转置，建图、调度器初始化和 `reserve` 不计时，重复计时的是 `compute`。没有测试其他包的 GPU、量化路径或完整训练流水线。已有实现的源码入口见[生态调研](architecture.zh-CN.md#先看-moonbit-现有实现)。

## Metal 的收益与边界

[4096 阶 F32 基准](../src/accelerator_bench_test.mbt)计算 `A @ A.T`，包含新结果分配、主机到设备的输入处理、命令等待和设备到主机的回写。先按[配置说明](backends.md)编译插件，然后分别运行两条命令。

```sh
moon bench --target native --release --deny-warn --jobs 1 -p ZSeanYves/tensail -f accelerator_bench_test.mbt
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" moon bench --target native --release --deny-warn --jobs 1 -p ZSeanYves/tensail -f accelerator_bench_test.mbt
```

初次测得旧版 GPU 的三轮均值为 80.37、84.11、80.80 ms，同期 CPU 中位数为 81.90 ms。于是另做一组交替试验，每轮先运行每次重新分配的插件，再运行允许回收的缓冲区复用版，最后运行 CPU。下表单位为毫秒。

| 4096 阶完整调用 | 第一轮 | 第二轮 | 第三轮 | 三轮中位数 |
| --- | ---: | ---: | ---: | ---: |
| 每次分配 Metal 缓冲区 | 87.65 | 89.61 | 83.35 | 87.65 |
| 复用可回收缓冲区，43dde6e | 77.60 | 74.40 | 77.19 | 77.19 |
| Apple Accelerate | 85.74 | 83.86 | 86.36 | 85.74 |

复用版三个进程累计报告 45 次 GPU 完成、0 次 CPU 回退，计数包含预热和计时器校准。这个收益针对重复的大矩阵。首次使用、不断变换尺寸、较小网络都可能没有收益。默认仍需显式启用插件，且 M、N、K 各不小于 3072。

另用独立的本地调用方执行一次带偏移、填充和双侧转置的 `[3073,3203] @ [3203,3105]`。以可精确表示的二进制分数为输入，全部输出与 F64 CPU 参考舍入到 F32 后一致。`sum` 目标下两侧梯度也与直接行和、列和一致。共完成 3 次 Metal 调用，无回退。该检查验证布局和读写边界，不代表一般浮点输入无舍入误差。仓库内的[小尺寸回归测试](../src/matmul_test.mbt)覆盖转置、偏移、广播、跨调用复用和 NaN 后的覆盖写入。

## 训练更新开销

[基准模型](../src/examples/ppo/model_wbtest.mbt)包含两层共享的 tanh 编码器、一个离散策略头和一个价值头。小模型的观测和动作维度为 4、2，大模型为 24、6。以固定随机批次反复更新参数。每个 `step` 包含两个头的前向、截断损失、熵、价值损失、反向、梯度裁剪和 Adam 更新。环境交互、采样和 GAE 未计入。单位为微秒。

| 批次 B，隐藏宽度 H | Portable | Accelerate |
| --- | ---: | ---: |
| 推理 B1 H64 | 4.41 (4.41–4.44) | 2.41 (2.40–2.43) |
| 推理 B64 H64 | 99.31 (98.12–101.48) | 21.99 (21.97–22.16) |
| 更新 B64 H64 | 197.43 (194.80–197.82) | 69.82 (69.71–70.25) |
| 推理 B1 H256 | 49.13 (48.46–49.91) | 4.84 (4.80–4.89) |
| 推理 B256 H256 | 3,100 (3,100–3,130) | 197.48 (195.68–199.70) |
| 更新 B256 H256 | 6,030 (6,000–6,040) | 543.97 (542.58–549.21) |

## CartPole PPO

```sh
moon run src/examples/xor --target native --release
mkdir -p _build/actors
moon run src/examples/ppo --target native --release -- --export-dir "$PWD/_build/actors"
moon run src/examples/ppo --target native --release -- --eval "$PWD/_build/actors/actor-7.safetensors"
```

请为每次导出使用新目录。示例使用 create-new 语义。重复执行遇到同名文件会报错，避免覆盖旧模型。只运行训练时可去掉 `-- --export-dir ...`。使用 `--eval` 会单独加载推理网络并评估 100 局。加载器检查六个键、精度、形状和数值有限性，支持 PyTorch 按相同键名保存的权重。

**训练。** [MoonBit 示例](../src/examples/ppo/main.mbt)按 CartPole-v1 物理参数使用显式 Euler 积分，每回合至多 500 步。策略和价值头共享两层 64 单元 tanh。每轮采样 1,024 步，训练 4 个 epoch，每批 64 条，合计 48 轮、49,152 个环境步和 3,072 次优化器更新。GAE 取 γ=0.99、λ=0.95。每个小批次归一化优势，策略比率限制在 [0.8,1.2]，价值 MSE 系数 0.5，熵系数 0.01。训练奖励缩放到 0.1，评估计分保持环境原始尺度。Adam 学习率从 0.00075 按轮次线性递减，epsilon 为 1e−5，最大梯度范数为 0.5。

**评估。** 分别从三个种子重新初始化并训练。表中前两列评估值采用同一组 100 个独立于训练的起始状态，MoonBit 评估种子为 1979。训练日志中的 10 局进度分数使用另一组起点。外部评估重新用官方环境生成初始状态。

| 训练种子 | 训练前平均回报 | 训练后平均回报 | 官方环境 100 局，最低 / 平均 / 最高 |
| --- | ---: | ---: | ---: |
| 7 | 30.74 | 500 | 500 / 500 / 500 |
| 23 | 42.10 | 500 | 500 / 500 / 500 |
| 257 | 23.68 | 500 | 500 / 500 / 500 |

**独立加载协议。** 前面训练阶段完全使用 MoonBit。随后在 Python 3.11、PyTorch 2.16.0 CPU、safetensors 0.8.0、Gymnasium 1.4.0 和 Stable-Baselines3 2.9.2 上进行如下检查。

1. 对每个 `actor-<seed>.safetensors`，用 `safetensors.torch.load_file` 加载。用 PyTorch 建立 `Sequential(Linear(4,64), Tanh(), Linear(64,64), Tanh(), Linear(64,2))`，以 `strict=True` 加载状态。六个键为 `0.weight`、`0.bias`、`2.weight`、`2.bias`、`4.weight`、`4.bias`。权重是 F32，形状为 `[out,in]`，只导出策略需要的层。
2. 为每份权重新建 `make_vec_env("CartPole-v1", n_envs=10, seed=583108)`，使用[官方环境](https://gymnasium.farama.org/environments/classic_control/cart_pole/)。由适配器的 `predict` 对原始观测做一次无梯度前向，返回最终维度的 argmax 动作和空状态。
3. 通过 [evaluate_policy](https://stable-baselines3.readthedocs.io/en/master/common/evaluation.html) 执行 100 局，记录每局原始分数和时长。三份权重均严格加载成功，每份都运行了 50,000 步。SB3 只负责环境封装和分数汇总。

满分只说明这三份模型通过这项特定任务。参数设置在开发中有过调整，训练曲线也有回落。种子 257 在 8,192 步和 16,384 步时的 10 局均分分别为 452 和 323.4。不同内核的浮点顺序会改变后续采样，换后端重新训练可能得到不同轨迹和分数。常规 CI 只验证动力学、边界、GAE、网络梯度和单次更新，避免把最终回报作为每次构建的硬门槛。

## 正确性与诊断

- [中心差分检查](../src/numerics_test.mbt)使用非均匀输出种子，避免只对总和求导掩盖轴顺序错误。卷积、注意力、优化器和线性系统另有独立数值对照。XOR 在 Native 的种子 42 训练 150 次后，交叉熵从 0.702558 降至约 0.000270，分类结果为 `[0,1,1,0]`。
- [后端测试](../src/matmul_test.mbt)可以显式要求指定的 CPU 库或实际 GPU 执行。本机另用一个固定返回失败的测试插件模拟 GPU 失败，验证 CPU 回退。该插件未打包。
- 本机还用独立的 MoonBit 工具链副本，在原生运行时切换到系统分配器，以 Clang AddressSanitizer 编译生成的 C、原生扩展和 Metal 插件，分别运行 Accelerate、强制 Metal、关库回退三种模式。各模式均无 ASan 访问错误报告。该检查没有启用泄漏检测，也无法检测 GPU 内核内部或所有未初始化读取。
