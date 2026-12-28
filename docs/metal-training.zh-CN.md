# 在 Metal 上完成一个训练步

Tensail 在 macOS 的 Native 目标上支持把标量目标、反向传播、全局梯度裁剪和参数更新放进同一条 Metal 命令缓冲区。用 [`Optimizer::metal` 或 `metal_indexed`](../src/optim/metal.mbt) 建立训练会话。初始化、形状首次捕获、命令编码和显式同步仍有主机工作。下文的“常驻”指训练批次已上传后，执行过程中权重、梯度、优化器状态和中间张量都不需要在 MoonBit 数组和 Metal 缓冲区之间往返。

[运行配置](backends.md) · [可执行示例](../src/optim/README.mbt.md#resident-metal-training) · [计算图与混合精度](execution.zh-CN.md) · [索引、卷积与 Dropout](metal-operators.zh-CN.md)

## 从源码到设计

本轮于 2026-12-28 阅读上游源码。链接固定到 MLX `dadcf7d` 和 PyTorch `c1f5e66`。下表区分了框架本身的设计与 Tensail 的选择。

| 问题 | 上游的做法 | 在 MoonBit 上的取舍 |
| --- | --- | --- |
| 如何得到可重复执行的训练目标 | MLX 的 [nn.value_and_grad](https://github.com/ml-explore/mlx/blob/dadcf7dea325a0485b89570b22b177ef6816464a/python/mlx/nn/utils.py#L12-L37) 把可训练参数传给函数变换，[C++ 变换](https://github.com/ml-explore/mlx/blob/dadcf7dea325a0485b89570b22b177ef6816464a/mlx/transforms.cpp#L776-L821) 按参数位置选取求导对象。[编译训练示例](https://ml-explore.github.io/mlx/build/html/usage/compile.html) 将模型与优化器状态同时声明为输入和输出。 | 沿用 [capture](../src/capture.mbt) 的对象身份匹配。闭包可以直接调用 `model.forward(x, Train)`，优化器中的叶子自动成为位置参数。先生成[联合前反向计划](../src/graph_grad.mbt)，再对整张图应用 autocast。状态切换由训练会话管理，无需在捕获时改写模块。 |
| 如何避免每步重新编译 | MLX 的[编译缓存](https://github.com/ml-explore/mlx/blob/dadcf7dea325a0485b89570b22b177ef6816464a/mlx/compile/compile.cpp#L244-L265) 检查流、形状、精度和常量。 | 每个会话固定设备、更新规则和精度。输入的实际形状由 [DynamicPlan](../src/dynamic.mbt) 的有界缓存管理。权重、学习率和缩放状态是运行时数据，数值变化无需重建图。 |
| 优化器如何组织数据 | MLX 的 [Adam](https://github.com/ml-explore/mlx/blob/dadcf7dea325a0485b89570b22b177ef6816464a/python/mlx/optimizers/optimizers.py#L522-L549) 按参数维护两个矩， [AdamW](https://github.com/ml-explore/mlx/blob/dadcf7dea325a0485b89570b22b177ef6816464a/python/mlx/optimizers/optimizers.py#L595-L603) 单独衰减权重。PyTorch MPS 的 [AdamW 入口](https://github.com/pytorch/pytorch/blob/c1f5e66c405dab9668dbc68a2c67a39ad7e2968f/aten/src/ATen/native/mps/operations/FusedAdamWKernelImpl.mm#L22-L40) 传递四组张量，[MultiTensorApply](https://github.com/pytorch/pytorch/blob/c1f5e66c405dab9668dbc68a2c67a39ad7e2968f/aten/src/ATen/native/mps/operations/MultiTensorApply.h#L179-L275) 用参数缓冲区把多个张量切成线程组任务。 | 按优化器顺序绑定权重、梯度、一阶矩和二阶矩。在一个[更新内核](../src/metal_train_update.mbt)里算完每个元素的所有新值，省去多个逐元素中间结果。旧缓冲区只读，新缓冲区同时充当提交前的候选和下一步的输入。 |
| 怎样裁剪并处理溢出 | MLX 的 [clip_grad_norm](https://github.com/ml-explore/mlx/blob/dadcf7dea325a0485b89570b22b177ef6816464a/python/mlx/optimizers/optimizers.py#L968-L1000) 计算所有参数共享的范数。PyTorch MPS 的 [AMP 内核](https://github.com/pytorch/pytorch/blob/c1f5e66c405dab9668dbc68a2c67a39ad7e2968f/aten/src/ATen/native/mps/kernels/Amp.metal#L29-L73) 在设备上检查非有限数、反缩放并更新增长计数器。[融合优化器](https://github.com/pytorch/pytorch/blob/c1f5e66c405dab9668dbc68a2c67a39ad7e2968f/aten/src/ATen/native/mps/kernels/FusedOptimizerOps.metal#L129-L183) 读取溢出标记。 | 在全组范围内先做反缩放和稳定归约。每个参数的更新内核读取同一个裁剪系数和溢出判断。只有检查完整组之后才能发布，保留 [CPU 优化器](../src/optim/step.mbt) 的原子更新语义。 |
| 提交、等待和释放在哪里发生 | MLX [按命令保留输入](https://github.com/ml-explore/mlx/blob/dadcf7dea325a0485b89570b22b177ef6816464a/mlx/backend/metal/eval.cpp#L29-L75)，根据[操作数和内存量](https://github.com/ml-explore/mlx/blob/dadcf7dea325a0485b89570b22b177ef6816464a/mlx/backend/metal/device.cpp#L642-L656)决定何时提交。PyTorch [MPSStream](https://github.com/pytorch/pytorch/blob/c1f5e66c405dab9668dbc68a2c67a39ad7e2968f/aten/src/ATen/mps/MPSStream.mm#L104-L151) 复用编码器并区分提交与等待。 | 一个训练步一个命令缓冲区，共用一条队列。连续批次限制在途命令数，按顺序检查每条命令。沿用[现有插件](../metal/graph.m)的原生对象保留机制。MoonBit [借用参数](https://docs.moonbitlang.com/en/latest/language/ffi.html)的有效期只到 FFI 返回，完成回调不会访问 MoonBit 堆。 |

## 一次训练调用怎样流转

```mermaid
flowchart TD
    B[已上传批次] --> P[联合前向和反向]
    W[设备权重] --> P
    S[步数和损失缩放] -->|缩放种子| P
    P -->|损失与各参数梯度| N[分块归约全局范数]
    N --> C[裁剪系数和更新决策]
    C --> U[融合更新或保持原值]
    W --> U
    M[设备动量或矩] --> U
    U --> Q[候选权重、矩和控制状态]
    Q -->|还有批次| P
    Q -->|最后一次| R[等待完成并读取标量报告]
    R -->|通过| A[会话持有新版本]
    R -->|错误| D[丢弃本次调用所有候选]
    A -->|显式 sync| H[主机参数和优化器快照]
```

1. **初始化。** 上传 Float32 参数、已有优化器槽、一个学习率和控制状态。支持从训练中途的 CPU 优化器或恢复过的检查点接续。数据批次用 `to_metal()` 单独上传。
2. **形状首次出现。** [训练程序](../src/metal_training.mbt)使用同形零样本和当前主机叶子捕获一次纯损失函数。这一步确实在主机执行样本计算，不能依赖输入数值、隐式随机源或可变闭包。整数网格与浮点张量分别声明，随机算子只记录形状和采样参数。每次回放都会绑定最新的设备权重。缓存命中后不会再调用损失闭包，也不会读取设备输入构造样本。
3. **绑定并提交。** [训练计划](../src/metal_train_plan.mbt)保留联合图的输入和临时槽，把损失与梯度槽直接绑定到后续内核。控制状态的首个 Float32 同时是反向种子，最后 4 个字保存随机种子和调用计数器。反向图输出的梯度只在本步需要。相邻批次之间通过同一队列上的缓冲区依赖传递状态。
4. **检查并发布。** `step` 处理一个批次，`run` 处理一组批次。两者返回前都检查命令完成情况，并只读取最后一个控制块的前 8 个 32 位字，共 32 字节。报告包含最后一个批次更新前的损失。步数和缩放增长计数用整数位模式传递，超过 2²⁴ 仍可精确递增。学习率变化时额外上传 4 字节。
5. **按需同步。** `trainer.parameters()` 返回可用于另一个 Metal 计划的不可变设备快照。`trainer.sync()` 把最新值和优化器槽下载到主机，先验证再替换叶子。之后可以用原有的 `optimizer.checkpoint()` 保存。没有新更新时重复同步不搬运张量。直接使用主机模型或优化器读到的是上次同步的版本。

## 合并小参数的归约与更新

一个线性层的权重和偏置大小不同。如果对每个张量分别调度一次范数归约和一次更新，16 个带偏置的线性层就需要 64 次调度，另外还要计算一个全局裁剪系数。PyTorch MPS 通过参数缓冲区和分块描述表把更多张量交给一个内核。Tensail 已经有按槽位绑定缓冲区的接口，且编译时知道所有参数的尺寸，直接在 [MoonBit 生成的着色器](../src/metal_train_grid.mbt)里分配线程组即可。

每组最多 4 个参数。AdamW 有 3 个公共缓冲区（旧缩放值、新控制块、学习率），每个参数有 7 个缓冲区（权重、梯度、两个旧矩、三个新值），共 $3+4\times7=31$ 个绑定，符合 [Apple 的计算内核参数限制](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)。每个线程组处理同一张量中的一个块，分支在组内一致。空参数保留优化器位置，但不占用线程组。归约与更新各用 8 次调度就能处理前述 32 个张量。插件接口不变。

小参数还会使缓冲池先耗尽对象数。空闲池从 48 个槽位提高到 256 个，仍受 256 MiB 总容量限制。用批量 32、宽度 64 的 16 个线性层，层间 SiLU，MSE 和 AdamW，在 M4 上交替运行 6 轮。各轮用 5 组、每组 18 次预热后的单步调用计时，取组均值的中位数。下表为 6 轮中位数。执行数统计前向、反向和更新的全部计算步骤，包含 MPS 矩阵乘法。

| 配置 | 每步执行数 | 单步耗时 |
| --- | ---: | ---: |
| 48 个空闲槽位，逐参数调度 | 176 | 1.92 ms |
| 256 个空闲槽位，逐参数调度 | 176 | 1.39 ms |
| 256 个空闲槽位，每 4 个参数一组 | 128 | 1.28 ms |

这组小矩阵的提交和分配开销较明显。对宽度 1024、批量 512 的两层网络，后两种配置的单步中位数分别约为 3.62 和 3.67 ms，测量范围重叠。

也试过让相邻的自定义计算内核共享一个命令编码器，在进入 MPS 矩阵乘法前结束编码。在开发早期，对同一个批量 512、宽度 1024 的两层网络交替跑 4 轮，每个内核单独编码的单步均值范围为 3.43–3.56 ms，共享编码器为 3.42–3.52 ms。这个实验没有显示稳定收益。当前保留[插件原有的编码器生命周期](../metal/graph.m)，优先减少实际派发次数。这两组开发期实验用于比较设计取舍，最终吞吐见下文。

## 精度和失败语义

- 裁剪在权重衰减之前。每 1024 个元素为一块，先除以损失缩放系数。对每块计算最大绝对值 $a_i$ 和相对平方和 $s_i = \sum_j (g_{ij}/a_i)^2$。全零块贡献零。令 $a = \max_i a_i$，则非零全局范数为 $a\sqrt{\sum_i (a_i/a)^2 s_i}$。[分块内核](../src/metal_train_norm.mbt)避免了直接平方导致的假溢出和小梯度下溢。设备按 Float32 计算，主机报告用 Double 合并两个因子，数值对照使用容差。
- Adam 需要计算 $1-\beta^t$。内核从 $1-\beta$ 出发，以二进制分解步数，用 $u+v(1-u)$ 合成两个幂的补数。这样可以避免在 $\beta$ 很接近 1 时把两个相近的 Float32 数直接相减。更新的权重和矩都要通过有限性检查。
- **极小的裁剪系数。** [Metal 着色语言规范 4.1](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) 第 8.1、8.5 节允许把次正规数视为零。在 M4 上，四个梯度均为 $2\times10^{38}$、裁剪上限为 1 时，直接乘以 $2.5\times10^{-39}$ 会丢掉整个更新。遇到这种情况，[更新内核](../src/metal_train_update.mbt)先将每个梯度除以峰值，再乘以裁剪后的峰值，正确得到四个 0.5。输入本身或中间结果若已被清零，则无法恢复。Metal 训练要求非零优化器系数和初始损失缩放值能表示为 Float32 正规数。
- **可恢复的缩放溢出。** 开启动态损失缩放时，任一梯度非有限会跳过该批次，所有权重、矩和成功步数保持不变，设备降低缩放系数并清零增长计数。下一批直接读取新系数。若最后一批发生跳步，`update` 为 `None`。整组跳步数可用批次数减去成功步数增量得到。
- **硬错误。** 未启用缩放时的非有限梯度、梯度有限但损失非有限、非有限候选、步数越界以及输入或设备错误都会拒绝整次调用。设备上的错误标志会传给后续批次。先前提交的命令即使完成，也只写私有候选。保留调用前快照会多占内存，换来的是失败后能从同一个训练状态重试。
- **所有权。** 主机训练步、加载其他参数或修改主机缩放状态会使会话失效。遇到冲突时重新从选定的主机状态建立会话。学习率可由原优化器直接修改。训练期间保留大量旧的设备快照会延迟缓冲区复用。

## 为什么可以跨批次复用工作区

当前原生插件使用同一条 `MTLCommandQueue`，并通过 `MTLDevice` 直接创建受资源跟踪的共享缓冲区。Metal 会跟踪命令间的读写依赖。参见 Apple 关于[命令顺序](https://developer.apple.com/documentation/metal/setting-up-a-command-structure)、[资源同步](https://developer.apple.com/documentation/metal/resource-synchronization)和[风险跟踪模式](https://developer.apple.com/documentation/metal/mtlhazardtrackingmode)的说明。换用不受跟踪的堆、多个队列或 `MTL4CommandQueue` 时，必须重新处理依赖。

- 每次调用从一个已发布的快照开始。第 1 步写入 A，第 2 步从 A 读、写入 B，第 3 步从 B 读、写回 A。只有 A 和 B 轮换，调用前的权重保持只读。公开的 `MetalTensor` 不会变成下一次调用的目的缓冲区。
- 前反向中间槽和范数归约区只保留一套。形状改变时，按槽位扩大不足的容量。旧资源由先前命令继续持有。工作区随本次调用结束而释放，不进入形状缓存。
- 至多 3 条命令在途。超过时先等待最早的命令，控制原生提交队列和租用对象的数量。整个调用只在最后读取一次标量报告。这不意味着没有主机等待。

在 Apple M4 上用两层 512 宽的线性层、中间 SiLU、批量 256、MSE、AdamW 测量。先做一次形状预热，每次测量前调用 `trim_metal_cache()`。已上传的数据和当前训练状态保留在设备。以下按 `metal_metrics()` 的计数差记录。一次申请等于新分配或命中空闲池，两者之和只反映申请开销，不能用来推算峰值显存。

| 一次调用中的训练步数 | 逐步申请次数 | 复用工作区后的申请次数 | 回读字节 |
| ---: | ---: | ---: | ---: |
| 1 | 24 | 24 | 32 |
| 2 | 48 | 37 | 32 |
| 8 | 192 | 37 | 32 |
| 64 | 1536 | 37 | 32 |

## 与独立框架的数值对照

在同一台 Apple M4 上分别运行 PyTorch 2.16.0 的 LibTorch MPS、MLX 0.33.0 的 C++ GPU 接口和 Tensail Native。三者均使用 Float32。这个小测试针对分类、全局裁剪和优化器的组合，不能代表所有形状、低精度或收敛任务。Tensail 每步同步并解析一次检查点，用于观察优化器槽。下节性能测试不包含这些诊断操作。

- 线性层的输入为 `[[-1, 0.5], [1.5, 2], [0.25, -2]]`，权重为 `[[0.5, -0.2], [0.1, 0.3], [-0.4, 0.8]]`，偏置为 `[0.2, -0.1, 0]`，三行标签依次为 0、2、1。取平均交叉熵，无标签平滑。
- 17 次更新，先将梯度全局 L2 范数裁剪至 0.25，再做带偏差校正的 AdamW。学习率 0.01，权重衰减 0.1，β₁ 为 0.9，β₂ 为 0.999，ε 为 10⁻⁸。
- PyTorch 使用整数标签交叉熵、`autograd::grad` 和 `at::_fused_adamw_`。MLX 用 `value_and_grad` 对 `logsumexp` 减目标分数求导，按公开的 AdamW 公式组合 GPU 数组操作。Tensail 使用 `cross_entropy_probs`、自动捕获和设备优化器。三者梯度的缩放因子均为 `min(1, 0.25 / (norm + 1e-6))`。

下表为 17 步全部对应元素的最大绝对误差，参考实现的输出保留 10 位有效数字。测试中还将连续批次拆为 1、2、14 步，检查跨调用的[快照和训练结果](../src/optim/metal_test.mbt)。

| Tensail 对照 | 损失 | 裁剪前范数 | 权重及偏置 | 一阶矩 | 二阶矩 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch MPS | 8.34e-7 | 5.00e-7 | 5.66e-7 | 2.98e-8 | 5.94e-9 |
| MLX GPU | 1.20e-7 | 9.43e-8 | 7.45e-8 | 1.49e-8 | 2.92e-11 |

## M4 训练吞吐与复现

设备为 Apple M4（10 核 GPU，16 GB 统一内存），macOS 26.5.2。使用 MoonBit Native Release，`moonc v1.0.0-rc3+59b6157b9`，插件以 `-O3` 编译。未启用 Metal API 或着色器验证，未设置 `TENSAIL_METAL_MIN_DIM`。按[插件构建步骤](backends.md#optional-metal-on-macos)操作后，从仓库根目录运行以下命令。

```sh
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon run src/examples/xor --target native --release -- --metal
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon bench src/optim/metal_bench_test.mbt --target native --release --deny-warn
```

第一条命令执行[异或分类](../src/examples/xor/main.mbt)。这台机器完成 150 条训练命令后同步到主机，交叉熵从 0.70256 降至 0.000270，四个预测为 `[0, 1, 1, 0]`。

第二条命令运行[相同网络的四种执行方式](../src/optim/metal_bench_test.mbt)。模型为两个同宽的带偏置线性层，中间用 SiLU，输入是固定随机样本，目标是输入的 tanh，损失为 MSE。使用 Float32 和默认 AdamW，最大梯度范数为 1。

- **CPU** 在主机做前向、自动微分和更新，使用系统 Accelerate。
- **Metal 前反向 + CPU 更新** 在设备保留数据，每步上传参数，执行联合计划，回读损失和所有梯度后在主机更新。
- **Metal 单步** 先预热，再对每个批次调用一次 `step` 并读取标量报告。
- **Metal 连续 8 步** 用同一批次连续做 8 次独立更新，每次 `run` 读取一个报告。表中耗时除以 8。这里没有合并批次或累积梯度。

表中单位为 **µs/步**，报告 10 次独立执行中每轮均值的中位数，括号内是这些均值的范围。计时包含等待设备完成，不包含输入准备、首次编译或最终的 `sync()`。不同路径每轮运行的迭代次数由基准工具决定。这是稳态吞吐对照，不能直接换算达到同一精度需要的训练时间。

| 批量 × 宽度 | CPU | Metal 前反向 + CPU 更新 | Metal 单步 | Metal 连续 8 步 |
| --- | ---: | ---: | ---: | ---: |
| 32 × 64 | 43.9 (43.6–51.1) | 343 (324–413) | 329 (322–353) | 179 (168–208) |
| 256 × 512 | 2335 (2320–2360) | 2100 (2070–2140) | 960 (948–2960) | 634 (588–676) |
| 512 × 1024 | 11465 (11360–11860) | 7970 (7750–9490) | 3475 (3390–3580) | 3151 (3079–3225) |

在批量 256、宽度 512 的样例里，以中位数计算，常驻单步的吞吐量约为 GPU 前反向、CPU 更新的 2.19 倍。单步最慢的一轮达到 2.96 ms，慢于该组的 CPU 结果。连续提交可进一步摊薄同步和分配成本。批量 32、宽度 64 时 CPU 明显更快。实际选型还应计入数据上传频率、每种形状的编译次数、主机读取频率和模型的算子构成。

## 手写数字分类与中途恢复

[训练示例](../src/examples/digits/main.mbt)使用 E. Alpaydin 和 C. Kaynak 于 1998 年发布的 [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)（UCI，CC BY 4.0）。训练集和测试集来自不同书写者。仓库不包含数据文件。从仓库根目录执行下列命令，将数据放在新建的临时目录。已有数据时可以直接将 `dir` 指向包含两个文件的目录。

```sh
dir="$(mktemp -d)"
curl -fL 'https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip' \
  -o "$dir/digits.zip"
unzip "$dir/digits.zip" optdigits.tra optdigits.tes -d "$dir"
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon run src/examples/digits --target native --release -- "$dir"
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon run src/examples/digits --target native --release -- "$dir" --cnn
```

将 64 个输入特征除以 16，按原顺序切分训练集的 3823 行，每轮有 29 个大小为 128 的批次和一个 111 行的尾批。输入和 Int32 标签只上传一次。默认网络依次为 Linear(64,128)、LayerNorm、SiLU、Linear(128,64)、SiLU、Linear(64,10)。使用交叉熵、AdamW、学习率 0.003、权重衰减 0.01 和全局梯度范数上限 1。FP16 的动态损失缩放从 128 开始，每连续成功 200 步翻倍。

每轮一次 `run`。第 10 轮后调用 `sync` 导出检查点，换一个新模型和优化器恢复训练，再做 10 轮。最终用最新的设备权重在 Float32 下评估独立测试集，在 GPU 上执行 `argmax`，只回读类别编号。下表记录 M4 上每次运行的正确个数，分母均为 1797，每次共 600 次更新。三个种子用于检查训练流程，精度之间的差异不足以推断哪种训练精度更好。

| 初始化种子 | Float32 | FP16 混合精度 | BF16 混合精度 |
| ---: | ---: | ---: | ---: |
| 7 | 1739 | 1748 | 1742 |
| 42 | 1730 | 1720 | 1757 |
| 257 | 1747 | 1738 | 1724 |

加上 `--cnn` 会将图像还原为 1×8×8，使用两个 3×3 卷积层，分别输出 16、32 个通道，步幅 1，补边 1，均接 ReLU。第一层后使用 2×2 最大池化，第二层展平后使用概率 0.2 的 Dropout 和 Linear(512,10)。初始 `RandomKey` 与权重初始化使用相同的种子数值，分别由 Philox 和 PCG 生成。恢复时不重设密钥。其余训练配置和数据顺序与全连接模型相同。

| CNN 初始化种子 | Float32 | FP16 混合精度 | BF16 混合精度 |
| ---: | ---: | ---: | ---: |
| 7 | 1736 | 1735 | 1734 |
| 42 | 1738 | 1738 | 1741 |
| 257 | 1741 | 1739 | 1740 |

另用独立下游程序对照两个模型各自不中断的 20 轮训练。每组连续训练有 2 次形状缓存未命中、598 次命中。每轮的 30 步完成后，图执行计数显示上传 0 字节，回读 32 字节。计数排除了首次建会话、数据上传、检查点和评估。两种网络合计 18 组实验，恢复后的最终检查点均与各自的连续训练逐字节相同。CNN 的调用计数器均为 600。两种网络的设备预测也逐个匹配主机预测。这个结果仅限本次软件和设备组合，不承诺跨设备或不同编译器版本逐位一致。

## 当前边界

- 训练入口需要 macOS 上可用的 Metal 图插件，使用 Float32 数据、主权重和优化器槽。F16 和 BF16 自动混合精度作用于矩阵和卷积操作数，累加、损失和参数更新保持 Float32。训练和推理可使用不同的精度策略。
- 目标必须是捕获子集内的纯函数，返回秩零标量。支持线性层、归一化、可捕获的注意力与激活，以及均方误差、L1、Huber、二分类 logits 和稠密类别交叉熵。整数标签可用 `metal_indexed` 直接传给交叉熵。
- 支持 Embedding、二维卷积、池化和带显式密钥的训练 Dropout。依赖数据值的主机分支、任意布尔掩码与自定义主机回调仍在捕获范围外。不能捕获的计算会报错。主机侧的模型保存、数据准备和捕获不计入常驻执行范围。
