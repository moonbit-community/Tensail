# Tensail 的计算图、Metal 后端与内存复用

使用优化器训练模型时，参见[常驻 Metal 训练](metal-training.zh-CN.md)。下文介绍底层的图执行、融合和缓冲区管理。

固定形状反复执行，且中间数据可以常驻设备时，先编译一个 `Plan`，再用 `plan.metal()` 创建可复用的设备管线。输入只在 `to_metal()` 时上传。前向、已记录的反向和参数更新可以在同一次提交里完成。需要读取结果时再调用 `download()`。

一次小矩阵调用、频繁读取标量、结构随输入变化、需要 Float64 或尚未纳入图的算子，都可以直接用原有的 `Tensor`。同一张图也能通过 `plan.run(...)` 在所有支持的目标执行。这条路径可用于开发、验证和小批量计算。

[可运行示例](../src/README.mbt.md#fixed-shape-programs) · [编译插件与排障](backends.md) · [M4 实测与复现命令](gpu-benchmarks.zh-CN.md)

## 从成熟实现中选择什么

源码链接固定到调研时读取的提交。下面区分了框架的通用调度、某个后端的具体实现和 Tensail 本轮采用的规则。

### PyTorch

- **提交与等待分开。** [MPSStream](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/mps/MPSStream.mm#L127-L183) 区分提交、等待、按压力决定是否提交等行为。[MPS 分配器](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/mps/MPSAllocator.mm#L909-L925) 还要处理设备访问与随后 CPU 写入之间的竞争。[CUDA 缓存分配器](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/c10/cuda/CUDACachingAllocator.cpp#L114-L141) 记录流和可复用块，跨流使用带来额外约束。Tensail 先采用单设备单队列，每次提交一个完整计划，调用者在 `run` 或 `wait` 选择同步点。
- **看内存访问与存活区间。** Inductor 的[融合评分](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/_inductor/scheduler.py#L12618-L12642)考虑共享内存依赖，也有按估算峰值[拒绝融合的路径](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/_inductor/scheduler.py#L9186-L9205)。它从[图输出开始反推最后使用位置](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/_inductor/scheduler.py#L12928-L12942)，[TemporalSplit](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/_inductor/codegen/memory_planning.py#L259-L295)允许存活期互斥的分配共享空间。Tensail 只在所有消费边都能归到同一组时消掉中间值。编排好实际步骤以后，再按底层存储的最后一次读取安排复用。
- **前后向一起看。** [AOTAutograd 的联合图捕获](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/_functorch/_aot_autograd/graph_capture.py#L1-L35)提供了一个有用的切入点。Tensail 在 MoonBit 里显式记录一阶向量雅可比积，只有请求的路径会生成梯度节点。动态控制流仍由普通 MoonBit 代码处理。[动态形状守卫](execution.zh-CN.md)允许同一函数复用多份具体图。当前没有代价模型搜索或通用重计算分区器。

### Burn 与 CubeCL

- [Burn 的 OperationQueue](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-fusion/src/stream/queue/base.rs#L13-L36)保留执行时的全局描述和用于识别模式的相对描述，另有[延后释放逻辑](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-fusion/src/stream/queue/base.rs#L73-L102)。[执行器](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-fusion/src/stream/execution/processor.rs#L47-L74)可以探索、推迟或执行一段操作。Tensail 的图构建与执行显式分离。生成着色器时，参数和局部变量按步骤内顺序命名，图编号、存储槽号和数据地址都不进入管线缓存键。
- [CubeCL 融合器](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-cubecl-fusion/src/engine/fuser.rs#L959-L984)检查资源绑定数量。[矩阵乘法融合器](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-cubecl-fusion/src/optim/matmul/fuser.rs#L55-L66)还专门关闭了会错误映射绑定的原位写入。Tensail 保守限制每个普通融合组的规模，矩阵乘法的输出独占写入目标。允许复用输入时，着色器只绑定一个读写指针。
- CubeCL 把[按容量分桶](https://github.com/tracel-ai/cubecl/blob/ffcd704b8805329dd3a2db234c4aecbf9fa73afb/crates/cubecl-server/src/memory_management/dynamic/bucket_reserver.rs#L73-L101)与[流完成后的释放条件](https://github.com/tracel-ai/cubecl/blob/ffcd704b8805329dd3a2db234c4aecbf9fa73afb/crates/cubecl-server/src/memory_management/drop_queue/stream_syncer.rs#L1-L32)分开。Tensail 在计划内分配逻辑槽，计划间用有上限的空闲缓冲池。前者解决同一条命令内部的依赖，后者处理提交之间的实际分配和归还。

### Candle 与 MLX

- Candle 的[Metal 分配路径](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/metal_backend/device.rs#L285-L302)和[可用缓冲区查找](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/metal_backend/device.rs#L463-L477)根据容量与 `Arc` 强引用数挑选空闲块。其[命令实现](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-metal-kernels/src/metal/commands.rs#L266-L284)可以等待指定命令。MLX 也在[跨流访问时保留输出](https://github.com/ml-explore/mlx/blob/e2e0e38d2df6215680e83f048861bcb121737199/mlx/backend/metal/eval.cpp#L60-L75)。Tensail 用 Objective-C 对象代表一次缓冲区使用权，用户引用和在途命令都释放后才能回池。MoonBit 的引用计数与 GPU 完成时间互相独立。
- Candle 有[在线 Softmax 实现](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-metal-kernels/src/metal_src/reduce.metal#L846-L889)，MLX 的[行内核](https://github.com/ml-explore/mlx/blob/e2e0e38d2df6215680e83f048861bcb121737199/mlx/backend/metal/kernels/softmax.h#L64-L74)展示了先保存指数结果、再完成归一化的不同选择。Tensail 的普通 Softmax 每个元素只求一次指数，短行使用局部数组，长行可暂存在未公开的输出中。跨行求和参考了[MLX 的列归约分块思路](https://github.com/ml-explore/mlx/blob/e2e0e38d2df6215680e83f048861bcb121737199/mlx/backend/metal/kernels/reduction/reduce_col.h#L143-L157)，让相邻线程读取相邻列。
- [Candle 的向量注意力](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-metal-kernels/src/metal_src/scaled_dot_product_attention.metal#L304-L400)按在线更新的最大值和指数和累计结果。[MLX 的调度条件](https://github.com/ml-explore/mlx/blob/e2e0e38d2df6215680e83f048861bcb121737199/mlx/backend/metal/scaled_dot_product_attention.cpp#L43-L71)体现了查询数与头宽对内核选择的影响。Tensail 针对短查询把一行分数放在线程组内存，较长查询继续使用矩阵库。该实现的键数有上限，算法与[分块在线注意力](https://arxiv.org/abs/2205.14135)有别。

## 一次调用经过哪些层

```mermaid
flowchart TD
    A[Graph 和 Expr] --> G[可选的一阶 VJP 或子图展开]
    G --> B[Plan 固定形状快照]
    B --> C[主机重放]
    C --> D[Tensor 即时算子或分块执行]
    B --> E[Metal 步骤分组]
    E --> H[按别名与最后读取分配存储]
    H --> F[MetalPlan 可复用管线]
    X[Tensor] -->|to_metal| I[MetalTensor]
    I --> J[submit 编码并提交]
    F --> J
    J --> K[MetalJob]
    K -->|wait| L[已完成的 MetalTensor]
    L -->|下一次重放| J
    L -->|download| R[新的主机 Tensor]
```

### 形状、所有权与求导

[图构建器](../src/graph.mbt)只记录已验证的形状、操作和指向前驱的整数索引。`Expr` 持有构建器和编号，构建器不反向持有 `Expr`，也不捕获实际张量或即时求导节点。矩阵形状推导、广播、归约和归一化参数检查与即时路径共用。维度、轴和索引用 Int32，容量统计用 Int64。

[编译](../src/plan.mbt)从调用者要求的输出反向扫描，丢弃不可达计算，按声明顺序保留全部位置输入。重复输出和直接返回的输入都可以共享存储。编译后追加新节点不会改变已有计划。`Graph.apply` 把已验证的计划内联到新的表达式上，因而可以跨多个块做死代码删除、融合和存储复用。每次内联都会复制一份指令，适合小段固定循环。长循环可在主机重放已编译的小块，避免图规模随总迭代数增长。

[符号求导](../src/graph_grad.mbt)先从用户需要的输入向后标记可影响的节点，再从输出逆序累加各使用点的贡献。广播梯度按原维度求和，向量乘法只在求导时临时提升维数，转置合并进矩阵参数。LayerNorm 和 RMSNorm 的反向直接从输入重算统计量，避免从舍入后的输出反推方差。单元素结果默认以 1 为种子，其余输出需要同形种子。一阶梯度与原图断开，显式 `Expr.detach()` 也可以阻断一条边。用 `Plan.run` 传入已跟踪张量时，普通前向依旧能调用 `Tensor.backward()`。

### 融合与派发

[调度器](../src/schedule.mbt)从结果向上游组装步骤，按编号从大到小处理待访问边。同一值在组内使用两次可以只算一次。还有组外读者或用户要求返回它，就必须保留它。普通组最多包含 15 个操作，二元树至多带来 16 个外部输入。限制内核参数个数也约束了生成代码规模。这一上限是项目策略。

| 类型 | 当前实现 | 何时分开执行 |
| --- | --- | --- |
| 逐元素与广播 | [生成 MSL](../src/metal_shader.mbt)，把广播坐标、标量常量、算术和激活编入同一函数。用 Float32 的位模式传递常量 | 形状变化需要不同索引、超出规模或还有别的读者。常量和简单标量运算可跨广播 |
| 索引与随机数 | [整数网格](metal-operators.zh-CN.md)的加载可融合逐元素运算和归约。Dropout 按逻辑位置重建掩码 | 共享结果需要保留。散射有独立写入顺序 |
| 二维卷积 | [直接计算或隐式矩阵乘法](../src/metal_conv_tile.mbt)，支持融合偏置、激活和写入时的类型转换 | 权重梯度可能需要分块和第二次归约 |
| 归约 | [行内 SIMD 归约](../src/metal_reduce.mbt)。内层步幅至少 8 且宽度至少 32 的跨行求和按 32×8 分块。长行且输出较少时分两次派发，共享至多 1024 个部分和 | 空归约单独写零或 NaN。第二次派发按原长度除，不能对不同长度的分块均值再平均 |
| Softmax、LogSoftmax、LayerNorm 和 RMSNorm | 每组一个行操作，允许融合前后的逐元素变换。每个线程最多保存 16 个局部元素，较宽时借用待写输出 | 普通 Softmax 限最后一轴。归一化覆盖非空尾部形状，反向使用独立内核 |
| 矩阵乘法 | [MPSMatrixMultiplication](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication) 处理三个维度均为 32 的倍数的等批次 F32 矩阵。右侧共享且左侧无需转置时可先把批次折叠到行数 | 其余情况用[分块着色器](../src/metal_matmul.mbt)，满足设备和尺寸条件时使用 32×32 SIMD 块，否则使用 16×16 通用块。内维为零直接填零 |
| 短查询注意力 | [识别](../src/metal_attention.mbt) `softmax(Q Kᵀ) V`，允许缩放 Q 或分数、因果归一化和两次矩阵乘法的精度转换。每个查询使用一个线程组 | 批次形状必须一致，Q、K、V 的头宽相等且为 32、64、128 之一。每组 1–8 个查询，总查询数至多 64，键数 1–2048。中间值被反向或额外输出读取时仍保留原算子 |

短查询内核的每个线程组先保存分数，再读取每个权重并累加对应的值向量。所有线程完成读取后，通过一次线程组屏障把分数区交给向量归约使用。最长一行的工作区为 8 KiB，加上最多 1 KiB 的归约暂存和 512 字节的查询向量，合计最多 9.5 KiB。编译时同时检查管线的[静态线程组内存](https://developer.apple.com/documentation/metal/mtlcomputepipelinestate/staticthreadgroupmemorylength)与[设备上限](https://developer.apple.com/documentation/metal/mtldevice/maxthreadgroupmemorylength)，超过限制就返回 `DeviceError`。

[混合精度](execution.zh-CN.md)下，缩放后的 Q 在组内按策略舍入一次，概率归一化后再舍入，并以 Float32 累加输出。查询缩放若有其他读者就单独执行。预打包的 K 和 V 可直接读取。点积按与分步乘法一致的顺序逐项累加，避免概率因归约树变化跨过精度中点。参见[数值和存储对照](precision-benchmarks.zh-CN.md)。`nn.compile` 可以捕获确定性的普通和因果自注意力。因果条件在 softmax 内应用，无需上传三角矩阵。任意布尔掩码和有随机性的训练期 dropout 仍使用即时执行。

[主机计划](../src/cpu_chain.mbt)对未跟踪输入另用一个简单规则。至少 512 个元素、前一结果只有一个用户、下一项沿左操作数接续且形状相同的算术链，按连续的逻辑区段处理。两个写入区域交替使用，一边是最终数组，一边最多 2048 个元素，F32 为 8 KiB，F64 为 16 KiB。广播、偏移和负步长都按已有布局解释。与就地覆盖同一数组的实验相比，分离读写区域有利于本机编译器向量化。macOS Native 的平滑激活也借助[分块 vForce 调用](../src/cpu_native.mbt)，其余目标保留 MoonBit 实现。

## 三种不同的内存复用

1. **同一步内。** 融合消去中间张量。未公开的逐元素输入若形状与目标相同、当前步骤是最后一个读者，写入可以接手它的存储。终止于 Softmax 的步骤也可以这样做，每列从头到尾归同一线程负责。若某个视图仍活跃、用户请求返回原值、需要广播原值或读取其他位置，就保持读写分离。返回的小结果不能接手过大的临时槽。
2. **同一命令内。** `reshape` 和 `detach` 的读者统一计入真实拥有者。按最终执行顺序，优先使用能容纳当前值的最小空闲槽。都不够大时，扩大最大的空闲槽，直到提交时才申请实际缓冲区。输入始终只读，返回值不会再进入计划内部的空闲列表。长归约的第二次派发可以复用专门的部分和槽。
3. **不同命令之间。** [共享缓冲池](../metal/runtime.m)只保留空闲对象，上限 256 个、合计 256 MiB，取满足需求且多余容量不超过 25% 的最小缓冲区。闲置时标为[可由系统回收内容](https://developer.apple.com/documentation/metal/reducing-the-memory-footprint-of-metal-apps)，再次借出后全量覆盖逻辑区间。新分配失败会清空闲置对象再试一次。这个上限不包括用户持有的张量、尚未完成的提交、管线以及 MPS 或驱动内部的分配。

例如，五个同形逐元素算子即使关闭融合，也可能轮流写同一个输出槽。此时额外临时槽为零，四个中间结果仍写回设备内存。融合成一个内核后，这四次逻辑写回才消失。评估时要同时看 `intermediate_bytes`、`scratch_bytes` 和实际延迟。[基准记录](gpu-benchmarks.zh-CN.md)给出一个 1024×4096 的例子。

## MoonBit 与设备之间的生命周期

- [MoonBit FFI](https://docs.moonbitlang.com/en/latest/language/ffi.html) 的 `#borrow` 只覆盖当前调用。[原生桥](../src/metal_native.mbt)把数组临时借给 C。上传处理逻辑偏移，必要时先连续化，然后把数据复制到 Metal 共享缓冲区。统一内存不意味着这里省掉了复制。
- [加载器](../src/metal_loader.h)只接受显式指定的绝对路径。同步 GEMM 与图执行使用独立的版本化入口。旧的 GEMM 插件可继续使用，缺少完整图接口时 `metal_metrics()` 为 `None`。插件长期保持加载，使外部对象终结时仍能调用释放函数。
- 每个 MoonBit 外部对象拥有一份原生强引用。提交时，[Objective-C 层](../metal/graph.m)将输入、中间值和输出对应的使用权一起保留到命令完成。回调只处理原生对象和受锁保护的计数，不接触 MoonBit 堆。提前丢弃作业也不会让下一次上传覆盖在途的输入。这与 [Apple 的 CPU/GPU 同步要求](https://developer.apple.com/documentation/Metal/synchronizing-cpu-and-gpu-work)一致。
- `submit` 编码一条命令并返回作业。`wait` 等待指定命令并检查状态，只有成功后才给出张量数组。重复等待会返回新的数组，内部不可变张量可以共享。没有实际步骤的恒等图无需提交。提交多个独立作业时，调用方应限制同时在途的数量。
- 计划保留已编译的管线。插件另用按 MSL 源码索引的 `NSCache` 跨计划复用计算管线，`countLimit` 设为 64，由系统决定具体逐出时机。动态数据和槽号独立绑定。编译、设备分配或执行失败会返回 `DeviceError`。只有原先的即时 GEMM 接口保留失败时的 CPU 重算。

## 正确性边界

Metal 图默认使用稠密 Float32，[混合精度计划](execution.zh-CN.md)允许紧凑的矩阵和卷积操作数。Int32 网格作为独立输入，支持[设备查表、排序和采样](metal-operators.zh-CN.md)。F64 和任意布尔掩码仍需主机路径。传入跟踪中的主机张量会得到 `GradientError`。若需要训练，请在图中记录 `gradients`，或保留主机上的即时求导。下载得到新的未跟踪张量。

GPU 的常量、并行归约、归一化和矩阵乘法累加使用 Float32。主机的部分统计量用 Double 累加。即使使用 [Metal 安全数学模式](https://developer.apple.com/documentation/metal/mtlmathmode/safe)，求和次序、乘加舍入、非正规数和初等函数也可能有差异，不承诺按位一致。LayerNorm 先平移样本再求均值，避免大公共偏移吞掉微小波动。发现平方和非有限时，从原始输入按精确的二次幂缩放后重新计算，连同 epsilon 和反向缩放一起修正。该补救只用于归一化，普通求和、乘法及未缩放的注意力分数仍可能溢出。

[图测试](../src/graph_test.mbt)检查所有权、快照、深图、视图和主机分块。[梯度测试](../src/graph_grad_test.mbt)检查 Float64 即时求导、有限差分、共享路径与多步参数更新。[设备测试](../src/metal_test.mbt)分别执行融合与非融合计划，检查异步提前释放、反序取回、空张量、长行、溢出和缓存计数。普通 CI 在缺少设备时会跳过设备相关分支。确认真实 GPU 路径请使用[强制测试命令](backends.md)。
