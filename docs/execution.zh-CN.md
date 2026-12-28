# 从普通 MoonBit 前向函数到混合精度执行计划

调研和实现日期为 2026-12-27。下面的源码链接固定到读过的提交。Tensail 本轮在 Native、JS、Wasm、Wasm GC 上实现主机执行，在 Apple M4 上验证 Metal 执行。另用隔离的 MoonBit Nightly 工具链运行实验性的 LLVM 目标。CUDA 部分是后续接入设计，当前代码不加载 NVIDIA 驱动，也没有 RTX 性能结论。

需要在设备上同时更新权重、优化器状态和损失缩放值时，参见[常驻 Metal 训练](metal-training.zh-CN.md)。

## 先区分三种复用

| 层次 | 需要保持的条件 | 可以变的部分 | Tensail 对应实现 |
| --- | --- | --- | --- |
| 程序捕获 | 纯函数、操作语义、形状分支 | 输入数值、同规格参数的新值 | `capture`、`nn.compile` |
| 形状特化 | 秩、固定维、范围、同名维关系，缓存命中还要整组形状完全相等 | 批次或序列长度在约束内变化 | `DynamicPlan`、`Plan` |
| 设备执行 | 已编译管线、精度、布局、临时槽的生命期 | 每次绑定的设备缓冲区、同时在途的任务 | `MetalPlan`、`MetalJob` |

设备图还有更严格的条件。CUDA 流捕获把已经选定的内核、参数和地址等录制到设备图里，回放通常要维持地址稳定。Tensail 的 Metal 路径复用计算管线和调度方案，每次提交仍会编码命令并绑定本次缓冲区。把这两种能力分开，用户就可以在一台没有 NVIDIA 设备的机器上先验证前向、反向和形状控制流。[NVIDIA 的 CUDA Graphs 指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)和 [PyTorch CUDA 语义](https://docs.pytorch.org/docs/stable/notes/cuda.html)说明了流捕获和地址约束。

## 从上游源码得到的设计依据

### 自动捕获的边界

PyTorch 有多个入口。[FX Tracer.trace](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/fx/_symbolic_trace.py#L827-L850) 从函数或模块产生图，[Dynamo 的 compile_subgraph](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/_dynamo/output_graph.py#L2387-L2410)负责子图边界，[TENSOR_MATCH](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/_dynamo/guards.py#L3452-L3477) 和 [SHAPE_ENV](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/_dynamo/guards.py#L3180-L3215) 分别处理张量和形状相关的守卫。图可以覆盖代码的一部分，切回宿主执行时还要保存足够的解释器状态。MoonBit 有静态分派、多目标编译和可抛错的同步闭包，项目里没有 Python 字节码解释器。这使得在已知张量算子边界记录依赖，再用同一个 `Graph` 优化和求导，成本更低，也容易审计。

Burn 在 [IR 图边界](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-ir/src/graph.rs#L24-L84)中单独描述输入、输出和中间值。[张量层的 graph capture](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-tensor/src/tensor/api/graph.rs#L26-L84)还会安排规划运行，等编译、自动调优和分配趋于稳定后再进入硬件捕获。硬件不支持时，保留的闭包还能用于回退。[回放调用者的安全义务](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-tensor/src/tensor/api/graph.rs#L142-L174)明确涉及原始设备缓冲区的有效期和更新顺序。Tensail 目前选择可检查的失败语义。捕获失败或显式请求的设备不可用时抛出错误，由调用者决定是否继续 eager 执行。这避免悄悄把训练时的随机掩码当常量，或把设备计时混入主机执行。

Candle 把许多判断放在具体设备对象上。[CudaDevice 的捕获检查](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cuda_backend/device.rs#L158-L167)会在启用相应缓存的捕获路径上拒绝主机复制，[get_or_load_func](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cuda_backend/device.rs#L339-L361)负责加载和复用内核函数。Tensail 也把设备上传下载留在计划边界。输入和参数由调用方显式绑定，框架不会在捕获时把外部张量的内容序列化成常量。

### 动态形状与缓存

PyTorch 的 [ShapeEnv](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/fx/experimental/symbolic_shapes.py#L4021-L4055) 可以[创建符号](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/fx/experimental/symbolic_shapes.py#L5852-L5885)、[生成约束](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/fx/experimental/symbolic_shapes.py#L6218-L6253)并[在新参数上检查表达式](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/fx/experimental/symbolic_shapes.py#L7173-L7238)。这允许同一套代码覆盖满足条件的不同尺寸，代价是符号推理、守卫管理以及运行时算术。详见 [Dynamic Shapes Core Concepts](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/compile/dynamic_shapes_core_concepts.html)。Candle 的[普通广播](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/shape.rs#L189-L208)和[矩阵广播](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/shape.rs#L229-L246)则直接基于具体维度计算。

Tensail 采用固定秩、具名维和有界精确特化。它能让相同的批次符号同时约束输入、目标和掩码等张量，具体的广播、`reshape(-1)`、均值分母、梯度缩减和临时槽尺寸继续复用已有形状推导。第一次遇到新签名时重建图体，因此按维度分支的程序能安全地选另一条路径。每个形状都不同的工作负载会频繁重建。这里尚未生成一份可接受任意符号长度的机器码。选择常用长度分桶时还要由模型提供正确的填充和掩码语义，框架不会自行补零并改变归一化分母。

### 混合精度的四个决定

1. **存储。** [Candle DType](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/dtype.rs#L95-L109)将 F16 和 BF16 都计为两个字节。Tensail 用 `FixedArray[UInt16]` 持有编码，避免把 Float32 数组仅标记成低精度。原始导入导出保留 NaN 载荷。数值转换采用最近偶数舍入，Double 直接转换可以避开先转 Float 再舍入的中点误差。
2. **算子选择。** PyTorch 用[转换策略](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/autocast_mode.h#L425-L444)和[注册表](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/autocast_mode.cpp#L194-L214)区分[矩阵类运算](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/autocast_mode.h#L843-L848)、[归一化](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/autocast_mode.h#L878-L890)及[概率与归约](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/autocast_mode.h#L927-L936)。[cached_cast](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/autocast_mode.cpp#L134-L165)仅对满足条件的权重缓存转换结果。Tensail 当前仅缩窄矩阵乘法的操作数，包括 `linear` 的输入和权重。偏置、矩阵输出、残差、归一化与损失保持 Float32。一次计划内同一操作数的转换可共享。没有全局 autocast 开关。
3. **累加。** PyTorch 的 [FP16 批量 GEMM](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/cuda/CUDABlas.cpp#L826-L850)和 [BF16 分支](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/cuda/CUDABlas.cpp#L884-L896)分别指定矩阵的数据类型和计算精度。[Candle 的半精度 GEMM](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cuda_backend/mod.rs#L2636-L2694)也把降低计算精度作为单独决定。Tensail 的混合计划至少以 Float32 累加，输出可以超过 65504。显式低精度 eager 张量仍返回相同存储类型，两种 API 的舍入位置不同。
4. **更新与恢复。** [Burn 的 OptimizerPrecision](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-optim/src/optim/precision/config.rs#L9-L49)分离更新计算、统计量存储和权重存储，[WeightStorage](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-optim/src/optim/precision/weight.rs#L5-L31)将辅助状态与参数一起维护。PyTorch 的 [GradScaler 反缩放](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/amp/grad_scaler.py#L251-L306)、[非有限值跳步](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/amp/grad_scaler.py#L368-L392)和[缩放器更新](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/amp/grad_scaler.py#L489-L506)强调先检测再发布。Tensail 为紧凑参数维护 Float32 主副本和动量，遇到一次溢出时整组跳步。普通 Float32 参数配合计划级混合精度时，无须再为每个参数复制一个主权重。详见 [PyTorch AMP 文档](https://docs.pytorch.org/docs/2.16/amp.html)和 [NVIDIA 混合精度训练说明](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/)。

### CUDA 后端中值得保留的分层

- [Burn CUDA 入口](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-cuda/src/lib.rs#L3-L26)让不同运行时共享 CubeCL 后端，通过设备选择运行时，构建时无需 CUDA Toolkit。[CubeCL 流捕获实现](https://github.com/tracel-ai/cubecl/blob/ffcd704b8805329dd3a2db234c4aecbf9fa73afb/crates/cubecl-cuda/src/compute/capture.rs#L33-L82)把开始捕获、结束、实例化、上传与启动放在 CUDA 运行时，另有[资源释放路径](https://github.com/tracel-ai/cubecl/blob/ffcd704b8805329dd3a2db234c4aecbf9fa73afb/crates/cubecl-cuda/src/compute/capture.rs#L104-L160)。Tensail 先共享 MoonBit 里的操作语义、形状、梯度和数据生命期。硬件命令、可用管线和线程组大小仍归各设备实现。
- [Candle 的 GEMM 参数规划](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cuda_backend/mod.rs#L1402-L1463)基于 stride 决定转置，并将行主序输入适配到 cuBLAS 的列主序接口。[按 dtype 分派](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cuda_backend/mod.rs#L2258-L2292)与布局推导分开。现有 `GemmShape` 已表达行主序的逻辑 M、N、K、转置及广播批次。未来后端可在单一边界转换布局。独立批次广播不一定能表示为一组固定 batch stride。
- PyTorch 检查[非默认捕获流](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/cuda/CUDAGraph.cpp#L160-L183)，为捕获建立[内存池联系](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/cuda/CUDAGraph.cpp#L239-L272)，在[结束与回放](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/cuda/CUDAGraph.cpp#L365-L435)之间保留必要的状态。[CUDA 缓存分配器的说明](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/c10/cuda/CUDACachingAllocator.cpp#L146-L171)解释了地址为什么要保留。设备图的空间只有在图对象和所有相关工作均不再需要时才能重用。形状缓存本身不能证明某块地址可以回收。

## MoonBit 实现与取舍

- [录制器](../src/capture.mbt)只在同步前向闭包内持有样例与表达式的对应关系。每个值按对象身份识别，不能用共享存储指针替代。退出时由 `defer` 释放作用域。首次调用会执行前向闭包，索引、卷积等算子可以只构造同形占位结果，显式 `prepare` 适合预热。固定 `Plan` 不保留样例或反向 tape。`scalar`、`full`、`zeros` 和 `ones` 只记录形状与填充值，构造时需与样例同精度，重放时沿用计划的执行精度。用于组装其他结果的私有缓冲区不会被记录成常量。动态计划出于再次特化的需要，会保留用户闭包及其捕获的外部对象。
- [形状缓存](../src/dynamic.mbt)按最近使用顺序保留有限个不可变快照。浮点输入和 [Int32 网格](metal-operators.zh-CN.md)各自编号，共用维度符号，实际形状一起参与缓存查找。无效形状或构图错误不淘汰旧计划。每个形状最多保留一个 Metal 可执行计划，更改请求的紧凑输入列表会替换该设备快照。已发出的任务有独立的缓冲区租约。
- [精度改写](../src/precision.mbt)在矩阵和卷积输入前插入可共享的 `Pack`。主机 BLAS 读取一次舍入后拓宽的 Float32 数据。[Metal 调度器](../src/schedule.mbt)按四字节分配单位给每个半精度缓冲区向上取整。只有一个输入的所有别名均只供相同格式的 `Pack` 读取时，才允许直接绑定紧凑存储。输出别名、残差和多种精度的消费者都会保留原值。
- [Metal 内核](../src/metal_matmul.mbt)在具备所需能力的 Apple GPU 上用 8×8 SIMD 矩阵指令累加 32×32 输出。两个输出维度均至少为 32 时，最末的窗口向内平移以保证读取合法。回写时只保留原分块负责的行和列，防止重叠写入。内维最后不足 8 的部分在组内补零。[MLX 的块内累加](https://github.com/ml-explore/mlx/blob/e2e0e38d2df6215680e83f048861bcb121737199/mlx/backend/metal/kernels/steel/gemm/mma.h#L193-L209)和[分块加载](https://github.com/ml-explore/mlx/blob/e2e0e38d2df6215680e83f048861bcb121737199/mlx/backend/metal/kernels/steel/gemm/gemm.h#L92-L134)提供了性能比较思路。M4 上的探针发现，MPS 能接受 Float16 输入和 Float32 输出，但奇数内维的独立测试出现了约 10⁻⁴ 的误差，直接提交 BF16 还会触发输入类型断言。独立的 Float32 测试还在非整块上触发了越界读取。当前 MPS 仅接收符合批次条件且 M、N、K 均为 32 的倍数的 F32 矩阵。常驻图中的其余情况由自有着色器执行。见[实测和 PyTorch 对照](precision-benchmarks.zh-CN.md)。设备边界参考 [Metal 特性表](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)、[Metal 着色语言规范](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)与 [MPSMatrixMultiplication](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication)。
- [线性层与梯度](../src/graph_grad.mbt)保留偏置加入后再舍入的语义。Float32 执行可以把带偏置的乘法拆开，把加偏置与后续激活融合。共享右矩阵且左输入无需转置时，权重梯度用所有批次行一次做完，避免先写出每批的局部权重梯度。可复制的 reshape 共享同一份舍入结果，显式无复制视图仍在源张量上检查步长。
- [多轴归约](../src/metal_reduce.mbt)复用主机的内外层布局，连续轴进入行或列内核，分离的轴按逻辑位置求偏移。均值只除以一次总元素数。长行的线程组只在 Float32 缓冲区中暂存部分和。广播的反向归约沿用同一规则。
- [因果注意力](../src/nn/attention.mbt)可捕获位置决定的 `causal_softmax`。[短查询内核](../src/metal_attention.mbt)识别查询或分数上的缩放，按原来的先后顺序应用精度转换。分数或概率有其他读者时保留中间结果。默认左上对齐，矩形分数矩阵的允许条件是 `key - query <= diagonal`。当查询对应缓存末尾时，可以显式传入 `diagonal=keys-queries`。这与 [PyTorch 对两种因果对齐的区分](https://docs.pytorch.org/docs/2.16/generated/torch.nn.attention.bias.CausalVariant.html)一致。主机和设备都在归一化时跳过被遮蔽的 logits。全屏蔽行的输出和梯度均为零。该优化省掉三角掩码，仍需要存储注意力分数。任意布尔掩码须在即时模式执行。
- [原生桥](../src/metal_native.mbt)遵循 [MoonBit FFI 的借用约定](https://docs.moonbitlang.com/en/latest/language/ffi.html)。同步调用才借用 MoonBit 数组，异步提交持有设备对象。图接口与精度扩展分别探测，旧插件可以用 Float32 输入和通用 Metal 内核继续执行混合计划。

## RTX 5070 Linux 主机可用后的验证顺序

以下各项要在真机上验证。当前包没有 CUDA 实现、CUDA Graphs 回放或 CUDA 性能数字。

1. **先验证运行时边界。** 在隔离的 Native 工作区读取驱动版本、计算能力、显存上限和可用库。优先使用可选插件，缺失库时普通 CPU 目标仍能构建。先做单设备、单流、独立输入输出和显式等待。用 [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) 对照行主序的四种转置组合、独立广播、奇数行宽、零 K 和带偏移视图。分别报告严格 FP32、FP16/BF16 输入与 FP32 累加，记录是否启用了 TF32 或降低精度的归约。
2. **再验证计划和内存。** 同一组输入先用主机参考、再用设备路径，逐项比较前向、种子 VJP、溢出跳步和恢复。分别核算首编译、热回放、常驻输入、主机往返以及峰值显存。核实同流复用、跨流依赖和仍在途时淘汰计划的行为，内存检测覆盖越界、未初始化读取与提前回收。按数据传输和 kernel launch 计数查找瓶颈后，再决定哪些融合值得移植。
3. **最后评估硬件捕获。** 用具体形状预热内核、库句柄、工作区和分配池。固定输入、输出和临时地址，捕获窗口里不编译、不调优、不发起同步主机读取。用新值覆盖稳定输入区再回放，对同一输入签名反复改变数据，确认输出随之变化。并发回放要么拥有独立的活动缓冲区，要么按事件串行化。测试捕获失败、流失效和退出时清理。只有对照普通提交能证明收益时，才给该执行路径设置默认策略。参考 [CUDA 流捕获接口](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html)和 [CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)。

这些检查不要求调整主机驱动、配置远程访问或更改用户的日常环境。实际环境不满足条件时应单独记录。
