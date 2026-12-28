# Tensail 的设计依据与实现

Tensail 要解决的第一个问题是让 MoonBit 程序能完成一次可信的训练更新。从环境读入一批观测，执行策略和价值网络，按整数动作取出对数概率，让两个损失的梯度在共享层汇合，最后更新参数并保存状态。这条路径会同时暴露张量布局、数值精度、广播反向、参数身份和小批次延迟的问题。

本文中的外部源码链接固定到调研时读取的提交。文末列出尚未解决的约束。即时执行的测量条件、原始命令与局限见[性能与训练验证](benchmarks.zh-CN.md)。固定形状的[计算图、Metal 后端与内存复用](gpu.zh-CN.md)以及[设备实测](gpu-benchmarks.zh-CN.md)单独记录。

## 先看 MoonBit 现有实现

| 项目 | 读到的实现 | 对 Tensail 的影响 |
| --- | --- | --- |
| walkzzz/torch | [Tensor](https://github.com/walkzzz/torch.mbt/blob/1dd6d10b6349c8b5333cc0c948040ef2ca33985f/tensor/tensor.mbt#L11-L41) 的主数据字段是 `Array[Double]`，构造时按 dtype 转值。[矩阵乘法](https://github.com/walkzzz/torch.mbt/blob/1dd6d10b6349c8b5333cc0c948040ef2ca33985f/ops/matmul.mbt#L176-L209) 有专用的二维路径，[梯度累加](https://github.com/walkzzz/torch.mbt/blob/1dd6d10b6349c8b5333cc0c948040ef2ca33985f/tensor/autograd.mbt#L47-L88) 写入张量相关的可变状态。 | 这套接口适合快速搭建网络。面向 BLAS 的 F32 输入需要能直接借用的连续 Float 缓冲区。保留数值上的 F32 舍入无法降低 Double 数组的存储成本。 |
| MoonBitStack / moonvec | [matmul](https://github.com/moonbitstack/moonvec/blob/4919532aad34232b27afd1134069554dfd6025c0/src/dot.mbt#L11-L71) 处理向量提升、广播和布局，[exec_matmul](https://github.com/moonbitstack/moonvec/blob/4919532aad34232b27afd1134069554dfd6025c0/src/simd.mbt#L143-L175) 在内层循环中通过通用数值读写和二元运算处理多种类型。 | 复用 NumPy 风格的形状规则。把物理精度的选择移到热循环外，让编译器看到固定类型数组。 |
| MoonBitStack / moonjax、moonggml | [moonjax 张量](https://github.com/moonbitstack/moonjax/blob/0d8a25a7b3ac19b4bd0e78093f764fc1d832bb04/src/spec/tensor.mbt#L81-L90) 区分立即值、符号和追踪状态，[图降级路径](https://github.com/moonbitstack/moonjax/blob/0d8a25a7b3ac19b4bd0e78093f764fc1d832bb04/src/jit/lower.mbt#L359-L385) 会尝试把程序交给 ggml。moonggml 的 [CPU 矩阵内核](https://github.com/moonbitstack/moonggml/blob/3178a632b7b92f4ee5c3a7a3f4bdb4729e83e700/src/cpu/matmul.mbt#L13-L63) 和 [WGPU 算子支持表](https://github.com/moonbitstack/moonggml/blob/3178a632b7b92f4ee5c3a7a3f4bdb4729e83e700/src/wgpu/backend.mbt#L64-L84) 各有支持范围。 | 多层编译结构利于整图调度。Tensail 用即时求导处理控制流变化频繁的计算，用显式固定形状图处理重复执行的部分。调用方可以看到当前 CPU 后端和实际 GPU 计数。 |
| MoonBitStack / moondl、moonrl | [Linear](https://github.com/moonbitstack/moondl/blob/510c6ef2f5b9a47bfd206473ccfeb0505898804b/src/nn/linear.mbt#L80-L116) 展示层和数组的分工。[CartPole PPO 示例](https://github.com/moonbitstack/moonrl/blob/df2e3587c5bf7187bed13bf8f59a0248363b2120/src/examples/01-cartpole-ppo/main.mbt#L4-L21) 展示短轨迹与优势估计，[PpoAgent 的动作选择](https://github.com/moonbitstack/moonrl/blob/df2e3587c5bf7187bed13bf8f59a0248363b2120/src/algo/policy.mbt#L36-L70) 给出了贪心路径。 | 借鉴分包方式。将采样和评估分开，支持从 logits 采样、保存旧 log probability、反向计算联合目标，以及导出后由官方环境独立评估。 |

这些观察只针对链接中的代码。不同库具有不同的算子范围、数据类型与图执行模型。[可复现对照](../benchmarks/peers/peer_bench_test.mbt)单独验证了一种稠密 CPU 矩阵乘法，不能据此给整个生态排名。

## 运行时边界

```mermaid
flowchart TD
  examples[应用与示例] --> dist[distributions]
  examples --> nn[nn]
  examples --> optim[optim]
  optim --> nn
  optim --> safe[safetensors]
  optim --> tensor[tensail]
  nn --> tensor
  dist --> tensor
  safe --> tensor
  tensor --> portable[MoonBit 内核]
  tensor --> ffi[Native / LLVM 数组借用]
  tensor --> graph[Graph / Plan]
  graph --> portable
  graph --> schedule[融合与存储规划]
  schedule --> ffi
  ffi --> blas[Accelerate 或 OpenBLAS]
  ffi --> metal[可选 macOS Metal 插件]
```

依赖方向由各目录的 `moon.pkg` 定义。张量、布局、物理存储、求导和内核放在[同一个包](../src/moon.pkg)，它们共享一组外部无法构造的内部类型。上层包通过公开方法使用张量。核心包不依赖网络层、训练策略或序列化格式。安装 Tensail 不需要把对照项目加入依赖。

### 为什么采用动态秩和两种物理精度

Burn 的 [Tensor](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-tensor/src/tensor/api/base.rs#L76-L88) 把秩和种类放在类型里，[BackendTypes](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-backend/src/backend/base.rs#L29-L45) 用关联类型描述设备和原语，[AutodiffBackend](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-backend/src/backend/base.rs#L688-L707) 在此之上定义可微后端。这样能在类型系统中提前发现一些错误，也需要一整套跨后端的运算契约。

Tensail 把秩留在运行时。广播、负轴、动态形状和 `einsum` 共用一套验证逻辑。Float32 与 Float64 分别对应 `FixedArray[Float]` 和 `FixedArray[Double]`。F16 和 BF16 各以独立格式编码在 `FixedArray[UInt16]` 中。内部 [Real trait](../src/elementwise.mbt) 只包含内核需要的运算，匹配存储枚举后调用具体化的泛型实现。不同精度必须显式 `cast`。整数坐标和布尔条件由 `Indices`、`Mask` 表达，不参与浮点求导。

代价是形状错误要在运行时处理。可能失败的运算返回带 `raise TensorError` 的类型签名。MoonBit 的标准算术运算符有固定的 trait 签名，显式的 `x.add(y).mul(z)` 允许正常传播形状或类型错误。网络层使用 [MoonBit 的开放 trait 与 trait object](https://docs.moonbitlang.com/en/latest/language/methods.html)，支持异构 `Sequential`，像多输入注意力这样的运算可以直接调用普通函数。

## 从物理存储到逻辑索引

PyTorch 的 [TensorImpl](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/c10/core/TensorImpl.h#L478-L500) 将存储与视图元数据分离。Candle 的 [Tensor_](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/tensor.rs#L25-L70) 也把布局、存储和操作身份放在同一个句柄下，[Layout](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/layout.rs#L285-L340) 直接描述广播与连续分块。Tensail 的 [Tensor](../src/tensor.mbt) 由不可变存储、[Layout](../src/layout.mbt) 和可选图节点组成。

- 逻辑坐标 `i` 的物理位置是 `offset + Σ i[d] × stride[d]`，单位为元素。标量形状为 `[]`，含一个元素。形状乘积按 Int32 检查。即使存在零长度轴，非零维度的乘积仍须可表示，以便删除空轴后能建立有效布局。
- 构造函数快照输入。公开的形状、步长和数值数组是副本。只有尚未发布的结果缓冲区可写。切片、转置、翻转、对角线、广播共享底层存储。保留一个很小的切片也可能保留整个原始分配。
- 广播从右对齐，扩展的轴步长为零。翻转产生负步长。单元素轴不影响连续性。`view` 只在同一等步长区间可拆分或合并时成功。`reshape` 必要时按逻辑顺序复制。实现和反向路径在 [views.mbt](../src/views.mbt)。
- PyTorch 的 [TensorIterator](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/TensorIterator.cpp#L614-L647) 合并相邻维度，并在[广播步长计算](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/TensorIterator.cpp#L1255-L1277)中处理扩展。Tensail 的 `Layout::run` 找出末尾最长的等步长区间，二元操作取两边可共用的较短区间。每段只计算一次起点。连续段走紧凑循环，普通段支持逆序和重复读取，无需按元素分配索引表。

在上述边界内，`MutArrayView.unsafe_get/set` 只访问验证过的片段。原生输出在完全覆盖的内核中使用 MoonBit 运行时的数值数组分配函数。首次写入前不会读取。需要累加的纯 MoonBit 矩阵乘法、scatter、重叠 fold 和空内积仍从零开始。外部不能取得任意可写存储或自定义不受约束的步长。

## 内核调度和数据移动

### 矩阵乘法与仿射层

[matmul.mbt](../src/matmul.mbt) 先按向量、矩阵、批次三层语义处理秩。左右的批次维可独立广播。若右边是共享的二维矩阵且左边连续，左边的前导维合并为行，一次 GEMM 完成整批。这个选择参考了 PyTorch 的 [linear 展平路径](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/native/Linear.cpp#L51-L85) 和 Candle 的 [共享右矩阵优化](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cpu_backend/mod.rs#L1489-L1500)。线性层权重采用 `[out, in]`，偏置直接写入新结果。这样训练时可以用同一权重布局计算前向与梯度。

[gemm.mbt](../src/gemm.mbt) 接受非零偏移和带填充的行间距。若其中一个矩阵轴步长为 1，另一个轴满足 BLAS 的 leading dimension 约束，就能传递原始数组、偏移和转置标志。其余布局先打包成连续矩阵。空内积直接返回零，避免用零维调用外部库。

| 执行路径 | 选择与代价 |
| --- | --- |
| MoonBit | 编译到 Native、JS、Wasm、Wasm GC 或 LLVM。按 K 方向分块，内层顺序更新输出。转置右矩阵的临时面板最多 32 行，小批次可直接做点积。 |
| macOS Native / LLVM | [cpu.c](../src/cpu.c) 运行时加载系统 Accelerate，优先使用 LP64 新接口，兼容旧 CBLAS 符号。连续的指数、对数、正弦、余弦与 tanh 可用 vForce。 |
| Linux Native | 支持 glibc 2.34 及以上时动态查找 `libopenblas.so.0`。检查 [OpenBLAS 配置](https://www.openmathlib.org/OpenBLAS/docs/faq/) 并拒绝 ILP64，以免整数 ABI 不匹配。Windows、缺少库或不符合以上条件时保留 MoonBit 路径。 |
| macOS 即时 GEMM | [同步入口](../metal/sgemm.m)处理三个维度均达到阈值且是 32 的倍数的 F32 GEMM。MPSMatrixMultiplication 复制有效行、提交、等待成功后回写。命令失败时 CPU 重算，计数可以查询。 |
| macOS 图执行 | [图执行入口](../metal/graph.m)接收预编译步骤和驻留设备的数据。矩阵库与自定义着色器共享命令缓冲区，完成后才向调用者提供结果。图执行错误显式报告。 |

[MoonBit FFI](https://docs.moonbitlang.com/en/latest/language/ffi.html) 的 `#borrow` 让原生函数在调用期间访问数组。插件不缓存 MoonBit 指针。即时 GEMM 在借用结束前回写结果。设备图先把数据上传到独立缓冲区，再由用户持有的外部对象和在途命令共同维护其寿命。[后端配置与诊断](backends.md)给出启用和确认实际执行路径的方法。

### 复合算子如何使用同一套原语

- [einsum](../src/einsum.mbt) 解析显式和隐式输出、重复下标与省略号。重复标签先取对角线。参数顺序从左到右，每步尽早归约最后一次使用的标签，再把剩余维度分成批次、左输出、收缩、右输出四组，交给[矩阵乘法](../src/contraction.mbt)。思路来自 [PyTorch sumproduct_pair](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/native/Linear.cpp#L167-L268)。多输入表达式没有全局路径搜索，书写顺序可能显著影响峰值内存。
- [主机卷积](../src/convolution.mbt) 对 NCHW 使用 unfold、分组批量矩阵乘法和 reshape，转置卷积用 fold 累加重叠位置。1×1、无填充、步长为 1 的情况直接 reshape。类似 [PyTorch CPU 卷积](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/native/ConvolutionMM2d.cpp#L29-L76)，列展开便于共享 GEMM，但大核会放大工作区。池化直接扫描窗口。
- [注意力](../src/nn/attention.mbt) 依次计算缩放点积、掩码、归一化、训练期 dropout 和值向量乘法。[PyTorch 数学路径](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/native/transformers/attention.cpp#L995-L1036) 和 [安全 softmax](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/native/transformers/attention.cpp#L770-L790) 给出了对照。普通 softmax 的全负无穷行可产生 NaN。`masked_softmax` 约定 true 表示允许，全遮蔽行返回零且不回传梯度。当前注意力显式保存分数，空间开销随序列长度平方增长。
- [主机 topk 与排序](../src/order.mbt) 按行维护最多 k 个源坐标，堆顶保留入选值中最差的一个，结果统一通过 gather 取值。与 [PyTorch 的部分排序与选择分支](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/aten/src/ATen/native/TopKImpl.h#L26-L76) 相比，这里只有一条 O(n log(k+1)) 路径，易于约定同分时按源位置排序。前缀和沿单轴累加，反向等价于后缀和。
- [线性方程组](../src/solve.mbt) 在独立的列主序 Double 工作区上执行部分选主元 LU 或三角求解，因子可被不同右端和广播批次复用。对应的 LAPACK 或 BLAS 符号缺失时，单项回到 MoonBit。对 `AX=B`，给定上游 `G`，先求 `AᵀZ=G`，再将 `Z` 和 `−ZXᵀ` 分给 B 和 A，并分别消去广播维。两个分支共享一次转置求解。参见 [solve 的导数](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/csrc/autograd/FunctionsManual.cpp#L6666-L6712) 和 [Cholesky 的导数](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/csrc/autograd/FunctionsManual.cpp#L2291-L2314)。奇异矩阵的行列式可返回零，当前不提供奇异点的行列式梯度。

### 数值规则

主机 F32 的归约、前缀和及归一化统计量使用 Double 累加，再按输出精度舍入。方差采用中心化后的第二遍求和。LayerNorm 只需为每行额外保留一个逆标准差。F64 的 L2 范数用缩放避免中间平方上溢。F32 的矩阵累加精度由所选 GEMM 决定。不同后端的舍入顺序会有差异。

[softmax 和 log-softmax](../src/probability.mbt) 先减去最大值，连续末轴用局部缓冲区完成归一化。直接从平移后的 logits 扣除对数和，避免先把极小修正加回大数再相减。分类损失以最后一轴为类别。回归损失要求预测和标签同形，防止把 `[B]` 和 `[B,1]` 默默广播到 `[B,B]`。

## 从前向到反向

PyTorch 的 [autograd engine](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/csrc/autograd/engine.cpp#L1345-L1378) 会在依赖就绪后调度节点，[SavedVariable](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/csrc/autograd/saved_variable.cpp#L166-L184) 通过版本检查防止反向使用已被原地修改的值。Burn 的 [AutodiffTensor](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-autodiff/src/tensor.rs#L19-L33) 持有自动求导状态，[梯度容器](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-autodiff/src/grads.rs#L114-L155) 管理梯度的消费和保留。Candle 的 [backward](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/backprop.rs#L165-L201) 返回独立的 GradStore。这些方案共同面对的问题是共享参数、多条使用路径和中间结果的生存期。

[Tensail 的实现](../src/autograd.mbt)采用以下规则。

1. 新张量默认不跟踪。只有存在被跟踪的父节点时才建立新节点。`track()` 对已跟踪的值保持身份，`detach().track()` 建立独立叶子。节点编号取自当前 MoonBit 运行时内递增的 Int64，运行时不持有全局活跃张量表。
2. 每条边指向父节点，保存一个向量雅可比积函数。它只捕获所需布局、脱离图的张量或分解因子。即使同一参数出现两次也保留两条边。正向值对外不可变，避免了原地修改后的版本冲突。
3. 第一次迭代遍历统计每个父节点有多少份贡献。第二次从输出种子反向传播，累加后减计数。该节点全部贡献到齐才继续向父节点传播。图遍历开销为 O(V+E)，算子自身的代价另计。没有递归调用深度限制。
4. 一个元素的输出默认使用 1 作为种子，其他输出要求同形同精度的显式种子。梯度默认只保留叶子，`retain_intermediates=true` 可用于诊断。`backward` 可以重复执行，`Gradients.add` 用于不同微批之间的显式累加。
5. 双目广播的梯度沿扩展维求和。矩阵乘法使用 `G Bᵀ` 和 `Aᵀ G`，再消除各自的广播。可对照 Burn 的 [float_matmul](https://github.com/tracel-ai/burn/blob/d81fd7b09602a6898fd386d9c1bc5e4e453785cb/crates/burn-autodiff/src/ops/tensor.rs#L713-L768) 和 Candle 的 [广播反向](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/backprop.rs#L481-L501)。gather 的反向为 scatter-add，重复词元或动作不会丢失贡献。

一个典型的训练步骤中，策略头和价值头共用编码器。若两次单独更新权重，后一支就会拿到过期参数。示例先构造一个标量联合目标，再调用一次反向，使共享节点看到来自两个头的完整上游梯度。保存 loss 本身仍会保留它可达的图。记录长时间训练日志时，应只保存 `loss.item()` 或脱离图的快照。

## 参数、优化器和文件

[Parameter](../src/nn/module.mbt) 是拥有当前叶子的可变句柄。赋值时先检查形状和精度，再替换叶子。旧图继续读取原快照。`Train` 使用当前叶子并启用 dropout。`Eval` 读取脱离图的参数并关闭 dropout，如果调用者显式跟踪输入，仍可以求输入梯度。

[Optimizer.step](../src/optim/step.mbt) 先按参数顺序取得当前梯度，计算全局 L2 范数并按需裁剪，再建立下一步参数和状态。所有检查成功后才逐个替换叶子、提交状态并前进一步。过期梯度查不到当前叶子的编号，非有限梯度或更新失败也不会部分修改参数。这里的原子性只针对单个运行时中的同步错误处理。多线程并发访问没有事务保证。

- SGD 支持动量和 Nesterov。Adam 的 L2 项进入梯度，AdamW 的权重衰减单独作用于权重。裁剪系数参考 [PyTorch clip_grad_norm_](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/nn/utils/clip_grad.py#L170-L183)，偏差修正及 epsilon 位置可对照 [Adam](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/optim/adam.py#L531-L547)。融合内核一次遍历同时写出两个新矩和新权重。[对照测试](../src/optim/optimizer_test.mbt)检查连续多步、梯度裁剪、失败回滚及恢复。
- [SafeTensors](../src/safetensors) 采用[官方格式](https://github.com/safetensors/safetensors/blob/82651113813c334ef323ff567dc0373a78f84253/README.md#L76-L104)的 F32/F64 子集，按逻辑行主序输出小端字节。解码检查头长度、UTF-8、重复键、无符号整数语法、区间和精确字节覆盖。格式里的形状不允许负号或浮点形式。编解码器处理内存中的整份数据，文件打开、权限、持久化和替换由应用负责。
- [检查点](../src/optim/checkpoint.mbt) 由参数、动量或一二阶矩、步数和当前超参数构成，按相同参数顺序恢复。同形参数互换无法自动识别。Metal 训练同步后会保存下一批的 Philox 密钥。应用仍需保留即时执行的随机流、环境状态、数据位置与调度进度。导出推理权重时可直接指定 PyTorch 的 `state_dict` 名称。

## 对强化学习的针对性检验

[Categorical](../src/distributions/categorical.mbt) 接收类别在尾轴的 logits。采样得到整数，策略损失通过查询 log probability 保持可微，参见 [PyTorch Categorical](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/distributions/categorical.py#L144-L157)。无效动作掩码可以广播，每行至少需要一个有效动作。[Normal](../src/distributions/normal.mbt) 提供普通采样、可重参数化采样和 tanh 压缩的连续动作。对数密度用压缩前的样本计算雅可比修正，避免 tanh 饱和后直接计算 log(0)。可对照 [Normal.rsample](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/distributions/normal.py#L77-L101) 和 [TanhTransform](https://github.com/pytorch/pytorch/blob/46732ab04d80d52c377974c6cdcfb906fb889a84/torch/distributions/transforms.py#L727-L734)。多维独立动作的联合对数密度需要沿动作维求和。

[PPO 示例](../src/examples/ppo)实现 [PPO 的截断代理目标](https://arxiv.org/abs/1707.06347) 和 [GAE](https://arxiv.org/abs/1506.02438)。[物理更新](../src/examples/ppo/cartpole.mbt)对照 [Gymnasium CartPole](https://github.com/Farama-Foundation/Gymnasium/blob/63232ee2d64f351a5ad9ab76c0488aef2f419687/gymnasium/envs/classic_control/cartpole.py#L126-L209)。真正终止时后继价值为零，达到时间上限或采样段结尾时读取最终观测的价值。两种边界都停止向之前回合传播下一段的优势。这样收集的轨迹不会跨 reset 串联。训练采用随机策略，评估采用贪心策略。可复现步骤见[验证记录](benchmarks.zh-CN.md)。

## 当前边界与后续判断

当前支持稠密实数张量与一阶反向模式。显式图支持主机重放和部分算子融合，[动态计划和混合精度](execution.zh-CN.md)支持有界形状缓存、联合前后向和带主权重的训练。设备驻留限定单个 Metal 设备，矩阵和卷积输入可以用 F16 或 BF16。[设备索引、随机数和卷积](metal-operators.zh-CN.md)共用同一套调度和存储管理。尚无稀疏布局、二阶梯度、CUDA 或分布式执行。索引和维度使用 Int32，实际可分配大小还受目标运行时与可用内存限制。图编号、参数变更和随机流面向单个 MoonBit 运行时。验证结果受具体工具链、硬件与内核选择影响。

选择执行方式时，先测量实际形状下的主机时间、常驻设备时间与传输时间。短查询注意力已有专用内核，长序列、带掩码的注意力和主机卷积列展开仍需单独评估峰值占用。
