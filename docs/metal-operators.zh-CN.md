# Metal 上的索引、随机数、卷积和融合

[运行环境](backends.md) · [索引与密钥示例](../src/README.mbt.md#index-inputs-and-replay-keys) · [训练示例](../src/optim/README.mbt.md#resident-metal-training) · [手写数字 CNN](metal-training.zh-CN.md#手写数字分类与中途恢复)

以 [CNN 分类器](../src/examples/digits/main.mbt) 为例，像素和类别编号分别上传，卷积与池化生成特征，训练时 Dropout 改变每一批保留的特征，交叉熵按真实类别读取对数概率。反向使用相同的索引和掩码。一次提交完成一个批次，`run` 逐条检查命令完成情况，多批共用一次 32 字节报告回读。评估时在 GPU 上选出类别，只下载 Int32 预测结果。

下面的源码链接固定到 2026-12-28 阅读的 MLX `5cb41f9` 和 PyTorch `5bbc02e`。末尾的数值实验使用本机已编译版本，和阅读的提交分开记录。

## 整数是独立的位置参数

MLX 的 [Embedding](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/python/mlx/nn/layers/embedding.py#L26-L36) 直接按索引读取权重。它的 [Metal 索引实现](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/mlx/backend/metal/indexing.cpp#L96-L118) 会识别首轴整行读取。PyTorch MPS 的 [index_select](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/operations/Indexing.mm#L665-L736) 区分没有索引与每个索引选出的切片长度为零，两者的越界检查不同。它也支持在 [GPU 检查索引](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/operations/Indexing.mm#L548-L562)。

Tensail 将这几种访问统一成 [Indexing](../src/graph_index.mbt)。`gather` 在同秩网格中逐点选择，`take` 用索引形状替换一条轴，`index_select` 对应一维选择，`embedding` 是带特定反向语义的首轴查表。`Indices` 与浮点张量使用不同的类型和参数列表，不能对索引求导，也不会把大于 $2^{24}$ 的编号舍入成相邻值。

- **捕获。** [Recorder](../src/capture.mbt) 按对象身份记录每个回调参数。同一张表的两个输入可以在下一次重放时绑定不同值。`IndexView` 保存扩展时的步长映射，reshape 保持逻辑顺序。MSL 按逆序逐次映射下标，避免在源代码里反复展开同一个长表达式。`DynamicPlan` 同时检查两组形状中的同名维度，缓存不持有用户的样本数据。
- **提交。** [MoonBit 原生接口](../src/metal_native.mbt) 通过 `#borrow` 传入 `FixedArray[Int32]`。[加载器](../src/metal_loader.h) 复用插件按字复制的接口。数据按逻辑顺序上传时得到精确的最小值和最大值，之后不可变。[计划](../src/metal_index.mbt) 对每个索引输入的所有活跃使用取合法范围交集。重放只检查元数据，错误在提交前返回。
- **空网格。** 例如 `[0]` 的索引没有元素需要检查。用 `[8]` 选择形状为 `[5, 0]` 的表时，编号 8 仍然非法。词项编号必须非负，`padding_idx=-1` 仅用于指定词表最后一行为填充行。
- **设备生成。** `argmax`、`argmin`、`topk`、`sort`、`argsort` 和 `randint_metal` 是独立的同步命令。结果能作为下一计划的 `MetalIndices` 直接绑定。为省去回读，按已知取值范围检查。例如从 100 类中选出的 `argmax` 携带范围 [0, 99]，给只有 80 行的表使用会被拒绝，即使该次恰好都小于 80。

### 重复词项与写入顺序

MLX 的 [scatter](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/mlx/backend/metal/kernels/indexing/scatter.h#L16-L58) 支持原子更新。PyTorch MPS 的 [Embedding 反向](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/kernels/Embedding.metal#L31-L84) 对频次计数和浮点权重梯度使用原子累加，跳过填充行。这样容易获得大量并行工作，但浮点累加的先后顺序可以改变最低几位。

Tensail 的 [scatter_add](../src/metal_index.mbt) 让每个目标元素只有一个写入者。短索引轴按目标扫描源位置，适合每行一个标签。目标轴至少 32 行且索引轴至少 16 个元素时，先复制底张量或清零，再把每条切片按目标行号取余划分成最多 32 组。每组按输入顺序访问属于自己的行。词表扩大时无需为每一行扫描整个词项数组。代价是同一索引可能被多个线程读取，热点集中时负载并不均衡。

`padding_idx` 只阻止来自查表的梯度，前向仍可读到用户赋的值。`scale_grad_by_freq=true` 复用散射对每行求和，并在宽度为 1 的另一张表中计数，最后除以至少为 1 的频次。梯度是稠密张量，优化器的权重衰减仍作用于整张表。设备计数采用 FP32，单个词项超过 $2^{24}$ 次重复时不能保证计数精确。

### 只保留有机会进入 Top-K 的候选项

MLX 的[多块排序](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/mlx/backend/metal/sort.cpp#L114-L166)为键、索引和分区准备空间，[逐轮合并](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/mlx/backend/metal/sort.cpp#L192-L251)。PyTorch MPS 在 [Sort.mm](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/operations/Sort.mm#L39-L112) 中根据类型和几何选择算法，并可限制输出名次区间。

[Metal 排序](../src/metal_order.mbt)先用不超过 256 个线程做块内双调排序，只写出每块前 k 个索引。一个元素若在自己的块内已有 k 个更优元素，就不可能进入全局前 k。合并时在另一个有序前缀上二分求出名次，原始位置打破平局，写入位置互异。两块临时索引缓冲区交替使用。长度 1293、k=7 的行，首轮保留 42 个索引，下一轮只需 21 个。最后按原始字宽取值，避免改变半精度位模式。只取一个时直接归约。

极值索引选第一个 NaN，否则选第一个最优位置。排序升序把 NaN 放在最后，降序放在最前，同值保留输入顺序。`topk(1, largest=false)` 和 `argmin` 在含 NaN 的行上因此可能不同。

## 随机状态属于一次执行

MLX 用 [Threefry 密钥与计数器](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/mlx/backend/metal/kernels/random.metal#L14-L47)生成随机位，[Dropout](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/python/mlx/nn/layers/dropout.py#L29-L35) 在训练期采样伯努利掩码并按保留概率缩放。PyTorch 的 [MPS Dropout](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/operations/Dropout.mm#L43-L104) 在锁内取得种子、推进偏移量，前向写下布尔掩码供反向读取。它的 [Metal 随机工具](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/c10/metal/random.h#L25-L57) 提供十轮 Philox。

Tensail 采用显式的 `RandomKey(seed, counter=...)`。不在图中保存可变的主机随机流。每个 [Philox4x32-10](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf) 块输出 4 个 32 位字。CPU 的 [RandomKey::block](../src/random.mbt) 与 [MSL](../src/metal_random.mbt) 使用相同映射。

| 字段 | 含义 |
| --- | --- |
| 64 位密钥 | 用户给出的种子 |
| 计数器第 0 字 | 逻辑元素编号整除 4，余数选择块内的一个字 |
| 第 1 字 | 图中随机操作的编号，`Graph::apply` 给不同实例划分不同区间 |
| 第 2、3 字 | 本次调用编号的低、高 32 位 |

线程组大小、融合与否和异步任务完成顺序都不参与寻址。前向与梯度共用随机操作编号，以少量整数运算换掉掩码缓冲区。均匀分布取高 24 位，正态分布按相邻字对做 Box–Muller 变换，CPU 与 GPU 的超越函数允许舍入差异。Dropout 直接比较整数与截断到 32 位网格的丢弃阈值，保留项乘以 $1/(1-p)$。概率范围是 $0 \le p < 1$。空样本、`p=0` 和求值模式不需要随机数。

[PyTorch 的整数路径](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/kernels/Distributions.metal#L163-L206)演示了如何将随机字映射到不同整数宽度。Tensail 的 `randint` 和 `randint_metal` 返回 Int32，采用 [Lemire 的乘高位与拒绝采样](https://arxiv.org/abs/1805.10941)。区间宽度为 $w$ 时，若乘积低字小于 $2^{32} \bmod w$ 就对该元素重试。第 1 字的高位置 1，其余位表示重试序号，避免移动相邻元素的采样位置。

- 主机即时调用沿用 PCG。捕获 `rand` 和 `randn` 时不传即时生成器，不创建待求导的随机叶子。捕获 Dropout 时不会消耗层自身的 PCG 流。显式随机算子的主机计划与设备计划均要求传入密钥，独立设备重放每次上传 16 字节。相同计划和密钥复现相同的抽样，`key.advance()` 切换到下一次调用。
- `multinomial` 仍是主机操作。需要带权分类采样时，在捕获前采样，把结果作为整数输入传入。捕获内调用会在消耗主机随机数前报错。
- [训练控制块](../src/metal_train_update.mbt)同时保存种子和调用计数器。每个有随机操作的批次推进一次，FP16 溢出跳步也消耗这一批抽样。整组失败则丢弃候选状态。[训练会话](../src/metal_training.mbt)最多保留 3 条在途命令，成功后才同步更新主机计数镜像。
- `trainer.sync()` 后的[检查点](../src/optim/checkpoint.mbt)含可选的 `philox_seed` 和 `philox_counter`。旧检查点仍可加载，新建随机训练时需首次提供密钥。恢复时省略 `key` 可从下一批接续。数据游标、即时 PCG 流及网络结构仍由应用管理。模型改变随机操作顺序时，对应的抽样也会改变。

## 用同一组窗口参数描述卷积与梯度

MLX [按通道、步幅和分组派发](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/mlx/backend/metal/conv.cpp#L1434-L1516)，有深度卷积、Winograd、隐式和显式 GEMM 路径。[显式展开](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/mlx/backend/metal/conv.cpp#L140-L196)会把临时矩阵限制在一批输出行内，[隐式路径](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/mlx/backend/metal/conv.cpp#L321-L390)按每组通道数挑选分块。PyTorch MPS 给 MPSGraph 分别建立[前向描述符](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/operations/Convolution.mm#L963-L1005)、[输入梯度](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/operations/Convolution.mm#L1191-L1206)和[权重梯度](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/operations/Convolution.mm#L1388-L1405)，还会处理[深度卷积的尺寸限制](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/operations/Convolution.mm#L816-L858)。

Tensail 已有计算管线、参数绑定、缓冲区租约和生成 MSL 的能力。引入第二套图执行器还需要协调临时内存、同步和可见输出。这里由 MoonBit 的 [Conv2d 与 ConvResult](../src/convolution.mbt) 统一记录 NCHW 图像、卷积核、特征图、分组和两条空间轴的有效窗口。图内只需表示三种运算。设 $P$ 把图像的滑窗排成列，下式忽略批和分组下标。

| 结果 | 计算 | 对应入口 |
| --- | --- | --- |
| `Features` | $W P(X)$ | 普通卷积 |
| `Image` | $P^*(W^T G)$ | 输入梯度和转置卷积 |
| `Filters` | $\sum_b G_b P(X_b)^T$ | 权重梯度 |

`P*` 把重叠位置累加。转置卷积的 `output_padding` 参与推导图像大小。三种运算的[反向规则](../src/graph_conv.mbt)互相复用，偏置是通道维广播相加。主机路径沿用展开、矩阵乘法和折叠，可独立对照设备结果。

[直接内核](../src/metal_conv.mbt)按输出像素分配工作。反向对步幅做整除检查，只累加实际采样点。窄通道、逐通道和不支持 SIMD 矩阵的设备都能在 Metal 上执行。权重梯度按系数分配线程组，每组归约批次与输出像素。

[分块内核](../src/metal_conv_tile.mbt)在设备支持、操作数类型相同、每组至少 16 行和 16 列且归约长度至少 8 时使用。每个 SIMD 组处理 16 或 32 行、32 列。沿归约轴每次装入 8 个值，只为当前块计算图像坐标。完整且连续的卷积核或上游梯度块可直接加载到矩阵寄存器。其余路径在组内补零，越界位置不解引用。F16、BF16 输入按原宽度载入，累加保持 FP32。

权重梯度的块数可能很少。将长归约分成最多 16 个互不重叠的子序列，再按固定次序合并，和普通分块归约共用一个临时槽。权重局部和的申请上限为 4 MiB，实际大小也受权重数量、归约长度和分块数约束。例如批量 8、32×32 图像、32 入 64 出的 3×3 卷积，16 份局部梯度需要 $16 \times 64 \times 32 \times 9 \times 4$ 字节，即 1.125 MiB。这个限额不包含激活、梯度结果或驱动开销。

[池化与显式窗口](../src/metal_windows.mbt)沿用相同几何。MLX [用视图表达滑窗](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/python/mlx/nn/layers/pooling.py#L39-L82)，PyTorch MPS [传递平均池化的除数策略](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/aten/src/ATen/native/mps/operations/Pooling.mm#L526-L573)。这里的 `unfold2d` 只在用户要求时物化展开结果。`fold2d`、池化反向由每个输入像素收集所有覆盖它的窗口。最大池化按前向顺序重算胜者，有限值并列取第一个，多个 NaN 取最后一个。大窗口且高度重叠时，重算会增加开销。

## 哪些算子一起执行

MLX 在[融合组合法性判断](https://github.com/ml-explore/mlx/blob/5cb41f977edc3c907519e2769792936831c25ae0/mlx/compile/fuse.cpp#L226-L306)中检查外部读者、输出形状、广播写回和参数数目。PyTorch Inductor 在[调度层](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/torch/_inductor/scheduler.py#L11662-L11713)评估合并对峰值内存的影响，在 [MPS 代码生成层](https://github.com/pytorch/pytorch/blob/5bbc02e694ce24c545b5bd0890fe0314de7ec4f5/torch/_inductor/codegen/mps.py#L742-L755)约束归约后的写入和原地更新。

Tensail 的[调度器](../src/schedule.mbt)从消费者逆序检查每条使用边。一个组只发布一个结果，最多 15 个操作。中间值还有其他消费者、被要求返回或需要改变迭代域时，保留独立结果。存储复用在分组之后按别名的最后一次读取处理。索引读取、卷积和矩阵乘法不能拿输入缓冲区原地写回。

- **加载。** 查表、偏置、激活和 Dropout 可以直接进入求和或均值。整数交叉熵在完全归约前保留最后一条长度为 1 的轴，使目标类别读取、取负及归约能一起执行。log-softmax 仍会计算整行。
- **单目标反向。** 当最后一维每行只选一个位置、网格覆盖所有行且初值为零时，散射结果的行和就是散射前的梯度。[log-softmax 反向](../src/graph_grad.mbt)直接使用这个值。若没有其他读者，点运算还可按类别编号在寄存器中还原对应贡献，省掉稠密的散射结果。多目标、只覆盖部分行、带底张量的散射仍走通用路径。
- **写回。** 卷积、转置卷积和适合的带加法的矩阵乘法，可在[同一套写回代码](../src/metal_shader.mbt)中依次应用偏置、激活、残差和 Dropout。若结果仅供下一次混合精度乘法，最后一步就能直接写半精度。舍入位置不跨过激活或归约。
- **保留库调用。** 对 M、N 均不小于 32 的 FP32 矩阵，保留原有的 MPS 选择机会。一次 512×512×512 的本机探测中，强制用自定义乘法融合偏置和 ReLU 约需 702 µs，保留库调用并分开执行约需 337 µs。阈值是经验取舍，不能从派发数直接推断性能。短查询注意力使用独立的模式识别。

`metal(fuse=false)` 关闭跨算子合并，仍使用相同的分块、内存池和设备算子。`metal_summary` 在没有 GPU 的目标上也能报告逻辑步骤和申请空间。实际紧凑绑定会省略部分打包，应以 `MetalPlan::summary` 为准。

## 如何核对结果

2026-12-28 在 Apple M4、macOS 26.5.2、MoonBit 1.0.0 RC3 `59b6157b9` 上验证。使用仓库的 [Metal 构建步骤](backends.md#optional-metal-on-macos)。在仓库根目录执行以下命令。

```sh
moon test --target all --deny-warn
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  TENSAIL_TEST_BACKEND=Metal TENSAIL_METAL_MIN_DIM=1 \
  MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  moon test --target native --release --deny-warn
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon bench src/metal_ops_bench_test.mbt --target native --release
```

[联合测试](../src/optim/metal_index_test.mbt)把词项、图像、卷积、池化、Dropout 和整数标签放进同一个 FP16 训练步，按同一密钥和主机联合前后向对照每个参数。还分别覆盖了 [重复与空索引](../src/graph_index_test.mbt)、[稳定排序](../src/metal_order_test.mbt)、[卷积反向](../src/graph_conv_test.mbt)、[融合与多读者](../src/metal_epilogue_test.mbt)、[Philox 测试向量](../src/random_wbtest.mbt)、[异步重放](../src/random_test.mbt)及[训练回滚与恢复](../src/optim/metal_random_test.mbt)。随机字的已知答案来自 [Random123](https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors#L27-L29)。

### 两个独立 GPU 参考

另用本机 LibTorch 2.16.0 MPS（`PYTORCH_ENABLE_MPS_FALLBACK=0`）和 MLX 0.33.0 C++ GPU 做对照。每轮比较 39 个张量、65,431 个 FP32 元素。5 轮中 Tensail 的输出相同，MLX 的重复词项梯度有末位波动。下面按各组列出 5 轮中的**最大绝对误差**。第三方运行库和对照程序不随包发布。

| 计算 | 张量数 | 元素数 | PyTorch MPS | MLX GPU |
| --- | ---: | ---: | ---: | ---: |
| 查表、Dropout 与交叉熵 | 3 | 4291 | 9.31e-10 | 1.40e-9 |
| 填充及频次缩放 | 2 | 4290 | 7.45e-9 | 7.45e-9 |
| 最大与平均池化 | 4 | 1956 | 0 | 0 |
| 重复 gather 与 scatter_add | 5 | 481 | 0 | 0 |
| 分组与空洞卷积 | 5 | 1015 | 5.96e-8 | 1.19e-7 |
| 非整齐通道卷积 | 5 | 11463 | 2.38e-7 | 2.38e-7 |
| 转置卷积 | 5 | 1325 | 5.96e-8 | 8.94e-8 |
| 对齐分块卷积 | 5 | 29217 | 6.56e-7 | 4.77e-7 |
| 逐通道卷积 | 5 | 11393 | 8.94e-8 | 2.98e-7 |

复核时用逻辑行主序生成输入，位置从 0 开始，`D(i,s) = ((17*i + s) % 37 - 18) / 32`。

- 查表权重为 `[73,13]`，s=7。257 个 ID 依次取 `(97*i+7)%59`，类别为 `(13*i+floor(i/5))%13`。对照 Dropout 时统一使用 Tensail 对全 1 张量生成的缩放掩码，概率 0.25、种子 `0x99bbaacc12345678`、调用编号 `0x1fffffffe`。比较 logits、平均交叉熵和表梯度。各框架默认随机流不同，这项对照不检验随机算法。频次测试使用填充行 7 和 s=16 的上游梯度。MLX 用 `stop_gradient` 保持前向值，对可求导部分按主机统计的频次取倒数，填充行系数为 0。
- 池化对 `[2,3,7,13]`、s=2 的输入取 2×2 窗口，步幅 1、无补边，反向种子 s=14。MLX 取四个偏移切片并在新增维求最大值或均值。散射测试用 `[3,7,5]`、s=9 的底张量和 `[3,9,5]`、s=8 的增量，沿轴 1 按 `7*i%5` 取值和相加，对两个结果的平方和求导。
- 卷积按 NCHW 构造图像、核、偏置，s 分别为 3、14、20。MLX 转换为通道在末尾的布局。比较 SiLU 输出、与 s=29 的种子点乘后除以 32 的标量和三个输入梯度。五组依次为 `[2,4,7,9]×[6,2,2,3]`、`[2,17,8,11]×[35,17,3,3]`、`[2,3,4,5]×[3,7,3,3]`、`[4,16,8,16]×[32,16,3,3]`、`[3,16,13,9]×[16,1,3,3]`。前两组步幅 (2,1)、补边 (1,2)，膨胀分别为 (2,2) 和 (1,2)，首组分 2 组。转置步幅为 2，补边为 1，输出补边为 (1,0)。末两组步幅和补边均为 1，最后一组分 16 组。

### 融合前后

[基准](../src/metal_ops_bench_test.mbt)测量已编译、已预热的计划，输入常驻，计时包含每次等待和随机计划的密钥上传。表内时间单位为 µs，显示 5 次独立运行的轮均值中位数，括号中是最小和最大轮均值。中间写入为调度器按槽位计算的逻辑数据量，不代表实测显存带宽。`VJP` 包含标量损失、前向及指定输入的反向。

为检查先后顺序，另做 21 对交替计时，每对交换两种计划的先后顺序，开始前再预热两对。每次测量密集卷积运行 16 次，其他运行 48 次。最后两列为每对“分开耗时 ÷ 融合耗时”的中位数和融合更快的次数，独立于前两列的五轮测量。

| 项目 | 调度次数 | 中间写入 KiB | 分开执行 µs | 融合执行 µs | 配对比值 | 融合更快 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| embedding | 4 → 1 | 768 → 0 | 234 (215–585) | 183 (168–488) | 1.14× | 14/21 |
| embedding mean | 5 → 1 | 1024 → 0 | 235 (223–555) | 178 (172–504) | 1.16× | 21/21 |
| embedding VJP | 14 → 6 | 2048.1 → 512.1 | 375 (362–1060) | 359 (345–1210) | 1.04× | 14/21 |
| indexed loss VJP | 12 → 4 | 32772 → 8193 | 1280 (1230–1470) | 775 (747–1550) | 1.64× | 21/21 |
| conv small | 3 → 1 | 64 → 0 | 177 (166–322) | 174 (165–241) | 1.02× | 11/21 |
| conv small VJP | 13 → 7 | 192 → 64 | 238 (231–248) | 232 (225–236) | 1.03× | 13/21 |
| conv dense | 3 → 1 | 4096 → 0 | 910 (880–1580) | 791 (788–1650) | 1.14× | 18/21 |
| conv dense VJP | 15 → 9 | 13442 → 5250 | 2350 (2310–2470) | 2150 (2090–2170) | 1.08× | 21/21 |
| conv depthwise | 3 → 1 | 2048 → 0 | 257 (239–274) | 242 (229–266) | 1.01× | 11/21 |
| conv depthwise VJP | 15 → 9 | 6163 → 2067 | 418 (400–531) | 366 (362–1180) | 1.10× | 20/21 |
| dropout + normal | 4 → 1 | 12288 → 0 | 919 (770–2000) | 502 (476–1510) | 1.56× | 21/21 |
| FP16 projection | 9 → 5 | 4992 → 896 | 361 (354–726) | 328 (317–1080) | 1.07× | 18/21 |

- 查表使用 8192×64 的表、16×64 个含重复值的 ID，接偏置、ReLU 和 0.25 的 Dropout。`mean` 沿序列轴求平均，`VJP` 对全局均值求表梯度。采用分组写入后，反向无需让 8192 行逐行遍历 1024 个 ID。
- 整数标签交叉熵使用 256 行、8192 类，目标为 `(131*i + 17) % 8192`，对平均损失求 logits 梯度。两组都已省去单目标的行归约。融合减少了写入量，计划临时空间在两组中均为 8,389,632 字节。
- 三组卷积均为批量 8，核 3×3，补边 1，接偏置和 ReLU。小卷积使用 8×8、1 入 16 出，密集卷积使用 32×32、32 入 64 出，逐通道卷积使用 32×32、32 通道、32 组。`VJP` 计算输入、核和偏置三个梯度。密集卷积前后向的计划临时空间由 7,471,104 字节降到 3,276,800 字节。
- 随机项为 1024×1024 输入经 ReLU、0.2 的 Dropout，再加独立标准正态张量。FP16 投影为 512×128 输入，投影到 512 维后加偏置、ReLU 和 0.2 的 Dropout，再投回 128 维。
- 这些数据只比较 Tensail 的两种调度。小卷积和逐通道卷积前向各有 11 对更快，不能据此断言存在稳定的延迟收益。小张量提交开销、并发负载和设备频率会影响结果。端到端训练、检查点和独立测试集结果见[分类实验](metal-training.zh-CN.md#手写数字分类与中途恢复)。
