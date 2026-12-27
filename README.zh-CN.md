# Tensail

[![CI](https://github.com/moonbit-community/Tensail/actions/workflows/ci.yml/badge.svg)](https://github.com/moonbit-community/Tensail/actions/workflows/ci.yml) · [MIT](LICENSE) · [English](README.md)

Tensail 是一个面向 MoonBit 的稠密张量和训练框架，支持 F32/F64、多维视图、反向自动微分、神经网络、策略分布和可恢复的优化器。固定形状计划支持主机重放和 macOS 上的 Metal 编译。MoonBit 模块只依赖 core。

**[架构与源码调研](docs/architecture.zh-CN.md) · [性能与训练验证](docs/benchmarks.zh-CN.md) · [张量教程](src/README.mbt.md) · [后端配置](docs/backends.md)**

## 编译一段重复计算

```moonbit
///|
fn main {
  let g = @tensail.Graph()
  let x = g.input([2, 3])
  let bias = g.input([3])
  let p = g.compile([x.add(bias).scale(0.5).relu()])
  let a = @tensail.arange(6).reshape([2, 3])
  let b = @tensail.tensor([-1, 1, 2], [3])
  println(p.run([a, b])[0].at([1, 2])) // 3.5
  if @tensail.metal_metrics() is Some(_) {
    let program = p.metal()
    let result = program.run([a.to_metal(), b.to_metal()])
    println(result[0].download().at([1, 2])) // 3.5
  }
}
```

这段代码用默认别名 `@tensail`。反复执行时，把编译和不变输入的上传移到循环外。用 `Graph.gradients` 可以把反向和参数更新也编入计划。[可执行示例](src/README.mbt.md#fixed-shape-programs)演示异步取回结果和计划组合。

[GPU 后端、算子融合和内存复用调研](docs/gpu.zh-CN.md) · [M4 实测与复现方法](docs/gpu-benchmarks.zh-CN.md)

## 先跑一次完整训练

安装近期的 [MoonBit 工具链](https://www.moonbitlang.com/download/)，本地开发验证使用 1.0 RC3。默认目标为 Native。

```sh
git clone https://github.com/moonbit-community/Tensail.git
cd Tensail
moon test --target native
moon run src/examples/xor --target native --release
moon run src/examples/ppo --target native --release
```

[XOR](src/examples/xor/main.mbt) 用一个隐藏层学习异或。[CartPole PPO](src/examples/ppo) 用 MoonBit 完成环境步进、轨迹采集、优势估计、策略和价值网络训练。示例分别用三个种子初始化，每个种子采集 49,152 个环境步。训练时不需要 Python。

需要把策略交给其他框架测评时，可传入一个已存在的空目录，导出 SafeTensors 权重。已有的同名文件会被保留，写入会报错。

```sh
mkdir -p _build/actors
moon run src/examples/ppo --target native --release -- --export-dir "$PWD/_build/actors"
```

只评估已保存的策略时，用下面的命令直接运行 100 局，无需重新训练。

```sh
moon run src/examples/ppo --target native --release -- --eval "$PWD/_build/actors/actor-7.safetensors"
```

[评估说明](docs/benchmarks.zh-CN.md#cartpole-ppo)列出了模型结构、权重键名、种子和 Gymnasium 验证方法。

## 在项目中使用

模块名为 `ZSeanYves/tensail`。下例的 `0.1.0` 是本地模块版本。通过 [MoonBit 工作区](https://docs.moonbitlang.com/en/latest/toolchain/moon/workspace.html) 引用仓库源码，无需等待包发布。把克隆的 Tensail 和应用 demo 放在同一目录下。

```text
lab/
├── moon.work
├── Tensail/          # git clone
└── demo/
    ├── moon.mod
    ├── moon.pkg
    └── main.mbt
```

**`lab/moon.work`**

```text
members = ["./Tensail", "./demo"]
```

**`lab/demo/moon.mod`**

```text
name = "local/demo"
version = "0.1.0"

import {
  "ZSeanYves/tensail@0.1.0",
}
```

**`lab/demo/moon.pkg`**

```text
import {
  "ZSeanYves/tensail" @ts,
}

pkgtype(kind: "executable")
```

**`lab/demo/main.mbt`**

```moonbit
///|
fn main {
  let x = @ts.tensor([1, 2, 3, 4], [2, 2], requires_grad=true)
  let loss = x.matmul(x.t()).sum()
  println(loss.item()) // 52
  println(loss.backward().get(x).at([0, 1])) // 12
}
```

在 `lab/` 运行 `moon run demo --target native --release`，输出依次为 `52` 和 `12`。这里 `x` 同时参与乘法两侧，反向传播会累加两条路径上的贡献。

## 包与示例

| import | 可运行教程与公开接口 |
| --- | --- |
| `ZSeanYves/tensail` | [视图、广播、梯度、索引、einsum 和线性方程组](src/README.mbt.md) · [API](src/pkg.generated.mbti) |
| `ZSeanYves/tensail/nn` | [全连接、卷积、池化、嵌入、归一化、注意力与损失](src/nn/README.mbt.md) · [API](src/nn/pkg.generated.mbti) |
| `ZSeanYves/tensail/optim` | [SGD、Adam、AdamW、梯度裁剪与恢复](src/optim/README.mbt.md) · [API](src/optim/pkg.generated.mbti) |
| `ZSeanYves/tensail/distributions` | [带掩码的离散策略、连续动作和可重参数化采样](src/distributions/README.mbt.md) · [API](src/distributions/pkg.generated.mbti) |
| `ZSeanYves/tensail/safetensors` | [F32/F64 权重交换](src/safetensors/README.mbt.md) · [API](src/safetensors/pkg.generated.mbti) |

教程里的代码随测试一起执行。张量值不可变，每次 `backward` 都返回独立的梯度集合。优化器成功更新后参数指向新的叶子，下一次训练需要重新前向计算。保留旧的 Tensor 仍然可以读到原来的值。

## 性能和边界

- Native 在 macOS 上可以自动使用 Accelerate，在符合条件的 Linux 上可以使用 LP64 OpenBLAS。设置 `TENSAIL_BLAS=off` 可强制使用 MoonBit 内核。JS、Wasm、Wasm GC 使用可移植实现。
- [可选 Metal 插件](docs/backends.md)可以同步执行大型 F32 矩阵乘法，也可以编译数据常驻 GPU 的 F32 图。图覆盖部分张量 API，不能自动捕获任意 MoonBit 代码。
- 当前接口处于早期阶段。即时计算在运行时检查形状，每个计划的输入形状固定。使用 Int32 索引和一阶反向模式，尚无稀疏张量、混合精度训练、高阶梯度、CUDA 或分布式执行。

在一台 Apple M4 上，1024×4096 的五算子链常驻 Metal 需要 **0.608 ms**，计入全量往返后为 **1.57 ms**，主机分块计划为 **1.75 ms**。64×64 两层网络的 CPU 即时执行仅需 **15.6 µs**，常驻 Metal 为 **208 µs**。详见[五轮测量与波动范围](docs/gpu-benchmarks.zh-CN.md)，以及[早期即时执行和训练验证](docs/benchmarks.zh-CN.md)。

## 开发检查

```sh
moon fmt --check
moon info
moon check --target all --deny-warn
moon test --target all --deny-warn
moon test --target all --release --deny-warn
moon bench --target native --release --deny-warn --jobs 1
```

CI 覆盖 macOS、Linux 和 Windows 的 Native 目标，Linux 还运行 JS 与两种 WebAssembly 目标。[第三方对照](benchmarks/peers)使用独立工作区，单独解析依赖，不进入主包或常规测试。
