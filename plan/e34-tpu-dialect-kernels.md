# E34：从 Julia 生成 Mosaic（tpu 方言）kernel，不经过 Pallas

状态（2026-12-16）：第 0–3 步做完，全部通过（`notes/2026-12-16-e34-tpu-dialect.md`）；K3 先等 Reactant 开发者的意见。

## 问题

Reactant 带有 Mosaic 的 `tpu` 方言（`Reactant.MLIR.Dialects.tpu`），原则上不经过 Pallas 也能写 TPU kernel，但还没接到 Reactant 的 Julia 前端和 raising 上。要回答的：

1. 从 Julia 生成的 Mosaic kernel 能不能经过 Reactant 在 TPU 上跑对？要走通的路：Julia 生成 tpu 方言的模块 → 包成 `tpu_custom_call` → libtpu 编译
2. 速度和 Pallas 一样吗？预期一样，因为最后是同一个 Mosaic 编译器
3. kernel 能不能直接调 Trixi 的 Julia 两点通量？这是真正的目标，先等 Reactant 开发者的意见再做

不在这里回答：Enzyme 能不能对这种 kernel 求导（问 Reactant 开发者；XLA 写法的求导是 E33）。

## 已知（2026-12-16 查的 Reactant main `44102e621`）

- `Reactant.MLIR.Dialects.tpu`（`src/mlir/Dialects/TPU.jl`）是从 Mosaic 的 `tpu.td` 生成的 op 构造函数。main 上 `tpu.td` 改从 XLA 取（`@xla//xla/mosaic`），10 月是 `@jax//jaxlib/mosaic`
- 除了生成的绑定和文档页，`src`、`ext`、`test` 里没有地方用到 tpu 方言或 `tpu_custom_call`
- 没有 `vector` 和 `math` 方言的 Julia 绑定（Pallas 产出的 Mosaic kernel 大部分是 `vector`、`arith`、`memref` 的 op）；`arith`、`memref`、`func` 有
- C++ API 搬到了 Enzyme-JAX（`@enzyme_ad//src/enzyme_ad/jax/ReactantExtra:API.cpp`）。tpu、vector 方言有没有注册进 Reactant 的 MLIR context 没查：10 月的版本里 tpu 方言的 C API 被注释掉了（jax#33344）。第 1 步实测
- 现在的路线（E19/E23/E26）：JAX lower 出带 `stablehlo.custom_call @tpu_custom_call` 的 StableHLO 文本，用 `Reactant.Ops.hlo_call` 嵌进去；jax 0.11.0 序列化的 kernel，Reactant 的 libtpu 能读

## 步骤（每一步不通就停，把卡点记下来问 Reactant 开发者）

0. **看 Pallas 产出了什么**（TPU VM 的 `/opt/jax-env`，不占 TPU）：取 E19 的逐元素 kernel 和 E23 的 FD `slab` kernel，拿到 Mosaic 模块的文本（`pallas_call(..., debug=True)` 或 JAX 的内部函数），以及 lower 出的 `tpu_custom_call` 的 `backend_config`。读 `jax/_src/tpu_custom_call.py`，弄清：
   - body 是 MLIR bytecode 还是文本，序列化前有没有跑 Mosaic 自己的版本转换 pass
   - grid 和 BlockSpec 用哪些属性表示（函数上的属性和 index map 函数）
1. **Reactant 能不能读写这种模块**（最新的 Reactant，装在单独的环境里，CPU 后端）：用 Reactant 的 MLIR 解析第 0 步的 Mosaic 文本，再序列化成第 0 步的格式，和 JAX 产出的 body 比较。如果因为方言没注册而解析不了，就停下，带着报错问 Reactant 开发者
2. **K1：逐元素 kernel 从 Julia 生成**：在 Julia 里拼出 Mosaic 模块（先用文本模板；能用 `Dialects.tpu`/`arith`/`memref` 构造函数的地方就用），自己写 `backend_config`，生成 StableHLO 文本走 `hlo_call`（或者在 trace 里直接建 `stablehlo.custom_call`）。在 TPU 上和 Pallas 的结果逐位比较
3. **K2：FD 体积分**（E23 的 `slab`，26 万单元）：同样从 Julia 生成，和 Pallas 比结果（应该逐位相同）、比时间（预期和 Pallas 一样，约 2.45 ms）。顺带试 `stablehlo.custom_call` 的 `operand_layouts`/`result_layouts` 能不能去掉入口和出口的拷贝（#3925 第 3 问）
4. **K3（等 Reactant 开发者的意见再定）**：一个最小的 Julia 前端。kernel 体里直接调 Trixi 的 `flux_kennedy_gruber` 等逐点函数，参数换成包着 MLIR 值的类型，用运算符重载生成 `arith` op，就像 Reactant 用 `TracedRNumber` 追踪那样。KG 通量只用四则运算；熵守恒通量要 `log`，而 Reactant 没有 `math` 方言的绑定。Reactant 开发者如果已有打算（前端还是 raising），按他们的来，不要和他们的工作撞车

## 在哪跑、花多少

- GCE TPU 实例 v5e（`ct5lp-hightpu-1t`，us-west4-a 优先，从机器镜像开），按需约 $1.20/h。第 0、1 步只用 CPU，在同一台 VM 上做
- 时间盒：第 0–3 步约 4 小时（约 $5）。做不完就停，写下卡点
- 最新 Reactant 装在单独的环境（像 E32 装 0.2.313 那样），不动 `/opt/trixi-env`

## 产出

- `experiments/e34_tpu_dialect/`（Julia 脚本 + 对照用的 Pallas 脚本），`notes/2026-12-xx-e34-tpu-dialect.md`
- 给 Reactant 开发者的报告：做到了哪一步、卡在哪、具体问题

## 风险

- tpu 或 vector 方言没注册进 Reactant 的 MLIR context：解析和校验都不行（第 1 步就能看出来）
- Mosaic 序列化的版本：我们生成的 body 要和 Reactant 带的 libtpu 对得上
- grid、BlockSpec 的属性没有文档，只能照抄 Pallas 的输出
- K1/K2 只证明管道能通、速度和 Pallas 一样；用 Julia 写 kernel 的好处（直接用 Trixi 的通量）要到 K3 才有
