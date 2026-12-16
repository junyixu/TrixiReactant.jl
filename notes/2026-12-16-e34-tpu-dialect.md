# 2026-12-16 E34：在 Julia 里生成 Mosaic kernel，经 Reactant 在 TPU 上跑（不用 Python）

Reactant 带有 Mosaic 的 `tpu` 方言（`Reactant.MLIR.Dialects.tpu`），原则上不经过 Pallas 也能写 TPU kernel，但 Reactant 的 Julia 前端和 raising 都还不产生它。
这里试的是：不经过 Pallas 和 JAX，在 Julia 里生成 Mosaic kernel，经 Reactant 在 TPU v5e 上跑。计划见 `plan/e34-tpu-dialect-kernels.md`。

- 脚本：`experiments/e34_tpu_dialect/`（`pallas_dump.py`、`step1_reactant_mlir.jl`、`compare_bodies.py`、`step2_k1.jl`、`mosaic_builder.jl`、`step3_k2.jl`）
- 机器：GCE TPU v5e `ct5lp-hightpu-1t`，us-central1-a（us-west4-a 没货），机器镜像 `tpu-ubuntu-base`，开了约 30 分钟
- 版本：Reactant 0.2.315（单独的环境，没动 `/opt/trixi-env`），jax 0.11.0（对照）
- 日志：`logs/2026-12-16-e34-tpu-dialect/`，Google Drive `GDrive:mpcdf-s3/trixi-reactant/2026-12-16-e34-tpu-dialect/`

## Pallas 交给 libtpu 的是什么（第 0 步）

- 一个 `stablehlo.custom_call @tpu_custom_call`。属性：`api_version = 1`、`kernel_name`、`operand_layouts`/`result_layouts`（行主序），
  以及 `backend_config` = JSON `{"custom_call_config": {"body": <base64>, "serialization_format": 1, "needs_layout_passes": true}}`
- body：Mosaic 模块先跑 `mosaic-serde{serialize=true target-version=N}`，再写成 MLIR bytecode（`desired_version=0`，见 `jax/_src/tpu_custom_call.py`）。
  lower 时没有 TPU 后端（`JAX_PLATFORMS=cpu`），N = 13
- serde 之后的模块：每个 op 改名为 `stable_mosaic.<方言>.<op>`，写成通用格式，模块属性是 `stable_mosaic.version = 13`。
  属性里仍有方言的东西：`#tpu.memory_space<vmem>`、`#tpu.core_type<tc>`、`#arith.fastmath<none>`
- grid 和 BlockSpec 是 kernel 函数的属性：`iteration_bounds`、`window_params`（每个操作数的 `window_bounds` 和 index map 函数 `transform_k`）、
  `dimension_semantics`、`scalar_prefetch`、`scratch_operands`、`tpu.core_type`
- E23 的 FD `slab` kernel 有约 4600 个 op，用到的方言：arith、vector（load、broadcast、extract_strided_slice、shape_cast）、
  memref（SMEM 里的标量 load）、tpu（vector_store）、func

## Reactant 0.2.315 的 MLIR（第 1 步）

- tpu、vector、arith、memref、func、math、scf 方言都已注册（10 月的版本里 tpu 方言的 C API 是注释掉的），Mosaic 的 `mosaic-serde` pass 也能在 Reactant 里跑
- serde 格式：Reactant 能解析，也能写 bytecode。JAX 读回 Reactant 写的 bytecode，三个 kernel 的文本都和 JAX 自己的 body 完全一样，Mosaic 的 serde 也能把它反序列化
- jax 0.11.0 打印的普通格式在 Reactant 里解析失败，报 `tpu.vector_store` "properties dictionary is missing required attribute: strides"：两边的 Mosaic 方言版本不同。
  带版本号的 serde 格式没有这个问题

## K1：逐元素 kernel（第 2 步）

- `o = a x + b`，数组 (4096, 128)，每块 512 行（grid 8 步）。在 Julia 里直接写出 serde 格式（常数用十六进制位模式，保证精确），
  Reactant 写 bytecode，拼 `backend_config`，用 `Ops.hlo_call` 调用
- TPU 上结果和 `a .* x .+ b` 差 0；a = 2、b = 1 时和 JAX 的 Pallas kernel 逐位相同

## K2：FD 体积分（第 3 步）

- `mosaic_builder.jl` 是一个最小的前端：Julia 类型 `MV` 包着一个 SSA 名字，`+ - * /` 生成 arith op；加载、节点切片、SMEM 标量、存储各有一个函数。
  `prim`、`kg` 是普通的 Julia 函数（和 E23 的 Python 版同样的表达式）：用 `MV` 调用就生成 kernel，用数调用就算出 Float64 参考
- 生成的 kernel 和 E23 的 `kernel_slab` 运算相同、顺序相同。op 数除了下面两处，其余完全一样：
  - 常数 26 对 1404：我们把重复的常数合并了
  - load/shape_cast 各少 65 个：Pallas 每次写输出（5 次清零、60 次累加）前都先读一次输出，读出的值没有用到（`ref[...] = x` 按 swap 实现，会返回旧值）
- TPU v5e，26 万单元（1677 万节点），B = 512，Float32：

| | Julia 生成 | Pallas（JAX lower） |
|---|---|---|
| 结果 | 和 Pallas 逐位相同 | |
| 对 Float64 参考（5 个单元） | 1.8–2.3e-7 | 1.8–2.3e-7 |
| 经 Reactant，自然布局 (c, n, n, n, E)，每次调用 | 6.94 ms | 6.91 ms |
| 经 Reactant，单元维在前 (E, n, n, n, c)，程序里转置 | 3.08 ms | 3.04 ms |
| JAX 直接跑 | | 2.44 ms（522 GB/s） |

- 编译时间：先编译的（Julia 生成的）21.3 s，后编译的（Pallas）1.2 s。没有调换顺序验证，估计主要是这个进程第一次编译的开销

## 结论

- 不用 Python 和 JAX，也能在 Reactant 程序里跑 Mosaic kernel：Julia 生成 serde 格式的模块，Reactant 写 bytecode，再打包成 `tpu_custom_call`
- 速度和 Pallas 一样，结果逐位相同（最后都由 libtpu 里的同一个 Mosaic 编译器编译）
- kernel 里的物理可以是普通 Julia 函数：同一份 `prim`/`kg` 既生成 kernel，又算 Float64 参考。下一步（K3）是直接调 Trixi 的 `flux_kennedy_gruber`
  （要支持 `SVector`、`@muladd` 和 Trixi 的方程类型），先等 Reactant 开发者的意见
- 生成方式是拼 serde 格式的字符串，没有用 Reactant 的 `Dialects.tpu` 构造函数。用构造函数要先建普通格式的模块再跑 `mosaic-serde`：Reactant 里这个 pass 能跑，但这条路没试
- 关于 #3925 第 3 问：数组按单元维在前存（Julia 列主序的 (E, n, n, n, c) 就是 kernel 要的行主序 (c, n, n, n, E)），在程序里 `permutedims` 后再交给 kernel，
  入口和出口的拷贝基本没了（6.9 → 3.0 ms）。离 JAX 直接跑还差 0.6 ms，原因没查（派发开销还是剩下的拷贝，要看 profile）。
  E26 记的"换网格的形状避不开"要在 E26 上重新试

## 没做

- K3（Trixi 的通量）、profile（那 0.6 ms）、把 E26 的融合 RK kernel 换成 Julia 生成的
- Enzyme 能不能对这种 custom call 求导（问 Reactant 开发者）
- 生成器只覆盖了这两个 kernel 用到的 op；serde 格式（版本 13）是照着 JAX 的输出写的
