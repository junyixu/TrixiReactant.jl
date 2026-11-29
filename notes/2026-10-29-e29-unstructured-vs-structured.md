# 2026-10-29 E29：同一几何上，非结构 vs 结构连接关系（array、树分块、fused Pallas）

导师的问题：数组路线离非结构网格有多远，限制是根本性的，还是只要换一种写法？
做法：同一几何、同样的单元数，只改变网格的连接关系，看每条实现路径慢多少、慢在哪里。计划见 `plan/e29-unstructured-vs-structured.md`。

- 脚本：`experiments/e12_p4est_array.jl`（新算例 `advflag_L`、`advbflag_L`；2D 树分块 `E12_OPTS=trees`；2D 对流 fused kernel），
  `experiments/e29_pallas_adv2d.py`（fused Pallas kernel），`experiments/e29_trixi_baseline.jl`（Trixi 原生 rhs!）
- 机器：Cloud TPU VM `v5litepod-1`（us-west4-a，按需；同一天 europe-west4-b 没有容量，第一台 Spot 刚 READY 就被抢占），
  镜像 `:tpu` 和 `:jax-tpu`；RunPod Secure **A40**（$0.59/h，镜像 `:latest`；RTX 4000 Ada 没货，EU-SE-1 的两台 A6000 拉镜像 40 分钟没起来，删了）
- 日志：`logs/2026-10-29-e29/`（`tpu/`、`gpu/summary.txt`、`chain*.sh`），Google Drive `GDrive:mpcdf-s3/trixi-reactant/2026-10-29-e29/`。
  **GPU 的原始日志丢了**（删 pod 前没核对拷贝），`gpu/summary.txt` 是运行时监控收到的结果行，数字完整

## 算例

- 几何和物理：Trixi 的 flag 算例（`elixir_advection_unstructured_flag.jl` 和 `elixir_advection_waving_flag.jl` 的 `f1`–`f4`、transfinite mapping 完全相同），
  线性对流 `(0.2, -0.7)`，`initial_condition_convergence_test`，Dirichlet，polydeg 3，`flux_lax_friedrichs`，弱形式，Float32
- **非结构** `advflag_L`：Abaqus 文件（24 棵树，非结构连接，界面里有节点顺序反向的），加密 L 次
- **结构** `advbflag_L`：同一个 mapping 的 `P4estMesh((4, 6))` 砖形网格，也是 24 棵树、加密 L 次，单元数相同（L = 8：1024 × 1536）。
  不用 `StructuredMesh`：项目范围是 `P4estMesh`，E12 和 Trixi 的 KA 路径都基于它
- 规模：L = 2（384 个单元，正确性），L = 6/7/8（9.8 万 / 39 万 / 157 万个单元，最大 2517 万节点）
- 两种网格单元形状不同：L = 2 时砖形 80 个边界面、非结构 64 个；到 t = 0.2 砖形 6 步、非结构 11 步（Trixi 自己也一样），
  所以**比较的是每步（每个 rhs!）的代价**，总模拟时间非结构这个网格多一倍是网格本身的性质

## 实现路径

| 路径 | 说明 |
|---|---|
| gather（E12 默认） | 每个单元面一次 gather 取邻居的面 |
| `faces`（E20） | 砖形网格，邻居全靠切片，只能用于结构网格 |
| `trees`（**E29 新的 2D 版本**） | 状态 (n, n, T, m, m)；树内的面用切片，树面（每个 n m 个节点）一次 gather 整个树面，反向的翻转；结构和非结构都能用 |
| `dim` | 体积分用逐元素的切片项；E29 起 `faces`/`trees` 在 `dim` + 弱形式时不再把单元维度压平（见下面的 profile） |
| fused Pallas（**E29 新的 kernel**） | 一个 kernel 算整个 rhs!（或一个 RK 阶段），状态 (n, n, T, mx, my)：砖形是一棵树，非结构是 24 棵树；树面外面的值由 XLA 先 gather 好（或 Dirichlet 值）传进去 |
| Trixi 原生 KA | GPU 上的基线 |

## 正确性

| 检查 | 结果 |
|---|---|
| rhs! 对 Trixi，Float64，L = 2（gather、`faces`、`trees`、`trees,dim`、`faces,dim`；两种网格） | 1.5e-13 – 2.3e-13 |
| rhs! 对 Trixi，Float32（同上，加 fused 的三种布局） | 8.4e-5 – 8.8e-5（Float32 地板） |
| fused kernel 对同样数学的 jnp（L = 8，两种布局） | 1.3e-7 – 2.1e-7（jnp 参考必须 `Precision.HIGHEST`，默认 bf16 时差 3.9e-3） |
| 完整模拟到 t = 0.2 对 Trixi CPU Float64（fused 砖形、fused 树分块两种网格、XLA 树分块） | 都 PASS，步数和 Trixi 相同 |

## 性能

### GPU（A40，Float32，rhs!）

| L | Trixi 原生 非结构 / 砖形 | E12 gather 非结构 / 砖形 | E12 `faces` 砖形 | E12 `trees` 非结构 / 砖形 |
|---|---|---|---|---|
| 6 | 0.96 / 0.76 ms | 0.46 / 0.48 ms | 0.58 ms | 0.69 / 0.52 ms |
| 7 | 2.14 / 2.45 ms | 1.57 / 1.50 ms | 2.03 ms | 2.09 / 2.44 ms |
| 8 | 7.84 / 7.90 ms | 5.93 / 6.09 ms | 7.94 ms | 7.40 / 7.30 ms |

GPU 上 gather 几乎不要钱：所有路径、两种网格差不多，E12 的 gather 版比 Trixi 原生还快一点。RK 步（一个程序内循环）L = 8：gather 36–38 ms，Trixi ≈ 5 × rhs! ≈ 39 ms。

**2026-10-31 补跑**（同型号 A40、同驱动 595.91.07，`logs/2026-10-29-e29/gpu2/`）：和 TPU 一样加了 `dim`（不压平），并重跑 Trixi 基线和 gather。
rhs! 单次在 1 ms 以下时两次运行之间差到 1.7 倍（例如 gather 砖形 L = 6：0.48 / 0.84 ms），RK 步可重复到 1%，比较以 RK 步为准。

| L | Trixi 原生 非结构 / 砖形 | gather 非结构 / 砖形 | `faces,dim` 砖形 | `trees,dim` 非结构 / 砖形 |
|---|---|---|---|---|
| 6 | 0.76 / 0.72 ms | 0.47 / 0.84 ms | 0.40 ms | 0.39 / 0.35 ms |
| 7 | 2.06 / 2.10 ms | 1.99 / 1.90 ms | 1.31 ms | 1.63 / 1.46 ms |
| 8 | 7.39 / 7.40 ms | 6.40 / 6.10 ms | 5.04 ms | 5.05 / 4.88 ms |

L = 8 的 RK 步（`loops` 任务，各循环方式里最快的；A40 上都约 1.0–1.3 × 5 rhs!）：

| 路径 | 非结构 | 砖形 |
|---|---|---|
| Trixi 原生（≈ 5 × rhs!） | ≈ 37 ms | ≈ 37 ms |
| gather | 33.2 ms（`hoststage`） | 36.9 ms（`trace`） |
| `faces,dim` | — | 31.2 ms（`hoststep`） |
| `trees,dim` | 28.1 ms（`hoststage`） | 30.5 ms（`hoststage`） |

GPU 上 `trees,dim` 和 `faces,dim` 一样快（L = 8 rhs! 5.05 vs 5.04 ms）：树分块布局本身在 GPU 上不要钱，TPU 上剩下的 1.7–1.9 倍是取树面的转置（约 200 GB/s）。
GPU 上整个循环一个程序（`trace`）反而最慢（1.5–1.7 × 5 rhs!）。和 TPU 比（同 L = 8、每步最快的）：TPU fused 非结构 9.3 ms / 砖形 7.1 ms，A40 最快的 XLA 路径 28–31 ms，快 3–4 倍；
TPU XLA `faces,dim` 27.2 ms ≈ A40 `faces,dim` 31.2 ms。

### TPU v5e（Float32）

rhs!：

| L | gather 非结构 / 砖形 | `faces` 砖形（压平 → `dim`） | `trees` 非结构（压平 → `dim`） | fused 砖形（一块） | fused 24 棵树 非结构 / 砖形 |
|---|---|---|---|---|---|
| 6 | 12.2 / 11.2 ms | 0.54 ms | 1.19 ms | 0.32 ms | 0.64 / 0.64 ms |
| 7 | 46.0 / 42.6 ms | 1.77 → **1.14** ms | 5.70 → **2.15** ms | 0.99 ms | 1.10 / 1.09 ms |
| 8 | HBM 不够 | 10.7 → **5.97** ms | 25.9 → **10.6** ms | 3.77 ms | 3.80 / 3.78 ms |

RK 步（几种循环方式里最快的：XLA 路径在 `hoststep`/`hoststage`/`trace` 里取最小，fused 是 `fusedrk` 整个循环一个程序）：

| L | gather 非结构 / 砖形 | `faces,dim` 砖形 | `trees,dim` 非结构 | fused 砖形（一块） | fused 24 棵树 非结构 / 砖形 |
|---|---|---|---|---|---|
| 6 | — | — | — | 0.35 ms | 1.49 / 1.48 ms |
| 7 | 90.0 / 73.4 ms | 6.16 ms | 10.3 ms | 1.69 ms | 2.87 / 2.87 ms |
| 8 | HBM 不够 | 27.2 ms | 46.7 ms | **7.11 ms**（约 640 GB/s） | **9.30 / 9.30 ms** |

fused kernel 单独（纯 JAX，L = 8）：砖形一块 rhs! 1.13–1.17 ms（约 645 GB/s）、RK 阶段 2.06 ms；24 棵树 1.20–1.29 ms、2.14–2.24 ms。
经 Reactant 的 rhs! 3.8 ms 里多出来的是每个编译好的程序入口/出口的布局拷贝（E26），整个时间循环一个程序时只拷一次。

## 结论

1. **连接关系本身不要钱**：同样的树分块布局下，砖形和非结构网格在 XLA（`trees`）和 fused kernel 上的时间完全相同（每一级都在 1% 以内）。
   树之间的 gather 只有 4T = 96 个下标，每个取一整个树面（E6：大块 gather 接近拷贝带宽）
2. **TPU 上慢的是"每个单元一次 gather"**：gather 路径 L = 7 比 `faces` 慢 25–40 倍，L = 8 时 XLA 的临时数组要 22.3 GB，超过 v5e 的 15.75 GB HBM。
   GPU（A40）上同一份 gather 代码不慢（比 Trixi 原生还快），所以这是 TPU 的 gather 按下标收费（E6）的问题，不是非结构网格的问题
3. **非结构网格的代价在于"分成树"**：fused 每步 24 棵树比一整块慢 4.2×（L = 6）、1.7×（L = 7）、1.31×（L = 8），树越大越小；
   XLA 路径 `trees,dim` 比 `faces,dim` 慢 1.7–1.9 倍
4. **fused Pallas 在非结构网格上也成立**：L = 8 非结构每步 9.3 ms，A40 上 Trixi ≈ 39 ms（4.2 倍）、E12 gather 38 ms；砖形 7.1 ms（5.5 倍）。
   每个 RK 阶段读写约 9 个状态大小的数组，640 GB/s 已接近 v5e 的 819 GB/s
5. 回答导师：**由均匀加密的树组成的非结构网格没有根本性的限制**（"粗的非结构 + 细的结构"），TPU 上的写法必须避免逐单元 gather。
   这次没有测的：每棵树加密程度不同（AMR、局部加密）和 mortar；这时树不再是一个规则块，要换成按块分的数据结构

## profile（L = 7，TPU）和改进

- `trees`（压平）rhs! 5.46 ms 里 transpose 2.70 ms + 其它拷贝/reshape 2.17 ms，只有 175–218 GB/s；计算（elementwise）只占 0.59 ms。
  `faces` 同样读写 1.45 GB 但拷贝有 900–1100 GB/s。原因：体积分前把 (n, n, T, m, m) 压平成 (n, n, E)，XLA 为此把每个数组换一遍布局
- 改成 `dim` 时不压平（体积分本来就是逐元素的切片项）：`trees` rhs! 5.70 → 2.15 ms（L = 7）、25.9 → 10.6 ms（L = 8），
  `faces` 也从 1.77 → 1.14 ms、10.7 → 5.97 ms；结果不变（Float64 对 Trixi 1.5e-13 / 2.3e-13）
- 改完后 `trees` 的 rhs! 2.08 ms 里 transpose 1.34 ms（72%，约 200 GB/s），来自取树面的 `permutedims`（`tree_face2d`/`from_tree_face2d`）。下一步：树面直接用不需要转置的形状

## 循环方式（XLA 路径，L = 7）

和 E14（3D flux differencing：每个阶段一个程序最好）不一样：这里的弱形式对流

- gather：整步一个程序（`hoststep`）最快，0.39 × 5 rhs!（XLA 在一个程序里共享了阶段之间的工作）
- `faces`（压平时）：`trace` 是 11 × 5 rhs!（`@trace` 循环用默认布局）；改成 `dim` 不压平后 `trace` 只有 1.25 × 5 rhs!，L = 8 时最快
- L = 8 时 `hostrhs`（每个 rhs! 一个程序、更新在外面）HBM 不够

## 踩到的坑

- Pallas TPU lowering：`jnp.abs` 和 index map 里的 `//`（floor division）都经过 `sign`，lowering 时要查 TPU 代号，
  在没有 TPU 的进程里（`JAX_PLATFORMS=cpu`）报 "Unsupported TPU device kind: cpu"：用 `jnp.maximum(a, -a)` 和 `jax.lax.div`
- `Reactant.Ops.hlo_call` 只接受 traced 数组：传之前对每个参数 `Reactant.TracedUtils.materialize_traced_array`（reshape/切片出来的可能是惰性包装）
- E12 的 bench 报错只打印第一行，XLA 编译错误的第一行是整个 MLIR module：现在打印说明原因的那一行（RESOURCE_EXHAUSTED 等）
- TPU VM 上 `docker kill $(docker ps -q)` 会连 Google 自己的 agent 容器一起杀掉（它们会自动重启）：只杀自己的镜像（`--filter ancestor=...`）
