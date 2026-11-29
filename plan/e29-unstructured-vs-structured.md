# E29：同一几何上，结构 vs 非结构连接关系

状态（2026-10-30）：步骤 1–4 都做完了，结果见 `notes/2026-10-29-e29-unstructured-vs-structured.md`。没做：报告页（步骤 5 的后半）、取树面不转置的写法、每棵树加密程度不同的网格。

## 问题

导师的问题：数组路线（和 fused Pallas）离非结构网格有多远？限制是根本性的，还是只要换一种写法？
做法：同一几何、同样的单元数，只改变网格的连接关系，看每条实现路径慢多少、慢在哪里。先做这个最小的例子，再推广到更复杂的几何。

## 算例

- 几何和物理：Trixi 的 flag 算例（`elixir_advection_unstructured_flag.jl` 和 `structured_2d_dgsem/elixir_advection_waving_flag.jl` 的 `f1`–`f4` 和 `transfinite_mapping` 完全相同）。线性对流 `(0.2, -0.7)`，`initial_condition_convergence_test`，Dirichlet 边界，polydeg 3，`flux_lax_friedrichs`，弱形式（线性对流没有 flux differencing 的意义）。
- **非结构** `advflag_L`：Abaqus 文件 `square_unstructured_2.inp`（24 棵树，非结构连接），加密 L 次，24·4^L 个单元。
- **结构** `advbflag_L`：同一个 mapping 的 `P4estMesh((4, 6))` 砖形网格，也是 24 棵树、加密 L 次，单元数完全相同。
  不用 `StructuredMesh`：项目范围是 `P4estMesh`，E12 原型和 Trixi 的 KA 路径都基于它。两种网格只有连接关系不同。
- 规模：L = 2（384 个单元，正确性检查）；L = 6、7、8（9.8 万、39 万、157 万个单元，最大的是 2517 万节点，和 E25 同规模）。L = 8 的砖形网格是 1024 × 1536 个单元，最后一个维度是 128 的倍数。

## 变体

| | 结构（`advbflag_L`） | 非结构（`advflag_L`） |
|---|---|---|
| Trixi 原生 KA（GPU） | ✓ | ✓ |
| E12 逐单元 gather（每个单元面一次 gather） | ✓（对照） | ✓ |
| E12 切片（`faces`） | ✓ | —（不是砖形） |
| E12 树分块（`trees`，树内切片、树之间 gather 整个树面） | ✓ | ✓（**需要写 2D 版本**，现在只有 3D） |
| fused Pallas（TPU） | 砖形网格一个 kernel（**需要重写**：E28 是周期 Euler） | 每棵树一个砖形块，树面的邻居值由 XLA 先 gather（**需要新写**） |

关键点：flag 文件是 24 棵树、每棵树内部是均匀加密的。非结构的只有 24 棵树之间的连接，树内部和砖形网格一样。
所以"非结构"的真正代价只在树面上，单元越多，树面占比越小（L = 8 时每棵树 256 × 256 个单元，树面只占 1/64 的单元面）。
树分块和按树分块的 fused Pallas 就是要验证这一点：如果成立，结论是非结构网格的限制可以靠"粗的非结构 + 细的结构"绕开。
逐单元 gather 按 E6 的估计在 TPU 上很贵（每个下标约 8 ns，按下标收费），这是现在 E25 路径慢的原因。

## 指标

- rhs! 时间和 ns/节点（Float32，TPU 和 GPU），编译时间。
- RK 步（一个程序内循环）。Pallas 变体按 E26 的方式整个时间循环一个程序。
- 正确性：Float64 CPU 上 rhs! 对 Trixi ≤ 1e-12（结构、非结构都要）。完整模拟到 t = 0.2 和 Trixi 的 l2/linf 比较。
- 树面 gather 的耗时单独测（`E12_ABLATE=nogather` 的思路）。

## 机器

- TPU：v5e（`ghcr.io/junyixu/trixidocker:jax-tpu`，Pallas 要用 jax 镜像）。按需，用完立刻删。
- GPU：RunPod Secure 便宜卡（RTX A6000 $0.59/h，或者 RTX 4000 Ada $0.28/h 有货时），镜像 `:latest`。GPU 上不跑 Pallas。
- 结果：`logs/2026-10-29-e29/`，上传 Google Drive（`tools/s3_upload.sh`）。

## 步骤

1. **已有代码能跑的部分**（不需要新 kernel）：CPU Float64 正确性（L = 2）；TPU 和 GPU 上 L = 6/7/8 的逐单元 gather（结构、非结构）、切片（结构）；GPU 上 Trixi 原生（`e29_trixi_baseline.jl`）。
2. **2D 树分块**：把 E12 的 `trees` 推广到 2D，对结构和非结构都跑。
3. **结构 fused Pallas**：2D 线性对流、弯曲（Ja、J⁻¹ 从 Trixi 的 cache 来）、Dirichlet 边界的 kernel。以 E28 的分块方式为基础，边界用补齐的边界层代替周期绕回。
4. **非结构 fused Pallas**：每棵树（256 × 256 个单元）当作一个砖形块跑步骤 3 的 kernel，树面的邻居层由 XLA 按树面 gather（每个下标取一整个树面，约 1000 个节点，按 E6 接近拷贝带宽）。
5. 写 `notes/2026-10-29-e29-unstructured-vs-structured.md`，报告里加一页。

## 风险

- 2D 树分块：E12 的 3D 版在小树时比 gather 还慢（树面的重排）。这里树很大（L = 8 时 256²），预计划算，但要先在 L = 6 上确认。
- 非结构文件的 24 棵树之间有朝向翻转（E25：736 个界面里 32 个节点顺序反向），树面 gather 要带朝向。
- 步骤 4 的 kernel 是每棵树一个 grid 块序列，24 棵树的大小相同，但 1536 不能被 256 整除这类分块细节要在写的时候定。
