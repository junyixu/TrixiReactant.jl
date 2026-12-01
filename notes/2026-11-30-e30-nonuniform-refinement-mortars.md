# 2026-11-30 E30：每棵树加密程度不同、局部加密和 mortar（E29 的续）

导师的问题：数组路线离非结构网格有多远？E29 只测了均匀加密，这次补上网格不同地方加密程度不同、因而有 mortar 的情况。
计划见 `plan/e30-nonuniform-refinement-mortars.md`。

- 脚本：`experiments/e12_p4est_array.jl`（新算例 `advmlflag_L`、`advmlbflag_L`、`advlrflag_L`、`advlrbflag_L`；`E12_OPTS=trees` 在 2D 网格有多个层数时自动用新的多层树分块）
- 机器：GCE TPU v5e（`ct5lp-hightpu-1t`，europe-west4-b，按需，机器镜像 `tpu-ubuntu-base`，Julia 直接在主机上跑，`~/env-poly`）；
  RunPod Secure **A40**（$0.59/h，镜像 `:latest`，驱动 595.112.07，同样建了 polyester 环境）。第一次用 `runpodctl` 3.1.1 + 直连 SSH（`runpodctl pod get` 的 `ssh.ip/port`），不用代理
- 日志：`logs/2026-11-30-e30/{tpu,gpu}/`

## 算例

flag 几何（E29 同一个 mapping）、线性对流 `(0.2, -0.7)`、`initial_condition_convergence_test`、Dirichlet、polydeg 3、`flux_lax_friedrichs`、弱形式、Float32。
先加密到 L，再把一半区域多加密一层，所以四种网格单元数相同：24 (4^L + 4^(L+1)) / 2（L = 7：98.3 万单元、1573 万节点）。

| 算例 | 网格 | 加密方式 | L = 2 时的 mortar |
|---|---|---|---|
| `advmlflag_L` | 非结构（Abaqus，24 棵树） | 中心 x 最小的 12 棵树整棵多一层（**每棵树一个层数**） | 16 个，只在两种层数的树之间（4 行树面，都是反向的） |
| `advmlbflag_L` | 结构（4×6 砖形树） | 同上（左边两列） | 24 个（6 行树面） |
| `advlrflag_L` | 非结构 | 每棵树参考正方形 x < 1/2 的一半多一层（**树内局部加密**） | 164 个，每棵树里都有 |
| `advlrbflag_L` | 结构 | 同上 | 168 个 |

建网格：`P4estMesh` 加密到 L 后用 p4est 的 refine 回调（`refine_sel_p4est`，非递归）再加密一层；两层只差 1，本来就满足 2:1。

## 新写法：多层树分块（`E12_OPTS=trees,dim`）

- 树按层数分组，每组状态 (n, n, T_g, m_g, m_g)，所有组的变量放在一个 tuple 里（组优先），时间推进的代码不用改
- 树内部和 E29 一样（切片）。树面有四种：边界（Dirichlet）、同层（整面 gather，E29）、
  **对面更粗**：细面是一排小 mortar 面，邻居值是粗面的 L2 投影（Trixi 的 `prolong2mortars!`），和同层邻居放在同一个 gather 里（池子里多放一份粗一层那组的投影面）、
  **对面更细**：粗面是一排大 mortar 面，通量 = −2 ×（细的一侧通量的反投影）。mortar 通量只在细的一侧算一次，粗的一侧 gather 过来
- LGL 节点下 Fu、Ru 就是 Fl、Rl 两个下标都反过来，所以反向的树面只要把整个投影后的面反过来：每个树面一个"同向/反向"标记，和 E29 一样
- 每组之间的 gather 下标数 = 4 × 树数（这里 4 × 12），每个下标取一整个树面（L = 7 时 512 或 1024 个节点）
- 树内局部加密（`lr`）的树不是规则块，不能用；只能用 gather

## 正确性

| 检查 | 结果 |
|---|---|
| rhs! 对 Trixi，Float64 CPU，L = 2，gather（四种网格） | 2.7e-13 – 4.1e-13 |
| 同上，多层树分块（`trees`、`trees,dim`，两种 ml 网格） | 2.7e-13 – 3.0e-13 |
| rhs! Float32 CPU | 1.4e-4 – 1.7e-4（相对 max\|du\|；gather 和树分块一样，Float32 地板） |
| 完整模拟到 t = 0.2，Float64 CPU（CFL 1.4） | 对 Trixi 5.7e-13 – 1.5e-11 |
| 完整模拟，Float32，CFL 0.7：TPU（gather 四种 + 树分块两种）、A40（同）、CPU | 全部 PASS（l2 相对差 1.5e-6 – 4.8e-5，步数和 Trixi 相同） |
| TPU 树分块 L = 4，整个时间循环一个程序（`trace`），163 / 92 步 | PASS |

**CFL**：无 mortar 的 flag elixir 用 CFL 1.4。在这些有 mortar 的网格上它太接近稳定极限：Trixi 自己 Float64 的解在 `advlrflag_2` 上 linf 8.4e-2（CFL 0.7 时 6.2e-3），
Float32 的完整模拟在 4 个算例里有 3 个和 Trixi Float64 差到 l2 1e-2、linf 50–110%（gather 和树分块都一样，所以不是写法的问题；Float64 时只差 1e-12）。
改用 Trixi 自己带 mortar 的 flag elixir（`elixir_advection_amr_unstructured_flag.jl`）的 CFL 0.7 后全部通过。性能测试用固定 dt，不受影响。

## 性能

### TPU v5e（Float32）

rhs!（ms）：

| L（单元数） | gather ml 非结构 / 砖形 | gather lr 非结构 / 砖形 | 多层树分块 ml 非结构 / 砖形 |
|---|---|---|---|
| 5（6.1 万） | 6.96 / 6.97 | 7.10 / 7.03 | 0.586 / 0.624 |
| 6（24.6 万） | 14.4 / 14.1 | 14.5 / 14.3 | 0.960 / 0.992 |
| 7（98.3 万） | 78.7 / 72.5 | 79.0 / 72.7 | **2.92 / 2.97** |

RK 步（几种循环方式里最快的）：

| | 非结构 | 砖形 | 每节点每步 |
|---|---|---|---|
| gather ml，L = 6（`hoststep`） | 72.4 ms | — | 18.4 ns |
| gather lr，L = 6（`hoststep`） | 72.5 ms | — | 18.4 ns |
| gather，L = 7（`trace`，没测 host 循环） | 436 ms | 405 ms | 26–28 ns |
| 多层树分块 ml，L = 7（`hoststage`） | **17.0 ms** | **17.1 ms** | 1.08 ns |
| 参考：E29 均匀树分块 L = 8，157 万单元（`hoststage`，E29） | 46.7 ms | — | 1.86 ns |
| 参考：E29 fused Pallas 24 棵树 L = 8 | 9.30 ms | 9.30 ms | 0.37 ns |

同一次会话里重跑 E29 的均匀网格（`trees,dim`，rhs! / `trace` 步）：L = 7 2.14 / 14.4 ms，L = 8 10.6 / 64.8 ms（和 E29 的 rhs! 10.6 ms 一样）。

### A40（Float32）

rhs!（ms；GPU 上 1 ms 以下的单次 rhs! 两次运行能差 1.7 倍，见 E29，比较以 RK 步为准）：

| L | gather ml 非结构 / 砖形 | gather lr 非结构 / 砖形 | 多层树分块 ml 非结构 / 砖形 |
|---|---|---|---|
| 5 | 0.43 / 0.42 | 0.31 / 0.87 | 0.25 / 0.27 |
| 6 | 1.57 / 1.50 | 1.57 / 2.01 | 0.58 / 0.60 |
| 7 | 3.97 / 6.03 | 4.38 / 6.30 | 2.35 / 2.03 |

RK 步，L = 7：

| | 非结构 | 砖形 |
|---|---|---|
| gather ml（`hoststep`） | 19.6 ms | — |
| gather lr（`hoststep`） | 19.8 ms | — |
| 多层树分块 ml（`hoststep`） | **12.9 ms** | 14.0 ms |
| 参考：均匀树分块 L = 8（本次 `trace`；E29 `hoststage` 28.1 / 30.5） | 40.2 ms | 39.7 ms |

## 结论

1. **mortar 本身不要钱**：多层树分块在两种层数的树之间有 mortar，每节点每步 1.08 ns，比 E29 的均匀树分块（1.86 ns）还少（见第 5 条）。
   结构和非结构网格还是一样快（TPU 17.0 vs 17.1 ms，A40 12.9 vs 14.0 ms），E29 的结论在有 mortar 时也成立
2. **"每棵树一个层数"在 TPU 上和均匀网格一样能用数组写**：rhs! 比 gather 快 24–27 倍（L = 7：2.9 vs 73–79 ms），RK 步每节点 1.08 ns 对 gather 的 18–28 ns。
   A40 上只快 1.5 倍（12.9 vs 19.6 ms），GPU 上 gather 本来就便宜（E6、E29）
3. **树内局部加密（真正的 AMR）在 TPU 上还是慢**：只能用 gather，和"每棵树一个层数"的 gather 一样慢（L = 6 都是 72.5 ms/步），rhs! 比多层树分块慢 24–27 倍（L = 7：73–79 vs 2.9 ms）。
   要快就要换数据结构：固定大小的单元块（比如 16 × 16）当作"小树"，块内切片、块之间按块面 gather + mortar。
   E30 的多层分组和树面 mortar 就是这个结构需要的全部操作，块数多了以后 gather 的下标数是 4 × 块数（E6：每个下标取 ≥ 1 KiB 时接近拷贝带宽，16 × 16 块的块面 64 个节点只有 256 B，要测）
4. **TPU vs A40**：XLA 写法下 A40 比 v5e 快（多层树分块 12.9 vs 17.0 ms）、每小时也便宜（$0.59 vs $1.20），每步成本 A40 低 2.7 倍。
   TPU 要靠 fused Pallas（E29：均匀网格 9.3 ms，非结构 24 棵树）；mortar 还没放进 Pallas kernel
5. 没解释的：同样的树分块，多层网格每节点比均匀网格快（TPU rhs! 0.19 vs 0.34–0.42 ns/节点，A40 0.15 vs 0.19–0.20）。
   区别只有每组 12 棵树（均匀网格 24 棵）和树的大小；要 profile。所以第 1 条"mortar 不要钱"的比较保守地说是"mortar 的开销小到看不出来"
6. CFL：有 mortar 的网格要用 Trixi 自己 mortar elixir 的 CFL（0.7）；1.4 下 Trixi 自己也不稳定，Float32 会把差别放大
