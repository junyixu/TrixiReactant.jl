# E30：每棵树加密程度不同、局部加密和 mortar（E29 的续）

状态（2026-11-30）：代码和正确性检查做完，TPU v5e 和 A40 的 benchmark 在跑。结果写到 `notes/2026-11-30-e30-nonuniform-refinement-mortars.md`，报告在 TrixiReactantSlides 的 `2026-12-unstructured/`。

## 问题

E29 只测了均匀加密的网格（每棵树一样细）。导师关心的"非结构网格有没有很强的限制"还剩两种情况：
网格不同地方加密程度不同（AMR、局部加密），以及随之出现的 mortar（大小单元之间的面）。

## 算例（flag 几何，线性对流，弱形式，Dirichlet，polydeg 3，Float32）

都是先加密到 L，再把一半的区域多加密一层，所以单元数相同：24 (4^L + 4^(L+1)) / 2。

| 算例 | 网格 | 怎么加密 | mortar 在哪 |
|---|---|---|---|
| `advmlflag_L` | 非结构（Abaqus，24 棵树） | 中心 x 最小的 12 棵树整棵多加密一层（ml = multi-level） | 只在两种层数的树之间 |
| `advmlbflag_L` | 结构（4×6 砖形树） | 同上（左边两列树） | 同上 |
| `advlrflag_L` | 非结构 | 每棵树参考正方形 x < 1/2 的一半多加密一层（lr = local refinement） | 每棵树内部都有 |
| `advlrbflag_L` | 结构 | 同上 | 同上 |

## 实现路径

- gather（E12 默认，E18/E25 起支持 mortar）：四种网格都能跑，是 AMR 的通用写法
- **多层树分块（新，`E12_OPTS=trees,dim`，网格有多个层数时自动启用）**：按层数把树分组，每组状态 (n, n, T_g, m_g, m_g)。
  树面三种情况：同层（E29 的整面 gather）、对面更粗（细面取粗面的 L2 投影）、对面更细（粗面取细面通量的反投影 × −2，
  Trixi 的 mortar 通量只在细的一侧算一次）。LGL 节点下 Fu = Fl 两个下标都反过来，所以反向的树面就是把整个投影后的面反过来，
  每个树面只要一个"同向/反向"标记
- 树内部局部加密（`lr`）不能用树分块，只用 gather。要更快需要"固定大小的单元块 + 块之间 mortar"的数据结构（没做）

## 步骤

1. CPU Float64 rhs! 对 Trixi（L = 2，所有算例和路径）
2. 完整模拟到 t = 0.2：TPU Float32 对 Trixi CPU Float64
3. TPU v5e：L = 5/6/7 的 rhs! 和 RK 步（gather 全部算例，树分块 ml 算例），同一台机器上重跑 E29 的均匀网格（L = 6/7/8）作对照；L = 7 的循环方式
4. A40（RunPod Secure）：同样的 benchmark
5. 笔记、报告

## 风险 / 发现

- CFL 1.4（无 mortar 的 flag elixir）在有 mortar 的网格上太接近稳定极限：Trixi 自己的 Float64 解在局部加密网格上 linf 比 CFL 0.7 大 14 倍，
  Float32 会把差别放大到和 Float64 差 100%。改用 Trixi 自己带 mortar 的 flag elixir 的 CFL 0.7
