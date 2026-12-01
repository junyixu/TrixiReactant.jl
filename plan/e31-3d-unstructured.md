# E31：3D 的 E29/E30（非结构 vs 结构、每棵树一个层数、局部加密）

状态（2026-12-02）：TPU v5e 的正确性和 benchmark 做完，结果在 `notes/2026-12-01-e31-3d-unstructured.md`。没做：3D 多层树分块、GPU 对照、报告。

## 问题

E29/E30 只做了 2D。导师说过 3D 更重要（计算更贵）：同样的结论（连接关系不要钱、mortar 不要钱、TPU 上慢的是逐单元 gather）在 `P4estMesh{3}` 上是否成立？

## 算例（线性对流 (0.2, −0.7, 0.5)，弱形式，Dirichlet，polydeg 3，Float32）

来自 `p4est_3d_dgsem/elixir_advection_unstructured_curved.jl`：Abaqus 网格 `cube_unstructured_1.inp`（[−1, 1]³ 里 68 棵非结构的六面体树）+ elixir 的解析 mapping（作用在直边的树上）。

| 算例 | 网格 | 单元数 |
|---|---|---|
| `advcube_L` | 非结构，68 棵树，加密 L 次 | 68·8^L |
| `advbcube_L` | 同一个 mapping 的 `P4estMesh((4, 4, 4))` 砖形，64 棵树 | 64·8^L |
| `advmlcube_L` / `advmlbcube_L` | 中心 x 最小的一半树整棵多一层（mortar 只在树之间） | 4.5 倍 |
| `advlrcube_L` / `advlrbcube_L` | 每棵树参考立方体 x < 1/2 的一半多一层（每棵树里都有 mortar） | 4.5 倍 |

- **和 2D 的差别**：68 拆不成砖形（只有 2×2×17），所以结构网格用 4×4×4 = 64 棵树，单元数少 6%，比较用每节点时间
- 有 mortar 的算例用 CFL 0.6（elixir 是 1.2；E30 在 2D 发现有 mortar 时要减半）
- 3D 每个 mortar 4 个小面（E18 的 gather 路径已经支持）

## 路径

- gather（默认）：所有算例
- `trees,dim`：均匀网格（3D 树分块在 E12 就有，支持 8 种面朝向）
- `faces,dim`：砖形均匀网格
- 3D 的多层树分块（E30 的 `trees` 多层版）**还没写**：加密网格这次只有 gather

## 步骤

1. CPU Float64 rhs! 对 Trixi（L = 1，所有算例和路径）
2. 完整模拟到 t = 0.1：TPU Float32 对 Trixi CPU Float64（L = 1）
3. TPU benchmark：均匀 L = 2/3/4（L = 4：非结构 27.9 万单元，1780 万节点，和 E12/E26 的 26 万单元同一量级），加密 L = 2/3
4. RK 步循环方式：均匀 L = 4，加密 L = 3
5. 之后：3D 多层树分块、GPU（V100）对照、笔记和报告
