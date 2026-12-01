# E31：3D 的 E29/E30（非结构 vs 结构、每棵树一个层数、局部加密）

日期：2026-12-01。计划 `plan/e31-3d-unstructured.md`，脚本 `tools/e31_tpu_chain.sh`，算例在 `experiments/e12_p4est_array.jl`（`advcube_L` 等）。
日志 `logs/2026-12-01-e31-tpu/`（Google Drive `GDrive:mpcdf-s3/trixi-reactant/2026-12-01-e31-tpu/`）。
机器：GCE TPU v5e 实例（`tpu-ubuntu-base-us`，europe-west4-b；美国四个 zone 都报 "Invalid cluster cluster-eb"），Julia 在主机上，`~/env-poly`。

## 算例

`p4est_3d_dgsem/elixir_advection_unstructured_curved.jl`：线性对流 (0.2, −0.7, 0.5)，弱形式，Dirichlet，polydeg 3，Float32。

- 非结构 `advcube_L`：Abaqus `cube_unstructured_1.inp`，[−1, 1]³ 里 68 棵树，加 elixir 的 mapping，68·8^L 单元
- 结构 `advbcube_L`：同一个 mapping 的 `P4estMesh((4, 4, 4))`，64·8^L 单元（68 没有砖形的分法，所以按每自由度比较）
- 加密 `advml…`（一半树整棵多一层）、`advlr…`（每棵树一半多一层），单元数 4.5 倍，CFL 0.6（elixir 1.2）
- 几何相同（CPU 上算的：范围相同，体积 8.0013 vs 8.0008，差别是 polydeg 3 插值 mapping），**网格质量不同**：
  非结构单元体积 0.0033–0.052（差 16 倍），砖形 0.013–0.020。所以非结构的 CFL 时间步小（到 t = 0.1：11 步 vs 3 步），误差也大（l2 4.0e-3 vs 2.7e-4）

## 正确性

- rhs! Float64 对 Trixi（CPU，L = 1）：gather 6 个算例 ≤ 1.3e-12（`advlrcube_1` 566 个 mortar，每个 4 个小面），`trees,dim` ≤ 5.6e-13（非结构树面用到 7 种朝向），`faces,dim` 6.0e-13
- 完整模拟（TPU Float32 对 Trixi CPU Float64，t = 0.1，L = 1）：gather 6 个、`trees,dim` 2 个全 PASS，l2 ≤ 1.1e-5，linf ≤ 2.8e-5，步数相同

## 速度（TPU v5e，Float32）

rhs!（ns/自由度 = rhs! 时间 / 自由度）：

| L | 路径 | 非结构 | 砖形 |
|---|---|---|---|
| 4（1780 / 1680 万自由度） | gather | 89.1 ms（5.0 ns） | 63.3 ms（3.8 ns） |
| 4 | `trees,dim` | **23.1 ms（1.30 ns）** | **21.9 ms（1.31 ns）** |
| 4 | `faces,dim` | — | 11.9 ms（0.71 ns） |
| 3（223 / 210 万） | gather / `trees,dim` | 9.40 / 3.21 ms | 7.30 / 3.05 ms |
| 3 加密（1003 / 944 万） | gather ml | 43.2 ms（4.31 ns） | 32.6 ms（3.46 ns） |
| 3 加密 | gather lr | 45.6 ms（4.55 ns） | 34.7 ms（3.68 ns） |

RK 步（几种循环方式里最快的）：

| | 非结构 | 砖形 | ns/自由度/步 |
|---|---|---|---|
| `trees,dim` L = 4（`hoststage`） | **115.9 ms** | **109.6 ms** | 6.50 / 6.53 |
| gather L = 4（`hoststep`） | 300.0 ms | 185.5 ms | 16.8 / 11.1 |
| `faces,dim` L = 4（bench 的循环） | — | 68.8 ms | 4.1 |
| gather ml L = 3（`hoststage`） | 216.5 ms | — | 21.6 |
| gather lr L = 3（`hoststage`） | 228.9 ms | — | 22.8 |

编译：树分块 rhs! 7–90 s（第一个算例含 Julia 编译），gather 40–275 s。

## 结论

1. **树分块下非结构和结构一样快**（rhs! 1.30 vs 1.31 ns/自由度，RK 步 6.50 vs 6.53），和 2D（E29）一致：连接关系本身不要钱
2. **3D 里 gather 没有 2D 那么亏**：gather / 树分块 rhs! 是 2.9–3.9 倍（RK 步 1.7–2.6 倍），2D 是 24–27 倍。
   推测：3D 面有 16 个节点（2D 4 个），每个 gather 下标取的数据多 4 倍，TPU 的 gather 按下标收费（E6）。没有 profile 验证
3. **mortar 也不要钱**：gather 路径 L = 3 加密网格 rhs! 4.3–4.6 ns/自由度，均匀网格 4.2；ml 和 lr 差 5%
4. **gather 下非结构比砖形慢 1.3–1.5 倍**（2D 只差 8%）：推测是 3D 有 7 种面朝向，每种朝向一个 mask 分支；砖形只有一种。没验证
5. 待查：
   - 砖形上树分块比切片慢 1.8 倍（21.9 vs 11.9 ms），2D 没这么大
   - 3D 每自由度比 2D 贵很多（树分块 RK 步 6.5 ns vs E30 2D 1.08 ns）。怀疑是布局：`trees` 状态最后一维是树数 T = 64/68，`faces` 最后一维 Nz = 64，都不是 128 的倍数（TPU 补齐到 128，见 E10/E12）
   - 3D 多层树分块（E30 的 `trees` 多层版）还没写；加密网格这次只有 gather
6. 运行上的教训：一个进程里连续编译 8 个大算例，第 8 个时 VM 卡死（SSH 不通、系统服务全超时，串口日志里没有 OOM 记录，原因没确认），空转约 4.5 小时。
   脚本改成每个算例一个进程，加了可用内存 < 3 GB 时杀 Julia 的看门狗
