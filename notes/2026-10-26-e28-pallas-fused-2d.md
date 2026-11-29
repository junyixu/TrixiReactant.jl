# 2026-10-26 E28：2D 的融合 Pallas kernel（E26 的 2D 版），和 3D 对比

E26 只有 3D。为了比较 2D 和 3D 的最好情况，这里把整个 rhs!（和 RK 阶段）写成一个 2D Pallas kernel，算例用 E8/E20 的 2D 基准。

- 脚本：`experiments/e28_pallas_fused2d.py`（kernel、纯 JAX 对照和计时、lower 成 StableHLO），
  `experiments/e12_p4est_array.jl` 的 `E12_OPTS=faces,fused` / `faces,fusedrk`（现在 2D/3D 通用，2D kernel 只支持周期网格，3D 只支持 Dirichlet）
- 算例：`p4est_2d_dgsem/elixir_euler_source_terms.jl`（E12 `euler2d<T>`）：2D Euler，[0, 2]²，双向周期，
  `source_terms_convergence_test`，`FluxLaxFriedrichs(max_abs_speed_naive)`，Kennedy–Gruber FD，polydeg 3（n = 4）
- 机器：Cloud TPU VM `v5litepod-1`（europe-west4-b，按需），镜像 `ghcr.io/junyixu/trixidocker:jax-tpu`，Float32
  （`tpu-ubuntu-base` 机器镜像所在的项目当前账号没有权限）
- 日志：`logs/2026-10-26-e28-2d-fused/`（`chain.sh`），Google Drive `GDrive:mpcdf-s3/trixi-reactant/2026-10-26-e28-2d-fused/`

## kernel

- 每个分量一个 (n, n, Nx, Ny) 数组；TPU 按 (Bx, Ny) 分块，一个 grid step 处理 Bx × Ny 个单元
- y 邻居：`pltpu.roll` 沿 lane（周期，Ny 整个在块里，边上不用修）；x 邻居：块内沿 sublane roll，块的第一行/最后一行从两个额外的
  一层节点块（hb = 8 行，index map 带周期绕回）取
- Bx = 8 最快（rhs! 3.14 ms，Bx = 16 3.60 ms）；Bx = 32 的 RK 阶段 VMEM 不够（119 MB > 96 MB）

## 正确性

| 检查 | 结果 |
|---|---|
| kernel 对同样数学的 jnp，100 万单元 | 4.9e-7（rhs!），5.4e-7（RK 阶段） |
| rhs! 对 Trixi，`euler2d`（16×16） | 2.05e-4（E20 XLA 砖形路径 Float32 2.6e-4） |
| 完整模拟 `euler2d` 到 t = 2，229 步（Trixi 229），`fused`、`fusedrk` host、`fusedrk` trace 三种结果完全相同 | 对 Trixi Float32 l2 7.6e-2 / linf 9.7e-2，对 GPU 测试参考值 4.5e-2 / 1.2e-1，都 PASS（Float32 地板，Trixi 自己 Float32/Float64 差 1.5 倍） |

## 性能：2D 和 3D 对比

两边每个变量的节点数相同（16,777,216），都是 FD + LLF + 收敛测试源项，Carpenter–Kennedy 2N54（5 阶段），Float32，n = 4。

| | 2D（E28） | 3D（E26） |
|---|---|---|
| elixir | `p4est_2d_dgsem/elixir_euler_source_terms.jl` | `p4est_3d_dgsem/elixir_euler_source_terms_nonperiodic.jl` |
| 网格 | `P4estMesh` 笛卡尔砖形，1024 × 1024 树，不加密，[0, 2]²，周期 | `P4estMesh` 笛卡尔砖形，128 × 4 × 64 树加密一次 = 256 × 8 × 128，[0, 2]³，Dirichlet |
| 单元 | 1,048,576 | 262,144 |
| 节点 / 单元 | 16 | 64 |
| 节点（每个变量的 DOF） | 16.8 M | 16.8 M |
| 变量 / 总未知数 | 4 / 67.1 M | 5 / 83.9 M |
| TPU v5e XLA 砖形路径 rhs! | 29.4 ms | 55.6 ms |
| TPU v5e XLA RK 步（每阶段一个程序） | 152.4 ms | 283.8 ms |
| TPU v5e 融合 rhs!（经 Reactant；kernel 本身） | 5.44 ms（3.14 ms，纯 JAX） | 7.97 ms（3.11 ms，profile） |
| **TPU v5e 融合 RK 阶段，整个循环一个程序** | **12.6 ms** | **18.2 ms** |
| 每阶段带宽（最少读写） | 2.52 ms，约 670 GB/s | 3.6 ms，约 650 GB/s |
| A100 Trixi 原生 FD rhs! | 13.7 ms（E8） | 6.5 ms（E17） |
| A100 Trixi RK 步 ≈ 5 × rhs! | ≈ 68.5 ms | ≈ 32.5 ms |
| **TPU 融合 vs A100 Trixi（每步）** | **5.4×** | **1.8×** |
| TPU 融合 vs TPU XLA（每步） | 12.1× | 15.6× |

1024² 的其它循环方式（`fusedrk`）：每步一个程序 17.2 ms，每阶段一个程序 36.0 ms；`fused`（更新在 XLA）：trace 21.3 ms、每步 25.9 ms、每阶段 43.9 ms。和 3D 一样，整个循环一个程序最快（程序入口/出口的布局拷贝只做一次）。

## 结论

- 2D 的融合 kernel 也能把 TPU 带宽用到约 670 GB/s，和 3D 一样
- **2D 相对 A100 上 Trixi 的提速（5.4×）比 3D（1.8×）大**：TPU 这边同样节点数 2D 比 3D 便宜（每个节点的两点通量少一个方向），
  而 Trixi 在 A100 上 3D FD 有专门的 shared-memory kernel（HalfSweep），2D 没有，2D rhs! 反而比 3D 慢（13.7 vs 6.5 ms）
- 限制同 E26：只有 TPU、方程在 JAX 里重写、只有砖形网格；2D kernel 只做了周期边界
- A100 的数字是以前的测量（E8、E17），没有和 2D 融合 kernel 同时重测；E27 的融合 CUDA kernel 只做了 3D（RK 步 17.5 ms）
