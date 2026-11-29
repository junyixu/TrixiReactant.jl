# 2026-10-24 E27：A100 上同样融合的 RK 阶段 kernel（CUDA.jl，issue #12）

E26 在 TPU v5e 上把整个 RK 阶段放进一个 Pallas kernel，26 万单元一个 RK 步 18.2 ms，比 A100 上 Trixi 原生（5 × rhs!
≈ 33 ms）快 1.8 倍。但那是"手工融合的 TPU kernel"对"没融合的 GPU kernel"（#14）。这里在 A100 上用 CUDA.jl 写同样融合的
kernel，看公平比较时还剩多少差距。

- 脚本：`experiments/e27_cuda_fused.jl`（kernel、对 Trixi 的检查、计时；环境变量 `E27_VOL`、`E27_SURF`、`E27_MAXREGS`、
  `E27_EPB`、`E27_PARTS` 见文件头）
- 算例：和 E17 一样，P4est 3D `elixir_euler_source_terms_nonperiodic.jl`，32³ 棵树加密一次 = **262,144 单元**（64³ 的均匀
  笛卡尔网格），n = 4，`FluxLaxFriedrichs(max_abs_speed_naive)`，Kennedy–Gruber FD，Dirichlet 边界，源项，Float32。
  E26 是同样单元数的 256 × 8 × 128 砖形网格（只是形状不同）
- 机器：RunPod **Secure A100-SXM4-80GB**（$1.79/h；先开的 Community 机器 17 分钟没拉下镜像，删掉换 Secure），驱动 595.91.07，
  `:latest` 镜像（Trixi 0.17.14，CUDA.jl 6.2.2）；GPU 时间约 22 分钟，加上 Community 那台一共约 $1.1
- 日志：Google Drive `GDrive:mpcdf-s3/trixi-reactant/2026-10-24-e27-a100/`（`rclone check` 0 differences，12 个文件；
  本地 `logs/` 同名目录）。`e27_T32.log` 是循环没展开的第一版，`e27_T32_unrolled.log` 和 `e27_T32_parts_*.log` 是展开后
  的版本和分项计时，`e27_T32_coop_maxregs.log` 是最后的版本

## kernel

- 每个节点一个线程，每个 block `EPB` 个单元（线程 (4, 4, 4·EPB)）。单元的 u 和逆变向量先放进 shared memory
- 体积分两种：**FullSweep**（每个节点自己算 3 × 4 个两点通量，每对算两次）和 **HalfSweep**（每对算一次：第 r 轮位置 p 的节点
  算 (p, p + r mod n) 这一对，留下自己的项，对方的项通过 shared memory 交给它；每个接收者只有一个写入者，不用原子操作；
  r = 1, …, n/2 覆盖所有对。D_split 的对角线是 0，跳过，主机上检查）
- 面积分：6 个面上的 LLF 通量，自己的外法向 ±Ja^d，邻居那一层节点直接从 global memory 读（邻居表 `nbr[d, side, e]` 由单元中心
  算出，只适用于均匀笛卡尔网格），域边界上用 `initial_condition_convergence_test`。两种分工：
  - `node`：每个面节点自己算它所在的面（0–3 个通量）
  - `coop`：一个单元的 64 个线程分摊 6 × 16 = 96 个面节点通量（每个线程 1–2 个），写进 shared memory，再由每个节点加起来
- 然后源项、乘 −J⁻¹，`stage` 时再做 Carpenter–Kennedy 阶段更新 K' = a K + dt du、U' = U + b K'（du 不写回显存）
- 物理部分全是 Trixi 自己的函数（`flux_kennedy_gruber`、`FluxLaxFriedrichs`、`source_terms_convergence_test`、
  `initial_condition_convergence_test`），只有数据搬运是新写的
- 三个方向的循环用 `Base.Cartesian.@nexprs` 在编译时展开（方向 d 变成常数，元组下标是静态的）

## 正确性

| 检查 | 结果 |
|---|---|
| rhs! 对 Trixi 自己的 GPU rhs!（t = 0.3，26 万单元） | 3.4e-6（所有变体） |
| 一个阶段（K'、U'）对用 Trixi 的 rhs! 算的同样公式 | 2.4e-6（所有变体） |

没有做完整模拟的比较（和用户商量后只做了 rhs! 和单个阶段）。

## 性能（A100，Float32，262,144 单元，FD）

Trixi 原生 rhs!（HalfSweep）这次 6.0–6.3 ms（E17：6.5 ms），一个 RK 步按 5 × 6.0 = **30 ms**（不算更新）。

最后一版，每个阶段的时间（括号里是只算 rhs! 的时间）：

| 体积分 | 面积分 | 寄存器上限 | 1 单元/block | 2 单元/block |
|---|---|---|---|---|
| FullSweep | node | — | 5.58 (6.02) | 5.41 (5.44) |
| FullSweep | coop | 80 | 4.40 (4.69) | 4.45 (4.64) |
| HalfSweep | node | — | 4.82 (5.07) | 4.79 (4.97) |
| HalfSweep | node | 80 | 4.25 (4.47) | 4.28 (4.28) |
| HalfSweep | coop | — | 3.90 (3.88) | 4.13 (4.16) |
| HalfSweep | coop | 64 | 3.78 (3.71) | 3.70 (3.75) |
| **HalfSweep** | **coop** | **80** | **3.50 (3.74)** | 3.79 (3.61) |

- **最好的一个 RK 步 5 × 3.50 = 17.5 ms，比 Trixi 原生（30 ms）快 1.7 倍，和 E26 的 TPU v5e（18.2 ms）几乎一样**
- 每个阶段最少读写 u、K、Ja、J⁻¹、坐标，写 U'、K'（每个节点 33 个 Float32，2.2 GB）：3.50 ms 是 633 GB/s，只有 A100 峰值
  （约 2 TB/s）的 1/3。#12 里按带宽估计的"每步约 8 ms"没有达到
- 第一版（循环没展开）：FullSweep 6.0–7.0 ms，HalfSweep 5.5–6.8 ms，每 block 单元越多越慢。展开三个方向的循环后 HalfSweep
  5.5 → 4.8 ms
- 每 block 4、8 个单元在第一版里更慢（FullSweep 6.9 / 7.0 ms），最后一版只试了 1 和 2

### 分项（展开后的版本，`node` 面积分，1 单元/block，没有寄存器上限；`E27_PARTS` 关掉的项不算，误差没有意义）

| 算的项 | 阶段，HalfSweep | 阶段，FullSweep | 寄存器 |
|---|---|---|---|
| 什么都不算（只读 u、K，写 U'、K'） | 1.46 ms（1.5 TB/s） | 1.46 ms | 32 |
| 源项 | 1.44 | 1.44 | 38 |
| 体积分 | 2.57 | 3.41 | 96–100 |
| 面积分 | 2.96 | 3.10 | 93–94 |
| 体积分 + 源项 | 2.56 | 3.41 | 97–100 |
| 面积分 + 源项 | 3.00 | 3.00 | 93 |
| 体积分 + 面积分 | 4.77 | 5.55 | 107 |
| 全部 | 4.82 | 5.58 | 107 |

- 读写本身的下限是每阶段 1.46 ms（1.5 TB/s，约 7.3 ms 一个 RK 步）。源项（含 sin/cos）不花时间
- **面积分本身比体积分还贵**（+1.5 ms vs HalfSweep +1.1 ms）：`node` 分工下角上的节点要算 3 个 LLF 通量，内部节点不算，
  一个 warp 要等最慢的那个；`coop` 把它降到每个线程 1–2 个，HalfSweep 4.82 → 3.90 ms
- 寄存器 93–118 个，每个 SM 只能放约 9 个 64 线程的 block（占用率约 28%），读邻居面值的延迟藏不住。限制到 80 个寄存器
  （少量 spill）再快 10%：3.90 → 3.50 ms；64 个时 spill 更多，好处变小
- HalfSweep 在体积分上比 FullSweep 快（2.57 vs 3.41 ms），所以这里是计算或延迟受限，不是带宽受限

## 成本（每 10,000 个 RK 步，按需价格）

| 硬件 | 代码 | 每 RK 步 | GCP us-central1 | GCP europe-west4 | RunPod |
|---|---|---|---|---|---|
| A100 80GB | Trixi 原生 | 30 ms | $0.42 | $0.47 | Secure $0.15 / Community $0.12 |
| A100 80GB | **E27 融合 kernel** | **17.5 ms** | **$0.25** | **$0.27** | Secure $0.087 / Community $0.068 |
| TPU v5e | E26 融合 Pallas kernel | 18.2 ms | **$0.061** | $0.079 | — |

（GCP：`a2-ultragpu-1g` $5.0688 / $5.5809 每小时，v5e $1.20 / $1.56 每芯片小时，见 #14）

- **同样融合以后，单个芯片 A100 和 v5e 一样快**（17.5 vs 18.2 ms），A100 的带宽是 v5e 的 2.5 倍，但这个 kernel 只用了 1/3
- 所以 **GCP 上 TPU 便宜 4 倍，完全来自每小时价格**，不来自速度，也不来自 Reactant（#14 的"公平比较"）。在 RunPod 上
  （Community A100 $1.39/h）A100 的融合 kernel 和 GCP 上的 TPU 差不多一样便宜
- A100 的数字还能再降：读写下限每步约 7.3 ms，现在 17.5 ms

## 结论

- #12 的问题"同样的优化放在 GPU 上，TPU 硬件本身还有没有优势"：**速度上没有**（同样快），**价格上 GCP 上的 TPU 便宜 4 倍**，
  但换成 RunPod 的 A100 就没有了
- 融合本身在 GPU 上也有用：比 Trixi 现在的 kernel 快 1.7 倍，不经过 Reactant（导师问的"直接改 kernel"）
- GPU 上还没到带宽极限。下一步可以试：面积分的邻居读取（每个单元一次读 6 个邻居面，或者一个 block 放一条单元线让邻居面在
  shared memory 里）、降低寄存器压力（体积分和面积分分开两段、少存中间的 SVector）、Trixi 的 `flux_kennedy_gruber` 每对都
  重新算原始变量（可以在 shared memory 里预先算好）。只适用于均匀笛卡尔网格的邻居表换成 Trixi 的 interface 数据也是
  后续工作
