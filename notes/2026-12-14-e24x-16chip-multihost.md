# 2026-12-14 E24x：16 个 v5e 芯片、4 个 VM（2 台物理主机，多主机 sharding）

E24 只测到 4 个芯片（一个 VM）。这次在 `v5litepod-16`（4 × 4 芯片，4 个 VM，每个 2 × 2；按 Cloud TPU v5e 文档，每台物理主机 8 个芯片、跑两个 VM，所以是 2 台物理主机）上用 Reactant 的多主机模式跑同一个 rhs!，
看 4 芯片以上还是不是线性扩展、能放多大的网格。

- 脚本：`experiments/e12_p4est_array.jl` 的 `shard` task（砖形路径，`E12_OPTS=dim,fdloop,faces`，和 E24 相同）。新加：
  - `E24_DIST=1`：程序开头 `Reactant.Distributed.initialize()`，每个 VM 一个进程，在 TPU VM 上从 metadata 自动找到各个 worker
  - 第一次单机运行的结果存成 `logs/e24ref_<case>_<vol>.bin`；多主机时 du 不能从一个进程整个读出来，所以把参考值按同样的 sharding 放上设备，
    在设备上算 max|du − du_ref| / max|du_ref|
  - `E24_MESH=2d`：设备排成 √nd × √nd，切最后两个单元维度（这次没跑成，见下面）
- 机器：Cloud TPU API `v5litepod-16`，us-west4-a，按需，runtime `v2-alpha-tpuv5-lite`，拓扑 4x4。
  **单主机的 v5e（`v5litepod-1/4/8`）算 serving 配额**（`TPUV5sLitepodServingPerProjectPerZoneForTPUAPI`，每个 zone 4 个芯片），
  所以 `v5litepod-8` 开不了；多主机的 `v5litepod-16` 用训练配额（`tpu-v5s-litepod`，16），可以开
- 镜像：`:tpu`（Reactant 0.2.297）。多主机要 IFRT runtime：在每个 worker（VM）上从 `:tpu` 起一个容器，往 `/opt/trixi-env/LocalPreferences.toml`
  加 `[Reactant] xla_runtime = "IFRT"`、预编译，`docker commit` 成本地镜像 `trixi-ifrt`（脚本 `prep.sh`，约 10 分钟，不占 TPU）
- 单机基线（1/2/4 芯片）在 worker 0 上单独跑（PJRT），让 libtpu 只用本机 4 个芯片：
  `TPU_SKIP_MDS_QUERY=1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_PROCESS_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=0,1,2,3 TPU_ACCELERATOR_TYPE=v5litepod-4 TPU_WORKER_ID=0 TPU_WORKER_HOSTNAMES=localhost`，可以用
- 切法：状态和所有带单元维度的数组按**最后一个单元维度**（z）切成 16 片（E24 的 1D 切法），XLA 的 SPMD partitioner 自己加芯片间的面交换。
  VM 之间也走 ICI（同一个 slice，4 × 4 mesh、没有 wraparound；Cloud TPU v5e 文档，2026-12-15 核对）。文档没有明说这种 slice 完全不用 DCN

## 结果（TPU v5e，Float32，一次 rhs!，ms）

| 网格（单元） | 体积分 | 1 芯片 | 2 芯片 | 4 芯片 | 16 芯片（4 个 VM） | 16 vs 1 / 16 vs 4 |
|---|---|---|---|---|---|---|
| 128×64×32（26 万） | 弱形式 | 32.2 | 16.5 | 7.96 | **1.88** | 17.1× / 4.2× |
| 同上 | FD | 55.7 | 27.3 | 14.1 | **3.28** | 17.0× / 4.3× |
| 128×128×64（105 万） | 弱形式 | 133.0 | — | 34.6 | **8.39** | 15.9× / 4.1× |
| 同上 | FD | 编译失败（HBM） | — | 63.1 | **14.9** | — / 4.2× |
| 128×128×128（210 万） | 弱形式 | — | — | 68.9 | **17.8** | — / 3.9× |
| 同上 | FD | — | — | 134.7 | **30.5** | — / 4.4× |
| 256×128×128（419 万，每芯片 26 万） | 弱形式 | — | — | — | **36.8** | 弱扩展：1 芯片 26 万 32.2 ms，效率 88% |
| 同上 | FD | — | — | — | 主机内存不够，VM 卡死（见下面） | |

- 正确性：所有 16 芯片的结果和单机参考值（1 芯片，105 万/210 万是 4 芯片）**逐位相同**（max diff 0）；4 个 VM 的计时一致到 ±0.15 ms
- 编译时间和单芯片差不多（弱形式约 93 s，FD 约 35 s）
- 1/2/4 芯片的数字比 E24（Reactant 0.2.291）快一些：1 芯片弱形式 32.2 vs 38.9 ms、105 万 133 vs 204 ms，FD 不变

## 结论

1. **16 芯片、跨 4 个 VM（2 台物理主机）仍然线性扩展**：强扩展 16 vs 4 芯片 3.9–4.4 倍（26 万单元的小问题也是），弱扩展（每芯片 26 万）效率 88%。
   芯片间只交换切开方向的面数据（每芯片每次 rhs! 约 5 MB，ICI 上约 50 µs），相对每芯片的 HBM 读写（约 2 GB）很小，和估算一致
2. 代码不用改：同一个 SPMD 程序，每个 VM 一个进程，`Reactant.Distributed.initialize()` + sharding 注解
3. **能放多大的问题，现在受限于主机内存，不是 HBM**：每个进程都在 CPU 上用 Float64 建完整的 Trixi semidiscretization，再只取自己的那份。
   419 万单元弱形式时每个 VM 用了 151 / 188 GB；FD 的 setup 更大，4 个 VM 一起内存耗尽、SSH 无响应，pod 节点不支持 `stop`。
   要更大的网格需要每个 VM 只建自己的分区（砖形网格可以直接按切片生成几何，一般网格用 Trixi 的 MPI 并行 P4estMesh）

## 2D 设备网格（第二台 slice，us-central1-a）

卡死的 slice 删掉后重开一台，只跑 26 万/105 万/210 万单元，每个算例一个进程里先 1D 后 2D（`chips = 16,16m`），
2D 和同一进程里的 1D 结果在设备上比较；容器加 `--memory=150g`。1D 的数字和第一台逐位一致（1.882 vs 1.880 ms 等）。

| 单元 | 体积分 | 1D（16 片） | 2D（4 × 4） |
|---|---|---|---|
| 26 万 | 弱形式 | 1.88 | 1.53 |
| 26 万 | FD | 3.28 | 8.07 |
| 105 万 | 弱形式 | 8.38 | 7.75 |
| 105 万 | FD | 14.9 | 38.7 |
| 210 万 | 弱形式 | 17.8 | 17.1 |
| 210 万 | FD | 30.5 | 90.6 |

结果都逐位相同。弱形式 2D 快 4–19%，**FD 2D 慢 2.5–3 倍**。两种体积分交换的面数据一样多，所以不像是面交换本身；
可能是 XLA 对 FD 的节点循环（`fdloop`）在两个切开的维度上加了重分布，也可能是设备顺序：`reshape(devs, 4, 4)` 用的是 Reactant 的设备 id 顺序，
Reactant 的 IFRT 设备没有物理坐标，2D 网格不一定对得上 4 × 4 torus（可以用 JAX 的 `d.coords` 查对应关系，没做）。
没看 HLO（collective 的个数和大小）。论文不写 2D（用户决定），等扩展到 32 片以上（1D 切法的上限是切开方向的单元层数）时再查

## 待查

- 4 个进程都打印 "process 0 of 1"（`Reactant.Distributed.local_rank()`/`num_processes()`），但每个进程都看到 16 个设备、结果正确，计算确实分布在 4 个 VM 上；
  可能是 Reactant 的 `global_state` 在 TPU 上没更新，没查
- 运行之前应该给容器加 `--memory` 上限（这次没加）：超限时只杀容器，不会让整台 VM 卡死
- 日志：第一台 slice 卡死后只能删除，上面的单机 1/2/4 芯片和 16 芯片 1D 的原始日志丢了，数字来自运行时的监控输出；
  第二台的日志（16 芯片 1D + 2D，4 个 worker）和脚本在 `logs/2026-12-14-e24x-16chip/`
- 费用：两台 `v5litepod-16` 按需共约 3.5 小时（其中约 1 小时是卡死后在等），约 $65，用 GCP 额度
