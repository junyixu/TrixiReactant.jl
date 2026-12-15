# TrixiReactant.jl

Feasibility study: can [Trixi.jl](https://github.com/trixi-framework/Trixi.jl) run on TPUs through
[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl)? Scope: upstream Trixi's KernelAbstractions
path and `P4estMesh` (2D and 3D); Float32 on TPU.

Two routes were tried:

- **Raising**: Trixi's per-thread KernelAbstractions kernels are raised by Reactant to StableHLO
  (E2, E4, E11).
- **Array code**: the DG `rhs!` written as whole-array operations that reuse Trixi's pointwise
  physics, compiled by XLA, with optional hand-written Pallas kernels spliced in (E5–E32).

## Where to look

| Path | Content |
|---|---|
| `notes/` | One result note per experiment (E1–E31) |
| `experiments/` | Experiment scripts, `reactant_overrides.jl` (methods that let upstream Trixi accept Reactant arrays) |
| `tools/` | Helper scripts (result upload, VM setup) |
| [Issues](../../issues) | Discussion and upstream tracking: raising vs. array code, volume integral kernels, `P4estMesh` as array operations, ... |
| [TrixiReactantSlides](https://github.com/junyixu/TrixiReactantSlides) | Progress reports (Typst slides), published at <https://junyixu.github.io/TrixiReactantSlides/> |

## Reproducing the experiments

All experiments run in the prebuilt images of
[junyixu/TrixiDocker](https://github.com/junyixu/TrixiDocker), which pin the whole environment
(Julia 1.12, Trixi 0.17.14, Reactant 0.2.297, CUDA.jl, KernelAbstractions, ODE solvers; the image
README lists the exact versions). The overrides depend on Trixi internals, so keep the versions.

| Tag | Use |
|---|---|
| `ghcr.io/junyixu/trixidocker:latest` | NVIDIA GPU (CUDA 12.9 or newer on the host) |
| `ghcr.io/junyixu/trixidocker:tpu` | Cloud TPU VM (v5e) |
| `:enum`, `:enum-tpu` | Trixi PR #3332 (`NodeIndex` enum), E13 |
| `:jax`, `:jax-tpu` | Adds JAX 0.11 and Pallas, E19, E23, E26 |

```sh
git clone https://github.com/junyixu/TrixiReactant.jl && cd TrixiReactant.jl

# GPU
docker run --rm --gpus all -v $PWD:/work -w /work ghcr.io/junyixu/trixidocker:latest \
    julia -t 8 experiments/e7_euler2d_array.jl gpu check 3,4

# TPU VM (the container needs --privileged and --net=host to see the TPU)
sudo docker run --rm --privileged --net=host -v $PWD:/work -w /work ghcr.io/junyixu/trixidocker:tpu \
    julia -t 8 experiments/e7_euler2d_array.jl tpu check 3,4
```

`JULIA_PROJECT` inside the images already points at the pinned environment. The first argument of
most scripts is the backend (`cpu`, `gpu` or `tpu`); the header of each script and the matching
note in `notes/` document the remaining arguments and the measured results.

- `experiments/run_all.sh` runs the early experiments (E1–E3) and writes one log per run to `logs/`;
  `experiments/run_e4.sh` runs the kernel inventory (E4).
- The `P4estMesh` array prototype is `experiments/e12_p4est_array.jl`, driven by environment
  variables such as `E12_OPTS`; see `notes/2026-10-15-e12-p4est-array.md`.
- On a TPU VM, run Julia inside the container, or set `LD_PRELOAD=` if you run it on the host: the
  VM image preloads tcmalloc, which crashes Julia.
- `tools/s3_upload.sh` uploads results with `rclone`; it is skipped with `RCLONE_UPLOAD=0`.

## Setup behind the paper

The draft paper on DG methods on TPUs (flux differencing, fused kernels and unstructured meshes)
points here for its setup. Unless the paper says otherwise, all times are Float32, measured after
compilation, and cover the device time of a complete right-hand side (`rhs!`) or Runge–Kutta step;
the note of each experiment gives the number of repetitions.

- **TPUs**: Google Cloud TPU v5e, one chip (Cloud TPU VM `v5litepod-1` or GCE `ct5lp-hightpu-1t`),
  four chips (`v5litepod-4`) and 16 chips on four VMs of two physical hosts (`v5litepod-16`); TPU
  v6e, one chip (`v6e-1`).
- **GPUs**: NVIDIA A100 80 GB SXM4 and A40 (RunPod), V100 16 GB (Google Cloud, `n1-standard-8`).
- **Software**: Julia 1.12; Trixi.jl 0.17.14 (the GPU baselines are its KernelAbstractions kernels,
  with `HalfSweep` for 3D flux differencing); Reactant.jl 0.2.291 for most single-chip runs, 0.2.297
  for the multi-chip runs and 0.2.313 in the JAX comparison; JAX 0.11.0 to lower the Pallas kernels
  (images `:jax`, `:jax-tpu`).
- **Prices**: Google Cloud on-demand list prices of 23 October 2026: v5e \$1.20 per chip-hour
  (us-central1), v6e \$2.70, A100 80 GB (`a2-ultragpu-1g`) \$5.07 per hour; TPU7x \$8.40 per
  chip-hour with a one-year commitment.

| Paper | Experiment | Script / note |
|---|---|---|
| Raised kernels (§3.1, Fig. 1) | E2, E4, E5, E11 | `experiments/e2_dg1d_cuda.jl`, `notes/2026-10-11-e4-kernel-inventory.md`, `notes/2026-10-12-e5-tpu-layout.md`, `notes/2026-10-14-e11-fd-kernel-raise.md` |
| Gather cost (Fig. 2) | E6 | `notes/2026-10-12-e6-tpu-gather.md` |
| Array formulation, verification (§3.3, §5.1) | E12, E14–E16, E18, E20, E22, E25 | `experiments/e12_p4est_array.jl` and the notes of these experiments |
| Single precision (Fig. 3) | E7 | `notes/2026-10-12-e7-euler2d-array.md` |
| Memory traffic of the XLA code (§3.4) | E10 | `notes/2026-10-13-e10-profiles.md` |
| XLA vs. JAX for flux differencing (§3.4) | E32 | `experiments/e32_fd_repro/`, Reactant.jl issue #3925 |
| Pallas kernels, 3D Euler (§3.5, Table 1, Fig. 4) | E17, E23, E26 (v5e, v6e), E27 (CUDA) | `notes/2026-10-17-e23-pallas-fd.md`, `notes/2026-10-22-e26-pallas-fused-rhs.md`, `notes/2026-10-24-e26-v6e.md`, `notes/2026-10-24-e27-cuda-fused-rhs.md`, `notes/2026-10-16-e17-gpu-a100.md` |
| Pallas kernel, 2D Euler (§5.3) | E28 | `notes/2026-10-26-e28-pallas-fused-2d.md` |
| Several chips (Fig. 5) | E24, E24x | `notes/2026-10-17-e24-multichip.md`, `notes/2026-12-14-e24x-16chip-multihost.md` |
| Unstructured meshes (Fig. 6, Tables 2–4) | E29, E30, E31 | `notes/2026-10-29-e29-unstructured-vs-structured.md`, `notes/2026-11-30-e30-nonuniform-refinement-mortars.md`, `notes/2026-12-01-e29-e30-v100.md`, `notes/2026-12-01-e31-3d-unstructured.md` |
