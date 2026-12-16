# 2026-12-16 E34: Mosaic kernels generated in Julia, run on the TPU through Reactant (no Python)

Reactant ships Mosaic's `tpu` dialect (`Reactant.MLIR.Dialects.tpu`), so in principle TPU kernels can be written without Pallas, but neither Reactant's Julia frontend nor its raising emits it yet.
This experiment generates Mosaic kernels in Julia, without Pallas or JAX, and runs them on a TPU v5e through Reactant. Plan: `plan/e34-tpu-dialect-kernels.md`.

- Scripts: `experiments/e34_tpu_dialect/` (`pallas_dump.py`, `step1_reactant_mlir.jl`, `compare_bodies.py`, `step2_k1.jl`, `mosaic_builder.jl`, `step3_k2.jl`)
- Machine: GCE TPU v5e `ct5lp-hightpu-1t`, us-central1-a (no capacity in us-west4-a), machine image `tpu-ubuntu-base`, up for about 30 minutes
- Versions: Reactant 0.2.315 (in a separate environment, `/opt/trixi-env` untouched), jax 0.11.0 (for comparison)
- Logs: `logs/2026-12-16-e34-tpu-dialect/`, Google Drive `GDrive:mpcdf-s3/trixi-reactant/2026-12-16-e34-tpu-dialect/`

## What Pallas hands to libtpu (step 0)

- A `stablehlo.custom_call @tpu_custom_call` with the attributes `api_version = 1`, `kernel_name`, `operand_layouts`/`result_layouts` (row-major)
  and `backend_config` = JSON `{"custom_call_config": {"body": <base64>, "serialization_format": 1, "needs_layout_passes": true}}`
- body: the Mosaic module after `mosaic-serde{serialize=true target-version=N}`, written as MLIR bytecode (`desired_version=0`, see `jax/_src/tpu_custom_call.py`).
  N = 13 when lowering without a TPU backend (`JAX_PLATFORMS=cpu`)
- After serde, every op is renamed to `stable_mosaic.<dialect>.<op>` in generic form, and the module attribute is `stable_mosaic.version = 13`.
  The attributes still use the dialects: `#tpu.memory_space<vmem>`, `#tpu.core_type<tc>`, `#arith.fastmath<none>`
- The grid and the BlockSpecs are attributes of the kernel function: `iteration_bounds`, `window_params` (each operand's `window_bounds` and index-map function `transform_k`),
  `dimension_semantics`, `scalar_prefetch`, `scratch_operands`, `tpu.core_type`
- E23's FD `slab` kernel has about 4600 ops from these dialects: arith, vector (load, broadcast, extract_strided_slice, shape_cast),
  memref (scalar loads from SMEM), tpu (vector_store), func

## MLIR in Reactant 0.2.315 (step 1)

- The tpu, vector, arith, memref, func, math and scf dialects are all registered (in the October version the tpu dialect's C API was commented out), and Mosaic's `mosaic-serde` pass runs in Reactant
- Serialized form: Reactant parses it and writes bytecode. Read back by JAX, Reactant's bytecode gives text identical to JAX's own body for all three kernels, and Mosaic's serde deserializes it
- The normal form printed by jax 0.11.0 does not parse in Reactant: `tpu.vector_store` "properties dictionary is missing required attribute: strides", because the two carry different versions of the Mosaic dialect
  (Reactant reports this as an `UndefRefError`; the MLIR diagnostic only goes to stderr). The versioned serialized form does not have this problem

## K1: elementwise kernel (step 2)

- `o = a x + b` on a (4096, 128) array in blocks of 512 rows (8 grid steps). Julia writes the serialized form directly (constants as hexadecimal bit patterns, so they are exact),
  Reactant writes the bytecode, and the kernel is wrapped in a `backend_config` and called with `Ops.hlo_call`
- On the TPU the result differs from `a .* x .+ b` by 0; for a = 2, b = 1 it is bit-identical to JAX's Pallas kernel

## K2: FD volume term (step 3)

- `mosaic_builder.jl` is a minimal frontend: the Julia type `MV` wraps an SSA name, and `+ - * /` emit arith ops; loads, node slices, SMEM scalars and stores have one function each.
  `prim` and `kg` are plain Julia functions (the same expressions as E23's Python version): called with `MV`s they generate the kernel, called with numbers they compute a Float64 reference
- The generated kernel has the same operations in the same order as E23's `kernel_slab`. The op counts are identical except for:
  - constants, 26 vs 1404: the builder defines each distinct constant once
  - 65 fewer loads and 65 fewer shape_casts: before every store to the output (5 zero-initializations, 60 accumulations), Pallas first reads the output and never uses the value
    (`ref[...] = x` is implemented as a swap, which returns the old value)
- TPU v5e, 262,144 elements (16.8 M nodes), B = 512, Float32:

| | Julia-generated | Pallas (lowered by JAX) |
|---|---|---|
| Result | bit-identical to Pallas | |
| vs Float64 reference (5 elements) | 1.8–2.3e-7 | 1.8–2.3e-7 |
| Through Reactant, natural layout (c, n, n, n, E), per call | 6.94 ms | 6.91 ms |
| Through Reactant, element index first (E, n, n, n, c), permuted in the program | 3.08 ms | 3.04 ms |
| JAX alone | | 2.44 ms (522 GB/s) |

- Compile time: the first one compiled (Julia-generated) 21.3 s, the second (Pallas) 1.2 s. Not checked by swapping the order; probably mostly the cost of the first compilation in the process

## Conclusions

- Mosaic kernels run in a Reactant program without Python or JAX: Julia generates the module in the serialized form, Reactant writes the bytecode, and the bytecode goes into a `tpu_custom_call`
- Same speed as Pallas, bit-identical results (in the end both are compiled by the same Mosaic compiler in libtpu)
- The physics in the kernel can be plain Julia functions: the same `prim`/`kg` generate the kernel and compute the Float64 reference. The next step (K3) is to call Trixi's `flux_kennedy_gruber` directly
  (this needs `SVector`, `@muladd` and Trixi's equation types); waiting for the Reactant developers' opinion first
- The module is generated as a string in the serialized form, not with Reactant's `Dialects.tpu` constructors. With the constructors one would build the normal form and then run `mosaic-serde`:
  the pass runs in Reactant, but this route was not tried
- On question 3 of Reactant.jl#3925: storing the arrays element index first (Julia's column-major (E, n, n, n, c) is the row-major (c, n, n, n, E) the kernel reads) and calling `permutedims` in the program
  before the kernel removes most of the copies at program entry and exit (6.9 → 3.1 ms). The remaining 0.6 ms to JAX alone is not explained (dispatch overhead or a leftover copy; needs a profile).
  E26's note says these copies cannot be avoided by changing the shape of the element grid; this should be re-tested on E26

## Not done

- K3 (Trixi's fluxes), a profile (the 0.6 ms), replacing E26's fused RK kernel by a Julia-generated one
- Whether Enzyme can differentiate through such a custom call (ask the Reactant developers)
- The generator covers only the ops these two kernels use; the serialized form (version 13) is written after JAX's output
