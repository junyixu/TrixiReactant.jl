# E34 step 2 (K1): an elementwise Mosaic kernel generated in Julia, run on the TPU through Reactant,
# without Python.
#
# The kernel o = a x + b on an (R, C) Float32 array in blocks of BR rows (a grid of R / BR steps) is
# written in Julia directly in Mosaic's serialized form (what mosaic-serde{serialize=true} produces,
# version 13: every op as stable_mosaic.<dialect>.<op> in generic form, see step 0), turned into
# MLIR bytecode by Reactant's MLIR (step 1), base64-encoded into the backend_config of a
# stablehlo.custom_call @tpu_custom_call, and called with Reactant.Ops.hlo_call.
# Checks: the result against a .* x .+ b, and for a = 2, b = 1 against JAX's Pallas kernel of
# step 0 (ew_grid.stablehlo.mlir) bit for bit. Also reports whether the mosaic-serde pass itself
# runs in Reactant (needed to build kernels in Mosaic's normal form with Reactant's dialect bindings).
#
# usage: JULIA_PROJECT=<env with Reactant> julia step2_k1.jl STEP0_DIR

using Reactant
using Base64
const MLIR = Reactant.MLIR
const API = MLIR.API
const IR = MLIR.IR

const STEP0 = ARGS[1]

# exact MLIR literal of a Float32 (hexadecimal bit pattern)
hexf(x::Float32) = "0x" * string(reinterpret(UInt32, x); base=16, pad=8)

function transform_func(name)
    return """
      "stable_mosaic.func.func"() ({
      ^bb0(%arg0: i32):
        %z = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
        "stable_mosaic.func.return"(%arg0, %z) : (i32, i32) -> ()
      }) {function_type = (i32) -> (i32, i32), sym_name = "$name"} : () -> ()
    """
end

"Mosaic module (serialized form, version 13) of o = a x + b on blocks of (BR, C) rows of an (R, C) array"
function mosaic_axpb(R, C, BR, a::Float32, b::Float32)
    @assert R % BR == 0
    m = "memref<$(BR)x$(C)xf32, #tpu.memory_space<vmem>>"
    v = "vector<$(BR)x$(C)xf32>"
    return """
    module attributes {stable_mosaic.version = 13 : i64} {
      "stable_mosaic.func.func"() ({
      ^bb0(%arg0: i32, %arg1: $m, %arg2: $m):
        %c0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
        %x = "stable_mosaic.vector.load"(%arg1, %c0, %c0) : ($m, index, index) -> $v
        %a = "stable_mosaic.arith.constant"() {value = $(hexf(a)) : f32} : () -> f32
        %va = "stable_mosaic.vector.broadcast"(%a) : (f32) -> $v
        %ax = "stable_mosaic.arith.mulf"(%va, %x) {fastmath = #arith.fastmath<none>} : ($v, $v) -> $v
        %b = "stable_mosaic.arith.constant"() {value = $(hexf(b)) : f32} : () -> f32
        %vb = "stable_mosaic.vector.broadcast"(%b) : (f32) -> $v
        %y = "stable_mosaic.arith.addf"(%ax, %vb) {fastmath = #arith.fastmath<none>} : ($v, $v) -> $v
        "stable_mosaic.tpu.vector_store"(%y, %arg2, %c0, %c0) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : ($v, $m, index, index) -> ()
        "stable_mosaic.func.return"() : () -> ()
      }) {dimension_semantics = [#tpu.dimension_semantics<arbitrary>], function_type = (i32, $m, $m) -> (), iteration_bounds = array<i64: $(R ÷ BR)>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "axpb", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: $BR, $C>}, {transform_indices = @transform_1, window_bounds = array<i64: $BR, $C>}]} : () -> ()
    $(transform_func("transform_0"))
    $(transform_func("transform_1"))
    }
    """
end

function write_bytecode(m::IR.Module)
    config = API.mlirBytecodeWriterConfigCreate()
    API.mlirBytecodeWriterConfigDesiredEmitVersion(config, 0)
    io = IOBuffer()
    callback = @cfunction(IR.print_callback, Cvoid, (API.MlirStringRef, Any))
    API.mlirOperationWriteBytecodeWithConfig(API.mlirModuleGetOperation(m), config, callback, Ref(io))
    API.mlirBytecodeWriterConfigDestroy(config)
    return take!(io)
end

"MLIR bytecode of a Mosaic module given as text, written by Reactant's MLIR"
function body_bytes(text)
    ctx = Reactant.ReactantContext()
    API.mlirContextSetAllowUnregisteredDialects(ctx, true)
    return write_bytecode(parse(IR.Module, text; context=ctx))
end

"StableHLO module calling the Mosaic kernel `body` on one (R, C) Float32 array, row-major as Pallas does"
function custom_call_module(body, R, C; kernel_name="axpb")
    config = "{\"custom_call_config\": {\"body\": \"$(base64encode(body))\", " *
             "\"serialization_format\": 1, \"needs_layout_passes\": true}}"
    t = "tensor<$(R)x$(C)xf32>"
    return """
    module {
      func.func @main(%arg0: $t) -> $t {
        %0 = stablehlo.custom_call @tpu_custom_call(%arg0) {api_version = 1 : i32, backend_config = "$(replace(config, "\"" => "\\22"))", kernel_name = "$kernel_name", operand_layouts = [dense<[1, 0]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : ($t) -> $t
        return %0 : $t
      }
    }
    """
end

struct MosaicKernel
    text::String
end
(k::MosaicKernel)(x) = Reactant.Ops.hlo_call(k.text, x)[1]

function serde_in_reactant(text)
    ctx = Reactant.ReactantContext()
    API.mlirContextSetAllowUnregisteredDialects(ctx, true)
    IR.activate(ctx)
    try
        m = parse(IR.Module, text; context=ctx)
        Reactant.Compiler.run_pass_pipeline!(m, "mosaic-serde{serialize=false}")
        return "yes"
    catch e
        return "no: " * first(split(sprint(showerror, e), '\n'))
    finally
        IR.deactivate(ctx)
    end
end

function main()
    Reactant.set_default_backend("tpu")
    println("Reactant ", pkgversion(Reactant), ", backend ",
            Reactant.XLA.platform_name(Reactant.XLA.default_backend()))
    R, C, BR = 4096, 128, 512
    x = reshape(Float32.(0:(R * C - 1)) ./ 1000, R, C)
    xr = Reactant.to_rarray(x)

    pallas = MosaicKernel(read(joinpath(STEP0, "ew_grid.stablehlo.mlir"), String))
    y_pallas = Array((@compile pallas(xr))(xr))
    println("Pallas kernel from JAX (a = 2, b = 1): max |y - (2x + 1)| = ", maximum(abs, y_pallas .- (2 .* x .+ 1)))

    for (a, b) in ((2.0f0, 1.0f0), (-0.75f0, 0.3f0))
        text = mosaic_axpb(R, C, BR, a, b)
        k = MosaicKernel(custom_call_module(body_bytes(text), R, C))
        y = Array((@compile k(xr))(xr))
        err = maximum(abs, y .- (a .* x .+ b))
        print("Julia-generated kernel (a = $a, b = $b): max |y - (a x + b)| = $err")
        a == 2 && b == 1 && print(", bit-identical to the Pallas kernel: ", y == y_pallas)
        println()
    end
    println("mosaic-serde pass available in Reactant: ", serde_in_reactant(mosaic_axpb(R, C, BR, 2.0f0, 1.0f0)))
end

main()
