# E34 step 3 (K2): E23's flux-differencing volume term as a Mosaic kernel generated in Julia
# (mosaic_builder.jl), run on the TPU through Reactant, against JAX's Pallas kernel of step 0
# (fd_slab.stablehlo.mlir): results bit for bit, a Float64 reference for a few elements computed
# with the same Julia `prim`/`kg`, and times (median of 20 calls, each including the copies at
# program entry and exit). Also tries storing the arrays with the element index first ("elfirst",
# Julia shape (E, n, n, n, c)) and transposing them inside the program, to see whether that removes
# the layout copies at program entry and exit (Reactant.jl#3925, question 3).
#
# usage: JULIA_PROJECT=<env with Reactant> julia step3_k2.jl STEP0_DIR [OUTDIR]

using Reactant
using Base64
using Printf
using Random
using Statistics
const MLIR = Reactant.MLIR
const API = MLIR.API
const IR = MLIR.IR

include(joinpath(@__DIR__, "mosaic_builder.jl"))

const STEP0 = ARGS[1]
const OUT = length(ARGS) >= 2 ? ARGS[2] : "."
const N, B, E = 4, 512, 262144

function write_bytecode(m::IR.Module)
    config = API.mlirBytecodeWriterConfigCreate()
    API.mlirBytecodeWriterConfigDesiredEmitVersion(config, 0)
    io = IOBuffer()
    callback = @cfunction(IR.print_callback, Cvoid, (API.MlirStringRef, Any))
    API.mlirOperationWriteBytecodeWithConfig(API.mlirModuleGetOperation(m), config, callback, Ref(io))
    API.mlirBytecodeWriterConfigDestroy(config)
    return take!(io)
end

function body_bytes(text)
    ctx = Reactant.ReactantContext()
    API.mlirContextSetAllowUnregisteredDialects(ctx, true)
    return write_bytecode(parse(IR.Module, text; context=ctx))
end

"StableHLO module calling the kernel on D_split (n, n), u (5, n, n, n, E), Ja (9, n, n, n, E), row-major"
function custom_call_module_fd(body; kernel_name="fd_julia")
    config = "{\"custom_call_config\": {\"body\": \"$(base64encode(body))\", " *
             "\"serialization_format\": 1, \"needs_layout_passes\": true}}"
    tds = "tensor<$(N)x$(N)xf32>"
    t(c) = "tensor<$(c)x$(N)x$(N)x$(N)x$(E)xf32>"
    rm2 = "dense<[1, 0]> : tensor<2xindex>"
    rm5 = "dense<[4, 3, 2, 1, 0]> : tensor<5xindex>"
    return """
    module {
      func.func @main(%arg0: $tds, %arg1: $(t(5)), %arg2: $(t(9))) -> $(t(5)) {
        %0 = stablehlo.custom_call @tpu_custom_call(%arg0, %arg1, %arg2) {api_version = 1 : i32, backend_config = "$(replace(config, "\"" => "\\22"))", kernel_name = "$kernel_name", operand_layouts = [$rm2, $rm5, $rm5], result_layouts = [$rm5]} : ($tds, $(t(5)), $(t(9))) -> $(t(5))
        return %0 : $(t(5))
      }
    }
    """
end

struct FDKernel
    text::String
end
(k::FDKernel)(ds, u, ja) = Reactant.Ops.hlo_call(k.text, ds, u, ja)[1]

"the same kernel on arrays stored with the element index first, Julia shape (E, n, n, n, c)"
struct FDKernelElFirst
    text::String
end
function (k::FDKernelElFirst)(ds, ut, jat)
    m = Reactant.TracedUtils.materialize_traced_array
    p = (5, 4, 3, 2, 1)
    V = Reactant.Ops.hlo_call(k.text, ds, m(permutedims(ut, p)), m(permutedims(jat, p)))[1]
    return permutedims(V, p)
end

function lgl_dsplit()
    x = [-1.0, -1 / sqrt(5), 1 / sqrt(5), 1.0]
    w = [1 / prod(x[j] - x[k] for k in 1:N if k != j) for j in 1:N]
    D = zeros(N, N)
    for i in 1:N
        for j in 1:N
            i != j && (D[i, j] = w[j] / w[i] / (x[i] - x[j]))
        end
        D[i, i] = -sum(D[i, :])
    end
    q = [1 / 6, 5 / 6, 5 / 6, 1 / 6]
    Ds = 2 .* D
    Ds[1, 1] += 1 / q[1]
    Ds[N, N] -= 1 / q[N]
    return Float32.(Ds)
end

"random states as in e23_pallas_fd.py's `inputs` (different random numbers)"
function inputs(E; seed=1)
    rng = Xoshiro(seed)
    shape = (N, N, N, E)
    rho = 1 .+ 0.2 .* rand(rng, shape...)
    v = [0.3 .* (rand(rng, shape...) .- 0.5) for _ in 1:3]
    p = 1 .+ 0.2 .* rand(rng, shape...)
    u = Array{Float32}(undef, 5, shape...)
    u[1, :, :, :, :] .= rho
    for m in 1:3
        u[1 + m, :, :, :, :] .= rho .* v[m]
    end
    u[5, :, :, :, :] .= p ./ (GAMMA - 1) .+ 0.5 .* rho .* (v[1] .^ 2 .+ v[2] .^ 2 .+ v[3] .^ 2)
    ja = Array{Float32}(undef, 9, shape...)
    for c in 1:9
        ja[c, :, :, :, :] .= 0.01 .* (rand(rng, shape...) .- 0.5)
    end
    for d in 0:2
        ja[4d + 1, :, :, :, :] .+= 1 / 64      # diagonal of Ja, (h/2)^2 for h = 1/4
    end
    return u, ja
end

"Float64 volume term of element e, with the same `prim` and `kg` that build the kernel"
function reference(ds, u, ja, e)
    a = [prim(Float64.(u[:, i, j, k, e])) for i in 1:N, j in 1:N, k in 1:N]
    V = zeros(5, N, N, N)
    for k in 1:N, j in 1:N, i in 1:N
        node = (i, j, k)
        for d in 1:3, ii in 1:N
            ii == node[d] && continue
            partner = Base.setindex(node, ii, d)
            nrm = ntuple(c -> 0.5 * (Float64(ja[3(d - 1) + c, node..., e]) +
                                     Float64(ja[3(d - 1) + c, partner..., e])), 3)
            f = kg(a[node...], a[partner...], nrm...)
            for v in 1:5
                V[v, node...] += Float64(ds[node[d], ii]) * f[v]
            end
        end
    end
    return V
end

function timeit(f, args...; reps=20)
    f(args...)
    ts = map(1:reps) do _
        t0 = time_ns()
        f(args...)
        (time_ns() - t0) / 1e6
    end
    return median(ts)
end

function op_counts(text)
    c = Dict{String,Int}()
    for m in eachmatch(r"\"stable_mosaic\.([a-z_]+\.[a-z_]+)\"", text)
        c[m[1]] = get(c, m[1], 0) + 1
    end
    return join(("$k×$v" for (k, v) in sort(collect(c))), ", ")
end

function main()
    Reactant.set_default_backend("tpu")
    println("Reactant ", pkgversion(Reactant), ", backend ",
            Reactant.XLA.platform_name(Reactant.XLA.default_backend()), ", E = $E, B = $B")
    text = fd_kernel_text(N, B, E)
    write(joinpath(OUT, "fd_julia.mosaic_serialized.mlir"), text)
    println("Julia-generated kernel ops: ", op_counts(text))
    pallas_serialized = joinpath(STEP0, "fd_slab.mosaic_serialized.mlir")
    isfile(pallas_serialized) && println("Pallas kernel ops:          ", op_counts(read(pallas_serialized, String)))
    body = body_bytes(text)
    println("body: ", length(body), " bytes of bytecode")

    kj = FDKernel(custom_call_module_fd(body))
    kp = FDKernel(read(joinpath(STEP0, "fd_slab.stablehlo.mlir"), String))
    ds = lgl_dsplit()
    u, ja = inputs(E)
    dsr, ur, jar = Reactant.to_rarray(ds), Reactant.to_rarray(u), Reactant.to_rarray(ja)

    tcj = @elapsed (fj = @compile sync = true kj(dsr, ur, jar))
    tcp = @elapsed (fp = @compile sync = true kp(dsr, ur, jar))
    @printf("compile: Julia-generated %.1f s, Pallas %.1f s\n", tcj, tcp)
    Vj = Array(fj(dsr, ur, jar))
    Vp = Array(fp(dsr, ur, jar))
    scale = maximum(abs, Vp)
    @printf("Julia-generated vs Pallas: bit-identical %s, max |diff| / max |V| = %.2e\n",
            Vj == Vp, maximum(abs, Vj .- Vp) / scale)
    for e in (1, 2, 777, E ÷ 2, E)
        Vr = reference(ds, u, ja, e)
        @printf("  element %6d: max |V - V_Float64| / max |V_Float64|: Julia-generated %.1e, Pallas %.1e\n", e,
                maximum(abs, Vj[:, :, :, :, e] .- Vr) / maximum(abs, Vr),
                maximum(abs, Vp[:, :, :, :, e] .- Vr) / maximum(abs, Vr))
    end

    tj = timeit(fj, dsr, ur, jar)
    tp = timeit(fp, dsr, ur, jar)
    @printf("time per call (natural layout, incl. entry/exit copies): Julia-generated %.3f ms, Pallas %.3f ms\n", tj, tp)

    # element index first: (E, n, n, n, c) in Julia is the row-major (c, n, n, n, E) the kernel reads
    p = (5, 4, 3, 2, 1)
    utr, jatr = Reactant.to_rarray(permutedims(u, p)), Reactant.to_rarray(permutedims(ja, p))
    kje, kpe = FDKernelElFirst(kj.text), FDKernelElFirst(kp.text)
    fje = @compile sync = true kje(dsr, utr, jatr)
    fpe = @compile sync = true kpe(dsr, utr, jatr)
    Vje = Array(fje(dsr, utr, jatr))
    @printf("elfirst: same result as natural layout: %s\n", permutedims(Vje, p) == Vj)
    tje = timeit(fje, dsr, utr, jatr)
    tpe = timeit(fpe, dsr, utr, jatr)
    @printf("time per call (elfirst): Julia-generated %.3f ms, Pallas %.3f ms\n", tje, tpe)
    bytes_min = 4 * (5 + 9 + 5) * N^3 * E
    @printf("minimal traffic %.2f GB: %.0f GB/s at the fastest time\n", bytes_min / 1e9,
            bytes_min / minimum((tj, tp, tje, tpe)) / 1e6)
    @printf("CSV,e34_k2,%d,%d,%s,%.4f,%.4f,%.4f,%.4f\n", E, B, Vj == Vp, tj, tp, tje, tpe)
end

main()
