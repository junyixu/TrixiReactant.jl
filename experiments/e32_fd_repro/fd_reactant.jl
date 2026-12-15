# Minimal repro, Reactant side: the same 3D flux-differencing volume term as fd_jax.py, line for line
# (compressible Euler, Kennedy-Gruber two-point flux, curved-element metric terms, n = 4, Float32).
#
# Arrays: one per variable. LAYOUT "elfirst" (default): Julia shape (E, n, n, n), so the element
# index is fastest in memory, the same physical layout as the row-major (n, n, n, E) arrays in JAX.
# LAYOUT "ellast": Julia shape (n, n, n, E), the natural Julia order.
#
# usage: julia fd_reactant.jl [E] [elfirst|ellast] [hlo_out.txt]

using Reactant
using Printf
using Statistics

const N = 4
const GAMMA = 1.4f0
const E = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 262144
const LAYOUT = length(ARGS) >= 2 ? ARGS[2] : "elfirst"
const HLO_OUT = length(ARGS) >= 3 ? ARGS[3] : ""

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

# smooth test data, a function of the 1-based logical indices (same in Python)
val(c, i, j, k, e) = sin(0.37 * c + 1.3 * i + 2.1 * j + 2.9 * k + 0.001 * e)

# array dimension of node direction d
ndim(d) = LAYOUT == "elfirst" ? d + 1 : d

function inputs()
    logical(f) = [f(i, j, k, e) for i in 1:N, j in 1:N, k in 1:N, e in 1:E]
    rho = logical((i, j, k, e) -> 1 + 0.1 * val(1, i, j, k, e))
    v = [logical((i, j, k, e) -> 0.1 * val(1 + m, i, j, k, e)) for m in 1:3]
    p = logical((i, j, k, e) -> 1 + 0.1 * val(5, i, j, k, e))
    u = (rho, rho .* v[1], rho .* v[2], rho .* v[3],
         p ./ (GAMMA - 1) .+ 0.5 .* rho .* (v[1] .^ 2 .+ v[2] .^ 2 .+ v[3] .^ 2))
    ja = Tuple(logical((i, j, k, e) -> 0.01 * val(10 + 3 * (d - 1) + jj, i, j, k, e) + (jj == d ? 1 / 64 : 0.0))
               for d in 1:3 for jj in 1:3)
    store(x) = LAYOUT == "elfirst" ? Float32.(permutedims(x, (4, 1, 2, 3))) : Float32.(x)
    return lgl_dsplit(), map(store, u), map(store, ja)
end

# node i (kept as size 1) of node direction d
function nodeslice(x, d, i)
    D = ndim(d)
    return x[ntuple(k -> k == D ? (i:i) : Colon(), 4)...]
end

# column ii of D_split, shaped to broadcast along node direction d
col(ds, ii, d) = reshape(ds[:, ii], ntuple(k -> k == ndim(d) ? N : 1, 4))

function prim(u)
    rho = u[1]
    v1, v2, v3 = u[2] ./ rho, u[3] ./ rho, u[4] ./ rho
    p = (GAMMA - 1) .* (u[5] .- 0.5f0 .* (u[2] .* v1 .+ u[3] .* v2 .+ u[4] .* v3))
    return (rho, v1, v2, v3, p, u[5] ./ rho)
end

function kg(a, b, n1, n2, n3)
    rho = 0.5f0 .* (a[1] .+ b[1])
    v1, v2, v3 = 0.5f0 .* (a[2] .+ b[2]), 0.5f0 .* (a[3] .+ b[3]), 0.5f0 .* (a[4] .+ b[4])
    p = 0.5f0 .* (a[5] .+ b[5])
    e = 0.5f0 .* (a[6] .+ b[6])
    vn = v1 .* n1 .+ v2 .* n2 .+ v3 .* n3
    f1 = rho .* vn
    return (f1, f1 .* v1 .+ p .* n1, f1 .* v2 .+ p .* n2, f1 .* v3 .+ p .* n3, f1 .* e .+ p .* vn)
end

function fd_volume(ds, u, ja)
    a = prim(u)
    acc = nothing
    for d in 1:3, ii in 1:N
        b = map(x -> nodeslice(x, d, ii), a)
        nrm = ntuple(j -> 0.5f0 .* (ja[3 * (d - 1) + j] .+ nodeslice(ja[3 * (d - 1) + j], d, ii)), 3)
        f = kg(a, b, nrm...)
        c = col(ds, ii, d)
        t = map(fk -> c .* fk, f)
        acc = acc === nothing ? t : map(+, acc, t)
    end
    return acc
end

function main()
    println("Reactant ", pkgversion(Reactant), ", Julia ", VERSION, ", backend ",
            Reactant.XLA.platform_name(Reactant.XLA.default_backend()), ", layout ", LAYOUT)
    ds, u, ja = inputs()
    dsr, ur, jar = Reactant.to_rarray(ds), map(Reactant.to_rarray, u), map(Reactant.to_rarray, ja)
    tc = @elapsed (f = @compile sync = true fd_volume(dsr, ur, jar))
    V = f(dsr, ur, jar)
    ts = map(1:20) do _
        t0 = time_ns()
        f(dsr, ur, jar)
        (time_ns() - t0) / 1e6
    end
    tm = median(ts)
    bytes_min = 4 * (5 + 9 + 5) * N^3 * E
    @printf("E = %d: compile %.1f s, run %.3f ms (median of 20), %.0f GB/s for the minimal traffic (read u, Ja; write V once)\n",
            E, tc, tm, bytes_min / tm / 1e6)
    for c in 1:5
        x = Float64.(Array(V[c]))
        @printf("  V[%d]: sum|V| = %.6e, max|V| = %.6e\n", c, sum(abs, x), maximum(abs, x))
    end
    if !isempty(HLO_OUT)
        hlo = @code_xla fd_volume(dsr, ur, jar)
        open(io -> print(io, hlo), HLO_OUT, "w")
        println("wrote ", HLO_OUT)
    end
    @printf("CSV,reactant,%s,%s,%d,%.2f,%.4f\n", pkgversion(Reactant), LAYOUT, E, tc, tm)
end

main()
