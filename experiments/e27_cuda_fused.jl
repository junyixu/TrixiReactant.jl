# E27 (issue #12): the whole RK stage of the 3D Euler flux-differencing rhs! as one hand-written CUDA.jl
# kernel on an A100, for the same case as E17/E26 (P4est brick `elixir_euler_source_terms_nonperiodic.jl`,
# T^3 trees refined once, polydeg 3, LLF with max_abs_speed_naive, Kennedy-Gruber, Float32).
#
# One thread per node, EPB elements per thread block (threads (n, n, n * EPB)):
#   * u and the contravariant vectors of the element go to shared memory;
#   * volume: flux differencing from shared memory, two variants:
#       FullSweep  each node sums its own 3 x n two-point fluxes (every pair flux evaluated twice);
#       HalfSweep  every pair flux once: in round r the node at p computes the pair (p, p + r mod n), keeps
#                  its own term and hands the partner's term over through shared memory (one writer per
#                  receiver, so no atomics); rounds r = 1, ..., n / 2 cover all pairs. The zero diagonal of
#                  D_split is skipped (checked on the host);
#   * surface: on the 6 faces each face node takes the LLF flux between its own value and the neighbour's
#     node layer, read straight from global memory (neighbour table `nbr`, built from the element centres:
#     uniform Cartesian meshes only); domain boundary: Dirichlet values `initial_condition_convergence_test`;
#   * source term, -J^-1, and (optionally) the Carpenter-Kennedy stage update K' = a K + dt du, U' = U + b K'.
# The physics is Trixi's own functions (flux, surface flux, source, initial condition), so only the
# data movement is new.
#
# usage (TrixiDocker image, NVIDIA GPU): julia experiments/e27_cuda_fused.jl [T=32] [reps=50]
#   E27_EPB=1,2,4,8   elements per thread block to try
#   E27_VOL=full,half volume variants (FullSweep, HalfSweep)
#   E27_SURF=node     surface variants: node (each face node its own fluxes), coop (fluxes shared out)
#   E27_MAXREGS=0     register caps to try (0: none)
#   E27_PARTS=vsr     terms to compute (v volume, s surface, r source; for timing only, the errors are then meaningless)
using Trixi, CUDA, OrdinaryDiffEqLowStorageRK, Printf, StaticArrays
using Trixi: nelements, nnodes

const T = parse(Int, get(ARGS, 1, "32"))
const REPS = parse(Int, get(ARGS, 2, "50"))
# diagnostics: E27_PARTS (default "vsr") switches the volume (v), surface (s) and source (r) terms on
const PARTS = get(ENV, "E27_PARTS", "vsr")
const DO_VOL, DO_SURF, DO_SRC = occursin('v', PARTS), occursin('s', PARTS), occursin('r', PARTS)
println("device: ", CUDA.name(CUDA.device()), "  Trixi ", pkgversion(Trixi), "  CUDA.jl ", pkgversion(CUDA),
        "  trees ", T, "^3 refined once")

# Trixi's element/face ordering is irrelevant here: the neighbour is found from the element centre.
# Returns nbr[d, side, e] = neighbour element (side 1: lower face, side 2: upper face), 0 at the domain boundary.
function neighbour_table(xs, E, n)
    lo = Array(xs[:, 1, 1, 1, :])
    hi = Array(xs[:, n, n, n, :])
    h = hi .- lo
    all(h .≈ h[:, 1]) || error("non-uniform mesh: the neighbour table assumes equal element sizes")
    hd = h[:, 1]
    key(e) = ntuple(c -> round(Int, (lo[c, e] + hi[c, e]) / hd[c]), 3)     # 2 * centre / size: integer
    index = Dict(key(e) => e for e in 1:E)
    length(index) == E || error("duplicate element centres")
    nbr = zeros(Int32, 3, 2, E)
    for e in 1:E, d in 1:3, side in 0:1
        kk = key(e)
        nk = ntuple(c -> kk[c] + (c == d ? (side == 0 ? -2 : 2) : 0), 3)
        nbr[d, side + 1, e] = get(index, nk, 0)
    end
    return nbr
end

@inline pick(d, i, j, k) = d == 1 ? i : (d == 2 ? j : k)
@inline swap_index(d, ii, i, j, k) = d == 1 ? (ii, j, k) : (d == 2 ? (i, ii, k) : (i, j, ii))

@inline nodeu(su, i, j, k, s) = SVector{5, Float32}(su[1, i, j, k, s], su[2, i, j, k, s], su[3, i, j, k, s],
                                                     su[4, i, j, k, s], su[5, i, j, k, s])
@inline nodeja(sja, d, i, j, k, s) = SVector{3, Float32}(sja[d, 1, i, j, k, s], sja[d, 2, i, j, k, s],
                                                         sja[d, 3, i, j, k, s])

function fused_kernel!(out_u, out_k, u, ja, ij, xs, nbr, D, factor, eq, sf, t, dt, a, b, stage::Bool,
                       ::Val{N}, ::Val{EPB}, ::Val{HALF}, ::Val{COOP}) where {N, EPB, HALF, COOP}
    i = threadIdx().x
    j = threadIdx().y
    z = threadIdx().z
    k = (z - 1) % N + 1
    s = (z - 1) ÷ N + 1                              # element slot in this block
    e = (blockIdx().x - 1) * EPB + s
    su = CUDA.CuStaticSharedArray(Float32, (5, N, N, N, EPB))
    sja = CUDA.CuStaticSharedArray(Float32, (3, 3, N, N, N, EPB))
    @inbounds begin
        for v in 1:5
            su[v, i, j, k, s] = u[v, i, j, k, e]
        end
        for d in 1:3, c in 1:3
            sja[d, c, i, j, k, s] = ja[d, c, i, j, k, e]
        end
    end
    CUDA.sync_threads()

    @inbounds begin
        uN = nodeu(su, i, j, k, s)
        JN = (nodeja(sja, 1, i, j, k, s), nodeja(sja, 2, i, j, k, s), nodeja(sja, 3, i, j, k, s))
        xN = SVector{3, Float32}(xs[1, i, j, k, e], xs[2, i, j, k, e], xs[3, i, j, k, e])

        # volume: flux differencing, Kennedy-Gruber two-point fluxes from shared memory
        dV = zero(SVector{5, Float32})
        if !DO_VOL
        elseif HALF
            sbuf = CUDA.CuStaticSharedArray(Float32, (5, N, N, N, EPB))
            Base.Cartesian.@nexprs 3 d -> begin           # d is a literal: static tuple indices
                p = pick(d, i, j, k)
                for r in 1:(N ÷ 2)
                    q = mod1(p + r, N)
                    if 2r < N || p <= N ÷ 2                          # r = n / 2: each pair only once
                        i2, j2, k2 = swap_index(d, q, i, j, k)
                        f = Trixi.flux_kennedy_gruber(uN, nodeu(su, i2, j2, k2, s),
                                                      0.5f0 * (JN[d] + nodeja(sja, d, i2, j2, k2, s)), eq)
                        dV += D[p, q] * f
                        g = D[q, p] * f
                        for v in 1:5
                            sbuf[v, i2, j2, k2, s] = g[v]
                        end
                    end
                    CUDA.sync_threads()
                    if 2r < N || p > N ÷ 2
                        dV += nodeu(sbuf, i, j, k, s)
                    end
                    CUDA.sync_threads()
                end
            end
        else
            Base.Cartesian.@nexprs 3 d -> begin           # d is a literal: static tuple indices
                pd = pick(d, i, j, k)
                for ii in 1:N
                    i2, j2, k2 = swap_index(d, ii, i, j, k)
                    Javg = 0.5f0 * (JN[d] + nodeja(sja, d, i2, j2, k2, s))
                    dV += D[pd, ii] * Trixi.flux_kennedy_gruber(uN, nodeu(su, i2, j2, k2, s), Javg, eq)
                end
            end
        end

        # surface: LLF on each face this node lies on, own outward normal, neighbour (or Dirichlet) value
        dS = zero(SVector{5, Float32})
        if DO_SURF && COOP
            # the element's threads share its 6 n^2 face-node fluxes (instead of 0-3 per node, which a warp
            # waits for in full), store them in shared memory and each node then sums its own
            sF = CUDA.CuStaticSharedArray(Float32, (5, 6 * N * N, EPB))
            tl = i + N * (j - 1) + N * N * (k - 1)
            for f in tl:(N * N * N):(6 * N * N)
                fi = (f - 1) ÷ (N * N)                    # face 0..5: direction fi ÷ 2 + 1, side fi % 2
                fd, side = fi ÷ 2 + 1, fi % 2
                ab = (f - 1) % (N * N)
                fa, fb = ab % N + 1, ab ÷ N + 1
                pf = side == 0 ? 1 : N
                i1, j1, k1 = fd == 1 ? (pf, fa, fb) : (fd == 2 ? (fa, pf, fb) : (fa, fb, pf))
                uF = nodeu(su, i1, j1, k1, s)
                nrm = (side == 0 ? -1.0f0 : 1.0f0) * nodeja(sja, fd, i1, j1, k1, s)
                nb = nbr[fd, side + 1, e]
                if nb > 0
                    i2, j2, k2 = swap_index(fd, side == 0 ? N : 1, i1, j1, k1)
                    uo = nodeu(u, i2, j2, k2, nb)
                else
                    xF = SVector{3, Float32}(xs[1, i1, j1, k1, e], xs[2, i1, j1, k1, e], xs[3, i1, j1, k1, e])
                    uo = SVector{5, Float32}(Trixi.initial_condition_convergence_test(xF, t, eq))
                end
                g = factor * sf(uF, uo, nrm, eq)
                for v in 1:5
                    sF[v, f, s] = g[v]
                end
            end
            CUDA.sync_threads()
            Base.Cartesian.@nexprs 3 d -> begin
                pd = pick(d, i, j, k)
                fa, fb = d == 1 ? (j, k) : (d == 2 ? (i, k) : (i, j))
                if pd == 1 || pd == N
                    f = (2 * (d - 1) + (pd == 1 ? 0 : 1)) * N * N + (fb - 1) * N + fa
                    dS += SVector{5, Float32}(sF[1, f, s], sF[2, f, s], sF[3, f, s], sF[4, f, s], sF[5, f, s])
                end
            end
        end
        DO_SURF && !COOP && Base.Cartesian.@nexprs 3 d -> begin
            pd = pick(d, i, j, k)
            for side in 0:1
                if (side == 0 && pd == 1) || (side == 1 && pd == N)
                    nrm = (side == 0 ? -1.0f0 : 1.0f0) * JN[d]
                    nb = nbr[d, side + 1, e]
                    if nb > 0
                        i2, j2, k2 = swap_index(d, side == 0 ? N : 1, i, j, k)
                        uo = nodeu(u, i2, j2, k2, nb)
                    else
                        uo = SVector{5, Float32}(Trixi.initial_condition_convergence_test(xN, t, eq))
                    end
                    dS += factor * sf(uN, uo, nrm, eq)
                end
            end
        end

        src = DO_SRC ? SVector{5, Float32}(Trixi.source_terms_convergence_test(uN, xN, t, eq)) :
              zero(SVector{5, Float32})
        rhs = -ij[i, j, k, e] * (dV + dS) + src

        if stage
            kn = a * nodeu(out_k, i, j, k, e) + dt * rhs
            for v in 1:5
                out_k[v, i, j, k, e] = kn[v]
                out_u[v, i, j, k, e] = uN[v] + b * kn[v]
            end
        else
            for v in 1:5
                out_u[v, i, j, k, e] = rhs[v]
            end
        end
    end
    return nothing
end

# time of one call in ms: CUDA events around REPS calls after a warm-up
function gputime(f)
    f()
    CUDA.synchronize()
    return CUDA.@elapsed(for _ in 1:REPS
                             f()
                         end) / REPS * 1e3
end

function gpu_ode()
    solver = DGSEM(polydeg = 3, surface_flux = FluxLaxFriedrichs(max_abs_speed_naive),
                   volume_integral = VolumeIntegralFluxDifferencing(flux_kennedy_gruber))
    mod = Module()
    Base.eval(mod, :(using Trixi, CUDA, OrdinaryDiffEqLowStorageRK))
    redirect_stdout(devnull) do
        trixi_include(mod, joinpath(examples_dir(), "p4est_3d_dgsem", "elixir_euler_source_terms_nonperiodic.jl");
                      trees_per_dimension = (T, T, T), initial_refinement_level = 1, solver = solver,
                      sol = nothing, real_type = Float32, storage_type = CuArray)
    end
    return Base.invokelatest(getglobal, mod, :ode)
end

function main()
    ode = gpu_ode()
    semi = ode.p
    mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
    n = nnodes(dg)
    E = nelements(dg, cache)
    nv = nvariables(equations)
    println("elements ", E, "  nodes per dim ", n)

    t = 0.3f0
    dt, a, b = 1.0f-3, -0.5f0, 0.25f0
    u = copy(ode.u0)
    K = 0.1f0 .* u                                   # arbitrary register for the stage check
    du_ref = similar(u)
    ode.f(du_ref, u, semi, t)                        # Trixi's own (GPU) rhs!
    kref = a .* K .+ dt .* du_ref
    uref = u .+ b .* kref

    ja = cache.elements.contravariant_vectors       # (3, 3, n, n, n, E): Ja^d component c
    ij = cache.elements.inverse_jacobian            # (n, n, n, E)
    xs = cache.elements.node_coordinates            # (3, n, n, n, E)
    nbr = CuArray(neighbour_table(xs, E, n))
    Dh = Float32.(Array(dg.basis.derivative_split))
    maximum(abs, [Dh[p, p] for p in 1:n]) < 1.0f-5 || error("HalfSweep skips the diagonal of D_split, which is not zero")
    D = CuArray(Dh)
    factor = Float32(Array(dg.basis.inverse_weights)[1])
    sf = dg.surface_integral.surface_flux
    sh(x) = reshape(x, nv, n, n, n, E)
    U5 = sh(u)
    du, uo, ko = similar(u), similar(u), similar(u)

    rel(x, y) = maximum(abs, Array(x) .- Array(y)) / maximum(abs, Array(y))
    bytes_stage = 33 * 4 * n^3 * E      # stage reads u, K, Ja, J^-1, x and writes U', K' (33 Float32 per node)
    bytes_rhs = 23 * 4 * n^3 * E        # rhs! reads u, Ja, J^-1, x and writes du (23)

    t_trixi = gputime(() -> ode.f(du_ref, u, semi, t))
    @printf("rhs!     Trixi native CUDA (FD, HalfSweep)   %8.3f ms\n", t_trixi)
    println("CSV,what,volume,epb,elements,err_rhs,err_stage,ms_rhs,ms_stage")
    println("CSV,trixi,HalfSweep,,$E,,,", round(t_trixi, digits = 4), ",")
    flush(stdout)

    epbs = parse.(Int, split(get(ENV, "E27_EPB", "1,2,4,8"), ","))
    vols = split(get(ENV, "E27_VOL", "full,half"), ",")
    surfs = split(get(ENV, "E27_SURF", "node"), ",")
    maxregs = parse.(Int, split(get(ENV, "E27_MAXREGS", "0"), ","))
    println("parts ", PARTS, " (v volume, s surface, r source)")
    for vol in vols, surf in surfs, mr in maxregs, epb in epbs
        E % epb == 0 || continue
        half, coop = vol == "half", surf == "coop"
        name = (half ? "HalfSweep" : "FullSweep") * (coop ? "+coop" : "") * (mr > 0 ? "+r$mr" : "")
        try
            kern = @cuda launch = false maxregs = (mr > 0 ? mr : nothing) fused_kernel!(
                sh(du), sh(du), U5, ja, ij, xs, nbr, D, factor, equations, sf, t, dt, a, b, false,
                Val(n), Val(epb), Val(half), Val(coop))
            mem = CUDA.memory(kern)
            @printf("%-9s %d el/block: %d registers, local %d B, shared %d B\n", name, epb, CUDA.registers(kern),
                    mem.local, mem.shared)
            launch(out_u, out_k, stage) = kern(out_u, out_k, U5, ja, ij, xs, nbr, D, factor, equations, sf, t, dt,
                                               a, b, stage, Val(n), Val(epb), Val(half), Val(coop);
                                               threads = (n, n, n * epb), blocks = E ÷ epb)
            fill!(du, NaN32)
            launch(sh(du), sh(du), false)
            copyto!(ko, K)
            launch(sh(uo), sh(ko), true)
            CUDA.synchronize()
            err_rhs = rel(du, du_ref)
            err_stage = max(rel(ko, kref), rel(uo, uref))
            t_rhs = gputime(() -> launch(sh(du), sh(du), false))
            # the timed stages accumulate into ko (K' = a K' + dt du): only the time is used
            t_stage = gputime(() -> launch(sh(uo), sh(ko), true))
            @printf("%-9s %d el/block: rhs! %7.3f ms (%5.0f GB/s), stage %7.3f ms (%5.0f GB/s), RK step 5 x %7.3f ms; max rel. err rhs! %.1e, stage %.1e\n",
                    name, epb, t_rhs, bytes_rhs / t_rhs / 1e6, t_stage, bytes_stage / t_stage / 1e6, 5 * t_stage,
                    err_rhs, err_stage)
            println("CSV,fused$(PARTS == "vsr" ? "" : "_" * PARTS),$name,$epb,$E,", err_rhs, ",", err_stage, ",", round(t_rhs, digits = 4), ",",
                    round(t_stage, digits = 4))
        catch err
            println("$name $epb el/block: FAIL ", sprint(showerror, err)[1:min(end, 2000)])
        end
        flush(stdout)
    end
end

main()
