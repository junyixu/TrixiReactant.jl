# E12: DGSEM on a 3D (and, since E16, 2D) P4estMesh as array operations (the array route approved
# on 2026-10-13).
# Unlike E7/E9 (Cartesian, neighbours by slicing), this takes any conforming P4estMesh from a
# Trixi semidiscretization: curved elements (contravariant vectors, inverse Jacobian from
# Trixi's cache), unstructured connectivity, Dirichlet boundaries. The physics is Trixi's own:
# fluxes, two-point volume fluxes, boundary values and source terms are Trixi's pointwise
# functions, applied node by node by broadcasting over arrays (Reactant traces the scalar
# function once). The DG operators are array operations:
#   volume   weak form (derivative_hat along each node dimension of the contravariant fluxes) or
#            flux differencing (all node pairs along each dimension, averaged metric terms)
#   surface  per element face ("slot", 6 per element): own face values by slicing; the
#            neighbour's face values by ONE gather of whole faces (all variables, n×n nodes)
#            from [all faces; Dirichlet boundary values], then one of the 8 face orientations;
#            the numerical flux per slot with the outward normal of Trixi's primary element.
#            Each interface flux is thus evaluated from both sides (no scatter needed).
# Mortars (static nonconforming meshes, E18): a small element face takes the L2 projection of the
# large face as its neighbour; a large face gets -4 sum (reverse projection) of the 4 mortar fluxes,
# recomputed on the large side. State: one (n, n, n, nelements) array per variable; Trixi's element order.
# Cases (as in test/test_cuda_3d.jl, plus a curved unstructured mesh):
#   cart<T>   p4est_3d_dgsem/elixir_euler_source_terms_nonperiodic.jl with T×T×T trees (8T³ elements)
#   hohq      p4est_3d_dgsem/elixir_euler_source_terms_nonperiodic_hohqmesh.jl (curved, polydeg 4)
#   adv<T>    p4est_3d_dgsem/elixir_advection_basic.jl (periodic) with T×T×T trees (default 4, as the elixir)
#   mhd       p4est_3d_dgsem/elixir_mhd_alfven_wave_combined_fluxes_nonperiodic.jl (GLM-MHD, combined
#             conservative + nonconservative fluxes, flux differencing only, c_h set every time step)
# nonconforming meshes (E18, mortars; gather path only, conservative fluxes):
#   advnc     p4est_3d_dgsem/elixir_advection_nonconforming.jl (periodic, one corner refined)
#   advamr<T> p4est_3d_dgsem/elixir_advection_amr.jl (E21: AMR every 5 steps, levels 4-6; to t = T, default 0.3)
# shock capturing (E22, volume integral `sc`: Hennemann-Gassner blending of flux differencing and
# first-order subcell finite volumes; gather path only):
#   sedov<T>  p4est_3d_dgsem/elixir_euler_sedov.jl, tspan (0, 0.3) as Trixi's test (polydeg 5, T×T×T trees,
#             default 4 = 64 elements); volume `fd` replaces shock capturing by plain flux differencing
#   blastamr<T> p4est_3d_dgsem/elixir_euler_weak_blast_wave_amr.jl (shock capturing + AMR every step, task
#             `amr`), to t = T, default 0.025 as Trixi's test
#   eulernc   p4est_3d_dgsem/elixir_euler_source_terms_nonconforming_unstructured_curved.jl
# 2D (E16, the GPU tests of test/test_cuda_2d.jl; gather path, `faces` since E20, `trees` since E29):
#   adv2d<T>    p4est_2d_dgsem/elixir_advection_basic.jl with T×T trees (default 8, periodic)
#   euler2d<T>  p4est_2d_dgsem/elixir_euler_source_terms.jl with T×T trees (default 16, periodic)
#   mhd2d       p4est_2d_dgsem/elixir_mhd_alfven_wave_combined_fluxes_nonperiodic.jl
# 2D curved unstructured meshes (the "flag" mesh from an Abaqus file, curved by a transfinite mapping,
# Dirichlet boundaries; gather path):
#   advflag     p4est_2d_dgsem/elixir_advection_unstructured_flag.jl
#   advflag_L   (E29) the same, initial refinement level L instead of 2 (24 trees, 24·4^L elements)
#   advbflag_L  (E29) the same geometry and boundary values on a 4×6 brick of trees refined L times:
#               the same element count with structured connectivity (`faces` applies)
#   advmlflag_L (E30) advflag_L with the 12 trees of smallest centre x refined once more (trees of two
#               levels, mortars between trees only); advmlbflag_L the same on the 4×6 brick
#   advlrflag_L (E30) advflag_L with the half x < 1/2 of every tree refined once more (local refinement
#               inside the trees, mortars in every tree; gather path only); advlrbflag_L on the brick
#               (all four: 24 (4^L + 4^(L+1)) / 2 elements, Dirichlet, weak form)
#   advcube_L   (E31, 3D) p4est_3d_dgsem/elixir_advection_unstructured_curved.jl (68 unstructured trees, curved)
#               refined L times (68·8^L elements); advbcube_L the same mapping on a 4×4×4 brick (64·8^L)
#   advmlcube_L / advlrcube_L (E31) as E30's ml / lr in 3D (CFL 0.6, gather path only); advmlbcube_L,
#               advlrbcube_L on the brick
#   eulerflag[_L] p4est_2d_dgsem/elixir_euler_source_terms_nonconforming_unstructured_flag.jl without its
#               corner refinement (conforming), initial refinement level L (default 1, as the elixir)
# 2D nonconforming meshes, shock capturing and AMR (gather path; references from Trixi's default CPU path):
#   eulerflagnc p4est_2d_dgsem/elixir_euler_source_terms_nonconforming_unstructured_flag.jl (flag mesh, one
#               corner refined: mortars)
#   advnc2d     p4est_2d_dgsem/elixir_advection_nonconforming_flag.jl (3×2 trees, curved, periodic, mortars)
#   sedov2d     p4est_2d_dgsem/elixir_euler_sedov.jl, tspan (0, 0.3) as Trixi's test (shock capturing)
#   blastamr2d<T> p4est_2d_dgsem/elixir_euler_weak_blast_wave_amr.jl (shock capturing + AMR every 5 steps,
#               task `amr`), to t = T, default 0.1 as Trixi's test
#   advamrflag<T> p4est_2d_dgsem/elixir_advection_amr_unstructured_flag.jl (AMR on the curved unstructured
#               flag mesh, Dirichlet), to t = T, default 10 as the elixir and Trixi's test
# Tasks:
#   check [cases] [volumes]                rhs! vs Trixi's rhs! (Float64 reference on the CPU)
#   bench [cases] [volumes] [RealT]        time per rhs! / RK step, compile times
#   profile [case] [volumes]               `Reactant.@profile` of one rhs! + optimized XLA HLO in logs/
#   run [cases] [volumes] [loops]          (E14) the whole simulation in Float32 (E14_REALT=Float64 for a
#                                          rounding check) as the elixir runs it:
#                                          Carpenter-Kennedy RK, time step from the CFL number like
#                                          Trixi's `StepsizeCallback`, l2/linf from Trixi's own
#                                          `calc_error_norms`, compared with the GPU tests' reference
#                                          values and a Trixi CPU run; loops = host (one compiled step
#                                          per call) and/or trace (`@trace while` over all steps)
#   loops [cases] [volumes]                (E14) time per RK step with a fixed dt: traced loop versus
#                                          host loops calling a compiled step / stage / rhs!
#   amr [cases] [volumes]                  (E21) an AMR elixir: Trixi's AMRCallback adapts mesh and solution
#                                          on the CPU, the steps run on the device with every mesh array
#                                          padded to a capacity, so adapting needs no recompile
#                                          (E21_GROW: capacity / current size, default 2)
#   shard [cases] [volumes] [chips]        (E24) one rhs! with the arrays split over several chips (brick
#                                          path, E12_OPTS=faces), e.g. chips = 1,4
# E12_ABLATE=nogather replaces the neighbour gather by the own faces (wrong results; measures
# what the gather costs).
# usage (TrixiDocker image): julia experiments/e12_p4est_array.jl <tpu|gpu|cpu> <task> [args...]
using Reactant, Trixi, Printf, LinearAlgebra, StaticArrays, Serialization
using Trixi: nnodes, nvariables, nelements, indices2direction, get_normal_direction,
             index_to_start_step_3d, surface_indices

const BACKEND = get(ARGS, 1, "tpu")
const TASK = get(ARGS, 2, "check")
# E24 on several hosts (e.g. v5litepod-16): E24_DIST=1 on every worker, Reactant with the IFRT runtime
# (`xla_runtime = "IFRT"` preference); the workers are found from the TPU VM metadata
const DIST = get(ENV, "E24_DIST", "") == "1"
DIST && Reactant.Distributed.initialize()
const MESH2D = get(ENV, "E24_MESH", "") == "2d"
Reactant.set_default_backend(BACKEND)
arg(i, default) = get(ARGS, i + 2, default)
parse_list(s) = split(s, ',')
# an environment variable, or the default when it is unset or empty
env(k, default) = (v = get(ENV, k, ""); isempty(v) ? default : v)
const ABLATE = env("E12_ABLATE", "")
# optimizations (cumulative steps, see notes/2026-10-15-e12-p4est-array.md):
#   dim     derivative along a node dimension as n slice terms instead of transpose + matmul
#   fdloop  flux differencing as a sum over ii of D_split[:, ii] .* f(u, u_ii) (no node-pair arrays)
#   an      Trixi's pointwise functions run ONCE on whole arrays (array-valued numbers `AN`) and
#           return all components, instead of one broadcast per component
#   step    RK stages use the rhs! result directly (no `dU` buffer carried through the time loop),
#           so its last operations can fuse with the stage update
#   trees   uniformly refined meshes: every tree is an (m, m, m) block of elements, state
#           (n, n, n, m, m, m, ntrees); faces inside a tree from slices as with `faces`, faces between
#           trees by ONE gather of whole tree faces ((n m)^2 nodes x all variables per index) plus the
#           tree face's orientation; works for unstructured meshes (overrides `faces`)
#           2D (E29); E30: trees of different (uniform) levels, mortars on the tree faces between levels
#           (chosen automatically when the 2D mesh has more than one level)
#   pallas  (E23) flux differencing by a Pallas TPU kernel (file E23_PALLAS_MLIR, see e23_pallas_fd.py)
#   fused   (E26, with `faces`) the whole rhs! as one Pallas TPU kernel: volume, surface, Dirichlet values,
#           source terms, Jacobian (file E26_FUSED_MLIR, see e26_pallas_fused.py; Euler 3D, Kennedy-Gruber,
#           `FluxLaxFriedrichs(max_abs_speed_naive)`, the convergence test of the `cart` cases)
#   fusedrk (E26, with `faces`) every RK stage as one Pallas kernel: rhs! and the stage update
#           (file E26_FUSEDRK_MLIR, `e26_pallas_fused.py lower ... stage`)
#           2D (E28): the same two options with kernels from e28_pallas_fused2d.py (Euler 2D, periodic,
#           the `euler2d` cases)
#   faces   brick-shaped meshes (all face orientations the identity, 2D or 3D, periodic directions
#           allowed): elements in a global (Nx, Ny(, Nz)) order found from the face connectivity, state
#           (n, n(, n), Nx, Ny(, Nz)), face fluxes straight from slices, boundary faces and the periodic
#           wrap-around added by padding (no gather, no concatenation)
const OPTS = Set(split(env("E12_OPTS", ""), ','; keepempty = false))
has(o) = o in OPTS
optstr() = isempty(OPTS) ? "base" : join(sort(collect(OPTS)), "+")

# Trixi's wave speed estimates call `norm(normal_direction)` on an SVector of traced scalars;
# Reactant's overlay of `norm` sends any array holding traced values to an XLA dot product,
# which fails for an SVector, so give its fallback a method for static vectors
Reactant.TracedLinearAlgebra.overloaded_norm(v::StaticVector, p::Real = 2) =
    p == 2 ? sqrt(sum(abs2, v)) : sum(x -> abs(x)^p, v)^(1 / p)
# the same for `dot` (the advection flux: dot(advection_velocity, normal_direction)), real numbers only
Reactant.TracedLinearAlgebra.overloaded_dot(x::StaticVector, y::StaticVector) = sum(x .* y)
# and for `map` (Trixi's `@muladd` turns `x - advection_velocity * t` in the advection equation's
# exact solution, a Dirichlet boundary value, into `muladd` on SVectors, which StaticArrays maps)
Reactant.TracedRArrayOverrides.overloaded_map(f, x::StaticVector, xs::StaticVector...) =
    SVector(map(f, Tuple(x), map(Tuple, xs)...))
# Trixi's `x_trans_periodic_2d` (the 2D advection Gaussian, a Dirichlet boundary value) subtracts two
# comparisons; Reactant's arithmetic on traced Bools fails to compile ("raise_triton_custom_call"),
# so subtract them as integers
Base.:-(x::Reactant.TracedRNumber{Bool}, y::Reactant.TracedRNumber{Bool}) = ifelse(x, 1, 0) - ifelse(y, 1, 0)
# Trixi's own `sqrt`/`log` (NaN for negative arguments, which XLA's give anyway) are defined
# for `Real`, and a traced scalar is not one
Trixi.sqrt(x::Reactant.TracedRNumber) = Base.sqrt(x)
Trixi.log(x::Reactant.TracedRNumber) = Base.log(x)
# Trixi's logarithmic means and its HLL flux decide an `if` on the values; a traced value cannot,
# so evaluate both sides and select with `ifelse`, as Trixi's own SIMD methods of the means do
const TR = Reactant.TracedRNumber
function Trixi.ln_mean(x::TR, y::TR)
    RealT = Reactant.unwrapped_eltype(x)
    f2 = (x * (x - 2 * y) + y * y) / (x * (x + 2 * y) + y * y)
    return ifelse(f2 < RealT(1.0e-4),
                  (x + y) / @evalpoly(f2, RealT(2), RealT(2 / 3), RealT(2 / 5), RealT(2 / 7)),
                  (y - x) / Base.log(y / x))
end
function Trixi.inv_ln_mean(x::TR, y::TR)
    RealT = Reactant.unwrapped_eltype(x)
    f2 = (x * (x - 2 * y) + y * y) / (x * (x + 2 * y) + y * y)
    return ifelse(f2 < RealT(1.0e-4),
                  @evalpoly(f2, RealT(2), RealT(2 / 3), RealT(2 / 5), RealT(2 / 7)) / (x + y),
                  Base.log(y / x) / (y - x))
end
function (numflux::Trixi.FluxHLL)(u_ll::SVector{N, <:TR}, u_rr::SVector{N, <:TR}, normal_direction::AbstractVector,
                                  equations) where {N}
    λ_min, λ_max = numflux.min_max_speed(u_ll, u_rr, normal_direction, equations)
    f_ll = flux(u_ll, normal_direction, equations)
    f_rr = flux(u_rr, normal_direction, equations)
    inv_λ = inv(λ_max - λ_min)
    f_mid = (λ_max * inv_λ) * f_ll - (λ_min * inv_λ) * f_rr + (λ_min * λ_max * inv_λ) * (u_rr - u_ll)
    left = (λ_min >= 0) & (λ_max >= 0)
    right = (λ_max <= 0) & (λ_min <= 0)
    return map((a, b, c) -> ifelse(left, a, ifelse(right, b, c)), f_ll, f_rr, f_mid)
end

# ---------------------------------------------------------------- cases
ex(e) = joinpath(examples_dir(), "p4est_3d_dgsem", e)
ex2(e) = joinpath(examples_dir(), "p4est_2d_dgsem", e)
volume_integral(vol) = vol == "weak" ? VolumeIntegralWeakForm() :
                       VolumeIntegralFluxDifferencing(flux_kennedy_gruber)
# the 2D flag elixirs' mesh file, downloaded outside the (read-only) examples directory
flag_mesh() = Trixi.download("https://gist.githubusercontent.com/efaulhaber/63ff2ea224409e55ee8423b3a33e316a/raw/7db58af7446d1479753ae718930741c47a3b79b7/square_unstructured_2.inp",
                             joinpath(tempdir(), "square_unstructured_2.inp"))
# the flag elixirs' geometry (their `faces` and transfinite mapping), for a brick of trees (E29)
function flag_mapping()
    faces = (s -> SVector(-1.0, s - 1.0), s -> SVector(1.0, s + 1.0),
             s -> SVector(s, -1.0 + sin(0.5 * pi * s)), s -> SVector(s, 1.0 + sin(0.5 * pi * s)))
    Trixi.validate_faces(faces)
    return Trixi.transfinite_mapping(faces)
end
# p4est refinement callback that refines nothing: a nonconforming elixir's mesh without its refinement
noref_p4est(p4est, which_tree, quadrant) = Cint(0)
# E30: refine once more (non-recursively) either whole trees (REFINE_TREES, 0-based p4est tree ids)
# or, in every tree, the quadrants in the half x < 1/2 of the tree's reference square (REFINE_HALF)
const REFINE_TREES = Ref(Set{Int}())
const REFINE_HALF = Ref(false)
function refine_sel_p4est(p4est::Ptr{Trixi.p4est_t}, which_tree::Trixi.p4est_topidx_t,
                          quadrant::Ptr{Trixi.p4est_quadrant_t})
    q = unsafe_load(quadrant)
    REFINE_HALF[] && return Cint(q.x < (1 << (Trixi.P4EST_MAXLEVEL - 1)))
    return Cint(Int(which_tree) in REFINE_TREES[])
end
# E30 meshes on the flag geometry: level L everywhere, then half of the domain one level finer:
#   kind "ml" (several levels): the 12 of 24 trees with the smallest centre x refined whole (mortars
#             between trees only; each tree stays a uniform block)
#   kind "lr" (local refinement): the half x < 1/2 of every tree refined (mortars inside every tree)
# Both have 24 (4^L + 4^(L+1)) / 2 elements, on the unstructured (Abaqus) and on the brick mesh.
function flag_mesh_refined(brick, L, kind)
    mesh = brick ? P4estMesh((4, 6); polydeg = 3, mapping = flag_mapping(), periodicity = false,
                             initial_refinement_level = L) :
           P4estMesh{2}(flag_mesh(); polydeg = 3, mapping = flag_mapping(), initial_refinement_level = L)
    if kind == "ml"
        X = mesh.tree_node_coordinates
        cx = [sum(X[1, :, :, t]) / length(X[1, :, :, t]) for t in axes(X, 4)]
        REFINE_TREES[], REFINE_HALF[] = Set(sortperm(cx)[1:(length(cx) ÷ 2)] .- 1), false
    else
        REFINE_TREES[], REFINE_HALF[] = Set{Int}(), true
    end
    fn = @cfunction(refine_sel_p4est, Cint, (Ptr{Trixi.p4est_t}, Trixi.p4est_topidx_t, Ptr{Trixi.p4est_quadrant_t}))
    Trixi.refine_p4est!(mesh.p4est, false, fn, C_NULL)
    return mesh
end

# E31: the 3D counterpart, p4est_3d_dgsem/elixir_advection_unstructured_curved.jl: an Abaqus cube
# [-1, 1]^3 of 68 unstructured trees, curved by the elixir's mapping (applied to the straight trees);
# the "structured" mesh is the same mapping on a 4×4×4 brick of trees (64 trees: 68 has no brick shape)
cube_mesh() = Trixi.download("https://gist.githubusercontent.com/efaulhaber/d45c8ac1e248618885fa7cc31a50ab40/raw/37fba24890ab37cfa49c39eae98b44faf4502882/cube_unstructured_1.inp",
                             joinpath(tempdir(), "cube_unstructured_1.inp"))
function cube_mapping(xi, eta, zeta)   # copied from the elixir
    y = eta + 1 / 6 * (cos(1.5 * pi * (2 * xi - 3) / 3) * cos(0.5 * pi * (2 * eta - 3) / 3) *
                       cos(0.5 * pi * (2 * zeta - 3) / 3))
    x = xi + 1 / 6 * (cos(0.5 * pi * (2 * xi - 3) / 3) * cos(2 * pi * (2 * y - 3) / 3) *
                      cos(0.5 * pi * (2 * zeta - 3) / 3))
    z = zeta + 1 / 6 * (cos(0.5 * pi * (2 * x - 3) / 3) * cos(pi * (2 * y - 3) / 3) *
                        cos(0.5 * pi * (2 * zeta - 3) / 3))
    return SVector(x, y, z)
end
function refine_sel_p8est(p8est::Ptr{Trixi.p8est_t}, which_tree::Trixi.p4est_topidx_t,
                          quadrant::Ptr{Trixi.p8est_quadrant_t})
    q = unsafe_load(quadrant)
    REFINE_HALF[] && return Cint(q.x < (1 << (Trixi.P8EST_MAXLEVEL - 1)))
    return Cint(Int(which_tree) in REFINE_TREES[])
end
# level L everywhere; kind "ml": the half of the trees with the smallest centre x one level finer
# (mortars between trees), "lr": the half x < 1/2 of every tree's reference cube (mortars in every tree)
function cube_mesh_refined(brick, L, kind)
    mesh = brick ? P4estMesh((4, 4, 4); polydeg = 3, mapping = cube_mapping, periodicity = false,
                             initial_refinement_level = L) :
           P4estMesh{3}(cube_mesh(); polydeg = 3, mapping = cube_mapping, initial_refinement_level = L)
    isempty(kind) && return mesh
    if kind == "ml"
        X = mesh.tree_node_coordinates
        cx = [sum(X[1, :, :, :, t]) / length(X[1, :, :, :, t]) for t in axes(X, 5)]
        REFINE_TREES[], REFINE_HALF[] = Set(sortperm(cx)[1:(length(cx) ÷ 2)] .- 1), false
    else
        REFINE_TREES[], REFINE_HALF[] = Set{Int}(), true
    end
    fn = @cfunction(refine_sel_p8est, Cint, (Ptr{Trixi.p8est_t}, Trixi.p4est_topidx_t, Ptr{Trixi.p8est_quadrant_t}))
    Trixi.refine_p4est!(mesh.p4est, false, fn, C_NULL)
    return mesh
end
function case_elixir(case, vol)
    if startswith(case, "cart")
        # cart<T> (T×T×T trees), cart<A>x<B>x<C>, optionally _<L>: initial refinement level L (default 1)
        spec, level = occursin('_', case) ? (split(case[5:end], '_')[1], parse(Int, split(case, '_')[2])) :
                      (case[5:end], 1)
        T = occursin('x', spec) ? Tuple(parse.(Int, split(spec, 'x'))) : ntuple(_ -> parse(Int, spec), 3)
        return ex("elixir_euler_source_terms_nonperiodic.jl"),
               (; trees_per_dimension = T, initial_refinement_level = level, volume_integral = volume_integral(vol))
    elseif startswith(case, "hohq")   # hohq or hohq_<L> (refined L times)
        level = occursin('_', case) ? parse(Int, split(case, '_')[2]) : 0
        file = Trixi.download("https://gist.githubusercontent.com/andrewwinters5000/11461efbfb02c42e06aca338b3d0b645/raw/81deeb1ebc4945952c30af5bb75fe222a18d975c/abaqus_half_circle_3d.inp",
                              joinpath(tempdir(), "abaqus_half_circle_3d.inp"))
        return ex("elixir_euler_source_terms_nonperiodic_hohqmesh.jl"),
               (; mesh = P4estMesh{3}(file; initial_refinement_level = level),
                solver = DGSEM(polydeg = 4, surface_flux = FluxLaxFriedrichs(max_abs_speed_naive),
                               volume_integral = volume_integral(vol)))
    elseif case == "sedov2d"
        vol == "sc" || error("the 2D Sedov case has a shock-capturing volume integral only")
        return ex2("elixir_euler_sedov.jl"), (; tspan = (0.0, 0.3))
    elseif startswith(case, "sedov")    # E22; sedov<T>: T×T×T trees (the elixir: 4); `fd`: flux differencing only
        T = length(case) > 5 ? parse(Int, case[6:end]) : 4
        kw = (; tspan = (0.0, 0.3), trees_per_dimension = (T, T, T))
        vol == "sc" && return ex("elixir_euler_sedov.jl"), kw
        vol == "fd" || error("the Sedov case has `sc` or `fd` volume integrals")
        return ex("elixir_euler_sedov.jl"),
               merge(kw, (; solver = DGSEM(polydeg = 5, surface_flux = FluxLaxFriedrichs(max_abs_speed_naive),
                                           volume_integral = VolumeIntegralFluxDifferencing(flux_ranocha))))
    elseif startswith(case, "blastamr2d")
        vol == "sc" || error("the blast wave case has a shock-capturing volume integral only")
        return ex2("elixir_euler_weak_blast_wave_amr.jl"),
               (; tspan = (0.0, length(case) > 10 ? parse(Float64, case[11:end]) : 0.1))
    elseif startswith(case, "advamrflag")
        vol == "weak" || error("the advection case has a weak form volume integral only")
        return ex2("elixir_advection_amr_unstructured_flag.jl"),
               (; mesh_file = flag_mesh(), tspan = (0.0, length(case) > 10 ? parse(Float64, case[11:end]) : 10.0))
    elseif startswith(case, "blastamr") # E21 + E22; to t = 0.025 as Trixi's test (AMR every step), blastamr<T>: to t = T
        vol == "sc" || error("the blast wave case has a shock-capturing volume integral only")
        return ex("elixir_euler_weak_blast_wave_amr.jl"),
               (; tspan = (0.0, length(case) > 8 ? parse(Float64, case[9:end]) : 0.025))
    elseif startswith(case, "advamr")   # E21; advamr<T>: run to t = T instead of the elixir's 0.3
        vol == "weak" || error("the advection case has a weak form volume integral only")
        return ex("elixir_advection_amr.jl"), length(case) > 6 ? (; tspan = (0.0, parse(Float64, case[7:end]))) : (;)
    elseif case == "advnc"
        vol == "weak" || error("the advection case has a weak form volume integral only")
        return ex("elixir_advection_nonconforming.jl"), (;)
    elseif case == "eulernc"
        return ex("elixir_euler_source_terms_nonconforming_unstructured_curved.jl"),
               (; solver = DGSEM(polydeg = 4, surface_flux = FluxLaxFriedrichs(max_abs_speed_naive),
                                 volume_integral = volume_integral(vol)))
    elseif occursin(r"^adv(ml|lr)?b?cube_\d+$", case)
        # E31 (3D E29/E30): advcube_L, advbcube_L (uniform), advmlcube_L, advmlbcube_L, advlrcube_L, advlrbcube_L
        vol == "weak" || error("the advection case has a weak form volume integral only")
        kind = startswith(case, "advml") ? "ml" : startswith(case, "advlr") ? "lr" : ""
        brick = occursin("bcube", case)
        L = parse(Int, split(case, '_')[2])
        bc = BoundaryConditionDirichlet(initial_condition_convergence_test)
        bcs = brick ? (; x_neg = bc, x_pos = bc, y_neg = bc, y_pos = bc, z_neg = bc, z_pos = bc) : (; all = bc)
        kw = (; mesh_file = cube_mesh(), mesh = cube_mesh_refined(brick, L, kind), boundary_conditions = bcs)
        # with mortars: half the elixir's CFL 1.2, as E30 had to for the flag mesh (Trixi 0.7 vs 1.4)
        isempty(kind) || (kw = merge(kw, (; stepsize_callback = StepsizeCallback(cfl = 0.6))))
        return ex("elixir_advection_unstructured_curved.jl"), kw
    elseif occursin(r"^adv(ml|lr)b?flag_\d+$", case)   # E30: advmlflag_L, advmlbflag_L, advlrflag_L, advlrbflag_L
        vol == "weak" || error("the advection case has a weak form volume integral only")
        kind, brick, L = case[4:5], case[6] == 'b', parse(Int, split(case, '_')[2])
        bc = BoundaryConditionDirichlet(initial_condition_convergence_test)
        bcs = brick ? (; x_neg = bc, x_pos = bc, y_neg = bc, y_pos = bc) : (; all = bc)
        return ex2("elixir_advection_unstructured_flag.jl"),
               (; mesh_file = flag_mesh(), mesh = flag_mesh_refined(brick, L, kind), boundary_conditions = bcs,
                # CFL 1.4 of the conforming elixir is too close to the limit with mortars (Float32 runs
                # drift from Trixi's Float64 by up to 100% in linf); 0.7 as Trixi's mortar flag elixir
                # elixir_advection_amr_unstructured_flag.jl
                stepsize_callback = StepsizeCallback(cfl = 0.7))
    elseif case == "advflag"
        vol == "weak" || error("the advection case has a weak form volume integral only")
        return ex2("elixir_advection_unstructured_flag.jl"), (; mesh_file = flag_mesh())
    elseif startswith(case, "advflag_")   # E29: the unstructured flag mesh (24 trees) refined L times
        vol == "weak" || error("the advection case has a weak form volume integral only")
        return ex2("elixir_advection_unstructured_flag.jl"),
               (; mesh_file = flag_mesh(), initial_refinement_level = parse(Int, case[9:end]))
    elseif startswith(case, "advbflag")   # E29: the same geometry as a 4×6 brick of trees, refined L times
        vol == "weak" || error("the advection case has a weak form volume integral only")
        level = occursin('_', case) ? parse(Int, split(case, '_')[2]) : 2
        bc = BoundaryConditionDirichlet(initial_condition_convergence_test)
        return ex2("elixir_advection_unstructured_flag.jl"),
               (; mesh_file = flag_mesh(),
                mesh = P4estMesh((4, 6); polydeg = 3, mapping = flag_mapping(), periodicity = false,
                                 initial_refinement_level = level),
                boundary_conditions = (; x_neg = bc, x_pos = bc, y_neg = bc, y_pos = bc))
    elseif case == "eulerflagnc"
        return ex2("elixir_euler_source_terms_nonconforming_unstructured_flag.jl"),
               (; mesh_file = flag_mesh(),
                solver = DGSEM(polydeg = 3, surface_flux = FluxLaxFriedrichs(max_abs_speed_naive),
                               volume_integral = volume_integral(vol)))
    elseif case == "advnc2d"
        vol == "weak" || error("the advection case has a weak form volume integral only")
        return ex2("elixir_advection_nonconforming_flag.jl"), (;)
    elseif startswith(case, "eulerflag")
        level = occursin('_', case) ? parse(Int, split(case, '_')[2]) : 1
        noref = @cfunction(noref_p4est, Cint, (Ptr{Trixi.p4est_t}, Ptr{Trixi.p4est_topidx_t}, Ptr{Trixi.p4est_quadrant_t}))
        return ex2("elixir_euler_source_terms_nonconforming_unstructured_flag.jl"),
               (; mesh_file = flag_mesh(), initial_refinement_level = level, refine_fn_c = noref,
                solver = DGSEM(polydeg = 3, surface_flux = FluxLaxFriedrichs(max_abs_speed_naive),
                               volume_integral = volume_integral(vol)))
    elseif startswith(case, "adv2d")
        vol == "weak" || error("the advection case has a weak form volume integral only")
        T = length(case) > 5 ? parse(Int, case[6:end]) : 8
        return ex2("elixir_advection_basic.jl"), (; trees_per_dimension = (T, T))
    elseif startswith(case, "adv")    # adv<T>: T×T×T trees, refined once (the elixir: T = 4)
        vol == "weak" || error("the advection case has a weak form volume integral only")
        T = length(case) > 3 ? parse(Int, case[4:end]) : 4
        return ex("elixir_advection_basic.jl"), (; trees_per_dimension = (T, T, T))
    elseif case == "mhd"
        vol == "fd" || error("the MHD case has a flux differencing volume integral only")
        return ex("elixir_mhd_alfven_wave_combined_fluxes_nonperiodic.jl"), (;)
    elseif startswith(case, "euler2d")
        T = length(case) > 7 ? parse(Int, case[8:end]) : 16
        return ex2("elixir_euler_source_terms.jl"),
               (; trees_per_dimension = (T, T),
                solver = DGSEM(polydeg = 3, surface_flux = FluxLaxFriedrichs(max_abs_speed_naive),
                               volume_integral = volume_integral(vol)))
    elseif case == "mhd2d"
        vol == "fd" || error("the MHD case has a flux differencing volume integral only")
        return ex2("elixir_mhd_alfven_wave_combined_fluxes_nonperiodic.jl"), (;)
    end
    error("unknown case $case")
end

# Float64 semidiscretization on the CPU, as the elixir sets it up (no time integration); also
# the module the elixir ran in (its `stepsize_callback`, `tspan`)
function trixi_setup(case, vol)
    path, kw = case_elixir(case, vol)
    mod = Module()
    Base.eval(mod, :(using Trixi, OrdinaryDiffEqLowStorageRK))
    redirect_stdout(devnull) do
        trixi_include(mod, path; sol = nothing, kw...)
    end
    return Base.invokelatest(getglobal, mod, :ode), mod
end
trixi_ode(case, vol) = first(trixi_setup(case, vol))

# Trixi's own run of the elixir on the CPU (KA CPU backend) in RealT, without output files:
# l2/linf of its AnalysisCallback and the number of time steps
function trixi_solve(case, vol, RealT)
    path, kw = case_elixir(case, vol)
    src = read(path, String)
    RealT === Float64 || occursin("real_type =", src) || return nothing   # elixir has no `real_type` to set
    quiet = Dict(k => Trixi.TrivialCallback() for k in (:save_solution, :save_restart) if occursin("$k =", src))
    mod = Module()
    Base.eval(mod, :(using Trixi, OrdinaryDiffEqLowStorageRK))
    tsolve = @elapsed redirect_stdout(devnull) do
        rt = occursin("real_type =", src) ? (; real_type = RealT) : (;)
    trixi_include(mod, path; rt..., quiet..., kw...)
    end
    sol = Base.invokelatest(getglobal, mod, :sol)
    errs = Base.invokelatest(Base.invokelatest(getglobal, mod, :analysis_callback), sol)
    s = sol.prob.p
    return (; l2 = Float64.(errs.l2), linf = Float64.(errs.linf), nsteps = sol.stats.naccept, tsolve,
            nelements = nelements(s.solver, s.cache))
end

# Trixi's rhs! (`ode.f`) at the exact solution at time t; arrays (NV, n, n, n, nelements)
function trixi_rhs(ode, t)
    semi = ode.p
    u = Trixi.compute_coefficients(t, semi)
    du = similar(u)
    ode.f(du, u, semi, t)
    # `wrap_array` is an `unsafe_wrap`: keep the vectors alive while copying
    return GC.@preserve du u (copy(Trixi.wrap_array(du, semi)), copy(Trixi.wrap_array(u, semi)))
end

# the same equations with parameters of type RealT, so Float32 runs stay in Float32
# (`similar(equations, RealT)` is the rule `trixi_adapt` uses)
real_equations(eq::CompressibleEulerEquations3D, RealT) = CompressibleEulerEquations3D(RealT(eq.gamma))
real_equations(eq::CompressibleEulerEquations2D, RealT) = CompressibleEulerEquations2D(RealT(eq.gamma))
real_equations(eq, RealT) = similar(eq, RealT)

# ---------------------------------------------------------------- mesh → arrays (CPU, once)
# Volume node of face `d` (Trixi's direction 1..6 = -x, +x, -y, +y, -z, +z) at the surface
# indices (l, m) used by Trixi's `surface_flux_values` and `calc_surface_integral!`.
face_node(d, l, m, n) = d == 1 ? (1, l, m) : d == 2 ? (n, l, m) : d == 3 ? (l, 1, m) :
                        d == 4 ? (l, n, m) : d == 5 ? (l, m, 1) : (l, m, n)

# the 8 ways the n×n nodes of two faces can be matched: neighbour value at (l, m) is the
# neighbour face's node ORIENTS[o](l, m, n)
const ORIENTS = ((l, m, n) -> (l, m), (l, m, n) -> (m, l), (l, m, n) -> (n + 1 - l, m),
                 (l, m, n) -> (l, n + 1 - m), (l, m, n) -> (n + 1 - l, n + 1 - m),
                 (l, m, n) -> (m, n + 1 - l), (l, m, n) -> (n + 1 - m, l),
                 (l, m, n) -> (n + 1 - m, n + 1 - l))

rev(G::Array, dims) = reverse(G; dims)
rev(G, dims) = Reactant.Ops.reverse(Reactant.TracedUtils.materialize_traced_array(G); dimensions = collect(dims))
tr12(G) = permutedims(G, (2, 1, 3, 4))
# out[l, m, :, :] = G[ORIENTS[o](l, m, n)..., :, :]
orient(G, o) = o == 1 ? G : o == 2 ? tr12(G) : o == 3 ? rev(G, (1,)) : o == 4 ? rev(G, (2,)) :
               o == 5 ? rev(G, (1, 2)) : o == 6 ? rev(tr12(G), (1,)) : o == 7 ? rev(tr12(G), (2,)) :
               rev(tr12(G), (1, 2))

function orient_code(map_lm, n)
    for (o, f) in enumerate(ORIENTS)
        all(map_lm[l, m] == f(l, m, n) for l in 1:n, m in 1:n) && return o
    end
    error("face matching is not one of the 8 orientations")
end

# node positions visited by Trixi's "delayed indexing" loops for an index tuple, in loop order
function visited_nodes(indices, n)
    s = map(ix -> index_to_start_step_3d(ix, 1:n), indices)
    pos = [s[1][1], s[2][1], s[3][1]]
    out = Matrix{NTuple{3, Int}}(undef, n, n)
    for j in 1:n
        for i in 1:n
            out[i, j] = Tuple(pos)
            pos .+= (s[1][2], s[2][2], s[3][2])
        end
        pos .+= (s[1][3], s[2][3], s[3][3])
    end
    return out
end

function visited_surface(surface_idx, n)
    s = map(ix -> index_to_start_step_3d(ix, 1:n), surface_idx)
    pos = [s[1][1], s[2][1]]
    out = Matrix{NTuple{2, Int}}(undef, n, n)
    for j in 1:n
        for i in 1:n
            out[i, j] = Tuple(pos)
            pos .+= (s[1][2], s[2][2])
        end
        pos .+= (s[1][3], s[2][3])
    end
    return out
end

function mesh_arrays(semi; mortars = false)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    mortars || @assert size(cache.mortars.neighbor_ids, 2) == 0 "mortars are supported on the gather path only"
    n, E = nnodes(solver), nelements(solver, cache)
    Ja = cache.elements.contravariant_vectors           # Ja[j, i, ...]: component j of Ja^i
    X = cache.elements.node_coordinates
    S = 6 * E
    slot(d, e) = d + 6 * (e - 1)
    src = zeros(Int, S)          # gather source of each slot: a slot, or S + boundary block
    code = zeros(Int, S)         # orientation of the neighbour face
    nrm = zeros(3, n, n, S)      # outward normal (Trixi's primary element) at the slot nodes
    @unpack neighbor_ids, node_indices = cache.interfaces
    for f in axes(neighbor_ids, 2)
        ep, es = neighbor_ids[1, f], neighbor_ids[2, f]
        pidx, sidx = node_indices[1, f], node_indices[2, f]
        dp, ds = indices2direction(pidx), indices2direction(sidx)
        pvol, svol = visited_nodes(pidx, n), visited_nodes(sidx, n)
        ssurf = visited_surface(surface_indices(sidx), n)
        inv_map = Matrix{NTuple{2, Int}}(undef, n, n)
        for j in 1:n, i in 1:n
            # interface node (i, j) = primary surface node (i, j) = secondary surface node ssurf[i, j]
            @assert pvol[i, j] == face_node(dp, i, j, n)
            @assert svol[i, j] == face_node(ds, ssurf[i, j]..., n)
            normal = get_normal_direction(dp, Ja, pvol[i, j]..., ep)
            nrm[:, i, j, slot(dp, ep)] .= normal
            nrm[:, ssurf[i, j]..., slot(ds, es)] .= .-normal
            inv_map[ssurf[i, j]...] = (i, j)
        end
        src[slot(dp, ep)], code[slot(dp, ep)] = slot(ds, es), orient_code(ssurf, n)
        src[slot(ds, es)], code[slot(ds, es)] = slot(dp, ep), orient_code(inv_map, n)
    end
    # boundaries, grouped by boundary condition (Dirichlet only)
    bgroups = []
    nb = 0
    bcs = semi.boundary_conditions
    groups = bcs isa Trixi.UnstructuredSortedBoundaryTypes ?
             zip(bcs.boundary_condition_types, bcs.boundary_indices) :
             bcs isa BoundaryConditionDirichlet ? ((bcs, 1:length(cache.boundaries.neighbor_ids)),) : ()
    begin
        for (bc, ids) in groups
            @assert bc isa BoundaryConditionDirichlet "only Dirichlet boundaries are supported, got $(typeof(bc))"
            xb = zeros(3, n, n, length(ids))
            for (k, b) in enumerate(ids)
                e, idx = cache.boundaries.neighbor_ids[b], cache.boundaries.node_indices[b]
                d = indices2direction(idx)
                vol = visited_nodes(idx, n)
                for j in 1:n, i in 1:n
                    @assert vol[i, j] == face_node(d, i, j, n)
                    nrm[:, i, j, slot(d, e)] .= get_normal_direction(d, Ja, vol[i, j]..., e)
                    xb[:, i, j, k] .= X[:, vol[i, j]..., e]
                end
                src[slot(d, e)], code[slot(d, e)] = S + nb + k, 1
            end
            push!(bgroups, (; fn = bc.boundary_value_function, xb))
            nb += length(ids)
        end
    end
    # mortars: the 4 small faces of each in mortar order (Trixi's positions 1-4, the small faces'
    # own surface order), the large face and its orientation against the mortar's node order
    mort = nothing
    M = size(cache.mortars.neighbor_ids, 2)
    if M > 0
        Trixi.have_nonconservative_terms(equations) isa Trixi.True &&
            error("mortars with nonconservative terms are not supported")
        msmall, mlarge, mcode, minv = zeros(Int, 4, M), zeros(Int, M), zeros(Int, M), zeros(Int, M)
        for mo in 1:M
            sidx, lidx = cache.mortars.node_indices[1, mo], cache.mortars.node_indices[2, mo]
            dsm, dl = indices2direction(sidx), indices2direction(lidx)
            svol = visited_nodes(sidx, n)
            for pos in 1:4
                e = cache.mortars.neighbor_ids[pos, mo]
                for j in 1:n, i in 1:n
                    @assert svol[i, j] == face_node(dsm, i, j, n)
                    nrm[:, i, j, slot(dsm, e)] .= get_normal_direction(dsm, Ja, svol[i, j]..., e)
                end
                msmall[pos, mo] = slot(dsm, e)
            end
            eL = cache.mortars.neighbor_ids[5, mo]
            lvol = visited_nodes(lidx, n)
            lsurf = visited_surface(surface_indices(lidx), n)     # mortar node -> large surface node
            inv_map = Matrix{NTuple{2, Int}}(undef, n, n)
            for j in 1:n, i in 1:n
                @assert lvol[i, j] == face_node(dl, lsurf[i, j]..., n)
                nrm[:, lsurf[i, j]..., slot(dl, eL)] .= get_normal_direction(dl, Ja, lvol[i, j]..., eL)
                inv_map[lsurf[i, j]...] = (i, j)
            end
            mlarge[mo], mcode[mo], minv[mo] = slot(dl, eL), orient_code(lsurf, n), orient_code(inv_map, n)
        end
        # small faces read their neighbour values from an extra block after the boundary values;
        # the large faces' pointwise flux is replaced afterwards (src: themselves)
        for (k, sl) in enumerate(vec(msmall))
            src[sl], code[sl] = S + nb + k, 1
        end
        for sl in mlarge
            src[sl], code[sl] = sl, 1
        end
        mort = (; M, msmall, mlarge, mcode, minv)
    end
    @assert all(>(0), src) "some element faces are neither interfaces nor boundaries"
    return (; n, E, S, nb, src, code, nrm, bgroups, mesh, equations, solver, cache,
            ninterfaces = size(neighbor_ids, 2), mort)
end

# ---------------------------------------------------------------- arrays for the rhs!
# Static settings of the rhs!. The equations and orientation codes are type parameters: a
# traced loop (`@trace for`) would otherwise trace the numbers in them. The equations are stored
# as their type and field values (`EqSpec`): Reactant prints method signatures in a world where
# StaticArrays' methods are unknown, so an SVector (the advection velocity) must not appear in a
# type parameter. GLM-MHD: EQ has the cleaning speed c_h = 0 and CH the same equations with
# c_h = 1 (see `pw`); otherwise CH is Nothing.
struct Config{EQ, OR, VOL, SF, VF, ST, BF, CH}
    surface_flux::SF
    volume_flux::VF
    source_terms::ST
    boundary_fns::BF      # one boundary value function per Dirichlet group
end
struct EqSpec{T, V} end
plainfield(v) = v isa StaticArray ? Tuple(v) : v
eqspec(eq) = EqSpec{typeof(eq), ntuple(i -> plainfield(getfield(eq, i)), fieldcount(typeof(eq)))}
@generated rebuild(::Type{T}, vals) where {T} =
    Expr(:new, T, (:(convert(fieldtype(T, $i), vals[$i])) for i in 1:fieldcount(T))...)
fromspec(::Type{EqSpec{T, V}}) where {T, V} = rebuild(T, V)
with_ch(eq, v) = rebuild(typeof(eq), ntuple(i -> fieldname(typeof(eq), i) === :c_h ? v : getfield(eq, i),
                                            fieldcount(typeof(eq))))
equations(::Config{EQ}) where {EQ} = fromspec(EQ)
orients(::Config{EQ, OR}) where {EQ, OR} = OR   # orientation codes other than the identity that occur
glm_eq1(::Config{EQ, OR, VOL, SF, VF, ST, BF, CH}) where {EQ, OR, VOL, SF, VF, ST, BF, CH} =
    CH === Nothing ? nothing : fromspec(CH)

# Combined conservative + nonconservative fluxes (MHD) return (flux into the left element, into
# the right one). Every element face ("slot") takes the left part with its own state as u_ll and
# its own outward normal; Trixi gives the secondary element -flux_right(u_primary, u_secondary, n),
# which is the same (flux_left(u_rr, u_ll, -n) = -flux_right(u_ll, u_rr, n)) up to rounding.
# The volume integral uses the left part only, as Trixi's GPU kernels do.
struct LeftPart{F}; f::F; end
(l::LeftPart)(args...) = l.f(args...)[1]
function left_part(f, eq)
    f === nothing && return nothing
    Trixi.have_nonconservative_terms(eq) isa Trixi.True || return f
    Trixi.combine_conservative_and_nonconservative_fluxes(f, eq) isa Trixi.True ||
        error("nonconservative terms are supported as combined fluxes only")
    return LeftPart(f)
end

function make_config(eq, orients, vol, surface_flux, volume_flux, source_terms, bfns)
    sf, vf = left_part(surface_flux, eq), left_part(volume_flux, eq)
    glm = hasfield(typeof(eq), :c_h)
    EQ = eqspec(glm ? with_ch(eq, 0) : eq)
    CH = glm ? eqspec(with_ch(eq, 1)) : Nothing
    return Config{EQ, orients, Symbol(vol), typeof(sf), typeof(vf), typeof(source_terms), typeof(bfns), CH}(sf, vf,
                                                                                                          source_terms,
                                                                                                          bfns)
end

function setup(semi, vol, RealT)
    m = mesh_arrays(semi; mortars = true)
    return setup_core(m, semi, vol, RealT, Tuple(o for o in 2:8 if o in m.code))
end

# the arrays of the gather path for mesh arrays m; `orients`: the face orientation codes the rhs!
# handles (a superset of those in m.code)
function setup_core(m, semi, vol, RealT, orients)
    @unpack n, E, S, solver, cache = m
    basis = solver.basis
    Ja = cache.elements.contravariant_vectors
    unit(d, i) = (v = zeros(RealT, ntuple(k -> k == d ? n : 1, 4)); v[ntuple(k -> k == d ? i : 1, 4)...] = 1; v)
    ds(d) = reshape(RealT.(basis.derivative_split), ntuple(k -> k == d || k == d + 1 ? n : 1, 5))
    issubset(Tuple(o for o in 2:8 if o in m.code), orients) || error("face orientations outside $orients")
    p = (; Ja = ntuple(i -> ntuple(j -> RealT.(Ja[j, i, :, :, :, :]), 3), 3),
         invJ = RealT.(cache.elements.inverse_jacobian),
         X = ntuple(j -> RealT.(cache.elements.node_coordinates[j, :, :, :, :]), 3),
         Xb = Tuple(ntuple(j -> RealT.(g.xb[j, :, :, :]), 3) for g in m.bgroups),
         N = ntuple(j -> RealT.(m.nrm[j, :, :, :]), 3),
         src = Int32.(m.src),
         masks = Tuple(reshape(m.code .== o, 1, 1, 1, S) for o in orients),
         dhat = RealT.(basis.derivative_hat), ds = ntuple(ds, 3), dsplit = RealT.(basis.derivative_split),
         e1 = ntuple(d -> unit(d, 1), 3), en = ntuple(d -> unit(d, n), 3),
         factor = RealT(basis.inverse_weights[1]))
    m.mort === nothing || (p = merge(p, (; mort = mortar_arrays(m, solver.mortar, RealT))))
    vol == "sc" && (p = merge(p, (; sc = sc_arrays(m, solver, RealT))))
    surface_flux = solver.surface_integral.surface_flux
    volume_flux = vol == "weak" ? nothing : vol == "sc" ? solver.volume_integral.volume_integral_default.volume_flux :
                  solver.volume_integral.volume_flux
    bfns = Tuple(g.fn for g in m.bgroups)
    cfg = make_config(real_equations(m.equations, RealT), orients, vol, surface_flux, volume_flux,
                      semi.source_terms, bfns)
    return p, cfg, m
end

# ---------------------------------------------------------------- E22: shock capturing
# Trixi's `VolumeIntegralShockCapturingHG`: per element a blending factor α from the modal energy of
# an indicator variable (`IndicatorHennemannGassner`, smoothed over neighbouring elements), and the
# volume term (1 - α) flux differencing + α first-order finite volumes on the LGL subcells, with the
# subcell interface normals Trixi precomputes (`cache.normal_vectors`). α near 0 counts as 0 (pure
# DG), as in Trixi. Arrays: subcell normals, the neighbours of each element (interfaces and mortars,
# padded with E + 1, which reads α = 0), the inverse Legendre Vandermonde matrix.
function sc_arrays(m, solver, RealT; K = nothing, Ecap = m.E)
    vi = solver.volume_integral
    ind = vi.indicator
    nvs = m.cache.normal_vectors
    ND = ndims(m.mesh)
    nvd = ND == 2 ? (nvs.normal_vectors_1, nvs.normal_vectors_2) :
          (nvs.normal_vectors_1, nvs.normal_vectors_2, nvs.normal_vectors_3)
    nv = ntuple(d -> ntuple(j -> padlast(RealT.(selectdim(nvd[d], 1, j)), Ecap), ND), ND)
    nb = [Int[] for _ in 1:(m.E)]
    ids = m.cache.interfaces.neighbor_ids
    for f in axes(ids, 2)
        push!(nb[ids[1, f]], ids[2, f])
        push!(nb[ids[2, f]], ids[1, f])
    end
    mids = m.cache.mortars.neighbor_ids
    np = size(mids, 1) - 1                                # small elements per mortar, then the large one
    for mo in axes(mids, 2), k in 1:np
        push!(nb[mids[k, mo]], mids[np + 1, mo])
        push!(nb[mids[np + 1, mo]], mids[k, mo])
    end
    Kn = something(K, maximum(length, nb; init = 1))
    maximum(length, nb; init = 0) <= Kn || error("more than $Kn neighbours")
    tab = fill(Ecap + 1, Kn, Ecap)
    for e in 1:(m.E), (k, x) in enumerate(nb[e])
        tab[k, e] = x
    end
    n = nnodes(solver)
    threshold = 0.5f0 * 10^(RealT(-1.8) * n^RealT(0.25))
    o = RealT(0.0001)
    return (; fv = vi.volume_integral_blend_low_order.volume_flux_fv, var = ind.variable,
            prm = Val((RealT(ind.alpha_max), RealT(ind.alpha_min), ind.alpha_smooth, RealT(threshold),
                       log((1 - o) / o))),
            Vinv = RealT.(Matrix(solver.basis.inverse_vandermonde_legendre)),
            invw = RealT.(solver.basis.inverse_weights), nv, nbr = Int32.(tab))
end

struct IndicatorVar{F, EQ}; f::F; eq::EQ; end             # the indicator variable, one component
(w::IndicatorVar)(u...) = (w.f(SVector(u), w.eq),)

# blending factor α per element, (1, 1, 1, E) (2D: (1, 1, E))
function sc_alpha(p, cfg, U)
    q = p.sc
    n, ND = size(U[1], 1), ndims(U[1]) - 1
    amax, amin, smooth, threshold, s = valof(q.prm)
    RealT = Reactant.unwrapped_eltype(U[1])
    ind = pointwise(IndicatorVar(q.var, equations(cfg)), 1, U...)[1]
    modal = ind
    for d in 1:ND
        modal = apply_dim(q.Vinv, modal, d)
    end
    m2 = modal .* modal
    esum(r) = sum(m2[ntuple(_ -> r, ND)..., :]; dims = Tuple(1:ND))
    total, clip1, clip2 = esum(1:n), esum(1:(n - 1)), esum(1:(n - 2))
    z = zero(RealT)
    frac1 = ifelse.(total .== z, z, (total .- clip1) ./ total)
    frac2 = ifelse.(clip1 .== z, z, (clip1 .- clip2) ./ clip1)
    energy = max.(frac1, frac2)
    alpha = 1 ./ (1 .+ exp.(-s / threshold .* (energy .- threshold)))
    alpha = ifelse.(alpha .< amin, z, alpha)
    alpha = ifelse.(alpha .> 1 - amin, one(RealT), alpha)
    alpha = min.(amax, alpha)
    if smooth                  # at least half of the largest neighbour's α
        E = size(alpha, ND + 1)
        aext = vcat(vec(alpha), reshape(zero(alpha[ntuple(_ -> 1:1, ND + 1)...]), 1))
        nbrmax = maximum(reshape(aext[vec(q.nbr)], size(q.nbr)); dims = 1)
        alpha = max.(alpha, RealT(0.5) .* reshape(nbrmax, ntuple(_ -> 1, ND)..., E))
    end
    atol = max(100 * eps(RealT), eps(RealT)^RealT(0.75))
    return ifelse.(alpha .<= atol, z, alpha)
end

# first-order finite volumes on the LGL subcells: flux at the n - 1 subcell interfaces along each
# direction, inverse weights times the difference (the element boundaries contribute zero)
function volume_fv(p, cfg, U)
    q = p.sc
    NV, n, ND = length(U), size(U[1], 1), ndims(U[1]) - 1
    mk(e) = NormalFlux{NV, typeof(q.fv), typeof(e)}(q.fv, e)
    acc = nothing
    for d in 1:ND
        lo(x) = x[ntuple(k -> k == d ? (1:(n - 1)) : Colon(), ND + 1)...]
        hi(x) = x[ntuple(k -> k == d ? (2:n) : Colon(), ND + 1)...]
        F = pw(mk, cfg, p, NV, map(lo, U)..., map(hi, U)..., q.nv[d]...)
        w = along(q.invw, d, ND + 1)
        acc = addt(acc, ntuple(c -> w .* (padel(F[c], d, 0, 1) .- padel(F[c], d, 1, 0)), NV))
    end
    return acc
end

function volume_sc(p, cfg, U)
    alpha = sc_alpha(p, cfg, U)
    Vfd = volume_fdany(p, cfg, U)
    Vfv = volume_fv(p, cfg, U)
    return ntuple(c -> (1 .- alpha) .* Vfd[c] .+ alpha .* Vfv[c], length(U))
end

# Orientation codes as a type (`Val`), so that a traced loop cannot turn them into traced numbers
orient_masked(G, masks, ::Val{codes}) where {codes} =
    foldl((G, (o, mask)) -> ifelse.(mask, orient(G, o), G), zip(codes, masks); init = G)
codes_and_masks(code, shape) = (codes = Tuple(o for o in 2:8 if o in code);
                                (Val(codes), Tuple(reshape(code .== o, shape) for o in codes)))

function mortar_arrays(m, mortar_l2, RealT)
    mo = m.mort
    M = mo.M
    pos = repeat(1:4, M)                                  # position of each small face, mortar order
    scodes, smasks = codes_and_masks(repeat(mo.mcode', 4)[:], (1, 1, 1, 4M))
    lcodes, lmasks = codes_and_masks(mo.mcode, (1, 1, 1, M))
    icodes, imasks = codes_and_masks(mo.minv, (1, 1, 1, M))
    over = collect(1:(m.S))                               # slot fluxes, large faces from the mortar block
    over[mo.mlarge] .= m.S .+ (1:M)
    return (; msmall = Int32.(vec(mo.msmall)), mlarge4 = Int32.(repeat(mo.mlarge', 4)[:]),
            mlarge = Int32.(mo.mlarge), over = Int32.(over),
            upperA = reshape(in.(pos, Ref((2, 4))), 1, 1, 1, 4M),   # positions 2, 4: upper half along i
            upperB = reshape(in.(pos, Ref((3, 4))), 1, 1, 1, 4M),   # positions 3, 4: upper half along j
            scodes, smasks, lcodes, lmasks, icodes, imasks,
            Fl = RealT.(mortar_l2.forward_lower), Fu = RealT.(mortar_l2.forward_upper),
            Rl = RealT.(mortar_l2.reverse_lower), Ru = RealT.(mortar_l2.reverse_upper))
end

# (A ⊗ B) X on the face nodes: A along the first node index, B along the second
proj(A, B, X) = apply_dim(B, apply_dim(A, X, 1), 2)

# neighbour values of the small faces: the large face in mortar node order, projected onto
# each small face's quarter (Trixi's `prolong2mortars!`)
function mortar_small_block(q, A)
    GL = orient_masked(A[:, :, :, q.mlarge4], q.smasks, q.scodes)
    X1 = ifelse.(q.upperA, apply_dim(q.Fu, GL, 1), apply_dim(q.Fl, GL, 1))
    return ifelse.(q.upperB, apply_dim(q.Fu, X1, 2), apply_dim(q.Fl, X1, 2))
end

# fluxes of the large faces (Trixi's `calc_mortar_flux!` + `mortar_fluxes_to_elements!`): the 4
# mortar fluxes with the small faces' states and outward normals, reverse projected, summed, times
# -4, back in the large face's node order; as (n, n, NV, M)
function mortar_large_block(q, A, mksf, cfg, p)
    n, NV = size(A, 1), size(A, 3)
    M = length(q.mlarge)
    own = orient_masked(A[:, :, :, q.mlarge], q.lmasks, q.lcodes)
    P4 = cat((reshape(proj(a, b, own), n, n, NV, 1, M)
              for (a, b) in ((q.Fl, q.Fl), (q.Fu, q.Fl), (q.Fl, q.Fu), (q.Fu, q.Fu)))...; dims = 4)
    PL = reshape(P4, n, n, NV, 4M)
    US = A[:, :, :, q.msmall]
    NS = map(Nj -> Nj[:, :, q.msmall], p.N)
    fstar = pw(mksf, cfg, p, NV, ntuple(c -> US[:, :, c, :], NV)..., ntuple(c -> PL[:, :, c, :], NV)..., NS...)
    big = ntuple(NV) do c
        F4 = reshape(fstar[c], n, n, 4, M)
        acc = proj(q.Rl, q.Rl, F4[:, :, 1, :]) .+ proj(q.Ru, q.Rl, F4[:, :, 2, :]) .+
              proj(q.Rl, q.Ru, F4[:, :, 3, :]) .+ proj(q.Ru, q.Ru, F4[:, :, 4, :])
        reshape(-4 .* acc, n, n, 1, M)
    end
    return orient_masked(cat(big...; dims = 3), q.imasks, q.icodes)
end

# ---------------------------------------------------------------- pointwise physics
# Component C of a Trixi pointwise function, called node by node on scalars. C is a type
# parameter: Reactant traces what a broadcast function captures, and a traced integer could
# not index the SVector.
struct Component{C, F}
    f::F
end
component(f, c) = Component{c, typeof(f)}(f)
(p::Component{C})(xs...) where {C} = p.f(xs...)[C]
pointwise(f, nout, arrays...) = has("an") ? pointwise_an(f, nout, arrays...) :
                                ntuple(c -> broadcast(component(f, c), arrays...), nout)

# Array-valued numbers (E12_OPTS=an): an `AN{T}` wraps an array (or a constant) and makes scalar
# arithmetic elementwise, so a Trixi pointwise function called with `AN`s returns an SVector of
# `AN`s holding all components at once (with shared subexpressions computed once). Real constants
# are converted to T, so Float32 stays Float32.
struct AN{T} <: Number
    a::Any
end
Base.promote_rule(::Type{AN{T}}, ::Type{<:Real}) where {T} = AN{T}
Base.convert(::Type{AN{T}}, x::Real) where {T} = AN{T}(T(x))
Base.convert(::Type{AN{T}}, x::AN{T}) where {T} = x
Base.zero(::Type{AN{T}}) where {T} = AN{T}(zero(T))
Base.one(::Type{AN{T}}) where {T} = AN{T}(one(T))
Base.zero(::AN{T}) where {T} = zero(AN{T})
Base.one(::AN{T}) where {T} = one(AN{T})
for op in (:+, :-, :*, :/, :max, :min)
    @eval Base.$op(x::AN{T}, y::AN{T}) where {T} = AN{T}(broadcast($op, x.a, y.a))
    @eval Base.$op(x::AN{T}, y::Real) where {T} = AN{T}(broadcast($op, x.a, T(y)))
    @eval Base.$op(x::Real, y::AN{T}) where {T} = AN{T}(broadcast($op, T(x), y.a))
end
Base.:^(x::AN{T}, y::Integer) where {T} = AN{T}(broadcast(^, x.a, y))
Base.:^(x::AN{T}, y::Real) where {T} = AN{T}(broadcast(^, x.a, T(y)))
Base.literal_pow(::typeof(^), x::AN, ::Val{2}) = x * x
for f in (:-, :sqrt, :abs, :abs2, :inv, :sin, :cos, :exp, :log)
    @eval Base.$f(x::AN{T}) where {T} = AN{T}(broadcast($f, x.a))
end
Base.sincos(x::AN) = (sin(x), cos(x))
Base.muladd(x::AN, y::AN, z::AN) = x * y + z
Trixi.sqrt(x::AN) = sqrt(x)
Trixi.log(x::AN) = log(x)
LinearAlgebra.norm(v::StaticVector{N, <:AN}) where {N} = sqrt(sum(abs2, v))

function pointwise_an(f, nout, arrays...)
    T = Reactant.unwrapped_eltype(first(arrays))
    r = f(map(a -> AN{T}(a), arrays)...)
    return ntuple(c -> r[c].a, nout)
end

# pointwise(mk(eq), ...) with the equations eq of cfg. GLM-MHD's cleaning speed c_h changes
# every time step, but Trixi's equations hold `Real` fields only (a traced number is not one).
# It enters the fluxes linearly, so f = f(c_h = 0) + c_h (f(c_h = 1) - f(c_h = 0)) with c_h = p.c_h.
struct WithCh{F0, F1}; f0::F0; f1::F1; end
function (w::WithCh)(xs...)
    a, b, c = w.f0(Base.front(xs)...), w.f1(Base.front(xs)...), last(xs)
    return map((x, y) -> x + c * (y - x), a, b)
end
function pw(mk, cfg, p, nout, arrays...)
    eq1 = glm_eq1(cfg)
    eq1 === nothing && return pointwise(mk(equations(cfg)), nout, arrays...)
    a = first(arrays)
    ch = zero(a[ntuple(_ -> 1:1, ndims(a))...]) .+ p.c_h
    return pointwise(WithCh(mk(equations(cfg)), mk(eq1)), nout, arrays..., ch)
end

@inline sv(xs, ::Val{a}, ::Val{b}) where {a, b} = SVector(ntuple(i -> xs[a + i], Val(b)))

struct CartesianFlux{O, EQ}; eq::EQ; end              # flux(u, orientation)
(f::CartesianFlux{O, EQ})(u...) where {O, EQ} = flux(SVector(u), O, f.eq)
struct NormalFlux{NV, F, EQ}; f::F; eq::EQ; end       # f(u_ll, u_rr, normal)
(f::NormalFlux{NV})(xs...) where {NV} = f.f(sv(xs, Val(0), Val(NV)), sv(xs, Val(NV), Val(NV)),
                                            sv(xs, Val(2NV), Val(length(xs) - 2NV)), f.eq)
struct AvgNormalFlux{NV, F, EQ}; f::F; eq::EQ; end    # f(u_ll, u_rr, (Ja_ll + Ja_rr) / 2)
(f::AvgNormalFlux{NV})(xs...) where {NV} = avg_normal_flux(f, Val((length(xs) - 2NV) ÷ 2), xs)
avg_normal_flux(f::AvgNormalFlux{NV}, ::Val{ND}, xs) where {NV, ND} =
    f.f(sv(xs, Val(0), Val(NV)), sv(xs, Val(NV), Val(NV)),
        0.5f0 * (sv(xs, Val(2NV), Val(ND)) + sv(xs, Val(2NV + ND), Val(ND))), f.eq)
struct Source{NV, F, EQ}; f::F; eq::EQ; end           # source_terms(u, x, t)
(f::Source{NV})(xs...) where {NV} = f.f(sv(xs, Val(0), Val(NV)), sv(xs, Val(NV), Val(length(xs) - NV - 1)), last(xs),
                                        f.eq)
struct BoundaryValue{F, EQ}; f::F; eq::EQ; end        # boundary_value_function(x, t)
(f::BoundaryValue)(xs...) = f.f(SVector(Base.front(xs)), last(xs), f.eq)

# ---------------------------------------------------------------- operators
# contraction with an n×n matrix along node dimension d ∈ 1:3 of a 4D array
function apply_dim(M, F, d)
    d == 1 && return reshape(M * reshape(F, size(F, 1), :), size(F))
    perm = ntuple(k -> k == 1 ? d : k == d ? 1 : k, ndims(F))     # swap dimensions 1 and d
    G = permutedims(F, perm)
    return permutedims(reshape(M * reshape(G, size(G, 1), :), size(G)), perm)
end

addt(a, b) = a === nothing ? b : map(+, a, b)
# sum_j Jd[j] .* f[j][c] (contravariant component of a flux), left to right
function contract(Jd, f, c)
    acc = Jd[1] .* f[1][c]
    for j in 2:length(Jd)
        acc = acc .+ Jd[j] .* f[j][c]
    end
    return acc
end

# slice k of node dimension d, kept with size 1 there (broadcasts against the full array)
nodeslice(F, d, k) = F[ntuple(m -> m == d ? (k:k) : Colon(), ndims(F))...]
# a vector placed along dimension d of an N-dimensional array
along(v, d, N) = reshape(v, ntuple(m -> m == d ? length(v) : 1, N))

# the same contraction as `apply_dim`, as n broadcast slice terms: elementwise, so XLA can fuse
# it with the flux computation, and no transposes
function apply_dim_unrolled(M, F, d)
    acc = along(M[:, 1], d, ndims(F)) .* nodeslice(F, d, 1)
    for k in 2:size(F, d)
        acc = acc .+ along(M[:, k], d, ndims(F)) .* nodeslice(F, d, k)
    end
    return acc
end

function volume_weak(p, cfg, U)
    NV, ND = length(U), length(p.Ja)
    f = ntuple(o -> pw(e -> CartesianFlux{o, typeof(e)}(e), cfg, p, NV, U...), ND)
    acc = nothing
    for d in 1:ND
        Jd = p.Ja[d]
        ap = has("dim") ? apply_dim_unrolled : apply_dim
        term = ntuple(c -> ap(p.dhat, contract(Jd, f, c), d), NV)
        acc = addt(acc, term)
    end
    return acc
end

# node pairs along node dimension d: left keeps its index at d, right moves it to d + 1
function volume_fd(p, cfg, U)
    NV, sz = length(U), size(U[1])
    eq = equations(cfg)
    mkvf(e) = AvgNormalFlux{NV, typeof(cfg.volume_flux), typeof(e)}(cfg.volume_flux, e)
    acc = nothing
    for d in 1:length(p.Ja)
        lsz = (sz[1:d]..., 1, sz[(d + 1):end]...)
        rsz = (sz[1:(d - 1)]..., 1, sz[d:end]...)
        L(q) = reshape(q, lsz)
        R(q) = reshape(q, rsz)
        F = pw(mkvf, cfg, p, NV, map(L, U)..., map(R, U)..., map(L, p.Ja[d])..., map(R, p.Ja[d])...)
        term = ntuple(c -> reshape(sum(p.ds[d] .* F[c]; dims = d + 1), sz), NV)
        acc = addt(acc, term)
    end
    return acc
end

# flux differencing as a sum over ii of D_split[:, ii] .* f(u, u_ii, (Ja + Ja_ii) / 2) along each
# node dimension: every term is elementwise on state-sized arrays, no node-pair arrays
function volume_fd_unrolled(p, cfg, U)
    NV = length(U)
    eq = equations(cfg)
    mkvf(e) = AvgNormalFlux{NV, typeof(cfg.volume_flux), typeof(e)}(cfg.volume_flux, e)
    acc = nothing
    for d in 1:length(p.Ja), ii in 1:size(U[1], d)
        Uii = map(q -> nodeslice(q, d, ii), U)
        Jii = map(q -> nodeslice(q, d, ii), p.Ja[d])
        F = pw(mkvf, cfg, p, NV, U..., Uii..., p.Ja[d]..., Jii...)
        col = along(p.dsplit[:, ii], d, ndims(U[1]))
        acc = addt(acc, ntuple(c -> col .* F[c], NV))
    end
    return acc
end

# the flux-differencing volume term: E12_OPTS=pallas (E23) runs a Pallas TPU kernel lowered by JAX
# (`experiments/e23_pallas_fd.py lower`, StableHLO text in the file E23_PALLAS_MLIR, made for exactly
# this number of elements; Euler 3D, Kennedy-Gruber, n = 4) through `Ops.hlo_call`
volume_fdany(p, cfg, U) = has("pallas") ? volume_pallas(p, cfg, U) :
                          has("fdloop") ? volume_fd_unrolled(p, cfg, U) : volume_fd(p, cfg, U)
const PALLAS_TEXT = Ref{String}()
function volume_pallas(p, cfg, U)
    isassigned(PALLAS_TEXT) || (PALLAS_TEXT[] = read(ENV["E23_PALLAS_MLIR"], String))
    n, E = size(U[1], 1), size(U[1], 4)
    lead(q) = reshape(q, 1, n, n, n, E)
    us = cat(map(lead, U)...; dims = 1)
    js = haskey(p, :Jall) ? p.Jall : cat((lead(p.Ja[d][j]) for d in 1:3 for j in 1:3)...; dims = 1)
    V = Reactant.Ops.hlo_call(PALLAS_TEXT[], p.dsplit, us, js)[1]
    return ntuple(c -> reshape(V[c:c, :, :, :, :], n, n, n, E), length(U))
end

# faces of all elements as one (n, n, NV, 6E) array: slot d + 6(e - 1)
function all_faces(U)
    n, E = size(U[1], 1), size(U[1], 4)
    fc(q, d) = reshape(d == 1 ? q[1, :, :, :] : d == 2 ? q[n, :, :, :] : d == 3 ? q[:, 1, :, :] :
                       d == 4 ? q[:, n, :, :] : d == 5 ? q[:, :, 1, :] : q[:, :, n, :], n, n, 1, 1, E)
    A = cat((cat((fc(q, d) for d in 1:6)...; dims = 4) for q in U)...; dims = 3)
    return reshape(A, n, n, length(U), 6E)
end

function rhs!(dU, U, p, t, cfg::Config{EQ, OR, vol, SF, VF, ST, BF}) where {EQ, OR, vol, SF, VF, ST, BF}
    eq = equations(cfg)
    mksf(e) = NormalFlux{length(U), SF, typeof(e)}(cfg.surface_flux, e)
    NV, n, E = length(U), size(U[1], 1), size(U[1], 4)
    S = 6E
    V = vol === :weak ? volume_weak(p, cfg, U) : vol === :sc ? volume_sc(p, cfg, U) :
        volume_fdany(p, cfg, U)
    # neighbour face values: gather from [faces; boundary values], then orient
    A = all_faces(U)
    blocks = Any[A]
    for (fn, Xb) in zip(cfg.boundary_fns, p.Xb)
        T = zero(Xb[1]) .+ t
        Ub = pointwise(BoundaryValue(fn, eq), NV, Xb..., T)
        push!(blocks, reshape(cat(map(q -> reshape(q, n, n, 1, :), Ub)...; dims = 3), n, n, NV, :))
    end
    haskey(p, :mort) && push!(blocks, mortar_small_block(p.mort, A))
    if ABLATE == "nogather"
        G = A
    else
        src = cat(blocks...; dims = 4)
        G = reshape(reshape(src, n * n * NV, :)[:, p.src], n, n, NV, S)
    end
    for (o, mask) in zip(OR, p.masks)
        G = ifelse.(mask, orient(G, o), G)
    end
    own = ntuple(c -> A[:, :, c, :], NV)
    nbr = ntuple(c -> G[:, :, c, :], NV)
    Fs = pw(mksf, cfg, p, NV, own..., nbr..., p.N...)
    if haskey(p, :mort)    # the large mortar faces' fluxes replace their pointwise ones
        Fall = cat(cat((reshape(f, n, n, 1, S) for f in Fs)...; dims = 3), mortar_large_block(p.mort, A, mksf, cfg, p);
                   dims = 4)
        FA = reshape(reshape(Fall, n * n * NV, :)[:, p.mort.over], n, n, NV, S)
        Fs = ntuple(c -> FA[:, :, c, :], NV)
    end
    # surface integral: flux of face d onto its face nodes (outward normals, so all with +)
    surf = ntuple(NV) do c
        F = reshape(Fs[c], n, n, 6, E)
        fd(d) = F[:, :, d, :]
        (p.e1[1] .* reshape(fd(1), 1, n, n, E) .+ p.en[1] .* reshape(fd(2), 1, n, n, E) .+
         p.e1[2] .* reshape(fd(3), n, 1, n, E) .+ p.en[2] .* reshape(fd(4), n, 1, n, E) .+
         p.e1[3] .* reshape(fd(5), n, n, 1, E) .+ p.en[3] .* reshape(fd(6), n, n, 1, E))
    end
    T = zero(p.X[1]) .+ t
    src_terms = ST === Nothing ? nothing :
                pw(e -> Source{NV, ST, typeof(e)}(cfg.source_terms, e), cfg, p, NV, U..., p.X..., T)
    du = ntuple(c -> src_terms === nothing ? .-p.invJ .* (V[c] .+ p.factor .* surf[c]) :
                     .-p.invJ .* (V[c] .+ p.factor .* surf[c]) .+ src_terms[c], NV)
    dU === nothing && return du      # E12_OPTS=step: the caller uses du directly
    foreach((d, x) -> d .= x, dU, du)
    return nothing
end


# ---------------------------------------------------------------- 2D (E16)
# The same scheme on a 2D P4estMesh: 4 faces ("slots") per element, each a line of n nodes; the
# neighbour's face runs forward or backward (Trixi's `:i_backward`), so there are 2 orientations.
face_node2d(d, l, n) = d == 1 ? (1, l) : d == 2 ? (n, l) : d == 3 ? (l, 1) : (l, n)

function visited_nodes2d(indices, n)
    s = map(ix -> Trixi.index_to_start_step_2d(ix, 1:n), indices)
    pos = [s[1][1], s[2][1]]
    out = Vector{NTuple{2, Int}}(undef, n)
    for i in 1:n
        out[i] = Tuple(pos)
        pos .+= (s[1][2], s[2][2])
    end
    return out
end

function mesh_arrays2d(semi; mortars = false)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    mortars || @assert size(cache.mortars.neighbor_ids, 2) == 0 "mortars are supported on the gather path only"
    n, E = nnodes(solver), nelements(solver, cache)
    Ja = cache.elements.contravariant_vectors           # Ja[j, i, ...]: component j of Ja^i
    X = cache.elements.node_coordinates
    S = 4 * E
    slot(d, e) = d + 4 * (e - 1)
    src, code = zeros(Int, S), zeros(Int, S)
    nrm = zeros(2, n, S)
    @unpack neighbor_ids, node_indices = cache.interfaces
    for f in axes(neighbor_ids, 2)
        ep, es = neighbor_ids[1, f], neighbor_ids[2, f]
        pidx, sidx = node_indices[1, f], node_indices[2, f]
        dp, ds = indices2direction(pidx), indices2direction(sidx)
        pvol, svol = visited_nodes2d(pidx, n), visited_nodes2d(sidx, n)
        back = :i_backward in sidx
        ssurf = back ? (n:-1:1) : (1:n)             # secondary surface node of interface node k
        for k in 1:n
            @assert pvol[k] == face_node2d(dp, k, n)
            @assert svol[k] == face_node2d(ds, ssurf[k], n)
            normal = get_normal_direction(dp, Ja, pvol[k]..., ep)
            nrm[:, k, slot(dp, ep)] .= normal
            nrm[:, ssurf[k], slot(ds, es)] .= .-normal
        end
        src[slot(dp, ep)], code[slot(dp, ep)] = slot(ds, es), back ? 2 : 1
        src[slot(ds, es)], code[slot(ds, es)] = slot(dp, ep), back ? 2 : 1
    end
    bgroups = []
    nb = 0
    bcs = semi.boundary_conditions
    groups = bcs isa Trixi.UnstructuredSortedBoundaryTypes ?
             zip(bcs.boundary_condition_types, bcs.boundary_indices) :
             bcs isa BoundaryConditionDirichlet ? ((bcs, 1:length(cache.boundaries.neighbor_ids)),) : ()
    for (bc, ids) in groups
        @assert bc isa BoundaryConditionDirichlet "only Dirichlet boundaries are supported, got $(typeof(bc))"
        xb = zeros(2, n, length(ids))
        for (kb, b) in enumerate(ids)
            e, idx = cache.boundaries.neighbor_ids[b], cache.boundaries.node_indices[b]
            d = indices2direction(idx)
            vol = visited_nodes2d(idx, n)
            for k in 1:n
                @assert vol[k] == face_node2d(d, k, n)
                nrm[:, k, slot(d, e)] .= get_normal_direction(d, Ja, vol[k]..., e)
                xb[:, k, kb] .= X[:, vol[k]..., e]
            end
            src[slot(d, e)], code[slot(d, e)] = S + nb + kb, 1
        end
        push!(bgroups, (; fn = bc.boundary_value_function, xb))
        nb += length(ids)
    end
    # mortars (E18 in 2D): the 2 small faces of each (Trixi's positions 1, 2, their own surface order)
    # and the large face, whose node order runs forward or backward against the mortar's (mcode 1, 2)
    mort = nothing
    M = size(cache.mortars.neighbor_ids, 2)
    if M > 0
        Trixi.have_nonconservative_terms(equations) isa Trixi.True &&
            error("mortars with nonconservative terms are not supported")
        msmall, mlarge, mcode = zeros(Int, 2, M), zeros(Int, M), zeros(Int, M)
        for mo in 1:M
            sidx, lidx = cache.mortars.node_indices[1, mo], cache.mortars.node_indices[2, mo]
            dsm, dl = indices2direction(sidx), indices2direction(lidx)
            svol = visited_nodes2d(sidx, n)
            for pos in 1:2
                e = cache.mortars.neighbor_ids[pos, mo]
                for k in 1:n
                    @assert svol[k] == face_node2d(dsm, k, n)
                    nrm[:, k, slot(dsm, e)] .= get_normal_direction(dsm, Ja, svol[k]..., e)
                end
                msmall[pos, mo] = slot(dsm, e)
            end
            eL = cache.mortars.neighbor_ids[3, mo]
            lvol = visited_nodes2d(lidx, n)
            back = :i_backward in lidx
            lsurf = back ? (n:-1:1) : (1:n)             # large surface node of mortar node k
            for k in 1:n
                @assert lvol[k] == face_node2d(dl, lsurf[k], n)
                nrm[:, lsurf[k], slot(dl, eL)] .= get_normal_direction(dl, Ja, lvol[k]..., eL)
            end
            mlarge[mo], mcode[mo] = slot(dl, eL), back ? 2 : 1
        end
        # small faces read their neighbour values from an extra block after the boundary values;
        # the large faces' pointwise flux is replaced afterwards (src: themselves)
        for (k, sl) in enumerate(vec(msmall))
            src[sl], code[sl] = S + nb + k, 1
        end
        for sl in mlarge
            src[sl], code[sl] = sl, 1
        end
        mort = (; M, msmall, mlarge, mcode)
    end
    @assert all(>(0), src) "some element faces are neither interfaces nor boundaries"
    return (; n, E, S, nb, src, code, nrm, bgroups, mesh, equations, solver, cache,
            ninterfaces = size(neighbor_ids, 2), mort)
end

function setup2d(semi, vol, RealT)
    m = mesh_arrays2d(semi; mortars = true)
    return setup2d_core(m, semi, vol, RealT, 2 in m.code ? (2,) : ())
end

# the arrays of the 2D gather path; `orients`: () or (2,) (reversed neighbour faces handled)
function setup2d_core(m, semi, vol, RealT, orients)
    @unpack n, E, S, solver, cache = m
    basis = solver.basis
    Ja = cache.elements.contravariant_vectors
    unit(d, i) = (v = zeros(RealT, ntuple(k -> k == d ? n : 1, 3)); v[ntuple(k -> k == d ? i : 1, 3)...] = 1; v)
    ds(d) = reshape(RealT.(basis.derivative_split), ntuple(k -> k == d || k == d + 1 ? n : 1, 4))
    p = (; Ja = ntuple(i -> ntuple(j -> RealT.(Ja[j, i, :, :, :]), 2), 2),
         invJ = RealT.(cache.elements.inverse_jacobian),
         X = ntuple(j -> RealT.(cache.elements.node_coordinates[j, :, :, :]), 2),
         Xb = Tuple(ntuple(j -> RealT.(g.xb[j, :, :]), 2) for g in m.bgroups),
         N = ntuple(j -> RealT.(m.nrm[j, :, :]), 2),
         src = Int32.(m.src),
         masks = Tuple(reshape(m.code .== o, 1, 1, S) for o in orients),
         dhat = RealT.(basis.derivative_hat), ds = ntuple(ds, 2), dsplit = RealT.(basis.derivative_split),
         e1 = ntuple(d -> unit(d, 1), 2), en = ntuple(d -> unit(d, n), 2),
         factor = RealT(basis.inverse_weights[1]))
    if m.mort !== nothing
        mo = m.mort
        p = merge(p, (; mort = mortar_arrays2d(mo.msmall, mo.mlarge, mo.mcode, mo.M, S, solver.mortar, RealT)))
    end
    vol == "sc" && (p = merge(p, (; sc = sc_arrays(m, solver, RealT))))
    surface_flux = solver.surface_integral.surface_flux
    volume_flux = vol == "weak" ? nothing : vol == "sc" ? solver.volume_integral.volume_integral_default.volume_flux :
                  solver.volume_integral.volume_flux
    bfns = Tuple(g.fn for g in m.bgroups)
    cfg = make_config(real_equations(m.equations, RealT), orients, vol, surface_flux, volume_flux,
                      semi.source_terms, bfns)
    return p, cfg, m
end

# 2D mortar arrays: small faces in mortar order (position fastest), their mortar's large face; only
# the first Mlive mortars replace their large faces' fluxes (the rest are spare, E21)
function mortar_arrays2d(msmall, mlarge, mcode, Mlive, S, mortar_l2, RealT)
    M = length(mlarge)
    over = collect(1:S)                                   # slot fluxes, large faces from the mortar block
    over[mlarge[1:Mlive]] .= S .+ (1:Mlive)
    return (; msmall = Int32.(vec(msmall)), mlarge2 = Int32.(repeat(mlarge', 2)[:]), mlarge = Int32.(mlarge),
            over = Int32.(over), upper = reshape(repeat(1:2, M) .== 2, 1, 1, 2M),
            srev = reshape(repeat(mcode', 2)[:] .== 2, 1, 1, 2M), lrev = reshape(mcode .== 2, 1, 1, M),
            Fl = RealT.(mortar_l2.forward_lower), Fu = RealT.(mortar_l2.forward_upper),
            Rl = RealT.(mortar_l2.reverse_lower), Ru = RealT.(mortar_l2.reverse_upper))
end

# neighbour values of the small faces: the large face in mortar node order, projected onto each
# small face's half (Trixi's 2D `prolong2mortars!`)
function mortar_small_block2d(q, A)
    GL = A[:, :, q.mlarge2]
    G = ifelse.(q.srev, rev(GL, (1,)), GL)
    return ifelse.(q.upper, apply_dim(q.Fu, G, 1), apply_dim(q.Fl, G, 1))
end

# fluxes of the large faces (Trixi's 2D `calc_mortar_flux!` + `mortar_fluxes_to_elements!`): the 2
# mortar fluxes with the small faces' states and outward normals, reverse projected, summed, times
# -2, in the large face's node order; as (n, NV, M)
function mortar_large_block2d(q, A, mksf, cfg, p)
    n, NV = size(A, 1), size(A, 2)
    M = length(q.mlarge)
    L = A[:, :, q.mlarge]
    own = ifelse.(q.lrev, rev(L, (1,)), L)
    PL = reshape(cat(reshape(apply_dim(q.Fl, own, 1), n, NV, 1, M), reshape(apply_dim(q.Fu, own, 1), n, NV, 1, M);
                     dims = 3), n, NV, 2M)
    US = A[:, :, q.msmall]
    NS = map(Nj -> Nj[:, q.msmall], p.N)
    fstar = pw(mksf, cfg, p, NV, ntuple(c -> US[:, c, :], NV)..., ntuple(c -> PL[:, c, :], NV)..., NS...)
    big = ntuple(NV) do c
        F2 = reshape(fstar[c], n, 2, M)
        reshape(-2 .* (q.Ru * F2[:, 2, :] .+ q.Rl * F2[:, 1, :]), n, 1, M)
    end
    B = cat(big...; dims = 2)
    return ifelse.(q.lrev, rev(B, (1,)), B)
end

# faces of all elements as one (n, NV, 4E) array: slot d + 4(e - 1)
function all_faces2d(U)
    n, E = size(U[1], 1), size(U[1], 3)
    fc(q, d) = reshape(d == 1 ? q[1, :, :] : d == 2 ? q[n, :, :] : d == 3 ? q[:, 1, :] : q[:, n, :], n, 1, 1, E)
    A = cat((cat((fc(q, d) for d in 1:4)...; dims = 3) for q in U)...; dims = 2)
    return reshape(A, n, length(U), 4E)
end

function rhs2d!(dU, U, p, t, cfg::Config{EQ, OR, vol, SF, VF, ST, BF}) where {EQ, OR, vol, SF, VF, ST, BF}
    eq = equations(cfg)
    mksf(e) = NormalFlux{length(U), SF, typeof(e)}(cfg.surface_flux, e)
    NV, n, E = length(U), size(U[1], 1), size(U[1], 3)
    S = 4E
    V = vol === :weak ? volume_weak(p, cfg, U) : vol === :sc ? volume_sc(p, cfg, U) : volume_fdany(p, cfg, U)
    # neighbour face values: gather from [faces; boundary values; small mortar faces], then reverse where flipped
    A = all_faces2d(U)
    blocks = Any[A]
    for (fn, Xb) in zip(cfg.boundary_fns, p.Xb)
        Ub = pointwise(BoundaryValue(fn, eq), NV, Xb..., zero(Xb[1]) .+ t)
        push!(blocks, reshape(cat(map(q -> reshape(q, n, 1, :), Ub)...; dims = 2), n, NV, :))
    end
    haskey(p, :mort) && push!(blocks, mortar_small_block2d(p.mort, A))
    G = reshape(reshape(cat(blocks...; dims = 3), n * NV, :)[:, p.src], n, NV, S)
    for (o, mask) in zip(OR, p.masks)
        G = ifelse.(mask, rev(G, (1,)), G)
    end
    own = ntuple(c -> A[:, c, :], NV)
    nbr = ntuple(c -> G[:, c, :], NV)
    Fs = pw(mksf, cfg, p, NV, own..., nbr..., p.N...)
    if haskey(p, :mort)    # the large mortar faces' fluxes replace their pointwise ones
        Fall = cat(cat((reshape(f, n, 1, S) for f in Fs)...; dims = 2), mortar_large_block2d(p.mort, A, mksf, cfg, p);
                   dims = 3)
        FA = reshape(reshape(Fall, n * NV, :)[:, p.mort.over], n, NV, S)
        Fs = ntuple(c -> FA[:, c, :], NV)
    end
    # surface integral: flux of face d onto its face nodes (outward normals, so all with +)
    surf = ntuple(NV) do c
        F = reshape(Fs[c], n, 4, E)
        fd(d) = F[:, d, :]
        (p.e1[1] .* reshape(fd(1), 1, n, E) .+ p.en[1] .* reshape(fd(2), 1, n, E) .+
         p.e1[2] .* reshape(fd(3), n, 1, E) .+ p.en[2] .* reshape(fd(4), n, 1, E))
    end
    T = zero(p.X[1]) .+ t
    src_terms = ST === Nothing ? nothing :
                pw(e -> Source{NV, ST, typeof(e)}(cfg.source_terms, e), cfg, p, NV, U..., p.X..., T)
    du = ntuple(c -> src_terms === nothing ? .-p.invJ .* (V[c] .+ p.factor .* surf[c]) :
                     .-p.invJ .* (V[c] .+ p.factor .* surf[c]) .+ src_terms[c], NV)
    dU === nothing && return du
    foreach((d, x) -> d .= x, dU, du)
    return nothing
end


# ---------------------------------------------------------------- brick meshes (E12_OPTS=faces)
# Global element coordinates of a brick-shaped mesh (2D or 3D) from the face connectivity: the
# +x neighbour of an element is at ix + 1, etc. Returns (perm, periodic), perm[ix, iy(, iz)] = Trixi
# element id, or `nothing` if the mesh is not a brick (flipped faces, mortars, holes).
# Non-periodic bricks (also curved ones) by a breadth-first walk; if that fails (wrap-around), by
# the element centres of an axis-aligned mesh, then each periodic direction is checked.
function brick_order(m)
    all(==(1), m.code) || return nothing
    get(m, :mort, nothing) === nothing || return nothing
    ND = ndims(m.mesh)
    perm = brick_walk(m, ND)
    perm === nothing || return perm, ntuple(_ -> false, ND)
    return brick_centres(m, ND)
end

brick_step(d, ND) = ntuple(k -> k == (d + 1) >> 1 ? (isodd(d) ? -1 : 1) : 0, ND)

function brick_walk(m, ND)
    nf = 2ND
    coord = fill(ntuple(_ -> 0, ND), m.E)
    seen = falses(m.E)
    seen[1] = true
    queue = [1]
    while !isempty(queue)
        e = popfirst!(queue)
        for d in 1:nf
            s = m.src[d + nf * (e - 1)]
            s > m.S && continue                                    # boundary face
            d2, e2 = mod1(s, nf), (s - 1) ÷ nf + 1
            d2 == (isodd(d) ? d + 1 : d - 1) || return nothing     # must meet the opposite face
            c = coord[e] .+ brick_step(d, ND)
            if seen[e2]
                coord[e2] == c || return nothing
            else
                coord[e2], seen[e2] = c, true
                push!(queue, e2)
            end
        end
    end
    all(seen) || return nothing
    lo = reduce((a, b) -> min.(a, b), coord)
    coord = [c .- lo .+ 1 for c in coord]
    Ns = reduce((a, b) -> max.(a, b), coord)
    prod(Ns) == m.E || return nothing
    perm = zeros(Int, Ns...)
    for (e, c) in enumerate(coord)
        perm[c...] = e
    end
    return perm
end

function brick_centres(m, ND)
    nf = 2ND
    X = m.cache.elements.node_coordinates
    cen = [sum(selectdim(selectdim(X, 1, a), ND + 1, e)) / m.n^ND for a in 1:ND, e in 1:m.E]
    coord = zeros(Int, ND, m.E)
    Ns = ntuple(ND) do a
        v = sort(cen[a, :])
        tol = 1e-8 * (v[end] - v[1] + 1)
        levels = [v[1]]
        foreach(x -> x - levels[end] > tol && push!(levels, x), v)
        coord[a, :] .= [findmin(abs.(levels .- x))[2] for x in cen[a, :]]
        length(levels)
    end
    prod(Ns) == m.E || return nothing
    perm = zeros(Int, Ns...)
    for e in 1:m.E
        perm[coord[:, e]...] != 0 && return nothing
        perm[coord[:, e]...] = e
    end
    periodic = Vector{Union{Missing, Bool}}(missing, ND)
    for e in 1:m.E, d in 1:nf
        a = (d + 1) >> 1
        c = coord[:, e] .+ collect(brick_step(d, ND))
        inside = 1 <= c[a] <= Ns[a]
        c[a] = mod1(c[a], Ns[a])
        s = m.src[d + nf * (e - 1)]
        if s > m.S                                                 # boundary face
            inside && return nothing
            periodic[a] === true && return nothing
            periodic[a] = false
        else
            d2, e2 = mod1(s, nf), (s - 1) ÷ nf + 1
            (d2 == (isodd(d) ? d + 1 : d - 1) && coord[:, e2] == c) || return nothing
            if !inside
                periodic[a] === false && return nothing
                periodic[a] = true
            end
        end
    end
    return perm, Tuple(coalesce.(periodic, false))
end

function setup_structured(semi, vol, RealT)
    ND = ndims(semi.mesh)
    m = ND == 2 ? mesh_arrays2d(semi) : mesh_arrays(semi)
    r = brick_order(m)
    r === nothing && error("E12_OPTS=faces needs a brick-shaped mesh (no flipped faces, no mortars)")
    perm, periodic = r
    all(periodic) || length(m.bgroups) == 1 || error("E12_OPTS=faces supports one Dirichlet boundary function")
    @unpack n, E, solver, cache = m
    nf = 2ND
    basis = solver.basis
    Ns = size(perm)
    lex = vec(perm)                                   # Trixi element id of each lexicographic position
    nodes = ntuple(_ -> Colon(), ND)
    blk(A) = RealT.(reshape(A[nodes..., lex], ntuple(_ -> n, ND)..., Ns...))
    Ja = cache.elements.contravariant_vectors
    # outward normals of the -a / +a faces, in the shape of a face slice of the state
    function face_normals(d)
        a = (d + 1) >> 1
        fsz = ntuple(k -> k == a ? 1 : n, ND)
        sl = [d + nf * (e - 1) for e in lex]
        return ntuple(j -> RealT.(reshape(m.nrm[j, ntuple(_ -> Colon(), ND - 1)..., sl], fsz..., Ns...)), ND)
    end
    unit(d, i) = (v = zeros(RealT, ntuple(k -> k == d ? n : 1, ND + 1)); v[ntuple(k -> k == d ? i : 1, ND + 1)...] = 1; v)
    ds(d) = reshape(RealT.(basis.derivative_split), ntuple(k -> k == d || k == d + 1 ? n : 1, ND + 2))
    p = (; Ja = ntuple(i -> ntuple(j -> blk(Ja[j, i, nodes..., :]), ND), ND),
         invJ = blk(cache.elements.inverse_jacobian),
         X = ntuple(j -> blk(cache.elements.node_coordinates[j, nodes..., :]), ND),
         Nminus = ntuple(a -> face_normals(2a - 1), ND), Nplus = ntuple(a -> face_normals(2a), ND),
         periodic = Val(periodic),
         dhat = RealT.(basis.derivative_hat), ds = ntuple(ds, ND), dsplit = RealT.(basis.derivative_split),
         e1 = ntuple(d -> unit(d, 1), ND), en = ntuple(d -> unit(d, n), ND),
         factor = RealT(basis.inverse_weights[1]))
    surface_flux = solver.surface_integral.surface_flux
    volume_flux = vol == "weak" ? nothing : solver.volume_integral.volume_flux
    bfns = isempty(m.bgroups) ? () : (m.bgroups[1].fn,)
    cfg = make_config(real_equations(m.equations, RealT), (), vol, surface_flux, volume_flux,
                      semi.source_terms, bfns)
    return p, cfg, merge(m, (; perm))
end

valof(::Val{x}) where {x} = x

# zero padding of `x` along dimension `dim`: `lo` entries before, `hi` after
function padel(x, dim, lo, hi)
    xm = Reactant.TracedUtils.materialize_traced_array(x)
    T = Reactant.unwrapped_eltype(xm)
    return Reactant.Ops.pad(xm, Reactant.promote_to(Reactant.TracedRNumber{T}, zero(T));
                            low = [k == dim ? lo : 0 for k in 1:ndims(xm)],
                            high = [k == dim ? hi : 0 for k in 1:ndims(xm)])
end

# E26 (3D, e26_pallas_fused.py: Dirichlet boundaries) and E28 (2D, e28_pallas_fused2d.py: periodic):
# the metric terms in the kernels' order, Ja[ND (d - 1) + j] = component j of Ja^d
fused_metric(p) = (ND = length(p.Ja); Tuple(p.Ja[d][j] for d in 1:ND for j in 1:ND))
# E29 (e29_pallas_adv2d.py): 2D linear advection (one variable), weak form, Dirichlet boundaries;
# its kernel takes derivative_hat where the Euler kernels take derivative_split
function fused_case(p, NV)
    per = valof(p.periodic)
    if length(p.Ja) == 2 && NV == 1
        any(per) && error("the 2D advection kernel (E29) has Dirichlet boundaries only")
    elseif length(p.Ja) == 2
        all(per) || error("the 2D fused kernel (E28) is periodic only")
    else
        any(per) && error("the 3D fused kernel (E26) has Dirichlet boundaries only")
    end
    return NV == 1 ? p.dhat : p.dsplit
end

# E29: the advection kernel works on (n, n, T, mx, my), T trees of mx × my elements, and takes the
# values outside the four faces of every tree: from the neighbour trees (E12_OPTS=trees: one XLA
# gather of whole tree faces) or the Dirichlet values (domain boundary; the whole brick of
# E12_OPTS=faces is one tree). Returns the kernel's inputs after the state: Ja (4), J^-1, tree faces (4)
function adv_kernel_inputs(U, p, t, cfg)
    q = U[1]
    n = size(q, 1)
    if haskey(p, :tsrc)                                   # tree blocks, already (n, n, T, m, m)
        T, m = size(q, 3), size(q, 4)
        nb = tree_neighbours2d(U, p, t, cfg)[2]          # [d][c] (n m, T), node l + n (B - 1)
        hx(F) = reshape(permutedims(reshape(F, n, m, T), (3, 1, 2)), T, n, 1, m)
        hy(F) = reshape(permutedims(reshape(F, n, m, T), (3, 1, 2)), T, n, m, 1)
        return (fused_metric(p)..., p.invJ, hx(nb[1][1]), hx(nb[2][1]), hy(nb[3][1]), hy(nb[4][1]))
    end
    Nx, Ny = size(q, 3), size(q, 4)                       # brick: one tree
    ub(sl) = pointwise(BoundaryValue(cfg.boundary_fns[1], equations(cfg)), 1,
                       map(X -> X[sl...], p.X)..., zero(p.X[1][sl...]) .+ t)[1]
    five(A) = reshape(A, n, n, 1, Nx, Ny)
    return (map(five, fused_metric(p))..., five(p.invJ),
            reshape(ub((1:1, :, 1:1, :)), 1, n, 1, Ny), reshape(ub((n:n, :, Nx:Nx, :)), 1, n, 1, Ny),
            reshape(ub((:, 1:1, :, 1:1)), 1, n, Nx, 1), reshape(ub((:, n:n, :, Ny:Ny)), 1, n, Nx, 1))
end
as5(q) = ndims(q) == 5 ? q : reshape(q, size(q, 1), size(q, 2), 1, size(q, 3), size(q, 4))
# hlo_call takes traced arrays only, not the lazy wrappers that reshape / views of them can be
mat(x) = Reactant.TracedUtils.materialize_traced_array(x)

# E26: the whole rhs! of the brick path in one Pallas kernel, on the state as it is (no relayout)
const FUSED_TEXT = Ref{String}()
function rhs_fused(U, p, t, cfg)
    isassigned(FUSED_TEXT) || (FUSED_TEXT[] = read(ENV["E26_FUSED_MLIR"], String))
    t1 = zero(p.dsplit[1:1, 1]) .+ t
    if length(U) == 1 && length(p.Ja) == 2                # E29: 2D advection, bricks or tree blocks
        haskey(p, :tsrc) || fused_case(p, 1)
        out = Reactant.Ops.hlo_call(FUSED_TEXT[], map(mat, (p.dhat, t1, as5(U[1]), adv_kernel_inputs(U, p, t, cfg)...))...)
        return (reshape(out[1], size(U[1])),)
    end
    D = fused_case(p, length(U))
    out = Reactant.Ops.hlo_call(FUSED_TEXT[], D, t1, U..., fused_metric(p)..., p.invJ, p.X...)
    return ntuple(c -> out[c], length(U))
end

# E26: one RK stage (rhs! and K' = a K + dt du, U' = U + b K') in one Pallas kernel
const FUSEDRK_TEXT = Ref{String}()
function stage_fused!(U, K, p, t, dt, a, b, cfg)
    isassigned(FUSEDRK_TEXT) || (FUSEDRK_TEXT[] = read(ENV["E26_FUSEDRK_MLIR"], String))
    z = zero(p.dsplit[1:1, 1])
    sc = vcat(z .+ t, z .+ dt, z .+ a, z .+ b)
    if length(U) == 1 && length(p.Ja) == 2                # E29
        haskey(p, :tsrc) || fused_case(p, 1)
        out = Reactant.Ops.hlo_call(FUSEDRK_TEXT[], map(mat, (p.dhat, sc, as5(U[1]), as5(K[1]), adv_kernel_inputs(U, p, t, cfg)...))...)
        U[1] .= reshape(out[1], size(U[1]))
        K[1] .= reshape(out[2], size(K[1]))
        return nothing
    end
    D = fused_case(p, length(U))
    out = Reactant.Ops.hlo_call(FUSEDRK_TEXT[], D, sc, U..., K..., fused_metric(p)..., p.invJ, p.X...)
    foreach(c -> (U[c] .= out[c]; K[c] .= out[length(U) + c]), eachindex(U))
    return nothing
end

function rhs_structured!(dU, U, p, t, cfg::Config{EQ, OR, vol, SF, VF, ST, BF}) where {EQ, OR, vol, SF, VF, ST, BF}
    if has("fused")
        du = rhs_fused(U, p, t, cfg)
        dU === nothing && return du
        foreach((d, x) -> d .= x, dU, du)
        return nothing
    end
    eq = equations(cfg)
    mksf(e) = NormalFlux{length(U), SF, typeof(e)}(cfg.surface_flux, e)
    NV, sz = length(U), size(U[1])
    ND = length(p.Ja)
    n, Ns = sz[1], sz[(ND + 1):end]
    szf = (ntuple(_ -> n, ND)..., prod(Ns))
    # E29: with `dim` the weak-form volume integral is elementwise slice terms and works on the state's
    # own shape; flattening the element axes would make XLA copy every array into a new layout
    flat(q) = has("dim") && vol === :weak ? q : reshape(q, szf)
    p4 = merge(p, (; Ja = map(J -> map(flat, J), p.Ja)))
    U4 = map(flat, U)
    V4 = vol === :weak ? volume_weak(p4, cfg, U4) : volume_fdany(p4, cfg, U4)
    V = map(v -> reshape(v, sz), V4)
    periodic = valof(p.periodic)
    surf = nothing
    for a in 1:ND
        ed, N = ND + a, Ns[a]
        el(A, r) = A[ntuple(k -> k == ed ? r : Colon(), 2ND)...]
        uR = map(q -> nodeslice(q, a, n), U)                 # +a faces of all elements
        uL = map(q -> nodeslice(q, a, 1), U)                 # -a faces
        # interfaces between elements k and k + 1 along a, with the +a normal of element k
        Fint = N > 1 ? pw(mksf, cfg, p, NV, map(q -> el(q, 1:(N - 1)), uR)..., map(q -> el(q, 2:N), uL)...,
                          map(q -> el(q, 1:(N - 1)), p.Nplus[a])...) : nothing
        if periodic[a]
            # the interface between layer N and layer 1, with the +a normal of layer N
            FR = pw(mksf, cfg, p, NV, map(q -> el(q, N:N), uR)..., map(q -> el(q, 1:1), uL)...,
                    map(q -> el(q, N:N), p.Nplus[a])...)
            FL = map(f -> .-f, FR)
        else
            # Dirichlet values on the two boundary layers
            bv = BoundaryValue(cfg.boundary_fns[1], eq)
            xR = map(q -> el(nodeslice(q, a, n), N:N), p.X)
            xL = map(q -> el(nodeslice(q, a, 1), 1:1), p.X)
            FR = pw(mksf, cfg, p, NV, map(q -> el(q, N:N), uR)..., pointwise(bv, NV, xR..., zero(xR[1]) .+ t)...,
                    map(q -> el(q, N:N), p.Nplus[a])...)
            FL = pw(mksf, cfg, p, NV, map(q -> el(q, 1:1), uL)..., pointwise(bv, NV, xL..., zero(xL[1]) .+ t)...,
                    map(q -> el(q, 1:1), p.Nminus[a])...)
        end
        term = ntuple(NV) do c
            Gplus = padel(FR[c], ed, N - 1, 0)                                 # flux out of the +a face
            Gminus = padel(FL[c], ed, 0, N - 1)                                # flux out of the -a face
            if N > 1
                Gplus = padel(Fint[c], ed, 0, 1) .+ Gplus
                Gminus = Gminus .- padel(Fint[c], ed, 1, 0)
            end
            p.en[a] .* Gplus .+ p.e1[a] .* Gminus
        end
        surf = addt(surf, term)
    end
    T = zero(p.X[1]) .+ t
    src_terms = ST === Nothing ? nothing :
                pw(e -> Source{NV, ST, typeof(e)}(cfg.source_terms, e), cfg, p, NV, U..., p.X..., T)
    du = ntuple(c -> src_terms === nothing ? .-p.invJ .* (V[c] .+ p.factor .* surf[c]) :
                     .-p.invJ .* (V[c] .+ p.factor .* surf[c]) .+ src_terms[c], NV)
    dU === nothing && return du      # E12_OPTS=step: the caller uses du directly
    foreach((d, x) -> d .= x, dU, du)
    return nothing
end


# ---------------------------------------------------------------- tree blocks (E12_OPTS=trees)
opposite(d) = isodd(d) ? d + 1 : d - 1
# the two element (or node) axes spanning a face of direction d, in surface-index order
face_axes(d) = ((1, 2, 3)[[k for k in 1:3 if k != (d + 1) >> 1]]...,)

# Tree-local element coordinates of a uniformly refined mesh: tree t holds elements
# (t - 1) m^3 + 1 : t m^3 (Trixi's order), arranged by their neighbours inside the tree.
function tree_order(mm)
    T = size(mm.mesh.tree_node_coordinates)[end]
    m = round(Int, cbrt(mm.E / T))
    m^3 * T == mm.E || error("E12_OPTS=trees needs a uniformly refined mesh")
    tree(e) = (e - 1) ÷ m^3 + 1
    step = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
    coord = fill((0, 0, 0), mm.E)
    for t in 1:T
        first_e = (t - 1) * m^3 + 1
        seen = Set([first_e])
        queue = [first_e]
        while !isempty(queue)
            e = popfirst!(queue)
            for d in 1:6
                s = mm.src[d + 6 * (e - 1)]
                s > mm.S && continue
                d2, e2 = mod1(s, 6), (s - 1) ÷ 6 + 1
                tree(e2) == t || continue
                @assert d2 == opposite(d) && mm.code[d + 6 * (e - 1)] == 1 "elements of one tree share its frame"
                c = coord[e] .+ step[d]
                if e2 in seen
                    @assert coord[e2] == c
                else
                    coord[e2] = c
                    push!(seen, e2)
                    push!(queue, e2)
                end
            end
        end
        @assert length(seen) == m^3
        es = first_e:(t * m^3)
        lo = reduce((a, b) -> min.(a, b), coord[es])
        foreach(e -> coord[e] = coord[e] .- lo .+ 1, es)
    end
    tperm = zeros(Int, m, m, m, T)
    for e in 1:mm.E
        tperm[coord[e]..., tree(e)] = e
    end
    @assert all(>(0), tperm)
    return tperm, coord, m, T
end

function setup_trees(semi, vol, RealT)
    mm = mesh_arrays(semi)
    length(mm.bgroups) <= 1 || error("E12_OPTS=trees supports one Dirichlet boundary function")
    tperm, coord, m, T = tree_order(mm)
    @unpack n, E, solver, cache = mm
    basis = solver.basis
    lex = vec(tperm)
    seven(A) = RealT.(reshape(A[:, :, :, lex], n, n, n, m, m, m, T))
    Ja = cache.elements.contravariant_vectors
    function face_normals(d)
        a = (d + 1) >> 1
        fsz = ntuple(k -> k == a ? 1 : n, 3)
        return ntuple(j -> RealT.(reshape(mm.nrm[j, :, :, [d + 6 * (e - 1) for e in lex]], fsz..., m, m, m, T)), 3)
    end
    # tree faces: slot d + 6(t - 1); neighbour tree face, orientation on the (n m)^2 grid, boundary flag
    nm = n * m
    tsrc, tcode, tbnd = collect(1:(6T)), ones(Int, 6T), falses(6T)
    Ntf = ntuple(_ -> ntuple(_ -> zeros(RealT, nm, nm, T), 3), 6)
    Xtf = ntuple(_ -> ntuple(_ -> zeros(RealT, nm, nm, T), 3), 6)
    X = cache.elements.node_coordinates
    for t in 1:T, d in 1:6
        a = (d + 1) >> 1
        b1, b2 = face_axes(d)
        layer = isodd(d) ? 1 : m
        nbr = nothing
        cmap = Matrix{NTuple{2, Int}}(undef, nm, nm)
        for A in 1:m, B in 1:m
            c = ntuple(k -> k == a ? layer : k == b1 ? A : B, 3)
            e = tperm[c..., t]
            sl = d + 6 * (e - 1)
            for q in 1:n, l in 1:n
                P = (l + n * (A - 1), q + n * (B - 1))
                for j in 1:3
                    Ntf[d][j][P..., t] = mm.nrm[j, l, q, sl]
                    Xtf[d][j][P..., t] = X[j, face_node(d, l, q, n)..., e]
                end
            end
            s = mm.src[sl]
            if s > mm.S
                tbnd[d + 6 * (t - 1)] = true
                continue
            end
            d2, e2 = mod1(s, 6), (s - 1) ÷ 6 + 1
            t2 = (e2 - 1) ÷ m^3 + 1
            @assert t2 != t "a tree face cannot meet its own tree"
            nbr === nothing && (nbr = (d2, t2))
            @assert nbr == (d2, t2) "a tree face meets exactly one tree face"
            c1, c2 = face_axes(d2)
            A2, B2 = coord[e2][c1], coord[e2][c2]
            for q in 1:n, l in 1:n
                l2, q2 = ORIENTS[mm.code[sl]](l, q, n)
                cmap[l + n * (A - 1), q + n * (B - 1)] = (l2 + n * (A2 - 1), q2 + n * (B2 - 1))
            end
        end
        if !tbnd[d + 6 * (t - 1)]
            tsrc[d + 6 * (t - 1)] = nbr[1] + 6 * (nbr[2] - 1)
            tcode[d + 6 * (t - 1)] = orient_code(cmap, nm)
        end
    end
    unit(d, i) = (v = zeros(RealT, ntuple(k -> k == d ? n : 1, 4)); v[ntuple(k -> k == d ? i : 1, 4)...] = 1; v)
    ds(d) = reshape(RealT.(basis.derivative_split), ntuple(k -> k == d || k == d + 1 ? n : 1, 5))
    orients = Tuple(o for o in 2:8 if o in tcode)
    p = (; Ja = ntuple(i -> ntuple(j -> seven(Ja[j, i, :, :, :, :]), 3), 3),
         invJ = seven(cache.elements.inverse_jacobian),
         X = ntuple(j -> seven(X[j, :, :, :, :]), 3),
         Nminus = ntuple(a -> face_normals(2a - 1), 3), Nplus = ntuple(a -> face_normals(2a), 3),
         Ntf, Xtf, tsrc = Int32.(tsrc),
         tmasks = Tuple(reshape(tcode .== o, 1, 1, 1, 6T) for o in orients),
         tbnd = ntuple(d -> reshape(tbnd[d:6:end], 1, 1, T), 6),
         dhat = RealT.(basis.derivative_hat), ds = ntuple(ds, 3), dsplit = RealT.(basis.derivative_split),
         e1 = ntuple(d -> unit(d, 1), 3), en = ntuple(d -> unit(d, n), 3),
         factor = RealT(basis.inverse_weights[1]))
    surface_flux = solver.surface_integral.surface_flux
    volume_flux = vol == "weak" ? nothing : solver.volume_integral.volume_flux
    bfns = isempty(mm.bgroups) ? () : (mm.bgroups[1].fn,)
    cfg = make_config(real_equations(mm.equations, RealT), orients, vol, surface_flux, volume_flux,
                      semi.source_terms, bfns)
    hist = [count(==(o), tcode[.!tbnd]) for o in 1:8]
    println("  trees: ", T, " trees of ", m, "^3 elements, ", count(tbnd), " boundary tree faces, tree-face orientations ",
            join(("$(o):$(h)" for (o, h) in enumerate(hist) if h > 0), " "))
    return p, cfg, merge(mm, (; perm = tperm))
end

# face of direction d of every tree (the element layer at the tree boundary), as (n m, n m, ntrees);
# and back
function tree_face(q, d)
    sz = size(q)
    n, m, T = sz[1], sz[4], sz[7]
    a = (d + 1) >> 1
    f = q[ntuple(k -> k == a ? (isodd(d) ? (1:1) : (n:n)) : k == 3 + a ? (isodd(d) ? (1:1) : (m:m)) : Colon(), 7)...]
    g = permutedims(reshape(f, n, n, m, m, T), (1, 3, 2, 4, 5))
    return reshape(g, n * m, n * m, T)
end
function from_tree_face(F, d, n, m)
    T = size(F, 3)
    a = (d + 1) >> 1
    g = permutedims(reshape(F, n, m, n, m, T), (1, 3, 2, 4, 5))
    return reshape(g, ntuple(k -> k == a ? 1 : n, 3)..., ntuple(k -> k == a ? 1 : m, 3)..., T)
end

function rhs_trees!(dU, U, p, t, cfg::Config{EQ, OR, vol, SF, VF, ST, BF}) where {EQ, OR, vol, SF, VF, ST, BF}
    eq = equations(cfg)
    mksf(e) = NormalFlux{length(U), SF, typeof(e)}(cfg.surface_flux, e)
    NV, sz = length(U), size(U[1])
    n, m, T = sz[1], sz[4], sz[7]
    nm = n * m
    sz4 = (n, n, n, m^3 * T)
    flat(q) = reshape(q, sz4)
    p4 = merge(p, (; Ja = map(J -> map(flat, J), p.Ja)))
    U4 = map(flat, U)
    V4 = vol === :weak ? volume_weak(p4, cfg, U4) : volume_fdany(p4, cfg, U4)
    V = map(v -> reshape(v, sz), V4)
    # neighbour values on all tree faces: one gather of whole tree faces, then orient
    own = ntuple(d -> map(q -> tree_face(q, d), U), 6)                       # [d][c] (nm, nm, T)
    src = cat((cat((reshape(own[d][c], nm, nm, 1, 1, T) for d in 1:6)...; dims = 4) for c in 1:NV)...; dims = 3)
    G = reshape(reshape(src, nm * nm * NV, 6T)[:, p.tsrc], nm, nm, NV, 6T)
    for (o, mask) in zip(OR, p.tmasks)
        G = ifelse.(mask, orient(G, o), G)
    end
    G5 = reshape(G, nm, nm, NV, 6, T)
    surf = nothing
    for a in 1:3
        ed = 3 + a
        el(A, r) = A[ntuple(k -> k == ed ? r : Colon(), 7)...]
        Ftf = ntuple(2) do side                                               # -a and +a tree faces
            d = 2a - 2 + side
            nbr = ntuple(c -> G5[:, :, c, d, :], NV)
            if !isempty(cfg.boundary_fns)
                ub = pointwise(BoundaryValue(cfg.boundary_fns[1], eq), NV, p.Xtf[d]..., zero(p.Xtf[d][1]) .+ t)
                nbr = ntuple(c -> ifelse.(p.tbnd[d], ub[c], nbr[c]), NV)
            end
            F = pw(mksf, cfg, p, NV, own[d]..., nbr..., p.Ntf[d]...)
            ntuple(c -> from_tree_face(F[c], d, n, m), NV)
        end
        if m > 1
            uR = map(q -> nodeslice(q, a, n), U)
            uL = map(q -> nodeslice(q, a, 1), U)
            Fint = pw(mksf, cfg, p, NV, map(q -> el(q, 1:(m - 1)), uR)..., map(q -> el(q, 2:m), uL)...,
                             map(q -> el(q, 1:(m - 1)), p.Nplus[a])...)
        end
        term = ntuple(NV) do c
            Gplus = padel(Ftf[2][c], ed, m - 1, 0)
            Gminus = padel(Ftf[1][c], ed, 0, m - 1)
            if m > 1
                Gplus = Gplus .+ padel(Fint[c], ed, 0, 1)
                Gminus = Gminus .- padel(Fint[c], ed, 1, 0)
            end
            p.en[a] .* Gplus .+ p.e1[a] .* Gminus
        end
        surf = addt(surf, term)
    end
    Tt = zero(p.X[1]) .+ t
    src_terms = ST === Nothing ? nothing :
                pw(e -> Source{NV, ST, typeof(e)}(cfg.source_terms, e), cfg, p, NV, U..., p.X..., Tt)
    du = ntuple(c -> src_terms === nothing ? .-p.invJ .* (V[c] .+ p.factor .* surf[c]) :
                     .-p.invJ .* (V[c] .+ p.factor .* surf[c]) .+ src_terms[c], NV)
    dU === nothing && return du
    foreach((d, x) -> d .= x, dU, du)
    return nothing
end

# ---------------------------------------------------------------- 2D tree blocks (E29, E12_OPTS=trees)
# A uniformly refined 2D mesh: every tree an (m, m) block of elements. State per variable
# (n, n, T, m, m): the tree index before the element axes, so that the last axis (m, a multiple
# of 128 from level 7 on) is the TPU's minor one. Faces inside a tree come from slices (as the
# brick path); tree faces (n m nodes) by ONE gather of whole tree faces and a reversal where the
# neighbour tree runs the other way. The trees may meet in any directions (unstructured meshes).
const STEP2D = ((-1, 0), (1, 0), (0, -1), (0, 1))

function tree_order2d(mm)
    T = size(mm.mesh.tree_node_coordinates)[end]
    m = isqrt(mm.E ÷ T)
    m^2 * T == mm.E || error("E12_OPTS=trees needs a uniformly refined mesh")
    tree(e) = (e - 1) ÷ m^2 + 1
    coord = fill((0, 0), mm.E)
    for t in 1:T
        first_e = (t - 1) * m^2 + 1
        seen = Set([first_e])
        queue = [first_e]
        while !isempty(queue)
            e = popfirst!(queue)
            for d in 1:4
                s = mm.src[d + 4 * (e - 1)]
                s > mm.S && continue
                d2, e2 = mod1(s, 4), (s - 1) ÷ 4 + 1
                tree(e2) == t || continue
                @assert d2 == opposite(d) && mm.code[d + 4 * (e - 1)] == 1 "elements of one tree share its frame"
                c = coord[e] .+ STEP2D[d]
                if e2 in seen
                    @assert coord[e2] == c
                else
                    coord[e2] = c
                    push!(seen, e2)
                    push!(queue, e2)
                end
            end
        end
        @assert length(seen) == m^2
        es = first_e:(t * m^2)
        lo = reduce((a, b) -> min.(a, b), coord[es])
        foreach(e -> coord[e] = coord[e] .- lo .+ 1, es)
    end
    tperm = zeros(Int, T, m, m)
    for e in 1:mm.E
        tperm[tree(e), coord[e]...] = e
    end
    @assert all(>(0), tperm)
    return tperm, coord, m, T
end

function setup_trees2d(semi, vol, RealT)
    mm = mesh_arrays2d(semi)
    length(mm.bgroups) <= 1 || error("E12_OPTS=trees supports one Dirichlet boundary function")
    tperm, coord, m, T = tree_order2d(mm)
    @unpack n, solver, cache = mm
    basis = solver.basis
    lex = vec(tperm)
    blk(A) = RealT.(reshape(A[:, :, lex], n, n, T, m, m))
    Ja = cache.elements.contravariant_vectors
    function face_normals(d)
        a = (d + 1) >> 1
        fsz = ntuple(k -> k == a ? 1 : n, 2)
        return ntuple(j -> RealT.(reshape(mm.nrm[j, :, [d + 4 * (e - 1) for e in lex]], fsz..., T, m, m)), 2)
    end
    # tree faces: slot d + 4(t - 1); node P = l + n (B - 1) along the face (B: element along it)
    nm = n * m
    tsrc, tcode, tbnd = collect(1:(4T)), ones(Int, 4T), falses(4T)
    Ntf = ntuple(_ -> ntuple(_ -> zeros(RealT, nm, T), 2), 4)
    Xtf = ntuple(_ -> ntuple(_ -> zeros(RealT, nm, T), 2), 4)
    X = cache.elements.node_coordinates
    for t in 1:T, d in 1:4
        a = (d + 1) >> 1
        b = 3 - a
        layer = isodd(d) ? 1 : m
        nbr, nb_bnd = nothing, 0
        pmap = zeros(Int, nm)
        for B in 1:m
            e = tperm[t, (a == 1 ? (layer, B) : (B, layer))...]
            sl = d + 4 * (e - 1)
            for l in 1:n
                P = l + n * (B - 1)
                for j in 1:2
                    Ntf[d][j][P, t] = mm.nrm[j, l, sl]
                    Xtf[d][j][P, t] = X[j, face_node2d(d, l, n)..., e]
                end
            end
            s = mm.src[sl]
            if s > mm.S
                nb_bnd += 1
                continue
            end
            d2, e2 = mod1(s, 4), (s - 1) ÷ 4 + 1
            t2 = (e2 - 1) ÷ m^2 + 1
            @assert t2 != t "a tree face cannot meet its own tree"
            nbr === nothing && (nbr = (d2, t2))
            @assert nbr == (d2, t2) "a tree face meets exactly one tree face"
            B2 = coord[e2][3 - ((d2 + 1) >> 1)]
            for l in 1:n
                l2 = mm.code[sl] == 1 ? l : n + 1 - l
                pmap[l + n * (B - 1)] = l2 + n * (B2 - 1)
            end
        end
        @assert nb_bnd in (0, m) "a tree face is all boundary or all interface"
        if nb_bnd == m
            tbnd[d + 4 * (t - 1)] = true
        else
            tsrc[d + 4 * (t - 1)] = nbr[1] + 4 * (nbr[2] - 1)
            tcode[d + 4 * (t - 1)] = pmap == 1:nm ? 1 : pmap == nm:-1:1 ? 2 :
                                     error("tree face ($t, $d): neither the same nor the reversed node order")
        end
    end
    unit(d, i) = (v = zeros(RealT, ntuple(k -> k == d ? n : 1, 3)); v[ntuple(k -> k == d ? i : 1, 3)...] = 1; v)
    ds(d) = reshape(RealT.(basis.derivative_split), ntuple(k -> k == d || k == d + 1 ? n : 1, 4))
    orients = 2 in tcode[.!tbnd] ? (2,) : ()
    p = (; Ja = ntuple(i -> ntuple(j -> blk(Ja[j, i, :, :, :]), 2), 2),
         invJ = blk(cache.elements.inverse_jacobian),
         X = ntuple(j -> blk(X[j, :, :, :]), 2),
         Nminus = ntuple(a -> face_normals(2a - 1), 2), Nplus = ntuple(a -> face_normals(2a), 2),
         Ntf, Xtf, tsrc = Int32.(tsrc),
         tmasks = Tuple(reshape(tcode .== o, 1, 1, 4T) for o in orients),
         tbnd = ntuple(d -> reshape(tbnd[d:4:end], 1, T), 4),
         dhat = RealT.(basis.derivative_hat), ds = ntuple(ds, 2), dsplit = RealT.(basis.derivative_split),
         e1 = ntuple(d -> unit(d, 1), 2), en = ntuple(d -> unit(d, n), 2),
         factor = RealT(basis.inverse_weights[1]))
    surface_flux = solver.surface_integral.surface_flux
    volume_flux = vol == "weak" ? nothing : solver.volume_integral.volume_flux
    bfns = isempty(mm.bgroups) ? () : (mm.bgroups[1].fn,)
    cfg = make_config(real_equations(mm.equations, RealT), orients, vol, surface_flux, volume_flux,
                      semi.source_terms, bfns)
    live = .!tbnd
    println("  trees: ", T, " trees of ", m, "^2 elements, ", count(tbnd), " boundary tree faces, tree faces reversed ",
            count(tcode[live] .== 2), " of ", count(live))
    return p, cfg, merge(mm, (; perm = tperm))
end

# the face of direction d of every tree (node layer of the element layer at the tree boundary),
# as (n m, T); and back to the shape of a face slice of the state
function tree_face2d(q, d)
    n, T, m = size(q, 1), size(q, 3), size(q, 4)
    a = (d + 1) >> 1
    f = q[ntuple(k -> k == a ? (isodd(d) ? (1:1) : (n:n)) : k == 3 + a ? (isodd(d) ? (1:1) : (m:m)) : Colon(), 5)...]
    return reshape(permutedims(reshape(f, n, T, m), (1, 3, 2)), n * m, T)
end
function from_tree_face2d(F, d, n, m)
    T = size(F, 2)
    a = (d + 1) >> 1
    g = permutedims(reshape(F, n, m, T), (1, 3, 2))
    return reshape(g, ntuple(k -> k == a ? 1 : n, 2)..., T, ntuple(k -> k == a ? 1 : m, 2)...)
end

# the own values on all tree faces and the values outside them, [d][c] (n m, T): one gather of whole
# tree faces, reversed where the neighbour runs the other way, Dirichlet values on the domain boundary
function tree_neighbours2d(U, p, t, cfg::Config{EQ, OR}) where {EQ, OR}
    NV, n, T, m = length(U), size(U[1], 1), size(U[1], 3), size(U[1], 4)
    nm = n * m
    own = ntuple(d -> map(q -> tree_face2d(q, d), U), 4)
    src = cat((cat((reshape(own[d][c], nm, 1, 1, T) for d in 1:4)...; dims = 3) for c in 1:NV)...; dims = 2)
    G = reshape(reshape(src, nm * NV, 4T)[:, p.tsrc], nm, NV, 4T)
    for (o, mask) in zip(OR, p.tmasks)
        G = ifelse.(mask, rev(G, (1,)), G)
    end
    G4 = reshape(G, nm, NV, 4, T)
    nbr = ntuple(4) do d
        g = ntuple(c -> G4[:, c, d, :], NV)
        isempty(cfg.boundary_fns) && return g
        ub = pointwise(BoundaryValue(cfg.boundary_fns[1], equations(cfg)), NV, p.Xtf[d]..., zero(p.Xtf[d][1]) .+ t)
        ntuple(c -> ifelse.(p.tbnd[d], ub[c], g[c]), NV)
    end
    return own, nbr
end

function rhs_trees2d!(dU, U, p, t, cfg::Config{EQ, OR, vol, SF, VF, ST, BF}) where {EQ, OR, vol, SF, VF, ST, BF}
    if has("fused")                                       # E29: the Pallas advection kernel
        du = rhs_fused(U, p, t, cfg)
        dU === nothing && return du
        foreach((d, x) -> d .= x, dU, du)
        return nothing
    end
    mksf(e) = NormalFlux{length(U), SF, typeof(e)}(cfg.surface_flux, e)
    NV, sz = length(U), size(U[1])
    n, T, m = sz[1], sz[3], sz[4]
    # with `dim` (weak form) the volume integral works on the (n, n, T, m, m) state as it is: flattening
    # it made XLA relayout every array (E29 profile: copies and reshapes ~75% of the rhs!)
    flat(q) = has("dim") && vol === :weak ? q : reshape(q, n, n, T * m^2)
    p3 = merge(p, (; Ja = map(J -> map(flat, J), p.Ja)))
    V = map(v -> reshape(v, sz), vol === :weak ? volume_weak(p3, cfg, map(flat, U)) : volume_fdany(p3, cfg, map(flat, U)))
    own, nbrs = tree_neighbours2d(U, p, t, cfg)
    surf = nothing
    for a in 1:2
        ed = 3 + a
        el(A, r) = A[ntuple(k -> k == ed ? r : Colon(), 5)...]
        Ftf = ntuple(2) do side                                               # -a and +a tree faces
            d = 2a - 2 + side
            F = pw(mksf, cfg, p, NV, own[d]..., nbrs[d]..., p.Ntf[d]...)
            ntuple(c -> from_tree_face2d(F[c], d, n, m), NV)
        end
        if m > 1
            uR = map(q -> nodeslice(q, a, n), U)
            uL = map(q -> nodeslice(q, a, 1), U)
            Fint = pw(mksf, cfg, p, NV, map(q -> el(q, 1:(m - 1)), uR)..., map(q -> el(q, 2:m), uL)...,
                      map(q -> el(q, 1:(m - 1)), p.Nplus[a])...)
        end
        term = ntuple(NV) do c
            Gplus = padel(Ftf[2][c], ed, m - 1, 0)
            Gminus = padel(Ftf[1][c], ed, 0, m - 1)
            if m > 1
                Gplus = Gplus .+ padel(Fint[c], ed, 0, 1)
                Gminus = Gminus .- padel(Fint[c], ed, 1, 0)
            end
            p.en[a] .* Gplus .+ p.e1[a] .* Gminus
        end
        surf = addt(surf, term)
    end
    Tt = zero(p.X[1]) .+ t
    src_terms = ST === Nothing ? nothing :
                pw(e -> Source{NV, ST, typeof(e)}(cfg.source_terms, e), cfg, p, NV, U..., p.X..., Tt)
    du = ntuple(c -> src_terms === nothing ? .-p.invJ .* (V[c] .+ p.factor .* surf[c]) :
                     .-p.invJ .* (V[c] .+ p.factor .* surf[c]) .+ src_terms[c], NV)
    dU === nothing && return du
    foreach((d, x) -> d .= x, dU, du)
    return nothing
end

# ---------------------------------------------------------------- 2D tree blocks of several levels (E30)
# Every tree uniformly refined, but trees may have different levels (consecutive ones; neighbouring
# trees differ by at most one, p4est's 2:1 balance). Trees grouped by level, group g has T_g trees of
# m_g × m_g elements; the state is ONE tuple of all groups' variables, group-major:
# U[(g - 1) NV + c] is (n, n, T_g, m_g, m_g). Inside a tree as E29. A tree face meets
#   a tree face of the same level   neighbour values by one gather of whole tree faces (as E29)
#   a coarser tree face             the fine face is a row of small mortar faces: its neighbour values
#                                   are the coarse face's L2 projection (Trixi's `prolong2mortars!`),
#                                   from the same gather (the pool holds the coarser group's projected faces)
#   a finer tree face               the coarse face is a row of large mortar faces: its flux is -2 x the
#                                   reverse projection of the fine side's fluxes, gathered from the finer
#                                   group (Trixi's mortar flux, computed once, on the fine side)
#   the domain boundary             Dirichlet values
# With LGL nodes Fu = Fl reversed in both indices (and Ru, Rl), so a reversed tree face is handled by
# reversing the whole projected face: one index map per tree face, identity or reversal.

# tree and level of every element (trees in order, each covering its reference square once), the
# element coordinates inside its tree; errors unless every tree is uniformly refined
function tree_order2d_ml(mm)
    lev = Trixi.current_element_levels(mm.mesh, mm.solver, mm.cache)
    T = size(mm.mesh.tree_node_coordinates)[end]
    maxl = maximum(lev)
    tree, tlev, firste = zeros(Int, mm.E), zeros(Int, T), zeros(Int, T)
    t, acc = 1, 0
    for e in 1:mm.E
        acc == 0 && (firste[t] = e; tlev[t] = lev[e])
        lev[e] == tlev[t] || error("E12_OPTS=trees needs every tree uniformly refined (tree $t)")
        tree[e] = t
        acc += 4^(maxl - lev[e])
        acc == 4^maxl && (t += 1; acc = 0)
    end
    @assert t == T + 1
    coord = fill((0, 0), mm.E)
    for t in 1:T
        m = 2^tlev[t]
        es = firste[t]:(firste[t] + m^2 - 1)
        seen, queue = Set([firste[t]]), [firste[t]]
        while !isempty(queue)
            e = popfirst!(queue)
            for d in 1:4
                sl = d + 4 * (e - 1)
                s = mm.src[sl]
                (s > mm.S || s == sl) && continue          # boundary, small or large mortar face
                d2, e2 = mod1(s, 4), (s - 1) ÷ 4 + 1
                tree[e2] == t || continue
                @assert d2 == opposite(d) && mm.code[sl] == 1 "elements of one tree share its frame"
                c = coord[e] .+ STEP2D[d]
                if e2 in seen
                    @assert coord[e2] == c
                else
                    coord[e2] = c
                    push!(seen, e2)
                    push!(queue, e2)
                end
            end
        end
        @assert length(seen) == m^2
        lo = reduce((a, b) -> min.(a, b), coord[es])
        foreach(e -> coord[e] = coord[e] .- lo .+ 1, es)
    end
    return tree, tlev, coord
end

function setup_mltrees2d(semi, vol, RealT)
    mm = mesh_arrays2d(semi; mortars = true)
    vol == "weak" || error("E30: weak form only")
    length(mm.bgroups) <= 1 || error("E12_OPTS=trees supports one Dirichlet boundary function")
    tree, tlev, coord = tree_order2d_ml(mm)
    @unpack n, solver, cache = mm
    NV = nvariables(mm.equations)
    basis = solver.basis
    lv = sort(unique(tlev))
    G = length(lv)
    lv == lv[1]:lv[end] || error("E30: the tree levels must be consecutive, got $lv")
    gtrees = [findall(==(l), tlev) for l in lv]           # trees of each group, in tree order
    gof = zeros(Int, length(tlev)); iof = zeros(Int, length(tlev))   # group and index in it of each tree
    for g in 1:G, (i, t) in enumerate(gtrees[g])
        gof[t], iof[t] = g, i
    end
    perms = map(1:G) do g
        m = 2^lv[g]
        P = zeros(Int, length(gtrees[g]), m, m)
        for e in 1:mm.E
            gof[tree[e]] == g && (P[iof[tree[e]], coord[e]...] = e)
        end
        @assert all(>(0), P)
        P
    end
    small = Dict{Int, Tuple{Int, Int}}()                  # small mortar slot -> (position, mortar)
    large = Dict{Int, Int}()                              # large mortar slot -> mortar
    if mm.mort !== nothing
        for mo in 1:mm.mort.M
            for pos in 1:2
                small[mm.mort.msmall[pos, mo]] = (pos, mo)
            end
            large[mm.mort.mlarge[mo]] = mo
        end
    end
    X = cache.elements.node_coordinates
    Ja = cache.elements.contravariant_vectors
    # the face of tree t in direction d: kind (:bnd, :same, :small, :large), the neighbour tree face
    # and the index map along the face (node P of this face <-> node Q of the neighbour's face, or of
    # the coarse face's projection for :small, or of this face's projection for :large)
    function tree_face_info(t, d)
        g = gof[t]
        m = 2^lv[g]
        a = (d + 1) >> 1
        layer = isodd(d) ? 1 : m
        kinds, nbr, pmap = Set{Symbol}(), nothing, Int[]
        for B in 1:m
            e = perms[g][iof[t], (a == 1 ? (layer, B) : (B, layer))...]
            sl = d + 4 * (e - 1)
            if haskey(small, sl)                          # fine side: the large face is the neighbour
                pos, mo = small[sl]
                ls = mm.mort.mlarge[mo]
                d2, e2 = mod1(ls, 4), (ls - 1) ÷ 4 + 1
                B2 = coord[e2][3 - ((d2 + 1) >> 1)]
                push!(kinds, :small)
                rev = mm.mort.mcode[mo] == 2
                append!(pmap, ((rev ? 2n + 1 - (l + n * (pos - 1)) : l + n * (pos - 1)) + 2n * (B2 - 1) for l in 1:n))
            elseif haskey(large, sl)                      # coarse side: the small faces are the neighbours
                mo = large[sl]
                rev = mm.mort.mcode[mo] == 2
                d2, e2 = mod1(mm.mort.msmall[1, mo], 4), (mm.mort.msmall[1, mo] - 1) ÷ 4 + 1
                q = zeros(Int, 2n)
                for pos in 1:2
                    ss = mm.mort.msmall[pos, mo]
                    ds_, es_ = mod1(ss, 4), (ss - 1) ÷ 4 + 1
                    @assert (ds_, tree[es_]) == (d2, tree[e2]) "the two small faces of a mortar lie on one tree face"
                    Bf = coord[es_][3 - ((ds_ + 1) >> 1)]
                    for l in 1:n
                        # this face's projected node (B, h, l') holds the fine flux at fine node l + n (Bf - 1)
                        Q = rev ? 2n + 1 - (l + n * (pos - 1)) : l + n * (pos - 1)
                        q[Q] = l + n * (Bf - 1)
                    end
                end
                push!(kinds, :large)
                append!(pmap, q)
            else
                s = mm.src[sl]
                if s > mm.S
                    push!(kinds, :bnd)
                    continue
                end
                d2, e2 = mod1(s, 4), (s - 1) ÷ 4 + 1
                B2 = coord[e2][3 - ((d2 + 1) >> 1)]
                push!(kinds, :same)
                append!(pmap, ((mm.code[sl] == 1 ? l : n + 1 - l) + n * (B2 - 1) for l in 1:n))
            end
            t2 = tree[e2]
            @assert t2 != t "a tree face cannot meet its own tree"
            nbr === nothing && (nbr = (d2, t2))
            @assert nbr == (d2, t2) "a tree face meets exactly one tree face"
        end
        length(kinds) == 1 || error("tree face ($t, $d) mixes $(kinds)")
        kind = only(kinds)
        kind === :bnd && return (; kind, nbr = (0, 0), code = 1)
        N = length(pmap)
        code = pmap == 1:N ? 1 : pmap == N:-1:1 ? 2 : error("tree face ($t, $d): neither the same nor the reversed order")
        kind === :small && @assert gof[nbr[2]] == gof[t] - 1
        kind === :large && @assert gof[nbr[2]] == gof[t] + 1
        kind === :same && @assert gof[nbr[2]] == gof[t]
        return (; kind, nbr, code)
    end
    unit(d, i) = (v = zeros(RealT, ntuple(k -> k == d ? n : 1, 3)); v[ntuple(k -> k == d ? i : 1, 3)...] = 1; v)
    nlarge, nsmall, nrevm = 0, 0, 0
    groups = map(1:G) do g
        m, Tg = 2^lv[g], length(gtrees[g])
        lex = vec(perms[g])
        blk(A) = RealT.(reshape(A[:, :, lex], n, n, Tg, m, m))
        function face_normals(d)
            a = (d + 1) >> 1
            fsz = ntuple(k -> k == a ? 1 : n, 2)
            return ntuple(j -> RealT.(reshape(mm.nrm[j, :, [d + 4 * (e - 1) for e in lex]], fsz..., Tg, m, m)), 2)
        end
        nm = n * m
        Ntf = ntuple(_ -> ntuple(_ -> zeros(RealT, nm, Tg), 2), 4)
        Xtf = ntuple(_ -> ntuple(_ -> zeros(RealT, nm, Tg), 2), 4)
        Tc = g > 1 ? length(gtrees[g - 1]) : 0
        tsrc, tcode = collect(1:(4Tg)), ones(Int, 4Tg)    # into [own faces (4T_g); coarser group's projected faces]
        lsrc, lcode = ones(Int, 4Tg), ones(Int, 4Tg)      # into the finer group's tree face fluxes
        tbnd, tlarge = falses(4Tg), falses(4Tg)
        for (i, t) in enumerate(gtrees[g]), d in 1:4
            a = (d + 1) >> 1
            layer = isodd(d) ? 1 : m
            for B in 1:m
                e = perms[g][i, (a == 1 ? (layer, B) : (B, layer))...]
                for l in 1:n, j in 1:2
                    Ntf[d][j][l + n * (B - 1), i] = mm.nrm[j, l, d + 4 * (e - 1)]
                    Xtf[d][j][l + n * (B - 1), i] = X[j, face_node2d(d, l, n)..., e]
                end
            end
            info = tree_face_info(t, d)
            k = d + 4 * (i - 1)
            d2, t2 = info.nbr
            if info.kind === :bnd
                tbnd[k] = true
            elseif info.kind === :same
                tsrc[k], tcode[k] = d2 + 4 * (iof[t2] - 1), info.code
            elseif info.kind === :small
                tsrc[k], tcode[k] = 4Tg + d2 + 4 * (iof[t2] - 1), info.code
                nsmall += 1
            else
                lsrc[k], lcode[k], tlarge[k] = d2 + 4 * (iof[t2] - 1), info.code, true
                nlarge += 1
            end
            info.code == 2 && info.kind !== :same && (nrevm += 1)
        end
        (; Ja = ntuple(i -> ntuple(j -> blk(Ja[j, i, :, :, :]), 2), 2),
         invJ = blk(cache.elements.inverse_jacobian), X = ntuple(j -> blk(X[j, :, :, :]), 2),
         Nminus = ntuple(a -> face_normals(2a - 1), 2), Nplus = ntuple(a -> face_normals(2a), 2),
         Ntf, Xtf, tsrc = Int32.(tsrc), trev = reshape(tcode .== 2, 1, 1, 4Tg),
         tbnd = ntuple(d -> reshape(tbnd[d:4:end], 1, Tg), 4),
         lsrc = Int32.(lsrc), lrev = reshape(lcode .== 2, 1, 1, 4Tg),
         tlarge = ntuple(d -> reshape(tlarge[d:4:end], 1, Tg), 4))
    end
    ml = solver.mortar
    p = (; groups = Tuple(groups),
         dhat = RealT.(basis.derivative_hat), e1 = ntuple(d -> unit(d, 1), 2), en = ntuple(d -> unit(d, n), 2),
         factor = RealT(basis.inverse_weights[1]),
         Fl = RealT.(ml.forward_lower), Fu = RealT.(ml.forward_upper),
         Rl = RealT.(ml.reverse_lower), Ru = RealT.(ml.reverse_upper))
    surface_flux = solver.surface_integral.surface_flux
    bfns = isempty(mm.bgroups) ? () : (mm.bgroups[1].fn,)
    # tree face reversals are applied with masks for every kind, so the orientation tuple is unused here
    cfg = make_config(real_equations(mm.equations, RealT), (), vol, surface_flux, nothing, semi.source_terms, bfns)
    println("  trees (E30): ", join(("level $(lv[g]): $(length(gtrees[g])) trees of $(2^lv[g])^2" for g in 1:G), ", "),
            "; tree faces: ", nsmall, " small + ", nlarge, " large mortar rows (",
            nrevm, " reversed)")
    return p, cfg, merge(mm, (; perms = Tuple(perms), NV, ml = true))
end

# own tree faces [d][c] (n m, T) of a group (E29's `tree_face2d`), and their L2 projections onto the
# twice finer face (n 2m, T): element B's face to nodes (l, h, B), h = 1 lower and 2 upper half
function project_face2d(F, p)
    nm, T = size(F)
    n = size(p.Fl, 1)
    A = reshape(F, n, :)
    PL, PU = reshape(p.Fl * A, n, 1, nm ÷ n, T), reshape(p.Fu * A, n, 1, nm ÷ n, T)
    return reshape(cat(PL, PU; dims = 2), 2nm, T)
end
# -2 x reverse projection of fluxes on the twice finer face (n 2m, ...) back onto the face (n m, ...)
function reverse_project2d(F, p)
    n = size(p.Rl, 1)
    rest = size(F)[2:end]
    G = reshape(F, n, 2, :)
    R = -2 .* (p.Rl * G[:, 1, :] .+ p.Ru * G[:, 2, :])
    return reshape(R, size(F, 1) ÷ 2, rest...)
end
# stack [d][c] (len, T) as (len, NV, 4T), slot d + 4(t - 1)
stack_faces(F, NV) = cat((cat((reshape(F[d][c], size(F[d][c], 1), 1, 1, :) for d in 1:4)...; dims = 3) for c in 1:NV)...;
                         dims = 2) |> x -> reshape(x, size(x, 1), NV, :)

function rhs_mltrees2d!(dU, U, p, t, cfg::Config{EQ, OR, vol, SF, VF, ST, BF}) where {EQ, OR, vol, SF, VF, ST, BF}
    G = length(p.groups)
    NV = length(U) ÷ G
    mksf(e) = NormalFlux{NV, SF, typeof(e)}(cfg.surface_flux, e)
    Ug = ntuple(g -> ntuple(c -> U[(g - 1) * NV + c], NV), G)
    own = ntuple(g -> ntuple(d -> map(q -> tree_face2d(q, d), Ug[g]), 4), G)
    # 1. tree face fluxes of every group, with same-level neighbours and projected coarser faces
    Ftf = ntuple(G) do g
        pg = p.groups[g]
        Tg = size(Ug[g][1], 3)
        nm = size(own[g][1][1], 1)
        blocks = Any[stack_faces(own[g], NV)]
        g > 1 && push!(blocks, stack_faces(ntuple(d -> map(F -> project_face2d(F, p), own[g - 1][d]), 4), NV))
        pool = cat(blocks...; dims = 3)
        Gn = reshape(reshape(pool, nm * NV, :)[:, pg.tsrc], nm, NV, 4Tg)
        Gn = ifelse.(pg.trev, rev(Gn, (1,)), Gn)
        G4 = reshape(Gn, nm, NV, 4, Tg)
        ntuple(4) do d
            nb = ntuple(c -> G4[:, c, d, :], NV)
            if !isempty(cfg.boundary_fns)
                ub = pointwise(BoundaryValue(cfg.boundary_fns[1], equations(cfg)), NV, pg.Xtf[d]...,
                               zero(pg.Xtf[d][1]) .+ t)
                nb = ntuple(c -> ifelse.(pg.tbnd[d], ub[c], nb[c]), NV)
            end
            pw(mksf, cfg, pg, NV, own[g][d]..., nb..., pg.Ntf[d]...)
        end
    end
    # 2. coarse sides of mortar rows: -2 x reverse projection of the finer group's fluxes
    Fall = ntuple(G) do g
        g == G && return Ftf[g]
        pg = p.groups[g]
        Tg = size(Ug[g][1], 3)
        pool = stack_faces(Ftf[g + 1], NV)
        n2m = size(pool, 1)
        Gf = reshape(reshape(pool, n2m * NV, :)[:, pg.lsrc], n2m, NV, 4Tg)
        Gf = ifelse.(pg.lrev, rev(Gf, (1,)), Gf)
        L4 = reshape(reverse_project2d(Gf, p), n2m ÷ 2, NV, 4, Tg)
        ntuple(d -> ntuple(c -> ifelse.(pg.tlarge[d], L4[:, c, d, :], Ftf[g][d][c]), NV), 4)
    end
    # 3. per group as E29: volume, faces inside the trees, tree face fluxes
    out = ntuple(G) do g
        pg, Ugg = p.groups[g], Ug[g]
        sz = size(Ugg[1])
        n, T, m = sz[1], sz[3], sz[4]
        flat(q) = has("dim") ? q : reshape(q, n, n, T * m^2)
        pv = (; Ja = map(J -> map(flat, J), pg.Ja), dhat = p.dhat)
        V = map(v -> reshape(v, sz), volume_weak(pv, cfg, map(flat, Ugg)))
        surf = nothing
        for a in 1:2
            ed = 3 + a
            el(A, r) = A[ntuple(k -> k == ed ? r : Colon(), 5)...]
            Fb = ntuple(side -> ntuple(c -> from_tree_face2d(Fall[g][2a - 2 + side][c], 2a - 2 + side, n, m), NV), 2)
            if m > 1
                uR = map(q -> nodeslice(q, a, n), Ugg)
                uL = map(q -> nodeslice(q, a, 1), Ugg)
                Fint = pw(mksf, cfg, pg, NV, map(q -> el(q, 1:(m - 1)), uR)..., map(q -> el(q, 2:m), uL)...,
                          map(q -> el(q, 1:(m - 1)), pg.Nplus[a])...)
            end
            term = ntuple(NV) do c
                Gplus = padel(Fb[2][c], ed, m - 1, 0)
                Gminus = padel(Fb[1][c], ed, 0, m - 1)
                if m > 1
                    Gplus = Gplus .+ padel(Fint[c], ed, 0, 1)
                    Gminus = Gminus .- padel(Fint[c], ed, 1, 0)
                end
                p.en[a] .* Gplus .+ p.e1[a] .* Gminus
            end
            surf = addt(surf, term)
        end
        Tt = zero(pg.X[1]) .+ t
        src_terms = ST === Nothing ? nothing :
                    pw(e -> Source{NV, ST, typeof(e)}(cfg.source_terms, e), cfg, pg, NV, Ugg..., pg.X..., Tt)
        ntuple(c -> src_terms === nothing ? .-pg.invJ .* (V[c] .+ p.factor .* surf[c]) :
                    .-pg.invJ .* (V[c] .+ p.factor .* surf[c]) .+ src_terms[c], NV)
    end
    du = Tuple(Iterators.flatten(out))
    dU === nothing && return du
    foreach((d, x) -> d .= x, dU, du)
    return nothing
end

treeblocks() = has("trees")
one_level(semi) = length(unique(Trixi.current_element_levels(semi.mesh, semi.solver, semi.cache))) == 1
structured() = has("faces") || treeblocks()     # state not in Trixi's (n, n, n, E) layout
function setup_any(semi, vol, RealT)
    if ndims(semi.mesh) == 2
        p, cfg, m = treeblocks() ? (one_level(semi) ? setup_trees2d(semi, vol, RealT) : setup_mltrees2d(semi, vol, RealT)) :
                    has("faces") ? setup_structured(semi, vol, RealT) : setup2d(semi, vol, RealT)
    else
        p, cfg, m = treeblocks() ? setup_trees(semi, vol, RealT) :
                    has("faces") ? setup_structured(semi, vol, RealT) : setup(semi, vol, RealT)
    end
    # E23: the metric terms in the layout of the Pallas kernel, once (they do not change)
    if has("pallas") && length(p.Ja) == 3
        n = size(p.Ja[1][1], 1)
        p = merge(p, (; Jall = cat((reshape(Array(p.Ja[d][j]), 1, n, n, n, :) for d in 1:3 for j in 1:3)...; dims = 1)))
    end
    return plain(p), cfg, m
end
# Plain `Array`s for Reactant: with Trixi's default (polyester) backend the cache holds
# `StrideArray`s, which `to_rarray` does not convert as a whole (it traces element by element)
plain(x::AbstractArray{<:Number}) = Array(x)
plain(x::Union{Tuple, NamedTuple}) = map(plain, x)
plain(x) = x
# 2D state: (n, n, E) per variable
rhs_any!(dU, U, p, t, cfg) = ndims(U[1]) == 3 ? rhs2d!(dU, U, p, t, cfg) :
                             haskey(p, :groups) ? rhs_mltrees2d!(dU, U, p, t, cfg) :
                             treeblocks() ? (length(p.Ja) == 2 ? rhs_trees2d!(dU, U, p, t, cfg) :
                                             rhs_trees!(dU, U, p, t, cfg)) :
                             has("faces") ? rhs_structured!(dU, U, p, t, cfg) : rhs!(dU, U, p, t, cfg)
# the state in the layout of the chosen path: per variable (n, n(, n), E) or (n, n(, n), Nx, Ny(, Nz))
function state_vars(u4, m, RealT)
    U = split_vars(u4, RealT)
    structured() || return U
    if haskey(m, :perms)        # E30: all groups' variables, group-major
        return Tuple(reshape(q[:, :, vec(P)], size(q, 1), size(q, 2), size(P)...) for P in m.perms for q in U)
    end
    ND = ndims(U[1]) - 1
    return map(q -> reshape(q[ntuple(_ -> Colon(), ND)..., vec(m.perm)], size(q)[1:ND]..., size(m.perm)...), U)
end
# all variables back to Trixi's element order from host arrays of the state
function trixi_vars(Uh, m)
    haskey(m, :perms) || return map(q -> trixi_order(q, m), Uh)
    NV = m.NV
    return ntuple(NV) do c
        q1 = Uh[c]
        out = similar(q1, size(q1, 1), size(q1, 2), m.E)
        for (g, P) in enumerate(m.perms)
            out[:, :, vec(P)] .= reshape(Uh[(g - 1) * NV + c], size(q1, 1), size(q1, 2), :)
        end
        out
    end
end
# back to Trixi's element order, (n, n(, n), E)
function trixi_order(q, m)
    structured() || return q
    ND = ndims(q) - ndims(m.perm)
    out = similar(q, size(q)[1:ND]..., m.E)
    out[ntuple(_ -> Colon(), ND)..., vec(m.perm)] .= reshape(q, size(q)[1:ND]..., :)
    return out
end

function rhs_only!(dU, U, p, t, cfg)
    rhs_any!(dU, U, p, t, cfg)
    return dU
end

# Carpenter–Kennedy 2N-storage RK (as the elixirs), traced time loop
const CK_A = (0.0, -567301805773 / 1357537059087, -2404267990393 / 2016746695238,
              -3550918686646 / 2091501179385, -1275806237668 / 842570457699)
const CK_B = (1432997174477 / 9575080441755, 5161836677717 / 13612068292357,
              1720146321549 / 2090206949498, 3134564353537 / 4481467310338,
              2277821191437 / 14882151754819)
const CK_C = (0.0, 1432997174477 / 9575080441755, 2526269341429 / 6820363962896,
              2006345519317 / 3224310063776, 2802321613138 / 2924317926251)

function step!(U, dU, K, p, t, dt, cfg)
    RealT = eltype(U[1])
    for s in 1:5
        if has("fusedrk")
            stage_fused!(U, K, p, t + RealT(CK_C[s]) * dt, dt, RealT(CK_A[s]), RealT(CK_B[s]), cfg)
            continue
        end
        rhs_only!(dU, U, p, t + RealT(CK_C[s]) * dt, cfg)
        for c in eachindex(U)
            K[c] .= RealT(CK_A[s]) .* K[c] .+ dt .* dU[c]
            U[c] .= U[c] .+ RealT(CK_B[s]) .* K[c]
        end
    end
    return nothing
end

function step_fused!(U, K, p, t, dt, cfg)
    RealT = eltype(U[1])
    for s in 1:5
        du = rhs_any!(nothing, U, p, t + RealT(CK_C[s]) * dt, cfg)
        for c in eachindex(U)
            K[c] .= RealT(CK_A[s]) .* K[c] .+ dt .* du[c]
            U[c] .= U[c] .+ RealT(CK_B[s]) .* K[c]
        end
    end
    return nothing
end

function simulate!(U, dU, K, p, t, dt, nsteps, cfg)
    @trace for _ in 1:nsteps
        has("step") ? step_fused!(U, K, p, t, dt, cfg) : step!(U, dU, K, p, t, dt, cfg)
        t = t + dt
    end
    return t
end

# ---------------------------------------------------------------- E14: time step from the CFL number
# Trixi's `max_dt` for curved 3D meshes (callbacks_step/stepsize_dg3d.jl): per element the largest
# |Ja^d · λ| / J over the nodes for each direction d, summed over d; dt = 2 / (n max over elements).
# Equations with a constant speed (advection) take the largest per-node sum instead.
struct MaxSpeeds{EQ}; eq::EQ; end                     # max_abs_speeds(u, equations)
(f::MaxSpeeds)(u...) = Trixi.max_abs_speeds(SVector(u), f.eq)

function max_dt_array(p, cfg, U)
    if haskey(p, :groups)       # E30: the smallest over the groups of tree blocks
        G = length(p.groups)
        NV = length(U) ÷ G
        return reduce(min, ntuple(g -> max_dt_array(p.groups[g], cfg, U[((g - 1) * NV + 1):(g * NV)]), G))
    end
    eq = equations(cfg)
    n, ND = size(U[1], 1), length(p.Ja)
    aJ = abs.(p.invJ)
    contra(d, λ) = abs.(contract(p.Ja[d], map(tuple, λ), 1)) .* aJ
    plus(a, b) = a .+ b
    # E21 (padded meshes): spare elements do not count
    live(x) = haskey(p, :emask) ? x .* p.emask : x
    if Trixi.have_constant_speed(eq) isa Trixi.True
        λ = Trixi.max_abs_speeds(eq)
        smax = maximum(live(reduce(plus, ntuple(d -> contra(d, λ), ND))))
    else
        λ = pointwise(MaxSpeeds(eq), ND, U...)
        per(d) = maximum(contra(d, λ); dims = ntuple(identity, ND))
        smax = maximum(live(reduce(plus, ntuple(per, ND))))
    end
    return 2 / (n * smax)
end

# one RK step with dt = min(cfl max_dt, tend - t); the last step lands exactly on tend, as the
# ODE integrator's tstop handling does. Returns the new time.
function cfl_step!(U, dU, K, p, t, tend, cfl, cfg)
    dt_cfl = cfl * max_dt_array(p, cfg, U)
    # GLM-MHD: c_h from the CFL time step before the clamp to tend, as Trixi's GlmSpeedCallback
    haskey(p, :glm_ch_dt) && (p = merge(p, (; c_h = p.glm_ch_dt / dt_cfl)))
    last = tend - t <= dt_cfl
    dt = ifelse(last, tend - t, dt_cfl)
    has("step") ? step_fused!(U, K, p, t, dt, cfg) : step!(U, dU, K, p, t, dt, cfg)
    return ifelse(last, tend, t + dt)
end

# all steps in one program; ns counts them
function simulate_cfl!(U, dU, K, p, t, tend, cfl, ns, cfg)
    @trace while t < tend
        t = cfl_step!(U, dU, K, p, t, tend, cfl, cfg)
        ns = ns + Int32(1)
    end
    return t, ns
end

# pieces for host-driven time loops with a fixed dt
function step_t!(U, dU, K, p, t, dt, cfg)
    has("step") ? step_fused!(U, K, p, t, dt, cfg) : step!(U, dU, K, p, t, dt, cfg)
    return t + dt
end
function stage!(U, K, p, t, dt, a, b, c, cfg)       # one RK stage: rhs! and the update
    has("fusedrk") && return stage_fused!(U, K, p, t + c * dt, dt, a, b, cfg)
    du = rhs_any!(nothing, U, p, t + c * dt, cfg)
    for k in eachindex(U)
        K[k] .= a .* K[k] .+ dt .* du[k]
        U[k] .= U[k] .+ b .* K[k]
    end
    return nothing
end
function update!(U, K, dU, dt, a, b)                # the update alone (after a separate rhs!)
    for k in eachindex(U)
        K[k] .= a .* K[k] .+ dt .* dU[k]
        U[k] .= U[k] .+ b .* K[k]
    end
    return nothing
end

mintime(f; reps = 10) = minimum(_ -> (t0 = time_ns(); f(); (time_ns() - t0) / 1e6), 1:reps)
config(f) = with_config(f; dot_general_precision = PrecisionConfig.HIGHEST)
split_vars(u4, RealT) = ntuple(c -> Array{RealT}(selectdim(u4, 1, c)), size(u4, 1))

function describe(m)
    hist = [count(==(o), m.code) for o in 1:8]
    @printf("  mesh: %dD, %d elements, n = %d, %d interfaces, %d boundary faces, %d mortars, face orientations %s\n",
            ndims(m.mesh), m.E, m.n, m.ninterfaces, m.nb, get(m, :mort, nothing) === nothing ? 0 : m.mort.M,
            join(("$(o):$(h)" for (o, h) in enumerate(hist) if h > 0), " "))
end

function task_check()
    cases, vols = parse_list(arg(1, "cart2,hohq")), parse_list(arg(2, "weak,fd"))
    for case in cases, vol in vols
        valid_case(case, vol) || continue
        ode = trixi_ode(case, vol)
        # the elixir may define methods (MHD: its fluxes and their traits); a function running
        # since before `trixi_include` would not see them, so continue in the newest world
        Base.invokelatest(check_case, case, vol, ode)
    end
end

function check_case(case, vol, ode)
    semi = ode.p
    t = 0.3
    # GLM-MHD: the elixir leaves c_h = NaN until its GlmSpeedCallback runs; any value will do here
    ch = hasfield(typeof(semi.equations), :c_h) ? 0.37 : nothing
    ch === nothing || (semi.equations = with_ch(semi.equations, ch))
    du_t, u4 = trixi_rhs(ode, t)
    for RealT in (has("pallas") || has("fused") || has("fusedrk") ? (Float32,) : (Float64, Float32))   # the Pallas kernels are Float32
        p, cfg, m = setup_any(semi, vol, RealT)
        ch === nothing || (p = merge(p, (; c_h = RealT(ch))))
        RealT === Float64 && describe(m)
        U = map(Reactant.to_rarray, state_vars(u4, m, RealT))
        dU = map(q -> Reactant.to_rarray(zero(q)), state_vars(u4, m, RealT))
        rp = Reactant.to_rarray(p)
        fc = config(() -> @compile(sync = true, rhs_only!(dU, U, rp, RealT(t), cfg)))
        fc(dU, U, rp, RealT(t), cfg)
        dUt = trixi_vars(map(q -> Float64.(Array(q)), dU), m)
        err = maximum(maximum(abs, dUt[c] .- selectdim(du_t, 1, c)) for c in eachindex(dUt))
        @printf("check %-6s %-4s %-7s %s max|du - du_Trixi| / max|du_Trixi| = %.2e\n", case, vol, RealT,
                optstr(), err / maximum(abs, du_t))
        flush(stdout)
    end
end

function task_bench()
    cases, vols = parse_list(arg(1, "cart8,cart16")), parse_list(arg(2, "weak,fd"))
    RealT = arg(3, "Float32") == "Float64" ? Float64 : Float32
    println("CSV,task,backend,RealT,case,elements,dofs,volume,ablate,compile_rhs_s,rhs_ms,ns_per_dof_rhs,compile_sim_s,step_ms")
    for case in cases, vol in vols
        try
            semi = trixi_ode(case, vol).p
            p, cfg, m = setup_any(semi, vol, RealT)
            describe(m)
            u0 = Base.invokelatest(Trixi.compute_coefficients, 0.0, semi)   # the initial condition may come from the elixir
            u4 = GC.@preserve u0 copy(Trixi.wrap_array(u0, semi))
            U = map(Reactant.to_rarray, state_vars(u4, m, RealT))
            dU, K = (map(q -> Reactant.to_rarray(zero(q)), state_vars(u4, m, RealT)) for _ in 1:2)
            rp = Reactant.to_rarray(p)
            tc_rhs = @elapsed fc = config(() -> @compile(sync = true, rhs_only!(dU, U, rp, RealT(0), cfg)))
            fc(dU, U, rp, RealT(0), cfg)
            t_rhs = mintime(() -> fc(dU, U, rp, RealT(0), cfg))
            nd = m.E * m.n^ndims(m.mesh)
            @printf("%-6s E=%7d dofs=%9d %-4s %-7s %s %s compile rhs %5.1f s  rhs %9.3f ms (%6.2f ns/DOF)\n",
                    case, m.E, nd, vol, RealT, optstr(), ABLATE, tc_rhs, t_rhs, t_rhs * 1e6 / nd)
            flush(stdout)
            # the traced RK loop (5 rhs! per step) needs more device memory than one rhs!
            nsteps, dt = 10, RealT(1e-4)
            t0() = Reactant.ConcreteRNumber(RealT(0))
            # E12_FD_LOOP_MAX_E: skip the flux differencing loop above this many elements (its
            # compile takes 30+ min on the TPU)
            skip_loop = vol == "fd" && m.E > parse(Int, env("E12_FD_LOOP_MAX_E", string(typemax(Int))))
            tc_sim, t_sim = skip_loop ? (NaN, NaN) : try
                tc = @elapsed fs = config(() -> @compile(sync = true, simulate!(U, dU, K, rp, t0(), dt, nsteps, cfg)))
                fs(U, dU, K, rp, t0(), dt, nsteps, cfg)
                tc, mintime(() -> fs(U, dU, K, rp, t0(), dt, nsteps, cfg); reps = 3) / nsteps
            catch err
                lines = filter(!isempty, strip.(split(sprint(showerror, err), '\n')))
                i = findfirst(l -> occursin(r"RESOURCE|memory|rror", l), lines)
                println("  loop FAIL ", first(i === nothing ? lines[end] : lines[i], 300))
                NaN, NaN
            end
            @printf("%-6s %-4s step %9.3f ms (compile loop %5.1f s)\n", case, vol, t_sim, tc_sim)
            println(join(("CSV", "bench_p4est3d", BACKEND, RealT, case, m.E, nd, vol, optstr() * ABLATE, round(tc_rhs, digits = 2),
                          round(t_rhs, digits = 4), round(t_rhs * 1e6 / nd, digits = 3), round(tc_sim, digits = 2),
                          round(t_sim, digits = 4)), ","))
        catch err
            # an XLA compile error starts with the whole MLIR module: show the line that says why
            lines = filter(!isempty, strip.(split(sprint(showerror, err), '\n')))
            i = findfirst(l -> occursin(r"RESOURCE|xhausted|memory|rror|INVALID|UNIMPLEMENTED", l) &&
                               !startswith(l, "module"), lines)
            println("$case $vol FAIL ", first(i === nothing ? lines[1] : lines[i], 600))
            Base.show_backtrace(stdout, catch_backtrace())
            println()
        end
        flush(stdout)
    end
end

function task_profile()
    case, vols = arg(1, "cart16"), parse_list(arg(2, "weak,fd"))
    RealT = Float32
    for vol in vols
        semi = trixi_ode(case, vol).p
        p, cfg, m = setup_any(semi, vol, RealT)
        describe(m)
        u0 = Base.invokelatest(Trixi.compute_coefficients, 0.0, semi)   # the initial condition may come from the elixir
        u4 = GC.@preserve u0 copy(Trixi.wrap_array(u0, semi))
        U = map(Reactant.to_rarray, state_vars(u4, m, RealT))
        dU = map(q -> Reactant.to_rarray(zero(q)), state_vars(u4, m, RealT))
        rp = Reactant.to_rarray(p)
        fc = config(() -> @compile(sync = true, rhs_only!(dU, U, rp, RealT(0), cfg)))
        fc(dU, U, rp, RealT(0), cfg)
        @printf("\n== profile case=%s elements=%d %s %s %s: rhs %.3f ms\n", case, m.E, vol, optstr(), ABLATE,
                mintime(() -> fc(dU, U, rp, RealT(0), cfg)))
        try
            Reactant.@profile nrepeat = 5 fc(dU, U, rp, RealT(0), cfg)
        catch err
            println("profile FAIL ", first(first(split(sprint(showerror, err), '\n')), 300))
        end
        hlo = config(() -> @code_xla(rhs_only!(dU, U, rp, RealT(0), cfg)))
        open(io -> print(io, hlo), "logs/e12_xla_$(BACKEND)_$(case)_$(vol)_$(optstr())$(isempty(ABLATE) ? "" : "_" * ABLATE).txt", "w")
        if get(ENV, "E12_PROFILE_LOOP", "0") == "1"   # the traced RK loop (2 steps) as well
            K = map(q -> Reactant.to_rarray(zero(q)), state_vars(u4, m, RealT))
            t0() = Reactant.ConcreteRNumber(RealT(0))
            dt = RealT(1e-4)
            fs = config(() -> @compile(sync = true, simulate!(U, dU, K, rp, t0(), dt, 2, cfg)))
            fs(U, dU, K, rp, t0(), dt, 2, cfg)
            @printf("\n== profile case=%s elements=%d %s %s loop: 2 steps %.3f ms\n", case, m.E, vol, optstr(),
                    mintime(() -> fs(U, dU, K, rp, t0(), dt, 2, cfg); reps = 3))
            try
                Reactant.@profile nrepeat = 3 fs(U, dU, K, rp, t0(), dt, 2, cfg)
            catch err
                println("profile FAIL ", first(first(split(sprint(showerror, err), '\n')), 300))
            end
            hlo = config(() -> @code_xla(simulate!(U, dU, K, rp, t0(), dt, 2, cfg)))
            open(io -> print(io, hlo), "logs/e12_xla_$(BACKEND)_$(case)_$(vol)_$(optstr())_loop.txt", "w")
        end
        flush(stdout)
    end
end

# ---------------------------------------------------------------- E14: whole simulations, time loops
# reference l2/linf of the Float32 GPU tests (test/test_cuda_3d.jl)
const GPU_TEST_REF = Dict(
    ("adv", "weak") => (l2 = [0.00016263963870641478], linf = [0.0014537194925779984]),
    ("cart2", "fd") => (l2 = [0.0014518665391031068, 0.0014470701356811022, 0.0014470866449955344,
                              0.00144707575575548, 0.0029342928549885568],
                        linf = [0.010317440030529479, 0.011303550618318114, 0.011295533976851013,
                                0.011299068214785102, 0.0209091211162149]),
    ("mhd", "fd") => (l2 = [0.00021050235826592327, 0.0006558863204839041, 0.0002821364444400733,
                            0.000794748435433683, 0.0006839039307848098, 0.0006743445524692008,
                            0.000318156924452865, 0.0007885451771559438, 4.811726173404515e-5],
                      linf = [0.0012031070350810857, 0.004106999758487398, 0.001783097816025008,
                              0.004780625055122056, 0.005095902318184908, 0.003922455893839549,
                              0.002515549802432071, 0.004448527671538249, 0.00019839944646198146]))
merge!(GPU_TEST_REF, Dict(   # test/test_cuda_2d.jl
    ("adv2d", "weak") => (l2 = [8.311947673061856e-6], linf = [6.627000273229378e-5]),
    ("euler2d", "weak") => (l2 = [2.4917018095933837e-6, 2.7148269885239423e-6, 2.695290306860358e-6, 6.243861976167833e-6],
                            linf = [1.6489475493930428e-5, 1.7499923706143505e-5, 1.893043518075288e-5,
                                    6.214141845717336e-5]),
    ("euler2d", "fd") => (l2 = [2.7905685982444506e-6, 2.7719663804722356e-6, 2.862595247100584e-6, 6.59779451858695e-6],
                          linf = [1.904964447030366e-5, 2.1734684234164803e-5, 1.988410949715913e-5,
                                  5.9757232666157734e-5]),
    ("mhd2d", "fd") => (l2 = [8.281976064899433e-5, 6.674408302881695e-5, 6.693536534139316e-5, 0.00011717744999013579,
                              6.889569500245608e-5, 7.78292854879118e-5, 7.820255919638926e-5, 0.00011506970727212514,
                              5.3791801822110654e-5],
                        linf = [0.00043082237243652344, 0.0005365351910699076, 0.0005327751111221801,
                                0.0009163264949127586, 0.00042850648667691615, 0.0005048022425613308,
                                0.0005058775894211109, 0.0008949209768577965, 0.00018917795326144592])))
valid_case(case, vol) = startswith(case, "adv") ? vol == "weak" : startswith(case, "mhd") ? vol == "fd" :
                        case == "sedov2d" ? vol == "sc" : startswith(case, "sedov") ? vol in ("sc", "fd") :
                        startswith(case, "blastamr") ? vol == "sc" :
                        vol in ("weak", "fd")
caseok(case, vol) = valid_case(case, vol) || error("case $case has no $vol volume integral")

# Trixi's Float64 tests (test/test_p4est_3d.jl, test_p4est_2d.jl) for cases the GPU tests do not have
const CPU_TEST_REF = Dict(
    ("advflag", "weak") => (l2 = [0.0005379687442422346], linf = [0.007438525029884735]),
    ("advnc2d", "weak") => (l2 = [3.198940059144588e-5], linf = [0.00030636069494005547]),
    ("eulerflagnc", "weak") => (l2 = [0.0034516244508588046, 0.0023420334036925493, 0.0024261923964557187,
                                      0.004731710454271893],
                                linf = [0.04155789011775046, 0.024772109862748914, 0.03759938693042297,
                                        0.08039824959535657]),
    ("advamrflag", "weak") => (l2 = [0.0012808538770535593], linf = [0.01752690016659812]),
    ("sedov2d", "sc") => (l2 = [3.76149952e-01, 2.46970327e-01, 2.46970327e-01, 1.28889042e+00],
                          linf = [1.22139001e+00, 1.17742626e+00, 1.17742626e+00, 6.20638482e+00]),
    ("blastamr2d", "sc") => (l2 = [0.11134260363848127, 0.11752357091804219, 0.11829112104640764, 0.7557891142955036],
                             linf = [0.5728647031475109, 0.8353132977670252, 0.8266797080712205, 3.9792506230548317]),
    ("sedov", "sc") => (l2 = [7.82070951e-02, 4.33260474e-02, 4.33260474e-02, 4.33260474e-02, 3.75260911e-01],
                        linf = [7.45329845e-01, 3.21754792e-01, 3.21754792e-01, 3.21754792e-01, 4.76151527e+00]),
    ("blastamr", "sc") => (l2 = [0.01374649869395016, 0.01993458602992416, 0.020403214655756098, 0.020408263790073853,
                                 0.14975849029503904],
                           linf = [0.4411601724293266, 0.668308654218055, 0.7351134068050753, 0.5955002383710662,
                                   3.1811162616598985]))

# TrixiTest's tolerances for `RealT_for_test_tolerances = Float32`
const TOL32 = (atol = 500 * eps(Float32), rtol = sqrt(eps(Float32)))
within(a, b) = all(isapprox.(a, b; TOL32...))
reldiff(a, b) = maximum(abs.(a .- b) ./ abs.(b))
vecstr(v) = join((@sprintf("%.6e", x) for x in v), " ")
verdict(a, b) = @sprintf("rel. diff l2 %.1e, linf %.1e -> %s", reldiff(a.l2, b.l2), reldiff(a.linf, b.linf),
                         within(a.l2, b.l2) && within(a.linf, b.linf) ? "PASS" : "FAIL")

# Trixi's error norms (its AnalysisCallback, Float64 on the CPU) of our final state
function error_norms(semi, U, m, t)
    u4 = stack(trixi_vars(map(q -> Float64.(Array(q)), U), m); dims = 1)
    cb = AnalysisCallback(semi)
    l2, linf = Trixi.calc_error_norms(vec(u4), t, cb.affect!.analyzer, semi, cb.affect!.cache)
    return (; l2 = Float64.(collect(l2)), linf = Float64.(collect(linf)))
end

function task_run()
    cases, vols = parse_list(arg(1, "adv,cart2")), parse_list(arg(2, "weak,fd"))
    loops = parse_list(arg(3, "host,trace"))
    for case in cases, vol in vols
        valid_case(case, vol) || continue
        try
            ode, mod = trixi_setup(case, vol)
            # the elixir may define methods (fluxes, traits): continue in the newest world
            Base.invokelatest(run_case, case, vol, ode, mod, loops)
        catch err
            println("$case $vol FAIL ", first(first(split(sprint(showerror, err), '\n')), 300))
            Base.show_backtrace(stdout, catch_backtrace())
            println()
        end
        flush(stdout)
    end
end

function run_case(case, vol, ode, mod, loops)
    RealT = env("E14_REALT", "Float32") == "Float64" ? Float64 : Float32   # E14_REALT=Float64: rounding check
    num(x) = Reactant.ConcreteRNumber(RealT(x))
    semi = ode.p
    t0, tend = Float64.(ode.tspan)
    cfl = Base.invokelatest(getglobal, mod, :stepsize_callback).affect!.cfl_hyperbolic(nothing, nothing)
    p, cfg, m = setup_any(semi, vol, RealT)
    describe(m)
    if glm_eq1(cfg) !== nothing    # GLM-MHD: c_h as Trixi's GlmSpeedCallback sets it, or constant
        if isdefined(mod, :glm_speed_callback)
            gcb = Base.invokelatest(getglobal, mod, :glm_speed_callback).affect!
            deltat = Trixi.calc_dt_for_cleaning_speed(gcb.cfl(t0), Trixi.mesh_equations_solver_cache(semi)...)
            p = merge(p, (; glm_ch_dt = RealT(gcb.glm_scale * deltat)))
            @printf("  GLM: c_h = %.6e / dt every step\n", gcb.glm_scale * deltat)
        else
            p = merge(p, (; c_h = RealT(m.equations.c_h)))
        end
    end
    u0 = Trixi.compute_coefficients(t0, semi)
    u4 = GC.@preserve u0 copy(Trixi.wrap_array(u0, semi))
    fresh() = (map(Reactant.to_rarray, state_vars(u4, m, RealT)),
               (map(q -> Reactant.to_rarray(zero(q)), state_vars(u4, m, RealT)) for _ in 1:2)...)
    rp = Reactant.to_rarray(p)
    # Trixi's own runs on the CPU: Float32 (if the elixir takes a `real_type`) and Float64
    tr = trixi_solve(case, vol, RealT)
    tr64 = env("E14_F64", "1") == "1" || tr === nothing ? trixi_solve(case, vol, Float64) : nothing
    for (T, r) in ((RealT, tr), (Float64, tr64))
        r === nothing && continue
        @printf("trixi %-6s %-4s CPU %-7s  %5d steps  l2 %s  linf %s  (%.1f s)\n", case, vol, T, r.nsteps,
                vecstr(r.l2), vecstr(r.linf), r.tsolve)
    end
    tr === nothing || tr64 === nothing || println("      Trixi Float32 vs Float64: ", verdict(tr, tr64))
    ref = get(GPU_TEST_REF, (case, vol), nothing)
    ref === nothing || tr === nothing || println("      Trixi CPU vs GPU test reference: ", verdict(tr, ref))
    cref = get(CPU_TEST_REF, (case, vol), nothing)
    trc = something(tr, tr64)                     # the reference for the CSV line
    flush(stdout)
    for loop in loops
        U, dU, K = fresh()
        tendR, cflR = num(tend), num(cfl)
        if loop == "host"
            tc = @elapsed f = config(() -> @compile(sync = true, cfl_step!(U, dU, K, rp, num(t0), tendR, cflR, cfg)))
            t, ns = num(t0), 0
            tw = @elapsed while convert(Float64, t) < tend && ns < 100_000
                t = f(U, dU, K, rp, t, tendR, cflR, cfg)
                ns += 1
            end
        else
            nsR() = Reactant.ConcreteRNumber(Int32(0))
            tc = @elapsed f = config(() -> @compile(sync = true,
                                                    simulate_cfl!(U, dU, K, rp, num(t0), tendR, cflR, nsR(), cfg)))
            tw = @elapsed ((t, nsc) = f(U, dU, K, rp, num(t0), tendR, cflR, nsR(), cfg))
            ns = Int(convert(Int32, nsc))
        end
        e = error_norms(semi, U, m, convert(Float64, t))
        @printf("run   %-6s %-4s %s %-5s %s  %5d steps  t = %.6f  l2 %s  linf %s  compile %.1f s, loop %.2f s\n",
                case, vol, uppercase(BACKEND), loop, optstr(), ns, convert(Float64, t), vecstr(e.l2), vecstr(e.linf), tc, tw)
        tr === nothing || println("      vs Trixi CPU $RealT: ", verdict(e, tr))
        tr64 === nothing || println("      vs Trixi CPU Float64: ", verdict(e, tr64))
        ref === nothing || println("      vs GPU test reference: ", verdict(e, ref))
        cref === nothing || println("      vs Trixi's Float64 test reference: ", verdict(e, cref))
        println(join(("CSV", "run_p4est", BACKEND, case, m.E, vol, loop, optstr(), ns, trc.nsteps,
                      vecstr(e.l2), vecstr(e.linf), vecstr(trc.l2), vecstr(trc.linf), round(tc, digits = 2),
                      round(tw, digits = 3)), ","))
        flush(stdout)
    end
end

# time per RK step (fixed dt) for different ways of running the time loop:
#   trace      `@trace for` over all steps (one program, E12's `simulate!`)
#   hoststep   host loop, one compiled program per RK step (5 stages)
#   hoststage  host loop, one compiled program per stage (rhs! + update), 5 calls per step
#   hostrhs    host loop, compiled rhs! and update separately, 10 calls per step
# Programs run asynchronously; the host waits only at the end. All variants run the same steps
# from the same state, so their final states are compared too.
function task_loops()
    cases, vols = parse_list(arg(1, "cart64x32x16")), parse_list(arg(2, "weak,fd"))
    variants = parse_list(env("E14_LOOPS", "hoststep,hoststage,hostrhs,trace"))
    RealT = Float32
    num(x) = Reactant.ConcreteRNumber(RealT(x))
    nsteps, dt = 10, RealT(1e-4)
    println("CSV,task,backend,case,elements,volume,opts,variant,compile_s,step_ms,rhs_ms,maxdiff")
    for case in cases, vol in vols
        try
            semi = trixi_ode(case, vol).p
            p, cfg, m = setup_any(semi, vol, RealT)
            describe(m)
            u0 = Base.invokelatest(Trixi.compute_coefficients, 0.0, semi)   # the initial condition may come from the elixir
            u4 = GC.@preserve u0 copy(Trixi.wrap_array(u0, semi))
            fresh() = (map(Reactant.to_rarray, state_vars(u4, m, RealT)),
                       (map(q -> Reactant.to_rarray(zero(q)), state_vars(u4, m, RealT)) for _ in 1:2)...)
            rp = Reactant.to_rarray(p)
            dtR = num(dt)
            coef = [(num(CK_A[s]), num(CK_B[s]), num(CK_C[s])) for s in 1:5]
            U, dU, K = fresh()
            tc_rhs = @elapsed frhs = config(() -> @compile(sync = true, rhs_only!(dU, U, rp, num(0), cfg)))
            frhs(dU, U, rp, num(0), cfg)
            t_rhs = mintime(() -> frhs(dU, U, rp, num(0), cfg))
            @printf("loops %-14s %-4s %s  rhs! %.3f ms (compile %.1f s), 5 x rhs! = %.3f ms\n", case, vol, optstr(),
                    t_rhs, tc_rhs, 5t_rhs)
            flush(stdout)
            Uref = nothing
            for v in variants
              try    # one variant may run out of device memory (the whole FD step at 262k elements)
                U = dU = K = nothing
                GC.gc()
                U, dU, K = fresh()
                if v == "trace"
                    maxE = parse(Int, env("E12_FD_LOOP_MAX_E", string(typemax(Int))))
                    if vol == "fd" && m.E > maxE
                        println("loops $case $vol trace skipped (E12_FD_LOOP_MAX_E)")
                        continue
                    end
                    tc = @elapsed fs = config(() -> @compile(sync = true, simulate!(U, dU, K, rp, num(0), dtR, nsteps, cfg)))
                    runf = () -> fs(U, dU, K, rp, num(0), dtR, nsteps, cfg)
                elseif v == "hoststep"
                    tc = @elapsed f1 = config(() -> @compile(step_t!(U, dU, K, rp, num(0), dtR, cfg)))
                    runf = () -> begin
                        t = num(0)
                        for _ in 1:nsteps
                            t = f1(U, dU, K, rp, t, dtR, cfg)
                        end
                        Reactant.synchronize(U[1])
                    end
                elseif v == "hoststage"
                    tc = @elapsed f2 = config(() -> @compile(stage!(U, K, rp, num(0), dtR, coef[1]..., cfg)))
                    runf = () -> begin
                        for i in 1:nsteps
                            ti = num((i - 1) * dt)
                            for s in 1:5
                                f2(U, K, rp, ti, dtR, coef[s]..., cfg)
                            end
                        end
                        Reactant.synchronize(U[1])
                    end
                elseif v == "hostrhs"
                    tc = @elapsed begin
                        fr = config(() -> @compile(rhs_only!(dU, U, rp, num(0), cfg)))
                        fu = config(() -> @compile(update!(U, K, dU, dtR, coef[1][1], coef[1][2])))
                    end
                    runf = () -> begin
                        for i in 1:nsteps, s in 1:5
                            fr(dU, U, rp, num((i - 1) * dt + RealT(CK_C[s]) * dt), cfg)
                            fu(U, K, dU, dtR, coef[s][1], coef[s][2])
                        end
                        Reactant.synchronize(U[1])
                    end
                else
                    error("unknown loop variant $v")
                end
                runf()
                t_step = mintime(runf; reps = 3) / nsteps
                Ufin = Array(U[1])
                Uref === nothing && (Uref = Ufin)
                d = maximum(abs, Ufin .- Uref) / maximum(abs, Uref)
                @printf("loops %-14s %-4s %-9s compile %6.1f s  step %9.3f ms  (%.2f x 5 rhs!)  max|U1 - U1_first| %.1e\n",
                        case, vol, v, tc, t_step, t_step / 5t_rhs, d)
                println(join(("CSV", "loops_p4est", BACKEND, case, m.E, vol, optstr(), v, round(tc, digits = 2),
                              round(t_step, digits = 4), round(t_rhs, digits = 4), d), ","))
              catch err
                println("loops $case $vol $v FAIL ", first(first(split(sprint(showerror, err), '\n')), 300))
              end
                flush(stdout)
            end
        catch err
            println("$case $vol FAIL ", first(first(split(sprint(showerror, err), '\n')), 300))
            Base.show_backtrace(stdout, catch_backtrace())
            println()
        end
        flush(stdout)
    end
end

# ---------------------------------------------------------------- E21: AMR without recompiling
# The gather path takes the whole mesh as array data (gather indices, normals, orientation masks,
# mortar indices); only the array sizes are compiled in. With every mesh-dependent array padded to a
# fixed capacity, an adapted mesh only changes array contents and reuses the compiled program:
# spare elements copy element 1 (finite values) and are their own neighbours, spare boundary nodes
# copy the first one, spare mortars point at the first spare element, the CFL time step ignores the
# spare elements (`emask`), and all 8 mortar orientations are always handled.
padlast(A, cap) = (k = size(A, ndims(A));
                   k == cap ? A : cat(A, repeat(selectdim(A, ndims(A), 1:1), ntuple(_ -> 1, ndims(A) - 1)..., cap - k);
                                      dims = ndims(A)))

# capacities for mesh arrays m: `grow` times the current sizes
function amr_caps(m, grow; orients = ())
    nbg = Tuple(size(g.xb, ndims(g.xb)) for g in m.bgroups)
    M = m.mort === nothing ? 0 : m.mort.M
    return (; E = 64 * cld(max(ceil(Int, grow * m.E), m.E + 1), 64), M = max(ceil(Int, grow * M), 16),
            nb = map(k -> max(ceil(Int, grow * k), 1), nbg),
            orients = Tuple(sort(unique([orients..., (o for o in 2:8 if o in m.code)...]))))
end

# `nothing` if the mesh does not fit the capacities (then new capacities and a recompile)
function setup_padded(semi, vol, RealT, caps)
    m = mesh_arrays(semi; mortars = true)
    E, S = m.E, m.S
    Ecap = caps.E
    Scap = 6Ecap
    M = m.mort === nothing ? 0 : m.mort.M
    nbg = [size(g.xb, 4) for g in m.bgroups]
    (E < Ecap && M <= caps.M && all(nbg .<= collect(caps.nb)) &&
     issubset(Tuple(o for o in 2:8 if o in m.code), caps.orients)) || return nothing
    p0, cfg, _ = setup_core(m, semi, vol, RealT, caps.orients)
    # gather sources: [slots; boundary groups; small mortar faces], each part at its capacity
    off, offcap = cumsum([0; nbg]), cumsum([0; collect(caps.nb)])
    function newsrc(s)
        s <= S && return s
        k = s - S
        for g in eachindex(nbg)
            k <= nbg[g] && return Scap + offcap[g] + k
            k -= nbg[g]
        end
        return Scap + offcap[end] + k                       # small mortar face k
    end
    src = [map(newsrc, m.src); (S + 1):Scap]
    spare = S + 1                                            # first slot of the first spare element
    mo = m.mort
    msmall, mlarge = fill(spare, 4, caps.M), fill(spare, caps.M)
    mcode, minv = ones(Int, caps.M), ones(Int, caps.M)
    if M > 0
        msmall[:, 1:M] .= mo.msmall
        mlarge[1:M] .= mo.mlarge
        mcode[1:M] .= mo.mcode
        minv[1:M] .= mo.minv
    end
    allc = (2, 3, 4, 5, 6, 7, 8)
    masks8(code, shape) = (Val(allc), Tuple(reshape(code .== o, shape) for o in allc))
    scodes, smasks = masks8(repeat(mcode', 4)[:], (1, 1, 1, 4caps.M))
    lcodes, lmasks = masks8(mcode, (1, 1, 1, caps.M))
    icodes, imasks = masks8(minv, (1, 1, 1, caps.M))
    over = collect(1:Scap)
    M > 0 && (over[mo.mlarge] .= Scap .+ (1:M))
    pos = repeat(1:4, caps.M)
    mortar_l2 = m.solver.mortar
    mort = (; msmall = Int32.(vec(msmall)), mlarge4 = Int32.(repeat(mlarge', 4)[:]), mlarge = Int32.(mlarge),
            over = Int32.(over), upperA = reshape(in.(pos, Ref((2, 4))), 1, 1, 1, 4caps.M),
            upperB = reshape(in.(pos, Ref((3, 4))), 1, 1, 1, 4caps.M),
            scodes, smasks, lcodes, lmasks, icodes, imasks,
            Fl = RealT.(mortar_l2.forward_lower), Fu = RealT.(mortar_l2.forward_upper),
            Rl = RealT.(mortar_l2.reverse_lower), Ru = RealT.(mortar_l2.reverse_upper))
    padslots(A) = cat(A, repeat(A[:, :, 1:6], 1, 1, Ecap - E); dims = 3)   # spare elements: element 1's faces
    # without p0's own `mort` (present only with mortars), so that the field order, and with it the
    # type of p, stays the same when an adaptation adds or removes the last mortar
    p = merge(Base.structdiff(p0, NamedTuple{(:mort,)}), (; Ja = map(J -> map(q -> padlast(q, Ecap), J), p0.Ja), invJ = padlast(p0.invJ, Ecap),
                   X = map(q -> padlast(q, Ecap), p0.X),
                   Xb = Tuple(map(q -> padlast(q, caps.nb[g]), p0.Xb[g]) for g in eachindex(p0.Xb)),
                   N = map(padslots, p0.N), src = Int32.(src),
                   masks = map(mk -> cat(mk, falses(1, 1, 1, Scap - S); dims = 4), p0.masks),
                   mort, emask = reshape(RealT[ones(E); zeros(Ecap - E)], 1, 1, 1, Ecap)))
    haskey(p0, :sc) && (p = merge(p, (; sc = sc_arrays(m, m.solver, RealT; K = 24, Ecap))))
    return p, cfg, m
end

# the same in 2D: reversed neighbour faces (code 2) are always handled
function setup_padded2d(semi, vol, RealT, caps)
    m = mesh_arrays2d(semi; mortars = true)
    E, S = m.E, m.S
    Ecap = caps.E
    Scap = 4Ecap
    M = m.mort === nothing ? 0 : m.mort.M
    nbg = [size(g.xb, 3) for g in m.bgroups]
    (E < Ecap && M <= caps.M && all(nbg .<= collect(caps.nb))) || return nothing
    p0, cfg, _ = setup2d_core(m, semi, vol, RealT, (2,))
    off, offcap = cumsum([0; nbg]), cumsum([0; collect(caps.nb)])
    function newsrc(s)
        s <= S && return s
        k = s - S
        for g in eachindex(nbg)
            k <= nbg[g] && return Scap + offcap[g] + k
            k -= nbg[g]
        end
        return Scap + offcap[end] + k                       # small mortar face k
    end
    src = [map(newsrc, m.src); (S + 1):Scap]
    spare = S + 1                                            # first slot of the first spare element
    msmall, mlarge, mcode = fill(spare, 2, caps.M), fill(spare, caps.M), ones(Int, caps.M)
    if M > 0
        msmall[:, 1:M] .= m.mort.msmall
        mlarge[1:M] .= m.mort.mlarge
        mcode[1:M] .= m.mort.mcode
    end
    mort = mortar_arrays2d(msmall, mlarge, mcode, M, Scap, m.solver.mortar, RealT)
    padslots(A) = cat(A, repeat(A[:, 1:4], 1, Ecap - E); dims = 2)   # spare elements: element 1's faces
    p = merge(Base.structdiff(p0, NamedTuple{(:mort,)}), (; Ja = map(J -> map(q -> padlast(q, Ecap), J), p0.Ja), invJ = padlast(p0.invJ, Ecap),
                   X = map(q -> padlast(q, Ecap), p0.X),
                   Xb = Tuple(map(q -> padlast(q, caps.nb[g]), p0.Xb[g]) for g in eachindex(p0.Xb)),
                   N = map(padslots, p0.N), src = Int32.(src),
                   masks = map(mk -> cat(mk, falses(1, 1, Scap - S); dims = 3), p0.masks),
                   mort, emask = reshape(RealT[ones(E); zeros(Ecap - E)], 1, 1, Ecap)))
    haskey(p0, :sc) && (p = merge(p, (; sc = sc_arrays(m, m.solver, RealT; K = 12, Ecap))))
    return p, cfg, m
end
mesh_arrays_any(semi) = ndims(semi.mesh) == 2 ? mesh_arrays2d(semi; mortars = true) : mesh_arrays(semi; mortars = true)
setup_padded_any(semi, vol, RealT, caps) = ndims(semi.mesh) == 2 ? setup_padded2d(semi, vol, RealT, caps) :
                                           setup_padded(semi, vol, RealT, caps)

function task_amr()
    cases, vols = parse_list(arg(1, "advamr")), parse_list(arg(2, "weak"))
    for case in cases, vol in vols
        valid_case(case, vol) || continue
        try
            ode, mod = trixi_setup(case, vol)
            Base.invokelatest(amr_case, case, vol, ode, mod)
        catch err
            println("$case $vol FAIL ", first(first(split(sprint(showerror, err), '\n')), 300))
            Base.show_backtrace(stdout, catch_backtrace())
            println()
        end
        flush(stdout)
    end
end

# the elixir's AMR schedule (AMRCallback: initial adaptation, then every `interval` accepted steps
# but not after the last one), Trixi's own `AMRCallback` adapting mesh and solution on the CPU, and
# the RK steps (one compiled program per step) on the device
function amr_case(case, vol, ode, mod)
    RealT = env("E14_REALT", "Float32") == "Float64" ? Float64 : Float32
    grow = parse(Float64, env("E21_GROW", "2"))
    num(x) = Reactant.ConcreteRNumber(RealT(x))
    semi = ode.p
    t0, tend = Float64.(ode.tspan)
    cfl = Base.invokelatest(getglobal, mod, :stepsize_callback).affect!.cfl_hyperbolic(nothing, nothing)
    amr = Base.invokelatest(getglobal, mod, :amr_callback).affect!
    tr = trixi_solve(case, vol, Float64)
    @printf("trixi %-6s %-4s CPU Float64  %5d steps  %d elements at the end  l2 %s  linf %s  (%.1f s)\n", case, vol,
            tr.nsteps, tr.nelements, vecstr(tr.l2), vecstr(tr.linf), tr.tsolve)
    u_ode = Trixi.compute_coefficients(t0, semi)
    if amr.adapt_initial_condition                      # as AMRCallback's `initialize!`
        it = 0
        while amr(u_ode, semi, t0, 0; only_refine = amr.adapt_initial_condition_only_refine) &&
                  (it += 1) < max(10, Trixi.max_level(amr.controller))
            Trixi.compute_coefficients!(u_ode, t0, semi)
        end
    end
    NV, ND = nvariables(semi.equations), ndims(semi.mesh)
    shape(m) = (NV, ntuple(_ -> m.n, ND)..., m.E)
    live(q, m) = collect(selectdim(Array(q), ND + 1, 1:(m.E)))       # without the spare elements
    m = mesh_arrays_any(semi)
    caps = amr_caps(m, grow)
    r = setup_padded_any(semi, vol, RealT, caps)
    p, cfg, m = r
    p = plain(p)
    @printf("  start: %d elements, %d mortars; capacity %d elements, %d mortars\n", m.E, m.mort === nothing ? 0 : m.mort.M,
            caps.E, caps.M)
    padstate(u_ode, m) = map(q -> Reactant.to_rarray(padlast(q, caps.E)),
                             split_vars(reshape(u_ode, shape(m)), RealT))
    U = padstate(u_ode, m)
    dU, K = (map(q -> Reactant.to_rarray(zero(Array(q))), U) for _ in 1:2)
    rp = Reactant.to_rarray(p)
    tendR, cflR = num(tend), num(cfl)
    compiles = 1
    tc = @elapsed f = config(() -> @compile(sync = true, cfl_step!(U, dU, K, rp, num(t0), tendR, cflR, cfg)))
    t, k = num(t0), 0
    host, steptime, nadapt = 0.0, 0.0, 0
    elems = [m.E]
    while convert(Float64, t) < tend && k < 100_000
        steptime += @elapsed (t = f(U, dU, K, rp, t, tendR, cflR, cfg))
        k += 1
        tnow = convert(Float64, t)
        if amr.interval > 0 && k % amr.interval == 0 && tnow < tend
            th = time_ns()
            u4 = stack(c -> Float64.(live(U[c], m)), 1:NV; dims = 1)
            u_ode = vec(u4)
            changed = amr(u_ode, semi, tnow, k)
            if changed
                nadapt += 1
                r = setup_padded_any(semi, vol, RealT, caps)
                if r === nothing                        # does not fit: larger capacities, compile again
                    caps = amr_caps(mesh_arrays_any(semi), grow; orients = caps.orients)
                    r = setup_padded_any(semi, vol, RealT, caps)
                    compiles += 1
                    println("  step $k: capacity exceeded, recompiling with ", caps.E, " elements, ", caps.M, " mortars")
                    p, cfg, m = r
                    U = padstate(u_ode, m)
                    dU, K = (map(q -> Reactant.to_rarray(zero(Array(q))), U) for _ in 1:2)
                    rp = Reactant.to_rarray(plain(p))
                    tc += @elapsed f = config(() -> @compile(sync = true, cfl_step!(U, dU, K, rp, t, tendR, cflR, cfg)))
                else
                    p, cfg2, m = r
                    cfg2 == cfg || error("the configuration changed")
                    U = padstate(u_ode, m)
                    rp = Reactant.to_rarray(plain(p))
                end
                push!(elems, m.E)
            end
            host += (time_ns() - th) / 1e9
        end
    end
    Uf = map(q -> live(q, m), U)
    e = error_norms(semi, Uf, m, convert(Float64, t))
    @printf("amr   %-6s %-4s %s %s  %5d steps  t = %.6f  %d elements at the end (min %d, max %d)  l2 %s  linf %s\n",
            case, vol, uppercase(BACKEND), RealT, k, convert(Float64, t), m.E, minimum(elems), maximum(elems),
            vecstr(e.l2), vecstr(e.linf))
    @printf("      %d adaptations, %d compile(s) (%.1f s); steps %.2f s (%.2f ms each); AMR on the host %.2f s (%.1f ms per adaptation)\n",
            nadapt, compiles, tc, steptime, 1e3 * steptime / k, host, 1e3 * host / max(nadapt, 1))
    println("      vs Trixi CPU Float64: ", verdict(e, tr), "; elements ", m.E, " / ", tr.nelements, ", steps ", k, " / ",
            tr.nsteps)
    cref = get(CPU_TEST_REF, (case, vol), nothing)
    cref === nothing || println("      vs Trixi's Float64 test reference: ", verdict(e, cref))
    println(join(("CSV", "amr_p4est", BACKEND, case, vol, RealT, k, tr.nsteps, m.E, tr.nelements, nadapt, compiles,
                  round(tc, digits = 2), round(steptime, digits = 3), round(host, digits = 3), vecstr(e.l2), vecstr(e.linf),
                  vecstr(tr.l2), vecstr(tr.linf)), ","))
    flush(stdout)
end

# ---------------------------------------------------------------- E24: several TPU chips
# The brick path (E12_OPTS=faces) on several chips of one host: the state and every array with the
# element dimensions are split along the last element dimension (each chip a slab of elements),
# the small arrays (operators, unit vectors) are replicated; XLA's SPMD partitioner adds the
# communication for the face slices that cross chips. Time of one rhs! per number of chips, and the
# result compared with the first one.
reldiff(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
function task_shard()
    cases, vols = parse_list(arg(1, "cart64x32x16")), parse_list(arg(2, "weak,fd"))
    devs = collect(Reactant.devices())
    # chips: e.g. 1,2,4 or 16,16m (a trailing m: the E24_MESH=2d device mesh for this entry)
    toks = parse_list(arg(3, "1,$(length(devs))"))
    ndevs = parse.(Int, rstrip.(toks, 'm'))
    RealT = Float32
    println("devices: ", length(devs), "  ", devs, DIST ? "  process $(Reactant.Distributed.local_rank()) of $(Reactant.Distributed.num_processes())" : "")
    println("CSV,task,case,elements,volume,opts,chips,compile_s,rhs_ms,maxdiff")
    for case in cases, vol in vols
        try
            semi = trixi_ode(case, vol).p
            p, cfg, m = setup_any(semi, vol, RealT)
            describe(m)
            u0 = Base.invokelatest(Trixi.compute_coefficients, 0.0, semi)   # the initial condition may come from the elixir
            u4 = GC.@preserve u0 copy(Trixi.wrap_array(u0, semi))
            Uh = state_vars(u4, m, RealT)
            NE = 2 * length(p.Ja)                        # ndims of the arrays with element dimensions
            ref = nothing
            # the first single-host result is saved, so a multi-host run (E24_DIST=1, where du is not
            # addressable from one process) can compare with it on the devices
            reffile = "logs/e24ref_$(case)_$(vol).bin"
            DIST && isfile(reffile) && (ref = open(Serialization.deserialize, reffile))
            refdev = nothing                             # DIST without a reference file: the first result, kept on the devices
            for (nd, tok) in zip(ndevs, toks)
              m2 = MESH2D || endswith(tok, 'm')
              try                                        # one chip: plain (unsharded) arrays
                # E24_MESH=2d: a sqrt(nd) × sqrt(nd) device mesh over the last two element dimensions
                # (smaller faces to exchange than slabs: 4 × 4 chips → each chip a 1/4 × 1/4 column)
                if m2 && nd > 1
                    a = isqrt(nd); @assert a * a == nd "E24_MESH=2d needs a square number of chips"
                    mesh = Reactant.Sharding.Mesh(reshape(devs[1:nd], a, a), (:y, :z))
                    cut = A -> ndims(A) == NE && size(A, NE - 1) % a == 0 && size(A, NE) % a == 0
                    spec = A -> (ntuple(_ -> nothing, ndims(A) - 2)..., :y, :z)
                else
                    mesh = Reactant.Sharding.Mesh(devs[1:nd], (:x,))
                    cut = A -> ndims(A) == NE && size(A, NE) % nd == 0
                    spec = A -> (ntuple(_ -> nothing, ndims(A) - 1)..., :x)
                end
                put(A::AbstractArray{<:Number}) =
                    nd == 1 ? Reactant.to_rarray(A) :
                    Reactant.to_rarray(A; sharding = cut(A) ?
                        Reactant.Sharding.NamedSharding(mesh, spec(A)) :
                        Reactant.Sharding.Replicated(mesh))
                put(x::Union{Tuple, NamedTuple}) = map(put, x)
                put(x) = x
                U, dU, rp = put(Uh), put(map(zero, Uh)), put(p)
                tc = @elapsed f = config(() -> @compile(sync = true, rhs_only!(dU, U, rp, RealT(0), cfg)))
                f(dU, U, rp, RealT(0), cfg)
                t = mintime(() -> f(dU, U, rp, RealT(0), cfg))
                if DIST
                    if ref !== nothing
                        d = Float64(Reactant.to_number(@jit(reldiff(dU[1], put(ref)))))
                    elseif refdev === nothing
                        refdev = @jit(copy(dU[1])); d = 0.0
                    else
                        d = Float64(Reactant.to_number(@jit(reldiff(dU[1], refdev))))
                    end
                else
                    r = Array(dU[1])
                    ref === nothing && (ref = r; mkpath("logs"); open(io -> Serialization.serialize(io, r), reffile, "w"))
                    d = maximum(abs, r .- ref) / maximum(abs, ref)
                end
                @printf("shard %-14s %-4s %s  %d chip(s): rhs! %8.3f ms (compile %.1f s)  max|du1 - du1(%d chips)| %.1e\n",
                        case, vol, optstr() * (m2 ? "+mesh2d" : ""), nd, t, tc, ndevs[1], d)
                println(join(("CSV", "shard_p4est", case, m.E, vol, optstr() * (m2 ? "+mesh2d" : ""), nd, round(tc, digits = 2),
                              round(t, digits = 4), d), ","))
              catch err
                println("shard $case $vol $nd chip(s) FAIL ", first(first(split(sprint(showerror, err), '\n')), 300))
              end
                flush(stdout)
                U = dU = rp = f = nothing
                GC.gc()
            end
        catch err
            println("$case $vol FAIL ", first(first(split(sprint(showerror, err), '\n')), 300))
            Base.show_backtrace(stdout, catch_backtrace())
            println()
        end
        flush(stdout)
    end
end

# self-test of the orientation helpers on plain arrays
let n = 4, G = rand(n, n, 2, 3)
    for o in 1:8
        @assert all(orient(G, o)[l, m, :, :] == G[ORIENTS[o](l, m, n)..., :, :] for l in 1:n, m in 1:n) "orient $o"
    end
end

println("backend=$BACKEND  devices=", Reactant.devices(), "  task=$TASK  args=", ARGS[3:end])
TASK == "check" ? task_check() : TASK == "bench" ? task_bench() : TASK == "profile" ? task_profile() :
TASK == "run" ? task_run() : TASK == "loops" ? task_loops() : TASK == "amr" ? task_amr() :
TASK == "shard" ? task_shard() : error("unknown task $TASK")
