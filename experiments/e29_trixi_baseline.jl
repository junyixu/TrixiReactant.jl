# E29: Trixi's own rhs! on the same geometry (the flag elixirs' faces + transfinite mapping)
# with structured connectivity (a 4×6 brick of P4est trees) and unstructured connectivity
# (the 24-tree Abaqus file of elixir_advection_unstructured_flag.jl), both refined L times.
# Linear advection, Dirichlet on both, polydeg 3, Lax-Friedrichs. Prints element and DOF
# counts and the median time of one rhs!. The GPU baseline for the E12 array prototype.
#
# usage (in the TrixiDocker image, JULIA_PROJECT preset):
#   julia -t 8 experiments/e29_trixi_baseline.jl cpu|gpu [RealT] [levels...]
# cpu: Trixi's default arrays; gpu: CuArray storage (Trixi's KernelAbstractions path).

using OrdinaryDiffEqLowStorageRK
using Trixi
using Printf

const BACKEND = get(ARGS, 1, "cpu")
const RealT = get(ARGS, 2, "Float64") == "Float32" ? Float32 : Float64
const LEVELS = length(ARGS) < 3 ? [2, 6, 7, 8] : parse.(Int, ARGS[3:end])
if BACKEND == "gpu"
    using CUDA
end

advection_velocity = (0.2, -0.7)
equations = LinearScalarAdvectionEquation2D(advection_velocity)
initial_condition = initial_condition_convergence_test
boundary_condition = BoundaryConditionDirichlet(initial_condition)
solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs, RealT = RealT)

f1(s) = SVector(-1.0, s - 1.0)
f2(s) = SVector(1.0, s + 1.0)
f3(s) = SVector(s, -1.0 + sin(0.5 * pi * s))
f4(s) = SVector(s, 1.0 + sin(0.5 * pi * s))
faces = (f1, f2, f3, f4)
Trixi.validate_faces(faces)
mapping_flag = Trixi.transfinite_mapping(faces)

mesh_file = joinpath(@__DIR__, "square_unstructured_2.inp")
isfile(mesh_file) ||
    Trixi.download("https://gist.githubusercontent.com/efaulhaber/63ff2ea224409e55ee8423b3a33e316a/raw/7db58af7446d1479753ae718930741c47a3b79b7/square_unstructured_2.inp",
                   mesh_file)

# structured: a 4×6 brick of trees with the same mapping, refined L times like the 24 trees
# of the unstructured file, so both have 24·4^L elements; its boundaries are x_neg/.../y_pos
function build(kind, L)
    if kind == :structured
        mesh = P4estMesh((4, 6), polydeg = 3, mapping = mapping_flag, periodicity = false,
                         initial_refinement_level = L)
        bcs = (; x_neg = boundary_condition, x_pos = boundary_condition,
               y_neg = boundary_condition, y_pos = boundary_condition)
    else
        mesh = P4estMesh{2}(mesh_file, polydeg = 3, mapping = mapping_flag,
                            initial_refinement_level = L)
        bcs = (; all = boundary_condition)
    end
    return mesh, bcs
end

sync() = BACKEND == "gpu" ? CUDA.synchronize() : nothing

function timed_rhs(kind, L; samples = 5)
    mesh, bcs = build(kind, L)
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                        boundary_conditions = bcs)
    ode = BACKEND == "gpu" ?
          semidiscretize(semi, (0.0, 0.2); real_type = RealT, storage_type = CuArray) :
          semidiscretize(semi, (0.0, 0.2); real_type = RealT)
    u0 = ode.u0
    du = similar(u0)
    ode.f(du, u0, ode.p, zero(RealT)) # compile
    sync()
    ts = map(1:samples) do _
        t0 = time_ns()
        ode.f(du, u0, ode.p, zero(RealT))
        sync()
        (time_ns() - t0) * 1e-9
    end
    t = sort(ts)[cld(samples, 2)]
    nel = Trixi.ncells(mesh)
    ndofs = length(u0)
    @printf("%-12s L=%d elements=%d dofs=%d rhs_ms=%.3f ns_per_node=%.2f\n",
            kind, L, nel, ndofs, 1e3 * t, 1e9 * t / ndofs)
    flush(stdout)
    return nothing
end

for L in LEVELS
    for kind in (:unstructured, :structured)
        try
            timed_rhs(kind, L)
        catch err
            @printf("%-12s L=%d FAILED: %s\n", kind, L, sprint(showerror, err)[1:min(end, 400)])
            flush(stdout)
        end
    end
end
