# E34: a minimal Julia "frontend" for Mosaic TPU kernels.
#
# `MV` is a vector value of the kernel being built. Arithmetic on it appends Mosaic ops to the
# kernel body, so ordinary Julia functions such as `prim` and `kg` below (plain +, -, *, / on their
# arguments) become kernel code when called with `MV`s, and compute a Float64 reference when called
# with numbers. The module is written directly in Mosaic's serialized form (mosaic-serde, version 13:
# every op as stable_mosaic.<dialect>.<op> in generic form, as dumped in step 0), which Reactant's
# MLIR turns into the bytecode that goes into the tpu_custom_call (steps 1 and 2).
#
# `fd_kernel_text` generates the 3D flux-differencing volume term of E23's `kernel_slab`
# (experiments/e23_pallas_fd.py) with the same operations in the same order.

hexf(x::Float32) = "0x" * string(reinterpret(UInt32, x); base=16, pad=8)
vt(shape) = "vector<" * join(shape, "x") * "xf32>"

mutable struct KB                 # kernel body being built
    lines::Vector{String}
    n::Int
    consts::Dict{Any,String}      # scalar constants, defined once (single block, so they dominate)
end
KB() = KB(String[], 0, Dict{Any,String}())

function emit!(kb::KB, rhs::AbstractString)
    name = "%" * string(kb.n)
    kb.n += 1
    push!(kb.lines, "    $name = $rhs")
    return name
end
emit_void!(kb::KB, op::AbstractString) = push!(kb.lines, "    " * op)

function index_const!(kb::KB, i::Integer)
    return get!(kb.consts, (:index, Int(i))) do
        emit!(kb, "\"stable_mosaic.arith.constant\"() {value = $i : index} : () -> index")
    end
end
function f32_const!(kb::KB, x::Real)
    return get!(kb.consts, (:f32, Float32(x))) do
        emit!(kb, "\"stable_mosaic.arith.constant\"() {value = $(hexf(Float32(x))) : f32} : () -> f32")
    end
end

struct MV                         # vector value
    kb::KB
    name::String
    shape::Vector{Int}
end
struct MS                         # f32 scalar value (e.g. loaded from SMEM)
    kb::KB
    name::String
end

bcast(kb::KB, s::String, shape) =
    MV(kb, emit!(kb, "\"stable_mosaic.vector.broadcast\"($s) : (f32) -> $(vt(shape))"), collect(shape))
bcast(kb::KB, x::Real, shape) = bcast(kb, f32_const!(kb, x), shape)

for (op, name) in ((:+, "addf"), (:-, "subf"), (:*, "mulf"), (:/, "divf"))
    @eval function Base.$op(a::MV, b::MV)
        a.shape == b.shape || error("shape mismatch $(a.shape) vs $(b.shape)")
        t = vt(a.shape)
        r = emit!(a.kb, "\"stable_mosaic.arith.$($name)\"($(a.name), $(b.name)) {fastmath = #arith.fastmath<none>} : ($t, $t) -> $t")
        return MV(a.kb, r, a.shape)
    end
    @eval Base.$op(a::Real, b::MV) = $op(bcast(b.kb, a, b.shape), b)
    @eval Base.$op(a::MV, b::Real) = $op(a, bcast(a.kb, b, a.shape))
    @eval Base.$op(a::MS, b::MV) = $op(bcast(b.kb, a.name, b.shape), b)
end

memref_type(shape, space) = "memref<" * join(shape, "x") * "xf32, #tpu.memory_space<$space>>"
index_list(n) = join(fill("index", n), ", ")

"ref[idx...] of shape (1, shape...), returned as a vector of `shape` (vector.load + shape_cast)"
function load_slab(kb::KB, ref, mtype, idx, shape)
    ids = [index_const!(kb, i) for i in idx]
    full = vcat(1, shape)
    x = emit!(kb, "\"stable_mosaic.vector.load\"($ref, $(join(ids, ", "))) : ($mtype, $(index_list(length(ids)))) -> $(vt(full))")
    return MV(kb, emit!(kb, "\"stable_mosaic.vector.shape_cast\"($x) : ($(vt(full))) -> $(vt(shape))"), collect(shape))
end

"store x (of shape s) into ref[idx...] as a slab of shape (1, s...)"
function store_slab!(kb::KB, ref, mtype, idx, x::MV)
    full = vcat(1, x.shape)
    y = emit!(kb, "\"stable_mosaic.vector.shape_cast\"($(x.name)) : ($(vt(x.shape))) -> $(vt(full))")
    ids = [index_const!(kb, i) for i in idx]
    emit_void!(kb, "\"stable_mosaic.tpu.vector_store\"($y, $ref, $(join(ids, ", "))) {add = false, operandSegmentSizes = array<i32: 1, 1, $(length(ids)), 0>, strides = array<i32>} : ($(vt(full)), $mtype, $(index_list(length(ids)))) -> ()")
    return nothing
end

smem_load(kb::KB, ref, mtype, i, j) =
    MS(kb, emit!(kb, "\"stable_mosaic.memref.load\"($ref, $(index_const!(kb, i)), $(index_const!(kb, j))) : ($mtype, index, index) -> f32"))

"slice i (kept, size 1) of node dimension d (0, 1, 2) of a (n, n, n, B) value"
function node_slice(x::MV, d, i)
    offsets = zeros(Int, length(x.shape))
    offsets[d + 1] = i
    sizes = copy(x.shape)
    sizes[d + 1] = 1
    r = emit!(x.kb, "\"stable_mosaic.vector.extract_strided_slice\"($(x.name)) {offsets = [$(join(offsets, ", "))], sizes = [$(join(sizes, ", "))], strides = [$(join(ones(Int, length(sizes)), ", "))]} : ($(vt(x.shape))) -> $(vt(sizes))")
    return MV(x.kb, r, sizes)
end

# ---- physics: plain Julia, the same expressions as prim/kg in e23_pallas_fd.py ----------------
const GAMMA = 1.4

function prim(u)
    rho = u[1]
    v1, v2, v3 = u[2] / rho, u[3] / rho, u[4] / rho
    p = (GAMMA - 1) * (u[5] - 0.5 * (u[2] * v1 + u[3] * v2 + u[4] * v3))
    return (rho, v1, v2, v3, p, u[5] / rho)
end

"Kennedy-Gruber flux between primitive states a and b (rho, v1, v2, v3, p, e) along (n1, n2, n3)"
function kg(a, b, n1, n2, n3)
    rho = 0.5 * (a[1] + b[1])
    v1, v2, v3 = 0.5 * (a[2] + b[2]), 0.5 * (a[3] + b[3]), 0.5 * (a[4] + b[4])
    p = 0.5 * (a[5] + b[5])
    e = 0.5 * (a[6] + b[6])
    vn = v1 * n1 + v2 * n2 + v3 * n3
    f1 = rho * vn
    return (f1, f1 * v1 + p * n1, f1 * v2 + p * n2, f1 * v3 + p * n3, f1 * e + p * vn)
end

# ---- the kernel ---------------------------------------------------------------------------------

function transform_func(name, nout, grid_last)
    zs = ["%z$k" for k in 1:(nout - grid_last)]
    defs = join(("    $z = \"stable_mosaic.arith.constant\"() {value = 0 : i32} : () -> i32" for z in zs), "\n")
    outs = grid_last ? vcat(zs, "%arg0") : zs
    types = join(fill("i32", nout), ", ")
    return """
      "stable_mosaic.func.func"() ({
      ^bb0(%arg0: i32):
    $defs
        "stable_mosaic.func.return"($(join(outs, ", "))) : ($types) -> ()
      }) {function_type = (i32) -> ($types), sym_name = "$name"} : () -> ()"""
end

"""
Mosaic module (serialized form) of the flux-differencing volume term, E23's `kernel_slab`:
operands D_split (n, n) in SMEM, u (5, n, n, n, E), Ja (9, n, n, n, E), result (5, n, n, n, E),
blocks of B elements.
"""
function fd_kernel_text(n, B, E; name="fd_julia")
    @assert E % B == 0
    kb = KB()
    mds = memref_type((n, n), "smem")
    mt(c) = memref_type((c, n, n, n, B), "vmem")
    full = [n, n, n, B]
    u = [load_slab(kb, "%arg2", mt(5), (v, 0, 0, 0, 0), full) for v in 0:4]
    ja = [[load_slab(kb, "%arg3", mt(9), (3d + j, 0, 0, 0, 0), full) for j in 0:2] for d in 0:2]
    a = prim(u)
    for v in 0:4
        store_slab!(kb, "%arg4", mt(5), (v, 0, 0, 0, 0), bcast(kb, 0.0, full))
    end
    for d in 0:2, i in 0:(n - 1)
        ai = [node_slice(x, d, i) for x in a]
        jai = [node_slice(ja[d + 1][j], d, i) for j in 1:3]
        acc = nothing
        for ii in 0:(n - 1)
            ii == i && continue                    # D_split has a zero diagonal
            b = [node_slice(x, d, ii) for x in a]
            nrm = [0.5 * (jai[j] + node_slice(ja[d + 1][j], d, ii)) for j in 1:3]
            term = [smem_load(kb, "%arg1", mds, i, ii) * fk for fk in kg(ai, b, nrm...)]
            acc = acc === nothing ? term : [x + y for (x, y) in zip(acc, term)]
        end
        acc === nothing && error("need at least two nodes per direction")
        offsets = zeros(Int, 4)
        offsets[d + 1] = i
        for v in 0:4
            idx = (v, offsets...)
            slab = load_slab(kb, "%arg4", mt(5), idx, acc[v + 1].shape)
            store_slab!(kb, "%arg4", mt(5), idx, slab + acc[v + 1])
        end
    end
    emit_void!(kb, "\"stable_mosaic.func.return\"() : () -> ()")

    ftype = "(i32, $mds, $(mt(5)), $(mt(9)), $(mt(5))) -> ()"
    window(t, bounds) = "{transform_indices = @$t, window_bounds = array<i64: $(join(bounds, ", "))>}"
    attrs = "dimension_semantics = [#tpu.dimension_semantics<arbitrary>], function_type = $ftype, " *
            "iteration_bounds = array<i64: $(E ÷ B)>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, " *
            "sym_name = \"$name\", tpu.core_type = #tpu.core_type<tc>, window_params = [" *
            join((window("transform_0", (n, n)), window("transform_1", (5, n, n, n, B)),
                  window("transform_2", (9, n, n, n, B)), window("transform_3", (5, n, n, n, B))), ", ") * "]"
    return """
    module attributes {stable_mosaic.version = 13 : i64} {
      "stable_mosaic.func.func"() ({
      ^bb0(%arg0: i32, %arg1: $mds, %arg2: $(mt(5)), %arg3: $(mt(9)), %arg4: $(mt(5))):
    $(join(kb.lines, "\n"))
      }) {$attrs} : () -> ()
    $(transform_func("transform_0", 2, false))
    $(transform_func("transform_1", 5, true))
    $(transform_func("transform_2", 5, true))
    $(transform_func("transform_3", 5, true))
    }
    """
end
