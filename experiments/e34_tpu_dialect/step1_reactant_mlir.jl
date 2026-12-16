# E34 step 1: can Reactant's MLIR context read and write the Mosaic modules that Pallas produces?
#
# Input: the files of step 0 (pallas_dump.py): <case>.mosaic_serialized.mlir (after
# mosaic-serde{serialize=true}: every op renamed to stable_mosaic.<dialect>.<op>, generic form) and
# <case>.mosaic.mlir (the normal form that Mosaic compiles). For each case:
#   1a. which of the dialects and ops the kernels use are registered in a Reactant context
#   1b. parse the serialized text (unregistered stable_mosaic.* ops allowed, as JAX does)
#   1c. parse the normal form (needs the tpu, vector, arith, memref and func dialects)
#   1d. write the module from 1b as MLIR bytecode (desired version 0, as JAX does):
#       <case>.reactant.mlirbc, compared with JAX's body by compare_bodies.py
#
# usage: JULIA_PROJECT=<env with Reactant> julia step1_reactant_mlir.jl STEP0_DIR [OUTDIR]

using Reactant
const MLIR = Reactant.MLIR
const API = MLIR.API
const IR = MLIR.IR

const DIR = ARGS[1]
const OUT = length(ARGS) >= 2 ? ARGS[2] : DIR
const CASES = ("ew_nogrid", "ew_grid", "fd_slab")

function registered_dialect(ctx, name)
    return API.mlirContextGetOrLoadDialect(ctx, name).ptr != C_NULL
end

function try_parse(ctx, path)
    text = read(path, String)
    try
        return parse(IR.Module, text; context=ctx), ""
    catch e
        return nothing, first(split(sprint(showerror, e), '\n'))
    end
end

function write_bytecode(m::IR.Module)
    config = API.mlirBytecodeWriterConfigCreate()
    API.mlirBytecodeWriterConfigDesiredEmitVersion(config, 0)
    io = IOBuffer()
    callback = @cfunction(IR.print_callback, Cvoid, (API.MlirStringRef, Any))
    result = API.mlirOperationWriteBytecodeWithConfig(
        API.mlirModuleGetOperation(m), config, callback, Ref(io)
    )
    API.mlirBytecodeWriterConfigDestroy(config)
    return take!(io), result
end

function main()
    println("Reactant ", pkgversion(Reactant), ", Julia ", VERSION)
    ctx = Reactant.ReactantContext()

    println("1a. dialects and ops in a Reactant context")
    for d in ("tpu", "vector", "arith", "memref", "func", "math", "scf")
        println("  dialect ", rpad(d, 7), registered_dialect(ctx, d) ? "registered" : "NOT registered")
    end
    for op in ("tpu.vector_store", "vector.load", "vector.broadcast", "vector.extract_strided_slice",
               "vector.shape_cast", "arith.addf", "memref.load", "func.func")
        println("  op ", rpad(op, 30), API.mlirContextIsRegisteredOperation(ctx, op) ? "registered" : "NOT registered")
    end

    # JAX parses and writes the serialized module with unregistered dialects allowed
    API.mlirContextSetAllowUnregisteredDialects(ctx, true)
    for case in CASES
        println("== ", case)
        m, err = try_parse(ctx, joinpath(DIR, "$case.mosaic_serialized.mlir"))
        if m === nothing
            println("  1b. parse serialized form: FAILED: ", err)
        else
            text = sprint(show, m)
            println("  1b. parse serialized form: ok; ",
                    occursin("#tpu.memory_space<vmem>", text) ? "tpu attributes kept as tpu attributes" :
                    "tpu attributes NOT kept (opaque?)")
            write(joinpath(OUT, "$case.reactant_serialized.mlir"), text)
            bc, result = write_bytecode(m)
            write(joinpath(OUT, "$case.reactant.mlirbc"), bc)
            println("  1d. bytecode: ", length(bc), " bytes, magic ", repr(String(bc[1:min(4, end)])),
                    ", result ", result)
        end
        m2, err2 = try_parse(ctx, joinpath(DIR, "$case.mosaic.mlir"))
        println("  1c. parse normal form: ", m2 === nothing ? "FAILED: " * err2 : "ok")
    end
end

main()
