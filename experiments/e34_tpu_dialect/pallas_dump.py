"""E34 step 0: what exactly does Pallas hand to libtpu?

For a few Pallas TPU kernels, lower with JAX (CPU platform, lowering_platforms=("tpu",)) and write
  <name>.stablehlo.mlir         the StableHLO module, kernel as stablehlo.custom_call @tpu_custom_call
  <name>.backend_config.json    the custom call's backend_config, body replaced by its size and sha256
  <name>.mosaic_serialized.mlir the body (base64 MLIR bytecode, after mosaic-serde{serialize=true}) as text
  <name>.mosaic.mlir            the same module after mosaic-serde{serialize=false}: what Mosaic compiles
and print the custom call's attributes, the module attributes and the ops per dialect.

usage: JAX_PLATFORMS=cpu /opt/jax-env/bin/python pallas_dump.py OUTDIR
"""
import base64
import collections
import hashlib
import json
import os
import sys

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib import tpu
from jaxlib.mlir import ir
from jaxlib.mlir.passmanager import PassManager

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import e23_pallas_fd as e23  # noqa: E402


def ew_kernel(x_ref, o_ref):
    o_ref[...] = 2 * x_ref[...] + 1


def ew_nogrid(x):
    """E19's kernel: the whole (256, 128) array in one invocation"""
    return pl.pallas_call(ew_kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype))(x)


def ew_grid(x):
    """the same with a grid: blocks of (512, 128) rows"""
    blk = pl.BlockSpec((512, 128), lambda i: (i, 0))
    return pl.pallas_call(ew_kernel, grid=(x.shape[0] // 512,), in_specs=[blk], out_specs=blk,
                          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype))(x)


def fd_slab(ds, u, ja):
    """E23's flux-differencing volume term, `slab` variant, blocks of 512 elements"""
    return e23.fd_pallas(ds, u, ja, 512, "slab")


E = 262144
f32 = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
CASES = {
    "ew_nogrid": (ew_nogrid, [f32(256, 128)]),
    "ew_grid": (ew_grid, [f32(4096, 128)]),
    "fd_slab": (fd_slab, [f32(e23.N, e23.N), f32(5, e23.N, e23.N, e23.N, E), f32(9, e23.N, e23.N, e23.N, E)]),
}


def walk(op, f):
    f(op)
    for region in op.regions:
        for block in region:
            for o in block.operations:
                walk(o.operation, f)


def custom_calls(module):
    found = []

    def f(op):
        if op.name == "stablehlo.custom_call":
            found.append(op)

    walk(module.operation, f)
    return found


def ops_per_dialect(module):
    count = collections.Counter()
    walk(module.operation, lambda op: count.update([op.name]))
    per = collections.defaultdict(list)
    for name, k in sorted(count.items()):
        per[name.split(".")[0]].append(f"{name.split('.', 1)[1] if '.' in name else name}×{k}")
    return per


def mosaic_context():
    ctx = jax_mlir.make_ir_context()
    tpu.register_dialect(ctx)
    ctx.allow_unregistered_dialects = True
    return ctx


def dump(name, fn, specs, outdir):
    lowered = jax.jit(fn).trace(*specs).lower(lowering_platforms=("tpu",))
    text = lowered.as_text()
    with open(os.path.join(outdir, f"{name}.stablehlo.mlir"), "w") as io:
        io.write(text)
    calls = custom_calls(lowered.compiler_ir("stablehlo"))
    assert len(calls) == 1, f"{name}: {len(calls)} custom calls"
    call = calls[0]
    print(f"== {name}: StableHLO {len(text)} characters, custom call attributes:")
    config = None
    for a in call.attributes:
        # iterating an attribute map gives names in newer jaxlib, NamedAttributes in older ones
        aname, attr = (a, call.attributes[a]) if isinstance(a, str) else (a.name, a.attr)
        if aname == "backend_config":
            config = json.loads(ir.StringAttr(attr).value)
        else:
            print(f"   {aname} = {attr}")
    print(f"   operands {[str(v.type) for v in call.operands]}")
    print(f"   results  {[str(r.type) for r in call.results]}")
    assert config is not None, f"{name}: custom call without backend_config"
    cc = config["custom_call_config"]
    body = base64.b64decode(cc["body"])
    cc_print = dict(cc, body=f"<{len(body)} bytes, sha256 {hashlib.sha256(body).hexdigest()[:16]}>")
    print(f"   backend_config: {json.dumps(config | {'custom_call_config': cc_print})}")
    with open(os.path.join(outdir, f"{name}.backend_config.json"), "w") as io:
        json.dump(config | {"custom_call_config": cc_print}, io, indent=1)
    with open(os.path.join(outdir, f"{name}.body.mlirbc"), "wb") as io:
        io.write(body)

    with mosaic_context(), ir.Location.unknown():
        serialized = ir.Module.parse(body)
        print(f"   body: bytecode {body[:4]!r}, module attributes {serialized.operation.attributes}")
        with open(os.path.join(outdir, f"{name}.mosaic_serialized.mlir"), "w") as io:
            io.write(str(serialized))
        deser = serialized.operation.clone()
        PassManager.parse("builtin.module(mosaic-serde{serialize=false})").run(deser)
        with open(os.path.join(outdir, f"{name}.mosaic.mlir"), "w") as io:
            io.write(str(deser))
        print("   ops of the deserialized module, per dialect:")
        for d, ops in ops_per_dialect(deser).items():
            print(f"     {d}: {', '.join(ops)}")
        same = str(serialized) == str(deser)
        print(f"   serialized and deserialized text identical: {same}")


if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    print("jax", jax.__version__, "devices", jax.devices())
    for name, (fn, specs) in CASES.items():
        dump(name, fn, specs, outdir)
