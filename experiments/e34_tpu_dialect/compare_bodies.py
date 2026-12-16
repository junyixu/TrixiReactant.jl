"""E34 step 1d: does the bytecode that Reactant writes equal the body that JAX hands to libtpu?

For every case, read JAX's body (<case>.body.mlirbc, from pallas_dump.py) and Reactant's
(<case>.reactant.mlirbc, from step1_reactant_mlir.jl) in a context with the Mosaic TPU dialect, as
JAX does, print both as text and compare; then deserialize Reactant's (mosaic-serde{serialize=false})
to check that Mosaic accepts it.

usage: JAX_PLATFORMS=cpu python compare_bodies.py DIR
"""
import os
import sys

from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib import tpu
from jaxlib.mlir import ir
from jaxlib.mlir.passmanager import PassManager

CASES = ("ew_nogrid", "ew_grid", "fd_slab")


def main(d):
    for case in CASES:
        jax_path, rea_path = (os.path.join(d, f"{case}.{s}.mlirbc") for s in ("body", "reactant"))
        if not os.path.exists(rea_path):
            print(f"{case}: no Reactant bytecode")
            continue
        ctx = jax_mlir.make_ir_context()
        tpu.register_dialect(ctx)
        ctx.allow_unregistered_dialects = True
        with ctx, ir.Location.unknown():
            jax_mod = ir.Module.parse(open(jax_path, "rb").read())
            try:
                rea_mod = ir.Module.parse(open(rea_path, "rb").read())
            except Exception as e:  # noqa: BLE001
                print(f"{case}: JAX cannot read Reactant's bytecode: {str(e).splitlines()[0][:300]}")
                continue
            same = str(jax_mod) == str(rea_mod)
            print(f"{case}: Reactant's bytecode read back; text identical to JAX's body: {same}")
            if not same:
                a, b = str(jax_mod).splitlines(), str(rea_mod).splitlines()
                for i, (x, y) in enumerate(zip(a, b)):
                    if x != y:
                        print(f"  first difference, line {i + 1}:\n    JAX:      {x[:300]}\n    Reactant: {y[:300]}")
                        break
                else:
                    print(f"  lines {len(a)} vs {len(b)}")
            try:
                PassManager.parse("builtin.module(mosaic-serde{serialize=false})").run(rea_mod.operation)
                print("  mosaic-serde{serialize=false} on Reactant's module: ok")
            except Exception as e:  # noqa: BLE001
                print(f"  mosaic-serde{{serialize=false}} on Reactant's module FAILED: {str(e).splitlines()[0][:300]}")


if __name__ == "__main__":
    main(sys.argv[1])
