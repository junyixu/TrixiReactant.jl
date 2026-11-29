"""E29: the whole rhs! (and one RK stage) of 2D linear advection on curved P4est meshes as one
Pallas TPU kernel, for brick meshes and for unstructured meshes of uniformly refined trees.

Case: E12 `advflag_L` / `advbflag_L` (the flag elixirs' geometry: the 24-tree Abaqus mesh or a 4x6
brick of trees, refined L times): `LinearScalarAdvectionEquation2D((0.2, -0.7))`, weak form,
`flux_lax_friedrichs` (for advection 0.5 a_n (u_l + u_r) - 0.5 |a_n| (u_r - u_l), a_n = a . normal),
n = 4:

    du = -J^-1 (V + factor S),  V = sum_d D_hat along node dim d of (Ja^d . a) u

State (n, n, T, mx, my) row-major: T trees of mx x my elements (E12_OPTS=trees: T trees of m x m;
E12_OPTS=faces: one tree, the whole brick). The grid is (T, mx / Bx); one step handles Bx x my
elements of one tree (E28's blocking): y neighbours by `pltpu.roll` along the lanes, x neighbours
by a roll along the sublanes, the block's first and last element rows take their x neighbour's
face layer from two extra blocks of u (one node layer, hb rows) inside the same tree.
Faces on a tree's boundary take their neighbour values from four small arrays the caller fills
(XLA: one gather of whole tree faces from the neighbour trees, reversed where the neighbour runs
the other way, or Dirichlet values on the domain boundary):

    hxm, hxp (T, n, 1, my): values outside the -x / +x tree face, [t, j, 0, y]
    hym, hyp (T, n, mx, 1): values outside the -y / +y tree face, [t, i, x, 0]

The `stage` variant does one Carpenter-Kennedy RK stage in the same kernel (E26):
with scalars (t, dt, a, b) it returns K' = a K + dt du(U, t) and U' = U + b K'.

usage (TPU host, /opt/jax-env/bin/python):
  e29_pallas_adv2d.py bench T mx my [Bx,...]               pure JAX on the TPU: kernel vs the same math in jnp
  e29_pallas_adv2d.py lower T mx my out.mlir [stage] [Bx]  StableHLO text (kernel as tpu_custom_call) for Reactant
"""
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e23_pallas_fd import N, SMEM, node_slice, timeit
from e26_pallas_fused import FACTOR, layer, vmem_params

A1, A2 = 0.2, -0.7               # advection velocity
NIN = 1 + 4 + 1                  # u, Ja, J^-1 (full-size inputs besides K)


def llf(ul, ur, n1, n2):
    """`flux_lax_friedrichs` for linear advection (wave speed |a . normal|)"""
    an = A1 * n1 + A2 * n2
    # |a_n| as max(a_n, -a_n): Mosaic lowers `abs` through `sign`, which asks for the TPU
    # generation and so cannot be lowered on a host without a TPU
    return 0.5 * an * (ul + ur) - 0.5 * jnp.maximum(an, -an) * (ur - ul)


def lgl_dhat():
    """Trixi's `derivative_hat` for n = 4 LGL nodes: -M^-1 D^T M"""
    x = np.array([-1.0, -1 / np.sqrt(5), 1 / np.sqrt(5), 1.0])
    w = np.array([1 / 6, 5 / 6, 5 / 6, 1 / 6])
    bw = np.array([1 / np.prod([x[j] - x[k] for k in range(N) if k != j]) for j in range(N)])
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                D[i, j] = bw[j] / bw[i] / (x[i] - x[j])
        D[i, i] = -D[i].sum()
    return -np.diag(1 / w) @ D.T @ np.diag(w)


def volume_into(o_r, dh_ref, u, ja):
    """weak-form volume integral into o_r: sum_d sum_k D_hat[i, k] (Ja^d . a) u at node k"""
    o_r[...] = jnp.zeros_like(u)
    for d in range(2):
        ft = (ja[d][0] * A1 + ja[d][1] * A2) * u
        for i in range(N):
            acc = None
            for k in range(N):
                term = dh_ref[i, k] * node_slice(ft, d, k)
                acc = term if acc is None else acc + term
            idx = [slice(None)] * 4
            idx[d] = slice(i, i + 1)
            o_r[tuple(idx)] = o_r[tuple(idx)] + acc


def make_kernel(Bx, mx, my, hb, stage=False):
    nblocks = mx // Bx

    def kernel(dh_ref, t_ref, *refs):
        u_r, hm_r, hp_r = refs[0], refs[1], refs[2]
        if stage:                                                  # + K in, U' and K' out
            k_r, refs = refs[3], refs[0:3] + refs[4:]
        ja_r, ij_r, tf_r = refs[3:7], refs[7], refs[8:12]           # tf: hxm, hxp, hym, hyp
        o_r = refs[13] if stage else refs[12]
        x = pl.program_id(1)
        u = u_r[...]                                               # (n, n, Bx, my)
        ja = [[ja_r[2 * d + j][...] for j in range(2)] for d in range(2)]
        volume_into(o_r, dh_ref, u, ja)
        for d in range(2):
            for side in (0, 1):
                li = 0 if side == 0 else N - 1
                own = layer(u, d, li)                              # (n, Bx, my)
                other = layer(u, d, N - 1 - li)
                sgn = -1.0 if side == 0 else 1.0
                nrm = [sgn * layer(ja[d][j], d, li) for j in range(2)]
                axis, size = (1, Bx) if d == 0 else (2, my)
                shift = 1 if side == 0 else size - 1               # -face: from element - 1
                nbr = pltpu.roll(other, shift, axis)
                pos = jax.lax.broadcasted_iota(jnp.int32, own.shape, axis)
                tface = tf_r[2 * d + side][...]                    # (n, 1, my) or (n, Bx, 1)
                if d == 0:                                         # block edge rows: halo block or tree face
                    if side == 0:
                        edge, halo, at_tf = pos == 0, hm_r[:, hb - 1:hb, :], x == 0
                    else:
                        edge, halo, at_tf = pos == Bx - 1, hp_r[:, 0:1, :], x == nblocks - 1
                    nbr = jnp.where(edge, jnp.where(at_tf, tface, halo), nbr)
                else:
                    nbr = jnp.where(pos == (0 if side == 0 else my - 1), tface, nbr)
                f = llf(own, nbr, *nrm)
                idx = (slice(None),) * d + (li,)
                o_r[idx] = o_r[idx] + FACTOR * f
        ij = ij_r[...]
        if stage:
            dt, a, b = t_ref[1], t_ref[2], t_ref[3]
            uo_r = refs[12]
            kn = a * k_r[...] + dt * (-ij * o_r[...])
            o_r[...] = kn
            uo_r[...] = u + b * kn
        else:
            o_r[...] = -ij * o_r[...]
    return kernel


def default_bx(mx):
    return min(mx, 8)


def rhs_fused(dh, t, *arrs, Bx=None, vmem=96 * 2**20, stage=False):
    """arrs: u, Ja (4, Ja[2(d-1) + j] = component j of Ja^d), J^-1, each (n, n, T, mx, my), then
    hxm, hxp (T, n, 1, my), hym, hyp (T, n, mx, 1). stage: t = (t, dt, a, b) and arrs = u, K, ...;
    returns U', K'. t is unused by the rhs! itself (the boundary values come in the tree faces)."""
    u = arrs[0]
    nk, nout = (1, 2) if stage else (0, 1)
    n, _, T, mx, my = u.shape
    Bx = Bx or default_bx(mx)
    hb = min(mx, 8)                                  # halo block rows (the second-minor block size)
    assert mx % Bx == 0 and Bx % hb == 0 and mx % hb == 0, (mx, Bx, hb)
    full = pl.BlockSpec((n, n, None, Bx, my), lambda t, x: (0, 0, t, x, 0))
    # element rows x Bx - 1 (row hb - 1 of its halo block) and (x + 1) Bx (row 0) of the same tree,
    # clamped at the tree's ends (those rows take the tree faces instead); lax.div, not //: floor
    # division lowers through `sign`, which needs a TPU at lowering time (the operands are >= 0)
    lo = pl.BlockSpec((None, n, None, hb, my), lambda t, x: (n - 1, 0, t, jax.lax.div(jnp.maximum(x * Bx - 1, 0), hb), 0))
    hi = pl.BlockSpec((None, n, None, hb, my), lambda t, x: (0, 0, t, jax.lax.div(jnp.minimum((x + 1) * Bx, mx - 1), hb), 0))
    tfx = pl.BlockSpec((None, n, 1, my), lambda t, x: (t, 0, 0, 0))
    tfy = pl.BlockSpec((None, n, Bx, 1), lambda t, x: (t, 0, x, 0))
    smem = pl.BlockSpec(memory_space=SMEM)
    kw = {}
    cp = vmem_params(vmem)
    if cp is not None:
        kw["compiler_params"] = cp
    out = pl.pallas_call(
        make_kernel(Bx, mx, my, hb, stage),
        grid=(T, mx // Bx),
        in_specs=[smem, smem, full, lo, hi] + [full] * (nk + NIN - 1) + [tfx, tfx, tfy, tfy],
        out_specs=[full] * nout,
        out_shape=[jax.ShapeDtypeStruct(u.shape, u.dtype)] * nout,
        **kw,
    )(dh, t, u, u, u, *arrs[1:])
    return tuple(out)


def rhs_reference(dh, t, *arrs):
    """the same rhs! as plain jnp (XLA)"""
    u, ja, ij, tf = arrs[0], arrs[1:5], arrs[5], arrs[6:10]
    acc = jnp.zeros_like(u)
    for d in range(2):
        ft = (ja[2 * d] * A1 + ja[2 * d + 1] * A2) * u
        # HIGHEST: a TPU dot defaults to bf16 inputs, the kernel multiplies in Float32
        acc = acc + jnp.moveaxis(jnp.tensordot(dh, jnp.moveaxis(ft, d, 0), axes=1,
                                               precision=jax.lax.Precision.HIGHEST), 0, d)
    for d in range(2):
        axis = 2 + d                                    # element axis of direction d in a layer array (n, T, mx, my)
        for side in (0, 1):
            li = 0 if side == 0 else N - 1
            own = layer(u, d, li)
            nbr = jnp.roll(layer(u, d, N - 1 - li), 1 if side == 0 else -1, axis)
            pos = jax.lax.broadcasted_iota(jnp.int32, own.shape, axis)
            edge = pos == 0 if side == 0 else pos == own.shape[axis] - 1
            nbr = jnp.where(edge, jnp.moveaxis(tf[2 * d + side], 0, 1), nbr)   # (n, T, 1, my) / (n, T, mx, 1)
            sgn = -1.0 if side == 0 else 1.0
            f = llf(own, nbr, *[sgn * layer(ja[2 * d + j], d, li) for j in range(2)])
            idx = (slice(None),) * d + (li,)
            acc = acc.at[idx].add(FACTOR * f)
    return (-ij * acc,)


def stage_reference(dh, sc, *arrs):
    u, k = arrs[0], arrs[1]
    du = rhs_reference(dh, sc[0:1], u, *arrs[2:])[0]
    kn = sc[2] * k + sc[1] * du
    return (u + sc[3] * kn, kn)


def inputs(T, mx, my, key=0):
    """random smooth-ish state and metric terms in the kernel's shapes (the kernel and the jnp
    reference see the same numbers; correctness against Trixi is E12's `check`)"""
    rng = np.random.default_rng(key)
    shape = (N, N, T, mx, my)
    u = 1.0 + 0.5 * rng.standard_normal(shape)
    ja = []
    for d in range(2):
        for j in range(2):
            base = (2.0 / my if d == 0 else 2.0 / mx) / 2 if j == d else 0.0
            ja.append(base + 1e-4 * rng.standard_normal(shape))
    ij = np.full(shape, mx * my)
    tf = [rng.standard_normal((T, N, 1, my)), rng.standard_normal((T, N, 1, my)),
          rng.standard_normal((T, N, mx, 1)), rng.standard_normal((T, N, mx, 1))]
    f32 = lambda x: jnp.asarray(np.asarray(x), dtype=jnp.float32)
    return f32(lgl_dhat()), f32([0.3]), [f32(q) for q in [u] + ja + [ij] + tf]


def bench(T, mx, my, bxs):
    dh, t, arrs = inputs(T, mx, my)
    E = T * mx * my
    vr = jax.block_until_ready(jax.jit(rhs_reference)(dh, t, *arrs))
    tr = timeit(jax.jit(lambda *a: rhs_reference(*a)[0]), dh, t, *arrs)
    print(f"{T} x {mx}x{my} = {E} elements: jnp / XLA rhs! {tr:8.3f} ms", flush=True)
    sc = jnp.asarray([0.3, 1e-3, -0.5, 0.25], dtype=jnp.float32)
    sargs = [arrs[0], 0.1 * arrs[0]] + arrs[1:]
    vrs = jax.block_until_ready(jax.jit(stage_reference)(dh, sc, *sargs))
    # minimal traffic: rhs! reads u, Ja, J^-1 (+ two halo layers per block), writes du;
    # a stage also reads K and writes U', K'
    for Bx in bxs:
        halo = 2 * N * min(mx, 8) * my * T * (mx // Bx)
        b_rhs = 4 * (E * N ** 2 * (NIN + 1) + halo)
        b_stage = 4 * (E * N ** 2 * (NIN + 3) + halo)
        fp = jax.jit(lambda dh, t, *a: rhs_fused(dh, t, *a, Bx=Bx))
        t0 = time.perf_counter()
        try:
            vp = jax.block_until_ready(fp(dh, t, *arrs))
        except Exception as e:
            print(f"  Bx={Bx}: FAIL {str(e)[:2000]}", flush=True)
            continue
        tcp = time.perf_counter() - t0
        err = float(jnp.max(jnp.abs(vp[0] - vr[0])) / jnp.max(jnp.abs(vr[0])))
        tp = timeit(jax.jit(lambda dh, t, *a: rhs_fused(dh, t, *a, Bx=Bx)[0]), dh, t, *arrs)
        fs = jax.jit(lambda dh, sc, *a: rhs_fused(dh, sc, *a, Bx=Bx, stage=True))
        vs = jax.block_until_ready(fs(dh, sc, *sargs))
        errs = max(float(jnp.max(jnp.abs(p - r)) / jnp.max(jnp.abs(r))) for p, r in zip(vs, vrs))
        ts = timeit(jax.jit(lambda *a: jnp.stack(fs(*a))), dh, sc, *sargs)
        print(f"  Bx={Bx:3d} ({Bx * my} elements per block): rhs! {tp:8.3f} ms (compile {tcp:.1f} s, "
              f"{b_rhs / tp / 1e6:.0f} GB/s, rel. diff {err:.1e}); RK stage {ts:8.3f} ms "
              f"({b_stage / ts / 1e6:.0f} GB/s, rel. diff {errs:.1e})", flush=True)
        print(f"CSV,e29_bench,{T},{mx},{my},{Bx},{err:.3e},{tp:.4f},{errs:.3e},{ts:.4f},{tr:.4f}", flush=True)


def lower(T, mx, my, path, stage=False, Bx=None):
    spec = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
    a = spec(N, N, T, mx, my)
    tfs = [spec(T, N, 1, my), spec(T, N, 1, my), spec(T, N, mx, 1), spec(T, N, mx, 1)]
    f = jax.jit(lambda dh, t, *x: rhs_fused(dh, t, *x, Bx=Bx, stage=stage))
    sc, nin = (spec(4), NIN + 1) if stage else (spec(1), NIN)
    text = f.trace(spec(N, N), sc, *([a] * nin), *tfs).lower(lowering_platforms=("tpu",)).as_text()
    assert "tpu_custom_call" in text
    with open(path, "w") as io:
        io.write(text)
    print(f"wrote {path} ({len(text)} characters) for {T} x {mx}x{my} elements, Bx = {Bx or default_bx(mx)}")


if __name__ == "__main__":
    task = sys.argv[1]
    print("jax", jax.__version__, "devices", jax.devices())
    T, mx, my = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    if task == "bench":
        bxs = [int(s) for s in sys.argv[5].split(",")] if len(sys.argv) > 5 else [default_bx(mx)]
        bench(T, mx, my, bxs)
    elif task == "lower":
        rest = sys.argv[6:]
        Bx = next((int(s) for s in rest if s.isdigit()), None)
        lower(T, mx, my, sys.argv[5], "stage" in rest, Bx)
    else:
        raise SystemExit(__doc__)
