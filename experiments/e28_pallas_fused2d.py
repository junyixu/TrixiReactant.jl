"""E28: E26 in 2D, the whole rhs! (and one RK stage) of the E12 brick path as one Pallas TPU kernel.

Case: Trixi's `p4est_2d_dgsem/elixir_euler_source_terms.jl` (E12 `euler2d<T>`, the 2D case of E8/E20):
compressible Euler 2D, periodic in both directions, `source_terms_convergence_test`,
`FluxLaxFriedrichs(max_abs_speed_naive)` on the faces, Kennedy-Gruber flux differencing, n = 4:

    du = -J^-1 (V + factor S) + s

Arrays are the brick path's: one (n, n, Nx, Ny) array per component (nodes i, j, then the element
grid), row-major, so the TPU tiles the element plane (Bx, Ny): one grid step handles Bx x Ny
elements (Bx a multiple of 8, Ny a multiple of 128 or all of it). y neighbours are in the same
block (periodic: `pltpu.roll` along the lanes, nothing to fix at the edge), x neighbours inside the
block by a roll along the sublanes; the first and last element rows of the block take their x
neighbour's face layer from two extra blocks of u (one node layer, hb element rows, with
periodic wrap-around in the index map).

The `stage` variant does one Carpenter-Kennedy RK stage in the same kernel, as in E26:
with scalars (t, dt, a, b) it returns K' = a K + dt du(U, t) and U' = U + b K'.

usage (TPU host, /opt/jax-env/bin/python):
  e28_pallas_fused2d.py bench Nx Ny [Bx,...]               pure JAX on the TPU: kernel vs the same math in jnp
  e28_pallas_fused2d.py lower Nx Ny out.mlir [stage] [Bx]  StableHLO text (kernel as tpu_custom_call) for Reactant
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
from e23_pallas_fd import N, GAMMA, SMEM, lgl_dsplit, node_slice, timeit
from e26_pallas_fused import FACTOR, OMEGA, layer, vmem_params

NV = 4
NIN = NV + 4 + 1 + 2             # u, Ja, J^-1, x


def prim(u):
    """(rho, v1, v2, p, e) of the 2D conservative state"""
    rho = u[0]
    v1, v2 = u[1] / rho, u[2] / rho
    p = (GAMMA - 1) * (u[3] - 0.5 * (u[1] * v1 + u[2] * v2))
    return rho, v1, v2, p, u[3] / rho


def kg(a, b, n1, n2):
    """Trixi's `flux_kennedy_gruber(u_ll, u_rr, normal_direction, ::CompressibleEulerEquations2D)`"""
    rho = 0.5 * (a[0] + b[0])
    v1, v2 = 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])
    p = 0.5 * (a[3] + b[3])
    e = 0.5 * (a[4] + b[4])
    vn = v1 * n1 + v2 * n2
    f1 = rho * vn
    return (f1, f1 * v1 + p * n1, f1 * v2 + p * n2, f1 * e + p * vn)


def flux_normal(u, a, n1, n2):
    """Trixi's `flux(u, normal_direction, ::CompressibleEulerEquations2D)`; a = prim(u)"""
    rho, v1, v2, p = a[0], a[1], a[2], a[3]
    vn = v1 * n1 + v2 * n2
    rvn = rho * vn
    return (rvn, rvn * v1 + p * n1, rvn * v2 + p * n2, (u[3] + p) * vn)


def llf(ul, ur, n1, n2):
    """`FluxLaxFriedrichs(max_abs_speed_naive)`"""
    al, ar = prim(ul), prim(ur)
    fl, fr = flux_normal(ul, al, n1, n2), flux_normal(ur, ar, n1, n2)
    vl = al[1] * n1 + al[2] * n2
    vr = ar[1] * n1 + ar[2] * n2
    cl = jnp.sqrt(GAMMA * al[3] / al[0])
    cr = jnp.sqrt(GAMMA * ar[3] / ar[0])
    lam = jnp.maximum(jnp.abs(vl), jnp.abs(vr)) + jnp.maximum(cl, cr) * jnp.sqrt(n1 * n1 + n2 * n2)
    return [0.5 * (fl[k] + fr[k]) - 0.5 * lam * (ur[k] - ul[k]) for k in range(NV)]


def source_terms(x1, x2, t):
    """`source_terms_convergence_test(u, x, t, ::CompressibleEulerEquations2D)`"""
    arg = OMEGA * (x1 + x2 - t)
    si, co = jnp.sin(arg), jnp.cos(arg)
    rho = 2.0 + 0.1 * si
    rho_x = OMEGA * 0.1 * co
    tmp = (2.0 * rho - 1.0) * (GAMMA - 1)
    du2 = rho_x * (1.0 + tmp)
    return [rho_x, du2, du2, 2.0 * rho_x * (rho + tmp)]


def volume_into(o_r, ds_ref, a, ja):
    """flux-differencing volume integral into o_r (zero diagonal of D_split skipped), E23's slab sums"""
    for v in range(NV):
        o_r[v][...] = jnp.zeros_like(a[0])
    for d in range(2):
        for i in range(N):
            ai = [node_slice(x, d, i) for x in a]
            jai = [node_slice(ja[d][j], d, i) for j in range(2)]
            acc = None
            for ii in range(N):
                if ii == i:
                    continue
                b = [node_slice(x, d, ii) for x in a]
                nrm = [0.5 * (jai[j] + node_slice(ja[d][j], d, ii)) for j in range(2)]
                term = [ds_ref[i, ii] * fk for fk in kg(ai, b, *nrm)]
                acc = term if acc is None else [x + y for x, y in zip(acc, term)]
            idx = [slice(None)] * 4
            idx[d] = slice(i, i + 1)
            for v in range(NV):
                o_r[v][tuple(idx)] = o_r[v][tuple(idx)] + acc[v]


def make_kernel(Bx, Ny, hb, stage=False):
    def kernel(ds_ref, t_ref, *refs):
        u_r, hm_r, hp_r = refs[0:4], refs[4:8], refs[8:12]
        if stage:                                                  # + K in, U' and K' out
            k_r, refs = refs[12:16], refs[0:12] + refs[16:]
        ja_r, ij_r, x_r = refs[12:16], refs[16], refs[17:19]
        o_r = refs[23:27] if stage else refs[19:23]
        t = t_ref[0]
        u = [r[...] for r in u_r]                                  # (n, n, Bx, Ny)
        ja = [[ja_r[2 * d + j][...] for j in range(2)] for d in range(2)]
        X = [r[...] for r in x_r]
        volume_into(o_r, ds_ref, prim(u), ja)
        for d in range(2):
            for side in (0, 1):
                li = 0 if side == 0 else N - 1
                own = [layer(q, d, li) for q in u]                 # (n, Bx, Ny)
                other = [layer(q, d, N - 1 - li) for q in u]
                sgn = -1.0 if side == 0 else 1.0
                nrm = [sgn * layer(ja[d][j], d, li) for j in range(2)]
                axis, size = (1, Bx) if d == 0 else (2, Ny)
                shift = 1 if side == 0 else size - 1               # -face: from element - 1
                nbr = [pltpu.roll(q, shift, axis) for q in other]
                if d == 0:                                         # block edge rows: from the halo blocks
                    pos = jax.lax.broadcasted_iota(jnp.int32, own[0].shape, 1)
                    if side == 0:
                        edge, halo = pos == 0, [r[:, hb - 1:hb, :] for r in hm_r]
                    else:
                        edge, halo = pos == Bx - 1, [r[:, 0:1, :] for r in hp_r]
                    nbr = [jnp.where(edge, halo[c], nbr[c]) for c in range(NV)]
                f = llf(own, nbr, *nrm)
                idx = (slice(None),) * d + (li,)
                for c in range(NV):
                    o_r[c][idx] = o_r[c][idx] + FACTOR * f[c]
        s = source_terms(*X, t)
        ij = ij_r[...]
        if stage:
            dt, a, b = t_ref[1], t_ref[2], t_ref[3]
            uo_r = refs[19:23]
            for c in range(NV):
                kn = a * k_r[c][...] + dt * (-ij * o_r[c][...] + s[c])
                o_r[c][...] = kn
                uo_r[c][...] = u[c] + b * kn
        else:
            for c in range(NV):
                o_r[c][...] = -ij * o_r[c][...] + s[c]
    return kernel


def default_bx(Nx):
    return min(Nx, 8)


def rhs_fused(ds, t, *arrs, Bx=None, vmem=96 * 2**20, stage=False):
    """arrs: u (4), Ja (4, Ja[2(d-1) + j] = component j of Ja^d), J^-1, x (2); each (n, n, Nx, Ny).
    stage: t = (t, dt, a, b) and arrs = u (4), K (4), Ja, J^-1, x; returns U' (4), K' (4)"""
    u = arrs[0:NV]
    nk, nout = (NV, 2 * NV) if stage else (0, NV)
    n, _, Nx, Ny = u[0].shape
    Bx = Bx or default_bx(Nx)
    hb = min(Nx, 8)                                  # halo block rows (the second-minor block size)
    assert Nx % Bx == 0 and Bx % hb == 0 and Nx % hb == 0, (Nx, Bx, hb)
    full = pl.BlockSpec((n, n, Bx, Ny), lambda x: (0, 0, x, 0))
    # element row x Bx - 1 (row hb - 1 of its halo block) and (x + 1) Bx (row 0), periodic
    lo = pl.BlockSpec((None, n, hb, Ny), lambda x: (n - 1, 0, ((x * Bx + Nx - 1) % Nx) // hb, 0))
    hi = pl.BlockSpec((None, n, hb, Ny), lambda x: (0, 0, (((x + 1) * Bx) % Nx) // hb, 0))
    smem = pl.BlockSpec(memory_space=SMEM)
    kw = {}
    cp = vmem_params(vmem)
    if cp is not None:
        kw["compiler_params"] = cp
    out = pl.pallas_call(
        make_kernel(Bx, Ny, hb, stage),
        grid=(Nx // Bx,),
        in_specs=[smem, smem] + [full] * NV + [lo] * NV + [hi] * NV + [full] * (nk + NIN - NV),
        out_specs=[full] * nout,
        out_shape=[jax.ShapeDtypeStruct(u[0].shape, u[0].dtype)] * nout,
        **kw,
    )(ds, t, *u, *u, *u, *arrs[NV:NV + nk], *arrs[NV + nk:])
    return tuple(out)


def rhs_reference(ds, t, *arrs):
    """the same rhs! as plain jnp (XLA), periodic"""
    u, ja, ij, X = arrs[0:4], arrs[4:8], arrs[8], arrs[9:11]
    a = prim(u)
    acc = [jnp.zeros_like(u[0]) for _ in range(NV)]
    for d in range(2):
        for ii in range(N):
            b = [node_slice(x, d, ii) for x in a]
            nrm = [0.5 * (ja[2 * d + j] + node_slice(ja[2 * d + j], d, ii)) for j in range(2)]
            f = kg(a, b, *nrm)
            col = ds[:, ii].reshape([N if k == d else 1 for k in range(2)] + [1, 1])
            acc = [acc[k] + col * f[k] for k in range(NV)]
    for d in range(2):
        axis = 1 + d                                    # element axis of direction d in a layer array
        for side in (0, 1):
            li = 0 if side == 0 else N - 1
            own = [layer(q, d, li) for q in u]
            other = [layer(q, d, N - 1 - li) for q in u]
            nbr = [jnp.roll(q, 1 if side == 0 else -1, axis) for q in other]
            sgn = -1.0 if side == 0 else 1.0
            f = llf(own, nbr, *[sgn * layer(ja[2 * d + j], d, li) for j in range(2)])
            idx = (slice(None),) * d + (li,)
            acc = [acc[c].at[idx].add(FACTOR * f[c]) for c in range(NV)]
    s = source_terms(*X, t[0])
    return tuple(-ij * acc[c] + s[c] for c in range(NV))


def stage_reference(ds, sc, *arrs):
    u, k = arrs[0:4], arrs[4:8]
    du = rhs_reference(ds, sc[0:1], *u, *arrs[8:])
    kn = [sc[2] * k[c] + sc[1] * du[c] for c in range(NV)]
    return tuple(u[c] + sc[3] * kn[c] for c in range(NV)) + tuple(kn)


def inputs(Nx, Ny, t=0.3, key=0):
    """a uniform Cartesian brick mesh of [0, 2]^2 (nodes at LGL points) and a smooth physical state"""
    rng = np.random.default_rng(key)
    xi = np.array([-1.0, -1 / np.sqrt(5), 1 / np.sqrt(5), 1.0])
    h = 2.0 / np.array([Nx, Ny])
    shape = (N, N, Nx, Ny)

    def coord(a, Ne):
        c = (np.arange(Ne) + 0.5) * h[a]
        x = c[None, :] + 0.5 * h[a] * xi[:, None]          # (n, Ne)
        sh = [1] * 4
        sh[a], sh[2 + a] = N, Ne
        return np.broadcast_to(x.reshape(sh), shape)

    X = [coord(0, Nx), coord(1, Ny)]
    ini = 2.0 + 0.1 * np.sin(OMEGA * (X[0] + X[1] - t))
    u = [ini * (1 + 0.01 * rng.standard_normal(shape)) for _ in range(3)] + [ini ** 2]
    ja = []
    for d in range(2):
        for j in range(2):
            base = h[1 - d] / 2 if j == d else 0.0
            ja.append(base + 1e-4 * rng.standard_normal(shape))
    ij = np.full(shape, 4 / (h[0] * h[1]))
    f32 = lambda x: jnp.asarray(x, dtype=jnp.float32)
    return f32(lgl_dsplit(N)), f32([t]), [f32(q) for q in u + ja + [ij] + X]


def bench(Nx, Ny, bxs):
    ds, t, arrs = inputs(Nx, Ny)
    E = Nx * Ny
    stack = lambda f: (lambda *a: jnp.stack(f(*a)))
    vr = jax.block_until_ready(jax.jit(rhs_reference)(ds, t, *arrs))
    tr = timeit(jax.jit(stack(rhs_reference)), ds, t, *arrs)
    print(f"{Nx}x{Ny} = {E} elements: jnp / XLA rhs! {tr:8.3f} ms", flush=True)
    sc = jnp.asarray([0.3, 1e-3, -0.5, 0.25], dtype=jnp.float32)
    ks = [0.1 * q for q in arrs[0:NV]]
    sargs = arrs[0:NV] + ks + arrs[NV:]
    vrs = jax.block_until_ready(jax.jit(stage_reference)(ds, sc, *sargs))
    # minimal traffic: rhs! reads u, Ja, J^-1, x (+ two halo layers per block), writes du;
    # a stage also reads K and writes U', K'
    for Bx in bxs:
        halo = 2 * NV * N * min(Nx, 8) * Ny * (Nx // Bx)
        b_rhs = 4 * (E * N ** 2 * (NIN + NV) + halo)
        b_stage = 4 * (E * N ** 2 * (NIN + 3 * NV) + halo)
        fp = jax.jit(lambda ds, t, *a: rhs_fused(ds, t, *a, Bx=Bx))
        t0 = time.perf_counter()
        try:
            vp = jax.block_until_ready(fp(ds, t, *arrs))
        except Exception as e:
            print(f"  Bx={Bx}: FAIL {str(e)[:2000]}", flush=True)
            continue
        tcp = time.perf_counter() - t0
        err = max(float(jnp.max(jnp.abs(p - r)) / jnp.max(jnp.abs(r))) for p, r in zip(vp, vr))
        tp = timeit(jax.jit(stack(lambda ds, t, *a: rhs_fused(ds, t, *a, Bx=Bx))), ds, t, *arrs)
        fs = jax.jit(lambda ds, sc, *a: rhs_fused(ds, sc, *a, Bx=Bx, stage=True))
        vs = jax.block_until_ready(fs(ds, sc, *sargs))
        errs = max(float(jnp.max(jnp.abs(p - r)) / jnp.max(jnp.abs(r))) for p, r in zip(vs, vrs))
        ts = timeit(jax.jit(lambda *a: jnp.stack(fs(*a))), ds, sc, *sargs)
        print(f"  Bx={Bx:3d} ({Bx * Ny} elements per block): rhs! {tp:8.3f} ms (compile {tcp:.1f} s, "
              f"{b_rhs / tp / 1e6:.0f} GB/s, rel. diff {err:.1e}); RK stage {ts:8.3f} ms "
              f"({b_stage / ts / 1e6:.0f} GB/s, rel. diff {errs:.1e})", flush=True)
        print(f"CSV,e28_bench,{Nx},{Ny},{Bx},{err:.3e},{tp:.4f},{errs:.3e},{ts:.4f},{tr:.4f}", flush=True)


def lower(Nx, Ny, path, stage=False, Bx=None):
    spec = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
    a = spec(N, N, Nx, Ny)
    f = jax.jit(lambda ds, t, *x: rhs_fused(ds, t, *x, Bx=Bx, stage=stage))
    sc, nin = (spec(4), NIN + NV) if stage else (spec(1), NIN)
    text = f.trace(spec(N, N), sc, *([a] * nin)).lower(lowering_platforms=("tpu",)).as_text()
    assert "tpu_custom_call" in text
    with open(path, "w") as io:
        io.write(text)
    print(f"wrote {path} ({len(text)} characters) for {Nx}x{Ny} elements, Bx = {Bx or default_bx(Nx)}")


if __name__ == "__main__":
    task = sys.argv[1]
    print("jax", jax.__version__, "devices", jax.devices())
    Nx, Ny = int(sys.argv[2]), int(sys.argv[3])
    if task == "bench":
        bxs = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else [default_bx(Nx)]
        bench(Nx, Ny, bxs)
    elif task == "lower":
        rest = sys.argv[5:]
        Bx = next((int(s) for s in rest if s.isdigit()), None)
        lower(Nx, Ny, sys.argv[4], "stage" in rest, Bx)
    else:
        raise SystemExit(__doc__)
