"""Minimal repro, JAX side: 3D flux-differencing volume term (compressible Euler, Kennedy-Gruber
two-point flux, curved-element metric terms), written as plain jnp array code. Line-for-line the
same as fd_reactant.jl.

For every node and every direction d,
    V[i] = sum_ii D_split[i, ii] * f_KG(u_i, u_ii, (Ja^d_i + Ja^d_ii) / 2)
along the node index of direction d. n = 4 nodes per direction, Float32.

Arrays: one per variable, logical shape (n, n, n, E), row-major (element index fastest in memory).

usage: python fd_jax.py [E] [hlo_out.txt]
"""
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

N = 4
GAMMA = 1.4


def lgl_dsplit():
    x = np.array([-1.0, -1 / np.sqrt(5), 1 / np.sqrt(5), 1.0])
    w = np.array([1 / np.prod([x[j] - x[k] for k in range(N) if k != j]) for j in range(N)])
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                D[i, j] = w[j] / w[i] / (x[i] - x[j])
        D[i, i] = -D[i].sum()
    q = np.array([1 / 6, 5 / 6, 5 / 6, 1 / 6])
    Ds = 2 * D
    Ds[0, 0] += 1 / q[0]
    Ds[-1, -1] -= 1 / q[-1]
    return Ds


def val(c, i, j, k, e):
    """smooth test data, a function of the 1-based logical indices (same in Julia)"""
    return np.sin(0.37 * c + 1.3 * i + 2.1 * j + 2.9 * k + 0.001 * e)


def inputs(E):
    i, j, k, e = np.meshgrid(np.arange(1, N + 1), np.arange(1, N + 1), np.arange(1, N + 1),
                             np.arange(1, E + 1), indexing="ij")
    rho = 1 + 0.1 * val(1, i, j, k, e)
    v = [0.1 * val(1 + m, i, j, k, e) for m in (1, 2, 3)]
    p = 1 + 0.1 * val(5, i, j, k, e)
    u = [rho, rho * v[0], rho * v[1], rho * v[2],
         p / (GAMMA - 1) + 0.5 * rho * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2)]
    ja = [0.01 * val(10 + 3 * (d - 1) + jj, i, j, k, e) + (1 / 64 if jj == d else 0.0)
          for d in (1, 2, 3) for jj in (1, 2, 3)]
    f32 = lambda x: jnp.asarray(x, dtype=jnp.float32)
    return f32(lgl_dsplit()), tuple(map(f32, u)), tuple(map(f32, ja))


def nodeslice(x, d, i):
    """node i (1-based, kept as size 1) of node direction d (1-based)"""
    idx = [slice(None)] * 4
    idx[d - 1] = slice(i - 1, i)
    return x[tuple(idx)]


def col(ds, ii, d):
    """column ii of D_split, shaped to broadcast along node direction d"""
    return ds[:, ii - 1].reshape([N if k == d - 1 else 1 for k in range(4)])


def prim(u):
    rho = u[0]
    v1, v2, v3 = u[1] / rho, u[2] / rho, u[3] / rho
    p = (GAMMA - 1) * (u[4] - 0.5 * (u[1] * v1 + u[2] * v2 + u[3] * v3))
    return rho, v1, v2, v3, p, u[4] / rho


def kg(a, b, n1, n2, n3):
    rho = 0.5 * (a[0] + b[0])
    v1, v2, v3 = 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]), 0.5 * (a[3] + b[3])
    p = 0.5 * (a[4] + b[4])
    e = 0.5 * (a[5] + b[5])
    vn = v1 * n1 + v2 * n2 + v3 * n3
    f1 = rho * vn
    return (f1, f1 * v1 + p * n1, f1 * v2 + p * n2, f1 * v3 + p * n3, f1 * e + p * vn)


def fd_volume(ds, u, ja):
    a = prim(u)
    acc = None
    for d in (1, 2, 3):
        for ii in range(1, N + 1):
            b = [nodeslice(x, d, ii) for x in a]
            nrm = [0.5 * (ja[3 * (d - 1) + j] + nodeslice(ja[3 * (d - 1) + j], d, ii)) for j in range(3)]
            f = kg(a, b, *nrm)
            c = col(ds, ii, d)
            t = [c * fk for fk in f]
            acc = t if acc is None else [x + y for x, y in zip(acc, t)]
    return tuple(acc)


def main():
    E = int(sys.argv[1]) if len(sys.argv) > 1 else 262144
    hlo_out = sys.argv[2] if len(sys.argv) > 2 else None
    print("jax", jax.__version__, "devices", jax.devices(), flush=True)
    ds, u, ja = inputs(E)
    f = jax.jit(fd_volume)
    t0 = time.perf_counter()
    compiled = f.lower(ds, u, ja).compile()
    tc = time.perf_counter() - t0
    V = compiled(ds, u, ja)
    jax.block_until_ready(V)
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        jax.block_until_ready(compiled(ds, u, ja))
        ts.append(time.perf_counter() - t0)
    tm = 1e3 * float(np.median(ts))
    bytes_min = 4 * (5 + 9 + 5) * N ** 3 * E
    print(f"E = {E}: compile {tc:.1f} s, run {tm:.3f} ms (median of 20), "
          f"{bytes_min / tm / 1e6:.0f} GB/s for the minimal traffic (read u, Ja; write V once)")
    for c in range(5):
        x = np.asarray(V[c], dtype=np.float64)
        print(f"  V[{c + 1}]: sum|V| = {np.abs(x).sum():.6e}, max|V| = {np.abs(x).max():.6e}")
    if hlo_out:
        with open(hlo_out, "w") as io:
            io.write(compiled.as_text())
        print("wrote", hlo_out)
    print(f"CSV,jax,{jax.__version__},{E},{tc:.2f},{tm:.4f}", flush=True)


if __name__ == "__main__":
    main()
