# Problem Set 6: Solutions (instructors only)

```python
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
rng = np.random.default_rng(606)
```

## Problem 1

(a) At $E=0$ the wavelength is commensurate with the lattice ($k=\pi/2$). The phase of the transfer-matrix product does not randomize uniformly, and the perturbation theory breaks down (Kappus–Wegner anomaly). The exact coefficient is $1/105.045$ instead of $1/96$.

(b) and (c) The key numerical subtlety is the **initial transient**. The starting vector is not aligned with the growing direction, which adds an $O(1)$ offset to $\ln|\psi_L|$ and biases $\gamma$ by $O(1/L)$. For $W=0.25$, $\gamma L\approx17$ at $L=20\,000$, and the bias is several per cent: a naive run gives $0.959\pm0.008$, a $5\sigma$ "disagreement". Measuring the growth only after a burn-in of $10\,000$ steps (much longer than $1/\gamma\approx1200$) removes it. Both disorder strengths then agree with the Thouless formula: $1.003\pm0.003$ ($W=0.5$) and $1.000\pm0.005$ ($W=0.25$). This is a good example of a systematic error masquerading as physics.

```python
def lyapunov(E, W, M=1000, L=60000, burn=10000):
    """Growth rate of |psi| between step `burn` and step L (discarding the initial transient)."""
    p0, p1, lg = np.zeros(M), np.ones(M), np.zeros(M)
    for i in range(L):
        p0, p1 = p1, (E - rng.uniform(-W / 2, W / 2, M)) * p1 - p0
        if i % 20 == 19:
            nrm = np.abs(p1); lg += np.log(nrm); p0 /= nrm; p1 /= nrm
        if i == burn - 1:
            lg_burn = lg + np.log(np.abs(p1))
    g = (lg + np.log(np.abs(p1)) - lg_burn) / (L - burn)
    return g.mean(), g.std(ddof=1) / np.sqrt(M)

E = 1.0
ratios = {}
for W in (0.5, 0.25):
    g, dg = lyapunov(E, W)
    th = W**2 / (96 * (1 - E**2 / 4))
    ratios[W] = (g / th, dg / th)
    print(f"W = {W}: gamma = {g:.6f} +- {dg:.6f}, Thouless {th:.6f}, ratio {g / th:.4f} +- {dg / th:.4f}")
assert all(abs(r - 1) < max(0.015, 4 * dr) for r, dr in ratios.values())
```

## Problem 2

(a) Each edge mode decays into the bulk as $(v/w)^{n}$ per cell. The two modes overlap on the far edge with amplitude $(v/w)^{N_c}$, and this tunnelling matrix element splits them into $\pm\epsilon$.

(b) $|E_\text{min}|/(v/w)^{N_c}$ converges rapidly to $0.75$ for $v/w=0.5$ and to $0.91$ for $v/w=0.3$, i.e. to $w\,(1-v^2/w^2)$. The factor $1-(v/w)^2$ is the squared normalization of the edge state, $\sum_n(v/w)^{2n}=1/(1-v^2/w^2)$, appearing once for each edge.

```python
def ssh_open(Nc, v, w):
    off = np.zeros(2 * Nc - 1); off[0::2] = v; off[1::2] = w
    return sla.eigh_tridiagonal(np.zeros(2 * Nc), off, eigvals_only=True)

w = 1.0
for v in (0.5, 0.3):
    pref = [np.abs(ssh_open(Nc, v, w)).min() / (v / w) ** Nc for Nc in (6, 10, 14, 18)]
    print(f"v/w = {v}: prefactors {np.round(pref, 10)}, 1 - (v/w)^2 = {1 - v**2}")
    assert abs(pref[-1] - w * (1 - v**2 / w**2)) < 1e-6
```

## Problem 3

(a) $\hat{\mathbf d}$ wraps the sphere when the sign of $d_z$ differs between the Dirac points $(0,0)$, $(\pi,\pi)$ and $(0,\pi),(\pi,0)$. This gives $C=0$ for $|u|>2$, and opposite signs for $-2<u<0$ and $0<u<2$. With the conventions of ADV-04 (lower band), $C(-1)=-1$ and $C(1)=+1$ in this FHS implementation (the overall sign depends on the band and orientation convention).

(b) FHS computes each plaquette's Berry flux as the phase of a product of link variables, in $(-\pi,\pi]$. The fluxes sum exactly to $2\pi\times$integer, because every link appears twice with opposite orientation: the sum of principal-value phases differs from zero only by the windings. The result is an integer for any grid on which no plaquette flux exceeds $\pi$.

```python
def h_qwz(kx, ky, u):
    dz = u + np.cos(kx) + np.cos(ky)
    return np.array([[dz, np.sin(kx) - 1j * np.sin(ky)], [np.sin(kx) + 1j * np.sin(ky), -dz]])

def chern_fhs(u, N=24):
    ks = 2 * np.pi * np.arange(N) / N
    V = np.array([[np.linalg.eigh(h_qwz(kx, ky, u))[1][:, 0] for ky in ks] for kx in ks])
    U1 = np.einsum("ijk,ijk->ij", V.conj(), np.roll(V, -1, 0))
    U2 = np.einsum("ijk,ijk->ij", V.conj(), np.roll(V, -1, 1))
    F = np.angle(U1 * np.roll(U2, -1, 0) / np.roll(U1, -1, 1) / U2)
    return F.sum() / (2 * np.pi)

C = [chern_fhs(u) for u in (-3, -1, 1, 3)]
print("C(u = -3, -1, 1, 3) =", np.round(C, 12))
assert np.allclose(C, [0, -1, 1, 0], atol=1e-10)
```

## Problem 4

(a) $S^+_iS^-_{i+1}=c_i^\dagger c_{i+1}$ for bulk bonds. The boundary bond carries the string $(-1)^{N_f-1}$, so with $N_f=N/2$ fermions the boundary condition is periodic for odd $N/2$ and antiperiodic for even $N/2$. The single-particle energies are $\cos k$; filling the $N/2$ lowest gives $E_0$.

(b) ED and free fermions agree to $10^{-15}$ for all $N$.

(c) $\epsilon(k)=\cos k$ has Fermi velocity $v=|\sin k_F|=1$ at $k_F=\pi/2$. A $c=1$ CFT predicts $e_N=e_\infty-\pi vc/6N^2$. Free fermions up to $N=2000$ confirm $(e_N+1/\pi)N^2\to-\pi/6$.

```python
def xx_ed(N):
    al = np.arange(2**N, dtype=np.int64)
    st = al[np.bitwise_count(al) == N // 2]
    bits = (st[:, None] >> np.arange(N)) & 1
    rows, cols = [], []
    for i in range(N):
        j = (i + 1) % N
        f = bits[:, i] != bits[:, j]
        rows.append(np.nonzero(f)[0]); cols.append(np.searchsorted(st, st[f] ^ ((1 << i) | (1 << j))))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    H = sp.csr_matrix((np.full(len(rows), 0.5), (rows, cols)), shape=(len(st),) * 2)
    return spla.eigsh(H, k=1, which="SA")[0][0] / N

def xx_ff(N):
    shift = 0.5 if (N // 2) % 2 == 0 else 0.0
    eps = np.sort(np.cos(2 * np.pi * (np.arange(N) + shift) / N))
    return eps[: N // 2].sum() / N

for N in (8, 12, 16, 20):
    ed, ff = xx_ed(N), xx_ff(N)
    print(f"N = {N}: ED {ed:.15f}, free fermions {ff:.15f}")
    assert abs(ed - ff) < 1e-12
scaled = [(xx_ff(N) + 1 / np.pi) * N**2 for N in (200, 1000, 2000)]
print("(e_N + 1/pi) N^2:", scaled, " -pi/6 =", -np.pi / 6)
assert abs(scaled[-1] + np.pi / 6) < 1e-5
```
