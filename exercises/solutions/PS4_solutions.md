# Problem Set 4: Solutions (instructors only)

```python
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spsl
import sympy as smp
from collections import Counter
```

## Problem 1

(a) Degeneracies: 3 → 1 ($(1,1,1)$); 27 → 4 ($(3,3,3)$ and the permutations of $(1,1,5)$); 41 → 9 ($(1,2,6)$: 6 permutations, $(3,4,4)$: 3); 54 → 12 ($(1,2,7)$: 6, $(2,5,5)$: 3, $(3,3,6)$: 3). Whenever different multisets $\{n_i\}$ give the same sum, the degeneracy is accidental (number-theoretic). Only permutations reflect the cubic symmetry.

(b) The surface term matters: the ratio to the corrected Weyl law is $1.010$, $1.0004$ and $0.9997$, whereas the volume term alone overestimates the count by 28 % at $R=10$ (524 vs 410).

```python
n = np.arange(1, 61)
S = (n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2).ravel()
deg = Counter(S.tolist())
print({s: deg[s] for s in (3, 27, 41, 54)})
assert [deg[s] for s in (3, 27, 41, 54)] == [1, 4, 9, 12]
for R in (10, 20, 40):
    Nc = np.sum(S <= R**2)
    print(R, Nc, Nc / (np.pi * R**3 / 6 - 3 * np.pi * R**2 / 8))
    assert abs(Nc / (np.pi * R**3 / 6 - 3 * np.pi * R**2 / 8) - 1) < 0.02
```

## Problem 2

Second-order finite differences give $E_{1s}=-0.499978$ (relative error $4\times10^{-5}$, from the $1/r$ singularity at small $r$). The levels with $n\le4$ agree to better than $10^{-5}$. The $l=1$ spectrum reproduces $n=2,3,4$, which shows the $l$-degeneracy. Its $n=5$ level is $2\times10^{-4}$ too high, because a state with $\langle r\rangle\approx37$ already feels the wall at $R=80$. $\langle r\rangle_{1s}=1.50004$ (exact $\frac32$) and $\langle r\rangle_{2p}=4.99997$ (exact 5).

```python
def hydrogen(l, N=6000, R=80.0, k=4):
    h = R / (N + 1); r = h * np.arange(1, N + 1)
    E, U = sla.eigh_tridiagonal(1 / h**2 - 1 / r + l * (l + 1) / (2 * r**2), np.full(N - 1, -0.5 / h**2),
                                select="i", select_range=(0, k - 1))
    return E, U / np.sqrt(h), r, h

E0, U0, r, h = hydrogen(0); E1, U1, _, _ = hydrogen(1)
print("l=0:", E0, " l=1:", E1)
assert np.allclose(E0, -0.5 / np.arange(1, 5) ** 2, rtol=1e-4) and np.allclose(E1[:3], -0.5 / np.arange(2, 5) ** 2, rtol=1e-4) and abs(E1[3] / -0.02 - 1) < 1e-3
r1s, r2p = np.sum(U0[:, 0] ** 2 * r) * h, np.sum(U1[:, 0] ** 2 * r) * h
print("<r>_1s =", r1s, " <r>_2p =", r2p)
assert abs(r1s - 1.5) < 1e-3 and abs(r2p - 5) < 1e-3
```

## Problem 3

(a) $\langle2s|z|2p_0\rangle=\int R_{20}R_{21}r^3dr\cdot\langle Y_{00}|\cos\theta|Y_{10}\rangle=(-3\sqrt3)\cdot\frac1{\sqrt3}=-3$. In the $\{2s,2p_0\}$ block the perturbation $Fz$ has off-diagonal element $-3F$, giving $E=-\frac18\pm3F$ for $(2s\mp2p_0)/\sqrt2$. $2p_{\pm1}$ is unshifted to first order.

(b) Dalgarno–Lewis gives $\alpha=4.50137$ ($N=2000$), $4.50034$ ($4000$), $4.500085$ ($8000$) at $R=40$: second-order convergence to $\frac92$. A larger box ($R=60$ with $N=8000$) changes nothing beyond the discretization error. One sparse solve replaces an infinite sum.

(c) The sum over intermediate states includes the **continuum**. The dominant term, $2p$, gives only $2|\langle1s|z|2p_0\rangle|^2/(E_{2p}-E_{1s})=2(128\sqrt2/243)^2/0.375=2.96$, i.e. two thirds of $\alpha$. In a box the continuum becomes a dense set of discrete states. All of them are needed, so the sum requires the full spectrum ($O(N^3)$ work) and converges slowly in $R$.

```python
r_ = smp.symbols("r", positive=True)
R20 = smp.Rational(1, 2) / smp.sqrt(2) * (2 - r_) * smp.exp(-r_ / 2)
R21 = smp.Rational(1, 2) / smp.sqrt(6) * r_ * smp.exp(-r_ / 2)
assert smp.integrate(R20**2 * r_**2, (r_, 0, smp.oo)) == 1 and smp.integrate(R21**2 * r_**2, (r_, 0, smp.oo)) == 1
z_2s2p = smp.simplify(smp.integrate(R20 * R21 * r_**3, (r_, 0, smp.oo)) / smp.sqrt(3))
print("<2s|z|2p0> =", z_2s2p)
assert z_2s2p == -3

def alpha_DL(N, R):
    E, U, r, h = hydrogen(0, N, R, 1)
    H1 = sps.diags([np.full(N - 1, -0.5 / h**2), 1 / h**2 - 1 / r + 1 / r**2, np.full(N - 1, -0.5 / h**2)], [-1, 0, 1], format="csc")
    b = r * U[:, 0]
    return 2 / 3 * h * b @ spsl.spsolve(H1 - E[0] * sps.identity(N, format="csc"), b)

alphas = [alpha_DL(N, 40.0) for N in (2000, 4000, 8000)]
print("alpha (R=40):", alphas, " alpha (N=8000, R=60):", alpha_DL(8000, 60.0))
d = 4.5 - np.array(alphas)
assert abs(alphas[-1] - 4.5) < 2e-4 and np.allclose(np.log2(d[:-1] / d[1:]), 2, atol=0.1)
```

## Problem 4

(a) Project $L_z+2S_z=J_z+S_z$ onto the $J$ multiplet (Wigner–Eckart / projection theorem): $\langle S_z\rangle=m_J\frac{\langle\mathbf S\cdot\mathbf J\rangle}{J(J+1)}$. This gives $g_{3/2}=\frac43$ and $g_{1/2}=\frac23$.

(b) At zero field, $\mathbf L\cdot\mathbf S$ has eigenvalues $-1$ ($J=\frac12$, twofold) and $+\frac12$ ($J=\frac32$, fourfold). The shifts divided by $B$ are $\pm\frac13$ and $\pm\frac23,\pm2$, i.e. $g_Jm_J$ with $g=\frac23$ and $\frac43$. Quadratic (Paschen–Back) corrections are $O(B^2/\xi)\approx10^{-8}$.

```python
def spin_ops(j):
    m = np.arange(j, -j - 1, -1)
    jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
    return (jp + jp.T) / 2, (jp - jp.T) / 2j, np.diag(m)

Ls, Ss = spin_ops(1), spin_ops(0.5)
LS = sum(np.kron(a, b) for a, b in zip(Ls, Ss))
Zm = np.kron(Ls[2], np.eye(2)) + 2 * np.kron(np.eye(3), Ss[2])
B = 1e-4
E0 = np.linalg.eigvalsh(LS); E = np.linalg.eigvalsh(LS + B * Zm)
shifts = (E - np.repeat([-1.0, 0.5], [2, 4])) / B
print("zero-field levels:", E0, " shifts/B:", shifts)
assert np.allclose(E0, [-1, -1, 0.5, 0.5, 0.5, 0.5]) and np.allclose(shifts, [-1/3, 1/3, -2, -2/3, 2/3, 2], atol=1e-3)
```
