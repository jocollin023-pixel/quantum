# Problem Set 1: Solutions (instructors only)

All code blocks run in order in one namespace; `pytest tests/test_solutions.py` executes them and checks the `assert` statements.

```python
import numpy as np
import scipy.linalg as sla
from scipy.optimize import brentq
```

## Problem 1

(a) With $\psi_j=\sin(kx_j)$, $\psi_{j+1}+\psi_{j-1}=2\cos(kh)\psi_j$, so
$-\frac{1}{2h^2}(\psi_{j+1}-2\psi_j+\psi_{j-1})=\frac{1-\cos kh}{h^2}\psi_j=\frac{2}{h^2}\sin^2\frac{kh}2\,\psi_j$. The boundary conditions $\psi_0=\psi_{N+1}=0$ hold because $k(N+1)h=n\pi$.

(b) $\frac{2}{h^2}\sin^2\frac{kh}{2}=\frac{k^2}{2}\big(1-\frac{(kh)^2}{12}+\dots\big)$.

(c) $(k_{10}h)^2/12<10^{-4}$ gives $h<\sqrt{12\times10^{-4}}/(10\pi)$, i.e. $N\geq906$. The $O(h^4)$ term is positive, so the prediction is very slightly conservative. The numerics confirm it: $N=905$ gives $1.0019\times10^{-4}$ and $N=906$ gives $0.99974\times10^{-4}$.

```python
L = 1.0
def fd_box(N, k=10):
    h = L / (N + 1)
    E = sla.eigh_tridiagonal(np.full(N, 1 / h**2), np.full(N - 1, -0.5 / h**2),
                             eigvals_only=True, select="i", select_range=(0, k - 1))
    return E, h

E, h = fd_box(200)
n = np.arange(1, 11)
assert np.allclose(E, 2 / h**2 * np.sin(n * np.pi * h / 2) ** 2, rtol=1e-12)   # (a) exact formula

k10 = 10 * np.pi
N_pred = int(np.ceil(L / (np.sqrt(12e-4) / k10) - 1))
rel = lambda N: abs(fd_box(N)[0][9] - k10**2 / 2) / (k10**2 / 2)
print("predicted N:", N_pred, " rel. errors at N-1, N:", rel(N_pred - 1), rel(N_pred))
assert N_pred == 906 and rel(N_pred) < 1e-4 < rel(N_pred - 1)
```

## Problem 2

(a) Inside, $\psi=\cos kx$ (even) or $\sin kx$ (odd); outside, $\psi\propto e^{-\kappa|x|}$ with $k^2+\kappa^2=2V_0$. Matching $\psi'/\psi$ at $x=a$ gives
even: $\sqrt{z_0^2-z^2}=z\tan z$; odd: $\sqrt{z_0^2-z^2}=-z\cot z$. Each branch of $\tan$ or $\cot$ contributes one root while $z<z_0$, so there are $\lceil2z_0/\pi\rceil$ states. Here $z_0=\sqrt{20}=4.472$, which gives **3 bound states**.

(b) $E=-9.180260,\ -6.779060,\ -3.054234$.

(c) A grid point that falls just inside or outside the jump produces an $O(h)$ error. With $x=\pm a$ on the grid and the mean value $V(\pm a)=-V_0/2$, the error is $O(h^2)$: it falls by a factor of 4 per halving of $h$ ($1.07\times10^{-3}\to2.7\times10^{-4}\to6.7\times10^{-5}\to1.7\times10^{-5}$).

```python
V0, a = 10.0, 1.0
z0 = a * np.sqrt(2 * V0)
nb = int(np.ceil(2 * z0 / np.pi))
roots = []
for j in range(nb):
    lo, hi = j * np.pi / 2 + 1e-12, min((j + 1) * np.pi / 2 - 1e-12, z0)
    f = (lambda z: np.sqrt(z0**2 - z**2) - z * np.tan(z)) if j % 2 == 0 else (lambda z: np.sqrt(z0**2 - z**2) + z / np.tan(z))
    roots.append(brentq(f, lo, hi, xtol=1e-14))
E_an = np.array([z**2 / (2 * a**2) - V0 for z in roots])
print("bound states:", nb, E_an)

errs = []
for m in (50, 100, 200, 400):
    h = a / m
    x = np.arange(-12.0, 12.0 + h / 2, h)
    V = np.where(np.abs(x) < a, -V0, 0.0)
    V[np.isclose(np.abs(x), a, rtol=0, atol=1e-9)] = -V0 / 2
    E = sla.eigh_tridiagonal(1 / h**2 + V, np.full(len(x) - 1, -0.5 / h**2), eigvals_only=True, select="i", select_range=(0, nb - 1))
    errs.append(np.abs(E - E_an).max())
orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
print("errors:", errs, "orders:", orders)
assert nb == 3 and np.allclose(orders, 2, atol=0.05)
```

## Problem 3

(a) $x=(a+a^\dagger)/\sqrt2$ gives $x^2|n\rangle=\frac12\big[\sqrt{n(n-1)}\,|n-2\rangle+(2n+1)|n\rangle+\sqrt{(n+1)(n+2)}\,|n+2\rangle\big]$. Since $x^2$ is Hermitian,
$\langle n|x^4|n\rangle=\|x^2|n\rangle\|^2=\frac14\big[n(n-1)+(2n+1)^2+(n+1)(n+2)\big]=\frac34(2n^2+2n+1)$.

(b) Correct for $n\leq17$. The last two diagonal elements are wrong by 95 and 395: the intermediate states $n+1,n+2$ needed for $\langle n|x^4|n\rangle$ have been cut off.

(c) Build $X$ in a basis of size $n_\text{max}+2$ (in general $n_\text{max}+p/2$ for $x^p$), multiply, then truncate.

```python
def xmat(n):
    A = np.diag(np.sqrt(np.arange(1, n)), 1)
    return (A + A.T) / np.sqrt(2)
nmax = 20
n = np.arange(nmax)
exact = 0.75 * (2 * n**2 + 2 * n + 1)
naive = np.diag(np.linalg.matrix_power(xmat(nmax), 4))
padded = np.diag(np.linalg.matrix_power(xmat(nmax + 2), 4))[:nmax]
print("naive errors in the last two states:", (exact - naive)[-2:])
assert np.abs(naive - exact)[:nmax - 2].max() < 1e-10 and np.allclose((exact - naive)[-2:], [95, 395])
assert np.abs(padded - exact).max() < 1e-10
```

## Problem 4

(a) Taylor-expand $\psi(x\pm h)$, add, and eliminate $\psi^{(4)}=(g\psi)''$ with the three-point formula. With $f=1+h^2g/12$:
$f_{i+1}\psi_{i+1}=(12-10f_i)\psi_i-f_{i-1}\psi_{i-1}$, with local error $O(h^6)$.

(b) $E_0=0.5$ to $4\times10^{-11}$ with 800 steps.

(c) For a two-step method applied to a *second-order* equation, a local error $O(h^{p+2})$ produces a global error $O(h^p)$: errors are amplified like $h^{-2}$ over the integration. Numerov's local $O(h^6)$ therefore gives a global order of 4. The matching condition does not spoil this: at the eigenvalue the solution is even, and the centred difference $(\psi(h)-\psi(-h))/2h$ vanishes exactly for an even function. The measured order is **4.00**.

```python
def numerov(E, xs):
    h = xs[1] - xs[0]
    f = 1 + h * h * 2 * (E - 0.5 * xs**2) / 12
    psi = np.zeros_like(xs); psi[1] = 1e-10
    for i in range(1, len(xs) - 1):
        psi[i + 1] = ((12 - 10 * f[i]) * psi[i] - f[i - 1] * psi[i - 1]) / f[i + 1]
    return psi

def E0(N):
    xs = np.linspace(-8, 0, N + 1)
    h = xs[1] - xs[0]
    xs = np.append(xs, h)                       # one point past 0 for the centred derivative
    return brentq(lambda E: (lambda p: p[-1] - p[-3])(numerov(E, xs)), 0.3, 0.7, xtol=1e-15)

errs = np.array([abs(E0(N) - 0.5) for N in (100, 200, 400, 800)])
orders = np.log2(errs[:-1] / errs[1:])
print("errors:", errs, "orders:", orders)
assert np.allclose(orders, 4, atol=0.1)
```
