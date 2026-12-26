# Problem Set 2: Solutions (instructors only)

```python
import numpy as np
import scipy.linalg as sla
import scipy.special as ss

def xmat(n):
    A = np.diag(np.sqrt(np.arange(1, n)), 1)
    return (A + A.T) / np.sqrt(2)
```

## Problem 1

(a) First order: $\langle0|x^4|0\rangle=\frac34$. Second order: $x^4|0\rangle$ has components $\langle2|x^4|0\rangle=3/\sqrt2$ and $\langle4|x^4|0\rangle=\sqrt{6}/2$, so
$E^{(2)}=-\frac{9/2}{2}-\frac{6/4}{4}=-\frac94-\frac38=-\frac{21}8$.

(b) The quotient $r(\lambda)=(E_0-\frac12-\frac34\lambda)/\lambda^2=E^{(2)}+E^{(3)}\lambda+\dots$ is linear in $\lambda$ to good accuracy. A quadratic fit through the four points gives an intercept $-2.625$ (exact $-21/8$) and a slope close to $E^{(3)}=\frac{333}{16}=20.81$.

(c) At small $\lambda$ the quotient divides a round-off error of about $10^{-16}$ by $\lambda^2\sim10^{-6}$. At large $\lambda$ the higher orders dominate. The fit uses the whole window and models the leading correction explicitly.

```python
n = 80
X4 = np.linalg.matrix_power(xmat(n + 4), 4)[:n, :n]
H0 = np.diag(np.arange(n) + 0.5)
lams = np.array([1e-3, 2e-3, 4e-3, 8e-3])
E = np.array([np.linalg.eigvalsh(H0 + l * X4)[0] for l in lams])
r = (E - 0.5 - 0.75 * lams) / lams**2
c2, c1, c0 = np.polyfit(lams, r, 2)
print("quotients:", r, " intercept:", c0, " slope:", c1)
assert abs(c0 + 21 / 8) < 2e-3 and abs(c1 - 333 / 16) / (333 / 16) < 0.1
```

## Problem 2

(a) $\sqrt{2V}=\sqrt2(a^2-x^2)$ on $[-a,a]$, so $S_0=\sqrt2[a^2x-x^3/3]_{-a}^{a}=\frac{4\sqrt2}3a^3$.

(b) and (c) The splitting falls from $0.40$ ($a=1.2$) to $1.6\times10^{-5}$ ($a=2$). The local slope of $\ln\Delta$ approaches $-1$ only slowly ($-0.68\to-0.93$). Dividing out the prefactor $\sqrt{S_0}$ brings the slopes much closer to $-1$ ($-0.80\to-0.967$). This confirms both the exponent and the prefactor of the instanton formula.

```python
def splitting(a, N=3000):
    X = a + 5
    x = np.linspace(-X, X, N); h = x[1] - x[0]
    E = sla.eigh_tridiagonal(1 / h**2 + (x**2 - a**2) ** 2, np.full(N - 1, -0.5 / h**2),
                             eigvals_only=True, select="i", select_range=(0, 1))
    return E[1] - E[0]

As = np.array([1.2, 1.4, 1.6, 1.8, 2.0])
D = np.array([splitting(a) for a in As])
S0 = 4 * np.sqrt(2) / 3 * As**3
slope_raw = np.diff(np.log(D)) / np.diff(S0)
slope_pref = np.diff(np.log(D / np.sqrt(S0))) / np.diff(S0)
print("splittings:", D)
print("local slopes of ln D:", slope_raw)
print("local slopes of ln(D/sqrt(S0)):", slope_pref)
assert np.all(np.diff(slope_raw) < 0) and abs(slope_pref[-1] + 1) < abs(slope_raw[-1] + 1) and abs(slope_pref[-1] + 1) < 0.05
```

## Problem 3

(a) With $\ell=(\hbar^2/2mF)^{1/3}=2^{-1/3}$ and $\xi=(x-E)/\ell$, the equation becomes $\psi''=\xi\psi$. The solution that decays is $\mathrm{Ai}(\xi)$, and the wall requires $\mathrm{Ai}(-E/\ell)=0$, so $E_n=-a_n\ell=-a_n/2^{1/3}$.

(b) The maximum error over the five levels falls by a factor of 4 per halving of $h$.

```python
E_ex = -ss.ai_zeros(5)[0] / 2 ** (1 / 3)
errs = []
for N in (1000, 2000, 4000):
    h = 15 / (N + 1); x = h * np.arange(1, N + 1)
    E = sla.eigh_tridiagonal(1 / h**2 + x, np.full(N - 1, -0.5 / h**2), eigvals_only=True, select="i", select_range=(0, 4))
    errs.append(np.abs(E - E_ex).max())
orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
print("exact:", E_ex, " errors:", errs, " orders:", orders)
assert np.allclose(orders, 2, atol=0.05)
```

## Problem 4

(a) At $k=\pi$, the states $e^{i\pi x}$ and $e^{-i\pi x}$ are degenerate ($\frac{\pi^2}2$) and coupled by the matrix element $V_1$. The $2\times2$ problem gives $\frac{\pi^2}{2}\pm|V_1|$, so the gap is $2|V_1|$. Coupling to other plane waves shifts both levels at $O(V_1^2)$, and the gap at relative order $V_1^2/(\text{level spacing})^2$.

(b) $\text{gap}/2V_1=0.99984,\ 0.9999936,\ 0.99999974$. The deviation scales as $V_1^2$ (a factor of 25 for a factor-5 reduction of $V_1$).

(c) Bisection on the plane-wave result gives $V_1\approx3.97$, i.e. a modulation amplitude $2V_1\approx8$, no longer small compared with the spacing $\frac{(3\pi)^2}{2}-\frac{\pi^2}{2}=4\pi^2\approx39$ to the next free-electron level at $k=\pi$.

```python
G = 2 * np.pi
def gap(V1, M=30):
    m = np.arange(-M, M + 1)
    H = np.diag(0.5 * (np.pi + m * G) ** 2) + V1 * (np.eye(2 * M + 1, k=1) + np.eye(2 * M + 1, k=-1))
    e = np.linalg.eigvalsh(H)
    return e[1] - e[0]

dev = np.array([1 - gap(V1) / (2 * V1) for V1 in (0.5, 0.1, 0.02)])
print("relative deviations:", dev, " ratios:", dev[:-1] / dev[1:])
assert np.allclose(dev[:-1] / dev[1:], 25, rtol=0.02)
from scipy.optimize import brentq
V_fail = brentq(lambda V: abs(1 - gap(V) / (2 * V)) - 0.01, 0.5, 10)
print("nearly-free picture off by 1% at V1 =", V_fail)
```
