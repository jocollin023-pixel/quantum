# Problem Set 5: Solutions (instructors only)

```python
import numpy as np
import scipy.special as ss
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

def xmat(n):
    A = np.diag(np.sqrt(np.arange(1, n)), 1)
    return (A + A.T) / np.sqrt(2)
```

## Problem 1

(a) With the Gaussian integrals $\int_0^\infty r^2e^{-2\alpha r^2}dr$ etc.: $\langle T\rangle=\frac32\alpha$ and $\langle V\rangle=-2\sqrt{2\alpha/\pi}$. Setting $dE/d\alpha=0$ gives $\sqrt\alpha=\frac{2}{3}\sqrt{2/\pi}$, i.e. $\alpha^*=\frac{8}{9\pi}=0.28294$ and $E^*=-\frac{4}{3\pi}$.

(b) Quadrature and minimization both reproduce $-0.4244132$ to $10^{-12}$.

(c) A Gaussian has the wrong behaviour at both ends: no cusp at $r=0$ (where $\psi'/\psi=-1$ is required) and too rapid a decay at large $r$. The variational principle bounds the energy, not the quality of the wave function.

```python
E_trial = lambda a: 1.5 * a - 2 * np.sqrt(2 * a / np.pi)
res = minimize_scalar(E_trial, bounds=(0.01, 2), method="bounded", options={"xatol": 1e-10})
def E_quad(a):
    N = quad(lambda r: np.exp(-2 * a * r * r) * r * r, 0, np.inf)[0]
    T = quad(lambda r: 0.5 * (2 * a * r) ** 2 * np.exp(-2 * a * r * r) * r * r, 0, np.inf)[0]
    V = quad(lambda r: -np.exp(-2 * a * r * r) * r, 0, np.inf)[0]
    return (T + V) / N
print("alpha* =", res.x, " E* =", res.fun, " quadrature:", E_quad(8 / (9 * np.pi)))
assert abs(res.x - 8 / (9 * np.pi)) < 1e-6 and abs(E_quad(8 / (9 * np.pi)) + 4 / (3 * np.pi)) < 1e-10
```

## Problem 2

(a) $\oint p\,dx=4\int_0^E\sqrt{2(E-x)}\,dx=\frac{8\sqrt2}{3}E^{3/2}=2\pi(n+\frac12)$.

(b) The relative error is 9.5 % for $n=0$, 0.76 % for $n=1$, 0.024 % for $n=10$ and $6\times10^{-5}$ for $n=20$. It falls as $n^{-2}$ (fitted exponent $-2.0$), as expected for the first neglected term of the WKB series. The kink of $|x|$ at the origin does not spoil the $n^{-2}$ law, because it is far from the turning points.

```python
a, ap = ss.ai_zeros(11)[:2]
exact = np.empty(21)
exact[0::2] = -ap[:11] / 2 ** (1 / 3)
exact[1::2] = -a[:10] / 2 ** (1 / 3)
n = np.arange(21)
wkb = (3 * np.pi * (n + 0.5) / (4 * np.sqrt(2))) ** (2 / 3)
rel = np.abs(wkb - exact) / exact
p = np.polyfit(np.log(n[4:] + 0.5), np.log(rel[4:]), 1)[0]
print("relative errors n = 0, 1, 10, 20:", rel[[0, 1, 10, 20]], " exponent:", p)
assert abs(p + 2) < 0.1 and rel[0] > 0.09
```

## Problem 3

(a) $\langle0|x^3|0\rangle=0$ by parity. $x^3|0\rangle=\frac{3}{2\sqrt2}|1\rangle+\frac{\sqrt6}{2\sqrt2}|3\rangle$, so
$E^{(2)}=-\frac{9/8}{1}-\frac{6/8}{3}=-\frac{11}8$.

(b) The quotient $(E_0-\frac12)/\lambda^2$ is $-1.37501$, $-1.37506$, $-1.37523$, converging to $-\frac{11}{8}$ with an $O(\lambda^2)$ correction. The true ground state is a resonance with a lifetime $\propto e^{2/(15\lambda^2)}$, astronomically long here. A finite oscillator basis cannot represent the tunnelling to $x\to-\infty$ and gives the (Borel-summed) perturbative energy.

```python
nb = 60
X3 = np.linalg.matrix_power(xmat(nb + 3), 3)[:nb, :nb]
H0 = np.diag(np.arange(nb) + 0.5)
q = np.array([(np.linalg.eigvalsh(H0 + l * X3)[0] - 0.5) / l**2 for l in (1e-3, 2e-3, 4e-3)])
print("quotients:", q)
assert np.all(np.abs(q + 11 / 8) < 1e-3) and np.all(np.diff(np.abs(q + 11 / 8)) > 0)
```

## Problem 4

(a) Integrating across the delta function gives $\psi'(0^+)-\psi'(0^-)=2\alpha\psi(0)$. Matching yields $t=1/(1+i\alpha/k)$, so $T=1/(1+\alpha^2/k^2)=1/(1+\alpha^2/2E)$. For the rectangular barrier, $T=\big[1+\frac{V^2\sinh^2(qw)}{4E(V-E)}\big]^{-1}$ with $V=\alpha/w$. The deviation is $O(w)$: it shrinks tenfold per decade of $w$.

(b) Inside, $u=\sin Kr$ (at $k\to0$); outside, $u\propto r-a_s$. Matching $u'/u$ at $r=a$ gives $a_s=a(1-\tan Ka/Ka)$. With $K=\sqrt2$, $\tan(1.414)=6.34$, so $a_s=-3.4789$. The phase shift gives the same value: $-3.47822$ at $k=10^{-2}$ and $-3.478892$ at $k=10^{-3}$ ($O(k^2)$ effective-range correction).

(c) $a_s<0$ with $|a_s|\gg a$: the well is attractive and just *short* of binding a state. A bound state appears when $Ka=\pi/2$, i.e. $V_0=\pi^2/8=1.234$. A large negative $a_s$ signals a virtual state near threshold, as in the singlet neutron–proton system ($a_s\approx-23.7$ fm).

```python
def T_rect(E, V, w):
    q = np.sqrt(2 * (V - E))
    return 1 / (1 + V**2 * np.sinh(q * w) ** 2 / (4 * E * (V - E)))
alpha = 1.0
dev = [max(abs(T_rect(E, alpha / w, w) - 1 / (1 + alpha**2 / (2 * E))) for E in (0.25, 1.0, 4.0)) for w in (1e-2, 1e-3, 1e-4)]
print("max deviation vs w:", dev)
assert np.allclose(np.array(dev[:-1]) / np.array(dev[1:]), 10, rtol=0.05)

V0, a0 = 1.0, 1.0
K = np.sqrt(2 * V0)
a_s = a0 * (1 - np.tan(K * a0) / (K * a0))
def delta0(k):
    Kk = np.sqrt(k * k + 2 * V0)
    return np.arctan(k * np.tan(Kk * a0) / Kk) - k * a0
est = [-np.tan(delta0(k)) / k for k in (1e-2, 1e-3)]
print("a_s =", a_s, " from phase shifts:", est, " binding threshold V0 =", np.pi**2 / 8)
assert abs(est[1] - a_s) < 1e-5 and abs(est[0] - a_s) > abs(est[1] - a_s)
```
