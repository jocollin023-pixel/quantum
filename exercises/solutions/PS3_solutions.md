# Problem Set 3: Solutions (instructors only)

```python
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp
```

## Problem 1

(a) In momentum space each component evolves as $e^{-ik^2t/2}$. The Gaussian remains Gaussian with complex width $\sigma_0^2+it/2$. This gives $\langle x\rangle=k_0t$ and $\sigma^2(t)=\sigma_0^2+t^2/4\sigma_0^2$.

(b) At $t=20$, $\sigma=10$ and $\langle x\rangle=40$. A box of $[-100,100]$ keeps the packet more than $6\sigma$ from the edges, so periodic wrap-around is negligible. The deviations are at round-off level up to $t=10$, and $10^{-6}$ at $t=20$ from the far tails.

```python
N, Lx = 2048, 200.0
x = (np.arange(N) - N // 2) * Lx / N
k = 2 * np.pi * np.fft.fftfreq(N, Lx / N)
s0, k0 = 1.0, 2.0
psi0 = (2 * np.pi * s0**2) ** -0.25 * np.exp(-x**2 / (4 * s0**2) + 1j * k0 * x)
devs = []
for t in (5, 10, 20):
    p = np.abs(np.fft.ifft(np.exp(-0.5j * k**2 * t) * np.fft.fft(psi0))) ** 2 * (Lx / N)
    m = np.sum(x * p); s = np.sqrt(np.sum((x - m) ** 2 * p))
    devs.append((abs(m - k0 * t), abs(s - s0 * np.sqrt(1 + (t / (2 * s0**2)) ** 2))))
print(devs)
assert max(max(d) for d in devs) < 1e-5
```

## Problem 2

(a) With $x(t)=x_0\cos t$ and $p(t)=-x_0\sin t$:
$\psi(x,t)=\pi^{-1/4}\exp\big[-\frac{(x-x(t))^2}{2}+ip(t)x-\frac i2\big(t+x(t)p(t)\big)\big]$. The $-it/2$ is the zero-point phase.

(b) The errors are $7.2\times10^{-4},1.8\times10^{-4},4.5\times10^{-5},1.1\times10^{-5}$, so the order is **2.00**.

(c) At $t=2\pi$ the error is $3.0\times10^{-4}$ for $\delta t=0.02$ and still falls by a factor of 4 per halving. Strang splitting is not exact for the oscillator even after a full period: the error terms of the BCH expansion ($\propto\delta t^2[T,[T,V]]$ and $\delta t^2[V,[V,T]]$) do not cancel over a period. A common student misconception is that "returning to the start" makes errors cancel.

```python
N, Lx = 512, 24.0
dx = Lx / N
x = (np.arange(N) - N // 2) * dx
k = 2 * np.pi * np.fft.fftfreq(N, dx)
x0 = 2.0
psi0 = np.pi ** -0.25 * np.exp(-(x - x0) ** 2 / 2)

def exact(t):
    xt, pt = x0 * np.cos(t), -x0 * np.sin(t)
    return np.pi ** -0.25 * np.exp(-(x - xt) ** 2 / 2 + 1j * pt * x - 0.5j * (t + xt * pt))

def strang(T, dt):
    n = int(round(T / dt)); dt = T / n
    Vh, K = np.exp(-0.25j * dt * x**2), np.exp(-0.5j * dt * k**2)
    psi = psi0.astype(complex)
    for _ in range(n):
        psi = Vh * np.fft.ifft(K * np.fft.fft(Vh * psi))
    return psi

T = 0.74 * np.pi
errs = np.array([np.sqrt(np.sum(np.abs(strang(T, dt) - exact(T)) ** 2) * dx) for dt in (0.04, 0.02, 0.01, 0.005)])
orders = np.log2(errs[:-1] / errs[1:])
err_2pi = [np.sqrt(np.sum(np.abs(strang(2 * np.pi, dt) - exact(2 * np.pi)) ** 2) * dx) for dt in (0.02, 0.01)]
print("errors:", errs, " orders:", orders, " errors at t = 2 pi:", err_2pi)
assert np.allclose(orders, 2, atol=0.05) and 3.8 < err_2pi[0] / err_2pi[1] < 4.2
```

## Problem 3

(a) $U=(1+iA)^{-1}(1-iA)$ with $A=H\delta t/2$ Hermitian, so $U^\dagger=(1+iA)(1-iA)^{-1}$. All factors are functions of $A$ and commute, so $U^\dagger U=(1+iA)(1+iA)^{-1}(1-iA)^{-1}(1-iA)=\mathbb 1$. For an eigenvalue $E$, $U$ multiplies by $\frac{1-iE\delta t/2}{1+iE\delta t/2}=e^{-2i\arctan(E\delta t/2)}$, whose phase differs from $E\delta t$ by $E^3\delta t^3/12+O(\delta t^5)$ per step. That gives a global error $O(\delta t^2)$.

(b) The norm drift is about $10^{-15}$, and the error against the exact grid propagator falls by a factor of 4 per halving of $\delta t$.

```python
Nf, X = 600, 10.0
xf = np.linspace(-X, X, Nf); h = xf[1] - xf[0]
H = sp.diags([np.full(Nf - 1, -0.5 / h**2), 1 / h**2 + 0.5 * xf**2, np.full(Nf - 1, -0.5 / h**2)], [-1, 0, 1], format="csc")
p0 = np.exp(-(xf - x0) ** 2 / 2).astype(complex); p0 /= np.linalg.norm(p0)
Tc = 2.0
ref = spla.expm_multiply(-1j * H * Tc, p0)
res = []
for dt in (0.02, 0.01, 0.005):
    lu = spla.splu((sp.identity(Nf) + 0.5j * dt * H).tocsc())
    B = (sp.identity(Nf) - 0.5j * dt * H).tocsc()
    p = p0.copy()
    for _ in range(int(round(Tc / dt))):
        p = lu.solve(B @ p)
    res.append((np.linalg.norm(p - ref), abs(np.linalg.norm(p) - 1)))
orders = [np.log2(res[i][0] / res[i + 1][0]) for i in range(2)]
print(res, orders)
assert max(r[1] for r in res) < 1e-13 and np.allclose(orders, 2, atol=0.05)
```

## Problem 4

(a) $P=\exp(-2\pi\,\Delta^2/4\hbar|\dot\epsilon|)$ with the diabatic energy difference $\epsilon(t)=vt$, which here gives $e^{-\pi\Delta^2/2v}$.

(b) and (c) In the diabatic basis, a coupling $\Delta$ that is still present at $|t|=T$ mixes the diabatic states with amplitude $\sim\Delta/vT$. The finite window therefore leaves *coherent oscillations* in $|\langle\uparrow|\psi\rangle|^2$. Their amplitude is of order $10^{-3}$ for $T=100$, and because the starting state is also not an eigenstate of $H(-T)$, the deviation is not monotonic in $T$ (measured: $-1.9\times10^{-3}$ at $T=100$, $-2.0\times10^{-3}$ at $200$, $+2.0\times10^{-3}$ at $400$). Starting and projecting in the **adiabatic** basis removes these oscillations to leading order. The remaining error falls from about $10^{-5}$ ($T=25$) to $10^{-6}$–$10^{-8}$ ($T=100$). Moral: the asymptotic formula refers to adiabatic states, and how the boundary is treated decides the accuracy.

```python
def Hlz(v, D, t):
    return np.array([[v * t / 2, D / 2], [D / 2, -v * t / 2]])

def lz(v, D, T, adiabatic=True):
    y0 = np.linalg.eigh(Hlz(v, D, -T))[1][:, 1].astype(complex) if adiabatic else np.array([1, 0], complex)
    s = solve_ivp(lambda t, y: -1j * Hlz(v, D, t) @ y, (-T, T), y0, rtol=1e-10, atol=1e-12, method="DOP853")
    final = np.linalg.eigh(Hlz(v, D, T))[1][:, 0] if adiabatic else np.array([1, 0])
    return abs(final.conj() @ s.y[:, -1]) ** 2

rows = []
for D in (0.5, 1.0, 1.5):
    ex = np.exp(-np.pi * D**2 / 2)
    rows.append((D, ex, lz(1.0, D, 100, adiabatic=False) - ex, lz(1.0, D, 25) - ex, lz(1.0, D, 100) - ex))
    print(f"Delta = {D}: P_LZ = {ex:.6f};  diabatic deviation (T=100) {rows[-1][2]:+.1e};  adiabatic deviation T=25 {rows[-1][3]:+.1e}, T=100 {rows[-1][4]:+.1e}")
assert all(abs(r[2]) < 5e-3 and abs(r[4]) < 2e-6 and abs(r[4]) < abs(r[2]) / 100 for r in rows)
```
