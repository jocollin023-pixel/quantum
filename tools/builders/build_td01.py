"""Builder for TD-01: Free Gaussian Wave Packet."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("TD-01", "Free Gaussian Wave Packet", module=2, week=5)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Free evolution of a Gaussian wave packet: motion, spreading, chirp and the uncertainty relation"),
    ("Analytical methods", "Exact solution (complex-width Gaussian plus a Galilean boost); Fourier transform conventions; moments and the Robertson–Schrödinger invariant"),
    ("Numerical methods", "FFT (spectral) propagation, exact in a periodic box · finite differences in space and their dispersion error · explicit Euler (unstable) and RK4 (conditionally stable) time stepping with amplification-factor analysis"),
    ("Prerequisites", "QM-00 (FFT, stability ideas), QM-01 (FD Laplacian)"),
    ("Packages", "`numpy` (incl. `numpy.fft`), `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, runs in well under a minute"),
], ["Analytical solution", "FFT propagation", "Finite differences: dispersion error", "Euler and RK4: stability analysis"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** the time evolution of a free Gaussian wave packet, including spreading $\sigma(t)=\sigma_0\sqrt{1+(\hbar t/2m\sigma_0^2)^2}$ and the position-dependent phase (chirp).
2. **Implement** FFT propagation with correct discrete-Fourier-transform conventions, and explain why it is *exact* for free motion in a periodic box.
3. **Identify** periodic wrap-around artefacts, and verify them quantitatively with an image sum.
4. **Analyse** time-stepping schemes through their amplification factors. Show that explicit Euler is unstable for every time step and that RK4 is stable only below a critical step.
5. **Separate** spatial (dispersion) errors from temporal errors, and predict the wrong group velocity of a finite-difference scheme.
""")

md(r"""
## 2. Physical background

A free particle that is localized in space must contain a spread of momenta. Each momentum component moves with its own
velocity $\hbar k/m$, so the packet **spreads**, while its centre moves classically. The Gaussian packet is the most
important example. It has the minimum uncertainty product at $t=0$, its evolution is known exactly, and it is the standard
initial state for every time-dependent simulation in Module 2.

Spreading is a real and measurable effect. It limits the resolution of electron and atom interferometers, and it is
the basis of time-of-flight imaging of cold-atom clouds: after release, the spatial distribution reflects the
initial momentum distribution.

**Questions investigated**

1. How fast does a packet spread, and why do the fast components run ahead (chirp)?
2. Which numerical propagator is exact for free motion, and how do discretization and time stepping corrupt the result?
3. What happens when a packet reaches the edge of a periodic computational box?
""")

md(r"""
## 3. Mathematical formulation

$$
i\hbar\,\partial_t\psi(x,t) = -\frac{\hbar^2}{2m}\partial_x^2\psi(x,t),\qquad
\psi(x,0) = (2\pi\sigma_0^2)^{-1/4}\exp\!\Big[-\frac{(x-x_0)^2}{4\sigma_0^2} + ik_0x\Big].
$$

Here $\sigma_0$ is the initial width (standard deviation of $|\psi|^2$), $x_0$ the initial position and $\hbar k_0$ the mean momentum.

### 3.1 Fourier conventions

We use $\tilde\psi(k) = \frac{1}{\sqrt{2\pi}}\int\psi(x)e^{-ikx}dx$, so that $\int|\tilde\psi|^2dk = \int|\psi|^2dx$ (Parseval). On a grid
$x_j = x_\text{min} + j\Delta x$ ($j=0,\dots,N-1$, box length $L=N\Delta x$) the discrete version is

$$
\tilde\psi(k_n) \approx \frac{\Delta x}{\sqrt{2\pi}}\,e^{-ik_nx_\text{min}}\,\texttt{fft}(\psi)_n,\qquad k_n = 2\pi\,\texttt{fftfreq}(N,\Delta x)_n ,
$$

and the grid resolves wavenumbers up to the **Nyquist** limit $|k|<\pi/\Delta x$.

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$, $m$ | Planck constant, mass | 1 |
| $\sigma_0$ | initial width | 1 |
| $k_0$ | mean wavenumber | 2 (velocity $v=\hbar k_0/m=2$) |
| $x_0$ | initial position | $-30$ |
| $L$, $N$ | box length, grid points | 300, 4096 ($\Delta x\approx0.073$, $k_\text{max}\approx43$) |
| $\tau$ | dimensionless time $\hbar t/2m\sigma_0^2$ | |
""")

code(STANDARD_IMPORTS + r'''
HBAR = MASS = 1.0
SIGMA0, K0, X0 = 1.0, 2.0, -30.0
L_BOX, N_GRID = 300.0, 4096
DX = L_BOX / N_GRID
x = -L_BOX / 2 + DX * np.arange(N_GRID)
k = 2 * np.pi * np.fft.fftfreq(N_GRID, DX)
print(f"numpy {np.__version__} | scipy {scipy.__version__}")
print(f"dx = {DX:.4f}, Nyquist wavenumber pi/dx = {np.pi / DX:.1f}, packet needs |k| < k0 + 10/(2 sigma0) = {K0 + 5 / SIGMA0:.1f}")
''')

md(r"""
### 3.2 SI scales

The spreading time is $t_\text{s} = 2m\sigma_0^2/\hbar$, the time after which the width has grown by $\sqrt2$.
""")

code(r'''
for name, m_si, s_si in [("electron, sigma0 = 1 nm", constants.m_e, 1e-9),
                         ("87Rb atom, sigma0 = 1 um", 86.909180 * constants.atomic_mass, 1e-6),
                         ("dust grain 1 ug, sigma0 = 1 um", 1e-9, 1e-6)]:
    ts = 2 * m_si * s_si**2 / constants.hbar
    print(f"{name:<32} spreading time 2 m sigma0^2 / hbar = {ts:.2e} s")
''')

md(r"""
An electron localized to 1 nm doubles its width within femtoseconds, and a cold atom within milliseconds (comparable to
time-of-flight imaging). A microgram grain would need far longer than the age of the universe: macroscopic objects do not visibly spread.

## 4. Analytical derivation

### 4.1 Packet at rest

In momentum space the free evolution is trivial, $\tilde\psi(k,t) = \tilde\psi(k,0)e^{-i\hbar k^2t/2m}$. For $k_0 = 0$, $x_0=0$ the inverse
transform is again a Gaussian integral:

$$
\psi_0(x,t) = \frac{(2\pi\sigma_0^2)^{-1/4}}{\sqrt{1+i\tau}}\exp\!\Big[-\frac{x^2}{4\sigma_0^2(1+i\tau)}\Big],\qquad \tau = \frac{\hbar t}{2m\sigma_0^2}.
$$

The **complex width** $\sigma_0^2(1+i\tau)$ contains everything:
$|\psi_0|^2$ is a Gaussian with $\sigma(t)^2 = \sigma_0^2(1+\tau^2)$, and the phase is quadratic in $x$.

### 4.2 Moving packet: Galilean boost

The Galilean transformation $\psi(x,t)\to\psi_0(x-vt,t)\,e^{i(mvx - mv^2t/2)/\hbar}$ maps solutions to solutions. With $v=\hbar k_0/m$ and a shift by $x_0$:

$$
\psi(x,t) = \psi_0(x-x_0-vt,\,t)\;e^{ik_0x - i\hbar k_0^2t/2m}.
$$

### 4.3 Moments, chirp and uncertainty

$$
\langle x\rangle = x_0 + \frac{\hbar k_0}{m}t,\quad \sigma_x(t) = \sigma_0\sqrt{1+\tau^2},\quad \langle p\rangle = \hbar k_0,\quad \sigma_p = \frac{\hbar}{2\sigma_0}\ \ (\text{constant}).
$$

The phase gradient gives the **local wavenumber**

$$
k_\text{loc}(x,t) = \partial_x\arg\psi = k_0 + \frac{\tau}{1+\tau^2}\,\frac{x-\langle x\rangle}{2\sigma_0^2},
$$

so faster components sit at the front (*positive chirp*). Position and momentum become correlated, with
$\mathrm{Cov}(x,p) = \frac12\langle\hat x\hat p+\hat p\hat x\rangle-\langle x\rangle\langle p\rangle = \frac{\hbar}{2}\tau$. The product $\sigma_x\sigma_p = \frac{\hbar}{2}\sqrt{1+\tau^2}$
grows, but the **Robertson–Schrödinger invariant** stays minimal:

$$
\sigma_x^2\sigma_p^2 - \mathrm{Cov}(x,p)^2 = \frac{\hbar^2}{4}\qquad\text{for all } t.
$$

The packet stays a minimum-uncertainty state in the generalized sense. It is only "rotated" in phase space (Level-3 challenge).
""")

code(r'''
xs, ts_, x0s, k0s = smp.symbols("x t x_0 k_0", real=True)
s0, hb, ms = smp.symbols("sigma_0 hbar m", positive=True)
tau_s = hb * ts_ / (2 * ms * s0**2)
psi0_s = (2 * smp.pi * s0**2)**smp.Rational(-1, 4) / smp.sqrt(1 + smp.I * tau_s) * smp.exp(-xs**2 / (4 * s0**2 * (1 + smp.I * tau_s)))
v_s = hb * k0s / ms
psi_s = psi0_s.subs(xs, xs - x0s - v_s * ts_) * smp.exp(smp.I * k0s * xs - smp.I * hb * k0s**2 * ts_ / (2 * ms))
residual = smp.simplify((smp.I * hb * smp.diff(psi_s, ts_) + hb**2 / (2 * ms) * smp.diff(psi_s, xs, 2)) / psi_s)
print("Schroedinger residual of the boosted Gaussian:", residual)
print("initial condition:", smp.simplify(psi_s.subs(ts_, 0) / ((2 * smp.pi * s0**2)**smp.Rational(-1, 4)
                                                           * smp.exp(-(xs - x0s)**2 / (4 * s0**2) + smp.I * k0s * xs))))
assert residual == 0
''')

code(r'''
def psi_exact(x, t, x0=X0, k0=K0, s0=SIGMA0):
    tau = HBAR * t / (2 * MASS * s0**2)
    v = HBAR * k0 / MASS
    env = (2 * np.pi * s0**2)**-0.25 / np.sqrt(1 + 1j * tau) * np.exp(-(x - x0 - v * t)**2 / (4 * s0**2 * (1 + 1j * tau)))
    return env * np.exp(1j * k0 * x - 1j * HBAR * k0**2 * t / (2 * MASS))


def sigma_exact(t, s0=SIGMA0):
    return s0 * np.sqrt(1 + (HBAR * t / (2 * MASS * s0**2))**2)


psi0 = psi_exact(x, 0.0)
print(f"initial norm on the grid: {np.sum(np.abs(psi0)**2) * DX:.15f}")
''')

md(r"""
## 5. Numerical methods

### 5.1 FFT propagation

**Idea.** Plane waves $e^{ik_nx}$ with $k_n = 2\pi n/L$ are exact eigenfunctions of $-\partial_x^2$ in a periodic box. A grid function is a finite
sum of them (the DFT), so

$$
\psi(t) = \texttt{ifft}\big[e^{-i\hbar k_n^2t/2m}\,\texttt{fft}[\psi(0)]\big]
$$

is the **exact** solution of the free Schrödinger equation in the periodic box, for the band-limited interpolant of the grid data.
No time stepping is needed, and any $t$ is reached in one step at cost $O(N\log N)$. The only approximations are the periodic box and the
Nyquist cut-off.

**Algorithm.** (1) $\texttt{fft}$, (2) multiply by the phase $e^{-i\hbar k^2t/2m}$, (3) $\texttt{ifft}$. Unitarity holds to round-off because
$|e^{-i\phi}|=1$ and the FFT pair is unitary up to the factor $N$.
""")

code(r'''
def propagate_fft(psi, t, dispersion=lambda kk: HBAR * kk**2 / (2 * MASS)):
    return np.fft.ifft(np.exp(-1j * dispersion(k) * t) * np.fft.fft(psi))


def moments(psi):
    rho = np.abs(psi)**2
    norm = np.sum(rho) * DX
    xm = np.sum(x * rho) * DX / norm
    sx = np.sqrt(np.sum((x - xm)**2 * rho) * DX / norm)
    phik = np.fft.fft(psi)
    w = np.abs(phik)**2 / np.sum(np.abs(phik)**2)
    pm = HBAR * np.sum(k * w)
    sp_ = HBAR * np.sqrt(np.sum((k - pm / HBAR)**2 * w))
    dpsi = np.fft.ifft(1j * k * phik)                          # spectral derivative
    xp_sym = np.real(np.sum(np.conj(psi) * (x - xm) * (-1j * HBAR) * dpsi) * DX / norm)   # Re<(x-<x>) p>
    cov = xp_sym                                               # symmetrized covariance, since <x - <x>> = 0
    return norm, xm, sx, pm, sp_, cov


times = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
print(f"{'t':>5} {'max|psi_FFT - exact|':>21} {'norm - 1':>10} {'<x>':>9} {'sigma_x':>9} {'exact':>9} {'<p>':>8} "
      f"{'sigma_p':>8} {'sx^2 sp^2 - cov^2':>18}")
fft_err, norm_dev, mom_dev, rs_dev = 0.0, 0.0, 0.0, 0.0
for t in times:
    p = propagate_fft(psi0, t)
    n_, xm, sx, pm, sp_, cov = moments(p)
    err = np.max(np.abs(p - psi_exact(x, t)))
    rs = sx**2 * sp_**2 - cov**2
    fft_err, norm_dev = max(fft_err, err), max(norm_dev, abs(n_ - 1))
    mom_dev = max(mom_dev, abs(xm - (X0 + HBAR * K0 / MASS * t)), abs(sx - sigma_exact(t)), abs(pm - HBAR * K0),
                  abs(sp_ - HBAR / (2 * SIGMA0)), abs(cov - HBAR / 2 * HBAR * t / (2 * MASS * SIGMA0**2)))
    rs_dev = max(rs_dev, abs(rs - HBAR**2 / 4))
    print(f"{t:>5.1f} {err:>21.2e} {n_ - 1:>10.1e} {xm:>9.4f} {sx:>9.5f} {sigma_exact(t):>9.5f} {pm:>8.5f} {sp_:>8.5f} {rs:>18.12f}")
assert fft_err < 1e-11 and norm_dev < 1e-12 and mom_dev < 1e-9 and rs_dev < 1e-10
''')

md(r"""
The FFT solution agrees with the analytical one to about $10^{-13}$, and the norm is conserved to round-off. All moments, including the
covariance $\hbar\tau/2$ and the invariant $\sigma_x^2\sigma_p^2-\mathrm{Cov}^2=\hbar^2/4$, match the formulas of §4.3.

### 5.2 Periodic wrap-around

On a ring of length $L$, the free propagator is the periodized free propagator. The exact solution in the periodic box is
therefore the **image sum** $\psi_L(x,t) = \sum_{n}\psi(x+nL,t)$. Once the packet becomes wider than the box, it interferes with its own
images. This is a box artefact, not physics of the infinite line.
""")

code(r'''
L_small, N_small = 100.0, 1024
dx_s = L_small / N_small
x_s = -L_small / 2 + dx_s * np.arange(N_small)
k_s = 2 * np.pi * np.fft.fftfreq(N_small, dx_s)
p0_s = psi_exact(x_s, 0.0, x0=0.0)
t_wrap = 60.0
p_fft_s = np.fft.ifft(np.exp(-1j * HBAR * k_s**2 / (2 * MASS) * t_wrap) * np.fft.fft(p0_s))
images = sum(psi_exact(x_s + n * L_small, t_wrap, x0=0.0) for n in range(-40, 41))
wrap_vs_images = np.max(np.abs(p_fft_s - images))
wrap_vs_line = np.max(np.abs(p_fft_s - psi_exact(x_s, t_wrap, x0=0.0)))
print(f"t = {t_wrap}: sigma(t) = {sigma_exact(t_wrap):.1f}, box length {L_small}")
print(f"max |FFT - image sum|      = {wrap_vs_images:.1e}   (exact in the periodic box)")
print(f"max |FFT - infinite line|  = {wrap_vs_line:.1e}   (wrap-around artefact)")

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(x_s, np.abs(psi_exact(x_s, t_wrap, x0=0.0))**2, "k--", lw=1.5, label="infinite line (exact)")
ax.plot(x_s, np.abs(p_fft_s)**2, lw=2, label="FFT in periodic box")
ax.plot(x_s[::16], np.abs(images[::16])**2, "o", ms=3, label="image sum")
ax.set_xlabel("$x$")
ax.set_ylabel(r"$|\psi|^2$")
ax.set_title(f"Wrap-around at t = {t_wrap:.0f}: the packet interferes with its periodic images")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
assert wrap_vs_images < 1e-12 and wrap_vs_line > 1e-2
''')

md(r"""
**Practical rule.** Choose $L$ so that $\max_t\big(|x_0+vt| + 6\sigma(t)\big) < L/2$ (here $20 + 6\cdot12.5 = 95 < 150$ at $t=25$). Choose $\Delta x$ so that $|k_0| + 6\sigma_k < \pi/\Delta x$ with $\sigma_k = 1/(2\sigma_0)$.

### 5.3 Finite differences in space: the dispersion error

Replacing $\partial_x^2$ by the periodic second difference changes the dispersion relation. Plane waves are still eigenvectors
(the matrix is circulant), but with the energy

$$
\varepsilon_\text{FD}(k) = \frac{\hbar^2}{m\Delta x^2}\big(1-\cos k\Delta x\big) = \frac{\hbar^2k^2}{2m}\Big[1 - \frac{(k\Delta x)^2}{12}+\dots\Big].
$$

The group velocity becomes $v_\text{FD}(k) = \frac{\hbar}{m\Delta x}\sin k\Delta x$, which is *too slow*. The semi-discrete problem (FD in space, exact in time)
can be solved exactly by FFT with $\varepsilon_\text{FD}$ in place of $\hbar k^2/2m$. Since $d\langle x\rangle/dt = \langle v_\text{FD}(k)\rangle$ exactly, the centre lags
behind the exact one by a predictable amount.
""")

code(r'''
eps_fd = HBAR**2 / (MASS * DX**2) * (1 - np.cos(k * DX))
t_fd = 25.0
p_fd = propagate_fft(psi0, t_fd, dispersion=lambda kk: HBAR / (MASS * DX**2) * (1 - np.cos(kk * DX)))
_, xm_fd, sx_fd, *_ = moments(p_fd)
w0 = np.abs(np.fft.fft(psi0))**2
v_fd_avg = np.sum(w0 * HBAR / (MASS * DX) * np.sin(k * DX)) / np.sum(w0)
x_pred = X0 + v_fd_avg * t_fd
lag_dev = abs(xm_fd - x_pred)
print(f"FD (dx = {DX:.4f}), exact in time, t = {t_fd}: <x> = {xm_fd:.10f}")
print(f"prediction x0 + <v_FD> t                      = {x_pred:.10f}   (exact continuum: {X0 + HBAR * K0 / MASS * t_fd:.4f})")
print(f"lag relative to the exact packet: {X0 + HBAR * K0 / MASS * t_fd - xm_fd:.4f} = {100 * (1 - v_fd_avg / (HBAR * K0 / MASS)):.2f} % of the distance")
assert lag_dev < 1e-9
''')

md(r"""
The FD packet lags by about 0.4 % of the distance travelled, exactly as predicted. The relative velocity error $\approx(k_0\Delta x)^2/6$, slightly
increased by the momentum spread, is small here, but it accumulates linearly in time. This is a **phase error**, the typical failure mode of low-order spatial schemes in wave
propagation. A spectral (FFT) treatment of the kinetic energy removes it.

### 5.4 Time stepping: amplification factors

Write the semi-discrete equation as $\dot{\boldsymbol\psi} = -\frac{i}{\hbar}\mathsf H\boldsymbol\psi$. For an eigenmode with energy $\varepsilon$, one step of a
scheme multiplies the amplitude by an **amplification factor** $g(z)$ with $z = -i\varepsilon\Delta t/\hbar$ (purely imaginary):

| Scheme | $g(z)$ | $\lvert g\rvert$ for $z=-i\theta$ | Stability |
|---|---|---|---|
| exact | $e^{z}$ | 1 | — |
| explicit Euler | $1+z$ | $\sqrt{1+\theta^2}>1$ | **unstable for every $\Delta t$** |
| RK4 | $1+z+\frac{z^2}{2}+\frac{z^3}{6}+\frac{z^4}{24}$ | $\le1$ iff $\theta\le2\sqrt2$ | conditionally stable |
| Crank–Nicolson (TD-03) | $\frac{1+z/2}{1-z/2}$ | 1 | unitary, unconditionally stable |

The largest FD energy is $\varepsilon_\text{max} = 2\hbar^2/m\Delta x^2$, so RK4 requires $\Delta t\le\sqrt2\,m\Delta x^2/\hbar$. This is a severe $\Delta t\propto\Delta x^2$ restriction.
Because the semi-discrete problem is diagonal in Fourier space, the norm after $n$ steps can be **predicted exactly**:
$\|\psi_n\|^2 = \sum_k|\tilde\psi_k(0)|^2|g(z_k)|^{2n}$.
""")

code(r'''
def H_fd(p):
    return -HBAR**2 / (2 * MASS) * (np.roll(p, -1) - 2 * p + np.roll(p, 1)) / DX**2


def euler_step(p, dt):
    return p - 1j * dt / HBAR * H_fd(p)


def rk4_step(p, dt):
    f = lambda q: -1j / HBAR * H_fd(q)
    a = f(p); b = f(p + dt / 2 * a); c = f(p + dt / 2 * b); d = f(p + dt * c)
    return p + dt / 6 * (a + 2 * b + 2 * c + d)


def predicted_norm(g, n):
    return np.sum(w0 * np.abs(g)**(2 * n)) / np.sum(w0)


dt_e = 0.002
z_e = -1j * eps_fd * dt_e / HBAR
p = psi0.copy()
norm_e, pred_e = [], []
for n in range(1, 301):
    p = euler_step(p, dt_e)
    norm_e.append(np.sum(np.abs(p)**2) * DX)
    pred_e.append(predicted_norm(1 + z_e, n))
norm_e, pred_e = np.array(norm_e), np.array(pred_e)
euler_pred_dev = np.max(np.abs(norm_e[:100] / pred_e[:100] - 1))

dt_crit = np.sqrt(2) * MASS * DX**2 / HBAR
rk = {}
for fac in [0.95, 1.02]:
    dt_r = fac * dt_crit
    n_r = int(round(5.0 / dt_r))
    z_r = -1j * eps_fd * dt_r / HBAR
    g_r = 1 + z_r + z_r**2 / 2 + z_r**3 / 6 + z_r**4 / 24
    p = psi0.copy()
    hist = []
    for n in range(n_r):
        p = rk4_step(p, dt_r)
        hist.append(np.sum(np.abs(p)**2) * DX)
    rk[fac] = (np.array(hist), predicted_norm(g_r, n_r), dt_r)
    print(f"RK4, dt = {fac:.2f} dt_crit ({dt_r:.5f}), {n_r} steps to t = 5: norm = {hist[-1]:.10e}, predicted {rk[fac][1]:.10e}")
print(f"explicit Euler, dt = {dt_e}: norm after 100 steps {norm_e[99]:.6f} (predicted {pred_e[99]:.6f}); after 300 steps {norm_e[-1]:.2e}")
print(f"max relative deviation from the amplification-factor prediction (first 100 Euler steps): {euler_pred_dev:.1e}")
assert euler_pred_dev < 1e-10 and np.all(np.diff(norm_e) > 0)
assert abs(rk[0.95][0][-1] - rk[0.95][1]) < 1e-9 and rk[0.95][0][-1] <= 1 and rk[1.02][0][-1] > 1e3
''')

md(r"""
Explicit Euler increases the norm at every step, exactly as $\sum|\tilde\psi_k|^2|1+z_k|^{2n}$ predicts. After about 150 steps the norm
explodes. The highest-$k$ modes are present in the initial state only at round-off level, but they have the largest $|g|$ and take over.
The prediction contains this too, but only approximately (curves in §7.3), because round-off-level amplitudes are not reproduced exactly. RK4 just below $\Delta t_\text{crit}$ is stable and loses only a little norm (it is slightly
dissipative). Just above $\Delta t_\text{crit}$ the highest modes, again seeded by round-off, explode.

**Time-step convergence of RK4.** At a fixed final time, we compare with the *semi-discrete* exact solution (FFT with $\varepsilon_\text{FD}$). This
removes the spatial error and isolates the temporal one.
""")

code(r'''
t_end = 2.0
ref_semi = propagate_fft(psi0, t_end, dispersion=lambda kk: HBAR / (MASS * DX**2) * (1 - np.cos(kk * DX)))
dts = t_end / np.array([400, 800, 1600, 3200])
err_rk = []
for dt_r in dts:
    p = psi0.copy()
    for _ in range(int(round(t_end / dt_r))):
        p = rk4_step(p, dt_r)
    err_rk.append(np.max(np.abs(p - ref_semi)))
err_rk = np.array(err_rk)
p_rk = np.log2(err_rk[:-1] / err_rk[1:])
print("dt:", np.round(dts, 6), "(dt_crit =", round(dt_crit, 6), ")")
print("RK4 error vs semi-discrete exact solution:", np.array2string(err_rk, precision=2))
print("observed temporal order:", np.round(p_rk, 3))
assert np.allclose(p_rk[:2], 4, atol=0.15)
''')

md(r"""
RK4 is fourth order in time. It needs about $1/\Delta t_\text{crit}\approx130$ steps per unit time for this grid, whereas FFT propagation reaches any time in one step.
For free motion, and for the kinetic part of split-operator methods (TD-03), the FFT is the method of choice.

## 6. Comparison of numerical methods
""")

code(r'''
def timed(fn):
    t0 = time.perf_counter(); out = fn(); return time.perf_counter() - t0, out


t_cmp = 2.0
exact_cmp = psi_exact(x, t_cmp)
rows = []
t_, out = timed(lambda: propagate_fft(psi0, t_cmp))
rows.append(("FFT (spectral), 1 step", np.max(np.abs(out - exact_cmp)), t_))
t_, out = timed(lambda: propagate_fft(psi0, t_cmp, dispersion=lambda kk: HBAR / (MASS * DX**2) * (1 - np.cos(kk * DX))))
rows.append(("FD in space, exact in time", np.max(np.abs(out - exact_cmp)), t_))


def run_rk4(nsteps):
    p = psi0.copy()
    for _ in range(nsteps):
        p = rk4_step(p, t_cmp / nsteps)
    return p


t_, out = timed(lambda: run_rk4(400))
rows.append(("FD + RK4, 400 steps", np.max(np.abs(out - exact_cmp)), t_))


def run_euler(nsteps):
    p = psi0.copy()
    for _ in range(nsteps):
        p = euler_step(p, t_cmp / nsteps)
    return p


t_, out = timed(lambda: run_euler(4000))
rows.append(("FD + explicit Euler, 4000 steps", np.max(np.abs(out - exact_cmp)), t_))
print(f"{'method (t = 2)':<34} {'max |psi - exact|':>18} {'time [s]':>9}")
for r in rows:
    print(f"{r[0]:<34} {r[1]:>18.2e} {r[2]:>9.4f}")
assert rows[0][1] < 1e-12 and rows[3][1] > rows[2][1]
''')

md(r"""
| Criterion | FFT propagation | FD + RK4 | FD + explicit Euler |
|---|---|---|---|
| Accuracy (free particle) | exact up to round-off | $O(\Delta x^2)$ phase error + $O(\Delta t^4)$ | $O(\Delta t)$ and norm growth |
| Stability | unconditional (unitary) | $\Delta t\le\sqrt2m\Delta x^2/\hbar$ | none |
| Norm | conserved exactly | slowly decreasing | growing |
| Cost to time $t$ | one $O(N\log N)$ step | $\sim t/\Delta t_\text{crit}$ steps of $O(N)$ | many steps, all useless |
| Generalizes to $V(x)\neq0$ | via split operator (TD-03) | directly | — |

The FD + RK4 error at $t=2$ is dominated by the spatial phase error, not by the time stepping.

## 7. Visualization

### 7.1 Spreading and chirp
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
for j, t in enumerate([0, 5, 10, 15, 20, 25]):
    p = propagate_fft(psi0, t)
    axs[0].fill_between(x, 0.4 * j, 0.4 * j + np.abs(p)**2, alpha=0.6, color=plt.cm.viridis(j / 6))
    axs[0].text(-75, 0.4 * j + 0.05, f"t = {t}", fontsize=8)
axs[0].set_xlim(-80, 80)
axs[0].set_xlabel("$x$")
axs[0].set_ylabel(r"$|\psi(x,t)|^2$ (offset)")
axs[0].set_title("Moving and spreading packet")

t_c = 20.0
p = propagate_fft(psi0, t_c)
_, xm_c, sx_c, *_ = moments(p)
win = np.abs(x - xm_c) < 2.5 * sx_c
phase = np.unwrap(np.angle(p[win]))
k_loc_num = np.gradient(phase, DX)
tau_c = HBAR * t_c / (2 * MASS * SIGMA0**2)
k_loc_th = K0 + tau_c / (1 + tau_c**2) * (x[win] - xm_c) / (2 * SIGMA0**2)
axs[1].plot(x[win], np.real(p[win]) / np.max(np.abs(p)), lw=0.8, color="C0", label=r"Re $\psi$ (normalized)")
ax2 = axs[1].twinx()
ax2.plot(x[win], k_loc_num, "C3", lw=2, label="local wavenumber (numerical)")
ax2.plot(x[win][::40], k_loc_th[::40], "ko", ms=3, label="theory")
ax2.set_ylabel(r"$k_\mathrm{loc}$", color="C3")
axs[1].set_xlabel("$x$")
axs[1].set_title(f"Chirp at t = {t_c:.0f}: fast components in front")
h1, l1 = axs[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
axs[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
plt.tight_layout()
plt.show()
chirp_dev = np.max(np.abs(k_loc_num[5:-5] - k_loc_th[5:-5]))
print(f"max |k_loc numerical - theory| inside 2.5 sigma: {chirp_dev:.1e}")
assert chirp_dev < 1e-3
''')

md(r"""
### 7.2 Width, momentum distribution and uncertainty
""")

code(r'''
t_line = np.linspace(0, 25, 51)
sx_num, sxsp, rs_inv = [], [], []
for t in t_line:
    _, _, sx, _, sp_, cov = moments(propagate_fft(psi0, t))
    sx_num.append(sx); sxsp.append(sx * sp_); rs_inv.append(sx**2 * sp_**2 - cov**2)
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
axs[0].plot(t_line, sx_num, "o", ms=3, label="numerical")
axs[0].plot(t_line, sigma_exact(t_line), "k-", lw=1, label=r"$\sigma_0\sqrt{1+\tau^2}$")
axs[0].plot(t_line, HBAR * t_line / (2 * MASS * SIGMA0), "k:", lw=1, label=r"asymptote $\hbar t/2m\sigma_0$")
axs[0].set_xlabel("$t$"); axs[0].set_ylabel(r"$\sigma_x$"); axs[0].legend(fontsize=8); axs[0].set_title("Width")
for t, ls in [(0, "-"), (10, "--"), (25, ":")]:
    phik = np.fft.fftshift(np.fft.fft(propagate_fft(psi0, t)))
    dens = np.abs(phik)**2 * DX**2 / (2 * np.pi)
    axs[1].plot(np.fft.fftshift(k), dens, ls, lw=2, label=f"t = {t}")
axs[1].set_xlim(-1, 5); axs[1].set_xlabel("$k$"); axs[1].set_ylabel(r"$|\tilde\psi(k)|^2$")
axs[1].set_title("Momentum distribution (time independent)"); axs[1].legend(fontsize=8)
axs[2].plot(t_line, sxsp, label=r"$\sigma_x\sigma_p$")
axs[2].plot(t_line, rs_inv, label=r"$\sigma_x^2\sigma_p^2-\mathrm{Cov}^2$")
axs[2].axhline(HBAR / 2, color="k", ls=":", lw=0.8); axs[2].axhline(HBAR**2 / 4, color="k", ls=":", lw=0.8)
axs[2].set_xlabel("$t$"); axs[2].set_yscale("log"); axs[2].legend(fontsize=8); axs[2].set_title("Uncertainty")
plt.tight_layout()
plt.show()
mom_k_dev = max(np.max(np.abs(np.abs(np.fft.fft(propagate_fft(psi0, t)))**2 - w0)) for t in [10, 25]) / np.max(w0)
print(f"max relative change of |psi(k)|^2 between t = 0 and t = 10, 25: {mom_k_dev:.1e}")
assert mom_k_dev < 1e-12
''')

md(r"""
### 7.3 Stability of time-stepping schemes
""")

code(r'''
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.semilogy(np.arange(1, 301), norm_e - 1, lw=2, label=f"explicit Euler, dt = {dt_e}")
ax.semilogy(np.arange(1, 301), pred_e - 1, "k--", lw=1, label=r"prediction $\sum|\tilde\psi_k|^2|1+z_k|^{2n}$")
for fac, c in [(0.95, "C2"), (1.02, "C3")]:
    hist, _, dt_r = rk[fac]
    n_axis = np.arange(1, len(hist) + 1)
    ax.semilogy(n_axis[:300], np.abs(hist[:300] - 1) + 1e-17, color=c, lw=2, label=f"RK4, dt = {fac:.2f} dt_crit")
ax.set_xlabel("time step $n$")
ax.set_ylabel(r"$|\,\|\psi_n\|^2 - 1\,|$")
ax.set_title("Norm drift: unconditional (Euler) and conditional (RK4) instability")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.4 Interactive exploration (optional)
""")

code(r'''
def explore(sigma0=1.0, k0=2.0, t=10.0):
    p0 = psi_exact(x, 0.0, x0=-30, k0=k0, s0=sigma0)
    p = propagate_fft(p0, t)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(x, np.abs(p0)**2, "k:", label="t = 0")
    ax.plot(x, np.abs(p)**2, label=f"t = {t:.1f}")
    ax.set_xlim(-100, 100)
    ax.set_title(f"sigma(t) = {sigma_exact(t, sigma0):.2f}")
    ax.legend()
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, sigma0=widgets.FloatSlider(value=1, min=0.3, max=4, step=0.1),
                     k0=widgets.FloatSlider(value=2, min=-4, max=4, step=0.1), t=widgets.FloatSlider(value=10, min=0, max=40))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.5 Interactive parameter laboratory: spreading, momentum and the box

A free Gaussian packet ($\hbar=1$) propagated with the FFT in a periodic box, compared with the exact solution on the infinite line. Parameters: initial width $\sigma_0$, mean momentum $k_0$, mass, time and box length.

**Experiments:** (1) Halve $\sigma_0$: does the packet end up narrower or wider at $t=10$? (2) Shrink the box until the packet wraps around. At which time does the error appear? (3) Find the mass for which the width doubles at $t=10$.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_free_packet(sigma0=1.0, k0=2.0, mass=1.0, t=10.0, box=120.0):
    n = 2048
    dx = box / n; x = (np.arange(n) - n // 2) * dx
    k = 2 * np.pi * np.fft.fftfreq(n, dx)
    psi0 = (2 * np.pi * sigma0**2) ** -0.25 * np.exp(-x**2 / (4 * sigma0**2) + 1j * k0 * x)
    psi = np.fft.ifft(np.exp(-0.5j * k**2 * t / mass) * np.fft.fft(psi0))
    s_t = sigma0 * np.sqrt(1 + (t / (2 * mass * sigma0**2)) ** 2); xc = k0 * t / mass
    exact = np.exp(-(x - xc) ** 2 / (2 * s_t**2)) / np.sqrt(2 * np.pi * s_t**2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(x, np.abs(psi0) ** 2, color="gray", lw=1, label="$t=0$")
    ax[0].plot(x, np.abs(psi) ** 2, label="FFT, periodic box"); ax[0].plot(x, exact, "k--", lw=1, label="exact, infinite line")
    ax[0].set(xlabel="$x$", ylabel="$|\\psi|^2$", title=f"$t={t:g}$"); ax[0].legend(fontsize=8)
    ts = np.linspace(0, max(2 * t, 1), 200)
    ax[1].plot(ts, sigma0 * np.sqrt(1 + (ts / (2 * mass * sigma0**2)) ** 2)); ax[1].plot(t, s_t, "ro")
    ax[1].set(xlabel="$t$", ylabel="$\\sigma(t)$", title="width")
    plt.tight_layout(); plt.show()
    print(f"width {sigma0:g} -> {s_t:.3f}; doubling time {2 * np.sqrt(3) * mass * sigma0**2:.3g}; "
          f"error from the periodic box {np.sum(np.abs(np.abs(psi)**2 - exact)) * dx:.1e}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_free_packet, sigma0=widgets.FloatSlider(value=1, min=0.3, max=5, step=0.1, continuous_update=False),
                     k0=widgets.FloatSlider(value=2, min=-5, max=5, step=0.1, continuous_update=False),
                     mass=widgets.FloatSlider(value=1, min=0.2, max=10, step=0.1, continuous_update=False),
                     t=widgets.FloatSlider(value=10, min=0, max=40, step=0.5, continuous_update=False),
                     box=widgets.FloatSlider(value=120, min=20, max=400, step=10, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_free_packet()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Spreading is dispersion.** The packet is a superposition of plane waves with velocities $\hbar k/m$ spread by $\sigma_v=\hbar/2m\sigma_0$. For $t\gg t_\text{s}$
the width grows linearly, $\sigma_x\approx\sigma_vt$: the position distribution becomes a magnified image of the momentum distribution. This is the
principle of time-of-flight imaging. A narrower packet spreads faster (uncertainty principle).

**Nothing is lost.** The momentum distribution is exactly conserved, and the generalized uncertainty $\sigma_x^2\sigma_p^2-\mathrm{Cov}^2$ stays at
its minimum $\hbar^2/4$. Spreading builds up position–momentum correlations (the chirp), but it is not an increase of "uncertainty" in an
information-theoretic sense. The state remains pure and could be refocused by a quadratic phase, a lens for matter waves.

**Numerical lessons.** An exact propagator (FFT) beats any time stepper for free motion. Finite differences introduce a phase-velocity
error that grows linearly in time. Explicit Euler is never acceptable for the Schrödinger equation, and stability of explicit schemes
requires $\Delta t\propto\Delta x^2$. These observations motivate the split-operator and Crank–Nicolson methods of TD-03.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: diffraction of C$_{60}$ molecules

**Problem.** In 1999 a beam of C$_{60}$ molecules ($m=720$ u, speed about 220 m/s) was sent through a grating with a period of 100 nm and detected 1.25 m behind it (Arndt et al., 1999). Where should the first diffraction maximum appear? Would it still be visible without cooling the beam,
i.e. with a velocity spread?

**Model.** Transverse motion behind the grating is *free propagation*. The transverse wave function just behind the grating is a row of nine packets, one for each coherently illuminated slit. We propagate it for the flight time $t=L/v$ with the exact FFT propagator of §5. We model each slit by a Gaussian of
$\sigma_0=12$ nm. The expected position is $x_1=L\lambda_\text{dB}/d$, with $\lambda_\text{dB}=h/mv$. The velocity spread is included by averaging the densities over a Gaussian distribution of $v$.
""")

code(r'''
from scipy import constants as SI

m_C60, d_grating, L_flight = 720 * SI.atomic_mass, 100e-9, 1.25

def c60_screen(v, n_slits=9, sigma_slit=12e-9, n=2**17, dx=2e-9):
    """Density on the screen (FFT free propagation of the transverse wave function)."""
    x = (np.arange(n) - n // 2) * dx
    psi = sum(np.exp(-(x - j * d_grating) ** 2 / (4 * sigma_slit**2)) for j in range(-(n_slits // 2), n_slits // 2 + 1))
    k = 2 * np.pi * np.fft.fftfreq(n, dx)
    rho = np.abs(np.fft.ifft(np.exp(-0.5j * SI.hbar * k**2 * L_flight / (v * m_C60)) * np.fft.fft(psi))) ** 2
    return x, rho / (rho.sum() * dx)

lam_C60 = SI.h / (m_C60 * 220)
x_first = L_flight * lam_C60 / d_grating
x_scr, rho_mono = c60_screen(220.0)
window_c60 = (x_scr > 15e-6) & (x_scr < 45e-6)
x_peak = x_scr[window_c60][np.argmax(rho_mono[window_c60])]
vs_c60 = 220 * (1 + 0.15 * np.linspace(-2.5, 2.5, 31))             # 15 % (rms) velocity spread
wt_c60 = np.exp(-0.5 * np.linspace(-2.5, 2.5, 31) ** 2)
rho_poly = sum(wv * c60_screen(vv)[1] for wv, vv in zip(wt_c60, vs_c60)) / wt_c60.sum()
print(f"de Broglie wavelength {lam_C60 * 1e12:.2f} pm: {0.7e-9 / lam_C60:.0f} times smaller than the molecule itself (0.7 nm)")
print(f"first maximum: h L/(m v d) = {x_first * 1e6:.2f} um; FFT propagation {x_peak * 1e6:.2f} um")
contrast_c60 = {}
for label_c60, rho_c60 in (("single velocity", rho_mono), ("15 % spread", rho_poly)):
    near_min = (x_scr > 8e-6) & (x_scr < 24e-6)
    hi_c60, lo_c60 = rho_c60[window_c60].max(), rho_c60[near_min].min()
    contrast_c60[label_c60] = (hi_c60 - lo_c60) / (hi_c60 + lo_c60)
    print(f"{label_c60:16s}: visibility of the first order = {contrast_c60[label_c60]:.3f}")
fig, ax = plt.subplots(figsize=(8, 3.5))
sel_c60 = np.abs(x_scr) < 80e-6
ax.plot(x_scr[sel_c60] * 1e6, rho_mono[sel_c60] / 1e6, lw=0.8, label="single velocity")
ax.plot(x_scr[sel_c60] * 1e6, rho_poly[sel_c60] / 1e6, lw=1.8, label="15 % velocity spread")
ax.set(xlabel="position on the screen (um)", ylabel="density (1/um)", title="C$_{60}$ behind a 100 nm grating"); ax.legend(); plt.show()
''')

md(r"""
**Conclusion.** The first maximum appears about 31 µm from the centre, although the wavelength is hundreds of times smaller than the molecule. The slits act as sources of rapidly spreading packets: 12 nm initially, tens of micrometres at the screen. A 15 % velocity spread broadens the first order and lowers it, but the fringe
visibility stays near 0.9. That is why the original experiment worked with a thermal beam; later experiments used velocity selection for higher contrast. (We neglect the van der Waals attraction to the grating bars, which acts like a narrower slit.)
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does a narrower initial packet spread faster? Estimate the spreading time of a tennis ball localized to 1 μm.
2. Explain why the momentum distribution of a free packet does not change in time, while the position distribution does.
3. Why does explicit Euler increase the norm, regardless of the time step?

### B. Guided mathematical exercises
4. Derive $\psi_0(x,t)$ by Fourier transforming $\tilde\psi_0(k)e^{-i\hbar k^2t/2m}$ (complete the square).
5. Compute $\mathrm{Cov}(x,p)$ for the evolved Gaussian and prove the Robertson–Schrödinger invariant $\sigma_x^2\sigma_p^2-\mathrm{Cov}^2=\hbar^2/4$.
6. Show that $|g(-i\theta)|\le1$ for RK4 if and only if $\theta\le2\sqrt2$.

### C. Programming exercises
7. Replace the FD Laplacian by the fourth-order stencil and predict and measure the new group-velocity error.
8. Implement Crank–Nicolson for the free particle with `scipy.linalg.solve_banded` (periodic corners require a small trick, or use a large box with Dirichlet ends). Verify unitarity and second-order accuracy in $\Delta t$.

### D. Numerical investigation
9. Start a packet with $k_0$ close to the Nyquist limit $\pi/\Delta x$ and observe aliasing in FFT propagation and the anomalous FD dispersion (negative group velocity for $k\Delta x>\pi/2$).
10. Measure how the time step needed for RK4 scales with $\Delta x$, and estimate the cost of reaching $t=25$ for $\Delta x = 0.01$.

### E. Independent problem
11. **Refocusing.** Apply the quadratic phase $e^{-i\alpha x^2}$ to a spread packet at time $t_1$ and find $\alpha$ such that it refocuses to width $\sigma_0$ at a later time. Verify with FFT propagation.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1 and §7.2 for $\sigma_0=0.5$ and $k_0=-3$, choosing $L$ and $N$ yourself from the rules in §5.2. Document how you chose them.

### Level 2 — Independent investigation: aliasing and the Nyquist condition
Systematically vary $\Delta x$ for fixed $k_0$ and $\sigma_0$. Show that the FFT propagation error is negligible while $|k_0|+6\sigma_k<\pi/\Delta x$, and
explain the failure mode beyond (aliasing of the initial state, wrong dispersion of aliased components). Relate your findings to the
sampling theorem, and derive a practical rule for choosing $\Delta x$ in TD-03.

### Level 3 — Research question: phase-space picture
*Hypothesis:* "The Wigner function of a free Gaussian packet is a Gaussian in phase space that shears according to $x\to x+pt/m$
without changing its area, and the chirp of §7.1 is the visible consequence of this shear."

Compute the Wigner function $W(x,p,t)$ numerically on a phase-space grid (FFT along the relative coordinate), verify the shear and
area conservation, and compare with the classical Liouville evolution of a Gaussian ensemble. Discuss what is quantum about the
free packet and what is not.
""")

md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §2.4 (the free particle and Gaussian wave packets).
2. M. Newman, *Computational Physics*, CreateSpace (2013), ch. 7 and 9 (Fourier transforms; time-dependent PDEs and stability).
3. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 2nd ed., Addison-Wesley (2011), §2.6 (propagators).

### Further reading (optional)
4. L. N. Trefethen, *Spectral Methods in MATLAB*, SIAM (2000), ch. 3 and 10 (FFT differentiation; time stepping and stability regions).
5. W. P. Schleich, *Quantum Optics in Phase Space*, Wiley-VCH (2001), ch. 3 (Wigner functions) — for the Level-3 challenge.
""")

self_test_cell(B, r'''
checks["real problem: C60 first diffraction order at h L/(m v d)"] = abs(x_peak / x_first - 1) < 0.02 and 0.5 < contrast_c60["15 % spread"] < contrast_c60["single velocity"]  # added: real-world
checks["analytical solution satisfies the TDSE (SymPy)"] = residual == 0
checks["FFT propagation = exact solution"] = fft_err < 1e-11
checks["norm conserved (FFT)"] = norm_dev < 1e-12
checks["moments: <x>, sigma_x, <p>, sigma_p, Cov"] = mom_dev < 1e-9
checks["Robertson-Schroedinger invariant = hbar^2/4"] = rs_dev < 1e-10
checks["momentum distribution time independent"] = mom_k_dev < 1e-12
checks["wrap-around = image sum"] = wrap_vs_images < 1e-12
checks["FD group-velocity lag predicted"] = lag_dev < 1e-9
checks["Euler norm growth = amplification prediction"] = euler_pred_dev < 1e-10
checks["RK4 stable below, unstable above dt_crit"] = rk[0.95][0][-1] <= 1 and rk[1.02][0][-1] > 1e3
checks["RK4 fourth order in time"] = bool(np.allclose(p_rk[:2], 4, atol=0.15))
checks["chirp (local wavenumber)"] = chirp_dev < 1e-3
''')

OUTPUT = B.save("notebooks/02_time_dependent_qm/TD-01_free_gaussian_packet.ipynb")
