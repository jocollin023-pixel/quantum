"""Builder for TD-03: Quantum Barrier Scattering."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("TD-03", "Quantum Barrier Scattering", module=2, week=5)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "A Gaussian wave packet hits a rectangular or a smooth (sech²) barrier: reflection, transmission and tunnelling"),
    ("Analytical methods", "Stationary transmission $T(E)$ by wave matching (rectangular) and the exact Landau–Lifshitz result (sech²); packet transmission as the momentum average of $T(E)$"),
    ("Numerical methods", "Split-operator FFT (Strang) · Crank–Nicolson with a banded solver · ODE integration of the stationary problem · one-shot energy-resolved transmission from a short packet"),
    ("Prerequisites", "TD-01 (FFT propagation, stability), TD-02 (split operator), QM-02 (discontinuous potentials)"),
    ("Packages", "`numpy`, `scipy` (incl. `scipy.linalg.solve_banded`, `scipy.integrate.solve_ivp`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 500 MB RAM, about one minute in total"),
], ["Stationary scattering (analytical and ODE)", "Split-operator FFT", "Crank–Nicolson", "Energy-resolved transmission from one packet"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Compute** stationary transmission probabilities $T(E)$ analytically (rectangular barrier) and by direct ODE integration (any barrier).
2. **Implement** the split-operator FFT method and the Crank–Nicolson method, and verify norm conservation and second-order convergence in $\Delta t$.
3. **Relate** wave-packet and stationary scattering: the transmitted probability of a packet equals the momentum-averaged $T(E)$. A single short packet yields the whole curve $T(E)$.
4. **Explain** why Crank–Nicolson gives transmission probabilities that are *independent of $\Delta t$*, while the split-operator method converges as $\Delta t^2$, and slowly for discontinuous potentials.
5. **Choose** the grid, box and time step for a scattering simulation from physical arguments (momentum content, travel distances, spreading).
""")

md(r"""
## 2. Physical background

Tunnelling through a barrier that is classically forbidden is one of the defining effects of quantum mechanics. It
governs alpha decay, field emission from metal tips, the scanning tunnelling microscope, Josephson junctions and tunnel diodes.
Above the barrier, a quantum particle can be *reflected* although a classical particle would always pass.

There are two complementary descriptions. Stationary scattering of plane waves gives $T(E)$ and $R(E)$ directly. Time-dependent
packets show what actually happens to a localized particle: it splits into reflected and transmitted parts, which then separate.
The connection between the two is a cornerstone of scattering theory and a stringent test of time-dependent solvers.

**Questions investigated**

1. How much of a packet tunnels through a barrier, and how does that depend on its energy distribution?
2. Which propagator is accurate and efficient for scattering, and how do its errors affect $T$?
3. Can a single simulation give the full transmission spectrum?
""")

md(r"""
## 3. Mathematical formulation

$$
i\hbar\partial_t\psi = \Big[-\frac{\hbar^2}{2m}\partial_x^2+V(x)\Big]\psi,\qquad
V_\text{rect}(x) = \begin{cases}V_0,&|x|<a/2\\0,&\text{else}\end{cases},\qquad V_\text{sech}(x) = \frac{V_0}{\cosh^2(x/a)} .
$$

The initial state is a Gaussian packet far to the left, $\psi_0 = (2\pi\sigma_0^2)^{-1/4}e^{-(x-x_0)^2/4\sigma_0^2+ik_0x}$, with energy $E_0=\hbar^2k_0^2/2m$ and
momentum spread $\sigma_k=1/2\sigma_0$. After the collision ($t\to\infty$) we measure

$$
T = \int_{x>0}|\psi(x,t)|^2dx,\qquad R = \int_{x<0}|\psi(x,t)|^2dx,\qquad R+T = 1 .
$$

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$, $m$ | units | 1 |
| $V_0$, $a$ | barrier height and width | 1, 1 |
| $E_0$ | mean packet energy | 0.8 (below the barrier top) |
| $\sigma_0$ | packet width (narrow in $k$) | 10, so $\sigma_k=0.05$ |
| $x_0$ | initial position | $-100$ |
| $L$ | box length | 600 (FFT, CN) |
""")

code(STANDARD_IMPORTS + r'''
from scipy.linalg import solve_banded
from scipy.integrate import solve_ivp

HBAR = MASS = 1.0
V0, A_BAR = 1.0, 1.0
SIG0, X0, E0 = 10.0, -100.0, 0.8
K0 = np.sqrt(2 * MASS * E0) / HBAR
T_END = 170.0
print(f"numpy {np.__version__} | scipy {scipy.__version__}")
print(f"k0 = {K0:.4f}, velocity {HBAR * K0 / MASS:.3f}, sigma_k = {1 / (2 * SIG0):.3f}")
print(f"time to reach the barrier ~ {abs(X0) / (HBAR * K0 / MASS):.0f}; end time {T_END}")

# SI example: an electron tunnelling through a 1 nm, 1 eV barrier
a_si, V_si = 1e-9, constants.e
kappa_si = np.sqrt(2 * constants.m_e * V_si / 2) / constants.hbar       # at E = V0/2
print(f"electron, E = 0.5 eV, V0 = 1 eV, a = 1 nm: kappa a = {kappa_si * a_si:.2f}, "
      f"T ~ 16E(V0-E)/V0^2 exp(-2 kappa a) = {4 * np.exp(-2 * kappa_si * a_si):.3f}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Rectangular barrier

Outside the barrier $\psi = e^{ikx}+re^{-ikx}$ (left) and $\psi=te^{ikx}$ (right), with $\hbar k=\sqrt{2mE}$. Inside,
$\psi = Ce^{\kappa x}+De^{-\kappa x}$ with $\hbar\kappa = \sqrt{2m(V_0-E)}$. Matching $\psi$ and $\psi'$ at $x=\pm a/2$ gives four linear equations. Their
solution is

$$
T(E) = |t|^2 = \Big[1+\frac{V_0^2\sinh^2\kappa a}{4E(V_0-E)}\Big]^{-1}\quad(E<V_0),\qquad
T(E) = \Big[1+\frac{V_0^2\sin^2qa}{4E(E-V_0)}\Big]^{-1}\quad(E>V_0),
$$

with $\hbar q = \sqrt{2m(E-V_0)}$. For a thick barrier ($\kappa a\gg1$), $T\approx\frac{16E(V_0-E)}{V_0^2}e^{-2\kappa a}$: tunnelling is exponentially suppressed.
Above the barrier $T<1$ except at the **transmission resonances** $qa = n\pi$, where the barrier contains an integer number of half-wavelengths.

### 4.2 Smooth barrier $V_0\,\mathrm{sech}^2(x/a)$

This barrier is exactly solvable with hypergeometric functions (Landau and Lifshitz, §25). For $8mV_0a^2/\hbar^2>1$:

$$
T(E) = \frac{\sinh^2(\pi ka)}{\sinh^2(\pi ka)+\cosh^2\!\Big(\frac{\pi}{2}\sqrt{8mV_0a^2/\hbar^2-1}\Big)} .
$$

It has no oscillations and rises smoothly through $E\approx V_0$. We check this formula independently by ODE integration (§5.1).

### 4.3 Packets and stationary scattering

Expand the packet in incoming scattering states. Each momentum component $k>0$ is transmitted with amplitude $t(k)$. If the packet starts far
from the barrier with negligible negative-$k$ content, then long after the collision the transmitted part is $\int t(k)\tilde\psi_0(k)e^{ikx-iE_kt/\hbar}dk$, and

$$
T_\text{packet} = \int_0^\infty|\tilde\psi_0(k)|^2\,T(E_k)\,dk .
$$

This is exact, not an approximation. Moreover, the transmitted momentum density is $|t(k)|^2|\tilde\psi_0(k)|^2$, so

$$
T(E_k) = \frac{|\tilde\psi_\text{trans}(k)|^2}{|\tilde\psi_0(k)|^2}.
$$

One short (broadband) packet therefore measures $T(E)$ over a whole energy range.
""")

code(r'''
def T_rect(E, V0=V0, a=A_BAR):
    E = np.atleast_1d(np.asarray(E, float))
    out = np.empty_like(E)
    lo = E < V0
    ka = np.sqrt(2 * MASS * (V0 - E[lo])) * a / HBAR
    out[lo] = 1 / (1 + V0**2 * np.sinh(ka)**2 / (4 * E[lo] * (V0 - E[lo])))
    hi = ~lo
    d = np.maximum(E[hi] - V0, 1e-300)
    qa = np.sqrt(2 * MASS * d) * a / HBAR
    out[hi] = 1 / (1 + V0**2 * np.sin(qa)**2 / (4 * E[hi] * d))
    return out


def T_sech(E, V0=V0, a=A_BAR):
    E = np.atleast_1d(np.asarray(E, float))
    k = np.sqrt(2 * MASS * E) / HBAR
    c = np.pi / 2 * np.sqrt(8 * MASS * V0 * a**2 / HBAR**2 - 1)
    with np.errstate(over="ignore"):
        return 1 / (1 + (np.cosh(c) / np.sinh(np.pi * k * a))**2)      # stable form of the Landau-Lifshitz formula


def V_sech(x):
    return V0 / np.cosh(np.clip(x / A_BAR, -350, 350))**2


# Rectangular barrier: solve the 4x4 matching system numerically and compare with the formula
def T_rect_matching(E):
    k = np.sqrt(2 * MASS * E + 0j) / HBAR
    kap = np.sqrt(2 * MASS * (V0 - E) + 0j) / HBAR
    xl, xr = -A_BAR / 2, A_BAR / 2
    # unknowns r, C, D, t ; incoming amplitude 1
    M = np.array([[np.exp(-1j * k * xl), -np.exp(kap * xl), -np.exp(-kap * xl), 0],
                  [-1j * k * np.exp(-1j * k * xl), -kap * np.exp(kap * xl), kap * np.exp(-kap * xl), 0],
                  [0, np.exp(kap * xr), np.exp(-kap * xr), -np.exp(1j * k * xr)],
                  [0, kap * np.exp(kap * xr), -kap * np.exp(-kap * xr), -1j * k * np.exp(1j * k * xr)]])
    rhs = -np.array([np.exp(1j * k * xl), 1j * k * np.exp(1j * k * xl), 0, 0])
    r, C, D, t = np.linalg.solve(M, rhs)
    return abs(t)**2, abs(r)**2


E_test = np.array([0.2, 0.5, 0.8, 0.99, 1.3, 2.0, 3.0])
match_dev = max(abs(T_rect_matching(E)[0] - T_rect(E)[0]) for E in E_test)
flux_dev = max(abs(sum(T_rect_matching(E)) - 1) for E in E_test)
print(f"rectangular barrier: max |T(matching system) - T(formula)| = {match_dev:.1e};  max |R + T - 1| = {flux_dev:.1e}")
assert match_dev < 1e-12 and flux_dev < 1e-12
''')

md(r"""
## 5. Numerical methods

### 5.1 Stationary scattering by ODE integration

**Idea.** Integrate the TISE from the right, starting from a pure transmitted wave $\psi=e^{ikx}$ at $x_R$, to the left side $x_L$. There, decompose
$\psi = \mathcal Ae^{ikx}+\mathcal Be^{-ikx}$. Then $T = 1/|\mathcal A|^2$ and $R = |\mathcal B/\mathcal A|^2$. We use an adaptive 8th-order Runge–Kutta method (DOP853) with tight tolerances.
This works for any barrier and gives an independent check of the sech² formula.
""")

code(r'''
def T_ode(E, Vfun, xr=30.0, xl=-30.0):
    k = np.sqrt(2 * MASS * E) / HBAR

    def rhs(xx, y):
        p = y[0] + 1j * y[1]
        dp = y[2] + 1j * y[3]
        d2 = 2 * MASS / HBAR**2 * (Vfun(xx) - E) * p
        return [dp.real, dp.imag, d2.real, d2.imag]

    p0 = np.exp(1j * k * xr)
    dp0 = 1j * k * p0
    sol = solve_ivp(rhs, [xr, xl], [p0.real, p0.imag, dp0.real, dp0.imag], method="DOP853", rtol=1e-12, atol=1e-14)
    p = sol.y[0, -1] + 1j * sol.y[1, -1]
    dp = sol.y[2, -1] + 1j * sol.y[3, -1]
    Aamp = (p + dp / (1j * k)) / 2 * np.exp(-1j * k * xl)
    Bamp = (p - dp / (1j * k)) / 2 * np.exp(1j * k * xl)
    return 1 / abs(Aamp)**2, abs(Bamp / Aamp)**2


ode_dev = 0.0
print(f"{'E':>5} {'T_sech formula':>16} {'T_sech ODE':>16} {'R+T-1 (ODE)':>13}")
for E in [0.3, 0.8, 1.0, 1.5]:
    T_o, R_o = T_ode(E, V_sech)
    ode_dev = max(ode_dev, abs(T_o - T_sech(E)[0]))
    print(f"{E:>5.2f} {T_sech(E)[0]:>16.12f} {T_o:>16.12f} {R_o + T_o - 1:>13.1e}")
assert ode_dev < 1e-9
''')

md(r"""
### 5.2 Split-operator FFT

**Method (TD-02).** $\psi\leftarrow e^{-iV\Delta t/2\hbar}\,\mathcal F^{-1}e^{-i\hbar k^2\Delta t/2m}\mathcal F\,e^{-iV\Delta t/2\hbar}\psi$, which is unitary, spectral in space and second order in time.

**Choosing the numerical parameters.**

* *Box.* The transmitted and reflected parts travel about $v\,t$ from the barrier and spread to $\sigma(t)$. With $t_\text{end}=170$, $v\approx1.26$ and
  $\sigma\approx13$, the packets stay within $|x|\lesssim 200$, so $L=600$ is safe. Wrap-around would bring them back through the barrier (TD-01).
* *Grid.* The momentum content $|k|\lesssim k_0+6\sigma_k$ is tiny, but the barrier and its sharp features need resolution. $\Delta x\approx0.15$ is ample for the smooth barrier.
* *Time step.* The error is $O(\Delta t^2)$. Because $|e^{-i\phi}|=1$, there is no stability limit.

We first use the smooth sech² barrier, where everything converges cleanly.
""")

code(r'''
def make_grid(L, N):
    dx = L / N
    xg = -L / 2 + dx * np.arange(N)
    kg = 2 * np.pi * np.fft.fftfreq(N, dx)
    return xg, kg, dx


def packet(xg, x0=X0, k0=K0, s0=SIG0):
    return (2 * np.pi * s0**2)**-0.25 * np.exp(-(xg - x0)**2 / (4 * s0**2) + 1j * k0 * xg)


def split_operator(psi, Vg, kg, dt, t_end, snapshots=None):
    n = int(round(t_end / dt))
    dt = t_end / n
    eV = np.exp(-0.5j * Vg * dt / HBAR)
    eT = np.exp(-1j * HBAR * kg**2 * dt / (2 * MASS))
    snaps = {}
    for i in range(1, n + 1):
        psi = eV * np.fft.ifft(eT * np.fft.fft(eV * psi))
        if snapshots is not None and i % snapshots == 0:
            snaps[i * dt] = psi.copy()
    return psi, snaps


def averaged_T(psi0, kg, Tfun):
    w = np.abs(np.fft.fft(psi0))**2
    w /= w.sum()
    pos = kg > 0
    return np.sum(w[pos] * Tfun(HBAR**2 * kg[pos]**2 / (2 * MASS))), np.sum(w[~pos])


x4, k4, dx4 = make_grid(600.0, 4096)
psi0_4 = packet(x4)
T_avg_sech, neg_weight = averaged_T(psi0_4, k4, T_sech)
print(f"momentum-averaged T (sech^2) = {T_avg_sech:.10f};  weight with k < 0: {neg_weight:.1e};  T(E0) = {T_sech(E0)[0]:.6f}")

dts = np.array([0.1, 0.05, 0.025, 0.0125])
T_split, norm_split = [], []
for dt in dts:
    psi_e, _ = split_operator(psi0_4, V_sech(x4), k4, dt, T_END)
    T_split.append(np.sum(np.abs(psi_e[x4 > 0])**2) * dx4)
    norm_split.append(np.sum(np.abs(psi_e)**2) * dx4)
T_split, norm_split = np.array(T_split), np.array(norm_split)
err_split = np.abs(T_split - T_avg_sech)
p_split = np.log2(err_split[:-1] / err_split[1:])
T_rich = (4 * T_split[-1] - T_split[-2]) / 3
print(f"{'dt':>8} {'T_packet':>14} {'T - <T>':>11} {'norm - 1':>10}")
for dt, T_, e_, n_ in zip(dts, T_split, T_split - T_avg_sech, norm_split - 1):
    print(f"{dt:>8.4f} {T_:>14.10f} {e_:>11.2e} {n_:>10.1e}")
print("observed orders in dt:", np.round(p_split, 3), f";  Richardson: |T - <T>| = {abs(T_rich - T_avg_sech):.1e}")
assert np.allclose(p_split, 2, atol=0.05) and np.max(np.abs(norm_split - 1)) < 1e-10 and abs(T_rich - T_avg_sech) < 1e-7
''')

md(r"""
The packet transmission converges to the momentum-averaged stationary value with order 2 in $\Delta t$. Richardson extrapolation brings
the agreement to about $10^{-11}$, which confirms the exact relation of §4.3 numerically. The norm is conserved to round-off for every $\Delta t$ (the drift of a few $10^{-12}$ after $\sim10^4$ steps is accumulated rounding).

**Discontinuous barrier.** For the rectangular barrier the Strang splitting error involves commutators like $[\hat T,[\hat T,\hat V]]$, which contain $V''$.
For a step these are singular. We use a cell-averaged potential (QM-02) on a finer grid and observe how the error behaves.
""")

code(r'''
def V_rect_avg(xg, dx):
    lo, hi = xg - dx / 2, xg + dx / 2
    return V0 * np.clip(np.minimum(hi, A_BAR / 2) - np.maximum(lo, -A_BAR / 2), 0, None) / dx


x8, k8, dx8 = make_grid(600.0, 8192)
psi0_8 = packet(x8)
T_avg_rect, _ = averaged_T(psi0_8, k8, T_rect)
rect_split = []
for dt in [0.1, 0.05, 0.025]:
    psi_e, _ = split_operator(psi0_8, V_rect_avg(x8, dx8), k8, dt, T_END)
    rect_split.append(np.sum(np.abs(psi_e[x8 > 0])**2) * dx8 - T_avg_rect)
print(f"rectangular barrier, N = 8192 (dx = {dx8:.3f}): <T> = {T_avg_rect:.8f}")
print("T_packet - <T> for dt = 0.1, 0.05, 0.025:", ", ".join(f"{e:.2e}" for e in rect_split))
''')

md(r"""
The rectangular-barrier errors are much larger than for the smooth barrier at the same $\Delta t$, and they do not decrease by the clean factor of 4 per
halving: a discontinuous potential spoils the asymptotic regime of the splitting error. **Smooth potentials are much friendlier to split-operator methods.**
If sharp features are essential, either use a very fine time step or a method without splitting error, such as Crank–Nicolson.

### 5.3 Crank–Nicolson

**Derivation.** The Cayley form of the propagator,

$$
\Big(1+\frac{i\Delta t}{2\hbar}\mathsf H\Big)\boldsymbol\psi^{n+1} = \Big(1-\frac{i\Delta t}{2\hbar}\mathsf H\Big)\boldsymbol\psi^n ,
$$

is second order in $\Delta t$ and **exactly unitary**, since $|1-i\theta/2|/|1+i\theta/2| = 1$ for every eigenvalue, so it is unconditionally stable. With the FD Hamiltonian
(tridiagonal, Dirichlet walls at $\pm L/2$) each step requires one tridiagonal solve, done in $O(N)$ by `solve_banded`.

**Why $T$ does not depend on $\Delta t$.** The CN map is the exact propagator of the modified Hamiltonian $\tilde{\mathsf H} = \frac{2\hbar}{\Delta t}\arctan\frac{\Delta t\,\mathsf H}{2\hbar}$. This is a
monotonic function of $\mathsf H$ with the **same eigenvectors**. Scattering probabilities depend only on the eigenvectors (the stationary scattering states), so
$\Delta t$ changes *when* the packet arrives, but not *how much* is transmitted. The remaining error is the FD spatial error, $O(h^2)$ with cell averaging.
""")

code(r'''
def crank_nicolson(h, dt, t_end, Vkind, L=600.0, record_at=None):
    N = int(round(L / h)) - 1
    xg = -L / 2 + h * np.arange(1, N + 1)
    psi = packet(xg)
    Vg = V_sech(xg) if Vkind == "sech" else V_rect_avg(xg, h)
    tk = HBAR**2 / (2 * MASS * h**2)
    n = int(round(t_end / dt))
    dt = t_end / n
    a = 0.5j * dt / HBAR
    ab = np.zeros((3, N), complex)
    ab[0, 1:] = -a * tk
    ab[1] = 1 + a * (2 * tk + Vg)
    ab[2, :-1] = -a * tk
    diag_r = 1 - a * (2 * tk + Vg)
    rec = None
    for i in range(1, n + 1):
        rhs = diag_r * psi
        rhs[1:] += a * tk * psi[:-1]
        rhs[:-1] += a * tk * psi[1:]
        psi = solve_banded((1, 1), ab, rhs)
        if record_at is not None and abs(i * dt - record_at) < 1e-9:
            rec = psi.copy()
    return xg, psi, rec


# (a) Delta t independence of T, (b) unitarity
res = {}
for dt in [0.1, 0.05]:
    xg, psi_e, _ = crank_nicolson(0.1, dt, T_END, "rect")
    res[dt] = (np.sum(np.abs(psi_e[xg > 0])**2) * 0.1, np.sum(np.abs(psi_e)**2) * 0.1)
cn_dt_indep = abs(res[0.1][0] - res[0.05][0])
cn_norm = max(abs(res[0.1][1] - 1), abs(res[0.05][1] - 1))
print(f"CN, rectangular barrier, h = 0.1: T(dt = 0.1) = {res[0.1][0]:.12f}, T(dt = 0.05) = {res[0.05][0]:.12f}, difference {cn_dt_indep:.1e}")
print(f"CN norm deviation: {cn_norm:.1e}")

# (c) spatial convergence of T (rectangular barrier, cell averaging)
h_list = [0.1, 0.05, 0.025]
cn_err = []
for h in h_list:
    xg, psi_e, _ = crank_nicolson(h, 0.1, T_END, "rect")
    cn_err.append(np.sum(np.abs(psi_e[xg > 0])**2) * h - T_avg_rect)
cn_err = np.array(cn_err)
p_cn_h = np.log2(np.abs(cn_err[:-1] / cn_err[1:]))
print("CN: T - <T> for h = 0.1, 0.05, 0.025:", ", ".join(f"{e:.2e}" for e in cn_err), " orders:", np.round(p_cn_h, 3))

# (d) second order in dt for the wavefunction itself (at a time during the collision)
t_mid = 40.0
ref_mid = crank_nicolson(0.1, 0.00625, t_mid, "sech", L=300.0, record_at=t_mid)[2]
err_dt = []
for dt in [0.2, 0.1, 0.05]:
    err_dt.append(np.max(np.abs(crank_nicolson(0.1, dt, t_mid, "sech", L=300.0, record_at=t_mid)[2] - ref_mid)))
err_dt = np.array(err_dt)
p_cn_dt = np.log2(err_dt[:-1] / err_dt[1:])
print("CN: wavefunction error at t = 40 vs dt = 0.2, 0.1, 0.05:", ", ".join(f"{e:.2e}" for e in err_dt), " orders:", np.round(p_cn_dt, 3))
assert cn_dt_indep < 1e-9 and cn_norm < 1e-10 and np.allclose(p_cn_h, 2, atol=0.1) and np.allclose(p_cn_dt, 2, atol=0.1)
''')

md(r"""
All three properties are confirmed. The CN transmission is the same for both time steps to about $10^{-12}$; it converges as $h^2$ in space; and the
wavefunction itself converges as $\Delta t^2$ (the packet's *timing* depends on $\Delta t$, its *transmission* does not).

### 5.4 Energy-resolved transmission from a single packet

A short packet ($\sigma_0=1$, so $\sigma_k=0.5$) contains a broad band of energies. After the collision we Fourier transform only the transmitted part
($x>5$) and divide by the initial momentum distribution (§4.3). The box must be large enough that neither part wraps around: the fast
components travel far, and the packet spreads quickly.
""")

code(r'''
xb, kb, dxb = make_grid(1600.0, 16384)
psi0_b = packet(xb, x0=-30.0, k0=1.5, s0=1.0)
spec = {}
for name, Vg, Tfun in [("sech", V_sech(xb), T_sech), ("rect", V_rect_avg(xb, dxb), T_rect)]:
    psi_e, _ = split_operator(psi0_b, Vg, kb, 0.04, 160.0)
    trans = np.where(xb > 5.0, psi_e, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Tk = np.abs(np.fft.fft(trans))**2 / np.abs(np.fft.fft(psi0_b))**2
    win = (kb > 0.8) & (kb < 2.4)
    spec[name] = (kb[win], Tk[win], np.max(np.abs(Tk[win] - Tfun(HBAR**2 * kb[win]**2 / (2 * MASS)))))
    print(f"{name}: one-shot T(E) for 0.32 < E < 2.88 deviates from the exact curve by at most {spec[name][2]:.1e}")
assert spec["sech"][2] < 1e-3 and spec["rect"][2] < 1e-2
''')

md(r"""
One simulation reproduces the whole transmission curve. For the smooth barrier it agrees to a few $10^{-4}$, limited by the time step and by slow
components that have not fully left the barrier region. For the rectangular barrier the agreement is a few $10^{-3}$, limited by the grid representation of the discontinuity.

## 6. Comparison of numerical methods
""")

code(r'''
def timed(fn):
    t0 = time.perf_counter(); out = fn(); return time.perf_counter() - t0, out


rows = []
tt, (psi_e, _) = timed(lambda: split_operator(psi0_4, V_sech(x4), k4, 0.05, T_END))
rows.append(("split-operator, N = 4096, dt = 0.05", "sech", abs(np.sum(np.abs(psi_e[x4 > 0])**2) * dx4 - T_avg_sech), tt))
tt, (xg, psi_e, _) = timed(lambda: crank_nicolson(0.05, 0.1, T_END, "sech"))
w = np.abs(np.fft.fft(packet(xg)))**2; w /= w.sum(); kk = 2 * np.pi * np.fft.fftfreq(len(xg), 0.05)
T_avg_cn = np.sum(w[kk > 0] * T_sech(kk[kk > 0]**2 / 2))
rows.append(("Crank-Nicolson, h = 0.05, dt = 0.1", "sech", abs(np.sum(np.abs(psi_e[xg > 0])**2) * 0.05 - T_avg_cn), tt))
tt, (psi_e, _) = timed(lambda: split_operator(psi0_8, V_rect_avg(x8, dx8), k8, 0.05, T_END))
rows.append(("split-operator, N = 8192, dt = 0.05", "rect", abs(np.sum(np.abs(psi_e[x8 > 0])**2) * dx8 - T_avg_rect), tt))
rows.append(("Crank-Nicolson, h = 0.025, dt = 0.1", "rect", abs(cn_err[-1]), np.nan))
print(f"{'method':<38} {'barrier':>8} {'|T - <T>|':>11} {'time [s]':>9}")
for r in rows:
    tstr = f"{r[3]:9.2f}" if np.isfinite(r[3]) else "   (§5.3)"
    print(f"{r[0]:<38} {r[1]:>8} {r[2]:>11.2e} {tstr}")
''')

md(r"""
| Criterion | Split-operator FFT | Crank–Nicolson (FD) |
|---|---|---|
| Space | spectral (exact for band-limited $\psi$) | $O(h^2)$ |
| Time | $O(\Delta t^2)$; poor constant for discontinuous $V$ | $O(\Delta t^2)$ for $\psi$; $T$ exactly $\Delta t$-independent |
| Unitarity | exact per step | exact (Cayley) |
| Boundary conditions | periodic (wrap-around!) | Dirichlet walls (reflection!), or absorbing layers |
| Cost per step | $O(N\log N)$ | $O(N)$ tridiagonal solve |
| Time-dependent $V(x,t)$ | trivial | rebuild the matrix diagonal |

**Lessons.** For smooth potentials the split-operator method is the most accurate per unit of work. For sharp potentials, or when only
asymptotic probabilities are needed, Crank–Nicolson is robust and its transmission is free of time-step error. Both require a box large enough
to keep reflected and transmitted parts away from the boundaries.

## 7. Visualization

### 7.1 A packet splitting at the barrier
""")

code(r'''
psi_e, snaps = split_operator(psi0_4, V_sech(x4), k4, 0.05, T_END, snapshots=200)
times_s = sorted(snaps)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
img = np.array([np.abs(snaps[t])**2 for t in times_s])
axs[0].imshow(img, extent=[x4[0], x4[-1], times_s[0], times_s[-1]], origin="lower", aspect="auto", cmap="magma",
              vmax=np.max(img) * 0.6)
axs[0].axvline(0, color="c", lw=0.8, ls="--")
axs[0].set_xlim(-200, 200)
axs[0].set_xlabel("$x$")
axs[0].set_ylabel("$t$")
axs[0].set_title(r"$|\psi(x,t)|^2$ for $E_0 = 0.8\,V_0$ (sech$^2$ barrier)")
for t, c in zip([times_s[1], times_s[len(times_s) // 2], times_s[-1]], ["C0", "C1", "C2"]):
    axs[1].plot(x4, np.abs(snaps[t])**2, color=c, lw=1.5, label=f"t = {t:.0f}")
axs[1].plot(x4, 0.04 * V_sech(x4), "k", lw=1, label="barrier (scaled)")
axs[1].set_xlim(-200, 200)
axs[1].set_xlabel("$x$")
axs[1].legend(fontsize=8)
axs[1].set_title(f"Reflected and transmitted parts: T = {np.sum(np.abs(psi_e[x4 > 0])**2) * dx4:.4f}")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 Transmission spectra: stationary theory versus packets
""")

code(r'''
E_line = np.linspace(0.02, 3.0, 600)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(E_line, T_rect(E_line), "C0", lw=2, label="rectangular: exact $T(E)$")
ax.plot(E_line, T_sech(E_line), "C1", lw=2, label=r"sech$^2$: exact $T(E)$")
for name, c in [("rect", "C0"), ("sech", "C1")]:
    kk, Tk, _ = spec[name]
    ax.plot(HBAR**2 * kk[::6]**2 / (2 * MASS), Tk[::6], "o", ms=3, color=c, mfc="none", label=f"{name}: one short packet")
ax.plot([E0], [T_avg_sech], "k*", ms=12, label=r"narrow packet, sech$^2$ (§5.2)")
ax.plot([E0], [T_avg_rect], "kD", ms=7, label="narrow packet, rectangular (§5.3)")
ax.axvline(V0, color="gray", ls=":", lw=1)
ax.set_xlabel(r"$E/V_0$")
ax.set_ylabel("$T$")
ax.set_title("Tunnelling below and reflection above the barrier")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.show()
''')

md(r"""
The rectangular barrier shows transmission resonances ($T=1$) above the barrier, at $qa=n\pi$. The first of them lies at $E = V_0+\pi^2\hbar^2/2ma^2\approx5.9V_0$,
outside the plotted range, so the curve only rises towards it here. The smooth barrier has a monotonic $T(E)$. Below the barrier the
rectangular barrier transmits much more: it is thin ($\kappa a\le1.4$), whereas the sech$^2$ barrier has twice the area $\int V\,dx$. Exponential suppression
$\propto e^{-2\kappa a}$ sets in only for thicker barriers (Exercise 5). The open circles from a single short packet lie on the exact curves.

### 7.3 Convergence summary
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].loglog(dts, err_split, "o-", label="split-operator, sech$^2$")
axs[0].loglog(dts, err_split[0] * (dts / dts[0])**2, "k:", label=r"$\propto\Delta t^2$")
axs[0].loglog([0.1, 0.05, 0.025], np.abs(rect_split), "s-", label="split-operator, rectangular")
axs[0].set_xlabel(r"$\Delta t$"); axs[0].set_ylabel(r"$|T_\mathrm{packet}-\langle T\rangle|$"); axs[0].legend(fontsize=8)
axs[0].set_title("Time-step convergence")
axs[1].loglog(h_list, np.abs(cn_err), "o-", label="Crank-Nicolson, rectangular")
axs[1].loglog(h_list, np.abs(cn_err[0]) * (np.array(h_list) / h_list[0])**2, "k:", label=r"$\propto h^2$")
axs[1].set_xlabel("$h$"); axs[1].legend(fontsize=8); axs[1].set_title(r"Grid convergence (CN: independent of $\Delta t$)")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.4 Interactive exploration (optional)
""")

code(r'''
def explore(E_over_V0=0.8, width=1.0):
    Ee = E_over_V0 * V0
    Ts = T_sech(Ee, a=width)[0] if 8 * V0 * width**2 > 1 else np.nan
    print(f"E/V0 = {E_over_V0:.2f}, a = {width:.2f}:  T_rect = {T_rect(Ee, a=width)[0]:.5f},  T_sech = {Ts:.5f}")
    Ev = np.linspace(0.02, 3, 400)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(Ev, T_rect(Ev, a=width), label="rect")
    if 8 * V0 * width**2 > 1:
        ax.plot(Ev, T_sech(Ev, a=width), label="sech^2")
    ax.axvline(E_over_V0, color="k", ls=":")
    ax.legend()
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, E_over_V0=widgets.FloatSlider(value=0.8, min=0.05, max=3, step=0.05),
                     width=widgets.FloatSlider(value=1.0, min=0.4, max=4, step=0.1))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.5 Interactive parameter laboratory: tunnelling through an adjustable barrier

Stationary scattering from a barrier in electron-volt and nanometre units, computed with the sliced transfer matrix. Parameters: energy, barrier height, width, shape and an applied voltage that tilts the barrier.

**Experiments:** (1) Increase the width by 0.1 nm: by what factor does $T$ fall? (2) Compare rectangular and parabolic barriers with the same height and width. (3) Find an energy above the barrier with $T=1$. Why is there none for the parabolic shape?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
from scipy import constants as SI

def T_sliced(E, V, dz_nm, V_right=0.0):
    """Transmission through slices with potential V (eV) and thickness dz_nm; E in eV; free space before (V=0) and after (V_right)."""
    c2 = 2 * SI.m_e * SI.e / SI.hbar**2 * 1e-18                         # 2m/hbar^2 in 1/(eV nm^2)
    k = np.sqrt(c2 * (E - np.concatenate(([0.0], V, [V_right]))) + 0j) + 1e-14
    M = np.eye(2, dtype=complex)
    for j in range(len(k) - 1):
        ratio = k[j + 1] / k[j]
        D = 0.5 * np.array([[1 + ratio, 1 - ratio], [1 - ratio, 1 + ratio]])
        if j + 1 < len(k) - 1:
            ph = 1j * k[j + 1] * dz_nm; D = D @ np.diag([np.exp(-ph), np.exp(ph)])
        M = M @ D
    return float(k[-1].real / k[0].real / abs(M[0, 0]) ** 2)

def lab_barrier(E=1.0, V0=2.0, width_nm=0.6, shape="rectangular", bias=0.0):
    ns = 80; z = (np.arange(ns) + 0.5) / ns
    prof = {"rectangular": np.ones(ns), "parabolic": 4 * z * (1 - z), "Gaussian": np.exp(-((z - 0.5) / 0.2) ** 2)}[shape]
    V = V0 * prof - bias * z
    Es = np.linspace(0.02, max(3 * V0, 1.2 * E), 120)
    Ts = np.array([T_sliced(e, V, width_nm / ns, -bias) for e in Es]); T0 = T_sliced(E, V, width_nm / ns, -bias)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(z * width_nm, V, "k"); ax[0].fill_between(z * width_nm, np.minimum(V, 0), V, alpha=0.2); ax[0].axhline(E, color="r", label=f"$E={E:g}$ eV")
    ax[0].set(xlabel="$z$ (nm)", ylabel="$V$ (eV)", title=f"{shape} barrier"); ax[0].legend(fontsize=8)
    ax[1].semilogy(Es, np.maximum(Ts, 1e-30)); ax[1].plot(E, T0, "ro"); ax[1].axvline(V0, color="gray", ls=":")
    ax[1].set(xlabel="$E$ (eV)", ylabel="$T$", title=f"$T(E)={T0:.3e}$", ylim=(max(Ts.min(), 1e-15) / 2, 2))
    plt.tight_layout(); plt.show()

try:
    import ipywidgets as widgets
    widgets.interact(lab_barrier, E=widgets.FloatSlider(value=1, min=0.05, max=10, step=0.05, continuous_update=False),
                     V0=widgets.FloatSlider(value=2, min=0.2, max=10, step=0.1, continuous_update=False),
                     width_nm=widgets.FloatSlider(value=0.6, min=0.1, max=3, step=0.05, continuous_update=False),
                     shape=["rectangular", "parabolic", "Gaussian"],
                     bias=widgets.FloatSlider(value=0, min=0, max=2, step=0.05, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_barrier()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Tunnelling.** Below the barrier the wavefunction decays inside it but does not vanish, and a fraction $\sim e^{-2\kappa a}$ leaks through. The exponential
sensitivity to width and height is what makes the STM work: one ångström more distance reduces the current by about an order of magnitude.

**Over-barrier reflection** is a pure wave effect. It is strong for the sharp rectangular barrier and much weaker for the smooth barrier, which
reflects significantly only close to the top. Sharp potentials scatter more strongly because they contain large Fourier components.

**Packets versus plane waves.** A packet with a narrow momentum distribution measures $T(E_0)$, slightly averaged. A broadband packet measures the whole $T(E)$.
Nothing in the time-dependent picture contradicts the stationary one: the two are related exactly by the momentum average. The time-dependent
simulation adds *when* and *where* the probability goes. This information becomes essential for resonances (TD-04) and tunnelling times (Level 3).

**Numerical trust.** The verification chain used here (analytic formula, matching system, independent ODE integration, two different
propagators, exact relations between packet and stationary results) is the template for scattering calculations in Modules 2 and 6.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: why a scanning tunnelling microscope sees atoms

**Problem.** In a scanning tunnelling microscope (Binnig, Rohrer et al., 1982) electrons tunnel between a sharp tip and a metal surface through about 0.5 nm of vacuum. The surface of a close-packed metal is corrugated by only about 0.01 nm (0.1 Å). (a) By how much does the current change when the gap grows by
1 Å? (b) How precisely must the current be measured to resolve the corrugation? (c) An atom that sticks out by 2.5 Å: which share of the current does it carry if it sits next to nine atoms in the lower layer?

**Model.** The current is proportional to $T(E_F)$. The barrier is rectangular with height $E_F+\phi$, $\phi=4.5$ eV (a typical metal work function) and $E_F=5$ eV. For thick barriers $T\propto e^{-2\kappa d}$, with $\kappa=\sqrt{2m\phi}/\hbar$. We use both the closed formula of §4 and the sliced transfer matrix.
We also repeat the calculation with a bias of 1 V.
""")

code(r'''
phi_stm, EF_stm = 4.5, 5.0
kappa_stm = np.sqrt(2 * SI.m_e * phi_stm * SI.e) / SI.hbar * 1e-10            # 1/Angstrom

def T_vac(d_A, bias=0.0, ns=200):
    """Transmission at E_F through a vacuum gap of d_A Angstrom (bias in V tilts the barrier)."""
    zz = (np.arange(ns) + 0.5) / ns
    return T_sliced(EF_stm, EF_stm + phi_stm - bias * zz, d_A / 10 / ns, -bias)

def T_rect_exact(d_A):
    q = np.sqrt(2 * SI.m_e * phi_stm * SI.e) / SI.hbar * d_A * 1e-10
    Vb = EF_stm + phi_stm
    return 1 / (1 + Vb**2 * np.sinh(q) ** 2 / (4 * EF_stm * phi_stm))

stm_dev = max(abs(T_vac(dd) / T_rect_exact(dd) - 1) for dd in (3, 5, 7))
f_1A, f_01A, f_atom = T_vac(5) / T_vac(6), T_vac(5) / T_vac(5.1), T_vac(5) / T_vac(7.5)
print(f"kappa = {kappa_stm:.3f} 1/A; T(5 A) = {T_vac(5):.2e}; sliced vs closed formula: {stm_dev:.1e}")
print(f"(a) 1 A closer: current x {f_1A:.2f}   (exp(2 kappa) = {np.exp(2 * kappa_stm):.2f}); with 1 V bias: x {T_vac(5, 1.0) / T_vac(6, 1.0):.2f}")
print(f"(b) corrugation of 0.1 A changes the current by {100 * (f_01A - 1):.0f} %")
share_atom = f_atom / (f_atom + 9)
print(f"(c) an atom 2.5 A closer carries {f_atom:.0f} times the current of a lower one: {100 * share_atom:.0f} % of the total against nine others")
''')

md(r"""
**Conclusion.** Every ångström changes the current by almost a factor of nine, so a corrugation of 0.1 Å gives a 24 % signal, which is easy to measure. The same exponential produces the *lateral* resolution: the foremost atom of the tip carries almost all of the current, so even a rough tip ends in an "atomically sharp" one. The price is
mechanical: to keep the image stable, the gap must not vibrate by more than about 0.01 Å. This is why STMs hang on springs. A bias of 1 V lowers the mean barrier and weakens the distance dependence slightly.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why must the initial packet have negligible negative-momentum content for $T_\text{packet} = \int|\tilde\psi_0|^2T\,dk$ to hold?
2. Explain why the transmission of a packet with $E_0<V_0$ can be much larger than $T(E_0)$ when $\sigma_k$ is large.
3. What happens in the FFT simulation if the box is too small? What happens in the CN simulation?

### B. Guided mathematical exercises
4. Solve the matching equations for the rectangular barrier and derive $T(E)$ for $E<V_0$ and $E>V_0$.
5. Show that $T(E)\approx\frac{16E(V_0-E)}{V_0^2}e^{-2\kappa a}$ for $\kappa a\gg1$, and find the transmission resonances above the barrier.
6. Prove that the Crank–Nicolson propagator is the exact propagator of $\tilde H = \frac{2\hbar}{\Delta t}\arctan\frac{\Delta tH}{2\hbar}$, and deduce that it preserves scattering probabilities.

### C. Programming exercises
7. Add a complex absorbing potential $-iW(x)$ near the box edges to the split-operator code, and show that the box can then be made much smaller without changing $T$.
8. Use the ODE method to compute $T(E)$ for an asymmetric barrier (e.g. a linear ramp). Verify that $T$ is the same for incidence from the left and from the right.

### D. Numerical investigation
9. Study the split-operator error for the rectangular barrier as a function of $\Delta t$ and of the smoothing width of the barrier edges ($V_0/[1+e^{(|x|-a/2)/w}]$). How does the convergence order recover as $w$ grows?
10. Measure $T$ for packets with fixed $E_0 = 0.8V_0$ and $\sigma_0$ from 1 to 20. Compare with $\int|\tilde\psi_0|^2T\,dk$ and explain the trend.

### E. Independent problem
11. **Field emission (Fowler–Nordheim).** Model electrons at the Fermi energy in front of a triangular barrier $V = W - eFx$ ($x>0$). Compute $T$ as a function of the field $F$ with the ODE method, and show that $\ln T\propto-1/F$ for weak fields.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.2–§5.4 for a wider rectangular barrier ($a=2$) and $E_0 = 0.6V_0$. Verify $R+T=1$, the momentum-average relation, and the $\Delta t$ independence of the CN transmission.

### Level 2 — Independent investigation: below versus above the barrier
For packets with $\sigma_0 = 10$, scan $E_0/V_0$ from 0.2 to 3 for both barriers. Explain the deviations of $T_\text{packet}$ from $T(E_0)$ in terms of the curvature of $T(E)$
($T_\text{packet}\approx T(E_0)+\frac12T''(E_0)\sigma_E^2$), and identify the regime where they are largest.

### Level 3 — Research question: how long does tunnelling take?
*Hypothesis:* "The arrival time of the transmitted peak is earlier than for free motion (the Hartman effect), but this does not imply
superluminal or faster-than-classical signalling, because the transmitted packet is reshaped and is dominated by its faster components."

Compute (i) the phase (Wigner) time $\hbar\,d\arg t/dE$, (ii) the dwell time, and (iii) the arrival-time shift of the transmitted packet's centroid, as functions
of the barrier width. Test the hypothesis, quantify the reshaping, and discuss the controversy (Hauge and Støvneng, 1989; Landauer and Martin, 1994).
""")

md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §2.5–2.6 (scattering from steps and barriers).
2. L. D. Landau and E. M. Lifshitz, *Quantum Mechanics (Non-relativistic Theory)*, 3rd ed., Pergamon (1977), §25 (transmission coefficient; the $\mathrm{sech}^2$ barrier).
3. M. D. Feit, J. A. Fleck Jr. and A. Steiger, "Solution of the Schrödinger equation by a spectral method", *J. Comput. Phys.* **47**, 412 (1982).
4. J. Crank and P. Nicolson, "A practical method for numerical evaluation of solutions of partial differential equations of the heat-conduction type", *Proc. Camb. Phil. Soc.* **43**, 50 (1947).

### Further reading (optional)
5. A. Goldberg, H. M. Schey and J. L. Schwartz, "Computer-generated motion pictures of one-dimensional quantum-mechanical transmission and reflection phenomena", *Am. J. Phys.* **35**, 177 (1967).
6. E. H. Hauge and J. A. Støvneng, "Tunneling times: a critical review", *Rev. Mod. Phys.* **61**, 917 (1989).
7. R. Landauer and Th. Martin, "Barrier interaction time in tunneling", *Rev. Mod. Phys.* **66**, 217 (1994).
""")

self_test_cell(B, r'''
checks["real problem: STM current changes ~9x per Angstrom (slices = closed formula)"] = stm_dev < 1e-6 and 8 < f_1A < 10 and 0.2 < f_01A - 1 < 0.3 and share_atom > 0.9  # added: real-world
checks["rectangular T: formula = matching system, R + T = 1"] = match_dev < 1e-12 and flux_dev < 1e-12
checks["sech^2 T: Landau-Lifshitz formula = ODE integration"] = ode_dev < 1e-9
checks["split-operator: norm conserved"] = np.max(np.abs(norm_split - 1)) < 1e-10
checks["split-operator: order 2 in dt (smooth barrier)"] = bool(np.allclose(p_split, 2, atol=0.05))
checks["packet T = momentum-averaged T (Richardson, 1e-7)"] = abs(T_rich - T_avg_sech) < 1e-7
checks["CN: unitary"] = cn_norm < 1e-10
checks["CN: T independent of dt"] = cn_dt_indep < 1e-9
checks["CN: order 2 in h (cell-averaged step) and in dt"] = bool(np.allclose(p_cn_h, 2, atol=0.1) and np.allclose(p_cn_dt, 2, atol=0.1))
checks["one-shot T(E) spectroscopy"] = spec["sech"][2] < 1e-3 and spec["rect"][2] < 1e-2
''')

OUTPUT = B.save("notebooks/02_time_dependent_qm/TD-03_barrier_scattering.ipynb")
