"""Builder for TD-06: Driven Two-Level Quantum System."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("TD-06", "Driven Two-Level System: Rabi Oscillations and the Rotating-Wave Approximation", module=2, week=6)
md, code = B.md, B.code

header(B, [
    ("Physical problem", r"Two-level atom driven by $H(t)=\tfrac{\hbar\omega_0}{2}\sigma_z+\hbar\Omega\cos(\omega t)\,\sigma_x$"),
    ("Analytical methods", "Rotating frame, rotating-wave approximation (RWA), Rabi formula, Floquet theory, Bloch–Siegert shift"),
    ("Numerical methods", "Piecewise matrix exponentials (midpoint and 4th-order Magnus), `solve_ivp` (RK45/DOP853) with tolerance study, Floquet quasi-energies"),
    ("Prerequisites", "TD-01 (time evolution, unitarity); Pauli matrices (SP-01 helpful but not required)"),
    ("Packages", "`numpy`, `scipy` (`integrate.solve_ivp`, `optimize`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 20 s"),
], ["Exact 2×2 exponentials", "Magnus integrator", "Adaptive Runge–Kutta", "Floquet analysis"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** the rotating-wave approximation and the Rabi formula $P=\frac{\Omega^2}{\Omega^2+\Delta^2}\sin^2\!\big(\tfrac12\sqrt{\Omega^2+\Delta^2}\,t\big)$.
2. **Integrate** the full time-dependent Schrödinger equation with structure-preserving (unitary) piecewise exponentials, and measure their order of convergence.
3. **Assess** general-purpose adaptive integrators (`solve_ivp`): accuracy versus tolerance, cost, and loss of unitarity.
4. **Quantify** the validity of the RWA: the error grows like $\Omega/\omega_0$.
5. **Compute** the Bloch–Siegert shift of the resonance, $\delta\omega\approx\Omega^2/4\omega_0$, from Floquet quasi-energies.
""")

md(r"""
## 2. Physical background

The two-level system is the simplest quantum system with nontrivial dynamics. It describes an atom driven near one transition by a laser, a spin-½ in
magnetic resonance (NMR, ESR), and a superconducting or trapped-ion **qubit** controlled by microwave or laser pulses. In each case a static splitting
$\hbar\omega_0$ is coupled to an oscillating field. Near resonance the population oscillates between the two levels: these are **Rabi oscillations** (Rabi, 1937).

Most of quantum control rests on one approximation, the **rotating-wave approximation**. A linearly polarized drive $\cos\omega t$ is the sum of two
counter-rotating components. Only the co-rotating one is near resonance, and the other is dropped. The RWA is excellent for weak driving ($\Omega\ll\omega_0$), as in
optical transitions. It fails at strong driving, which is now routinely reached in superconducting circuits. The first correction is the **Bloch–Siegert shift** (Bloch and Siegert, 1940).

**Questions investigated**

1. How accurate is the Rabi formula, and when does it fail?
2. Which numerical integrator should be used for unitary dynamics?
3. Where exactly is the resonance at strong driving?
""")

md(r"""
## 3. Mathematical formulation

In the basis $\{|e\rangle,|g\rangle\}$ with $\sigma_z=\mathrm{diag}(1,-1)$:

$$
i\hbar\frac{d}{dt}\begin{pmatrix}c_e\\c_g\end{pmatrix}=\hbar\begin{pmatrix}\omega_0/2 & \Omega\cos\omega t\\ \Omega\cos\omega t & -\omega_0/2\end{pmatrix}\begin{pmatrix}c_e\\c_g\end{pmatrix},
\qquad c_e(0)=0,\ c_g(0)=1.
$$

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$ | unit | 1 |
| $\omega_0$ | transition frequency (unit of frequency) | 1 |
| $\Omega$ | Rabi frequency (coupling strength) | 0.01 … 0.4 |
| $\omega$, $\Delta=\omega-\omega_0$ | drive frequency, detuning | varied |
| $P(t)=|c_e(t)|^2$ | excited-state population | computed |
""")

code(STANDARD_IMPORTS + r'''
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

W0 = 1.0
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Rotating frame and RWA

Write $c_e=\tilde c_e\,e^{-i\omega t/2}$ and $c_g=\tilde c_g\,e^{+i\omega t/2}$, and use $\cos\omega t=\tfrac12(e^{i\omega t}+e^{-i\omega t})$. Then

$$
i\frac{d}{dt}\begin{pmatrix}\tilde c_e\\ \tilde c_g\end{pmatrix}=\begin{pmatrix}-\Delta/2 & \tfrac\Omega2(1+e^{2i\omega t})\\ \tfrac\Omega2(1+e^{-2i\omega t}) & \Delta/2\end{pmatrix}\begin{pmatrix}\tilde c_e\\ \tilde c_g\end{pmatrix}.
$$

The terms $e^{\pm2i\omega t}$ oscillate fast compared with the slow dynamics (rates $\Omega,\Delta\ll\omega$) and average out. Dropping them is the **RWA**. The remaining
Hamiltonian $H_\text{RWA}=-\tfrac\Delta2\sigma_z+\tfrac\Omega2\sigma_x$ is time independent, with eigenvalues $\pm\tfrac12\Omega_R$, where $\Omega_R=\sqrt{\Omega^2+\Delta^2}$ is the generalized Rabi frequency. Its solution is

$$
\tilde c_e=-i\frac{\Omega}{\Omega_R}\sin\frac{\Omega_Rt}{2},\qquad \tilde c_g=\cos\frac{\Omega_Rt}{2}-i\frac{\Delta}{\Omega_R}\sin\frac{\Omega_Rt}{2},
\qquad P(t)=\frac{\Omega^2}{\Omega_R^2}\sin^2\frac{\Omega_Rt}{2}.
$$

### 4.2 Beyond the RWA: Bloch–Siegert shift and Floquet theory

The counter-rotating term couples $|g\rangle$ to $|e\rangle$ with energy denominator $\omega_0+\omega\approx2\omega_0$. In second-order perturbation theory it pushes the levels
apart by $2\cdot(\Omega/2)^2/(2\omega_0)$, so the resonance moves to

$$
\omega_\text{res}\approx\omega_0+\frac{\Omega^2}{4\omega_0}.
$$

Because $H(t+T)=H(t)$ with $T=2\pi/\omega$, Floquet's theorem gives solutions $e^{-i\varepsilon t}u(t)$ with periodic $u$. The **quasi-energies** $\varepsilon$ (defined modulo $\omega$) are the
eigenphases of the one-period propagator, $U(T)\,v=e^{-i\varepsilon T}v$. Resonance is the **avoided crossing** of the dressed levels $|e,n\rangle$ and $|g,n+1\rangle$. At the crossing the
quasi-energy splitting is minimal and equals the Rabi frequency. This definition does not depend on the time origin; populations sampled at times $t=nT$ do (see §5.5).
""")

code(r'''
t_s, D_s, Om_s = smp.symbols("t Delta Omega", positive=True)
R_s = smp.sqrt(Om_s**2 + D_s**2)
ce = -smp.I * Om_s / R_s * smp.sin(R_s * t_s / 2)
cg = smp.cos(R_s * t_s / 2) - smp.I * D_s / R_s * smp.sin(R_s * t_s / 2)
res1 = smp.simplify(smp.I * smp.diff(ce, t_s) - (-D_s / 2 * ce + Om_s / 2 * cg))
res2 = smp.simplify(smp.I * smp.diff(cg, t_s) - (Om_s / 2 * ce + D_s / 2 * cg))
norm = smp.simplify(smp.expand(ce * smp.conjugate(ce) + cg * smp.conjugate(cg)))
P_sym = smp.simplify(smp.expand(ce * smp.conjugate(ce)))
print("residuals of the RWA equations:", res1, res2, "| norm:", norm)
print("P(t) =", P_sym)
assert res1 == 0 and res2 == 0 and norm == 1


def P_rwa(t, Om, Delta):
    R = np.sqrt(Om**2 + Delta**2)
    return Om**2 / R**2 * np.sin(R * t / 2)**2
''')

md(r"""
## 5. Numerical methods

### 5.1 Unitary piecewise exponentials

For a $2\times2$ Hermitian matrix $H=a_0+\mathbf a\cdot\boldsymbol\sigma$ the exponential is known in closed form:

$$
e^{-iH\tau}=e^{-ia_0\tau}\Big[\cos(|\mathbf a|\tau)-i\sin(|\mathbf a|\tau)\,\hat{\mathbf a}\cdot\boldsymbol\sigma\Big].
$$

* **Exponential midpoint rule** (order 2): $U_{k+1}=e^{-iH(t_k+\tau/2)\tau}U_k$.
* **Fourth-order Magnus** (Blanes et al., 2009): with $H_{1,2}=H(t_k+(\tfrac12\mp\tfrac{\sqrt3}{6})\tau)$,
$H_\text{eff}=\tfrac12(H_1+H_2)+\tfrac{i\sqrt3}{12}\tau[H_1,H_2]$ and $U_{k+1}=e^{-iH_\text{eff}\tau}U_k$.

Both schemes are **exactly unitary** at every step because each factor is the exponential of a Hermitian matrix.
""")

code(r'''
def expm_pauli(ax, ay, az, tau):
    """Vectorized exp(-i tau (ax sx + ay sy + az sz)); returns array (..., 2, 2)."""
    ax, ay, az = np.broadcast_arrays(np.asarray(ax, float), np.asarray(ay, float), np.asarray(az, float))
    a = np.sqrt(ax**2 + ay**2 + az**2)
    c, s = np.cos(a * tau), np.where(a > 0, np.sin(a * tau) / np.where(a > 0, a, 1), tau)
    U = np.empty(ax.shape + (2, 2), complex)
    U[..., 0, 0] = c - 1j * s * az
    U[..., 1, 1] = c + 1j * s * az
    U[..., 0, 1] = -1j * s * (ax - 1j * ay)
    U[..., 1, 0] = -1j * s * (ax + 1j * ay)
    return U


def step_matrices(Om, w, t_end, n, scheme="magnus4"):
    tau = t_end / n
    tk = tau * np.arange(n)
    az = 0.5 * W0
    if scheme == "midpoint":
        return expm_pauli(Om * np.cos(w * (tk + tau / 2)), 0.0, az, tau)
    g = np.sqrt(3) / 6
    a1, a2 = Om * np.cos(w * (tk + (0.5 - g) * tau)), Om * np.cos(w * (tk + (0.5 + g) * tau))
    # [H1, H2] = az (a2 - a1) [sz, sx] = 2i az (a2 - a1) sy  ->  H_eff has a sigma_y part
    return expm_pauli(0.5 * (a1 + a2), -np.sqrt(3) / 6 * tau * az * (a2 - a1), az, tau)


def propagate(Om, w, t_end, n, scheme="magnus4", every=1, psi0=(0, 1)):
    Us = step_matrices(Om, w, t_end, n, scheme)
    psi = np.array(psi0, complex)
    out = [psi.copy()]
    for k in range(n):
        psi = Us[k] @ psi
        if (k + 1) % every == 0:
            out.append(psi.copy())
    return np.arange(len(out)) * every * t_end / n, np.array(out)


def one_period(Om, w, n=400):
    U = I2.copy()
    for Uk in step_matrices(Om, w, 2 * np.pi / w, n):
        U = Uk @ U
    return U


Om_t, w_t, T_t = 0.3, 1.0, 50.0
_, ref = propagate(Om_t, w_t, T_t, 64000, every=64000)
print(f"{'n steps':>8} {'midpoint err':>14} {'Magnus-4 err':>14}")
conv = {}
for n in [500, 1000, 2000, 4000]:
    e_mid = np.max(np.abs(propagate(Om_t, w_t, T_t, n, "midpoint", every=n)[1][-1] - ref[-1]))
    e_m4 = np.max(np.abs(propagate(Om_t, w_t, T_t, n, every=n)[1][-1] - ref[-1]))
    conv[n] = (e_mid, e_m4)
    print(f"{n:>8} {e_mid:>14.3e} {e_m4:>14.3e}")
order_mid = np.log2(conv[2000][0] / conv[4000][0])
order_m4 = np.log2(conv[1000][1] / conv[2000][1])
U_T = one_period(Om_t, w_t)
unit_dev = np.max(np.abs(U_T.conj().T @ U_T - I2))
print(f"observed orders: midpoint {order_mid:.2f}, Magnus {order_m4:.2f};  ||U^dag U - 1|| after one period = {unit_dev:.1e}")
assert abs(order_mid - 2) < 0.1 and abs(order_m4 - 4) < 0.2 and unit_dev < 1e-13
''')

md(r"""
### 5.2 General-purpose adaptive integrators

`solve_ivp` integrates $\dot{\mathbf c}=-iH(t)\mathbf c$ as a generic ODE (complex vectors are supported). We vary the relative tolerance and record the error against the Magnus
reference, the number of right-hand-side evaluations, and the drift of the norm.
""")

code(r'''
def rhs(t, c, Om, w):
    h = Om * np.cos(w * t)
    return -1j * np.array([0.5 * W0 * c[0] + h * c[1], h * c[0] - 0.5 * W0 * c[1]])


print(f"{'method':>7} {'rtol':>8} {'error':>10} {'|norm-1|':>10} {'nfev':>7}")
ivp = {}
for method in ["RK45", "DOP853"]:
    for rtol in [1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
        sol = solve_ivp(rhs, (0, T_t), np.array([0, 1], complex), method=method, rtol=rtol, atol=rtol * 1e-2, args=(Om_t, w_t))
        err = np.max(np.abs(sol.y[:, -1] - ref[-1]))
        ndev = abs(np.linalg.norm(sol.y[:, -1]) - 1)
        ivp[(method, rtol)] = (err, ndev, sol.nfev)
        print(f"{method:>7} {rtol:>8.0e} {err:>10.2e} {ndev:>10.2e} {sol.nfev:>7d}")
n_m4 = 2000
print(f"Magnus-4 with {n_m4} steps: error {conv[n_m4][1]:.2e}, |norm-1| ~ 1e-15, 2 Hamiltonian evaluations per step = {2 * n_m4}")
assert ivp[("DOP853", 1e-10)][0] < 1e-7 and ivp[("RK45", 1e-4)][1] > 1e-6
''')

md(r"""
**Observations.** The adaptive integrators converge as the tolerance is tightened, and DOP853 is much cheaper than RK45 at high accuracy. But they are **not unitary**: the
norm drifts by an amount comparable to the error. For long simulations, or for many-qubit gate sequences, this drift accumulates. The structure-preserving Magnus scheme is
exactly unitary. Over this short window DOP853 needs fewer Hamiltonian evaluations for $10^{-8}$ accuracy (about 1200, compared with about 3500 for Magnus-4), but its
error is not norm-preserving and grows with the simulated time. Magnus errors are pure phase errors.

### 5.3 RWA versus the full Hamiltonian
""")

code(r'''
rwa_err = {}
for Om in [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]:
    t_end = 2 * np.pi / Om
    n = int(t_end / (2 * np.pi / W0) * 100)
    ts, cs = propagate(Om, W0, t_end, n, every=10)
    rwa_err[Om] = np.max(np.abs(np.abs(cs[:, 0])**2 - P_rwa(ts, Om, 0.0)))
    print(f"Omega/omega0 = {Om:5.2f}: max_t |P_full - P_RWA| over one Rabi period = {rwa_err[Om]:.3e}  (ratio to Omega: {rwa_err[Om] / Om:.3f})")
Oms = np.array(sorted(rwa_err))
slope_rwa = np.polyfit(np.log(Oms[:4]), np.log([rwa_err[o] for o in Oms[:4]]), 1)[0]
print(f"fitted scaling exponent (weak drive): {slope_rwa:.3f}")
assert abs(slope_rwa - 1) < 0.1 and rwa_err[0.01] < 0.01
''')

md(r"""
The RWA error grows **linearly** in $\Omega/\omega_0$. Its origin is the fast micromotion at frequency $2\omega$, driven by the counter-rotating term. The measured coefficient is $\approx\Omega/4\omega_0$.
For optical transitions ($\Omega/\omega_0\sim10^{-6}$) the RWA is essentially exact. For strongly driven superconducting qubits ($\Omega/\omega_0\sim0.1$) it is not.

### 5.4 Detuning: the Lorentzian line shape
""")

code(r'''
Om_d = 0.02
det_dev = []
for Delta in [0.0, 0.01, 0.02, 0.04]:
    R = np.sqrt(Om_d**2 + Delta**2)
    t_end = 2 * np.pi / R
    n = int(t_end / (2 * np.pi / W0) * 100)
    ts, cs = propagate(Om_d, W0 + Delta, t_end, n, every=10)
    dev = np.max(np.abs(np.abs(cs[:, 0])**2 - P_rwa(ts, Om_d, Delta)))
    det_dev.append(dev)
    print(f"Delta = {Delta:5.3f}: P_max (RWA) = {Om_d**2 / R**2:.4f}, max deviation full vs RWA = {dev:.2e}")
assert max(det_dev) < 0.03
''')

md(r"""
### 5.5 Bloch–Siegert shift from Floquet quasi-energies

**Algorithm.** For each $\Omega$, compute $U(T)$ with the Magnus scheme (400 steps per period), take the quasi-energies $\varepsilon_{1,2}=-\arg(\lambda_{1,2})/T$ and their splitting
folded into $[0,\omega/2]$, and minimize the splitting over $\omega$ with a bounded scalar optimizer. The minimum gives the dressed resonance $\omega_\text{res}$ and the splitting there.
""")

code(r'''
def quasi_split(w, Om):
    T = 2 * np.pi / w
    ev = np.linalg.eigvals(one_period(Om, w))
    d = abs(-np.angle(ev[0]) / T + np.angle(ev[1]) / T) % w
    return min(d, w - d)


bs = []
t0 = time.perf_counter()
for Om in [0.02, 0.05, 0.1, 0.2, 0.3, 0.4]:
    r = minimize_scalar(quasi_split, bounds=(W0 - Om / 2, W0 + Om / 2 + Om**2 / 2), args=(Om,), method="bounded", options={"xatol": 1e-12})
    bs.append((Om, r.x - W0, r.fun))
    print(f"Omega = {Om:4.2f}: shift = {r.x - W0:.6e}, shift / (Omega^2/4) = {(r.x - W0) / (Om**2 / 4):.5f}, min splitting / Omega = {r.fun / Om:.5f}")
bs = np.array(bs)
coef = np.polyfit(bs[:, 0]**2, bs[:, 1] / bs[:, 0]**2, 1)
print(f"fit shift/Omega^2 = a + b Omega^2:  a = {coef[1]:.5f} (Bloch-Siegert: 0.25), b = {coef[0]:.4f};   {time.perf_counter() - t0:.1f} s")


def strobo_resonance(Om):
    def f(w):
        ev, V = np.linalg.eig(one_period(Om, w))
        p = abs(V[0, 0])**2
        return -2 * p * (1 - p)
    return minimize_scalar(f, bounds=(W0 - Om / 2, W0 + Om / 2), method="bounded", options={"xatol": 1e-12}).x - W0


print(f"for comparison, 'resonance' from maximal mixing of the stroboscopic (t = 0) Floquet states, Omega = 0.1: {strobo_resonance(0.1):.3e}")
assert abs(coef[1] - 0.25) < 0.005 and abs(bs[0, 2] / bs[0, 0] - 1) < 1e-3
''')

md(r"""
The minimum of the quasi-energy splitting moves to $\omega_0+\Omega^2/4\omega_0$, which confirms the Bloch–Siegert shift (fit intercept $0.250$). Negative $O(\Omega^4)$ corrections
appear at strong drive, and the minimal splitting equals the Rabi frequency $\Omega$ to leading order.

**A cautionary result.** Maximal mixing of the Floquet vectors of $U(T)$ *sampled at $t=0$* places the "resonance" at roughly $-\Omega^2/4\omega_0$, with the opposite sign. Stroboscopic
eigenvectors depend on the chosen time origin through the micromotion, which is itself of order $\Omega/\omega_0$. Only gauge-invariant quantities, such as the
quasi-energies, define the resonance unambiguously.

## 6. Comparison of numerical methods

| Method | Order | Unitary | Cost for $10^{-8}$ accuracy (here) | Remarks |
|---|---|---|---|---|
| RWA formula | — | yes | none | error $\propto\Omega/\omega_0$ |
| Exponential midpoint | 2 | exactly | ~$3\times10^5$ steps | simplest structure-preserving scheme |
| Magnus-4 | 4 | exactly | ~$2\times10^3$ steps | best choice for smooth drives |
| RK45 (`solve_ivp`) | 4(5) | no | many evaluations | norm drift ~ error |
| DOP853 (`solve_ivp`) | 8 | no | fewest evaluations | excellent for short times |
| Floquet ($U(T)$) | — | — | one period | gives the spectrum of the periodically driven problem |
""")

code(r'''
print(f"{'quantity':<44} {'value':>11}")
for name, val in [("Magnus-4 error, 2000 steps", conv[2000][1]), ("midpoint error, 2000 steps", conv[2000][0]),
                  ("DOP853 error, rtol 1e-10", ivp[("DOP853", 1e-10)][0]), ("RK45 norm drift, rtol 1e-6", ivp[("RK45", 1e-6)][1]),
                  ("RWA error, Omega = 0.01", rwa_err[0.01]), ("RWA error, Omega = 0.4", rwa_err[0.4]),
                  ("Bloch-Siegert coefficient (fit)", coef[1])]:
    print(f"{name:<44} {val:>11.3e}")
''')

md(r"""
## 7. Visualization

### 7.1 Rabi oscillations: weak and strong driving
""")

code(r'''
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, Om in zip(axs[:2], [0.05, 0.4]):
    t_end = 2 * 2 * np.pi / Om
    ts, cs = propagate(Om, W0, t_end, int(t_end * 100 / (2 * np.pi)), every=2)
    ax.plot(ts, np.abs(cs[:, 0])**2, lw=1, label="full Hamiltonian")
    ax.plot(ts, P_rwa(ts, Om, 0.0), "k--", lw=1.2, label="RWA (Rabi formula)")
    ax.set_xlabel(r"$t\,\omega_0$"); ax.set_ylabel(r"$P_e(t)$"); ax.legend(fontsize=8, loc="lower right")
    ax.set_title(rf"$\Omega/\omega_0={Om}$")
Dg = np.linspace(-0.1, 0.1, 201)
axs[2].plot(Dg / Om_d, Om_d**2 / (Om_d**2 + Dg**2), lw=2)
axs[2].set_xlabel(r"$\Delta/\Omega$"); axs[2].set_ylabel(r"$P_\max=\Omega^2/(\Omega^2+\Delta^2)$")
axs[2].set_title(r"Lorentzian resonance (power-broadened width $2\Omega$)")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 Floquet quasi-energies and the Bloch–Siegert shift
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
Om_f = 0.2
wg = np.linspace(0.6, 1.4, 161)
qe = []
for w in wg:
    ev = np.linalg.eigvals(one_period(Om_f, w))
    qe.append(np.sort(np.mod(-np.angle(ev) / (2 * np.pi / w), w)) / w)
qe = np.array(qe)
axs[0].plot(wg, np.mod(0.5 * W0 / wg, 1), "k.", ms=1.5, label="undriven")
axs[0].plot(wg, np.mod(-0.5 * W0 / wg, 1), "k.", ms=1.5)
axs[0].plot(wg, qe, "C0.", ms=3)
axs[0].set_ylim(0.2, 0.8); axs[0].legend(fontsize=8)
axs[0].set_xlabel(r"$\omega/\omega_0$"); axs[0].set_ylabel(r"$\varepsilon/\omega$ (mod 1)")
axs[0].set_title(rf"Dressed-level avoided crossing ($\Omega={Om_f}$)")
Og = np.linspace(0, 0.42, 100)
axs[1].plot(bs[:, 0], bs[:, 1], "o", label="Floquet minimum splitting")
axs[1].plot(Og, Og**2 / 4, "k--", label=r"$\Omega^2/4\omega_0$")
axs[1].set_xlabel(r"$\Omega/\omega_0$"); axs[1].set_ylabel(r"$(\omega_\mathrm{res}-\omega_0)/\omega_0$"); axs[1].legend(fontsize=8)
axs[1].set_title("Bloch-Siegert shift")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Interactive exploration (optional)
""")

code(r'''
def explore(Om=0.1, Delta=0.0):
    t_end = 4 * np.pi / np.sqrt(Om**2 + Delta**2)
    ts, cs = propagate(Om, W0 + Delta, t_end, int(t_end * 60 / (2 * np.pi)), every=2)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(ts, np.abs(cs[:, 0])**2, lw=1); ax.plot(ts, P_rwa(ts, Om, Delta), "k--")
    ax.set_xlabel("t"); ax.set_ylabel("P_e")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, Om=widgets.FloatSlider(value=0.1, min=0.01, max=0.6, step=0.01),
                     Delta=widgets.FloatSlider(value=0.0, min=-0.3, max=0.3, step=0.01))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: driving a qubit

A two-level system $H=\frac{\omega_0}2\sigma_z+\Omega\cos(\omega_0t+\Delta t)\,\sigma_x$ started in the lower state. The exact evolution is compared with the rotating-wave approximation (RWA). Parameters: drive strength $\Omega/\omega_0$, detuning $\Delta/\Omega$, pulse length and drive phase.

**Experiments:** (1) Raise $\Omega/\omega_0$ until the RWA curve misses the exact one by 10 %. (2) What limits the maximal excitation when $\Delta=\Omega$? (3) For a strong drive, does the drive phase matter? Should it in the RWA?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def drive_exact(ratio, delta, periods, phase=0.0, per_cycle=60):
    """Excited-state population; time in Rabi periods; omega0 = 1, Omega = ratio, detuning = delta*ratio. Midpoint propagator."""
    T = periods * 2 * np.pi / ratio; wd = 1 + delta * ratio
    n = int(np.ceil(T / (2 * np.pi) * per_cycle * max(1, wd))); dt = T / n
    a, b = 0j, 1 + 0j; P = np.empty(n + 1); P[0] = 0
    f = ratio * np.cos(wd * (np.arange(n) + 0.5) * dt + phase)
    nrm = np.sqrt(0.25 + f**2); c, s = np.cos(nrm * dt), np.sin(nrm * dt) / nrm
    for j in range(n):
        a, b = (c[j] - 0.5j * s[j]) * a - 1j * f[j] * s[j] * b, (c[j] + 0.5j * s[j]) * b - 1j * f[j] * s[j] * a
        P[j + 1] = abs(a) ** 2
    return np.linspace(0, periods, n + 1), P

def lab_driven_qubit(ratio=0.1, delta=0.0, periods=2.0, phase=0.0):
    t, P = drive_exact(ratio, delta, periods, phase)
    W = np.sqrt(1 + delta**2); rwa = np.sin(np.pi * W * t) ** 2 / W**2
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(t, P, lw=1.2, label="exact"); ax.plot(t, rwa, "k--", lw=1, label="RWA (Rabi formula)")
    ax.set(xlabel="time (Rabi periods $2\\pi/\\Omega$)", ylabel="$P_e$", ylim=(-0.02, 1.05), title=f"$\\Omega/\\omega_0={ratio:.3g}$, $\\Delta/\\Omega={delta:g}$"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
    print(f"largest deviation from the RWA: {np.abs(P - rwa).max():.3f}; maximal excitation {P.max():.3f} (RWA {1 / W**2:.3f})")

try:
    import ipywidgets as widgets
    widgets.interact(lab_driven_qubit, ratio=widgets.FloatLogSlider(value=0.1, base=10, min=-2, max=0, step=0.05, continuous_update=False),
                     delta=widgets.FloatSlider(value=0, min=-3, max=3, step=0.05, continuous_update=False),
                     periods=widgets.FloatSlider(value=2, min=0.5, max=5, step=0.25, continuous_update=False),
                     phase=widgets.FloatSlider(value=0, min=0, max=6.28, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_driven_qubit()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Resonance and power broadening.** The Lorentzian $P_\max(\Delta)=\Omega^2/(\Omega^2+\Delta^2)$ has width $2\Omega$. A stronger drive excites the transition over a wider frequency range
(*power broadening*), at the cost of selectivity. A $\pi$-pulse ($\Omega t=\pi$ on resonance) inverts the population and is the basic single-qubit NOT gate.

**Dressed states.** In the Floquet picture the drive "dresses" the atom. The levels $|e,n\rangle$ and $|g,n+1\rangle$ (with $n$ drive quanta) cross at $\omega=\omega_0$ and repel each other by $\Omega$.
Rabi oscillations are the beating between the two dressed states. The counter-rotating term couples to dressed states that are $2\omega$ away, so it shifts the crossing by $\Omega^2/4\omega_0$.

**Integrators for quantum dynamics.** Respecting the structure (unitarity) of the problem matters more than formal order. Magnus integrators are the standard in
quantum control, where gate fidelities of $1-10^{-4}$ must be predicted reliably.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: a $\pi$ pulse that forgives errors

**Problem.** A 5 GHz superconducting qubit is flipped by a 20 ns microwave $\pi$ pulse, so $\Omega/2\pi=25$ MHz. (a) How large is the error of the rotating-wave approximation? (b) The pulse amplitude drifts by a few per cent: which range of amplitudes keeps the flip probability above 99 %? (c) Can a smarter pulse sequence
widen this range?

**Method.** (a) Integrate the full laboratory-frame Hamiltonian. (b) In the RWA an amplitude error $\epsilon$ gives $P=\cos^2(\pi\epsilon/2)$. (c) Replace the pulse by Levitt and Freeman's (1979) composite pulse from NMR, $90^\circ_x\,180^\circ_y\,90^\circ_x$, and compute the product of the three rotations. Its error is of *fourth* order in $\epsilon$.
""")

code(r'''
from scipy.optimize import brentq

f_q, t_pi = 5.0e9, 20e-9
ratio_q = 1 / (2 * t_pi) / f_q                                     # Omega/omega_0
t_lab, P_lab = drive_exact(ratio_q, 0.0, 0.5, per_cycle=200)
rwa_error = 1 - P_lab[-1]
print(f"(a) Omega/omega_0 = {ratio_q:.4f}; pi pulse in the laboratory frame: P = {P_lab[-1]:.6f}, error {rwa_error:.1e}")

def rotation(theta, axis):
    s_ax = {"x": np.array([[0, 1], [1, 0]]), "y": np.array([[0, -1j], [1j, 0]])}[axis]
    return np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * s_ax

def flip_probability(eps, sequence):
    """Flip probability if every rotation angle is wrong by the factor 1 + eps (pulses applied left to right)."""
    U = np.eye(2)
    for deg, axis in sequence:
        U = rotation(np.radians(deg) * (1 + eps), axis) @ U
    return abs(U[1, 0]) ** 2

seq_simple, seq_levitt = [(180, "x")], [(90, "x"), (180, "y"), (90, "x")]
print("(b,c) amplitude error    simple pi pulse    composite 90x-180y-90x")
for ep in (0.0, 0.02, 0.05, 0.10, 0.20):
    print(f"        {100 * ep:4.0f} %            {flip_probability(ep, seq_simple):.6f}           {flip_probability(ep, seq_levitt):.6f}")
tol_simple = brentq(lambda ep: flip_probability(ep, seq_simple) - 0.99, 1e-3, 0.5)
tol_levitt = brentq(lambda ep: flip_probability(ep, seq_levitt) - 0.99, 1e-3, 0.45)
order_err = [np.log2((1 - flip_probability(0.1, q_seq)) / (1 - flip_probability(0.05, q_seq))) for q_seq in (seq_simple, seq_levitt)]
print(f"P > 99 % for amplitude errors up to {100 * tol_simple:.1f} % (simple) and {100 * tol_levitt:.1f} % (composite)")
print(f"order of the error in eps: {order_err[0]:.2f} and {order_err[1]:.2f}")
''')

md(r"""
**Conclusion.** For $\Omega/\omega_0=0.5$ % the counter-rotating term hardly matters, so designing pulses in the rotating frame is safe. A simple $\pi$ pulse tolerates an amplitude error of about 6 %. The composite pulse tolerates three times more, because the errors of the outer pulses cancel to leading order. It costs twice the time, during which the qubit
also relaxes (ADV-07). Composite pulses were invented to cope with inhomogeneous fields in NMR magnets, and are now a standard tool in quantum computing.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does the RWA fail for $\Omega\sim\omega_0$? Which experimental systems are in this regime?
2. What pulse duration produces a $\pi/2$-pulse? What state results from $|g\rangle$?
3. Is the time-averaged excited population at resonance exactly $1/2$ in the full model? Use the Floquet picture to argue.

### B. Guided mathematical exercises
4. Derive the rotating-frame Hamiltonian, including the counter-rotating terms.
5. Derive the Bloch–Siegert shift with second-order perturbation theory in the dressed-state (Floquet) basis.
6. Verify the closed-form 2×2 exponential by squaring $\hat{\mathbf a}\cdot\boldsymbol\sigma$.

### C. Programming exercises
7. Implement a sixth-order Magnus or a commutator-free scheme and confirm its order.
8. Apply a Gaussian pulse envelope $\Omega(t)$ and show that the transferred population depends on the pulse area $\int\Omega\,dt$ (area theorem, valid in the RWA).

### D. Numerical investigation
9. For $\Omega/\omega_0=0.5$ and $1$, find the resonance and compare with $\Omega^2/4\omega_0$. Where does perturbation theory break down?
10. Plot the norm drift of RK45 over $10^3$ Rabi periods and compare it with Magnus.

### E. Independent problem
11. **Multiphoton resonances.** Look for resonances near $\omega=\omega_0/3$ (three-photon) in the quasi-energy spectrum, and determine how the minimal splitting scales with $\Omega$.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.3–§5.5 with a $\sigma_y$ drive instead of $\sigma_x$. Which results change?

### Level 2 — Independent investigation: π-pulses and Ramsey fringes
Implement a Ramsey sequence ($\pi/2$ pulse, free evolution for time $\tau$, $\pi/2$ pulse) and plot the final population against detuning and $\tau$. Show how the fringe spacing $2\pi/\tau$
gives a frequency measurement whose resolution exceeds that of a single Rabi pulse. Analyse the effect of the counter-rotating terms on the fringe position.

### Level 3 — Research question: Landau–Zener sweeps
*Hypothesis:* "For $H(t)=\tfrac{vt}{2}\sigma_z+\tfrac{\Delta}{2}\sigma_x$, swept from $t=-\infty$ to $+\infty$, the probability of staying in the diabatic state is $P=\exp(-\pi\Delta^2/2\hbar v)$. For
finite sweep windows and repeated sweeps, Stückelberg interference produces oscillations around this value."

Verify the Landau–Zener formula numerically with Magnus integration. Quantify the finite-window corrections, and explore double-passage interference (Shevchenko, Ashhab and Nori, 2010).
""")

md(r"""
## 11. References

### Foundational
1. I. I. Rabi, "Space quantization in a gyrating magnetic field", *Phys. Rev.* **51**, 652 (1937).
2. F. Bloch and A. Siegert, "Magnetic resonance for nonrotating fields", *Phys. Rev.* **57**, 522 (1940).
3. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 3rd ed., Cambridge University Press (2020), §5.5 (time-dependent two-state problems).
4. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), ch. 11.

### Further reading (optional)
5. J. H. Shirley, "Solution of the Schrödinger equation with a Hamiltonian periodic in time", *Phys. Rev.* **138**, B979 (1965).
6. S. Blanes, F. Casas, J. A. Oteo and J. Ros, "The Magnus expansion and some of its applications", *Phys. Rep.* **470**, 151 (2009).
7. S. N. Shevchenko, S. Ashhab and F. Nori, "Landau–Zener–Stückelberg interferometry", *Phys. Rep.* **492**, 1 (2010).
""")

self_test_cell(B, r'''
checks["real problem: composite pi pulse (error order 2 -> 4, wider tolerance)"] = rwa_error < 1e-3 and abs(order_err[0] - 2) < 0.1 and abs(order_err[1] - 4) < 0.15 and tol_levitt > 2.5 * tol_simple  # added: real-world
checks["SymPy: Rabi amplitudes solve the RWA equations"] = res1 == 0 and res2 == 0 and norm == 1
checks["midpoint order 2"] = abs(order_mid - 2) < 0.1
checks["Magnus order 4"] = abs(order_m4 - 4) < 0.2
checks["unitarity of piecewise exponentials"] = unit_dev < 1e-13
checks["solve_ivp DOP853 accurate at tight tolerance"] = ivp[("DOP853", 1e-10)][0] < 1e-7
checks["solve_ivp loses norm at loose tolerance"] = ivp[("RK45", 1e-4)][1] > 1e-6
checks["RWA agrees for weak drive (< 1e-2)"] = rwa_err[0.01] < 0.01
checks["RWA error scales linearly in Omega"] = abs(slope_rwa - 1) < 0.1
checks["detuned Rabi formula reproduced"] = max(det_dev) < 0.03
checks["Bloch-Siegert coefficient 1/4"] = abs(coef[1] - 0.25) < 0.005
checks["minimal quasi-energy splitting = Omega (weak drive)"] = abs(bs[0, 2] / bs[0, 0] - 1) < 1e-3
''')

OUTPUT = B.save("notebooks/02_time_dependent_qm/TD-06_driven_two_level_system.ipynb")
