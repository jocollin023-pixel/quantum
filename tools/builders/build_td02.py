"""Builder for TD-02: Wave Packet in a Harmonic Oscillator."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("TD-02", "Wave Packet in a Harmonic Oscillator", module=2, week=5)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Displaced (coherent) and squeezed Gaussian packets in a harmonic trap"),
    ("Analytical methods", "Eigenstate expansion; coherent states and Poisson statistics; squeezed vacuum; Ehrenfest theorem (exact for quadratic Hamiltonians)"),
    ("Numerical methods", "Eigenbasis propagation · matrix exponential (`expm`, `expm_multiply`) of the FD Hamiltonian · split-operator FFT (Strang splitting) and its exact equivalence to velocity Verlet for the centroid"),
    ("Prerequisites", "QM-03 (oscillator, ladder operators, Hermite functions), TD-01 (FFT propagation, stability)"),
    ("Packages", "`numpy`, `scipy` (incl. `scipy.linalg.expm`, `scipy.sparse.linalg.expm_multiply`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 300 MB RAM, runs in well under a minute"),
], ["Eigenbasis expansion", "Matrix exponential (dense and Krylov)", "Split-operator FFT", "Verification via Ehrenfest and Verlet"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Expand** a wave packet in oscillator eigenstates and propagate it exactly. Recognize the Poisson statistics of coherent states and the even-only statistics of squeezed states.
2. **Explain** why the centroid of *any* packet in a harmonic trap moves classically (Ehrenfest), and why coherent states keep their shape while squeezed states breathe at $2\omega$.
3. **Propagate** with the matrix exponential, dense (`expm`) and Krylov (`expm_multiply`), and verify unitarity.
4. **Implement** the split-operator FFT method and prove that, for a quadratic potential, its centroid follows the classical velocity-Verlet map *exactly*. Its error is then a frequency shift $\omega_\text{eff}-\omega\approx\omega^3\Delta t^2/24$.
5. **Compare** the accuracy, cost and generality of the three propagators.
""")

md(r"""
## 2. Physical background

The harmonic trap is the workhorse of quantum technology: ions in Paul traps, atoms in optical tweezers, vibrational modes of
molecules and mechanical resonators, and single modes of the electromagnetic field. In all of these, **coherent states**
(displaced ground states) are the "most classical" states: their centre oscillates like a classical particle and their shape is
unchanged. **Squeezed states** have a position or momentum uncertainty below the ground-state value. They are used to beat the
standard quantum limit, for example in gravitational-wave detectors.

**Questions investigated**

1. How is a displaced Gaussian composed of oscillator eigenstates, and how does it evolve?
2. What happens to a Gaussian that is too narrow or too wide for the trap?
3. Which propagator is most accurate and efficient, and how do its errors show up physically?
""")

md(r"""
## 3. Mathematical formulation

$$
i\hbar\partial_t\psi = \Big[-\frac{\hbar^2}{2m}\partial_x^2 + \frac12m\omega^2x^2\Big]\psi,\qquad E_n = \hbar\omega\big(n+\tfrac12\big),\qquad
\varphi_n(x)=\frac{1}{\sqrt{2^nn!}}\Big(\frac{m\omega}{\pi\hbar}\Big)^{1/4}H_n(\xi)e^{-\xi^2/2},\ \ \xi = x\sqrt{m\omega/\hbar}.
$$

Initial states (units $\hbar = m = \omega = 1$, oscillator length $\ell=\sqrt{\hbar/m\omega}=1$):

* **Coherent state:** $\psi(x,0) = \pi^{-1/4}\exp[-(x-x_0)^2/2 + ip_0x]$, the ground state displaced to $(x_0,p_0)$.
* **Squeezed vacuum:** $\psi(x,0) = (2\pi\sigma_0^2)^{-1/4}e^{-x^2/4\sigma_0^2}$ with $\sigma_0\ne1/\sqrt2$, a Gaussian of the "wrong" width.

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar,m,\omega$ | units | 1 |
| $x_0, p_0$ | displacement of the coherent state | 3, 1 |
| $\sigma_0$ | width of the squeezed state | 0.35 (ground state: $1/\sqrt2\approx0.707$) |
| $L$, $N$ | FFT box and grid | 32, 384 (the box must contain all 80 basis functions: turning point $\sqrt{2n+1}\approx12.6$) |
| $T = 2\pi/\omega$ | classical period | $2\pi$ |
""")

code(STANDARD_IMPORTS + r'''
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply
from math import lgamma

HBAR = MASS = OMEGA = 1.0
X0, P0, SIG_SQ = 3.0, 1.0, 0.35
L_BOX, N_GRID = 32.0, 384
DX = L_BOX / N_GRID
x = -L_BOX / 2 + DX * np.arange(N_GRID)
k = 2 * np.pi * np.fft.fftfreq(N_GRID, DX)
V = 0.5 * MASS * OMEGA**2 * x**2
T_PER = 2 * np.pi / OMEGA
print(f"numpy {np.__version__} | scipy {scipy.__version__}")
print(f"dx = {DX:.4f}, Nyquist k = {np.pi / DX:.1f}; coherent state needs |k| up to about |p0| + 5 = {abs(P0) + 5:.0f}")

# SI example: a 87Rb atom in a trap of 100 Hz
m_rb = 86.909180 * constants.atomic_mass
w_si = 2 * np.pi * 100.0
print(f"87Rb, omega = 2 pi x 100 Hz: oscillator length {np.sqrt(constants.hbar / (m_rb * w_si)) * 1e6:.2f} um, "
      f"period {2 * np.pi / w_si * 1e3:.0f} ms, hbar omega / k_B = {constants.hbar * w_si / constants.k * 1e9:.2f} nK")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Eigenstate expansion

Any initial state evolves as $\psi(x,t) = \sum_nc_n\varphi_n(x)e^{-iE_nt/\hbar}$ with $c_n = \langle\varphi_n|\psi(0)\rangle$. Since $E_n$ are equally spaced, every
state is periodic up to a global phase: $\psi(x,T) = e^{-i\omega T/2}\psi(x,0) = -\psi(x,0)$. The sign is the zero-point energy, made visible as a phase.

### 4.2 Coherent states

The displaced ground state is an eigenstate of the annihilation operator, $\hat a|\alpha\rangle = \alpha|\alpha\rangle$ with $\alpha = (x_0+ip_0)/\sqrt2$ (in units of $\ell$
and $\hbar/\ell$). Its coefficients are

$$
c_n = e^{+ix_0p_0/2}\;e^{-|\alpha|^2/2}\frac{\alpha^n}{\sqrt{n!}},\qquad |c_n|^2 = e^{-\bar n}\frac{\bar n^n}{n!},\quad \bar n = |\alpha|^2 ,
$$

a **Poisson distribution** (the prefactor is the phase that comes with our choice $e^{ip_0x}$). Time evolution maps $\alpha\to\alpha e^{-i\omega t}$: the state remains
coherent, its centre follows the classical orbit and its shape never changes.

### 4.3 Squeezed vacuum

A centred Gaussian of width $\sigma_0 = e^{-r}/\sqrt2$ contains only even $n$:

$$
|c_{2m}|^2 = \frac{1}{\cosh r}\,\frac{(2m)!}{4^m(m!)^2}\,\tanh^{2m}r .
$$

Its width oscillates at **twice** the trap frequency between $\sigma_0$ and $1/(2\sigma_0)$:

$$
\sigma_x^2(t) = \sigma_0^2\cos^2\omega t + \frac{\hbar^2}{4m^2\omega^2\sigma_0^2}\sin^2\omega t .
$$

### 4.4 Ehrenfest theorem, exact for quadratic potentials

$\frac{d}{dt}\langle x\rangle = \langle p\rangle/m$ and $\frac{d}{dt}\langle p\rangle = -\langle V'(x)\rangle = -m\omega^2\langle x\rangle$, because $V'$ is linear. The centroid of **every** state obeys the
classical equations: $\langle x\rangle(t) = x_0\cos\omega t + \frac{p_0}{m\omega}\sin\omega t$. Higher moments obey closed linear equations too, which gives the width formula above.
""")

code(r'''
# SymPy: width formula from the closed Heisenberg equations for <x^2>, <p^2>, <xp+px>/2
t_, s0, w_, hb, m_ = smp.symbols("t sigma_0 omega hbar m", positive=True)
X2, P2, C = smp.Function("X2")(t_), smp.Function("P2")(t_), smp.Function("C")(t_)
eqs = [smp.Eq(X2.diff(t_), 2 * C / m_), smp.Eq(P2.diff(t_), -2 * m_ * w_**2 * C), smp.Eq(C.diff(t_), P2 / m_ - m_ * w_**2 * X2)]
sol = smp.dsolve(eqs, [X2, P2, C], ics={X2.subs(t_, 0): s0**2, P2.subs(t_, 0): hb**2 / (4 * s0**2), C.subs(t_, 0): 0})
X2_sol = smp.simplify(sol[0].rhs)
target = s0**2 * smp.cos(w_ * t_)**2 + hb**2 / (4 * m_**2 * w_**2 * s0**2) * smp.sin(w_ * t_)**2
print("sigma_x^2(t) =", X2_sol)
width_sym_ok = smp.simplify(smp.expand_trig(X2_sol - target)) == 0
print("matches the formula of 4.3:", width_sym_ok)
assert width_sym_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 Eigenbasis propagation

**Algorithm.** (1) Generate $\varphi_0,\dots,\varphi_{n_\text{max}-1}$ on the grid with the stable recurrence
$\varphi_{n+1} = \sqrt{\tfrac{2}{n+1}}\,\xi\varphi_n - \sqrt{\tfrac{n}{n+1}}\varphi_{n-1}$ (QM-03). (2) Compute $c_n$ by quadrature; the trapezoidal rule is
spectrally accurate for smooth decaying integrands. (3) Multiply by phases and sum. The method is exact up to basis truncation and
works for any $t$ in one step. It requires the eigenstates, which are known analytically here and must be computed in general.
""")

code(r'''
N_BASIS = 80
phi = np.zeros((N_BASIS, N_GRID))
phi[0] = np.pi**-0.25 * np.exp(-x**2 / 2)
phi[1] = np.sqrt(2) * x * phi[0]
for n in range(1, N_BASIS - 1):
    phi[n + 1] = np.sqrt(2 / (n + 1)) * x * phi[n] - np.sqrt(n / (n + 1)) * phi[n - 1]
E_n = HBAR * OMEGA * (np.arange(N_BASIS) + 0.5)
ortho_err = np.max(np.abs(phi @ phi.T * DX - np.eye(N_BASIS)))

psi_coh0 = np.pi**-0.25 * np.exp(-(x - X0)**2 / 2 + 1j * P0 * x)
c_coh = phi @ psi_coh0 * DX
alpha = (X0 + 1j * P0) / np.sqrt(2)
nbar = abs(alpha)**2
c_coh_th = np.exp(1j * X0 * P0 / 2) * np.array([np.exp(-nbar / 2 + n * np.log(alpha) - 0.5 * lgamma(n + 1)) for n in range(N_BASIS)])
coh_coef_err = np.max(np.abs(c_coh - c_coh_th))

psi_sq0 = (2 * np.pi * SIG_SQ**2)**-0.25 * np.exp(-x**2 / (4 * SIG_SQ**2))
c_sq = phi @ psi_sq0 * DX
r_sq = -np.log(SIG_SQ * np.sqrt(2))
P_sq_th = np.zeros(N_BASIS)
for mm in range(N_BASIS // 2):
    P_sq_th[2 * mm] = np.exp(lgamma(2 * mm + 1) - mm * np.log(4) - 2 * lgamma(mm + 1)) * np.tanh(r_sq)**(2 * mm) / np.cosh(r_sq)
sq_coef_err = np.max(np.abs(np.abs(c_sq)**2 - P_sq_th))


def propagate_eigen(c, t):
    return (c * np.exp(-1j * E_n * t / HBAR)) @ phi


print(f"orthonormality of the grid basis: {ortho_err:.1e}")
print(f"coherent state: mean n = {nbar:.2f}, captured weight {np.sum(np.abs(c_coh)**2):.15f}, max |c_n - analytic| = {coh_coef_err:.1e}")
print(f"squeezed state: r = {r_sq:.4f}, captured weight {np.sum(np.abs(c_sq)**2):.15f}, max ||c_n|^2 - analytic| = {sq_coef_err:.1e}, "
      f"odd weight {np.sum(np.abs(c_sq[1::2])**2):.1e}")
psi_T = propagate_eigen(c_coh, T_PER)
period_phase = np.vdot(psi_coh0, psi_T) * DX
print(f"<psi(0)|psi(T)> = {period_phase.real:+.12f} {period_phase.imag:+.1e}i   (expected -1: zero-point phase)")
assert ortho_err < 1e-12 and coh_coef_err < 1e-12 and sq_coef_err < 1e-12 and abs(period_phase + 1) < 1e-12
''')

md(r"""
**Ehrenfest and breathing, checked with the exact propagator.**
""")

code(r'''
def centroid(psi):
    rho = np.abs(psi)**2 * DX
    xm = np.sum(x * rho)
    pm = np.real(np.sum(np.conj(psi) * np.fft.ifft(HBAR * k * np.fft.fft(psi))) * DX)
    sx = np.sqrt(np.sum((x - xm)**2 * rho))
    return xm, pm, sx


t_chk = np.linspace(0, 2 * T_PER, 41)
ehr_dev, shape_dev, breath_dev = 0.0, 0.0, 0.0
for t in t_chk:
    xm, pm, sx = centroid(propagate_eigen(c_coh, t))
    ehr_dev = max(ehr_dev, abs(xm - (X0 * np.cos(t) + P0 * np.sin(t))), abs(pm - (P0 * np.cos(t) - X0 * np.sin(t))))
    shape_dev = max(shape_dev, abs(sx - 1 / np.sqrt(2)))
    _, _, sx_sq = centroid(propagate_eigen(c_sq, t))
    breath_dev = max(breath_dev, abs(sx_sq - np.sqrt(SIG_SQ**2 * np.cos(t)**2 + np.sin(t)**2 / (4 * SIG_SQ**2))))
print(f"coherent state: max deviation of (<x>, <p>) from the classical orbit = {ehr_dev:.1e}; width stays 1/sqrt2 to {shape_dev:.1e}")
print(f"squeezed state: max deviation of sigma_x(t) from the breathing formula = {breath_dev:.1e}")
assert ehr_dev < 1e-10 and shape_dev < 1e-10 and breath_dev < 1e-10
''')

md(r"""
### 5.2 Matrix exponential

**Discretization.** On a Dirichlet grid the FD Hamiltonian $\mathsf H$ (QM-01) gives $\boldsymbol\psi(t) = e^{-i\mathsf Ht/\hbar}\boldsymbol\psi(0)$. Two exact ways to apply the exponential are:

* `scipy.linalg.expm`: scaling and squaring with Padé approximants, giving the dense $N\times N$ propagator at $O(N^3)$ cost. It is worthwhile when the same
  time step is applied many times.
* `scipy.sparse.linalg.expm_multiply`: computes the action $e^{A}\mathbf v$ with a truncated Taylor series and scaling, using only sparse matrix–vector products.

Both are exact for the *discretized* problem, apart from round-off and tolerances. The remaining error is the $O(h^2)$ FD
discretization. We separate the two by comparing with diagonalization of the same matrix.
""")

code(r'''
def fd_hamiltonian(N, L=L_BOX):
    h = L / (N + 1)
    xg = -L / 2 + h * np.arange(1, N + 1)
    t = HBAR**2 / (2 * MASS * h**2)
    H = sp.diags([-t * np.ones(N - 1), 2 * t + 0.5 * MASS * OMEGA**2 * xg**2, -t * np.ones(N - 1)], [-1, 0, 1], format="csc")
    return H, xg, h


N_fd = 400
H_s, x_fd, h_fd = fd_hamiltonian(N_fd)
H_d = H_s.toarray()
psi_fd0 = np.pi**-0.25 * np.exp(-(x_fd - X0)**2 / 2 + 1j * P0 * x_fd)
t_e = 1.0
U = expm(-1j * H_d * t_e / HBAR)
unitarity = np.max(np.abs(U.conj().T @ U - np.eye(N_fd)))
w_fd, v_fd = np.linalg.eigh(H_d)
psi_eig = v_fd @ (np.exp(-1j * w_fd * t_e / HBAR) * (v_fd.T @ psi_fd0))
psi_expm = U @ psi_fd0
psi_krylov = expm_multiply(-1j * H_s * t_e / HBAR, psi_fd0)
expm_vs_eig = np.max(np.abs(psi_expm - psi_eig))
krylov_vs_eig = np.max(np.abs(psi_krylov - psi_eig))
print(f"unitarity of expm: max |U^dagger U - 1| = {unitarity:.1e}")
print(f"expm vs eigen-decomposition: {expm_vs_eig:.1e};  expm_multiply vs eigen-decomposition: {krylov_vs_eig:.1e}")

# FD discretization error versus N (exact reference evaluated on each FD grid)
def exact_on(xg, t):
    phig = np.zeros((N_BASIS, len(xg)))
    phig[0] = np.pi**-0.25 * np.exp(-xg**2 / 2)
    phig[1] = np.sqrt(2) * xg * phig[0]
    for n in range(1, N_BASIS - 1):
        phig[n + 1] = np.sqrt(2 / (n + 1)) * xg * phig[n] - np.sqrt(n / (n + 1)) * phig[n - 1]
    return (c_coh * np.exp(-1j * E_n * t / HBAR)) @ phig


err_fd = []
N_list = [200, 400, 800, 1600]
for N in N_list:
    Hs, xg, h = fd_hamiltonian(N)
    p0g = np.pi**-0.25 * np.exp(-(xg - X0)**2 / 2 + 1j * P0 * xg)
    err_fd.append(np.max(np.abs(expm_multiply(-1j * Hs * t_e / HBAR, p0g) - exact_on(xg, t_e))))
err_fd = np.array(err_fd)
p_fd = np.log2(err_fd[:-1] / err_fd[1:])
print("FD + exact time evolution, error at t = 1 vs N =", N_list, ":", ", ".join(f"{e:.2e}" for e in err_fd), " orders:", np.round(p_fd, 3))
assert unitarity < 1e-12 and expm_vs_eig < 1e-11 and krylov_vs_eig < 1e-9 and np.allclose(p_fd, 2, atol=0.05)
''')

md(r"""
`expm`, `expm_multiply` and eigen-decomposition agree to $10^{-12}$–$10^{-13}$, so the matrix exponential is computed essentially exactly. What
remains is the second-order spatial discretization error. As in TD-01, the *time* propagation is not the weak link when it is done exactly.

### 5.3 Split-operator FFT

**Derivation.** For $\hat H = \hat T+\hat V$ the symmetric (Strang) splitting

$$
e^{-i\hat H\Delta t/\hbar} = e^{-i\hat V\Delta t/2\hbar}\,e^{-i\hat T\Delta t/\hbar}\,e^{-i\hat V\Delta t/2\hbar} + O(\Delta t^3)
$$

follows from the Baker–Campbell–Hausdorff formula. The local error is $O(\Delta t^3)$, so the global error is $O(\Delta t^2)$. Each factor is diagonal in its natural
representation: $e^{-iV\Delta t/2\hbar}$ on the grid, and $e^{-i\hbar k^2\Delta t/2m}$ in Fourier space.

**Algorithm (one step).** Multiply by $e^{-iV\Delta t/2\hbar}$, apply `fft`, multiply by $e^{-i\hbar k^2\Delta t/2m}$, apply `ifft`, multiply by $e^{-iV\Delta t/2\hbar}$. Every factor is unitary, so the norm is conserved to round-off for any $\Delta t$.

**Exact result for quadratic potentials.** In the Heisenberg picture $e^{-iV\Delta t/2\hbar}$ shifts $\hat p\to\hat p-\frac{\Delta t}{2}V'(\hat x)$ (a "kick") and $e^{-iT\Delta t/\hbar}$ shifts
$\hat x\to\hat x+\frac{\Delta t}{m}\hat p$ (a "drift"). For $V'=m\omega^2x$ these maps are linear, so the expectation values follow the classical **velocity-Verlet**
iteration *exactly*:

$$
p\leftarrow p-\tfrac{\Delta t}{2}m\omega^2x,\qquad x\leftarrow x+\tfrac{\Delta t}{m}p,\qquad p\leftarrow p-\tfrac{\Delta t}{2}m\omega^2x .
$$

The Verlet map is a rotation in suitably scaled phase space by the angle $\omega_\text{eff}\Delta t$ with $\sin(\omega_\text{eff}\Delta t/2) = \omega\Delta t/2$. The
splitting error is therefore a pure **frequency shift**, $\omega_\text{eff} = \frac{2}{\Delta t}\arcsin\frac{\omega\Delta t}{2}\approx\omega\big(1+\frac{\omega^2\Delta t^2}{24}\big)$.
""")

code(r'''
def split_operator(psi, dt, nsteps, record=False):
    eV = np.exp(-0.5j * V * dt / HBAR)
    eT = np.exp(-1j * HBAR * k**2 * dt / (2 * MASS))
    xs, ps, norms = [], [], []
    for _ in range(nsteps):
        psi = eV * np.fft.ifft(eT * np.fft.fft(eV * psi))
        if record:
            xm, pm, _ = centroid(psi)
            xs.append(xm); ps.append(pm); norms.append(np.sum(np.abs(psi)**2) * DX)
    return psi, np.array(xs), np.array(ps), np.array(norms)


def verlet(x_, p_, dt, nsteps):
    xs = []
    for _ in range(nsteps):
        p_ -= 0.5 * dt * MASS * OMEGA**2 * x_
        x_ += dt * p_ / MASS
        p_ -= 0.5 * dt * MASS * OMEGA**2 * x_
        xs.append(x_)
    return np.array(xs)


dts = np.array([0.2, 0.1, 0.05, 0.025])
err_split, verlet_dev, norm_drift = [], 0.0, 0.0
for dt in dts:
    n = int(round(T_PER / dt))
    psi_s, xs, ps, norms = split_operator(psi_coh0, dt, n, record=True)
    err_split.append(np.max(np.abs(psi_s - propagate_eigen(c_coh, n * dt))))
    verlet_dev = max(verlet_dev, np.max(np.abs(xs - verlet(X0, P0, dt, n))))
    norm_drift = max(norm_drift, np.max(np.abs(norms - 1)))
err_split = np.array(err_split)
p_split = np.log2(err_split[:-1] / err_split[1:])
print("split-operator error after one period:", ", ".join(f"{e:.2e}" for e in err_split), " orders:", np.round(p_split, 3))
print(f"max |<x>_split - velocity Verlet| over all runs: {verlet_dev:.1e};  max norm drift: {norm_drift:.1e}")

# frequency shift: fit the phase of <x> over many periods
dt_f = 0.2
n_f = int(round(20 * T_PER / dt_f))
_, xs_f, ps_f, _ = split_operator(psi_coh0, dt_f, n_f, record=True)
# any linear rotation-like map gives x_{n+1} + x_{n-1} = 2 cos(theta) x_n exactly: least-squares estimate of theta
cos_theta = np.sum(xs_f[1:-1] * (xs_f[2:] + xs_f[:-2])) / (2 * np.sum(xs_f[1:-1]**2))
w_fit = np.arccos(cos_theta) / dt_f
w_pred = 2 / dt_f * np.arcsin(OMEGA * dt_f / 2)
print(f"dt = {dt_f}: fitted omega_eff = {w_fit:.10f}, Verlet prediction = {w_pred:.10f}, small-dt formula 1 + dt^2/24 = {1 + dt_f**2 / 24:.10f}")
assert np.allclose(p_split, 2, atol=0.05) and verlet_dev < 1e-12 and norm_drift < 1e-12 and abs(w_fit - w_pred) < 1e-10
''')

md(r"""
The centroid of the quantum split-operator solution reproduces the classical velocity-Verlet iterates to $10^{-13}$, and the measured
frequency agrees with $\frac{2}{\Delta t}\arcsin\frac{\omega\Delta t}{2}$ to ten digits. Knowing that the error is a frequency shift suggests a fix. Fitting
the period, or using a higher-order composition (Exercise 7), removes most of the error.

## 6. Comparison of numerical methods
""")

code(r'''
def timed(fn, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter(); out = fn(); best = min(best, time.perf_counter() - t0)
    return best, out


t_cmp = T_PER
ref_cmp = propagate_eigen(c_coh, t_cmp)
rows = []
tt, out = timed(lambda: propagate_eigen(c_coh, t_cmp))
rows.append(("eigenbasis (80 states)", np.max(np.abs(out - ref_cmp)), tt, "exact reference"))
for dt_nom in [0.05, 0.01]:
    n = int(round(t_cmp / dt_nom))
    dt = t_cmp / n                                   # land exactly on t = T
    tt, out = timed(lambda: split_operator(psi_coh0, dt, n)[0], repeats=1)
    rows.append((f"split-operator FFT, dt = {dt_nom}", np.max(np.abs(out - ref_cmp)), tt, f"{n} steps, N = {N_GRID}"))
tt, out = timed(lambda: expm_multiply(-1j * H_s * t_cmp / HBAR, psi_fd0), repeats=1)
rows.append(("FD + expm_multiply", np.max(np.abs(out - exact_on(x_fd, t_cmp))), tt, f"N = {N_fd}"))
tt, _ = timed(lambda: expm(-1j * H_d * t_cmp / HBAR), repeats=1)
rows.append(("FD + dense expm (propagator)", np.max(np.abs(expm(-1j * H_d * t_cmp / HBAR) @ psi_fd0 - exact_on(x_fd, t_cmp))), tt, f"N = {N_fd}, O(N^3)"))
print(f"{'method (t = T)':<32} {'max error':>11} {'time [s]':>9}   note")
for r in rows:
    print(f"{r[0]:<32} {r[1]:>11.2e} {r[2]:>9.4f}   {r[3]}")
''')

md(r"""
| Criterion | Eigenbasis | Matrix exponential (FD) | Split-operator FFT |
|---|---|---|---|
| Accuracy | exact (needs eigenstates) | exact in time; $O(h^2)$ in space | $O(\Delta t^2)$ in time; spectral in space |
| Unitarity | exact | exact up to round-off | exact for every step |
| Cost | $O(Nn_\text{max})$ for any $t$ | dense: $O(N^3)$ once; Krylov: $O(N)$ products per unit time | $O(N\log N)$ per step |
| Time-dependent $H(t)$ | no | piecewise | yes (natural) |
| General $V(x)$ | only if eigenstates are computed | yes | yes |

**Lessons.** Use the eigenbasis whenever the spectrum is known, `expm_multiply` for moderate sparse problems with time-independent $H$, and the
split-operator method for large grids, time-dependent potentials and long simulations (TD-03). For quadratic potentials the split-operator
error is purely a frequency shift.

## 7. Visualization

### 7.1 Coherent and squeezed states in space–time
""")

code(r'''
t_img = np.linspace(0, 2 * T_PER, 300)
dens_coh = np.array([np.abs(propagate_eigen(c_coh, t))**2 for t in t_img])
dens_sq = np.array([np.abs(propagate_eigen(c_sq, t))**2 for t in t_img])
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, dens, title in [(axs[0], dens_coh, r"coherent state ($x_0=3$, $p_0=1$)"), (axs[1], dens_sq, r"squeezed vacuum ($\sigma_0=0.35$)")]:
    ax.imshow(dens.T, extent=[0, 2, x[0], x[-1]], aspect="auto", origin="lower", cmap="magma")
    ax.set_xlabel(r"$t/T$")
    ax.set_title(title)
axs[0].plot(t_img / T_PER, X0 * np.cos(t_img) + P0 * np.sin(t_img), "c--", lw=1, label="classical orbit")
axs[0].legend(fontsize=8, loc="upper right")
axs[0].set_ylabel("$x$")
axs[0].set_ylim(-6, 6)
plt.tight_layout()
plt.show()
''')

md(r"""
The coherent state oscillates rigidly along the classical orbit. The squeezed state stays centred and "breathes" twice per period,
alternating between narrow (squeezed in $x$) and wide (squeezed in $p$).

### 7.2 Number statistics and width
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
n_ax = np.arange(30)
axs[0].bar(n_ax - 0.2, np.abs(c_coh[:30])**2, width=0.4, label="coherent: numerical")
axs[0].plot(n_ax, np.exp(-nbar + n_ax * np.log(nbar) - np.array([lgamma(n + 1) for n in n_ax])), "k.", label=r"Poisson, $\bar n = |\alpha|^2 = 5$")
axs[0].bar(n_ax + 0.2, np.abs(c_sq[:30])**2, width=0.4, label="squeezed: numerical (even n only)")
axs[0].set_xlabel("$n$"); axs[0].set_ylabel(r"$|c_n|^2$"); axs[0].legend(fontsize=8); axs[0].set_title("Occupation of oscillator levels")
t_w = np.linspace(0, 2 * T_PER, 200)
axs[1].plot(t_w / T_PER, np.sqrt(SIG_SQ**2 * np.cos(t_w)**2 + np.sin(t_w)**2 / (4 * SIG_SQ**2)), "k-", lw=1, label="formula")
axs[1].plot(t_w[::5] / T_PER, [centroid(propagate_eigen(c_sq, t))[2] for t in t_w[::5]], "o", ms=4, label="squeezed: numerical")
axs[1].axhline(1 / np.sqrt(2), color="C1", ls="--", label=r"coherent: $1/\sqrt{2}$ (constant)")
axs[1].set_xlabel(r"$t/T$"); axs[1].set_ylabel(r"$\sigma_x$"); axs[1].legend(fontsize=8); axs[1].set_title("Width: breathing at $2\\omega$")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Split-operator: accumulated phase error
""")

code(r'''
fig, ax = plt.subplots(figsize=(8, 3.8))
t_f = dt_f * np.arange(1, n_f + 1)
ax.plot(t_f / T_PER, xs_f, lw=1, label=f"split-operator, dt = {dt_f}")
ax.plot(t_f / T_PER, X0 * np.cos(t_f) + P0 * np.sin(t_f), "k--", lw=0.8, label="exact")
ax.set_xlim(15, 20)
ax.set_xlabel(r"$t/T$")
ax.set_ylabel(r"$\langle x\rangle$")
ax.set_title(f"After 15-20 periods the split-operator orbit leads by {(w_fit - 1) * 17.5 * T_PER:.2f} rad")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.4 Interactive exploration (optional)
""")

code(r'''
def explore(x0=3.0, p0=0.0, sigma0=0.707, t=1.0):
    psi_i = (2 * np.pi * sigma0**2)**-0.25 * np.exp(-(x - x0)**2 / (4 * sigma0**2) + 1j * p0 * x)
    c = phi @ psi_i * DX
    p = propagate_eigen(c, t)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3))
    axs[0].plot(x, np.abs(psi_i)**2, "k:", label="t = 0")
    axs[0].plot(x, np.abs(p)**2, label=f"t = {t:.2f}")
    axs[0].plot(x, 0.05 * V, "gray", lw=0.5)
    axs[0].set_xlim(-8, 8); axs[0].set_ylim(0, 1.2); axs[0].legend()
    axs[1].bar(np.arange(40), np.abs(c[:40])**2)
    axs[1].set_xlabel("n")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, x0=widgets.FloatSlider(value=3, min=-4, max=4), p0=widgets.FloatSlider(value=0, min=-4, max=4),
                     sigma0=widgets.FloatSlider(value=0.707, min=0.25, max=2.0, step=0.01), t=widgets.FloatSlider(value=1, min=0, max=12.6, step=0.05))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.5 Interactive parameter laboratory: coherent, squeezed and kicked states

A Gaussian packet in a harmonic trap ($\hbar=m=1$) with initial displacement, momentum kick, width ratio $r=\sigma/\sigma_\text{ground}$ and trap frequency. The packet stays Gaussian, so its motion is given in closed form. The panels show the density over two periods and the uncertainties.

**Experiments:** (1) Set $r=1$ and vary the displacement: does the shape ever change? (2) Set $r=0.5$: at what frequency does the width oscillate? (3) Is $\sigma_x\sigma_p=\frac12$ at all times for $r\ne1$?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_trap_packet(x0=2.0, p0=0.0, r=1.0, omega=1.0):
    t = np.linspace(0, 4 * np.pi / omega, 300)
    s0 = r / np.sqrt(2 * omega); sp0 = 1 / (2 * s0)
    c, s = np.cos(omega * t), np.sin(omega * t)
    xc = x0 * c + p0 / omega * s
    sx = np.sqrt((s0 * c) ** 2 + (sp0 / omega * s) ** 2); spt = np.sqrt((sp0 * c) ** 2 + (omega * s0 * s) ** 2)
    xm = np.abs(xc).max() + 4 * sx.max(); x = np.linspace(-xm, xm, 400)
    dens = np.exp(-(x[:, None] - xc) ** 2 / (2 * sx**2)) / np.sqrt(2 * np.pi * sx**2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    im = ax[0].pcolormesh(t * omega / (2 * np.pi), x, dens, shading="auto", cmap="viridis"); ax[0].plot(t * omega / (2 * np.pi), xc, "w--", lw=0.8)
    ax[0].set(xlabel="$t/T$", ylabel="$x$", title="$|\\psi(x,t)|^2$ (dashed: classical orbit)"); fig.colorbar(im, ax=ax[0])
    ax[1].plot(t * omega / (2 * np.pi), sx, label="$\\sigma_x$"); ax[1].plot(t * omega / (2 * np.pi), spt, label="$\\sigma_p$")
    ax[1].plot(t * omega / (2 * np.pi), sx * spt, "k", label="$\\sigma_x\\sigma_p$"); ax[1].axhline(0.5, color="gray", ls=":")
    ax[1].set(xlabel="$t/T$", title="uncertainties", ylim=(0, None)); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    E = 0.5 * p0**2 + 0.5 * omega**2 * x0**2 + omega / 4 * (r**2 + 1 / r**2)
    print(f"mean energy {E:.3f} = {E / omega:.2f} hbar omega; mean excitation number {E / omega - 0.5:.3f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_trap_packet, x0=widgets.FloatSlider(value=2, min=-5, max=5, step=0.1, continuous_update=False),
                     p0=widgets.FloatSlider(value=0, min=-5, max=5, step=0.1, continuous_update=False),
                     r=widgets.FloatSlider(value=1, min=0.3, max=3, step=0.05, continuous_update=False),
                     omega=widgets.FloatSlider(value=1, min=0.3, max=3, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_trap_packet()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Classical motion of quantum packets.** In a harmonic trap the Ehrenfest equations are closed, so *every* state's centroid oscillates classically,
regardless of its shape. Coherent states additionally keep their shape. They are the quantum states closest to a classical point in phase space,
and their Poisson number statistics are the signature of a classically driven oscillator (or laser light).

**Squeezing.** A Gaussian of the wrong width is a superposition of even levels only. Its variance oscillates at $2\omega$ between $\sigma_0^2$ and $\hbar^2/4m^2\omega^2\sigma_0^2$.
Half a period later, the narrow position distribution has turned into a narrow momentum distribution. This exchange is used in
squeezed-light interferometry and in trapped-ion metrology.

**Equally spaced levels make the oscillator special.** Perfect periodicity, $\psi(T)=-\psi(0)$, holds for any state. In an anharmonic trap the levels are not
equally spaced, packets dephase and revive (QM-07, Level-3 challenge), and the centroid no longer follows a classical orbit.

**Numerics as physics.** The split-operator method, applied to a quadratic Hamiltonian, *is* a classical symplectic integrator for the centroid. This
explains its excellent long-time behaviour (no norm or amplitude drift, only a phase error) and generalizes to the "geometric integration" viewpoint.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: moving a trapped ion without heating it

**Problem.** Quantum computers based on trapped ions shuttle ions by moving the electrodes' potential minimum. A $^{40}$Ca$^+$ ion sits in the ground state of a trap with $\omega=2\pi\times1$ MHz. The minimum must move by $d=100$ nm. (a) How many vibrational quanta does a *sudden* move create?
(b) How long must a move at constant speed take to leave the ion cold? (c) How strong is the stray electric field that excites one quantum if it is switched on suddenly?

**Theory.** A moving minimum $x_0(t)$ creates a coherent state with $|\alpha|^2=\frac{m\omega}{2\hbar}\big|\int\dot x_0e^{i\omega t}dt\big|^2$. A sudden move gives $\bar n=(d/2x_z)^2$ with $x_z=\sqrt{\hbar/2m\omega}$. A linear ramp of duration $\tau$ gives $\bar n=(d/2x_z)^2\,\text{sinc}^2(\omega\tau/2)$,
which vanishes when $\tau$ is a multiple of the trap period. We test this with split-operator propagation. A field $E$ shifts the minimum by $eE/m\omega^2$.
""")

code(r'''
from scipy import constants as SI

m_Ca, w_ion = 39.9626 * SI.atomic_mass, 2 * np.pi * 1e6
x_zpf = np.sqrt(SI.hbar / (2 * m_Ca * w_ion))
d_move = 100e-9
n_sudden = (d_move / (2 * x_zpf)) ** 2

def shuttle(tau_periods, steps_per_period=400):
    """Mean phonon number after moving the trap by d_move in tau (in trap periods); split-operator, oscillator units."""
    a_ho = np.sqrt(SI.hbar / (m_Ca * w_ion)); d = d_move / a_ho
    n = 256; x = np.linspace(-10, 10 + d, n, endpoint=False); dx = x[1] - x[0]; k = 2 * np.pi * np.fft.fftfreq(n, dx)
    psi = np.pi**-0.25 * np.exp(-x**2 / 2) + 0j
    tau = 2 * np.pi * tau_periods; steps = int(np.ceil(steps_per_period * tau_periods))
    if steps:
        dt = tau / steps; kin = np.exp(-0.5j * dt * k**2)
        for j in range(steps):
            half = np.exp(-0.25j * dt * (x - d * (j + 0.5) / steps) ** 2)
            psi = half * np.fft.ifft(kin * np.fft.fft(half * psi))
    ek = 0.5 * np.sum(k**2 * np.abs(np.fft.fft(psi)) ** 2) / np.sum(np.abs(np.fft.fft(psi)) ** 2)
    return ek + 0.5 * np.sum((x - d) ** 2 * np.abs(psi) ** 2) * dx - 0.5

print(f"zero-point width x_z = {x_zpf * 1e9:.1f} nm; (a) sudden move of 100 nm: n = {n_sudden:.1f} quanta")
print("(b) tau (periods)   split-operator    theory")
ion_dev = 0.0
for tau_p in (0, 0.25, 0.5, 1, 1.5, 2, 2.5, 3):
    n_num, n_th = shuttle(tau_p), n_sudden * np.sinc(tau_p) ** 2      # np.sinc(x) = sin(pi x)/(pi x)
    ion_dev = max(ion_dev, abs(n_num - n_th))
    print(f"      {tau_p:5.2f}      {n_num:12.4f}   {n_th:10.4f}")
E_one = 2 * x_zpf * m_Ca * w_ion**2 / SI.e
print(f"(c) a sudden field of only {E_one:.2f} V/m creates one quantum on average")
''')

md(r"""
**Conclusion.** A sudden move creates about 20 quanta, and a ramp lasting one and a half periods still leaves almost one. A ramp of exactly one trap period (1 µs) leaves the ion in its ground state, because the kicks at the start and the end of the motion cancel. "Fast but cold" ion transport uses exactly this interference (Bowler et al., 2012; Walther et al., 2012). The price is sensitivity:
the duration must match the trap frequency, so experiments use smoother ramps that are more tolerant. A field below 1 V/m already excites one quantum, which explains the effort put into shielding ion traps.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is $\psi(x,T) = -\psi(x,0)$, not $+\psi(x,0)$? Could the sign be measured?
2. A coherent state with $\bar n=5$ is displaced by how many oscillator lengths? Relate $\bar n$ to the classical energy.
3. Why does a squeezed vacuum contain only even-$n$ states?

### B. Guided mathematical exercises
4. Derive the coherent-state coefficients $c_n$ from $\hat a|\alpha\rangle=\alpha|\alpha\rangle$, including the phase $e^{+ix_0p_0/2}$ from our convention.
5. Derive the closed equations for $\langle x^2\rangle$, $\langle p^2\rangle$ and $\langle xp+px\rangle/2$ and solve them (compare with the SymPy cell).
6. Show that the velocity-Verlet map has determinant 1 and trace $2-\omega^2\Delta t^2$. Derive $\omega_\text{eff}$.

### C. Programming exercises
7. Implement the fourth-order Yoshida/Forest–Ruth composition of three Strang steps and measure its order and frequency error.
8. Propagate the coherent state in the anharmonic potential $V = x^2/2 + \lambda x^4$ with the split-operator method and plot $\langle x\rangle(t)$ for $\lambda=0.01, 0.05$.

### D. Numerical investigation
9. Use `expm_multiply` with increasing $N$ and determine its cost per unit time. When is a precomputed dense `expm` propagator cheaper?
10. Measure the energy $\langle H\rangle$ along a split-operator trajectory. Show that it oscillates with amplitude $O(\Delta t^2)$ but does not drift.

### E. Independent problem
11. **Kicked oscillator.** Apply a sudden momentum kick $e^{iqx}$ to the ground state at $t=0$ and to a coherent state at $t=T/4$. Predict the resulting coherent states analytically and verify numerically.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the comparison table of §6 for a squeezed coherent state ($x_0=2$, $\sigma_0=0.5$). Verify Ehrenfest's theorem and the breathing formula to $10^{-10}$.

### Level 2 — Independent investigation: Poisson versus thermal statistics
Construct the thermal density matrix $\rho = e^{-\beta H}/Z$ and its "classical" counterpart, a statistical mixture of coherent states with Gaussian
weights (the Glauber–Sudarshan $P$ representation). Compute the number statistics, $\langle x\rangle(t)$ and $\sigma_x(t)$ of both, and explain which observables
distinguish a coherent superposition from a mixture.

### Level 3 — Research question: dephasing and revivals in an anharmonic trap
*Hypothesis:* "For a coherent state in $V = \frac12x^2+\lambda x^4$ with small $\lambda$, the amplitude of $\langle x\rangle(t)$ collapses on a time scale
$t_c\propto1/(\lambda\sqrt{\bar n})$ and revives at $T_\text{rev} = 2\pi/|E''(\bar n)|$, where $E''$ follows from first-order perturbation theory
($E_n^{(1)} = \frac34\lambda(2n^2+2n+1)$, QM-04)."

Test this with the split-operator method and with the eigenbasis of QM-04. Examine the scaling with $\lambda$ and $\bar n$, and fractional revivals.
""")

md(r"""
## 11. References

### Foundational
1. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 2nd ed., Addison-Wesley (2011), §2.3 (harmonic oscillator, coherent states).
2. C. Moler and C. Van Loan, "Nineteen dubious ways to compute the exponential of a matrix, twenty-five years later", *SIAM Rev.* **45**, 3 (2003).
3. M. D. Feit, J. A. Fleck Jr. and A. Steiger, "Solution of the Schrödinger equation by a spectral method", *J. Comput. Phys.* **47**, 412 (1982).

### Further reading (optional)
4. A. H. Al-Mohy and N. J. Higham, "Computing the action of the matrix exponential, with an application to exponential integrators", *SIAM J. Sci. Comput.* **33**, 488 (2011) — the algorithm behind `expm_multiply`.
5. E. Hairer, C. Lubich and G. Wanner, *Geometric Numerical Integration*, 2nd ed., Springer (2006) — splitting methods and symplectic integrators.
6. D. F. Walls and G. J. Milburn, *Quantum Optics*, 2nd ed., Springer (2008), ch. 2 (coherent and squeezed states).
""")

self_test_cell(B, r'''
checks["real problem: ion shuttling, phonon number = sinc^2 law, zero after one period"] = ion_dev < 2e-2 and shuttle(1) < 1e-3 and abs(n_sudden - 19.8) < 0.2  # added: real-world
checks["Hermite basis orthonormal on grid"] = ortho_err < 1e-12
checks["coherent coefficients = Poisson amplitudes"] = coh_coef_err < 1e-12
checks["squeezed coefficients = analytic (even only)"] = sq_coef_err < 1e-12
checks["psi(T) = -psi(0) (zero-point phase)"] = abs(period_phase + 1) < 1e-12
checks["Ehrenfest: centroid follows classical orbit"] = ehr_dev < 1e-10
checks["coherent shape constant, squeezed breathing"] = shape_dev < 1e-10 and breath_dev < 1e-10
checks["width formula (SymPy)"] = bool(width_sym_ok)
checks["expm unitary and = eigen-decomposition"] = unitarity < 1e-12 and expm_vs_eig < 1e-11
checks["expm_multiply = eigen-decomposition"] = krylov_vs_eig < 1e-9
checks["FD spatial order 2"] = bool(np.allclose(p_fd, 2, atol=0.05))
checks["split-operator order 2, norm conserved"] = bool(np.allclose(p_split, 2, atol=0.05)) and norm_drift < 1e-12
checks["split-operator centroid = velocity Verlet"] = verlet_dev < 1e-12
checks["frequency shift = (2/dt) arcsin(dt/2)"] = abs(w_fit - w_pred) < 1e-10
''')

OUTPUT = B.save("notebooks/02_time_dependent_qm/TD-02_harmonic_oscillator_packet.ipynb")
