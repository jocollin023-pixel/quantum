"""Builder for TD-05: Quantum Quench."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("TD-05", "Quantum Quench: Sudden Changes of the Hamiltonian", module=2, week=6)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Sudden doubling of an infinite well; sudden change of a harmonic-oscillator frequency"),
    ("Analytical methods", "Sudden approximation, overlap integrals in closed form, revival theory, squeezed states"),
    ("Numerical methods", "Quadrature of overlaps, eigenfunction expansion, Crank–Nicolson cross-check"),
    ("Prerequisites", "QM-01 (infinite well), QM-04 (harmonic oscillator), TD-01/TD-02 (time evolution)"),
    ("Packages", "`numpy`, `scipy` (`integrate.quad`, `special`, `solve_banded`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 300 MB RAM, about 30 s"),
], ["Sudden approximation", "Eigen-expansion", "Crank–Nicolson", "Revivals and quantum carpets"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Apply** the sudden approximation: right after an instantaneous change $H_0\to H_1$, the wave function is unchanged, and its expansion in the eigenbasis of $H_1$ determines all later dynamics.
2. **Compute** overlap coefficients analytically, symbolically (SymPy) and by quadrature, and verify completeness $\sum_n|c_n|^2=1$.
3. **Show** that the energy after the quench is $\langle\psi_0|H_1|\psi_0\rangle$ and is conserved afterwards.
4. **Predict and observe** quantum revivals at $T_\text{rev}=4mL^2/(\pi\hbar)$ in the infinite well, and perfect breathing revivals of a frequency-quenched oscillator.
5. **Cross-check** the eigen-expansion with a direct Crank–Nicolson simulation, and explain the residual differences through the high-energy tail of the spectrum.
""")

md(r"""
## 2. Physical background

A **quench** is a change of the Hamiltonian that is fast compared with all internal time scales of the system. Examples are switching off a trap
in a cold-atom experiment, the sudden ionization of an atom in beta decay (the nuclear charge jumps from $Z$ to $Z+1$), or a sudden change of a confining
field. Quenches are a central tool in modern non-equilibrium physics. After a quench the system is in a superposition of many eigenstates of the new
Hamiltonian, and the interference between them produces rich dynamics.

Two textbook quenches are studied here:

* **Infinite well, width $L\to2L$.** The wall at $x=L$ is moved to $x=2L$ instantaneously (Griffiths & Schroeter, problem on the "sudden expansion").
The particle spreads into the larger well, and because the new spectrum $E_n\propto n^2$ is commensurate, the initial state reappears exactly at the **revival time**. In between,
the density forms a fractal-looking pattern in the $(x,t)$ plane, the **quantum carpet**.
* **Harmonic oscillator, $\omega_0\to\omega_1$.** The ground state of the old oscillator is a **squeezed state** of the new one. Its width "breathes" at frequency $2\omega_1$.

**Questions investigated**

1. How is the probability distributed among the new eigenstates?
2. Where does the energy go, and how fast do the overlap sums converge?
3. Does the initial state come back, and when?
""")

md(r"""
## 3. Mathematical formulation

**Sudden approximation.** If $H(t)=H_0$ for $t<0$ and $H_1$ for $t>0$, integrating the Schrödinger equation over an interval $(-\epsilon,\epsilon)$ shows that $\psi$ is continuous at $t=0$. Then

$$
\psi(x,0^+)=\psi_0(x)=\sum_n c_n\,\phi_n^{(1)}(x),\qquad c_n=\langle\phi_n^{(1)}|\psi_0\rangle,\qquad
\psi(x,t)=\sum_nc_n\,e^{-iE_n^{(1)}t/\hbar}\phi_n^{(1)}(x).
$$

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$, $m$ | units | 1 |
| $L$ | initial well width (new width $L_1=2L$) | 1 |
| $\omega_0,\omega_1$ | oscillator frequencies before and after the quench | 1, 3 |
| $N_\text{modes}$ | number of eigenstates kept in the expansion | 4000 (well), 120 (HO) |
""")

code(STANDARD_IMPORTS + r'''
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.special import eval_hermite, gammaln

HBAR = MASS = 1.0
L = 1.0
L1 = 2 * L
T_REV = 4 * MASS * L1**2 / (np.pi * HBAR)
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
print(f"revival time of the new well: T_rev = 4 m L1^2 / (pi hbar) = {T_REV:.6f}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Overlaps for the expanding well

With $\psi_0=\sqrt{2/L}\sin(\pi x/L)$ on $[0,L]$ and $\phi_n=\sqrt{1/L}\sin(n\pi x/2L)$ on $[0,2L]$, the product-to-sum formula gives

$$
c_n=\frac{4\sqrt2\,\sin(n\pi/2)}{\pi(4-n^2)}\quad(n\ne2),\qquad c_2=\frac1{\sqrt2}.
$$

Half of the probability is in $n=2$, the state whose shape on $[0,L]$ is identical to $\psi_0$. All other even $n$ vanish, and odd $n$ decay as $n^{-2}$. This slow decay is
caused by the **kink** of $\psi_0$ at $x=L$, where $\psi_0$ is continuous but $\psi_0'$ is not.

### 4.2 Energy

Inside the new well $H_1=p^2/2m=H_0$ on the support of $\psi_0$, so $\langle H_1\rangle=\langle\psi_0|H_1|\psi_0\rangle=E_1^{(0)}=\pi^2\hbar^2/2mL^2$. **No energy is added** by removing a wall at a
place where the wave function vanishes. In the eigenbasis this is the identity $\sum_nE_n|c_n|^2=\pi^2/2$. Its terms decay only as $n^{-2}$, so the partial sums converge like $1/N$.
After the quench $H_1$ is time independent, so $\langle H_1\rangle$ is conserved.

### 4.3 Revivals

$E_n=n^2\pi^2\hbar^2/(2mL_1^2) = 2\pi\hbar n^2/T_\text{rev}$ with $T_\text{rev}=4mL_1^2/(\pi\hbar)$. At $t=T_\text{rev}$ every phase is $e^{-2\pi in^2}=1$, so the state revives **exactly**. At
$t=T_\text{rev}/2$ the phases are $e^{-i\pi n^2}=(-1)^n$. Since $\phi_n(L_1-x)=(-1)^{n+1}\phi_n(x)$, this gives $\psi(x,T_\text{rev}/2)=-\psi_0(L_1-x)$: a **mirror revival** in the right half of the well.
At rational fractions $T_\text{rev}\,p/q$ the state is a superposition of a few copies of $\psi_0$ (fractional revivals). These produce the carpet pattern.

### 4.4 Frequency quench of the oscillator

The ground state of $\omega_0$ has only even-$n$ components in the $\omega_1$ basis:

$$
c_{2k}=\sqrt{\frac{2\sqrt{\omega_0\omega_1}}{\omega_0+\omega_1}}\;\frac{\sqrt{(2k)!}}{2^kk!}\,r^k,\qquad r=\frac{\omega_1-\omega_0}{\omega_1+\omega_0},
$$

$$
\langle H_1\rangle = \frac{\hbar}{4}\Big(\omega_0+\frac{\omega_1^2}{\omega_0}\Big),\qquad
\langle x^2\rangle(t)=\frac{\hbar}{2m\omega_0}\Big[\cos^2\omega_1t+\frac{\omega_0^2}{\omega_1^2}\sin^2\omega_1t\Big].
$$

Only even levels with spacing $2\hbar\omega_1$ appear, so the state revives exactly (up to a global phase) after $\pi/\omega_1$, half a classical period.
""")

code(r'''
x_s, L_s = smp.symbols("x L", positive=True)
c_sym = [smp.simplify(smp.integrate(smp.sqrt(2 / L_s) * smp.sin(smp.pi * x_s / L_s) * smp.sqrt(1 / L_s) * smp.sin(n * smp.pi * x_s / (2 * L_s)),
                                    (x_s, 0, L_s))) for n in range(1, 9)]


def c_well(n):
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = 4 * np.sqrt(2) * np.sin(n * np.pi / 2) / (np.pi * (4 - n**2))
    return np.where(n == 2, 1 / np.sqrt(2), np.where(n % 2 == 0, 0.0, c))


sym_dev = max(abs(float(c_sym[i]) - float(c_well(i + 1))) for i in range(8))
print("SymPy overlaps n = 1..8:", c_sym)
print(f"max |SymPy - closed formula| = {sym_dev:.1e}")

k_s = smp.symbols("k", integer=True, nonnegative=True)
n_odd = 2 * k_s + 1
S_norm = smp.Rational(1, 2) + smp.summation(32 / (smp.pi**2 * (n_odd**2 - 4)**2), (k_s, 0, smp.oo))
S_energy = smp.pi**2 / 4 + smp.summation(4 * n_odd**2 / (n_odd**2 - 4)**2, (k_s, 0, smp.oo))   # E_2 |c_2|^2 = pi^2/4
print(f"sum |c_n|^2 (exact)   = {smp.simplify(S_norm)}")
print(f"sum E_n |c_n|^2 (exact) = {smp.simplify(S_energy)}  (expected pi^2/2)")
assert sym_dev < 1e-14 and smp.simplify(S_norm - 1) == 0 and smp.simplify(S_energy - smp.pi**2 / 2) == 0
''')

md(r"""
SymPy confirms the closed form and evaluates both infinite sums exactly: completeness $\sum|c_n|^2=1$ and energy $\sum E_n|c_n|^2=\pi^2/2=E_1^{(0)}$.

## 5. Numerical methods

### 5.1 Overlaps by quadrature and convergence of the sums

**Algorithm.** Compute $c_n=\int_0^L\psi_0\phi_n\,dx$ with adaptive Gauss–Kronrod quadrature (`scipy.integrate.quad`) and compare with the closed form. Then study the partial sums
$S_N=\sum_{n\leq N}|c_n|^2$ and $\mathcal E_N=\sum_{n\leq N}E_n|c_n|^2$.
""")

code(r'''
psi0_fn = lambda x: np.sqrt(2 / L) * np.sin(np.pi * x / L)
phi_fn = lambda n, x: np.sqrt(1 / L) * np.sin(n * np.pi * x / L1)
n_q = np.arange(1, 61)
c_quad = np.array([quad(lambda x: psi0_fn(x) * phi_fn(n, x), 0, L, limit=200, epsabs=1e-14)[0] for n in n_q])
quad_dev = np.max(np.abs(c_quad - c_well(n_q)))
print(f"quadrature vs closed form, n = 1..60: max deviation {quad_dev:.1e}")

N_MODES = 4000
n_all = np.arange(1, N_MODES + 1)
c_all = c_well(n_all)
E_all = (n_all * np.pi * HBAR / L1)**2 / (2 * MASS)
E_exact = np.pi**2 * HBAR**2 / (2 * MASS * L**2)
print(f"{'N':>6} {'1 - S_N':>12} {'N^3 (1 - S_N)':>14} {'E_exact - E_N':>14} {'N (E_exact - E_N)':>18}")
for N in [10, 100, 1000, 4000]:
    dS = 1 - np.sum(c_all[:N]**2)
    dE = E_exact - np.sum(E_all[:N] * c_all[:N]**2)
    print(f"{N:>6} {dS:>12.3e} {N**3 * dS:>14.4f} {dE:>14.3e} {N * dE:>18.4f}")
norm_def = 1 - np.sum(c_all**2)
energy_tail = (E_exact - np.sum(E_all * c_all**2)) * N_MODES
assert quad_dev < 1e-12 and 0 < norm_def < 1e-9
''')

md(r"""
The tails behave exactly as the asymptotics predict. The odd terms $|c_n|^2\approx32/\pi^2n^4$ leave a norm deficit $\approx 16/(3\pi^2N^3)\approx0.54/N^3$. The
energy terms $\approx 4/n^2$ leave an energy deficit $\approx 2/N$, the slowly convergent part. **Any expectation value that weights high energies is sensitive to the
kink**: $\langle H^2\rangle=\sum E_n^2|c_n|^2$ diverges, as it must for a wave function whose second derivative has a delta function at $x=L$.

### 5.2 Time evolution by eigen-expansion

**Algorithm.** Evaluate $\psi(x,t)=\sum_nc_ne^{-iE_nt/\hbar}\phi_n(x)$ as a matrix product. The **survival amplitude** $A(t)=\langle\psi_0|\psi(t)\rangle=\sum_n|c_n|^2e^{-iE_nt/\hbar}$
needs no spatial grid at all.
""")

code(r'''
x_g = np.linspace(0, L1, 1601)
h_g = x_g[1] - x_g[0]
PHI = np.sqrt(1 / L1 * 2) * np.sin(np.outer(n_all, x_g) * np.pi / L1)     # sqrt(2/L1) = sqrt(1/L)
psi0_g = np.where(x_g < L, psi0_fn(x_g), 0.0)


def psi_t(t):
    return (c_all * np.exp(-1j * E_all * t / HBAR)) @ PHI


def trap(f):
    return h_g * (np.sum(f) - 0.5 * (f[0] + f[-1]))


def survival(t):
    t = np.atleast_1d(t)
    out = np.empty(len(t))
    for i0 in range(0, len(t), 200):                      # chunks keep the memory footprint small
        out[i0:i0 + 200] = np.abs(np.exp(-1j * np.outer(t[i0:i0 + 200], E_all) / HBAR) @ c_all**2)**2
    return out


recon_err = np.max(np.abs(psi_t(0.0) - psi0_g))
F_rev = survival(T_REV)[0]
mirror_err = np.max(np.abs(psi_t(T_REV / 2) + psi0_g[::-1]))
P_right_half = trap(np.abs(psi_t(T_REV / 2))**2 * (x_g >= L))
E_t = [np.sum(E_all * np.abs(c_all * np.exp(-1j * E_all * t))**2) for t in [0, 0.3, 1.7]]
print(f"reconstruction of psi0 at t = 0: max error {recon_err:.1e}  (kink-limited, N = {N_MODES})")
print(f"survival probability at T_rev: {F_rev:.12f}")
print(f"mirror revival at T_rev/2: max |psi(x) + psi0(L1 - x)| = {mirror_err:.1e}, probability in right half {P_right_half:.6f}")
print(f"<H1> at t = 0, 0.3, 1.7: {E_t}  (conserved)")
assert recon_err < 1e-3 and abs(F_rev - (1 - norm_def)**2) < 1e-12 and mirror_err < 1e-3 and np.ptp(E_t) < 1e-12
''')

md(r"""
The revival is exact within the truncated basis: $|A(T_\text{rev})|^2=S_N^2$. The mirror image at $T_\text{rev}/2$ is reproduced to the truncation accuracy. Fractional
revivals show up as peaks of other observables. For example, at $T_\text{rev}/4$ the state is a superposition of $\psi_0$ and its mirror image, with half of the probability in each half of the well.

### 5.3 Crank–Nicolson cross-check

**Algorithm.** Propagate the sampled $\psi_0$ on an FD grid on $[0,L_1]$ with Crank–Nicolson (TD-01) for one full revival period, and compare the observables $P_\text{left}(t)$ (probability in $[0,L]$) and the survival probability with the
eigen-expansion. The FD dispersion $E_n^\text{FD}=\frac{2\hbar^2}{mh^2}\sin^2\frac{n\pi h}{2L_1}$ and the CN phase error both affect only high $n$, which carry little weight, so observables
converge even though the high-$k$ part of $\psi$ is not resolved.
""")

code(r'''
def cn_well(N, nsteps, t_end, every):
    h = L1 / N
    x = h * np.arange(1, N)
    dt = t_end / nsteps
    psi = np.where(x < L, psi0_fn(x), 0.0).astype(complex)
    p0 = psi.real.copy()
    w_left = np.where(np.isclose(x, L), 0.5, np.where(x < L, 1.0, 0.0))    # trapezoid weight 1/2 at x = L
    tk = HBAR**2 / (2 * MASS * h * h)
    a = 0.5j * dt / HBAR
    ab = np.zeros((3, N - 1), complex)
    ab[0, 1:] = -a * tk
    ab[1] = 1 + 2 * a * tk
    ab[2, :-1] = -a * tk
    ts, PL, F = [], [], []
    for i in range(1, nsteps + 1):
        r = (1 - 2 * a * tk) * psi
        r[1:] += a * tk * psi[:-1]
        r[:-1] += a * tk * psi[1:]
        psi = solve_banded((1, 1), ab, r)
        if i % every == 0:
            ts.append(i * dt)
            PL.append(np.sum(w_left * np.abs(psi)**2) * h)
            F.append(abs(np.sum(p0 * psi) * h)**2)
    return np.array(ts), np.array(PL), np.array(F)


def P_left_spec(t):
    p = np.abs(psi_t(t))**2
    w = np.where(x_g < L, 1.0, np.where(np.isclose(x_g, L), 0.5, 0.0))
    return trap(p * w)


t0 = time.perf_counter()
cn_res = {}
for N, ns in [(400, 10000), (800, 20000)]:
    ts_cn, PL_cn, F_cn = cn_well(N, ns, T_REV, ns // 200)
    sel = np.arange(4, len(ts_cn), 5)
    dP = np.max(np.abs(PL_cn[sel] - np.array([P_left_spec(t) for t in ts_cn[sel]])))
    dF = np.max(np.abs(F_cn - survival(ts_cn)))
    cn_res[N] = (dP, dF, F_cn[-1])
    print(f"CN N = {N:4d}, {ns} steps: max |dP_left| = {dP:.2e}, max |dF| = {dF:.2e}, F(T_rev) = {F_cn[-1]:.6f}")
print(f"CN runs: {time.perf_counter() - t0:.1f} s")
ts_cn_keep, F_cn_keep = ts_cn, F_cn
assert cn_res[800][0] < cn_res[400][0] and cn_res[800][0] < 5e-3 and cn_res[800][2] > 0.999
''')

md(r"""
Crank–Nicolson reproduces the observables to about $10^{-3}$, and refining $h$ and $\Delta t$ improves the agreement. The revival fidelity of the FD/CN simulation is slightly below 1. A revival is
a stringent test of the **dispersion relation**: it requires $E_n\propto n^2$ exactly, and both the FD Laplacian and the CN time stepping violate this at large $n$.

### 5.4 Frequency quench of the harmonic oscillator

**Algorithm.** Compute the overlaps $c_n$ by quadrature with normalized Hermite functions, compare them with the squeezed-state formula, and evolve in the eigenbasis. Then compute
$\langle x^2\rangle(t)$ and compare with the closed form and with a CN simulation.
""")

code(r'''
W0, W1 = 1.0, 3.0
xh = np.linspace(-12, 12, 4801)
hh = xh[1] - xh[0]


def ho_fn(n, w, x):
    xi = np.sqrt(MASS * w / HBAR) * x
    lognorm = 0.25 * np.log(MASS * w / (np.pi * HBAR)) - 0.5 * (n * np.log(2) + gammaln(n + 1))
    return np.exp(lognorm - xi**2 / 2) * eval_hermite(n, xi)


N_HO = 120
gs0 = ho_fn(0, W0, xh)
c_ho = np.array([np.sum(ho_fn(n, W1, xh) * gs0) * hh for n in range(N_HO)])
r_sq = (W1 - W0) / (W1 + W0)
c0_sq = np.sqrt(2 * np.sqrt(W0 * W1) / (W0 + W1))
c_ho_formula = np.zeros(N_HO)
for k in range(N_HO // 2):
    c_ho_formula[2 * k] = c0_sq * np.exp(0.5 * gammaln(2 * k + 1) - k * np.log(2) - gammaln(k + 1)) * r_sq**k
ho_overlap_dev = np.max(np.abs(c_ho - c_ho_formula))
E_ho = HBAR * W1 * (np.arange(N_HO) + 0.5)
E_after = np.sum(E_ho * c_ho**2)
E_after_exact = HBAR / 4 * (W0 + W1**2 / W0)
print(f"overlaps: quadrature vs squeezed-state formula, max deviation {ho_overlap_dev:.1e}; odd-n max |c| = {np.max(np.abs(c_ho[1::2])):.1e}")
print(f"sum |c_n|^2 = {np.sum(c_ho**2):.14f};  <H1> = {E_after:.12f} (exact {E_after_exact:.12f})")

PHI_HO = np.array([ho_fn(n, W1, xh) for n in range(N_HO)])
T_HO = np.pi / W1
t_ho = np.linspace(0, 2 * T_HO, 81)
x2_exp = np.array([np.sum(xh**2 * np.abs((c_ho * np.exp(-1j * E_ho * t)) @ PHI_HO)**2) * hh for t in t_ho])
x2_exact = HBAR / (2 * MASS * W0) * (np.cos(W1 * t_ho)**2 + (W0 / W1)**2 * np.sin(W1 * t_ho)**2)
x2_dev = np.max(np.abs(x2_exp - x2_exact))
psi_rev = (c_ho * np.exp(-1j * E_ho * T_HO)) @ PHI_HO
F_ho = abs(np.sum(gs0 * psi_rev) * hh)**2
print(f"<x^2>(t): eigen-expansion vs closed form, max deviation {x2_dev:.1e}")
print(f"survival probability after pi/omega_1: {F_ho:.12f}")

# Crank-Nicolson cross-check on the same grid (interior points)
xc = xh[1:-1]
Nc = len(xc)
dt_ho = T_HO / 2000
tk = HBAR**2 / (2 * MASS * hh**2)
Vc = 0.5 * MASS * W1**2 * xc**2
a = 0.5j * dt_ho / HBAR
ab = np.zeros((3, Nc), complex)
ab[0, 1:] = -a * tk
ab[1] = 1 + a * (2 * tk + Vc)
ab[2, :-1] = -a * tk
psi = gs0[1:-1].astype(complex)
x2_cn = [np.sum(xc**2 * np.abs(psi)**2) * hh]
for i in range(1, 4001):
    rr = (1 - a * (2 * tk + Vc)) * psi
    rr[1:] += a * tk * psi[:-1]
    rr[:-1] += a * tk * psi[1:]
    psi = solve_banded((1, 1), ab, rr)
    if i % 50 == 0:
        x2_cn.append(np.sum(xc**2 * np.abs(psi)**2) * hh)
x2_cn = np.array(x2_cn)
x2_cn_dev = np.max(np.abs(x2_cn - x2_exact))
print(f"<x^2>(t): Crank-Nicolson vs closed form, max deviation {x2_cn_dev:.1e}")
assert ho_overlap_dev < 1e-10 and abs(E_after - E_after_exact) < 1e-10 and x2_dev < 1e-10 and abs(F_ho - 1) < 1e-10 and x2_cn_dev < 1e-4
''')

md(r"""
The oscillator quench is spectrally "clean": $\psi_0$ is smooth and decays like a Gaussian, so $|c_{2k}|^2\propto r^{2k}/\sqrt k$ decays geometrically. The expansion is
then exact to machine precision with 120 modes, and the revival after $\pi/\omega_1$ is perfect. Compare this with the algebraic $n^{-4}$ tail of the kinked well state.

## 6. Comparison of numerical methods

| Method | Infinite well (kinked $\psi_0$) | Oscillator (smooth $\psi_0$) | Cost |
|---|---|---|---|
| Closed-form overlaps | exact | exact | — |
| Quadrature overlaps | $10^{-13}$ | $10^{-14}$ | ms per overlap |
| Eigen-expansion | truncation error $\sim N^{-1}$ in $\psi$ (pointwise), exact revivals | machine precision | one matrix product per time |
| Crank–Nicolson | $\sim10^{-3}$ in observables, fidelity $<1$ at $T_\text{rev}$ | $\sim10^{-5}$ in $\langle x^2\rangle$ | $10^4$ tridiagonal solves |

**Lessons.** When the eigenbasis of $H_1$ is known, the expansion is unbeatable. It is exact in time and makes revivals manifest. Grid methods are general but
their dispersion errors accumulate, and revivals expose them. The smoothness of $\psi_0$ controls the convergence of every method.
""")

code(r'''
rows = [("overlap: quadrature (well)", quad_dev), ("overlap: quadrature (HO)", ho_overlap_dev),
        ("norm deficit, N = 4000 (well)", norm_def), ("1 - F(T_rev), expansion (well)", 1 - F_rev),
        ("1 - F(T_rev), CN N = 800 (well)", 1 - cn_res[800][2]), ("max dP_left, CN N = 800 (well)", cn_res[800][0]),
        ("<x^2>: expansion (HO)", x2_dev), ("<x^2>: CN (HO)", x2_cn_dev)]
for name, val in rows:
    print(f"{name:<34} {val:.2e}")
''')

md(r"""
## 7. Visualization

### 7.1 Overlap spectra and the quantum carpet
""")

code(r'''
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
nn = np.arange(1, 200)
axs[0].loglog(nn[c_well(nn) != 0], c_well(nn)[c_well(nn) != 0]**2, "o", ms=3, label="well, $|c_n|^2$")
axs[0].loglog(nn[2::2], 32 / (np.pi**2 * nn[2::2]**4), "k--", lw=1, label=r"$32/\pi^2 n^4$")
nz = np.arange(0, N_HO, 2)
axs[0].semilogy(nz[1:], c_ho[nz[1:]]**2, "s", ms=3, label=r"HO, $|c_{2k}|^2$")
axs[0].set_ylim(1e-16, 1); axs[0].set_xlabel("$n$"); axs[0].legend(fontsize=8)
axs[0].set_title("Algebraic (kink) vs geometric (smooth) tails")

t_car = np.linspace(0, T_REV, 400)
car = np.abs((c_all * np.exp(-1j * np.outer(t_car, E_all) / HBAR)) @ PHI[:, ::4])**2
axs[1].imshow(car.T, origin="lower", aspect="auto", extent=[0, 1, 0, L1], cmap="magma", vmax=np.percentile(car, 99.5))
axs[1].set_xlabel(r"$t/T_\mathrm{rev}$"); axs[1].set_ylabel("$x$"); axs[1].set_title(r"Quantum carpet $|\psi(x,t)|^2$")

t_s = np.linspace(0, 1.05 * T_REV, 2000)
axs[2].plot(t_s / T_REV, survival(t_s), lw=1, label="eigen-expansion")
axs[2].plot(ts_cn_keep / T_REV, F_cn_keep, "--", lw=1, label="Crank-Nicolson (N = 800)")
axs[2].set_xlabel(r"$t/T_\mathrm{rev}$"); axs[2].set_ylabel(r"$|\langle\psi_0|\psi(t)\rangle|^2$"); axs[2].legend(fontsize=8)
axs[2].set_title("Survival probability: revival at T_rev")
plt.tight_layout()
plt.show()
''')

md(r"""
The carpet shows straight "canals" along rational space-time directions and copies of the initial state at fractional revival times. The survival probability
returns to 1 at $T_\text{rev}$, with smaller peaks at the fractional revivals.

### 7.2 Breathing of the quenched oscillator
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
t_cn_plot = np.arange(len(x2_cn)) * 50 * dt_ho
axs[0].plot(t_ho * W1 / np.pi, x2_exact, "k", lw=2, label="closed form")
axs[0].plot(t_ho * W1 / np.pi, x2_exp, "o", ms=3, label="eigen-expansion")
axs[0].plot(t_cn_plot * W1 / np.pi, x2_cn, "--", label="Crank-Nicolson")
axs[0].set_xlabel(r"$t\,\omega_1/\pi$"); axs[0].set_ylabel(r"$\langle x^2\rangle$"); axs[0].legend(fontsize=8)
axs[0].set_title(r"Width oscillates at $2\omega_1$")
for t, c in zip([0, T_HO / 4, T_HO / 2], ["C0", "C1", "C2"]):
    axs[1].plot(xh, np.abs((c_ho * np.exp(-1j * E_ho * t)) @ PHI_HO)**2, color=c, label=f"t = {t / T_HO:.2f} pi/omega_1")
axs[1].plot(xh, ho_fn(0, W1, xh)**2, "k:", label=r"ground state of $\omega_1$")
axs[1].set_xlim(-3, 3); axs[1].set_xlabel("$x$"); axs[1].legend(fontsize=8)
axs[1].set_title("Squeezed state: densities during one breathing cycle")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Interactive exploration (optional)
""")

code(r'''
def show_time(frac=0.25):
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(x_g, np.abs(psi_t(frac * T_REV))**2)
    ax.set_xlabel("x"); ax.set_title(f"t = {frac:.3f} T_rev")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(show_time, frac=widgets.FloatSlider(value=0.25, min=0, max=1, step=1 / 240))
except ImportError:
    print("ipywidgets not installed: static example at T_rev/4.")
    show_time(0.25)
''')

# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: a sudden change of the trap

A particle in the ground state of a trap with frequency $\omega_0$. At $t=0$ the frequency jumps to $\omega_1$ and the minimum moves by $d$ ($\hbar=m=1$). Left: the populations of the new levels. Right: the width and position of the packet afterwards.

**Experiments:** (1) With $d=0$, why are only even levels populated? (2) Compare $\omega_1/\omega_0=2$ and $\frac12$: are the populations the same? (3) How does the mean energy depend on $d$?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
from scipy.special import eval_hermite, gammaln

def lab_quench(omega0=1.0, omega1=0.5, d=0.0, n_levels=16):
    x = np.linspace(-14, 14, 2801) / np.sqrt(min(omega0, omega1)) + d / 2; dx = x[1] - x[0]
    g0 = (omega0 / np.pi) ** 0.25 * np.exp(-omega0 * x**2 / 2)
    q = np.sqrt(omega1) * (x - d); n = np.arange(n_levels)
    phi = np.array([np.exp(0.25 * np.log(omega1 / np.pi) - 0.5 * (j * np.log(2) + gammaln(j + 1)) - q**2 / 2) * eval_hermite(j, q) for j in n])
    P = (phi @ g0 * dx) ** 2
    t = np.linspace(0, 4 * np.pi / omega1, 300)
    s0 = 1 / np.sqrt(2 * omega0); sx = np.sqrt((s0 * np.cos(omega1 * t)) ** 2 + (np.sin(omega1 * t) / (2 * s0 * omega1)) ** 2)
    xc = d - d * np.cos(omega1 * t)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(n, P); ax[0].set(xlabel="new level $n$", ylabel="$P_n$", title=f"captured: {P.sum():.4f}")
    ax[1].plot(t * omega1 / (2 * np.pi), xc, label="centre"); ax[1].fill_between(t * omega1 / (2 * np.pi), xc - sx, xc + sx, alpha=0.25, label="$\\pm\\sigma_x$")
    ax[1].set(xlabel="$t/T_1$", ylabel="$x$", title="motion after the quench"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    E = omega0 / 4 + omega1**2 / (4 * omega0) + 0.5 * omega1**2 * d**2
    print(f"mean energy after the quench: {E:.4f} ({E / omega1 - 0.5:.3f} quanta above the new ground state); P_0 = {P[0]:.4f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_quench, omega0=widgets.FloatSlider(value=1, min=0.2, max=5, step=0.1, continuous_update=False),
                     omega1=widgets.FloatSlider(value=0.5, min=0.2, max=5, step=0.1, continuous_update=False),
                     d=widgets.FloatSlider(value=0, min=0, max=4, step=0.1, continuous_update=False),
                     n_levels=widgets.IntSlider(value=16, min=4, max=60, step=2, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_quench()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**The sudden approximation is a statement about time scales.** The quench must be faster than $\hbar/\Delta E$ for the relevant energy differences. For the well,
moving the wall within a time much shorter than $\hbar/E_1$ leaves $\psi$ unchanged. A slow move would instead be **adiabatic** and keep the particle in the
instantaneous ground state, which lowers the energy (the particle does work on the wall). The sudden expansion does no work: $\langle H\rangle$ is unchanged.

**Revivals are interference phenomena.** They require a commensurate spectrum. The well ($E_n\propto n^2$) revives exactly. Generic systems with anharmonic
spectra show only approximate revivals (QM-07, TD-02). The fine structure of the carpet encodes number-theoretic properties of the phases $e^{-2\pi in^2p/q}$
(Gauss sums).

**Squeezing.** The frequency quench is the basic mechanism of parametric squeezing. Sudden changes of a trap frequency create squeezed states of motion in ion traps and
of light in optical parametric processes. Only even quanta are created, in pairs.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: switching off an optical tweezer

**Problem.** Neutral-atom quantum computers hold single $^{87}$Rb atoms in tightly focused laser beams ("optical tweezers"). The tweezers must be switched *off* during a Rydberg gate and then back on. An atom starts in the ground state of a trap with $\omega=2\pi\times100$ kHz. How long may the trap stay off if the atom must remain in the ground state
with 90 % probability along one axis? How much energy does it gain?

**Theory.** This is a double quench: $\omega\to0\to\omega$. During the off time $t$ the packet spreads freely. Its overlap with the original ground state gives $P_0(t)=1/\sqrt{1+(\omega t/2)^2}$. The spreading adds the potential energy $\Delta E=\frac14\hbar\omega(\omega t)^2$. We check both with free FFT propagation and a projection onto the trap levels.
""")

code(r'''
from scipy import constants as SI

w_tw, m_Rb87 = 2 * np.pi * 100e3, 86.909180527 * SI.atomic_mass
x_tw = np.sqrt(SI.hbar / (2 * m_Rb87 * w_tw))

def release_recapture(t_off, n=1024, X=40.0):
    """(P0, energy gain in hbar*omega) after a free flight of t_off seconds; oscillator units, FFT."""
    x = np.linspace(-X, X, n, endpoint=False); dx = x[1] - x[0]; k = 2 * np.pi * np.fft.fftfreq(n, dx)
    g = np.pi**-0.25 * np.exp(-x**2 / 2)
    psi = np.fft.ifft(np.exp(-0.5j * k**2 * w_tw * t_off) * np.fft.fft(g))
    gain = 0.5 * np.sum(x**2 * (np.abs(psi) ** 2 - g**2)) * dx
    return abs(np.sum(g * psi) * dx) ** 2, gain

print(f"ground-state width of the atom: {x_tw * 1e9:.1f} nm")
print(" t_off (us)    P0 (FFT)   P0 (theory)   energy gain/(hbar w)   theory")
tw_dev = 0.0
for t_us in (0.5, 1.0, 1.5, 2.0, 5.0):
    u_tw = w_tw * t_us * 1e-6; p_num, g_num = release_recapture(t_us * 1e-6)
    tw_dev = max(tw_dev, abs(p_num - 1 / np.sqrt(1 + u_tw**2 / 4)), abs(g_num - u_tw**2 / 4))
    print(f"{t_us:8.1f}   {p_num:10.5f}   {1 / np.sqrt(1 + u_tw**2 / 4):10.5f}   {g_num:14.4f}   {u_tw**2 / 4:14.4f}")
t90 = 2 / w_tw * np.sqrt(1 / 0.9**2 - 1)
print(f"P0 = 0.9 is reached after t = {t90 * 1e6:.2f} us (energy gain {(w_tw * t90)**2 / 4:.3f} hbar w = {SI.hbar * w_tw * (w_tw * t90)**2 / 4 / SI.k * 1e6:.2f} uK x k_B)")
for f_low in (100e3, 25e3):
    print(f"trap frequency {f_low / 1e3:.0f} kHz: 90 % limit {2 / (2 * np.pi * f_low) * np.sqrt(1 / 0.81 - 1) * 1e6:.2f} us")
''')

md(r"""
**Conclusion.** The atom survives in its ground state for about 1.5 µs. Rydberg gates take a fraction of a microsecond, so switching the tweezer off is acceptable, but repeated gates heat the atom step by step. A weaker trap allows a proportionally longer off time, because the packet is wider and spreads more slowly.
Experimentalists therefore first lower the trap depth adiabatically and then switch it off. Read backwards, the same measurement is a thermometer: "release and recapture" experiments deduce an atom's temperature from how quickly it is lost (Tuchendler et al., 2008).
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why do all even $c_n$ except $c_2$ vanish? Answer with a symmetry argument, not by computation.
2. Is energy conserved during the quench itself? Contrast the expanding well with a sudden *compression* (wall moved from $2L$ to $L$, which is only possible if $\psi$ vanishes in $[L,2L]$).
3. What fraction of the probability stays in the ground state of the new oscillator for $\omega_1=3\omega_0$? For $\omega_1\to\infty$?

### B. Guided mathematical exercises
4. Derive the closed form of $c_n$ for the expanding well.
5. Prove $\psi(x,T_\text{rev}/2)=-\psi_0(L_1-x)$, and show that at $T_\text{rev}/4$ the state is an equal-weight superposition of $\psi_0(x)$ and its mirror image $\psi_0(L_1-x)$. Find the relative phase.
6. Derive $\langle x^2\rangle(t)$ for the frequency quench from the Heisenberg equations of motion, without using the eigen-expansion.

### C. Programming exercises
7. Repeat the well quench for an initial state $\psi_0=\phi_2^{(0)}$ (first excited state of the small well). How do the overlap tail and the energy sum change?
8. Compute $\langle H_1^2\rangle$ with $N$ modes and show that it grows linearly with $N$.

### D. Numerical investigation
9. Measure $1-F_\text{CN}(T_\text{rev})$ as a function of $h$ and $\Delta t$ separately, and attribute the infidelity to FD dispersion and CN phase error.
10. Replace the sudden quench by a linear ramp of duration $\tau$ (wall moved continuously, or frequency changed linearly), and plot the excitation energy as $\tau$ goes from $0$ to adiabatic.

### E. Independent problem
11. **Beta decay.** A hydrogen-like atom in its 1s state with charge $Z$ suddenly becomes charge $Z+1$. Compute the probability of remaining in the new 1s state analytically, and check it numerically on a radial grid.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1–§5.2 for an expansion $L\to3L$. Find the new revival time and the overlap formula, and verify both numerically.

### Level 2 — Independent investigation: fractional revivals
Compute the survival probability and the left-half probability at $t=T_\text{rev}\,p/q$ for $q\leq8$. Relate the number of copies of $\psi_0$ that appear to $q$, and compare with the theory of
fractional revivals (Aronstein and Stroud, 1997).

### Level 3 — Research question: quantum carpets and the Loschmidt echo
*Hypothesis:* "If the post-quench Hamiltonian is perturbed slightly ($H_1\to H_1+\epsilon V$ with a weak random potential), the revival peaks decay with a rate that
grows as $\epsilon^2$ for small $\epsilon$. This mirrors the Loschmidt echo $|\langle\psi_0|e^{iH_1't}e^{-iH_1t}|\psi_0\rangle|^2$."

Design the numerical experiment with exact diagonalization of the perturbed well, test the scaling, and discuss the relation to the carpet structure (Berry, 1996; Gorin et al., 2006).
""")

md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018) — problems on the suddenly expanded infinite well (ch. 2).
2. M. V. Berry, "Quantum fractals in boxes", *J. Phys. A* **29**, 6617 (1996).
3. D. L. Aronstein and C. R. Stroud, "Fractional wave-function revivals in the infinite square well", *Phys. Rev. A* **55**, 4526 (1997).

### Further reading (optional)
4. R. W. Robinett, "Quantum wave packet revivals", *Phys. Rep.* **392**, 1 (2004).
5. T. Gorin, T. Prosen, T. H. Seligman and M. Žnidarič, "Dynamics of Loschmidt echoes and fidelity decay", *Phys. Rep.* **435**, 33 (2006).
""")

self_test_cell(B, r'''
checks["real problem: tweezer release-recapture (FFT = 1/sqrt(1+(wt/2)^2), 90% at 1.54 us)"] = tw_dev < 1e-8 and abs(t90 * 1e6 - 1.54) < 0.01  # added: real-world
checks["SymPy overlaps = closed form"] = sym_dev < 1e-14
checks["exact sums: completeness and energy (SymPy)"] = smp.simplify(S_norm - 1) == 0 and smp.simplify(S_energy - smp.pi**2 / 2) == 0
checks["quadrature overlaps (1e-12)"] = quad_dev < 1e-12
checks["truncated completeness, N = 4000"] = 0 < norm_def < 1e-9
checks["energy conserved after quench"] = np.ptp(E_t) < 1e-12
checks["exact revival at T_rev (expansion)"] = abs(F_rev - (1 - norm_def)**2) < 1e-12
checks["mirror revival at T_rev/2"] = mirror_err < 1e-3 and P_right_half > 0.999
checks["CN cross-check converges, fidelity > 0.999"] = cn_res[800][0] < cn_res[400][0] and cn_res[800][2] > 0.999
checks["HO overlaps = squeezed-state formula"] = ho_overlap_dev < 1e-10
checks["HO energy after quench"] = abs(E_after - E_after_exact) < 1e-10
checks["HO breathing: expansion and CN"] = x2_dev < 1e-10 and x2_cn_dev < 1e-4
checks["HO perfect revival at pi/omega_1"] = abs(F_ho - 1) < 1e-10
''')

OUTPUT = B.save("notebooks/02_time_dependent_qm/TD-05_quantum_quench.ipynb")
