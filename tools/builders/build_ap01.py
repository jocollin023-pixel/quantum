"""Builder for AP-01: Variational Method."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("AP-01", "The Variational Method: Trial Functions, Rayleigh–Ritz and Helium", module=5, week=10)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Ground-state energies of anharmonic and linear potentials, and of the helium atom"),
    ("Analytical methods", "Variational principle, symbolic expectation values, Hylleraas–Undheim–MacDonald theorem, screened-charge helium"),
    ("Numerical methods", "Quadrature + `scipy.optimize` for nonlinear parameters, Rayleigh–Ritz in a harmonic-oscillator basis, Monte Carlo check of a two-electron integral, FD reference solutions"),
    ("Prerequisites", "QM-04 (harmonic oscillator, ladder operators), 3D-03 (hydrogen, Gaussian basis)"),
    ("Packages", "`numpy`, `scipy` (`integrate.quad`, `optimize`, `special`, `linalg`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, about 20 s"),
], ["Symbolic integration", "Nonlinear optimization", "Rayleigh–Ritz", "Monte Carlo integration"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Prove** the variational principle $E[\psi]=\langle\psi|H|\psi\rangle/\langle\psi|\psi\rangle\geq E_0$, and explain why errors in the energy are quadratic in errors of the wave function.
2. **Compute** expectation values of parametric trial functions symbolically (SymPy) and by numerical quadrature, and minimize them with `scipy.optimize`.
3. **Apply** linear variation (Rayleigh–Ritz), and verify numerically the Hylleraas–Undheim–MacDonald interleaving theorem for excited states.
4. **Estimate** the helium ground-state energy with a screened charge $Z_\text{eff}=27/16$, and compare with the accepted value.
5. **Judge** the quality of a variational result: energies converge faster than wave functions and other observables.
""")

md(r"""
## 2. Physical background

The variational method is the backbone of quantum chemistry and of much of many-body physics. Hartree–Fock, configuration interaction, coupled-cluster ansätze (in their variational forms), variational Monte Carlo,
density-matrix renormalization and neural-network quantum states all minimize an energy functional over a family of trial states. Its strength is a guarantee: **the
estimate can only lie above the true ground-state energy**. Its weakness is that it gives no error bar from below. Its success depends on physical insight into the form of the trial function.

Helium is the historic test case. Hylleraas (1929) showed with a few-parameter trial function that the Schrödinger equation reproduces helium's ionization energy. This was the first quantitative
evidence that quantum mechanics works for many-electron atoms.

**Questions investigated**

1. How good are simple one-parameter trial functions, and what limits them?
2. How do Rayleigh–Ritz eigenvalues approach the exact spectrum as the basis grows?
3. How much does electron screening explain the helium ground state?
""")

md(r"""
## 3. Mathematical formulation

$$
E[\psi]=\frac{\langle\psi|H|\psi\rangle}{\langle\psi|\psi\rangle},\qquad H=-\frac12\frac{d^2}{dx^2}+V(x)\ \ (\hbar=m=1),\qquad
V\in\{\tfrac12x^2,\ x^4,\ |x|\}.
$$

Helium (atomic units, infinite nuclear mass): $H=-\frac12\nabla_1^2-\frac12\nabla_2^2-\frac2{r_1}-\frac2{r_2}+\frac1{r_{12}}$.

| Symbol | Meaning |
|---|---|
| $\alpha,\beta,\dots$ | nonlinear variational parameters |
| $c_k$ | linear coefficients in a basis $\{\phi_k\}$ |
| $N$ | basis size |
| $Z_\text{eff}$ | screened nuclear charge in the helium trial function |
""")

code(STANDARD_IMPORTS + r'''
from scipy.integrate import quad
from scipy.optimize import minimize, minimize_scalar
from scipy.special import ai_zeros

rng = np.random.default_rng(1929)
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 The variational principle

Expand $\psi=\sum_nc_n\phi_n$ in the (unknown) eigenbasis of $H$. Then $E[\psi]-E_0=\frac{\sum_n|c_n|^2(E_n-E_0)}{\sum_n|c_n|^2}\geq0$, with equality only for $\psi\propto\phi_0$. If $\psi=\phi_0+\epsilon\chi$ with $\chi\perp\phi_0$,
then $E[\psi]-E_0=O(\epsilon^2)$. **A 10 % error in the wave function gives roughly a 1 % error in the energy.** This is why energies are good and other observables are mediocre.

### 4.2 Gaussian trial functions (symbolic)

With $\psi_\alpha=e^{-\alpha x^2}$: $\langle T\rangle=\frac\alpha2$, $\langle x^2\rangle=\frac1{4\alpha}$, $\langle x^4\rangle=\frac3{16\alpha^2}$, $\langle|x|\rangle=\frac1{\sqrt{2\pi\alpha}}$. Minimizing gives:

* harmonic oscillator: $\alpha=\frac12$, $E=\frac12$ (exact, because the trial family contains the ground state);
* quartic oscillator: $\alpha^3=\frac34$, $E=\big(\tfrac34\big)^{4/3}=0.68142$;
* linear potential $|x|$: $\alpha=(2\pi)^{-1/3}$, $E=\frac32(2\pi)^{-1/3}=0.81289$. The exact value is $2^{-1/3}|a_1'|=0.80862$, where $a_1'$ is the first zero of $\mathrm{Ai}'$ (QM-07).

### 4.3 Linear variation and interleaving

For $\psi=\sum_{k=1}^Nc_k\phi_k$, stationarity of $E[\psi]$ gives the generalized eigenproblem $\mathsf Hc=E\,\mathsf Sc$. Its $N$ eigenvalues $E_1^{(N)}\leq\dots\leq E_N^{(N)}$ satisfy (Hylleraas and Undheim, 1930; MacDonald, 1933)

$$
E_k^{(N+1)}\leq E_k^{(N)}\leq E_{k+1}^{(N+1)},\qquad E_k^{(N)}\geq E_k^\text{exact}.
$$

Every Rayleigh–Ritz eigenvalue is an upper bound to the corresponding exact level, and adding a basis function lowers all of them.

### 4.4 Helium with screened charge

Take $\Psi=\frac{Z^3}{\pi}e^{-Z(r_1+r_2)}$, a product of hydrogenic 1s orbitals with charge $Z$. Then $\langle T\rangle=Z^2$, $\langle V_{ne}\rangle=-4Z$ and $\langle1/r_{12}\rangle=\frac58Z$, so

$$
E(Z)=Z^2-\frac{27}{8}Z,\qquad Z_\text{eff}=\frac{27}{16},\qquad E_\text{var}=-\Big(\frac{27}{16}\Big)^2=-2.84766\ \text{Ha}.
$$

Each electron sees the nucleus partly screened by the other: $2-\frac5{16}$. The accepted non-relativistic value is $-2.903724$ Ha (Pekeris, 1959; Drake, 2006).
""")

code(r'''
a, x = smp.symbols("alpha x", positive=True)
psi = smp.exp(-a * x**2)
nrm = smp.integrate(psi**2, (x, -smp.oo, smp.oo))
T = smp.simplify(smp.integrate(smp.diff(psi, x)**2 / 2, (x, -smp.oo, smp.oo)) / nrm)
X2 = smp.simplify(smp.integrate(x**2 * psi**2, (x, -smp.oo, smp.oo)) / nrm)
X4 = smp.simplify(smp.integrate(x**4 * psi**2, (x, -smp.oo, smp.oo)) / nrm)
XA = smp.simplify(2 * smp.integrate(x * psi**2, (x, 0, smp.oo)) / nrm)
print("Gaussian trial: <T> =", T, " <x^2> =", X2, " <x^4> =", X4, " <|x|> =", XA)
results_sym = {}
for name, Vexp in [("harmonic", X2 / 2), ("quartic", X4), ("linear |x|", XA)]:
    E = T + Vexp
    a_opt = smp.solve(smp.diff(E, a), a)
    a_opt = [s for s in a_opt if s.is_positive][0]
    results_sym[name] = (smp.nsimplify(a_opt), smp.simplify(E.subs(a, a_opt)))
    print(f"{name:>11}: alpha_opt = {results_sym[name][0]},  E_min = {results_sym[name][1]} = {float(results_sym[name][1]):.8f}")

Z = smp.symbols("Z", positive=True)
r1, r2 = smp.symbols("r1 r2", positive=True)
rho = 4 * Z**3 * smp.exp(-2 * Z * r1) * r1**2                         # radial density of one 1s electron
inner = smp.integrate(4 * Z**3 * smp.exp(-2 * Z * r2) * r2**2 / r1, (r2, 0, r1)) + smp.integrate(4 * Z**3 * smp.exp(-2 * Z * r2) * r2, (r2, r1, smp.oo))
Vee = smp.simplify(smp.integrate(rho * inner, (r1, 0, smp.oo)))
E_He = smp.expand(Z**2 - 4 * Z + Vee)
Z_opt = smp.solve(smp.diff(E_He, Z), Z)[0]
E_He_min = E_He.subs(Z, Z_opt)
print(f"helium: <1/r12> = {Vee},  E(Z) = {E_He},  Z_eff = {Z_opt},  E_var = {E_He_min} = {float(E_He_min):.6f} Ha")
assert results_sym["harmonic"][1] == smp.Rational(1, 2) and Vee == smp.Rational(5, 8) * Z and Z_opt == smp.Rational(27, 16)
''')

md(r"""
## 5. Numerical methods

### 5.1 Reference solutions by finite differences

To judge variational results we need accurate exact energies. We use FD on $[-L,L]$ with Richardson extrapolation (QM-01). For $V=|x|$ the exact value from Airy zeros serves as a check of the reference.
""")

code(r'''
def fd_levels(Vfun, L=8.0, N=4000, k=6):
    h = 2 * L / (N + 1)
    xg = -L + h * np.arange(1, N + 1)
    return sla.eigh_tridiagonal(1 / h**2 + Vfun(xg), -0.5 / h**2 * np.ones(N - 1), select="i", select_range=(0, k - 1), eigvals_only=True)


def fd_reference(Vfun, L=8.0, k=6):
    e1, e2 = fd_levels(Vfun, L, 3999, k), fd_levels(Vfun, L, 7999, k)   # both grids contain x = 0 (kink of |x|)
    return (4 * e2 - e1) / 3


V_quartic = lambda x: x**4
V_lin = lambda x: np.abs(x)
E_quartic = fd_reference(V_quartic, 6.0)
E_lin = fd_reference(V_lin, 20.0)
a1p = ai_zeros(3)[1]                       # zeros of Ai'
lin_exact0 = 2**(-1 / 3) * abs(a1p[0])
print(f"quartic oscillator (FD + Richardson): E_0..E_3 = {np.round(E_quartic[:4], 9)}")
print(f"linear |x|: FD E_0 = {E_lin[0]:.9f}, exact 2^(-1/3)|a_1'| = {lin_exact0:.9f}, difference {abs(E_lin[0] - lin_exact0):.1e}")
assert abs(E_lin[0] - lin_exact0) < 1e-6
''')

md(r"""
### 5.2 One-parameter trial functions and the upper-bound property
""")

code(r'''
var1 = {"harmonic": (float(results_sym["harmonic"][1]), 0.5),
        "quartic": (float(results_sym["quartic"][1]), E_quartic[0]),
        "linear |x|": (float(results_sym["linear |x|"][1]), lin_exact0)}
print(f"{'potential':>11} {'E_var':>11} {'E_exact':>11} {'rel. error':>11}")
for k_, (ev_, ex_) in var1.items():
    print(f"{k_:>11} {ev_:>11.7f} {ex_:>11.7f} {(ev_ - ex_) / ex_:>11.2e}")
upper1 = all(ev_ >= ex_ - 1e-12 for ev_, ex_ in var1.values())

# wave-function error versus energy error for the quartic oscillator
L, N = 6.0, 4000
h = 2 * L / (N + 1)
xg = -L + h * np.arange(1, N + 1)
E_fd, V_fd = sla.eigh_tridiagonal(1 / h**2 + xg**4, -0.5 / h**2 * np.ones(N - 1), select="i", select_range=(0, 0))
phi0 = np.abs(V_fd[:, 0]) / np.sqrt(h)
a_q = float(results_sym["quartic"][0])
psi_q = np.exp(-a_q * xg**2); psi_q /= np.sqrt(h * np.sum(psi_q**2))
wf_err = np.sqrt(1 - (h * np.sum(phi0 * psi_q))**2)
x2_var, x2_ex = h * np.sum(xg**2 * psi_q**2), h * np.sum(xg**2 * phi0**2)
print(f"quartic: infidelity-based wave-function error {wf_err:.3f}, energy error {(var1['quartic'][0] - E_quartic[0]) / E_quartic[0]:.4f}, "
      f"<x^2> error {(x2_var - x2_ex) / x2_ex:.3f}")
assert upper1 and abs(var1["harmonic"][0] - 0.5) < 1e-15
''')

md(r"""
The wave-function error, measured as $\epsilon=\sqrt{1-|\langle\phi_0|\psi\rangle|^2}$, is 0.040. The absolute energy error is $0.013\approx8\epsilon^2$: it is **second order** in $\epsilon$, with a prefactor set by the excitation energies of the admixed states. In contrast, $\langle x^2\rangle$ is off by 4 %, i.e. **first order** in $\epsilon$. This is the quadratic-error property in action.

### 5.3 Several nonlinear parameters: quadrature + optimization

**Algorithm.** Trial function $\psi=(1+\beta x^2+\gamma x^4)e^{-\alpha x^2}$ for the quartic oscillator. Evaluate $E=\frac{\int(\frac12\psi'^2+x^4\psi^2)dx}{\int\psi^2dx}$ with `scipy.integrate.quad` (adaptive Gauss–Kronrod), and minimize over the
parameters with Nelder–Mead.
""")

code(r'''
def E_trial(params, npar):
    al, be, ga = (list(params) + [0.0, 0.0])[:3]
    if al <= 0:
        return 1e6
    if npar < 2:
        be = 0.0
    if npar < 3:
        ga = 0.0
    f = lambda x: (1 + be * x**2 + ga * x**4) * np.exp(-al * x**2)
    df = lambda x: (2 * be * x + 4 * ga * x**3 - 2 * al * x * (1 + be * x**2 + ga * x**4)) * np.exp(-al * x**2)
    num = quad(lambda x: 0.5 * df(x)**2 + x**4 * f(x)**2, 0, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
    den = quad(lambda x: f(x)**2, 0, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
    return num / den


t0 = time.perf_counter()
var_multi = {}
p0 = [0.9, 0.0, 0.0]
for npar in (1, 2, 3):
    res = minimize(E_trial, p0[:npar], args=(npar,), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 5000})
    var_multi[npar] = (res.fun, res.x)
    p0 = list(res.x) + [0.0]
    print(f"{npar} parameter(s): E = {res.fun:.10f}, error {res.fun - E_quartic[0]:.2e}, params {np.round(res.x, 5)}")
print(f"optimization time {time.perf_counter() - t0:.1f} s")
mono_multi = var_multi[1][0] >= var_multi[2][0] >= var_multi[3][0] >= E_quartic[0] - 1e-10
assert abs(var_multi[1][0] - var1["quartic"][0]) < 1e-9 and mono_multi
''')

md(r"""
Each added parameter lowers the energy, and every result stays above the exact value. The one-parameter quadrature result reproduces the SymPy value $(3/4)^{4/3}$.

### 5.4 Rayleigh–Ritz in a harmonic-oscillator basis and the interleaving theorem

**Algorithm.** Use the HO eigenfunctions of frequency $\omega$ as an orthonormal basis ($\mathsf S=\mathbb 1$). Matrix elements follow from ladder operators: $x=(a+a^\dagger)/\sqrt{2\omega}$, and $\frac{p^2}{2}=H_\text{HO}-\frac{\omega^2x^2}2$.
To avoid truncation errors in $x^4$, $x$ is built in a larger space and truncated after multiplication. Diagonalize for $N=1,\dots,40$, and check interleaving and the upper bounds.
""")

code(r'''
def ritz_quartic(N, omega=1.0):
    M = N + 4
    adag = np.diag(np.sqrt(np.arange(1, M)), -1)
    X = (adag + adag.T) / np.sqrt(2 * omega)
    X2 = X @ X
    X4 = X2 @ X2
    H = np.diag(omega * (np.arange(M) + 0.5)) - 0.5 * omega**2 * X2 + X4
    return np.linalg.eigvalsh(H[:N, :N])


Ns = range(1, 41)
spec = {N: ritz_quartic(N) for N in Ns}
inter_ok, upper_ok = True, True
for N in list(Ns)[:-1]:
    a_, b_ = spec[N], spec[N + 1]
    tol = 1e-13 * abs(b_).max()                  # round-off tolerance relative to the largest Ritz value
    inter_ok &= all(b_[k] <= a_[k] + tol and a_[k] <= b_[k + 1] + tol for k in range(N))
for N in Ns:
    upper_ok &= all(spec[N][k] >= E_quartic[k] - 1e-9 for k in range(min(N, 6)))
print(f"interleaving E_k^(N+1) <= E_k^(N) <= E_(k+1)^(N+1) for N = 1..39: {inter_ok};  all upper bounds: {upper_ok}")
print(f"{'N':>4} " + " ".join(f"{'E_' + str(k):>13}" for k in range(4)))
for N in (2, 4, 8, 16, 40):
    print(f"{N:>4} " + " ".join(f"{spec[N][k]:>13.9f}" if k < N else f"{'':>13}" for k in range(4)))
print(f"{'FD':>4} " + " ".join(f"{E_quartic[k]:>13.9f}" for k in range(4)))
best_omega = minimize_scalar(lambda w: ritz_quartic(10, w)[0], bounds=(0.5, 5), method="bounded").x
print(f"basis frequency optimizing E_0 for N = 10: omega = {best_omega:.3f};  E_0(N=10, omega_opt) - exact = {ritz_quartic(10, best_omega)[0] - E_quartic[0]:.2e} "
      f"vs {ritz_quartic(10)[0] - E_quartic[0]:.2e} at omega = 1")
assert inter_ok and upper_ok and abs(spec[40][0] - E_quartic[0]) < 1e-7
''')

md(r"""
The Ritz eigenvalues decrease monotonically, interleave as the theorem states, and converge to the FD reference from above. The plateaux come in pairs (figure in §7) because the basis alternates in parity: adding an odd function leaves the even levels unchanged, which is the equality case of the theorem. Choosing the basis frequency (a nonlinear parameter) to match the
problem improves convergence strongly. **Linear and nonlinear variation are complementary.**

### 5.5 Helium: checking $\langle1/r_{12}\rangle$ by Monte Carlo

**Algorithm.** For the product of 1s orbitals with charge $Z$, $|\mathbf r_i|$ is Gamma-distributed (shape 3, scale $1/2Z$) and the directions are uniform. Sample $10^6$ electron pairs and average $1/|\mathbf r_1-\mathbf r_2|$.
The statistical error is the standard deviation divided by $\sqrt n$.
""")

code(r'''
Zt = 27 / 16
n_mc = 1_000_000


def sample(n):
    r = rng.gamma(3.0, 1 / (2 * Zt), size=n)
    v = rng.normal(size=(n, 3))
    return r[:, None] * v / np.linalg.norm(v, axis=1)[:, None]


inv_r12 = 1 / np.linalg.norm(sample(n_mc) - sample(n_mc), axis=1)
mc_mean, mc_err = inv_r12.mean(), inv_r12.std() / np.sqrt(n_mc)
print(f"Monte Carlo <1/r12> = {mc_mean:.5f} +- {mc_err:.5f};  exact 5Z/8 = {5 * Zt / 8:.5f};  deviation {abs(mc_mean - 5 * Zt / 8) / mc_err:.2f} sigma")

E_accepted = -2.903724377          # non-relativistic, infinite nuclear mass (Pekeris 1959; Drake 2006)
E_var_He = float(E_He_min)
E_pt1 = -4 + 5 / 4                 # unscreened Z = 2 plus first-order repulsion
E_HeII = -2.0
rows = [("no repulsion (Z = 2)", -4.0), ("1st-order PT (Z = 2)", E_pt1), ("variational Z_eff = 27/16", E_var_He), ("accepted", E_accepted)]
print(f"{'method':<28} {'E (Ha)':>10} {'ionization energy (eV)':>23}")
for name, E in rows:
    print(f"{name:<28} {E:>10.5f} {(E_HeII - E) * constants.physical_constants['Hartree energy in eV'][0]:>23.3f}")
He_rel_err = (E_var_He - E_accepted) / abs(E_accepted)
print(f"variational error: {E_var_He - E_accepted:.4f} Ha ({He_rel_err * 100:.2f}% of the total energy, but {(E_var_He - E_accepted) / (E_HeII - E_accepted) * 100:.1f}% of the ionization energy)")
assert abs(mc_mean - 5 * Zt / 8) < 4 * mc_err and E_var_He > E_accepted and abs(E_var_He + (27 / 16)**2) < 1e-14
''')

md(r"""
The screened-charge estimate is 1.9 % above the accepted total energy, a respectable result for one parameter. It is a rigorous upper bound, unlike first-order perturbation theory. For the
**ionization energy**, the chemically relevant quantity, the error is 6 %. Variational errors in total energies are often large compared with energy *differences*. Reaching chemical accuracy needs
correlated trial functions that depend explicitly on $r_{12}$ (Hylleraas; Level 3).

## 6. Comparison of numerical methods

| Method | Quartic $E_0$ error | Strength | Weakness |
|---|---|---|---|
| Gaussian, 1 parameter (SymPy) | $1.4\times10^{-2}$ | analytic, transparent | limited flexibility |
| 3-parameter quadrature + optimizer | see §5.3 | flexible ansatz | nonlinear optimization, local minima |
| Rayleigh–Ritz, 40 HO functions | $<10^{-7}$ | linear algebra; excited states; interleaving | needs a good basis |
| FD (reference) | $\sim10^{-10}$ with Richardson | systematic | 1D/few-D only |
""")

code(r'''
print(f"1-param error {var1['quartic'][0] - E_quartic[0]:.2e} | 3-param error {var_multi[3][0] - E_quartic[0]:.2e} | Ritz N=40 error {spec[40][0] - E_quartic[0]:.2e}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
al = np.linspace(0.2, 2.0, 300)
for name, f_E, Eex, c in [("harmonic", lambda a_: a_ / 2 + 1 / (8 * a_), 0.5, "C0"),
                          ("quartic", lambda a_: a_ / 2 + 3 / (16 * a_**2), E_quartic[0], "C1"),
                          ("linear |x|", lambda a_: a_ / 2 + 1 / np.sqrt(2 * np.pi * a_), lin_exact0, "C2")]:
    axs[0].plot(al, f_E(al), color=c, label=name)
    axs[0].axhline(Eex, color=c, ls=":", lw=1)
axs[0].set_ylim(0.4, 1.4); axs[0].set_xlabel(r"$\alpha$"); axs[0].set_ylabel(r"$E(\alpha)$"); axs[0].legend(fontsize=8)
axs[0].set_title("Gaussian trial energies (dotted: exact)")
for k in range(4):
    axs[1].plot(list(Ns)[k:], [spec[N][k] for N in list(Ns)[k:]], "o-", ms=3, label=f"$E_{k}$")
    axs[1].axhline(E_quartic[k], color="gray", ls=":", lw=0.8)
axs[1].set_ylim(0.5, 9); axs[1].set_xlim(0, 25); axs[1].set_xlabel("basis size N"); axs[1].set_ylabel("Ritz eigenvalue")
axs[1].legend(fontsize=8); axs[1].set_title("Rayleigh-Ritz: monotone, interleaved upper bounds")
Zg = np.linspace(1.2, 2.4, 200)
axs[2].plot(Zg, Zg**2 - 27 / 8 * Zg, label=r"$E(Z)=Z^2-\frac{27}{8}Z$")
axs[2].axhline(E_accepted, color="k", ls="--", lw=1, label="accepted -2.9037 Ha")
axs[2].plot([27 / 16], [E_var_He], "ro", label=r"$Z_\mathrm{eff}=27/16$")
axs[2].set_xlabel("Z"); axs[2].set_ylabel("E (Ha)"); axs[2].legend(fontsize=8); axs[2].set_title("Helium: screened-charge variational estimate")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(alpha=0.9, beta=0.0):
    print(f"E(alpha={alpha:.3f}, beta={beta:.3f}) = {E_trial([alpha, beta], 2):.8f}   (exact {E_quartic[0]:.8f})")


try:
    import ipywidgets as widgets
    widgets.interact(explore, alpha=widgets.FloatSlider(value=0.9, min=0.3, max=2.0, step=0.01), beta=widgets.FloatSlider(value=0.0, min=-0.5, max=1.0, step=0.01))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: shaping a trial function by hand

Be the optimizer. The trial function is $\psi\propto(1+\beta x^2)\,e^{-\alpha x^2}$ in units $\hbar=m=1$. Parameters: $\alpha$, $\beta$, the potential, and its strength $g$.

**Experiments:** (1) For the quartic well, minimize the energy with $\beta=0$ first and then with both parameters. How much does each step gain? (2) Compare the *energy* error with the *overlap* error: which is smaller, and why? (3) Try the double well. Which values of $\beta$ help, and what does the trial function look like?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_trial(alpha=1.0, beta=0.0, potential="quartic", strength=1.0):
    from scipy.linalg import eigh_tridiagonal
    x = np.linspace(-7, 7, 1401); h = x[1] - x[0]
    v = {"harmonic": 0.5 * strength * x**2, "quartic": strength * x**4, "linear |x|": strength * np.abs(x), "double well": strength * (x**2 - 1.5) ** 2}[potential]
    w, u = eigh_tridiagonal(1 / h**2 + v, -0.5 / h**2 * np.ones(x.size - 1), select="i", select_range=(0, 0))
    exact = u[:, 0] / np.sqrt(h) * np.sign(u[x.size // 2, 0])
    def energy(a, b):
        g = (1 + b * x**2) * np.exp(-a * x**2); dg = (2 * b * x - 2 * a * x * (1 + b * x**2)) * np.exp(-a * x**2)
        return np.sum(0.5 * dg**2 + v * g**2) / np.sum(g**2), g / np.sqrt(np.sum(g**2) * h)
    e, psi = energy(alpha, beta)
    if np.sum(psi * exact) < 0:
        psi = -psi
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(x, exact, "k--", label="exact"); ax[0].plot(x, psi, "C3", label="trial"); ax[0].set(xlabel="$x$", ylabel="$\\psi$", xlim=(-4, 4)); ax[0].legend()
    aa = np.linspace(0.1, 4, 120); ax[1].plot(aa, [energy(a, beta)[0] for a in aa]); ax[1].axhline(w[0], color="k", ls="--"); ax[1].plot(alpha, e, "ro")
    ax[1].set(xlabel="$\\alpha$", ylabel="$\\langle H\\rangle$", title=f"energy at $\\beta={beta:g}$ (dashed: exact)", ylim=(w[0] - 0.1 * abs(w[0]) - 0.05, w[0] + 3 * abs(w[0]) + 0.5))
    plt.tight_layout(); plt.show()
    print(f"E_trial = {e:.5f}, E_exact = {w[0]:.5f}, excess {e - w[0]:.5f}; 1 - |overlap|^2 = {1 - (np.sum(psi * exact) * h) ** 2:.5f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_trial, alpha=widgets.FloatSlider(value=1.0, min=0.1, max=4.0, step=0.05, continuous_update=False),
                     beta=widgets.FloatSlider(value=0.0, min=-1.0, max=5.0, step=0.05, continuous_update=False),
                     potential=widgets.Dropdown(options=['quartic', 'harmonic', 'linear |x|', 'double well'], value='quartic'),
                     strength=widgets.FloatSlider(value=1.0, min=0.1, max=4.0, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_trial()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Insight beats brute force.** A single well-chosen parameter, such as the screened charge, captures most of the physics of helium. The value $Z_\text{eff}=27/16$ quantifies how much one electron shields the
other. The method also shows what is missing: the trial function ignores correlation (electrons avoid each other), which accounts for the remaining 0.056 Ha, the *correlation energy*.

**Upper bounds and their limits.** The bound property allows ranking trial functions without knowing the answer. But a low energy does not guarantee good observables. Energies are second-order accurate, while
$\langle x^2\rangle$, dipole moments and densities are only first-order accurate.

**Excited states.** Hylleraas–Undheim–MacDonald makes linear variation reliable for excited states too. It is the foundation of configuration-interaction and basis-set methods in chemistry, and of the
Ritz values in Lanczos solvers.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: is the negative hydrogen ion stable?

**Problem.** The light of the Sun is absorbed mainly by H$^-$ ions in its atmosphere. This is only possible if a proton binds *two* electrons, that is, if the energy lies below $-0.5$ hartree (hydrogen atom plus a free electron). Does it? A variational calculation gives an upper bound, so *one* good trial function is a proof.

**Method.** We compare three levels of theory for a nuclear charge $Z=1$:
1. the screened product $e^{-\zeta(r_1+r_2)}$ of §4.4, with $E=-(Z-\tfrac5{16})^2$;
2. Chandrasekhar's "in–out" function $e^{-ar_1-br_2}+e^{-br_1-ar_2}$ (1944), where the two electrons sit at different distances;
3. Hylleraas functions $e^{-ks}s^it^{2j}u^m$, with $s=r_1+r_2$, $t=r_1-r_2$, $u=r_{12}$. They contain the electron–electron distance explicitly and lead to a generalized eigenvalue problem (§4.3).

All integrals are elementary. For the Hylleraas basis, $\int_0^\infty\!ds\int_0^s\!du\int_0^u\!dt\;s^at^bu^ce^{-2ks}=\dfrac{(a+b+c+2)!}{(b+1)(b+c+2)(2k)^{a+b+c+3}}$.
""")

code(r'''
from math import factorial
from scipy.linalg import eigh
from scipy.optimize import minimize, minimize_scalar
from scipy import constants as SI

def E_inout(p, Z=1.0):
    """Energy of exp(-a r1 - b r2) + exp(-b r1 - a r2)."""
    a, b = np.abs(p)
    I = lambda q: 8 * np.pi / q**3                                          # int exp(-q r) d3r
    K = lambda q: 4 * np.pi / q**2                                          # int exp(-q r)/r d3r
    J = lambda p_, q: 4 * np.pi * (8 * np.pi / q**3 * (1 / p_**2 - 1 / (p_ + q) ** 2) - 8 * np.pi / (q**2 * (p_ + q) ** 3))   # with 1/r12
    c = a + b
    norm = I(2 * a) * I(2 * b) + I(c) ** 2
    # -1/2 nabla^2 e^{-qr} = (-q^2/2 + q/r) e^{-qr}
    one = -(a**2 + b**2) / 2 * norm + (a - Z) * K(2 * a) * I(2 * b) + (b - Z) * I(2 * a) * K(2 * b) + (a + b - 2 * Z) * K(c) * I(c)
    return (one + J(2 * a, 2 * b) + J(c, c)) / norm

def hylleraas(k, basis, Z=1.0):
    """Lowest energy in the basis exp(-k s) s^i t^(2j) u^m."""
    def integral(terms):
        return sum(c * factorial(a + b + d + 2) / ((b + 1) * (b + d + 2) * (2 * k) ** (a + b + d + 3)) for (a, b, d), c in terms.items() if c != 0)
    def mul(p, q):
        out = {}
        for (a, b, c), x in p.items():
            for (d, e, f), y in q.items():
                out[a + d, b + e, c + f] = out.get((a + d, b + e, c + f), 0) + x * y
        return out
    def add(*ps):
        out = {}
        for p in ps:
            for key, x in p.items():
                out[key] = out.get(key, 0) + x
        return out
    f = [{(i, 2 * j, m): 1.0} for i, j, m in basis]
    ds = [add({(i, 2 * j, m): -k}, {(i - 1, 2 * j, m): i} if i else {}) for i, j, m in basis]
    dt = [{(i, 2 * j - 1, m): 2 * j} if j else {} for i, j, m in basis]
    du = [{(i, 2 * j, m - 1): m} if m else {} for i, j, m in basis]
    vol = {(2, 0, 1): 1.0, (0, 2, 1): -1.0}                                 # u (s^2 - t^2)
    su, tu = {(1, 0, 2): 1.0, (1, 2, 0): -1.0}, {(2, 1, 0): 1.0, (0, 1, 2): -1.0}   # s(u^2 - t^2), t(s^2 - u^2)
    pot = {(1, 0, 1): -4.0 * Z, (2, 0, 0): 1.0, (0, 2, 0): -1.0}
    nb = len(basis); Hm, Sm = np.zeros((nb, nb)), np.zeros((nb, nb))
    for p in range(nb):
        for q in range(p, nb):
            kin = add(mul(ds[p], ds[q]), mul(dt[p], dt[q]), mul(du[p], du[q]))
            cross = add(mul(su, add(mul(du[p], ds[q]), mul(du[q], ds[p]))), mul(tu, add(mul(du[p], dt[q]), mul(du[q], dt[p]))))
            ff = mul(f[p], f[q])
            Hm[p, q] = Hm[q, p] = integral(add(mul(vol, kin), cross, mul(pot, ff)))
            Sm[p, q] = Sm[q, p] = integral(mul(vol, ff))
    d = 1 / np.sqrt(np.diag(Sm))
    return eigh(Hm * np.outer(d, d), Sm * np.outer(d, d), eigvals_only=True)[0]

E_scr = -(1 - 5 / 16) ** 2
opt_io = minimize(E_inout, (1.0, 0.3), method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-12))
hyl_check = hylleraas(1.7, [(0, 0, 0)], Z=2) - (1.7**2 - 4 * 1.7 + 5 / 8 * 1.7)      # known one-term helium energy
print(f"Hylleraas code against the one-term helium formula: {hyl_check:.1e}")
print(f"screened product:         {E_scr:.6f} Ha")
print(f"in-out function:          {opt_io.fun:.6f} Ha   (a = {max(opt_io.x):.4f}, b = {min(opt_io.x):.4f})")
E_hyl = {}
for deg in (1, 2, 3, 4):
    bas = [(i, j, m) for i in range(deg + 1) for j in range(deg // 2 + 1) for m in range(deg + 1) if i + 2 * j + m <= deg]
    best = minimize_scalar(lambda k: hylleraas(k, bas), bounds=(0.35, 1.2), method="bounded", options=dict(xatol=1e-4))
    E_hyl[deg] = best.fun
    print(f"Hylleraas, {len(bas):2d} functions:  {best.fun:.6f} Ha   (k = {best.x:.3f})")
Ha_eV = SI.physical_constants["Hartree energy in eV"][0]
EA = (-0.5 - E_hyl[4]) * Ha_eV
print(f"electron affinity >= {EA:.3f} eV; detachment threshold {SI.h * SI.c / SI.e / EA * 1e9:.0f} nm")
''')

md(r"""
**Conclusion.** Yes: H$^-$ is stable. The screened product gives $-0.473$ Ha and would *wrongly* suggest that the second electron is not bound; an upper bound above $-0.5$ proves nothing. Chandrasekhar's function gives $-0.5133$ Ha, below the threshold, and therefore *proves* binding. Its parameters ($a=1.04$, $b=0.28$) show the physics: one electron stays close to the proton and the other is far away.
The 22-term Hylleraas function reaches $-0.52767$ Ha (exact nonrelativistic value: $-0.52775$ Ha). The resulting electron affinity of 0.753 eV is close to the measured 0.754 eV. Light with a wavelength below about 1650 nm can detach the electron, so H$^-$ absorbs over the whole visible and near-infrared range, which makes it the main source of opacity in the solar photosphere.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is the Gaussian trial function exact for the harmonic oscillator?
2. Why can first-order perturbation theory for helium not be trusted as an upper bound?
3. What happens if a trial function is chosen orthogonal to the exact ground state?

### B. Guided mathematical exercises
4. Derive $E(Z)=Z^2-\frac{27}{8}Z$, including the integral $\langle1/r_{12}\rangle=\frac58Z$.
5. Prove the quadratic error property $E[\phi_0+\epsilon\chi]-E_0=O(\epsilon^2)$.
6. Use the trial function $\psi=x\,e^{-\alpha x^2}$ to obtain an upper bound for the first excited state of the quartic oscillator. Why is it rigorous?

### C. Programming exercises
7. Implement linear variation for the quartic oscillator with a basis of shifted Gaussians (non-orthogonal, $\mathsf S\neq\mathbb 1$), and compare with the HO basis.
8. Apply the screened-charge method to H$^-$ ($Z=1$, two electrons). Does it predict a bound ion? (Accepted: $E=-0.5278$ Ha; Pekeris, 1962.)

### D. Numerical investigation
9. Study the convergence of the Ritz $E_0$ with $N$ for $\omega=0.5,1,2,4$. Which $\omega$ is best for large $N$?
10. Compute $\langle x^2\rangle$ and $\langle x^4\rangle$ from the Ritz eigenvectors and compare their convergence with that of the energy.

### E. Independent problem
11. **Lithium-like ions.** Use a product trial function with separate screened charges for the 1s² and 2s electrons (ignoring exchange subtleties), and estimate the ionization energy of Li.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.2–§5.4 for the potential $V=\frac12x^2+\lambda x^4$ with $\lambda=0.1$ and $\lambda=10$. Which method works best in each regime?

### Level 2 — Independent investigation: basis optimization
For the quartic oscillator, optimize both the basis frequency and the basis size to reach $10^{-10}$ with the fewest functions. Compare with a basis of HO functions with a scaled coordinate chosen from the virial theorem.

### Level 3 — Research question: multi-parameter trial functions for helium
*Hypothesis:* "Adding explicit electron–electron correlation through a Hylleraas-type trial function $\Psi=e^{-\zeta(r_1+r_2)}(1+c\,r_{12})$ lowers the helium energy below $-2.89$ Ha, i.e. it recovers most of
the correlation energy missed by the screened-charge function."

Evaluate the expectation values in Hylleraas coordinates $(s,t,u)$ (symbolically or by Monte Carlo), optimize $\zeta$ and $c$, and compare with Hylleraas (1929) and with the accepted value.
""")

md(r"""
## 11. References

### Foundational
1. E. A. Hylleraas, "Neue Berechnung der Energie des Heliums im Grundzustande, sowie des tiefsten Terms von Ortho-Helium", *Z. Phys.* **54**, 347 (1929).
2. E. A. Hylleraas and B. Undheim, "Numerische Berechnung der 2S-Terme von Ortho- und Par-Helium", *Z. Phys.* **65**, 759 (1930).
3. J. K. L. MacDonald, "Successive approximations by the Rayleigh–Ritz variation method", *Phys. Rev.* **43**, 830 (1933).
4. C. L. Pekeris, "1¹S and 2³S states of helium", *Phys. Rev.* **115**, 1216 (1959).
5. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), ch. 8.

### Further reading (optional)
6. G. W. F. Drake (ed.), *Springer Handbook of Atomic, Molecular, and Optical Physics*, Springer (2006), ch. 11 (high-precision calculations for helium).
7. A. Szabo and N. S. Ostlund, *Modern Quantum Chemistry*, Dover (1996), ch. 1–3.
""")

self_test_cell(B, r'''
checks["real problem: H- is bound (bounds decrease and stay above -0.527751 Ha)"] = abs(hyl_check) < 1e-12 and E_scr > -0.5 > opt_io.fun > E_hyl[2] > E_hyl[3] > E_hyl[4] > -0.527751 and abs(opt_io.fun + 0.5133) < 1e-4 and E_hyl[4] < -0.527  # added: real-world
checks["SymPy: harmonic Gaussian exact, <1/r12> = 5Z/8, Z_eff = 27/16"] = results_sym["harmonic"][1] == smp.Rational(1, 2) and Vee == smp.Rational(5, 8) * Z and Z_opt == smp.Rational(27, 16)
checks["FD reference agrees with Airy exact value"] = abs(E_lin[0] - lin_exact0) < 1e-6
checks["one-parameter results are upper bounds"] = upper1
checks["quadrature reproduces SymPy (3/4)^(4/3)"] = abs(var_multi[1][0] - var1["quartic"][0]) < 1e-9
checks["more parameters lower the energy, still upper bounds"] = mono_multi
checks["Hylleraas-Undheim-MacDonald interleaving"] = inter_ok
checks["Ritz eigenvalues are upper bounds"] = upper_ok
checks["Ritz converges (N = 40, 1e-7)"] = abs(spec[40][0] - E_quartic[0]) < 1e-7
checks["Monte Carlo <1/r12> = 5Z/8"] = abs(mc_mean - 5 * Zt / 8) < 4 * mc_err
checks["helium: E_var = -(27/16)^2 above accepted value"] = E_var_He > E_accepted and abs(E_var_He + (27 / 16)**2) < 1e-14
''')

OUTPUT = B.save("notebooks/05_approximation_methods/AP-01_variational_method.ipynb")
