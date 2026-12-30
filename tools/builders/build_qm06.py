"""Builder for QM-06: Gaussian Potential."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("QM-06", "Gaussian Potential", module=1, week=3)
md, code = B.md, B.code

header(B, [
    ("Physical problem", r"Bound states of the smooth attractive well $V(x)=-V_0\,e^{-x^2/2\sigma^2}$, which has no closed-form solution"),
    ("Analytical methods", "Scaling to a single dimensionless parameter; harmonic (deep-well) and weak-binding (shallow-well) limits; semiclassical state counting"),
    ("Numerical methods", "Finite differences · matrix Numerov · two-sided Numerov shooting with node counting"),
    ("Prerequisites", "QM-01 (FD), QM-02 (Numerov, shooting, domain truncation), QM-03 (harmonic oscillator)"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, runs in well under a minute"),
], ["Finite differences", "Matrix Numerov", "Two-sided shooting with node counting",
    "Verification without an exact solution"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Reduce** a two-parameter problem ($V_0$, $\sigma$) to a single dimensionless strength $\lambda=\sigma\sqrt{2mV_0}/\hbar$ by scaling.
2. **Derive** the deep-well (harmonic) and shallow-well (weak-binding) limits analytically and use them as benchmarks.
3. **Implement** a general two-sided shooting method that works for any 1D potential, with a pole-free matching condition and node counting.
4. **Show** that the shooting method and the matrix Numerov method solve the *same* discrete problem, and verify that they agree to machine precision.
5. **Verify** numerical results when no exact solution exists, by cross-validating independent methods, checking convergence orders, and comparing with asymptotic limits.
6. **Map** the bound-state spectrum as a function of the well strength and explain how bound states emerge from the continuum.
""")

md(r"""
## 2. Physical background

Most realistic potentials are **smooth** and have **no closed-form solution**. The Gaussian well is a convenient
prototype: it models short-range attractive interactions (e.g. effective nuclear or atom–atom potentials, optical
dipole traps formed by a focused laser beam, or a smooth quantum dot) and is often used as a regularized version of
the delta-function potential.

Because no exact answer exists, this notebook focuses on the question every computational physicist faces:
**how do we know the numbers are right?** We answer it in three independent ways: (i) convergence studies with the
expected order, (ii) agreement between methods with different error characteristics, and (iii) agreement with
analytically known limiting cases.

**Questions investigated**

1. How many bound states does a Gaussian well support, and how do they depend on depth and width?
2. How does the spectrum interpolate between the harmonic limit and the delta-function limit?
3. Which method is most efficient for smooth potentials?
""")

md(r"""
## 3. Mathematical formulation

$$
\hat H = -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} - V_0\,e^{-x^2/2\sigma^2},\qquad V_0>0,
$$

with bound states for $-V_0<E<0$ and $\psi\to0$ as $|x|\to\infty$ (decay $\sim e^{-\kappa|x|}$, $\kappa=\sqrt{-2mE}/\hbar$).

### 3.1 Scaling

With $x = \sigma y$ and $E = V_0\varepsilon$ the TISE becomes

$$
-\frac{1}{\lambda^2}\psi''(y) - e^{-y^2/2}\psi = \varepsilon\,\psi,\qquad \lambda = \frac{\sigma\sqrt{2mV_0}}{\hbar}.
$$

All Gaussian wells with the same $\lambda$ have the same spectrum $E_n/V_0 = \varepsilon_n(\lambda)$. A deep narrow well
and a shallow wide one are equivalent if $V_0\sigma^2$ is the same.

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$, $m$ | Planck constant, mass | 1 |
| $\sigma$ | width of the well | `SIGMA = 1` |
| $V_0$ | depth | `V0 = 10` (default), scanned |
| $\lambda$ | dimensionless strength $\sigma\sqrt{2mV_0}/\hbar$ | $\sqrt{20}\approx4.47$ |
| $X$ | half-length of the computational domain | chosen from $\kappa$ |
""")

code(STANDARD_IMPORTS + r'''
from scipy.optimize import brentq
from scipy.integrate import quad

HBAR = MASS = 1.0
SIGMA = 1.0
V0 = 10.0


def potential(x, V0=V0, sigma=SIGMA):
    return -V0 * np.exp(-x**2 / (2 * sigma**2))


lam = SIGMA * np.sqrt(2 * MASS * V0) / HBAR
print(f"numpy {np.__version__} | scipy {scipy.__version__}")
print(f"dimensionless strength lambda = {lam:.4f}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Deep-well limit: harmonic approximation

For $\lambda\gg1$ the low-lying states sit near the bottom, where
$V\approx -V_0 + \frac{V_0}{2\sigma^2}x^2 - \frac{V_0}{8\sigma^4}x^4$. The harmonic part gives
$\omega = \sqrt{V_0/(m\sigma^2)}$ and

$$
E_n \approx -V_0 + \hbar\omega\Big(n+\tfrac12\Big)\quad\Longleftrightarrow\quad \varepsilon_n\approx -1 + \frac{2n+1}{\sqrt{2}\,\lambda}
$$

since $\hbar\omega/V_0 = \hbar/(\sigma\sqrt{mV_0}) = \sqrt{2}/\lambda$.

First-order perturbation theory in the quartic term (QM-04, $\langle n|x^4|n\rangle = \tfrac34\ell^4(2n^2+2n+1)$ with
$\ell^2 = \hbar/m\omega$) adds

$$
\Delta E_n^{(1)} = -\frac{V_0}{8\sigma^4}\cdot\frac34\ell^4(2n^2+2n+1) = -\frac{3\hbar^2}{32 m\sigma^2}(2n^2+2n+1)\quad\Longleftrightarrow\quad \Delta\varepsilon_n^{(1)} = -\frac{3(2n^2+2n+1)}{16\lambda^2}.
$$

### 4.2 Shallow-well limit: weak binding

For $\lambda\ll1$ the single bound state is very extended ($1/\kappa\gg\sigma$), so the particle sees the well as a
delta function of the same integrated strength $g = \int V\,dx = -V_0\sigma\sqrt{2\pi}$. The delta potential
$g\,\delta(x)$ has one bound state with $E = -\frac{mg^2}{2\hbar^2}$, so

$$
E_0 \approx -\frac{m}{2\hbar^2}\Big(\int V\,dx\Big)^2 = -\pi\frac{mV_0^2\sigma^2}{\hbar^2}\quad\Longleftrightarrow\quad\varepsilon_0\approx-\frac{\pi}{2}\lambda^2 .
$$

This is the 1D theorem that **any** attractive well binds, with binding energy quadratic in its strength.

**Next order.** Write $u = 2mV/\hbar^2$ and $E=-\hbar^2\kappa^2/2m$. The bound state solves the integral equation
$\psi(x) = -\frac{1}{2\kappa}\int e^{-\kappa|x-y|}u(y)\psi(y)\,dy$. Taking $\psi\approx\psi(0)$ and $e^{-\kappa|x-y|}\approx1$
reproduces $2\kappa = -\int u$. Keeping the $O(\kappa)$ terms, iterating once and using the leading-order relation gives

$$
2\kappa = -\int u\,dx - \frac12\iint u(x)\,|x-y|\,u(y)\,dx\,dy + O(u^3).
$$

The double integral is $2\pi\sigma^2\,\mathbb E|x-y|$ for independent $x,y\sim\mathcal N(0,\sigma^2)$, that is,
$2\pi\sigma^2\cdot 2\sigma/\sqrt\pi = 4\sqrt\pi\,\sigma^3$ times $(\lambda^2/\sigma^2)^2$. Hence

$$
\kappa\sigma = \sqrt{\tfrac{\pi}{2}}\,\lambda^2\big(1-\sqrt{2}\,\lambda^2\big)+O(\lambda^6),\qquad
\varepsilon_0 \approx -\frac{\pi}{2}\lambda^2\big(1-\sqrt{2}\,\lambda^2\big)^2 .
$$

The finite width *reduces* the binding: the relative correction $1-\varepsilon_0/\varepsilon_0^{(\delta)}\approx2\sqrt{2}\,\lambda^2$ is
already 6 % at $\lambda=0.15$. §7.1 verifies both orders numerically.

### 4.3 Counting bound states semiclassically

The Bohr–Sommerfeld rule (AP-03) at the threshold $E=0$ estimates the number of bound states as

$$
N_\text{bound}\approx\Big\lfloor\frac{1}{\pi\hbar}\int_{-\infty}^{\infty}\sqrt{2m|V(x)|}\,dx + \frac12\Big\rfloor ,\qquad
\frac{1}{\pi\hbar}\int\sqrt{2mV_0}\,e^{-x^2/4\sigma^2}dx = \frac{2\lambda}{\sqrt\pi}.
$$
""")

code(r'''
xs = smp.symbols("x", real=True)
s_, V0s, m_, hb = smp.symbols("sigma V_0 m hbar", positive=True)
Vs = -V0s * smp.exp(-xs**2 / (2 * s_**2))
g = smp.integrate(Vs, (xs, -smp.oo, smp.oo))
action = smp.integrate(smp.sqrt(2 * m_ * V0s) * smp.exp(-xs**2 / (4 * s_**2)), (xs, -smp.oo, smp.oo)) / (smp.pi * hb)
quartic = smp.series(Vs, xs, 0, 6).removeO()
print("int V dx            =", smp.simplify(g))
print("E_0 (delta limit)   =", smp.simplify(-m_ * g**2 / (2 * hb**2)))
print("semiclassical count =", smp.simplify(action), " (+1/2)")
print("Taylor expansion    =", quartic)
assert smp.simplify(g + V0s * s_ * smp.sqrt(2 * smp.pi)) == 0
lam_s = s_ * smp.sqrt(2 * m_ * V0s) / hb
assert smp.simplify(action - 2 * lam_s / smp.sqrt(smp.pi)) == 0
''')

md(r"""
## 5. Numerical methods

All three methods use a symmetric domain $[-X, X]$ with $\psi(\pm X)=0$. The truncation error is
$\propto e^{-2\kappa(X - x_t)}$ (QM-02), so we choose $X$ such that $\kappa_\text{min}X\gtrsim 20$ for the most weakly bound
state we want.

### 5.1 Finite differences

The three-point FD Hamiltonian, second order, with sparse shift-invert diagonalization. The potential is smooth, so
the order is clean $O(h^2)$.
""")

code(r'''
def grid(N, X):
    h = 2 * X / (N + 1)
    return -X + h * np.arange(1, N + 1), h


def fd_levels(N, X, k, V0=V0, sigma=SIGMA):
    x, h = grid(N, X)
    t = HBAR**2 / (2 * MASS * h**2)
    H = sp.diags([-t * np.ones(N - 1), 2 * t + potential(x, V0, sigma), -t * np.ones(N - 1)], [-1, 0, 1], format="csc")
    return np.sort(spla.eigsh(H, k=k, sigma=-V0, which="LM", return_eigenvectors=False))


# How many bound states? Count negative eigenvalues of a fine FD calculation.
X_dom = 16.0
E_probe = fd_levels(4095, X_dom, 8)
n_bound = int(np.sum(E_probe < 0))
print("lowest FD eigenvalues:", np.round(E_probe, 6))
print(f"bound states: {n_bound}   semiclassical estimate floor(2 lambda/sqrt(pi) + 1/2) = {int(np.floor(2 * lam / np.sqrt(np.pi) + 0.5))}")
''')

md(r"""
### 5.2 Matrix Numerov

The generalized eigenproblem of QM-02, $\big[-\frac{\hbar^2}{2m}\mathsf A + \mathsf B\mathsf V\big]\boldsymbol\psi = E\,\mathsf B\boldsymbol\psi$,
with $\mathsf A = h^{-2}\,\mathrm{tridiag}(1,-2,1)$ and $\mathsf B = \tfrac1{12}\mathrm{tridiag}(1,10,1)$. For a smooth
potential it is fourth-order accurate at the same cost as FD.
""")

code(r'''
def numerov_levels(N, X, k, V0=V0, sigma=SIGMA):
    x, h = grid(N, X)
    e = np.ones(N)
    A = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1]) / h**2
    Bm = sp.diags([e[:-1], 10 * e, e[:-1]], [-1, 0, 1]) / 12.0
    H = (-HBAR**2 / (2 * MASS) * A + Bm @ sp.diags(potential(x, V0, sigma))).tocsc()
    E = spla.eigs(H, k=k, M=Bm.tocsc(), sigma=-V0, which="LM", return_eigenvectors=False)
    return np.sort(E.real)


N_list = 2**np.arange(7, 13) - 1
fd_E = np.array([fd_levels(N, X_dom, n_bound) for N in N_list])
nu_E = np.array([numerov_levels(N, X_dom, n_bound) for N in N_list])
E_ref = nu_E[-1] + (nu_E[-1] - nu_E[-2]) / 15           # Richardson for an O(h^4) method
err_fd = np.max(np.abs(fd_E - E_ref), axis=1)
err_nu = np.max(np.abs(nu_E - E_ref), axis=1)
p_fd = np.log2(err_fd[:-1] / err_fd[1:])
p_nu = np.log2(err_nu[:-2] / err_nu[1:-1])
print(f"{'N':>6} {'FD error':>11} {'Numerov error':>14}")
for N, a, b in zip(N_list, err_fd, err_nu):
    print(f"{N:>6} {a:>11.3e} {b:>14.3e}")
print("FD orders     :", np.round(p_fd, 3))
print("Numerov orders:", np.round(p_nu, 3))
assert np.allclose(p_fd[1:], 2.0, atol=0.05) and np.allclose(p_nu[1:], 4.0, atol=0.1)
''')

md(r"""
For this smooth potential Numerov is cleanly fourth order. Compare QM-02, where the discontinuity reduced it to
second order.

### 5.3 Two-sided shooting with node counting

#### 5.3.1 Why two-sided?

For a general (not necessarily symmetric) potential we cannot use parity. Each side of the domain is classically
forbidden, and integrating *outward* through a forbidden region is unstable (QM-02). The standard remedy is to
integrate **inward from both ends** and match in the classically allowed region.

1. **Left solution** $\psi_L$: start at $x_0=-X$ with $\psi_0 = 0$, $\psi_1 = \delta$ (any small number) and run
   the Numerov recursion to the right, up to a matching index $m$.
2. **Right solution** $\psi_R$: start at $x_{N+1} = X$ and run the recursion to the left, down to index $m$.
3. **Match**: an eigenvalue requires $\psi_L$ and $\psi_R$ to be the same solution, i.e. proportional.

#### 5.3.2 A pole-free matching condition

The usual condition, equality of logarithmic derivatives $\psi'_L/\psi_L = \psi'_R/\psi_R$, has poles wherever
$\psi=0$. Instead we use the **discrete Wronskian (Casoratian)** at the matching point,

$$
W(E) = \frac{\psi_L(x_{m+1})\psi_R(x_m) - \psi_R(x_{m+1})\psi_L(x_m)}{\lVert(\psi_L(x_m),\psi_L(x_{m+1}))\rVert\,\lVert(\psi_R(x_m),\psi_R(x_{m+1}))\rVert}.
$$

$W=0$ means that the two solutions are proportional on two consecutive points. Since both obey the same three-term
Numerov recursion, they then coincide everywhere: the combined function solves the **discrete** Numerov equations
with $\psi(\pm X)=0$. Hence

> **The shooting eigenvalues are exactly the eigenvalues of the matrix Numerov problem on the same grid.**

This is a strong verification: two implementations with completely different algorithms (root finding vs.
diagonalization) must agree to round-off. The normalization makes $W(E)$ smooth and bounded.

#### 5.3.3 Node counting

The total number of sign changes of the combined solution identifies the quantum number $n$ (Sturm oscillation
theorem). We locate the roots of $W(E)$ by a coarse scan followed by Brent's method, with the matching point kept
**fixed** during the search (W depends on it), and then use the node count to label and validate each state.
Node counting can also bracket the $n$-th state by bisection on $E$ (Exercise 8); since the count changes where
$\psi_L$ or $\psi_R$ crosses zero near the matching point, such brackets must be refined on $W(E)$ afterwards.
""")

code(r'''
def numerov_sweep(f, h, psi0, psi1):
    """Run the Numerov recursion psi'' = f psi along the array f (given in integration order)."""
    c = h**2 / 12.0
    w = 1 - c * f
    psi = np.empty(len(f))
    psi[0], psi[1] = psi0, psi1
    for j in range(1, len(f) - 1):
        psi[j + 1] = (2 * (1 + 5 * c * f[j]) * psi[j] - w[j - 1] * psi[j - 1]) / w[j + 1]
        if abs(psi[j + 1]) > 1e150:                 # rescale to avoid overflow (solution is defined up to a factor)
            psi[: j + 2] *= 1e-150
    return psi


def shoot(E, N, X, V0=V0, sigma=SIGMA, match=None):
    """Return (W(E), nodes, x, psi_combined) for the two-sided Numerov shooting on the grid with N interior points."""
    x_full = np.linspace(-X, X, N + 2)                    # includes the boundary points
    h = x_full[1] - x_full[0]
    f = 2 * MASS / HBAR**2 * (potential(x_full, V0, sigma) - E)
    if match is None:                                     # rightmost classical turning point (or centre)
        allowed = np.nonzero(f < 0)[0]
        match = allowed[-1] if len(allowed) else (N + 1) // 2
    match = int(np.clip(match, 2, N - 1))
    psiL = numerov_sweep(f[: match + 2], h, 0.0, 1e-12)
    psiR = numerov_sweep(f[match:][::-1], h, 0.0, 1e-12)[::-1]
    a, b = psiL[match], psiL[match + 1]
    c_, d = psiR[0], psiR[1]
    W = (b * c_ - d * a) / (np.hypot(a, b) * np.hypot(c_, d))
    psi = np.concatenate((psiL[: match + 1], psiR[1:] * (a / c_)))
    nodes = int(np.sum(np.diff(np.sign(psi[1:-1][np.abs(psi[1:-1]) > 0])) != 0))
    return W, nodes, x_full, psi


def shooting_levels(N, X, V0=V0, sigma=SIGMA, n_scan=300, x_match=0.3):
    """All bound states: scan W(E) at a fixed matching point, refine sign changes with brentq."""
    x_full = np.linspace(-X, X, N + 2)
    m_idx = int(np.argmin(np.abs(x_full - x_match * sigma)))
    g = lambda E: shoot(E, N, X, V0, sigma, match=m_idx)[0]
    E_grid = np.linspace(-V0 + 1e-9, -1e-9, n_scan)
    W = np.array([g(E) for E in E_grid])
    roots = [brentq(g, E_grid[i], E_grid[i + 1], xtol=1e-14, rtol=1e-15)
             for i in np.nonzero(np.sign(W[:-1]) != np.sign(W[1:]))[0]]
    return np.array(roots)


N_s = 1023
E_shoot = shooting_levels(N_s, X_dom)
assert len(E_shoot) == n_bound
E_mat = numerov_levels(N_s, X_dom, n_bound)
print(f"{'n':>2} {'shooting':>20} {'matrix Numerov':>20} {'difference':>11} {'nodes':>6}")
for n in range(n_bound):
    nodes = shoot(E_shoot[n], N_s, X_dom)[1]
    print(f"{n:>2} {E_shoot[n]:>20.13f} {E_mat[n]:>20.13f} {E_shoot[n] - E_mat[n]:>11.1e} {nodes:>6}")
shoot_vs_matrix = np.max(np.abs(E_shoot - E_mat))
assert shoot_vs_matrix < 1e-9
assert [shoot(E_shoot[n], N_s, X_dom)[1] for n in range(n_bound)] == list(range(n_bound))
''')

md(r"""
The two algorithms agree to about $10^{-10}$ or better, as predicted: they solve the same discrete equations. The node
counts confirm the labelling $n = 0, 1, \dots$.

**Advantages and limitations of shooting.** It is memory-light ($O(N)$), handles asymmetric potentials, and gives
each state separately, which is convenient for a single highly excited state or for parameter continuation. It
needs one root search per state and careful numerics (stable direction, rescaling, pole-free matching). Matrix
methods give all states at once with less code.

### 5.4 Verification without an exact solution

We now collect independent evidence that the converged energies are correct:

1. **Convergence** with the theoretical orders (2 for FD, 4 for Numerov), shown in §5.2.
2. **Cross-validation**: the Richardson-extrapolated FD and Numerov results must agree within their error estimates.
3. **Domain independence**: enlarging $X$ must not change the results.
4. **Limits**: deep-well and shallow-well formulas must be approached in the appropriate regimes (§7.1).
""")

code(r'''
E_fd_rich = (4 * fd_E[-1] - fd_E[-2]) / 3
E_fd_rich_prev = (4 * fd_E[-2] - fd_E[-3]) / 3
est_fd_rich = np.max(np.abs(E_fd_rich - E_fd_rich_prev)) / 15   # residual O(h^4): next step 16x smaller
cross = np.max(np.abs(E_fd_rich - E_ref))
X_big = 24.0
E_bigX = numerov_levels(int(round(2 * X_big / (2 * X_dom / (N_list[-1] + 1)))) - 1, X_big, n_bound)
dom = np.max(np.abs(E_bigX - nu_E[-1]))
kappa_min = np.sqrt(-2 * MASS * E_ref.max()) / HBAR
print(f"converged energies E_n = {np.array2string(E_ref, precision=10)}")
print(f"(2) |FD (Richardson) - Numerov (Richardson)| = {cross:.1e}   (estimated FD-Richardson error {est_fd_rich:.1e})")
print(f"(3) change when X: {X_dom} -> {X_big} at fixed h   = {dom:.1e}   (kappa_min * X = {kappa_min * X_dom:.1f})")
assert cross < 3 * est_fd_rich + 1e-10 and cross < 1e-7 and dom < 1e-9
''')

md(r"""
## 6. Comparison of numerical methods
""")

code(r'''
def timed(fn, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


rows = []
for name, fn in [("FD, N = 1023", lambda: fd_levels(1023, X_dom, n_bound)),
                 ("FD, N = 8191", lambda: fd_levels(8191, X_dom, n_bound)),
                 ("matrix Numerov, N = 255", lambda: numerov_levels(255, X_dom, n_bound)),
                 ("matrix Numerov, N = 1023", lambda: numerov_levels(1023, X_dom, n_bound)),
                 ("shooting (Numerov), N = 1023", lambda: shooting_levels(1023, X_dom))]:
    t, E = timed(fn, repeats=1 if "shooting" in name else 3)
    rows.append((name, np.max(np.abs(E - E_ref)), t))
print(f"{'method':<32} {'max |error|':>12} {'time [s]':>10}")
for r in rows:
    print(f"{r[0]:<32} {r[1]:>12.2e} {r[2]:>10.4f}")
assert rows[3][1] < rows[1][1]          # Numerov N=1023 beats FD N=8191
''')

md(r"""
| Criterion | Finite differences | Matrix Numerov | Two-sided shooting |
|---|---|---|---|
| Order (smooth $V$) | 2 | 4 | 4 (same discrete problem as matrix Numerov) |
| Output | all states + vectors | all states (+ vectors) | one state per root search |
| Cost | sparse $O(N)$ | sparse $O(N)$, non-symmetric | $O(N)$ per trial energy: an energy scan plus ~10 Brent steps per state |
| Robustness | very high | high | needs fine-enough scan, fixed matching point, rescaling, stable direction |
| Extends to | 2D/3D, many-body | 1D, radial problems | 1D, radial problems, single states at high $n$ |

**Conclusions.** For smooth 1D potentials, Numerov's fourth order gives about 100 times better accuracy than FD at
equal cost. The shooting method is not more accurate than matrix Numerov on the same grid, but it is an independent
implementation, and its exact agreement is one of the strongest checks available when no analytic solution exists.
""")

md(r"""
## 7. Visualization

### 7.1 Universal spectrum versus strength

$E_n/V_0$ as a function of $\lambda$, with the deep-well (harmonic + quartic correction) and shallow-well (delta)
limits.
""")

code(r'''
lam_scan = np.linspace(0.15, 8.0, 50)
max_states = 6
spec = np.full((len(lam_scan), max_states), np.nan)
for i, L_ in enumerate(lam_scan):
    V0_i = (L_ * HBAR / SIGMA)**2 / (2 * MASS)
    kappa_est = np.sqrt(2 * np.pi) * L_**2 / (2 * SIGMA)        # delta-limit decay constant of the ground state
    X_i = max(15.0, 25.0 / kappa_est)                           # weak binding needs a big box
    N_i = int(round(2 * X_i / 0.02)) - 1
    E_i = numerov_levels(N_i, X_i, max_states, V0=V0_i)
    E_i = E_i[E_i < 0]
    spec[i, :len(E_i)] = E_i / V0_i

fig, ax = plt.subplots(figsize=(8, 4.8))
for n in range(max_states):
    ax.plot(lam_scan, spec[:, n], lw=2, color=f"C{n}", label=f"$n={n}$")
    harm = -1 + (2 * n + 1) / (np.sqrt(2) * lam_scan) - 3 * (2 * n**2 + 2 * n + 1) / (16 * lam_scan**2)
    valid = 3 * (2 * n**2 + 2 * n + 1) / (16 * lam_scan**2) < 0.3 * (2 * n + 1) / (np.sqrt(2) * lam_scan)
    ax.plot(lam_scan, np.where(valid & (harm < 0), harm, np.nan), ":", color=f"C{n}", lw=1.2)   # PT where it is small
ls_ = lam_scan[lam_scan < 0.7]
ax.plot(ls_, -np.pi / 2 * ls_**2, "k--", lw=1.5, label=r"delta limit $-\frac{\pi}{2}\lambda^2$")
ls2 = lam_scan[lam_scan < 0.5]
ax.plot(ls2, -np.pi / 2 * ls2**2 * (1 - np.sqrt(2) * ls2**2)**2, "k-.", lw=1.2, label="weak binding, 2nd order")
ax.set_xlabel(r"$\lambda = \sigma\sqrt{2mV_0}/\hbar$")
ax.set_ylabel(r"$E_n/V_0$")
ax.set_ylim(-1.02, 0.02)
ax.set_title("Gaussian well: exact (solid), harmonic + quartic PT (dotted), weak-binding limits (black)", fontsize=10)
ax.legend(fontsize=8, ncol=2, loc="lower left")
plt.tight_layout()
plt.show()

# Quantitative checks of both limits.
i_small = np.argmin(np.abs(lam_scan - 0.15))
ratio_delta = spec[i_small, 0] / (-np.pi / 2 * lam_scan[i_small]**2)
ratio_delta2 = spec[i_small, 0] / (-np.pi / 2 * lam_scan[i_small]**2 * (1 - np.sqrt(2) * lam_scan[i_small]**2)**2)
coef = (1 - ratio_delta) / lam_scan[i_small]**2
i_big = -1
dev_harm = abs(spec[i_big, 0] - (-1 + 1 / (np.sqrt(2) * lam_scan[i_big]) - 3 / (16 * lam_scan[i_big]**2)))
print(f"lambda = {lam_scan[i_small]:.2f}: E_0 / delta limit = {ratio_delta:.4f},  E_0 / second order = {ratio_delta2:.5f}")
print(f"              (1 - ratio)/lambda^2 = {coef:.3f}   (-> 2 sqrt 2 = {2 * np.sqrt(2):.3f} as lambda -> 0)")
print(f"lambda = {lam_scan[i_big]:.2f}: |E_0/V0 - (harmonic + quartic)| = {dev_harm:.2e}   (next order O(lambda^-3))")
assert abs(ratio_delta - 1) < 0.07 and abs(ratio_delta2 - 1) < 0.01 and dev_harm < 1e-3
counts = np.sum(~np.isnan(spec), axis=1)
semi = np.floor(2 * lam_scan / np.sqrt(np.pi) + 0.5).astype(int)
agree = np.mean(np.minimum(counts, max_states) == np.minimum(semi, max_states))
print(f"semiclassical bound-state count correct for {100 * agree:.0f} % of the lambda values")
''')

md(r"""
### 7.2 Bound states in the well
""")

code(r'''
xx = np.linspace(-6, 6, 1500)
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(xx, potential(xx), "k", lw=2)
for n in range(n_bound):
    W, nodes, xf, pf = shoot(E_shoot[n], 2047, X_dom)
    pf = pf / np.sqrt(np.trapezoid(pf**2, xf))
    pf *= np.sign(pf[np.argmax(np.abs(pf))])
    ax.axhline(E_shoot[n], color="gray", lw=0.5, ls="--")
    ax.plot(xf, E_shoot[n] + 1.5 * pf, lw=1.5, label=f"$n={n}$, $E={E_shoot[n]:.4f}$, {nodes} nodes")
ax.set_xlim(-6, 6)
ax.set_ylim(-V0 - 0.5, 1.5)
ax.set_xlabel(r"$x/\sigma$")
ax.set_ylabel("energy")
ax.set_title(fr"Bound states of the Gaussian well ($\lambda = {lam:.2f}$), from two-sided shooting")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Interactive exploration (optional)
""")

code(r'''
def explore(V0_w=10.0, sigma_w=1.0):
    lam_w = sigma_w * np.sqrt(2 * V0_w)
    E = numerov_levels(2047, 12.0 * max(sigma_w, 1), 8, V0=V0_w, sigma=sigma_w)
    E = E[E < 0]
    xg = np.linspace(-6 * sigma_w, 6 * sigma_w, 600)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(xg, potential(xg, V0_w, sigma_w), "k")
    for e in E:
        ax.axhline(e, lw=1)
    ax.set_title(f"lambda = {lam_w:.2f}: {len(E)} bound state(s); semiclassical estimate {int(np.floor(2 * lam_w / np.sqrt(np.pi) + 0.5))}")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, V0_w=widgets.FloatSlider(value=10, min=0.2, max=40, step=0.2, description="V0"),
                     sigma_w=widgets.FloatSlider(value=1.0, min=0.3, max=3.0, step=0.1, description="sigma"))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: depth and range of a Gaussian well

The Gaussian well $V=-V_0e^{-x^2/b^2}$ with depth, range and mass as parameters. The left panel shows the bound states; the right panel shows how the levels emerge from the continuum as the depth grows, with your current depth marked.

**Experiments:** (1) Find the depth at which the first *odd* state appears. In 3D this is the threshold for binding an s-wave state (why?). (2) How does this threshold depend on $b$ and the mass?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
import scipy.linalg as sla_lab

def gauss_well(V0, b, m, N=1000, R=12.0):
    x = np.linspace(-R, R, N); h = x[1] - x[0]
    E, U = sla_lab.eigh_tridiagonal(1 / (m * h**2) - V0 * np.exp(-(x / b) ** 2), np.full(N - 1, -0.5 / (m * h**2)), select="i", select_range=(0, 5))
    return x, E, U / np.sqrt(h)

def lab_gaussian(V0=5.0, b=1.0, m=1.0):
    x, E, U = gauss_well(V0, b, m)
    bound = np.nonzero(E < 0)[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(x, -V0 * np.exp(-(x / b) ** 2), "k", lw=1)
    for i in bound:
        ax[0].plot(x, E[i] + 0.12 * V0 * U[:, i] / np.abs(U[:, i]).max(), color="C0" if i % 2 == 0 else "C3")
    ax[0].set(xlim=(-6, 6), xlabel="$x$", ylabel="$E$", title=f"{len(bound)} bound states (blue even, red odd)")
    depths = np.linspace(0.1, max(20, 1.5 * V0), 25)
    lev = np.array([gauss_well(d, b, m, N=500)[1][:4] for d in depths])
    for i in range(4):
        ax[1].plot(depths, np.minimum(lev[:, i], 0), color="C0" if i % 2 == 0 else "C3")
    ax[1].axvline(V0, color="k", ls=":"); ax[1].set(xlabel="$V_0$", ylabel="$E_n$", title="levels vs depth")
    plt.tight_layout(); plt.show()
    print("bound-state energies:", np.round(E[bound], 5), f"  strength m V0 b^2 = {m * V0 * b**2:.2f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_gaussian, V0=widgets.FloatSlider(value=5, min=0.1, max=30, step=0.1, continuous_update=False),
                     b=widgets.FloatSlider(value=1, min=0.3, max=3, step=0.05, continuous_update=False),
                     m=widgets.FloatSlider(value=1, min=0.2, max=5, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_gaussian()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**One parameter controls everything.** Only the combination $\lambda\propto\sigma\sqrt{V_0}$ matters: the number of
bound states is set by how many half-wavelengths fit into the well at the available kinetic energy. This is why
quantum dots of the same "strength" but different size have the same number of levels.

**From oscillator to delta function.** Deep wells look harmonic near the bottom, giving equally spaced low levels
with corrections that lower them (the Gaussian softens at larger $|x|$, unlike the stiffening quartic of QM-04).
Shallow wells hold one extended state whose binding energy $\propto\lambda^2$ depends only on $\int V\,dx$: the particle
cannot resolve the shape of a well much narrower than its own extent.

**Emergence of bound states.** New states appear at $E=0$ whenever $\lambda$ crosses a threshold. Near threshold
they are weakly bound and extended. Numerically they require large domains (cf. QM-02), physically they are very
sensitive to perturbations, a precursor of the low-energy scattering resonances of SC-03.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: the deuteron, a barely bound nucleus

**Problem.** The deuteron (one proton, one neutron) is bound by only $B=2.2246$ MeV. Assume the nuclear force is a Gaussian well of range $b=1.5$ fm. How deep must it be, and how large is the deuteron?

**Model.** For an s wave, $u(r)=r\psi(r)$ obeys the 1D equation on $r>0$ with $u(0)=0$: this is exactly an *odd* state of the 1D Gaussian well of this notebook. The reduced mass is $\mu=m_pm_n/(m_p+m_n)$, and $\hbar c=197.327$ MeV fm. We tune $V_0$
with `brentq` until the lowest odd level is at $-B$. Then we compute the matter radius $r_d=\frac12\sqrt{\langle r^2\rangle}$, because each nucleon is at distance $r/2$ from the centre of mass.
""")

code(r'''
from scipy import constants as C
from scipy.optimize import brentq
import scipy.linalg as sla_d

hbc = C.hbar * C.c / C.e * 1e9                               # hbar c in MeV fm
mp = C.physical_constants["proton mass energy equivalent in MeV"][0]
mn = C.physical_constants["neutron mass energy equivalent in MeV"][0]
mu_d = mp * mn / (mp + mn)                                    # MeV/c^2
B_d = 2.224566                                                # MeV

def deuteron_state(V0, b=1.5, N=4000, R=40.0):
    r = np.linspace(R / N, R, N); h = r[1] - r[0]
    s = hbc**2 / (mu_d * h**2)
    E, u = sla_d.eigh_tridiagonal(s - V0 * np.exp(-(r / b) ** 2), np.full(N - 1, -0.5 * s), select="i", select_range=(0, 0))
    return E[0], u[:, 0] / np.sqrt(np.sum(u[:, 0] ** 2) * h), r, h

V0_d = brentq(lambda v: deuteron_state(v)[0] + B_d, 40, 120)
E_d, u_d, r_d, h_d = deuteron_state(V0_d)
r_rms = 0.5 * np.sqrt(np.sum(u_d**2 * r_d**2) * h_d)
kappa = np.sqrt(2 * mu_d * B_d) / hbc
p_out = np.sum(u_d[r_d > 1.5] ** 2) * h_d
print(f"required depth V0 = {V0_d:.2f} MeV for range b = 1.5 fm")
print(f"bound state at {E_d:.4f} MeV; decay length 1/kappa = {1 / kappa:.2f} fm")
print(f"matter radius r_d = {r_rms:.2f} fm; probability outside r > b: {p_out:.2f}")
print(f"no second state: next odd level = {sla_d.eigh_tridiagonal(hbc**2 / (mu_d * h_d**2) - V0_d * np.exp(-(r_d / 1.5) ** 2), np.full(len(r_d) - 1, -0.5 * hbc**2 / (mu_d * h_d**2)), eigvals_only=True, select='i', select_range=(1, 1))[0]:.3f} MeV (> 0: unbound)")
''')

md(r"""
**Conclusion.** A well 71 MeV deep holds the deuteron with only 2.2 MeV of binding energy: the kinetic energy of confinement almost cancels the attraction. As a result the wave function leaks far outside the force range. Its tail decays over $1/\kappa\approx4.3$ fm, most of the
probability lies outside $r=b$, and the matter radius comes out at 1.9 fm, close to the accepted value of about 1.97 fm. The deuteron has no bound excited state, consistent with our result that the second odd level is unbound. Nuclear potentials for real applications also
include a tensor force that mixes in a d-wave of a few per cent.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Show that two Gaussian wells with $(V_0, \sigma) = (10, 1)$ and $(2.5, 2)$ have spectra related by a simple factor. What is it?
2. Why must the shooting method integrate inward from both ends rather than outward from the centre?
3. Why does the quartic correction in §4.1 *lower* the levels?

### B. Guided mathematical exercises
4. Derive the delta-function bound state $E = -mg^2/2\hbar^2$ from the matching condition $\psi'(0^+)-\psi'(0^-) = \frac{2mg}{\hbar^2}\psi(0)$.
5. Fill in the steps of the second-order weak-binding result of §4.2 (iterate the integral equation once). Then verify numerically that $(1-\varepsilon_0/\varepsilon_0^{(\delta)})/\lambda^2\to2\sqrt{2}$ by extrapolating to $\lambda\to0$.
6. Prove that $W(E) = 0$ implies that $\psi_L$ and $\psi_R$ coincide on the whole grid (up to a factor), given the three-term Numerov recursion.

### C. Programming exercises
7. Modify `shoot` to handle an **asymmetric** potential, e.g. $V = -V_0e^{-x^2/2\sigma^2} + Fx$ for small $F$ (with a hard wall far away on the low side). Check that the results agree with matrix Numerov.
8. Implement bracketing by bisection on the node count, followed by refinement on $W(E)$, and compare the number of function evaluations with the scan used here.

### D. Numerical investigation
9. Find the critical strengths $\lambda_k$ at which the $k$-th bound state appears, to 6 digits. Compare with the semiclassical prediction $\lambda_k\approx\frac{\sqrt\pi}{2}(k-\tfrac12)$.
10. Plot the level spacings $E_{n+1}-E_n$ for $\lambda = 20$. Where does the harmonic approximation fail?

### E. Independent problem
11. **Two Gaussian wells.** Place two identical Gaussians at $\pm d$. Compute the splitting of the ground doublet as a function of $d$ and compare with the double-well behaviour of QM-05.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the universal spectrum of §7.1 using *only* the shooting method, and verify for five values of $\lambda$
that it agrees with matrix Numerov to $10^{-10}$.

### Level 2 — Independent investigation: threshold behaviour
Near the critical strength $\lambda_k$ where a new state appears, determine numerically how its binding energy grows,
$|E|\propto(\lambda-\lambda_k)^\alpha$. Derive $\alpha$ from an effective-range argument (as in QM-02, Level 2) and
explain why it is the same for all smooth short-range wells in 1D. Which numerical precautions (box size, grid) are
needed close to threshold?

### Level 3 — Research question: optical dipole traps
A focused Gaussian laser beam creates an attractive potential for atoms, $V(x)\approx -V_0e^{-2x^2/w^2}$ ($w$: beam waist).

*Hypothesis:* "For $^{87}$Rb in a trap of depth $V_0/k_B = 1\,\mu$K and waist $w = 1\,\mu$m, only a handful of transverse
bound states exist, and the harmonic approximation overestimates the trap frequency of the highest of them by more
than 20 %."

Convert to dimensionless units, compute the spectrum, test the hypothesis, and discuss the consequences for
single-atom loading in optical tweezers, with reference to the experimental literature.
""")

md(r"""
## 11. References

### Foundational
1. J. M. Thijssen, *Computational Physics*, 2nd ed., Cambridge University Press (2007), ch. 2–3 (Numerov method, shooting, bound states).
2. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §2.5 (the delta-function potential).
3. W. H. Press et al., *Numerical Recipes*, 3rd ed., Cambridge University Press (2007), ch. 18 (shooting to a fitting point).

### Further reading (optional)
4. M. Pillai, J. Goglio and T. G. Walker, *Am. J. Phys.* **80**, 1017 (2012) — matrix Numerov method.
5. B. Simon, "The bound state of weakly coupled Schrödinger operators in one and two dimensions", *Ann. Phys.* **97**, 279 (1976) — rigorous weak-coupling results.
6. R. Grimm, M. Weidemüller and Yu. B. Ovchinnikov, "Optical dipole traps for neutral atoms", *Adv. At. Mol. Opt. Phys.* **42**, 95 (2000) — for the Level-3 challenge.
""")

self_test_cell(B, r'''
checks["real problem: deuteron depth and size (B = 2.2246 MeV, r_d = 1.8-2.1 fm)"] = abs(E_d + B_d) < 1e-6 and 1.8 < r_rms < 2.1 and 60 < V0_d < 80  # added: real-world
checks["FD order 2"] = bool(np.allclose(p_fd[1:], 2.0, atol=0.05))
checks["Numerov order 4"] = bool(np.allclose(p_nu[1:], 4.0, atol=0.1))
checks["shooting = matrix Numerov"] = shoot_vs_matrix < 1e-9
checks["node counts 0..n-1"] = [shoot(E_shoot[n], N_s, X_dom)[1] for n in range(n_bound)] == list(range(n_bound))
checks["FD and Numerov cross-validate"] = cross < 3 * est_fd_rich + 1e-10 and cross < 1e-7
checks["domain independent"] = dom < 1e-9
checks["weak-binding limit (2nd order)"] = abs(ratio_delta2 - 1) < 0.01
checks["harmonic limit"] = dev_harm < 1e-3
''')

OUTPUT = B.save("notebooks/01_foundations/QM-06_gaussian_potential.ipynb")
