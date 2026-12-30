"""Builder for 3D-03: Hydrogen Atom."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("3D-03", "The Hydrogen Atom: Logarithmic-Grid Numerov and Gaussian Basis Sets", module=3, week=8)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Electron in the Coulomb field of a nucleus (hydrogen-like ion with charge $Z$)"),
    ("Analytical methods", "Radial equation, Laguerre-polynomial solutions, $\\ell$-degeneracy, expectation values; variational principle"),
    ("Numerical methods", "Numerov shooting on a logarithmic grid; Gaussian basis sets with analytic matrix elements and the generalized eigenproblem $Hc=ESc$"),
    ("Prerequisites", "3D-02 (radial equation), QM-06 (Numerov), QM-05 (variational method helpful)"),
    ("Packages", "`numpy`, `scipy` (`linalg.eigh`, `optimize`, `special`), `matplotlib`, `sympy` (`sympy.physics.hydrogen`); optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 20 s"),
], ["Logarithmic grid", "Numerov shooting", "Gaussian basis", "Generalized eigenproblem"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **State** the hydrogen spectrum $E_n=-Z^2/2n^2$ Ha, its $n^2$-fold degeneracy, and closed-form expectation values such as $\langle r\rangle=\tfrac12[3n^2-\ell(\ell+1)]$.
2. **Transform** the radial equation to a logarithmic grid, and solve it by Numerov shooting to $10^{-10}$ Ha accuracy.
3. **Build** a Gaussian basis with analytic overlap, kinetic and potential matrix elements, and solve the generalized eigenproblem $Hc=ESc$.
4. **Demonstrate** the variational upper-bound property, and explain the slow convergence of Gaussians for $s$ states (the electron–nucleus cusp).
5. **Diagnose** the ill-conditioning of the overlap matrix as the basis grows.
""")

md(r"""
## 2. Physical background

The hydrogen atom is the one realistic atom with an exact solution. Bohr's formula $E_n=-13.6\text{ eV}/n^2$ (Bohr, 1913) and Schrödinger's solution (1926) gave quantum mechanics its first
quantitative triumph. Its spectrum has a degeneracy larger than rotational symmetry requires: states with different $\ell$ but equal $n$ have the same energy. This comes from a
hidden $SO(4)$ symmetry associated with the conserved Runge–Lenz vector (Pauli, 1926; Fock, 1935).

Computationally, hydrogen is the test bed for every atomic and molecular method. Two strategies dominate:

* **Grids** adapted to the Coulomb singularity. A logarithmic grid is dense near the nucleus and sparse far away, which suits a wave function that varies on the scale $a_0/Z$ near
the nucleus and on the scale $n^2a_0$ far away.
* **Basis sets** of Gaussians. These are the workhorse of quantum chemistry because multi-centre integrals of Gaussians are analytic (Boys, 1950). Their weakness is the missing **cusp** at the nucleus.

**Questions investigated**

1. How accurately can the radial equation be solved on a logarithmic grid?
2. How fast does a Gaussian basis converge, and why do $s$ states converge slowest?
3. How do the computed wave functions reproduce analytical expectation values?
""")

md(r"""
## 3. Mathematical formulation

Atomic units ($\hbar=m_e=e=4\pi\epsilon_0=1$; energies in hartree, $1\text{ Ha}=27.211$ eV; lengths in bohr $a_0$). Infinite nuclear mass.

$$
-\frac12u''+\Big[\frac{\ell(\ell+1)}{2r^2}-\frac Zr\Big]u=Eu,\qquad u(0)=0,\quad u(\infty)=0.
$$

| Symbol | Meaning | Value in code |
|---|---|---|
| $Z$ | nuclear charge | 1 |
| $x=\ln r$ | logarithmic coordinate | $x\in[-12,\ln r_\max]$ |
| $h$ | step in $x$ | 0.04 … 0.005 |
| $r_\max$ | outer radius | $25n+10$ bohr |
| $\alpha_k=\alpha_0\beta^k$ | even-tempered Gaussian exponents | optimized |
""")

code(STANDARD_IMPORTS + r'''
from scipy.optimize import brentq, minimize
from scipy.special import gamma as Gamma
from sympy.physics.hydrogen import R_nl

Z = 1.0
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Exact solution

With $\rho=2Zr/n$, the radial functions are $R_{n\ell}\propto\rho^\ell e^{-\rho/2}L_{n-\ell-1}^{2\ell+1}(\rho)$ with associated Laguerre polynomials, and

$$
E_n=-\frac{Z^2}{2n^2},\qquad n=\ell+1,\ell+2,\dots,\qquad g_n=\sum_{\ell=0}^{n-1}(2\ell+1)=n^2.
$$

Standard expectation values (Bethe and Salpeter, 1957):
$\langle r\rangle=\frac{1}{2Z}[3n^2-\ell(\ell+1)]$, $\langle r^2\rangle=\frac{n^2}{2Z^2}[5n^2+1-3\ell(\ell+1)]$, $\langle1/r\rangle=Z/n^2$. The last one is the virial theorem, $\langle V\rangle=2E$.

**Cusp.** Near the nucleus, the $s$ wave functions satisfy $\frac{dR}{dr}\big|_0=-ZR(0)$ (Kato, 1957). The kink of $e^{-Zr}$ at $r=0$ is what Gaussians cannot reproduce.

### 4.2 Logarithmic grid

With $x=\ln r$ and $u=e^{x/2}w$, the first-derivative term vanishes:

$$
\frac{d^2w}{dx^2}=g(x)\,w,\qquad g(x)=2r^2\big(V(r)-E\big)+\big(\ell+\tfrac12\big)^2,\qquad V=-\frac Zr,
$$

which has the Numerov form. Near the origin, $w\approx r^{\ell+1/2}\big(1-\frac{Zr}{\ell+1}\big)$. Normalization is $\int|u|^2dr=\int e^{2x}|w|^2dx$.

### 4.3 Gaussian basis

For radial functions $\chi_i(r)=r^{\ell+1}e^{-\alpha_ir^2}$ and $p=\alpha_i+\alpha_j$, with $I_n(p)=\int_0^\infty r^ne^{-pr^2}dr=\frac{\Gamma(\frac{n+1}{2})}{2p^{(n+1)/2}}$, integration by parts gives

$$
S_{ij}=I_{2\ell+2},\qquad V_{ij}=-ZI_{2\ell+1},\qquad
T_{ij}=\tfrac12\big[(\ell+1)^2I_{2\ell}-2(\ell+1)pI_{2\ell+2}+4\alpha_i\alpha_jI_{2\ell+4}\big]+\tfrac{\ell(\ell+1)}{2}I_{2\ell}.
$$

The variational principle (Rayleigh–Ritz) gives the lowest eigenvalue of $Hc=ESc$ as an **upper bound** to the exact energy. For nested bases the bound decreases monotonically (Hylleraas–Undheim–MacDonald).
For a single $s$ Gaussian, $E(\alpha)=\frac{3\alpha}{2}-2Z\sqrt{\frac{2\alpha}{\pi}}$ is minimized at $\alpha=\frac{8Z^2}{9\pi}$, giving $E=-\frac{4Z^2}{3\pi}=-0.4244$ Ha. That is 15 % above the exact $-0.5$.
""")

code(r'''
r_s = smp.symbols("r", positive=True)
E_s = smp.symbols("E")
sym_checks = []
for n, l in [(1, 0), (2, 0), (2, 1), (3, 1), (3, 2), (4, 2)]:
    R = R_nl(n, l, r_s, 1)
    u = r_s * R
    res = smp.simplify(-smp.diff(u, r_s, 2) / 2 + (l * (l + 1) / (2 * r_s**2) - 1 / r_s) * u + u / (2 * n**2))
    nrm = smp.integrate(u**2, (r_s, 0, smp.oo))
    rav = smp.integrate(r_s * u**2, (r_s, 0, smp.oo))
    sym_checks.append(res == 0 and smp.simplify(nrm - 1) == 0 and smp.simplify(rav - smp.Rational(3 * n * n - l * (l + 1), 2)) == 0)
    print(f"(n,l) = ({n},{l}): residual {res}, norm {nrm}, <r> = {rav}")
a_s = smp.symbols("alpha", positive=True)
E1g = smp.Rational(3, 2) * a_s - 2 * smp.sqrt(2 * a_s / smp.pi)
a_opt = smp.solve(smp.diff(E1g, a_s), a_s)[0]
E_opt = smp.simplify(E1g.subs(a_s, a_opt))
print(f"single Gaussian: alpha_opt = {a_opt} = {float(a_opt):.6f}, E_opt = {E_opt} = {float(E_opt):.6f}")
assert all(sym_checks) and smp.simplify(a_opt - 8 / (9 * smp.pi)) == 0 and smp.simplify(E_opt + 4 / (3 * smp.pi)) == 0
''')

md(r"""
## 5. Numerical methods

### 5.1 Numerov shooting on the logarithmic grid

**Algorithm.** For a trial energy $E$, integrate the Numerov recurrence

$$
w_{i+1}\big(1-\tfrac{h^2}{12}g_{i+1}\big)=2w_i\big(1+\tfrac{5h^2}{12}g_i\big)-w_{i-1}\big(1-\tfrac{h^2}{12}g_{i-1}\big)
$$

outward from $r_0=e^{-12}$ to $r_\max$. At an eigenvalue the coefficient of the growing solution $e^{+\kappa r}$ changes sign, so $w(r_\max;E)$ changes sign. Brent's method locates it. Near an
eigenvalue, the decaying part is overwhelmed only for $|E-E_n|\lesssim e^{-2\kappa r_\max}$, far below double precision.

**Stability.** Numerov requires $h^2g/12<1$. On a logarithmic grid $g\approx2r^2|E|$ grows at large $r$, so $r_\max$ must not be excessive. We use $r_\max=25n+10$.
""")

code(r'''
def numerov_log(E, l, h, n_hint, x0=-12.0, Zc=Z):
    x = np.arange(x0, np.log(25 * n_hint + 10) + h / 2, h)
    r = np.exp(x)
    g = 2 * r * r * (-Zc / r - E) + (l + 0.5)**2
    f = 1 - h * h * g / 12
    w = np.empty_like(x)
    w[:2] = r[:2]**(l + 0.5) * (1 - Zc * r[:2] / (l + 1))
    for i in range(1, len(x) - 1):
        w[i + 1] = ((12 - 10 * f[i]) * w[i] - f[i - 1] * w[i - 1]) / f[i + 1]
    return x, r, w, g


def level(n, l, h=0.01):
    En = -Z**2 / (2 * n * n)
    return brentq(lambda E: numerov_log(E, l, h, n)[2][-1], 1.03 * En, 0.97 * En, xtol=1e-16, rtol=1e-14)


print(f"{'h':>7} {'E_1s + 0.5':>13} {'ratio':>7}")
conv, prev = [], None
for h in [0.04, 0.02, 0.01, 0.005]:
    err = level(1, 0, h) + 0.5
    conv.append((h, err))
    print(f"{h:>7} {err:>13.3e} {'' if prev is None else f'{prev / err:7.2f}'}")
    prev = err
order_log = np.log2(conv[1][1] / conv[2][1])
err_1s = abs(conv[2][1])
print(f"observed order {order_log:.2f};  |E_1s + 0.5| = {err_1s:.1e} at h = 0.01")
assert err_1s < 1e-8 and abs(order_log - 4) < 0.2
''')

code(r'''
print(f"{'n':>2} {'l':>2} {'E_numerov':>18} {'E_exact':>12} {'error':>10} {'nodes':>6}")
tab, deg_spread, nodes_ok = {}, {}, True
for n in range(1, 5):
    for l in range(n):
        E = level(n, l)
        x, r, w, g = numerov_log(E, l, 0.01, n)
        it = np.where(g < 0)[0][-1]                     # classical turning point
        nodes = np.sum(np.diff(np.sign(w[5:it + 20])) != 0)
        nodes_ok &= nodes == n - l - 1
        tab[(n, l)] = E
        print(f"{n:>2} {l:>2} {E:>18.12f} {-0.5 / n**2:>12.8f} {E + 0.5 / n**2:>10.1e} {nodes:>6d}")
    deg_spread[n] = np.ptp([tab[(n, l)] for l in range(n)])
max_err = max(abs(E + 0.5 / k[0]**2) for k, E in tab.items())
print("l-degeneracy: spread of E within each shell:", {n: f"{s:.1e}" for n, s in deg_spread.items()})
assert max_err < 1e-9 and max(deg_spread.values()) < 1e-9 and nodes_ok
''')

md(r"""
All levels up to $n=4$ agree with $-1/2n^2$ to better than $10^{-9}$ Ha, so the $\ell$-degeneracy is reproduced. (Numerov energies may lie below the exact value: unlike the basis-set method, a grid method is not variational.) Each state has $n-\ell-1$ radial nodes.

### 5.2 Wave functions and expectation values

**Algorithm.** Integrate outward to the classical turning point and inward from $r_\max$, starting from the decaying solution, then scale the two pieces to agree at the turning point. Normalize with
$\int e^{2x}w^2dx$ and compute $\langle r^k\rangle=\int e^{(2+k)x}w^2dx$ by the trapezoidal rule. The rule is spectrally accurate here because the integrand decays at both ends.
""")

code(r'''
def wavefunction(n, l, h=0.005):
    E = level(n, l, h)
    x, r, w_out, g = numerov_log(E, l, h, n)
    m = np.where(g < 0)[0][-1]
    f = 1 - h * h * g / 12
    w_in = np.zeros_like(x)
    kap = np.sqrt(-2 * E)
    w_in[-2:] = np.exp(-kap * r[-2:])
    for i in range(len(x) - 2, m - 1, -1):
        w_in[i - 1] = ((12 - 10 * f[i]) * w_in[i] - f[i + 1] * w_in[i + 1]) / f[i - 1]
    w = np.concatenate([w_out[:m], w_in[m:] * w_out[m] / w_in[m]])
    norm = np.trapezoid(np.exp(2 * x) * w**2, x)
    return E, x, r, w / np.sqrt(norm)


def expval(x, w, k):
    return np.trapezoid(np.exp((2 + k) * x) * w**2, x)


print(f"{'n':>2} {'l':>2} {'<r>':>12} {'exact':>8} {'<r^2>':>12} {'exact':>8} {'<1/r>':>12} {'exact':>8}")
ev_dev = 0.0
WF = {}
for n, l in [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 3)]:
    E, x, r, w = wavefunction(n, l)
    WF[(n, l)] = (x, r, w)
    vals = [expval(x, w, 1), expval(x, w, 2), expval(x, w, -1)]
    exact = [0.5 * (3 * n * n - l * (l + 1)), n * n / 2 * (5 * n * n + 1 - 3 * l * (l + 1)), 1 / n**2]
    ev_dev = max(ev_dev, max(abs(v - e) / abs(e) for v, e in zip(vals, exact)))
    print(f"{n:>2} {l:>2} {vals[0]:>12.8f} {exact[0]:>8.3f} {vals[1]:>12.6f} {exact[1]:>8.1f} {vals[2]:>12.9f} {exact[2]:>8.5f}")
print(f"max relative deviation of expectation values: {ev_dev:.1e}")
assert ev_dev < 1e-6
''')

md(r"""
### 5.3 Gaussian basis sets

**Algorithm.** Build $S$, $T$, $V$ from the analytic formulas, and verify them once against numerical quadrature. Then solve $Hc=ESc$ with `scipy.linalg.eigh(H, S)` (Cholesky reduction to a standard
problem). Even-tempered exponents $\alpha_k=\alpha_0\beta^k$ ($k=0,\dots,N-1$) are optimized for each $N$ by minimizing the lowest eigenvalue over $(\ln\alpha_0,\ln\beta)$ with Nelder–Mead.
""")

code(r'''
def I_n(nn, p):
    return Gamma((nn + 1) / 2) / (2 * p**((nn + 1) / 2))


def gauss_mats(alphas, l, Zc=Z):
    a, b = alphas[:, None], alphas[None, :]
    p = a + b
    S = I_n(2 * l + 2, p)
    V = -Zc * I_n(2 * l + 1, p)
    T = 0.5 * ((l + 1)**2 * I_n(2 * l, p) - 2 * (l + 1) * p * I_n(2 * l + 2, p) + 4 * a * b * I_n(2 * l + 4, p)) + l * (l + 1) / 2 * I_n(2 * l, p)
    return S, T, V


# quadrature check of the matrix elements
rq = np.linspace(1e-8, 40, 400001)
al_t = np.array([0.3, 1.7])
quad_dev = 0.0
for l in range(3):
    S, T, V = gauss_mats(al_t, l)
    chi = [rq**(l + 1) * np.exp(-a * rq**2) for a in al_t]
    dchi = [np.gradient(c, rq) for c in chi]
    Sq = np.trapezoid(chi[0] * chi[1], rq)
    Tq = np.trapezoid(0.5 * dchi[0] * dchi[1] + l * (l + 1) / (2 * rq**2) * chi[0] * chi[1], rq)
    Vq = np.trapezoid(-Z / rq * chi[0] * chi[1], rq)
    quad_dev = max(quad_dev, abs(Sq - S[0, 1]) / S[0, 1], abs(Tq - T[0, 1]) / abs(T[0, 1]), abs(Vq - V[0, 1]) / abs(V[0, 1]))
print(f"analytic vs quadrature matrix elements: max relative deviation {quad_dev:.1e}")


def gauss_E(alphas, l, k=1):
    S, T, V = gauss_mats(alphas, l)
    return sla.eigh(T + V, S, eigvals_only=True)[:k]


def optimize_even_tempered(l, Ns):
    out, p0 = {}, np.array([np.log(0.3 / (l + 1)**2), np.log(3.0)])
    for N in Ns:
        if N == 1:
            res = minimize(lambda q: gauss_E(np.exp(q), l)[0], [p0[0]], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-15})
            p = np.array([res.x[0], np.log(3.0)])
        else:
            def fun(q):
                try:
                    return gauss_E(np.exp(q[0]) * np.exp(q[1])**np.arange(N), l)[0]
                except np.linalg.LinAlgError:
                    return 1.0
            res = minimize(fun, p0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-15, "maxiter": 4000})
            p = res.x
        al = np.exp(p[0]) * np.exp(p[1])**np.arange(N)
        S = gauss_mats(al, l)[0]
        out[N] = (gauss_E(al, l)[0], np.exp(p[0]), np.exp(p[1]), np.linalg.cond(S))
        p0 = p if N > 1 else np.array([p[0] - 1.0, np.log(3.0)])
    return out


t0 = time.perf_counter()
NS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20]
GT = {l: optimize_even_tempered(l, NS) for l in range(3)}
print(f"optimization time {time.perf_counter() - t0:.1f} s")
names = {0: "1s", 1: "2p", 2: "3d"}
print(f"{'N':>3}  " + "  ".join(f"{'err ' + names[l]:>10} {'cond(S)':>8}" for l in range(3)))
for N in NS:
    print(f"{N:>3}  " + "  ".join(f"{GT[l][N][0] + 0.5 / (l + 1)**2:>10.3e} {GT[l][N][3]:>8.1e}" for l in range(3)))
upper = all(GT[l][N][0] > -0.5 / (l + 1)**2 for l in range(3) for N in NS)
mono = all(GT[l][NS[i + 1]][0] <= GT[l][NS[i]][0] + 1e-14 for l in range(3) for i in range(len(NS) - 1))
single = GT[0][1]
print(f"single s Gaussian: alpha = {single[1]:.8f} (8/9pi = {8 / (9 * np.pi):.8f}), E = {single[0]:.8f} (-4/3pi = {-4 / (3 * np.pi):.8f})")
assert quad_dev < 1e-6 and upper and mono and abs(single[1] - 8 / (9 * np.pi)) < 1e-6
''')

md(r"""
**Observations.**

* Every Gaussian energy lies **above** the exact value, and it decreases monotonically with $N$ (the even-tempered sets are nested for fixed $\alpha_0,\beta$, and optimization only lowers the energy).
* The $1s$ error falls far more slowly than the $2p$ and $3d$ errors. The exact $1s$ function has a cusp, and a superposition of smooth Gaussians can approximate it only by piling up very steep
functions near the nucleus. Theory predicts an error decreasing roughly like $\exp(-c\sqrt N)$ for $s$ states (Klahn and Morgan, 1984; Kutzelnigg, 1994).
* $\mathrm{cond}(S)$ grows exponentially. Near-linear dependence eventually limits the accuracy and makes the Cholesky reduction in `eigh` unstable. In practice, basis sets are kept
moderate, or nearly dependent combinations are removed.
""")

code(r'''
e1s = np.array([GT[0][N][0] + 0.5 for N in NS[2:]])
slope_sqrt = np.polyfit(np.sqrt(NS[2:]), np.log(e1s), 1)
resid_sqrt = np.std(np.log(e1s) - np.polyval(slope_sqrt, np.sqrt(NS[2:])))
print(f"fit log(err_1s) = a + b sqrt(N): b = {slope_sqrt[0]:.3f}, rms residual {resid_sqrt:.3f} (approximately linear in sqrt(N))")
ratio_2p = (GT[1][16][0] + 0.125) / (GT[0][16][0] + 0.5)
print(f"at N = 16 the 2p error is {ratio_2p:.1e} times the 1s error")
assert ratio_2p < 0.1
''')

md(r"""
## 6. Comparison of numerical methods

| Method | Accuracy for $1s$ here | Cost | Strengths / weaknesses |
|---|---|---|---|
| Numerov, logarithmic grid | $4\times10^{-11}$ Ha ($h=0.01$, about 1550 points) | ms per energy | $O(h^4)$; grid follows the physics; 1D radial problems only |
| Uniform FD grid in $r$ | $10^{-5}$ Ha with $4000$ points, $10^{-6}$ with $16000$ | larger matrices, $O(h^2)$ | singularity and long tail conflict on a uniform grid |
| Gaussian basis, 20 functions | $8\times10^{-9}$ Ha | tiny matrices | analytic multi-centre integrals (molecules!); missing cusp; ill-conditioning |
""")

code(r'''
def fd_uniform(N, R=40.0, l=0):
    h = R / (N + 1)
    r = h * np.arange(1, N + 1)
    d = 1 / h**2 + l * (l + 1) / (2 * r**2) - Z / r
    return sla.eigh_tridiagonal(d, -0.5 / h**2 * np.ones(N - 1), select="i", select_range=(0, 0), eigvals_only=True)[0]


fd_err = {N: fd_uniform(N) + 0.5 for N in [1000, 4000, 16000]}
for N, e in fd_err.items():
    print(f"uniform FD, N = {N:>6}: E_1s error {e:.2e}")
print(f"log-grid Numerov, h = 0.01 (about {int((np.log(35) + 12) / 0.01)} points): {conv[2][1]:.2e}")
print(f"Gaussian basis, N = 20: {GT[0][20][0] + 0.5:.2e}")
''')

md(r"""
## 7. Visualization

### 7.1 Radial densities
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
for (n, l), c in zip([(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)], ["C0", "C1", "C2", "C3", "C4", "C5"]):
    if (n, l) not in WF:
        WF[(n, l)] = wavefunction(n, l)[1:]
    x, r, w = WF[(n, l)]
    axs[0].plot(r, r * w**2, color=c, label=f"{n}{'spd'[l]}")          # |u|^2 = r w^2
    axs[0].axvline(0.5 * (3 * n * n - l * (l + 1)), color=c, ls=":", lw=0.8)
axs[0].set_xlim(0, 25); axs[0].set_xlabel("$r$ (bohr)"); axs[0].set_ylabel(r"$P(r)=|u_{n\ell}(r)|^2$")
axs[0].legend(fontsize=8); axs[0].set_title(r"Radial densities (dotted: $\langle r\rangle$)")
for n in range(1, 5):
    for l in range(n):
        axs[1].hlines(tab[(n, l)], l - 0.35, l + 0.35, lw=2, color=f"C{l}")
    axs[1].text(4.0, -0.5 / n**2, f"n={n}, g={n * n}", va="center", fontsize=8)
axs[1].set_xticks(range(4)); axs[1].set_xticklabels(list("spdf")); axs[1].set_xlim(-0.6, 4.8)
axs[1].set_ylabel("E (Ha)"); axs[1].set_title(r"Numerov levels: $\ell$-degeneracy within each shell")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 Gaussian convergence and the cusp
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
for l in range(3):
    axs[0].semilogy(NS, [GT[l][N][0] + 0.5 / (l + 1)**2 for N in NS], "o-", label=names[l])
axs[0].set_xlabel("number of Gaussians N"); axs[0].set_ylabel(r"$E_N-E_\mathrm{exact}$ (Ha)"); axs[0].legend(fontsize=8)
axs[0].set_title("Optimized even-tempered basis: upper bounds converge")
rr = np.linspace(0, 3, 600)
axs[1].plot(rr, 2 * np.exp(-rr), "k", lw=2, label="exact $R_{1s}=2e^{-r}$")
for N, c in [(4, "C1"), (8, "C0"), (12, "C2")]:
    _, a0, beta, _ = GT[0][N]
    al = a0 * beta**np.arange(N)
    S, T, V = gauss_mats(al, 0)
    E, C = sla.eigh(T + V, S)
    cvec = C[:, 0] * np.sign(C[0, 0] + C[-1, 0])
    R = sum(ck * np.exp(-a * rr**2) for ck, a in zip(cvec, al))
    axs[1].plot(rr, R * np.sign(R[-1]), color=c, ls="--", label=f"N = {N} Gaussians")
axs[1].set_xlim(0, 0.25); axs[1].set_ylim(1.5, 2.02); axs[1].set_xlabel("$r$ (bohr)"); axs[1].set_ylabel("$R_{1s}(r)$")
axs[1].legend(fontsize=8); axs[1].set_title("Gaussians have zero slope at r = 0: no cusp")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Interactive exploration (optional)
""")

code(r'''
def explore(n=3, l=1):
    l = min(l, n - 1)
    E, x, r, w = wavefunction(n, l, 0.01)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(r, r * w**2); ax.set_xlim(0, 4 * n * n)
    ax.set_xlabel("r (bohr)"); ax.set_title(f"n={n}, l={l}, E={E:.10f} Ha")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, n=widgets.IntSlider(value=3, min=1, max=6), l=widgets.IntSlider(value=1, min=0, max=5))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: orbitals of hydrogen-like ions

A section through the $x$–$z$ plane of the density $|\psi_{n\ell m}|^2$, together with the radial distribution. Parameters: $n$, $\ell$, $m$ and the nuclear charge $Z$. Values with $\ell\ge n$ or $|m|>\ell$ are reduced to the largest allowed one.

**Experiments:** (1) Count radial and angular nodes for fixed $n$. What is conserved when you change $\ell$? (2) Compare $\ell=n-1$ with $\ell=0$. Which state looks like a Bohr orbit? (3) Double $Z$. How do the size and the mean potential energy scale?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_orbital(n=3, ell=1, m=0, charge=1):
    from scipy.special import eval_genlaguerre, gammaln, lpmv
    l = min(ell, n - 1); mm = min(m, l)
    def radial(r):
        rho = 2 * charge * r / n
        norm = np.sqrt((2 * charge / n) ** 3 * np.exp(gammaln(n - l) - gammaln(n + l + 1)) / (2 * n))
        return norm * np.exp(-rho / 2) * rho**l * eval_genlaguerre(n - l - 1, 2 * l + 1, rho)
    size = 2.2 * n**2 / charge + 3 / charge
    q = np.linspace(-size, size, 300); x, z = np.meshgrid(q, q); r = np.hypot(x, z) + 1e-12
    ang = (2 * l + 1) / (4 * np.pi) * np.exp(gammaln(l - mm + 1) - gammaln(l + mm + 1)) * lpmv(mm, l, z / r) ** 2
    dens = radial(r) ** 2 * ang
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    im = ax[0].pcolormesh(q, q, np.sqrt(dens), shading="auto", cmap="magma"); fig.colorbar(im, ax=ax[0], label="$|\\psi|$")
    ax[0].set(xlabel="$x/a_0$", ylabel="$z/a_0$", aspect="equal", title=f"$n={n},\\ \\ell={l},\\ m={mm},\\ Z={charge}$")
    rr = np.linspace(1e-6, 2 * size, 6000); p = rr**2 * radial(rr) ** 2; dr = rr[1] - rr[0]
    ax[1].plot(rr, p); r_mean = np.sum(rr * p) * dr
    ax[1].axvline(r_mean, color="k", ls=":", label=f"$\\langle r\\rangle={r_mean:.2f}\\,a_0$")
    ax[1].set(xlabel="$r/a_0$", ylabel="$r^2R^2$", title=f"{n - l - 1} radial nodes"); ax[1].legend()
    plt.tight_layout(); plt.show()
    print(f"E = {-charge**2 / (2 * n**2):.4f} Ha; norm {np.sum(p) * dr:.6f}; <r> formula {(3 * n**2 - l * (l + 1)) / (2 * charge):.3f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_orbital, n=widgets.IntSlider(value=3, min=1, max=7, step=1, continuous_update=False),
                     ell=widgets.IntSlider(value=1, min=0, max=6, step=1, continuous_update=False),
                     m=widgets.IntSlider(value=0, min=0, max=6, step=1, continuous_update=False),
                     charge=widgets.IntSlider(value=1, min=1, max=5, step=1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_orbital()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Degeneracy and hidden symmetry.** The $\ell$-degeneracy of hydrogen, which is reproduced to $10^{-9}$ by the numerics, is special to the $1/r$ potential. Any deviation lifts it: screening by inner electrons in
alkali atoms (quantum defects), finite nuclear size, relativistic corrections and the Lamb shift. The Yukawa challenge explores this.

**Sizes of atoms.** $\langle r\rangle\propto n^2$. Rydberg atoms with $n\sim100$ are micrometres in size. For fixed $n$, the low-$\ell$ states have more spread
(larger $\langle r^2\rangle-\langle r\rangle^2$) and penetrate closer to the nucleus. This is why in many-electron atoms $s$ electrons are bound more strongly than $p$ and $d$ electrons of the same shell.

**Basis sets in chemistry.** Practical Gaussian basis sets (STO-nG, cc-pVXZ) are contracted combinations optimized exactly as in §5.3, and their slow convergence for the cusp is a central
issue in quantum chemistry. Explicitly correlated (F12) methods address the related electron–electron cusp.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: discovering deuterium in the Balmer spectrum

**Problem.** Natural hydrogen contains about 0.015 % deuterium. In 1932 Urey, Brickwedde and Murphy identified this isotope from weak satellites of the Balmer lines. How far from H$_\alpha$ ($3\to2$) is the deuterium line, and what resolving power does a spectrometer need to separate the two?

**Theory.** The nucleus is not infinitely heavy, so the reduced mass replaces $m_e$ and $E_n=-hcR_\infty\,\dfrac{1}{1+m_e/M}\,\dfrac1{n^2}$. The wavelength is $\lambda^{-1}=\dfrac{R_\infty}{1+m_e/M}\left(\dfrac14-\dfrac19\right)$. We then *simulate* a spectrum of an enriched sample (20 % D) with thermal Doppler broadening at 500 K and three instrumental resolving powers $\mathcal R=\lambda/\delta\lambda$.
""")

code(r'''
from scipy import constants as SI

M_nuc = {"H": SI.m_p, "D": SI.physical_constants["deuteron mass"][0]}
lam_Ha = {iso: 1 / (SI.Rydberg / (1 + SI.m_e / M) * (1 / 4 - 1 / 9)) for iso, M in M_nuc.items()}
shift_HD = lam_Ha["H"] - lam_Ha["D"]
R_needed = lam_Ha["H"] / shift_HD
fwhm_D = {iso: lam_Ha[iso] * np.sqrt(8 * np.log(2) * SI.k * 500 / (M * SI.c**2)) for iso, M in M_nuc.items()}
for iso in lam_Ha:
    print(f"{iso}: vacuum wavelength {lam_Ha[iso] * 1e9:.4f} nm, Doppler width at 500 K {fwhm_D[iso] * 1e12:.1f} pm")
print(f"isotope shift {shift_HD * 1e9:.4f} nm, required resolving power about {R_needed:.0f}")

wl = np.linspace(-0.35, 0.25, 3000) * 1e-9 + lam_Ha["H"]
plt.figure(figsize=(8, 3.6)); dip = {}
for Rp in (2000, 5000, 50000):
    prof = np.zeros_like(wl)
    for iso, frac in (("H", 0.8), ("D", 0.2)):
        s_tot = np.hypot(fwhm_D[iso], lam_Ha[iso] / Rp) / np.sqrt(8 * np.log(2))
        prof += frac * np.exp(-(wl - lam_Ha[iso]) ** 2 / (2 * s_tot**2)) / s_tot
    prof /= prof.max(); plt.plot(wl * 1e9, prof, label=f"$\\mathcal{{R}}={Rp}$")
    dip[Rp] = int(np.sum((prof[1:-1] > prof[:-2]) & (prof[1:-1] > prof[2:])))
    print(f"resolving power {Rp:6d}: {dip[Rp]} visible maxima")
plt.xlabel("vacuum wavelength (nm)"); plt.ylabel("intensity (normalized)"); plt.legend(); plt.tight_layout(); plt.show()
''')

md(r"""
**Conclusion.** The deuterium line lies 0.179 nm to the blue of H$_\alpha$, so a resolving power of about 3 700 is needed, which a good grating reaches easily. The real difficulty was abundance: at 0.015 % the weak line must stand out from the wing of a line several thousand times stronger, so Urey's group enriched the sample by distilling liquid hydrogen. The absolute
wavelengths here omit fine structure (relative size $\sim\alpha^2\approx5\times10^{-5}$) and are vacuum values, but these corrections almost cancel in the isotope *shift*. The same reduced-mass argument identifies deuterium in planetary atmospheres and interstellar gas.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is the logarithmic grid well suited to the Coulomb problem? What would be the analogous choice for the harmonic oscillator?
2. Why must every Gaussian-basis energy lie above $-0.5$ Ha?
3. What degeneracy does the $n=3$ shell have, including spin?

### B. Guided mathematical exercises
4. Derive the transformed equation $w''=gw$ for $x=\ln r$, $u=e^{x/2}w$.
5. Derive the matrix elements $S$, $T$, $V$ for $\chi=r^{\ell+1}e^{-\alpha r^2}$.
6. Prove the virial theorem $\langle T\rangle=-E$ for hydrogen, and check it numerically with the Gaussian solution for $N=12$.

### C. Programming exercises
7. Extend the Numerov code to hydrogen-like ions ($Z=2,3$) and verify the $Z^2$ scaling of the energies and the $1/Z$ scaling of $\langle r\rangle$.
8. Compute $\langle r^{-2}\rangle$ and $\langle r^{-3}\rangle$ numerically (needed for fine structure, 3D-05), and compare with the closed forms $\frac{1}{n^3(\ell+\frac12)}$ and $\frac{1}{n^3\ell(\ell+\frac12)(\ell+1)}$.

### D. Numerical investigation
9. Optimize all $N$ exponents independently (not even-tempered) for $N\leq6$, and compare with even-tempered sets.
10. At which $N$ does `eigh(H, S)` fail for a fixed $\beta=1.5$? Remove near-dependent combinations by canonical orthogonalization (discard small eigenvalues of $S$) and continue.

### E. Independent problem
11. **Positronium and muonic hydrogen.** Include the reduced mass $\mu$, and compute the ground-state energies and radii of hydrogen, positronium and muonic hydrogen in eV and fm.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1–§5.3 for $Z=2$ (He$^+$). Confirm $E_{1s}=-2$ Ha with Numerov to $10^{-9}$, and the Gaussian convergence pattern.

### Level 2 — Independent investigation: optimizing even-tempered bases
Study the optimal $\alpha_0(N)$ and $\beta(N)$ for the $1s$ state. Test the proposed asymptotic laws $\ln\beta\propto N^{-1/2}$ and error $\propto\exp(-c\sqrt N)$ (Kutzelnigg, 1994), and discuss the role of
the cusp. Compare with a basis optimized for $\langle r\rangle$ rather than the energy.

### Level 3 — Research question: the screened Coulomb (Yukawa) potential
*Hypothesis:* "For $V=-\frac{Z}{r}e^{-r/\lambda}$, the $\ell$-degeneracy is lifted (states with larger $\ell$ lie higher), and each bound state disappears at a critical screening length $\lambda_c(n,\ell)$.
The ground state survives down to $\lambda_c\approx0.84a_0/Z$."

Use log-grid Numerov to compute $E_{n\ell}(\lambda)$, determine the critical screening lengths, and compare with the literature value for the $1s$ state (Rogers, Graboske and Harwood, 1970).
Discuss the relevance for plasmas and for electrons in semiconductors.
""")

md(r"""
## 11. References

### Foundational
1. E. Schrödinger, "Quantisierung als Eigenwertproblem (Erste Mitteilung)", *Ann. Phys.* **79**, 361 (1926).
2. H. A. Bethe and E. E. Salpeter, *Quantum Mechanics of One- and Two-Electron Atoms*, Springer (1957).
3. S. F. Boys, "Electronic wave functions. I. A general method of calculation for the stationary states of any molecular system", *Proc. R. Soc. Lond. A* **200**, 542 (1950).
4. T. Kato, "On the eigenfunctions of many-particle systems in quantum mechanics", *Commun. Pure Appl. Math.* **10**, 151 (1957).

### Further reading (optional)
5. J. M. Thijssen, *Computational Physics*, 2nd ed., Cambridge University Press (2007), ch. 2–4 (Numerov on logarithmic grids, Gaussian basis sets).
6. B. Klahn and J. D. Morgan III, "Rates of convergence of variational calculations and of expectation values", *J. Chem. Phys.* **81**, 410 (1984).
7. W. Kutzelnigg, "Theory of the expansion of wave functions in a Gaussian basis", *Int. J. Quantum Chem.* **51**, 447 (1994).
8. F. J. Rogers, H. C. Graboske and D. J. Harwood, "Bound eigenstates of the static screened Coulomb potential", *Phys. Rev. A* **1**, 1577 (1970).
""")

self_test_cell(B, r'''
checks["real problem: H-alpha isotope shift 0.179 nm; lines merge at R = 2000 and split at R = 5000"] = abs(shift_HD * 1e9 - 0.1786) < 5e-4 and dip == {2000: 1, 5000: 2, 50000: 2}  # added: real-world
checks["SymPy: exact R_nl solve the equation, normalized, <r> formula"] = all(sym_checks)
checks["SymPy: single-Gaussian optimum"] = smp.simplify(E_opt + 4 / (3 * smp.pi)) == 0
checks["Numerov log grid: E_1s to 1e-8 Ha"] = err_1s < 1e-8
checks["Numerov log grid: order 4"] = abs(order_log - 4) < 0.2
checks["all levels n <= 4 to 1e-9; l-degeneracy"] = max_err < 1e-9 and max(deg_spread.values()) < 1e-9
checks["node counts n - l - 1"] = nodes_ok
checks["<r>, <r^2>, <1/r> match closed forms"] = ev_dev < 1e-6
checks["Gaussian matrix elements = quadrature"] = quad_dev < 1e-6
checks["variational upper bound, monotone in N"] = upper and mono
checks["single Gaussian alpha = 8/(9 pi)"] = abs(single[1] - 8 / (9 * np.pi)) < 1e-6
checks["cusp: s converges slower than p"] = ratio_2p < 0.1
''')

OUTPUT = B.save("notebooks/03_three_dimensional_qm/3D-03_hydrogen_atom.ipynb")
