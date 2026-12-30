"""Builder for 3D-02: Spherical Potential Well."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("3D-02", "Spherical Potential Wells: Radial Equation, Bessel Functions and Shell Structure", module=3, week=7)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Particle in an infinite and in a finite spherical well"),
    ("Analytical methods", "Separation in spherical coordinates, radial equation for $u=rR$, spherical Bessel functions $j_\\ell$ and modified spherical Bessel functions $k_\\ell$, binding thresholds"),
    ("Numerical methods", "FD on $u(r)$ with $u(0)=0$, matrix Numerov (with the $\\ell=1$ boundary correction), Numerov shooting, root finding for Bessel zeros"),
    ("Prerequisites", "QM-02 (finite well, cell averaging), QM-06/07 (Numerov, shooting), 3D-01"),
    ("Packages", "`numpy`, `scipy` (`special.spherical_jn/kn`, `optimize.brentq`, sparse `eigs`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, about 20 s"),
], ["Radial FD", "Matrix Numerov", "Shooting", "Bessel-function matching"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Reduce** a spherically symmetric 3D problem to the radial equation for $u(r)=rR(r)$ with the centrifugal potential $\hbar^2\ell(\ell+1)/2mr^2$, and justify $u(0)=0$.
2. **Compute** infinite-well energies from the zeros of $j_\ell$, and finite-well energies by matching $j_\ell$ inside to $k_\ell$ outside.
3. **Implement** FD, matrix-Numerov and shooting solvers for the radial equation, and diagnose a loss of convergence order caused by the singular centrifugal term at $\ell=1$.
4. **Explain** the $\ell$-ordering of levels and the resulting shell closures ("magic numbers") of the spherical well.
5. **Show** that binding in 3D requires a minimum well depth, and find the threshold law of the binding energy for $\ell=0$ and $\ell\geq1$.
""")

md(r"""
## 2. Physical background

Spherical wells are the simplest models of finite, round systems: atomic nuclei (the nuclear shell model starts from a spherical well), metal clusters (the "jellium" model explains the
magic numbers 8, 20, 40, 58, … of sodium clusters seen by Knight et al., 1984), quantum dots and the deuteron. Spherical symmetry makes angular momentum $\ell$ a good quantum number.
Each radial level has a $(2\ell+1)$-fold degeneracy, and the ordering of $(n,\ell)$ levels produces **shells** separated by gaps.

Two features differ fundamentally from 1D:

* A 3D well must be **deep enough to bind at all**. In 1D any attractive well has a bound state.
* The centrifugal barrier pushes states with large $\ell$ outward and up. It also holds weakly bound $\ell\geq1$ states in place near threshold.

**Questions investigated**

1. How are the levels ordered in $n$ and $\ell$, and what are the shell closures?
2. How accurately do FD, Numerov and shooting solve the radial equation, and what limits their order?
3. How deep must a finite well be to bind a state of given $\ell$, and how does the binding energy behave at threshold?
""")

md(r"""
## 3. Mathematical formulation

$$
V(r)=\begin{cases}-V_0 & r<a\\ 0\ (\text{finite well})\ \text{or}\ \infty\ (\text{infinite well}) & r>a\end{cases},\qquad
\psi_{n\ell m}=\frac{u_{n\ell}(r)}{r}Y_\ell^m(\theta,\phi),
$$

$$
-\frac{\hbar^2}{2m}u''+\Big[V(r)+\frac{\hbar^2\ell(\ell+1)}{2mr^2}\Big]u=Eu,\qquad u(0)=0,\quad \int_0^\infty|u|^2dr=1.
$$

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$, $m$ | units | 1 |
| $a$ | well radius | 1 |
| $V_0$ | depth of the finite well | 30 (and varied) |
| $R$ | outer radius of the numerical domain (finite well) | 10 |
""")

code(STANDARD_IMPORTS + r'''
from scipy.special import spherical_jn, spherical_kn
from scipy.optimize import brentq
from scipy.linalg import eigh_tridiagonal

HBAR = MASS = 1.0
A_R = 1.0
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Radial equation and boundary condition

With $\psi=R(r)Y_\ell^m$ and $u=rR$, the Laplacian becomes $\frac1r\frac{d^2}{dr^2}(r\,\cdot)-\frac{\ell(\ell+1)}{r^2}$, which gives the 1D-like radial equation above. Near the origin, the centrifugal
term dominates, so $u\sim r^{\ell+1}$ or $u\sim r^{-\ell}$. Only $u\sim r^{\ell+1}$ is admissible: for $\ell\geq1$ the other is not normalizable, and for $\ell=0$, $u\to\text{const}$ would give $\psi\sim1/r$,
whose Laplacian contains a delta function. Hence $u(0)=0$ for all $\ell$.

### 4.2 Infinite well

Inside, $u=kr\,j_\ell(kr)$ with $\hbar k=\sqrt{2mE}$, where $j_\ell$ is the spherical Bessel function. The wall gives $j_\ell(ka)=0$, so

$$
E_{n\ell}=\frac{\hbar^2z_{n\ell}^2}{2ma^2},\qquad z_{n\ell}=n\text{-th positive zero of }j_\ell.
$$

For $\ell=0$, $j_0=\sin x/x$ and $z_{n0}=n\pi$, the 1D box. For $\ell\geq1$ the zeros are found numerically.

### 4.3 Finite well

Inside, $u\propto r\,j_\ell(kr)$ with $\hbar k=\sqrt{2m(E+V_0)}$. Outside, the decaying solution is $u\propto r\,k_\ell(\kappa r)$ with $\hbar\kappa=\sqrt{-2mE}$, where $k_\ell$ is the modified spherical Bessel
function, proportional to $h_\ell^{(1)}(i\kappa r)$. Continuity of $u'/u$ at $r=a$ gives

$$
k\,\frac{j_\ell'(ka)}{j_\ell(ka)}=\kappa\,\frac{k_\ell'(\kappa a)}{k_\ell(\kappa a)}.
$$

**Threshold.** As $E\to0^-$, $k_\ell(x)\propto x^{-\ell-1}$, so the right side tends to $-(\ell+1)/a$. With the identity $xj_\ell'+(\ell+1)j_\ell=xj_{\ell-1}$, the condition for a state at zero energy becomes
$j_{\ell-1}(k_ca)=0$. For $\ell=0$, with $j_{-1}(x)=\cos x/x$, this is $\cos(k_ca)=0$. The critical depths are

$$
V_c^{(\ell=0)}=\frac{\pi^2\hbar^2}{8ma^2},\qquad V_c^{(\ell)}=\frac{\hbar^2z_{1,\ell-1}^2}{2ma^2}\ (\ell\geq1).
$$
""")

code(r'''
r_s, k_s = smp.symbols("r k", positive=True)
sym_res = []
for l in range(4):
    u = r_s * smp.expand_func(smp.jn(l, k_s * r_s))
    res = smp.simplify(-smp.diff(u, r_s, 2) / 2 + l * (l + 1) / (2 * r_s**2) * u - k_s**2 / 2 * u)
    sym_res.append(res)
print("residuals of the radial equation for u = r j_l(kr), l = 0..3:", sym_res)
x_s = smp.symbols("x", positive=True)
ident = [smp.simplify(smp.expand_func(x_s * smp.diff(smp.jn(l, x_s), x_s) + (l + 1) * smp.jn(l, x_s) - x_s * smp.jn(l - 1, x_s))) for l in range(1, 4)]
print("identity x j_l' + (l+1) j_l - x j_(l-1) for l = 1..3:", ident)
assert all(r_ == 0 for r_ in sym_res) and all(i == 0 for i in ident)


def jl_zeros(l, n, xmax=80.0):
    xs = np.linspace(0.3, xmax, 8000)
    v = spherical_jn(l, xs)
    z = []
    for i in range(len(xs) - 1):
        if v[i] * v[i + 1] < 0:
            z.append(brentq(lambda t: spherical_jn(l, t), xs[i], xs[i + 1], xtol=1e-15))
            if len(z) == n:
                break
    return np.array(z)


ZEROS = {l: jl_zeros(l, 6) for l in range(8)}
print(f"{'l':>2}  first zeros of j_l")
for l in range(5):
    print(f"{l:>2}  " + "  ".join(f"{z:9.6f}" for z in ZEROS[l][:4]))
assert np.allclose(ZEROS[0], np.pi * np.arange(1, 7), atol=1e-13)
''')

md(r"""
## 5. Numerical methods

### 5.1 Infinite well: FD and matrix Numerov

**FD.** $r_i=ih$, $h=a/(N+1)$: tridiagonal $H_{ii}=\frac{\hbar^2}{mh^2}+\frac{\hbar^2\ell(\ell+1)}{2mr_i^2}$, $H_{i,i\pm1}=-\frac{\hbar^2}{2mh^2}$, with $O(h^2)$ accuracy.

**Matrix Numerov.** (QM-06) $\big(-\tfrac{\hbar^2}{2m}D_2+\mathsf BV\big)u=E\,\mathsf Bu$ with $\mathsf B=\tfrac1{12}\mathrm{tridiag}(1,10,1)$, which is $O(h^4)$ for smooth $Vu$.

**A subtlety at $\ell=1$.** The Numerov stencil at $r_1$ involves $(Vu)_0$, the product of the potential and $u$ at the origin. In the matrix this is silently set to $u_0V_0=0$. That is
correct for $\ell=0$ (no centrifugal term) and for $\ell\geq2$ ($u\sim r^{\ell+1}$ vanishes faster than $1/r^2$ grows). For $\ell=1$, however,
$(Vu)_0=\lim_{r\to0}u/r^2=u''(0)/2\neq0$. The missing term is $O(1)$ at one grid point and costs one order of accuracy. The fix is to approximate $(Vu)_0\approx u_1/h^2$, which adds
$\frac{1}{12h^2}$ to the first diagonal element of the Numerov matrix.
""")

code(r'''
def fd_radial(l, N, R=A_R, V=None, k=6):
    h = R / (N + 1)
    r = h * np.arange(1, N + 1)
    d = HBAR**2 / (MASS * h**2) + HBAR**2 * l * (l + 1) / (2 * MASS * r**2) + (0 if V is None else V(r, h))
    e = -HBAR**2 / (2 * MASS * h**2) * np.ones(N - 1)
    return eigh_tridiagonal(d, e, select="i", select_range=(0, k - 1), eigvals_only=True)


def numerov_radial(l, N, R=A_R, k=4, fix=True):
    h = R / (N + 1)
    r = h * np.arange(1, N + 1)
    Vr = HBAR**2 * l * (l + 1) / (2 * MASS * r**2)
    D2 = sp.diags([np.ones(N - 1), -2 * np.ones(N), np.ones(N - 1)], [-1, 0, 1]) / h**2
    Bm = sp.diags([np.ones(N - 1), 10 * np.ones(N), np.ones(N - 1)], [-1, 0, 1]) / 12
    A = (-HBAR**2 / (2 * MASS) * D2 + Bm @ sp.diags(Vr)).tolil()
    if fix and l == 1:
        A[0, 0] += HBAR**2 / MASS / (12 * h**2)          # (Vu)_0 = lim u/r^2 ~ u_1/h^2 (times hbar^2 l(l+1)/2m = 1)
    ev = spla.eigs(A.tocsc(), k=k, M=Bm.tocsc(), sigma=0.0, which="LM", return_eigenvectors=False)
    return np.sort(ev.real)


E_inf = {l: HBAR**2 * ZEROS[l]**2 / (2 * MASS * A_R**2) for l in ZEROS}
print(f"{'l':>2} {'N':>5} {'FD error':>11} {'Numerov (raw)':>14} {'Numerov (fixed)':>16}")
orders = {}
for l in range(4):
    errs = []
    for N in [100, 200, 400]:
        e_fd = fd_radial(l, N, k=1)[0] - E_inf[l][0]
        e_nr = numerov_radial(l, N, fix=False)[0] - E_inf[l][0]
        e_nf = numerov_radial(l, N, fix=True)[0] - E_inf[l][0]
        errs.append((e_fd, e_nr, e_nf))
        print(f"{l:>2} {N:>5} {e_fd:>11.3e} {e_nr:>14.3e} {e_nf:>16.3e}")
    errs = np.abs(np.array(errs))
    orders[l] = np.log2(errs[1] / errs[2])
for l in range(4):
    print(f"l = {l}: observed orders  FD {orders[l][0]:.2f}, Numerov raw {orders[l][1]:.2f}, Numerov fixed {orders[l][2]:.2f}")
assert abs(orders[1][1] - 3) < 0.15 and abs(orders[1][2] - 4) < 0.15 and all(abs(orders[l][0] - 2) < 0.05 for l in range(4))
''')

md(r"""
FD is second order for every $\ell$, and Numerov is fourth order for $\ell=0,2,3$. For $\ell=1$ the raw Numerov matrix converges only as $h^3$. The one-line boundary correction
restores $h^4$. This kind of order reduction at a singular point is common, and measuring the observed order is the only reliable way to detect it.

### 5.2 Shooting

**Algorithm.** Integrate the Numerov recurrence outward from $u_0=0$, $u_1=h^{\ell+1}$ to $r=a$, and find the energies with $u(a;E)=0$ by bracketing and Brent's method. The same $\ell=1$ correction applies:
the term $(1+\tfrac{h^2}{12}k_0^2)u_0$, with $k^2=2m(E-V)/\hbar^2$, is replaced by its limit $-u_1/6$.
""")

code(r'''
def shoot_u_end(E, l, N, R=A_R, Vfun=None):
    h = R / N
    r = h * np.arange(N + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Veff = np.where(r > 0, HBAR**2 * l * (l + 1) / (2 * MASS * r**2), 0.0) + (0 if Vfun is None else Vfun(r))
    f = 1 + h**2 / 12 * 2 * MASS * (E - Veff) / HBAR**2
    u = np.zeros(N + 1)
    u[1] = h**(l + 1)
    term_prev = -u[1] / 6 if l == 1 else 0.0           # (1 + h^2 k_0^2 / 12) u_0 in the limit r -> 0
    for n in range(1, N):
        u[n + 1] = ((12 - 10 * f[n]) * u[n] - term_prev) / f[n + 1]
        term_prev = f[n] * u[n]
    return u[-1] / np.max(np.abs(u))


def shoot_levels(l, N, nlev=3, Emax=None):
    Emax = Emax or 1.2 * E_inf[l][nlev - 1]
    Es = np.linspace(0.5 * E_inf[l][0], Emax, 300)
    v = [shoot_u_end(E, l, N) for E in Es]
    out = []
    for i in range(len(Es) - 1):
        if v[i] * v[i + 1] < 0:
            out.append(brentq(shoot_u_end, Es[i], Es[i + 1], args=(l, N), xtol=1e-14))
    return np.array(out[:nlev])


shoot_err = {}
t0 = time.perf_counter()
for l in range(4):
    e1 = np.abs(shoot_levels(l, 400) - E_inf[l][:3])
    e2 = np.abs(shoot_levels(l, 800) - E_inf[l][:3])
    shoot_err[l] = (e2.max(), np.log2(e1[-1] / e2[-1]))         # order measured on the highest (least accurate) level
    print(f"l = {l}: shooting N = 800, max error of 3 levels {e2.max():.2e}, observed order (3rd level) {shoot_err[l][1]:.2f}")
print(f"shooting time {time.perf_counter() - t0:.1f} s")
assert all(v[0] < 1e-7 for v in shoot_err.values()) and all(abs(v[1] - 4) < 0.3 for v in shoot_err.values())
''')

md(r"""
### 5.3 Level ordering and shell closures

Each $(n,\ell)$ level holds $2(2\ell+1)$ fermions (spin included). Filling the levels in energy order gives the cumulative occupation numbers at which a shell is closed.
""")

code(r'''
labels = "spdfghik"
levels = sorted([(E_inf[l][n], n + 1, l) for l in range(8) for n in range(4)])[:16]
cum = 0
magic = []
print(f"{'level':>6} {'E/E_1s':>8} {'2(2l+1)':>8} {'cumulative':>11}")
for E, n, l in levels:
    cum += 2 * (2 * l + 1)
    magic.append(cum)
    print(f"{str(n) + labels[l]:>6} {E / E_inf[0][0]:>8.4f} {2 * (2 * l + 1):>8} {cum:>11}")
order_str = [str(n) + labels[l] for _, n, l in levels]
print("ordering:", " ".join(order_str))
assert order_str[:8] == ["1s", "1p", "1d", "2s", "1f", "2p", "1g", "2d"] and magic[:6] == [2, 8, 18, 20, 34, 40]
''')

md(r"""
The infinite spherical well gives the closures **2, 8, 18, 20, 34, 40, 58, 68, 90, 92, …**. Clusters of alkali atoms indeed show enhanced stability at 2, 8, 20, 40, 58 (a softer
potential shifts 18 and 34 away). Real nuclei have magic numbers 2, 8, 20, 28, 50, 82, 126. Reproducing those requires a strong **spin–orbit** term (Mayer; Haxel, Jensen and Suess, 1949), which is the Level 3 challenge.

### 5.4 Finite well: Bessel matching and FD

**Algorithm.** Solve the matching condition in the pole-free form $G(E)=k\,j_\ell'(ka)-\kappa\frac{k_\ell'(\kappa a)}{k_\ell(\kappa a)}j_\ell(ka)=0$ with Brent's method. For the FD cross-check, use the
domain $[0,R]$ with $R=10$ and cell-averaged potential at the discontinuity (QM-02), followed by Richardson extrapolation.
""")

code(r'''
def G_match(E, l, V0, a=A_R):
    k = np.sqrt(2 * MASS * (E + V0)) / HBAR
    kap = np.sqrt(-2 * MASS * E) / HBAR
    return k * spherical_jn(l, k * a, derivative=True) - kap * spherical_kn(l, kap * a, derivative=True) / spherical_kn(l, kap * a) * spherical_jn(l, k * a)


def finite_levels(l, V0, ngrid=6000):
    Es = np.unique(np.concatenate([np.linspace(-V0 * (1 - 1e-10), -1e-10, ngrid), -np.logspace(-12, -2, 400)]))
    v = G_match(Es, l, V0)
    return np.array([brentq(G_match, Es[i], Es[i + 1], args=(l, V0), xtol=1e-14) for i in range(len(Es) - 1) if v[i] * v[i + 1] < 0])


V0 = 30.0
FIN = {l: finite_levels(l, V0) for l in range(7)}
for l in range(7):
    print(f"l = {l}: bound states " + ", ".join(f"{E:.8f}" for E in FIN[l]))


def V_cell(V0_, a=A_R):
    def V(r, h):
        return -V0_ * np.clip((np.minimum(r + h / 2, a) - (r - h / 2)) / h, 0, 1)
    return V


R_OUT = 10.0
fd_check = {}
for l in [0, 1, 2]:
    nb = len(FIN[l])
    hs, Es_ = [], []
    for N in [1999, 3999]:
        hs.append(R_OUT / (N + 1))
        Es_.append(fd_radial(l, N, R=R_OUT, V=V_cell(V0), k=nb)[:nb])
    rich = (4 * Es_[1] - Es_[0]) / 3
    fd_check[l] = (np.max(np.abs(Es_[1] - FIN[l])), np.max(np.abs(rich - FIN[l])))
    print(f"l = {l}: FD (h = {hs[1]:.4f}) max error {fd_check[l][0]:.2e}; Richardson {fd_check[l][1]:.2e}")
assert all(v[1] < 1e-5 for v in fd_check.values())
''')

md(r"""
The bound states from Bessel matching agree with the FD results, and Richardson extrapolation improves FD to $10^{-6}$ or better. The well binds states up to $\ell=4$, and the second $d$ state at
$E\approx-0.098$ is very weakly bound. As in the infinite well, the ordering mixes $n$ and $\ell$: $1s,1p,1d,2s,1f,2p,\dots$

### 5.5 Binding thresholds
""")

code(r'''
Vc = {0: HBAR**2 * np.pi**2 / (8 * MASS * A_R**2)}
for l in range(1, 5):
    Vc[l] = HBAR**2 * ZEROS[l - 1][0]**2 / (2 * MASS * A_R**2)
thr_ok, expo = True, {}
print(f"{'l':>2} {'V_c (theory)':>13} {'#bound at 0.999 V_c':>20} {'#bound at 1.001 V_c':>20} {'threshold exponent':>19}")
for l in range(5):
    below, above = len(finite_levels(l, 0.999 * Vc[l])), len(finite_levels(l, 1.001 * Vc[l]))
    thr_ok &= (below == 0 and above == 1)
    eb = [-finite_levels(l, Vc[l] * (1 + eps))[-1] for eps in (1e-3, 1e-4)]
    expo[l] = np.log10(eb[0] / eb[1])
    print(f"{l:>2} {Vc[l]:>13.6f} {below:>20d} {above:>20d} {expo[l]:>19.3f}")
assert thr_ok and abs(expo[0] - 2) < 0.02 and all(abs(expo[l] - 1) < 0.05 for l in range(1, 5))
''')

md(r"""
**Every** $\ell$ needs a finite minimum depth, and the thresholds rise with $\ell$. The threshold behaviour differs qualitatively:

* $\ell=0$: $E_b\propto(V_0-V_c)^2$. The state emerges from a *virtual state*. Its wave function extends to $1/\kappa\to\infty$, a **halo** (as in the deuteron and in halo nuclei such as $^{11}$Li).
* $\ell\geq1$: $E_b\propto(V_0-V_c)$. The centrifugal barrier keeps the state localized even at zero binding. For $\ell=1$ the linear law has logarithmic corrections, visible as the small deviation of the exponent.

## 6. Comparison of numerical methods

| Method | Order | Remarks |
|---|---|---|
| Bessel zeros / matching | exact | needs analytical solutions in each region |
| FD on $u(r)$ | 2 | simple; cell averaging keeps $O(h^2)$ at the step; Richardson helps |
| Matrix Numerov | 4 (3 for $\ell=1$ without correction) | generalized eigenproblem; boundary term matters |
| Numerov shooting | 4 | cheap, one level at a time; natural for single-level refinement |
""")

code(r'''
print(f"{'method':<34} {'error (infinite well, 1p)':>26}")
print(f"{'FD, N = 400':<34} {abs(fd_radial(1, 400, k=1)[0] - E_inf[1][0]):>26.2e}")
print(f"{'Numerov matrix raw, N = 400':<34} {abs(numerov_radial(1, 400, fix=False)[0] - E_inf[1][0]):>26.2e}")
print(f"{'Numerov matrix fixed, N = 400':<34} {abs(numerov_radial(1, 400)[0] - E_inf[1][0]):>26.2e}")
print(f"{'Numerov shooting, N = 400':<34} {abs(shoot_levels(1, 400, 1)[0] - E_inf[1][0]):>26.2e}")
''')

md(r"""
## 7. Visualization

### 7.1 Radial densities and shell diagram
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
rr = np.linspace(0, A_R, 400)
for (n, l), c in zip([(1, 0), (1, 1), (1, 2), (2, 0), (2, 1)], ["C0", "C1", "C2", "C3", "C4"]):
    k = ZEROS[l][n - 1] / A_R
    u = rr * spherical_jn(l, k * rr)
    u /= np.sqrt(np.trapezoid(u**2, rr))
    axs[0].plot(rr, u**2, color=c, label=f"{n}{labels[l]}")
axs[0].set_xlabel("$r/a$"); axs[0].set_ylabel(r"$|u_{n\ell}(r)|^2$"); axs[0].legend(fontsize=8)
axs[0].set_title(r"Radial probability densities: larger $\ell$ pushes outward")
for E, n, l in levels[:12]:
    axs[1].hlines(E / E_inf[0][0], l - 0.35, l + 0.35, lw=2, color=f"C{l}")
    axs[1].text(l + 0.4, E / E_inf[0][0], f"{n}{labels[l]}", va="center", fontsize=7)
cum = 0
for i, (E, n, l) in enumerate(levels[:12]):
    cum += 2 * (2 * l + 1)
    gap = (levels[i + 1][0] - E) / E_inf[0][0]
    if gap > 0.6:
        axs[1].text(7.3, E / E_inf[0][0] + gap / 2, f"{cum}", color="k", fontsize=9, va="center", ha="right", weight="bold")
axs[1].set_xticks(range(8)); axs[1].set_xticklabels(list(labels)); axs[1].set_xlim(-0.6, 7.5)
axs[1].set_xlabel(r"$\ell$"); axs[1].set_ylabel(r"$E/E_{1s}$"); axs[1].set_title("Infinite spherical well: levels and shell closures (bold)")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 Finite well: spectrum versus depth
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
V0s = np.linspace(0.5, 40, 160)
for l in range(4):
    pts = [(v, E) for v in V0s for E in finite_levels(l, v, ngrid=1500)]
    if pts:
        p = np.array(pts)
        axs[0].plot(p[:, 0], p[:, 1] / p[:, 0], ".", ms=2, color=f"C{l}", label=rf"$\ell={l}$")
    axs[0].axvline(Vc[l], color=f"C{l}", ls=":", lw=1)
axs[0].set_xlabel(r"$V_0$"); axs[0].set_ylabel(r"$E/V_0$"); axs[0].legend(fontsize=8)
axs[0].set_title("Bound states appear at the thresholds (dotted)")
rr = np.linspace(1e-3, 6, 600)
for l, c in [(0, "C0"), (2, "C2")]:
    V0t = Vc[l] * 1.01
    E = finite_levels(l, V0t)[-1]
    k, kap = np.sqrt(2 * (E + V0t)), np.sqrt(-2 * E)
    u = np.where(rr < A_R, rr * spherical_jn(l, k * rr) / (A_R * spherical_jn(l, k * A_R)), rr * spherical_kn(l, kap * rr) / (A_R * spherical_kn(l, kap * A_R)))
    u /= np.sqrt(np.trapezoid(u**2, rr))
    axs[1].plot(rr, u**2, color=c, label=rf"$\ell={l}$, $V_0=1.01V_c$, $E_b={-E:.1e}$")
axs[1].axvline(A_R, color="k", lw=0.8)
axs[1].set_xlabel("$r/a$"); axs[1].set_ylabel(r"$|u|^2$ (normalized on $[0,6a]$)"); axs[1].legend(fontsize=8)
axs[1].set_title("Near threshold: s-wave halo vs. confined d-wave")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Interactive exploration (optional)
""")

code(r'''
def explore(V0_w=30.0):
    fig, ax = plt.subplots(figsize=(6, 3))
    for l in range(6):
        for E in finite_levels(l, V0_w, ngrid=2000):
            ax.hlines(E, l - 0.3, l + 0.3, color=f"C{l}", lw=2)
    ax.set_xlabel("l"); ax.set_ylabel("E"); ax.set_ylim(-V0_w, 0)
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, V0_w=widgets.FloatSlider(value=30, min=1, max=80, step=0.5))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: a finite spherical well with adjustable mass

Bound states of a finite spherical well ($\hbar=m_e=1$ units), from a finite-difference radial Hamiltonian. Parameters: radius, depth, particle mass, and the state $(n_r,\ell)$ that is drawn.

**Experiments:** (1) Reduce the depth until the last $s$ state disappears, and compare with $V_0R^2m=\pi^2/8$. (2) At fixed $V_0R^2m$, vary the radius. What happens to the number of bound states? (3) Compare the leakage outside the well for $\ell=0$ and $\ell=3$ at similar binding energies.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_spherical_well(radius=2.0, depth=12.0, mass=1.0, n_r=0, ell=0):
    from scipy.linalg import eigh_tridiagonal
    r_max = radius + 8 / np.sqrt(2 * mass * depth) + 2 * radius
    n = 1200; h = r_max / n; r = (np.arange(n) + 1) * h
    v = np.where(r < radius, -depth, 0.0); v[np.abs(r - radius) < h / 2] = -depth / 2
    t = 1 / (2 * mass * h**2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); counts = []
    for l in range(7):
        w, u = eigh_tridiagonal(2 * t + v + l * (l + 1) / (2 * mass * r**2), -t * np.ones(n - 1), select="v", select_range=(-depth, -1e-6))
        counts.append(len(w))
        ax[0].hlines(w, l - 0.35, l + 0.35, color="C3" if l == ell else "C0")
        if l == ell and n_r < len(w):
            dens = u[:, n_r] ** 2 / h; e_sel = w[n_r]
            ax[1].plot(r, dens); ax[1].fill_between(r, dens, where=r >= radius, alpha=0.4)
            ax[1].set_title(f"$E={e_sel:.3f}$, probability outside {np.sum(dens[r > radius]) * h:.3f}")
    ax[1].axvline(radius, color="k", ls=":"); ax[1].set(xlabel="$r$", ylabel="$|u(r)|^2$")
    if n_r >= counts[ell]:
        ax[1].text(0.5, 0.5, "this state is not bound", ha="center", transform=ax[1].transAxes)
    ax[0].set(xlabel="$\\ell$", ylabel="$E$", ylim=(-depth, 0), title="bound levels"); plt.tight_layout(); plt.show()
    print("bound states for l = 0...6:", counts, f"| strength 2 m V0 R^2 = {2 * mass * depth * radius**2:.2f} (first s state at {np.pi**2 / 4:.2f})")

try:
    import ipywidgets as widgets
    widgets.interact(lab_spherical_well, radius=widgets.FloatSlider(value=2.0, min=0.5, max=5.0, step=0.1, continuous_update=False),
                     depth=widgets.FloatSlider(value=12.0, min=0.5, max=40.0, step=0.5, continuous_update=False),
                     mass=widgets.FloatSlider(value=1.0, min=0.1, max=3.0, step=0.1, continuous_update=False),
                     n_r=widgets.IntSlider(value=0, min=0, max=3, step=1, continuous_update=False),
                     ell=widgets.IntSlider(value=0, min=0, max=6, step=1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_spherical_well()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Centrifugal ordering.** At fixed $n$, higher $\ell$ means more kinetic energy in the angular motion, so the energy rises with $\ell$. The rise is weaker than for a radial node, which produces the interleaving
$1d<2s$, $1f<2p$. Degenerate $(2\ell+1)$-multiplets and the gaps between them form shells. Closed shells are spherical and especially stable, and this underlies atomic, cluster and nuclear shell structure.

**Binding in 3D.** The uncertainty principle forbids localizing a particle in a region of size $a$ unless the well depth exceeds the localization energy $\sim\hbar^2/ma^2$. In 1D, the bound
state can spread out arbitrarily far. In 3D, the measure $r^2dr$ makes such spreading cost too much. The s-wave threshold produces **halo states** of enormous size; the deuteron
($E_b=2.2$ MeV, much smaller than the well depth) is a famous near-threshold system.

**Numerics.** The singular centrifugal term is harmless for the exact solution but can degrade numerical schemes. Always measure the order of convergence.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: which size of CdSe quantum dot is green?

**Problem.** Colloidal CdSe quantum dots are used as colour converters in displays. What dot diameter gives a first absorption peak at 530 nm (green)?

**Model.** The effective-mass ("Brus") model treats electron and hole as particles in a sphere of radius $R$:
$$E(R)=E_g+E_{1s}^{(e)}(R)+E_{1s}^{(h)}(R)-\frac{1.8\,e^2}{4\pi\epsilon_0\epsilon R},$$
with $E_g=1.74$ eV, $m_e^*=0.13$, $m_h^*=0.45$, $\epsilon=10.6$. We first use infinite walls (§5.1) and then the finite well (§5.4) with several barrier heights. The result is tested against the empirical sizing curve of Yu et al. (*Chem. Mater.* **15**, 2854, 2003), which is a polynomial fit to electron-microscope sizes.
""")

code(r'''
from scipy import constants as SI
from scipy.optimize import brentq as brentq_qd

Eg_qd, me_qd, mh_qd, eps_qd = 1.74, 0.13, 0.45, 10.6
K_qd = SI.hbar**2 / (2 * SI.m_e * SI.e) * 1e18                             # hbar^2/2m_e in eV nm^2
C_qd = SI.e / (4 * np.pi * SI.epsilon_0) * 1e9                             # e^2/(4 pi eps0) in eV nm

def E1s_dot(m_eff, R, V=None):
    """Lowest s level (eV) in a sphere of radius R (nm); V = barrier height in eV (None: infinite); mass equal on both sides."""
    if V is None:
        return K_qd * np.pi**2 / (m_eff * R**2)
    z0 = R * np.sqrt(V * m_eff / K_qd)
    if z0 <= np.pi / 2:
        return V                                                           # no bound state: edge of the continuum
    z = brentq_qd(lambda s: s * np.cos(s) + np.sqrt(max(z0**2 - s**2, 0)) * np.sin(s), np.pi / 2, min(np.pi, z0))
    return K_qd * z**2 / (m_eff * R**2)

def gap_dot(R, V=None):
    return Eg_qd + E1s_dot(me_qd, R, V) + E1s_dot(mh_qd, R, V) - 1.8 * C_qd / (eps_qd * R)

def yu_diameter(lam_nm):
    return 1.6122e-9 * lam_nm**4 - 2.6575e-6 * lam_nm**3 + 1.6242e-3 * lam_nm**2 - 0.4277 * lam_nm + 41.57

lam_target = 530.0
E_target = SI.h * SI.c / (lam_target * 1e-9 * SI.e)
D_dot = {}
for V_qd in (None, 8.0, 4.0, 2.0, 1.0):
    D_dot[V_qd] = 2 * brentq_qd(lambda R: gap_dot(R, V_qd) - E_target, 0.6, 10)
    print(f"barrier {'infinite' if V_qd is None else f'{V_qd:.0f} eV':>8s}: D = {D_dot[V_qd]:.2f} nm")
print(f"target photon energy {E_target:.3f} eV; empirical sizing curve: D = {yu_diameter(lam_target):.2f} nm")
R_plot = np.linspace(1.0, 4.0, 120); lam_plot = np.linspace(450, 640, 100)
plt.figure(figsize=(7, 3.8))
for V_qd in (None, 4.0, 1.0):
    plt.plot(2 * R_plot, [1e9 * SI.h * SI.c / SI.e / gap_dot(R, V_qd) for R in R_plot],
             label="infinite walls" if V_qd is None else f"{V_qd:.0f} eV barrier")
plt.plot(yu_diameter(lam_plot), lam_plot, "k--", label="Yu et al. (empirical)")
plt.axhline(lam_target, color="green", lw=0.8)
plt.xlabel("diameter (nm)"); plt.ylabel("first absorption peak (nm)"); plt.ylim(400, 700); plt.legend(fontsize=8)
plt.tight_layout(); plt.show()
''')

md(r"""
**Conclusion.** The effective-mass model gives the right trend, and it explains why one material can cover the visible spectrum. It is not accurate enough to design a dot, however: hard walls predict 4.6 nm where the sizing curve gives 2.7 nm. A finite barrier lets the wave functions leak out, which lowers the confinement energy
and moves the prediction in the right direction (3.4 nm for a 1 eV barrier). The remaining error comes mainly from the parabolic-band assumption, which overestimates the kinetic energy of such small dots. In practice one uses the empirical curve, or an atomistic calculation, and keeps the effective-mass model for scaling arguments. Emission is also slightly
red-shifted from the absorption peak used here.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why must $u(0)=0$ also for $\ell=0$?
2. Explain why $1d$ lies below $2s$ in the infinite spherical well.
3. Estimate the minimum depth of a well of radius 2 fm that binds a neutron–proton pair (reduced mass $m_N/2$), and compare with the deuteron.

### B. Guided mathematical exercises
4. Derive the matching condition in the form $kj_\ell'/j_\ell=\kappa k_\ell'/k_\ell$, and show its equivalence to the 1D finite-well condition for $\ell=0$.
5. Derive the threshold condition $j_{\ell-1}(k_ca)=0$.
6. Show that $E_b\propto(V_0-V_c)^2$ for $\ell=0$ by expanding the matching condition near threshold.

### C. Programming exercises
7. Implement the $\ell=1$ correction for an arbitrary potential with a $\ell(\ell+1)/r^2$ term and test it on the 3D harmonic oscillator.
8. Write a shooting solver for the finite well that integrates inward from $R$ and outward from 0 and matches at $r=a$.

### D. Numerical investigation
9. Compute the rms radius $\sqrt{\langle r^2\rangle}$ of the lowest $\ell=0$ and $\ell=1$ bound states as $V_0\to V_c^+$. Which diverges, and how?
10. Investigate how large $R$ must be for the FD energies of near-threshold states to be accurate to $10^{-6}$.

### E. Independent problem
11. **Metal clusters.** Model a sodium cluster as a spherical well of radius $r_sN^{1/3}$ ($r_s=4a_0$). Compute the shell closures as the depth varies, and compare with the experimental magic numbers 8, 20, 40, 58, 92.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1–§5.4 for the 3D harmonic oscillator $V=\tfrac12m\omega^2r^2$ ($E=\hbar\omega(2n_r+\ell+\tfrac32)$). Verify the degeneracy pattern and the convergence orders, including the $\ell=1$ correction.

### Level 2 — Independent investigation: halo states
Quantify the growth of $\langle r^2\rangle$ near threshold for $\ell=0,1,2$, and relate it to the threshold laws found in §5.5.

### Level 3 — Research question: shell structure and magic numbers
*Hypothesis:* "A finite spherical well (or a Woods–Saxon potential) with a spin–orbit term $-\lambda\,\mathbf L\cdot\mathbf S\,\frac1r\frac{dV}{dr}$ reproduces the nuclear magic numbers 2, 8, 20, 28, 50, 82
for a suitable $\lambda$, whereas without spin–orbit coupling it gives 2, 8, 18/20, 34/40, …"

Implement the radial problem with $j=\ell\pm\tfrac12$, scan $\lambda$, and identify the shell gaps (Mayer, 1949; Haxel, Jensen and Suess, 1949).
""")

md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §4.1 (spherical well, spherical Bessel functions).
2. M. G. Mayer, "On closed shells in nuclei. II", *Phys. Rev.* **75**, 1969 (1949).
3. O. Haxel, J. H. D. Jensen and H. E. Suess, "On the 'magic numbers' in nuclear structure", *Phys. Rev.* **75**, 1766 (1949).

### Further reading (optional)
4. W. D. Knight et al., "Electronic shell structure and abundances of sodium clusters", *Phys. Rev. Lett.* **52**, 2141 (1984).
5. F. W. J. Olver et al. (eds.), *NIST Digital Library of Mathematical Functions*, ch. 10 (Bessel functions), https://dlmf.nist.gov/10.
6. K. Riisager, "Nuclear halo states", *Rev. Mod. Phys.* **66**, 1105 (1994).
""")

self_test_cell(B, r'''
checks["real problem: CdSe dot size (hard walls > finite barrier > empirical 2.7 nm)"] = D_dot[None] > D_dot[4.0] > D_dot[1.0] > yu_diameter(530) and abs(D_dot[None] - 4.6) < 0.05 and abs(gap_dot(D_dot[1.0] / 2, 1.0) - E_target) < 1e-8  # added: real-world
checks["SymPy: r j_l(kr) solves the radial equation (l = 0..3)"] = all(r_ == 0 for r_ in sym_res)
checks["SymPy: Bessel recurrence identity"] = all(i == 0 for i in ident)
checks["j_0 zeros = n pi"] = np.allclose(ZEROS[0], np.pi * np.arange(1, 7), atol=1e-13)
checks["FD order 2 for all l"] = all(abs(orders[l][0] - 2) < 0.05 for l in range(4))
checks["Numerov l=1: order 3 raw, order 4 fixed"] = abs(orders[1][1] - 3) < 0.15 and abs(orders[1][2] - 4) < 0.15
checks["Numerov shooting: order 4, error < 1e-7"] = all(v[0] < 1e-7 and abs(v[1] - 4) < 0.3 for v in shoot_err.values())
checks["level ordering 1s 1p 1d 2s 1f 2p 1g 2d"] = order_str[:8] == ["1s", "1p", "1d", "2s", "1f", "2p", "1g", "2d"]
checks["shell closures 2 8 18 20 34 40"] = magic[:6] == [2, 8, 18, 20, 34, 40]
checks["finite well: FD (Richardson) = Bessel matching"] = all(v[1] < 1e-5 for v in fd_check.values())
checks["binding thresholds V_c(l)"] = thr_ok
checks["threshold laws: exponent 2 (s), 1 (l >= 1)"] = abs(expo[0] - 2) < 0.02 and all(abs(expo[l] - 1) < 0.05 for l in range(1, 5))
''')

OUTPUT = B.save("notebooks/03_three_dimensional_qm/3D-02_spherical_potential_well.ipynb")
