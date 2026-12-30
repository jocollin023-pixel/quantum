"""Builder for 3D-04: Stark Effect."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("3D-04", "The Stark Effect in Hydrogen", module=3, week=8)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Hydrogen atom in a static uniform electric field $\\mathbf F=F\\hat z$"),
    ("Analytical methods", "Selection rules, degenerate perturbation theory (linear effect in $n=2$), second-order perturbation theory and the polarizability, Dalgarno–Lewis method, oscillator-strength sums"),
    ("Numerical methods", "Exact diagonalization on a coupled radial-grid × angular-momentum basis, sparse shift-invert, polynomial fits of $E(F)$, sparse linear solves"),
    ("Prerequisites", "3D-03 (hydrogen), QM-05 (perturbation theory), 3D-02 (radial equation)"),
    ("Packages", "`numpy`, `scipy.sparse`, `matplotlib`, `sympy` (`physics.hydrogen`, `functions.special.spherical_harmonics`); optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 300 MB RAM, about 25 s"),
], ["Degenerate PT", "Dalgarno–Lewis", "Sparse exact diagonalization", "Sum rules"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** the selection rules $\Delta\ell=\pm1$, $\Delta m=0$ for the perturbation $Fz$, and see them in the matrix.
2. **Apply** degenerate perturbation theory to the $n=2$ manifold and obtain the linear splitting $\pm3F$ (atomic units; $\pm3ea_0F$ in SI).
3. **Compute** the static polarizability $\alpha=\tfrac92a_0^3$ of the ground state in three ways: sum over states, Dalgarno–Lewis, and exact diagonalization.
4. **Explain** why bound states alone give only about 81 % of $\alpha$: the continuum matters.
5. **Recognize** the limitations of a truncated or finite-box basis: real eigenvalues hide field ionization.
""")

md(r"""
## 2. Physical background

In 1913 Johannes Stark observed that the Balmer lines of hydrogen split in an electric field, by an amount proportional to the field. Explaining this splitting was one of the early
successes of quantum theory (Schrödinger, 1926; Epstein, 1916, in the old quantum theory). A *linear* Stark effect is unusual. Most atoms have non-degenerate ground states with
definite parity and no permanent dipole moment, so their energy shifts only quadratically, $\Delta E=-\tfrac12\alpha F^2$, where $\alpha$ is the **polarizability**.
Hydrogen's excited states are degenerate in $\ell$ (3D-03), and mixing states of opposite parity produces a permanent dipole and a linear shift.

Polarizabilities determine refractive indices, van der Waals forces and light shifts in atomic clocks. The Stark effect is also used to tune and control Rydberg atoms and quantum dots.

**Questions investigated**

1. Which matrix elements of $z$ are non-zero, and why?
2. How large is the linear splitting of $n=2$, and the quadratic shift of $1s$?
3. How much of the polarizability comes from bound states, and how much from the continuum?
""")

md(r"""
## 3. Mathematical formulation

Atomic units. The electron (charge $-1$) in a field $\mathbf F=F\hat z$ has potential energy $+Fz$:

$$
H=-\frac12\nabla^2-\frac1r+F\,r\cos\theta .
$$

Expanding $\psi=\sum_\ell\frac{u_\ell(r)}{r}Y_\ell^0$ ($m=0$ is conserved) gives coupled radial equations

$$
\Big[-\frac12\frac{d^2}{dr^2}+\frac{\ell(\ell+1)}{2r^2}-\frac1r\Big]u_\ell+F\,r\,(c_{\ell-1}u_{\ell-1}+c_\ell u_{\ell+1})=Eu_\ell,\qquad c_\ell=\frac{\ell+1}{\sqrt{(2\ell+1)(2\ell+3)}}.
$$

| Symbol | Meaning | Value in code |
|---|---|---|
| $F$ | field strength (a.u.; 1 a.u. $=5.14\times10^{11}$ V/m) | $10^{-4}$ … $10^{-2}$ |
| $L$ | largest $\ell$ kept | 5 |
| $R$, $N$ | radial box and grid points | $R=30$ (1s), 60 (n = 2); $N$ up to 4000 |
""")

code(STANDARD_IMPORTS + r'''
from sympy.physics.hydrogen import R_nl
from sympy import Ynm

print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Selection rules

$z=r\cos\theta$ is a rank-1 tensor component with $q=0$, and it is odd under parity. Hence $\langle n\ell m|z|n'\ell'm'\rangle\neq0$ only if $m'=m$ and $\ell'=\ell\pm1$. The angular factor is

$$
\langle\ell m|\cos\theta|\ell+1,m\rangle=\sqrt{\frac{(\ell+1)^2-m^2}{(2\ell+1)(2\ell+3)}}.
$$

### 4.2 Linear Stark effect in $n=2$

In $\{2s,2p_0,2p_{+1},2p_{-1}\}$, the only non-zero element is $\langle2s|z|2p_0\rangle=-3$ (bohr). Diagonalizing $F\begin{pmatrix}0&-3\\-3&0\end{pmatrix}$ gives

$$
E=-\tfrac18\pm3F\ \text{ for }\ \tfrac{1}{\sqrt2}(2s\mp2p_0),\qquad E=-\tfrac18\ \text{ for }2p_{\pm1}\ \text{(to first order)}.
$$

The exact theory in parabolic coordinates gives the second-order terms, $-\frac{n^4}{16}[17n^2-3(n_1-n_2)^2-9m^2+19]F^2$. That is $-84F^2$ for the $m=0$ states of $n=2$ and $-\frac94F^2$ for $1s$ (Bethe and Salpeter, 1957).

### 4.3 Quadratic Stark effect and polarizability

For the non-degenerate ground state, $E^{(2)}=-\sum_{k}\frac{|\langle k|z|1s\rangle|^2}{E_k-E_{1s}}F^2\equiv-\tfrac12\alpha F^2$. The sum runs over **all** $p$ states, bound *and* continuum.
Written with oscillator strengths $f_k=2(E_k-E_{1s})|\langle k|z|1s\rangle|^2$, it reads $\alpha=\sum_kf_k/(E_k-E_{1s})^2$. For bound $np$ states,
$f_{1s\to np}=\frac{2^8n^5(n-1)^{2n-4}}{3(n+1)^{2n+4}}$ (Bethe and Salpeter, 1957), and the Thomas–Reiche–Kuhn sum rule states $\sum_kf_k=1$.

**Dalgarno–Lewis.** Instead of summing, solve the inhomogeneous equation $(H_0-E_0)\psi_1=-z\psi_0$, so that $E^{(2)}=\langle\psi_0|z|\psi_1\rangle F^2$. For $1s$ the solution is closed-form,
$\psi_1=-(r+\tfrac{r^2}{2})\cos\theta\,\psi_0$, which gives $\alpha=\tfrac92$ exactly (Dalgarno and Lewis, 1955).
""")

code(r'''
r_s, th, ph = smp.symbols("r theta phi", positive=True)
psi0 = R_nl(1, 0, r_s, 1) * Ynm(0, 0, th, ph).expand(func=True)
psi1 = -(r_s + r_s**2 / 2) * smp.cos(th) * psi0
lap = lambda f: (smp.diff(r_s**2 * smp.diff(f, r_s), r_s) / r_s**2
                 + smp.diff(smp.sin(th) * smp.diff(f, th), th) / (r_s**2 * smp.sin(th)))
DL_res = smp.simplify(-lap(psi1) / 2 - psi1 / r_s + psi1 / 2 + r_s * smp.cos(th) * psi0)
E2 = smp.integrate(smp.integrate(smp.integrate(psi0 * r_s * smp.cos(th) * psi1 * r_s**2 * smp.sin(th), (r_s, 0, smp.oo)), (th, 0, smp.pi)), (ph, 0, 2 * smp.pi))
alpha_exact = smp.simplify(-2 * E2)
print("Dalgarno-Lewis residual:", DL_res, "| alpha =", alpha_exact)

z_2s2p = smp.integrate(smp.integrate(smp.integrate(
    R_nl(2, 0, r_s, 1) * Ynm(0, 0, th, ph).expand(func=True) * r_s * smp.cos(th) * R_nl(2, 1, r_s, 1) * Ynm(1, 0, th, ph).expand(func=True)
    * r_s**2 * smp.sin(th), (r_s, 0, smp.oo)), (th, 0, smp.pi)), (ph, 0, 2 * smp.pi))
print("<2s|z|2p0> =", smp.simplify(z_2s2p))
M2 = smp.Matrix([[0, z_2s2p], [z_2s2p, 0]])
print("eigenvalues of the n = 2 (m = 0) perturbation matrix (units of F):", list(M2.eigenvals().keys()))
assert DL_res == 0 and alpha_exact == smp.Rational(9, 2) and smp.simplify(z_2s2p + 3) == 0
''')

md(r"""
## 5. Numerical methods

### 5.1 The dipole matrix in the $|n\ell m\rangle$ basis: selection rules

**Algorithm.** For all bound states with $n\leq4$ (30 states), compute the radial integrals $\int u_{n\ell}\,r\,u_{n'\ell'}\,dr$ by quadrature of the exact radial functions, multiply by the angular factor, and inspect the
pattern of non-zero elements. A few angular factors are verified by direct SymPy integration of spherical harmonics.
""")

code(r'''
def ang(l, m, lp):
    if lp == l + 1:
        return np.sqrt(((l + 1)**2 - m * m) / ((2 * l + 1) * (2 * l + 3)))
    if lp == l - 1:
        return np.sqrt((l * l - m * m) / ((2 * l - 1) * (2 * l + 1)))
    return 0.0


ang_dev = 0.0
for l, m in [(0, 0), (1, 0), (1, 1), (2, -1), (3, 2)]:
    val = smp.integrate(smp.integrate(smp.conjugate(Ynm(l + 1, m, th, ph).expand(func=True)) * smp.cos(th) * Ynm(l, m, th, ph).expand(func=True)
                                      * smp.sin(th), (th, 0, smp.pi)), (ph, 0, 2 * smp.pi))
    ang_dev = max(ang_dev, abs(complex(smp.N(val)) - ang(l, m, l + 1)))
print(f"angular factors vs SymPy integration: max deviation {ang_dev:.1e}")

rq = np.linspace(0, 120, 120001)
u_num = {}
for n in range(1, 5):
    for l in range(n):
        f = smp.lambdify(r_s, r_s * R_nl(n, l, r_s, 1), "numpy")
        u_num[(n, l)] = f(rq)
states = [(n, l, m) for n in range(1, 5) for l in range(n) for m in range(-l, l + 1)]
Zmat = np.zeros((len(states), len(states)))
for i, (n, l, m) in enumerate(states):
    for j, (n2, l2, m2) in enumerate(states):
        if m2 == m and abs(l2 - l) == 1:
            Zmat[i, j] = np.trapezoid(u_num[(n, l)] * rq * u_num[(n2, l2)], rq) * ang(l, m, l2)
viol = max(abs(Zmat[i, j]) for i, (n, l, m) in enumerate(states) for j, (n2, l2, m2) in enumerate(states)
           if not (m2 == m and abs(l2 - l) == 1))
i2s, i2p = states.index((2, 0, 0)), states.index((2, 1, 0))
print(f"30 x 30 dipole matrix: {np.count_nonzero(np.abs(Zmat) > 1e-12)} non-zero elements; largest element violating the rules: {viol:.1e}")
print(f"<2s|z|2p0> numerical = {Zmat[i2s, i2p]:.10f};  symmetric: {np.allclose(Zmat, Zmat.T)}")
assert ang_dev < 1e-12 and viol == 0 and abs(Zmat[i2s, i2p] + 3) < 1e-8
''')

md(r"""
### 5.2 Polarizability from a sum over bound states

**Algorithm.** Sum $\alpha_\text{bound}=\sum_{n\geq2}f_{1s\to np}/(E_n-E_1)^2$ with the closed-form oscillator strengths, checked against quadrature for $n=2,3,4$. Also evaluate the TRK partial sum $\sum f$.
""")

code(r'''
def f_np(n):
    n = np.asarray(n, dtype=float)                 # evaluated in logarithms to avoid overflow at large n
    return np.exp(8 * np.log(2) + 5 * np.log(n) + (2 * n - 4) * np.log(n - 1) - np.log(3) - (2 * n + 4) * np.log(n + 1))


f_check = max(abs(f_np(n) - 2 * (0.5 - 0.5 / n**2) * np.trapezoid(u_num[(1, 0)] * rq * u_num[(n, 1)], rq)**2 / 3) for n in (2, 3, 4))
ns = np.arange(2, 20001)
fn = f_np(ns.astype(float))
dE = 0.5 - 0.5 / ns**2
alpha_bound = np.sum(fn / dE**2)
trk_bound = np.sum(fn)
print(f"oscillator strengths: formula vs quadrature (n = 2,3,4): max deviation {f_check:.1e};  f(1s->2p) = {f_np(2):.5f}")
print(f"bound-state sums: sum f = {trk_bound:.5f} (continuum: {1 - trk_bound:.5f});  alpha_bound = {alpha_bound:.5f} = {alpha_bound / 4.5 * 100:.1f}% of 9/2")
assert f_check < 1e-8 and abs(alpha_bound / 4.5 - 0.81) < 0.01 and abs(trk_bound - 0.565) < 0.002
''')

md(r"""
Bound states provide only 56.5 % of the oscillator strength and 81 % of the polarizability. **The continuum is essential.** A calculation that truncates to bound states cannot converge to
the right answer, however many bound states it includes. Complete discrete bases, such as box-discretized grids, Sturmians or Gaussians, represent the continuum by pseudo-states.

### 5.3 Dalgarno–Lewis on a radial grid

**Algorithm.** On a uniform radial FD grid, compute $u_0$ ($\ell=0$) and solve the sparse linear system $(H_{\ell=1}-E_0)u_1=-c_0\,r\,u_0$, which is non-singular because $E_0$ is not an $\ell=1$ eigenvalue. Then
$\alpha=-2c_0\sum_iu_{0,i}r_iu_{1,i}h$. Richardson extrapolation removes the $O(h^2)$ error.
""")

code(r'''
def cl(l):
    return (l + 1) / np.sqrt((2 * l + 1) * (2 * l + 3))


def radial_ops(N, R):
    h = R / (N + 1)
    r = h * np.arange(1, N + 1)
    D2 = sp.diags([np.ones(N - 1), -2 * np.ones(N), np.ones(N - 1)], [-1, 0, 1]) / h**2
    return r, h, D2


def dalgarno_lewis(N, R=30.0):
    r, h, D2 = radial_ops(N, R)
    H0 = (-0.5 * D2 + sp.diags(-1 / r)).tocsc()
    E0, u0 = spla.eigsh(H0, k=1, sigma=-0.6)
    u0 = u0[:, 0] / np.sqrt(h * np.sum(u0[:, 0]**2))
    H1 = (-0.5 * D2 + sp.diags(1 / r**2 - 1 / r)).tocsc()
    u1 = spla.spsolve(H1 - E0[0] * sp.identity(N, format="csc"), -cl(0) * r * u0)
    return -2 * cl(0) * h * np.sum(u0 * r * u1), h


dl = [dalgarno_lewis(N) for N in (1000, 2000, 4000)]
for a_, h_ in dl:
    print(f"h = {h_:.4f}: alpha_DL = {a_:.8f}  (error {a_ - 4.5:.2e})")
alpha_DL_rich = (4 * dl[2][0] - dl[1][0]) / 3
print(f"Richardson: {alpha_DL_rich:.10f} (error {alpha_DL_rich - 4.5:.1e})")
assert abs(alpha_DL_rich - 4.5) < 1e-5
''')

md(r"""
### 5.4 Exact diagonalization: $E(F)$ for the ground state

**Algorithm.** Assemble the block matrix of the coupled radial equations ($\ell=0,\dots,L$; blocks of size $N$; the coupling $F\,r\,c_\ell$ is diagonal in $r$). Find the eigenvalue nearest $-0.6$ by sparse
shift-invert, for several small fields. Fit $E(F)-E(0)=-\tfrac12\alpha F^2-\tfrac{\gamma}{24}F^4+O(F^6)$ by linear least squares.
""")

code(r'''
def H_stark(N, R, L, F):
    r, h, D2 = radial_ops(N, R)
    blocks = [[None] * (L + 1) for _ in range(L + 1)]
    for l in range(L + 1):
        blocks[l][l] = -0.5 * D2 + sp.diags(l * (l + 1) / (2 * r**2) - 1 / r)
        if l < L:
            C = sp.diags(F * r * cl(l))
            blocks[l][l + 1] = C
            blocks[l + 1][l] = C
    return sp.bmat(blocks, format="csc")


def levels_near(N, R, L, F, sigma, k=1):
    return np.sort(spla.eigsh(H_stark(N, R, L, F), k=k, sigma=sigma, which="LM", return_eigenvectors=False))


Fs = np.array([0.002, 0.004, 0.006, 0.008, 0.010])
fits = {}
t0 = time.perf_counter()
for N in (1000, 2000, 4000):
    E0 = levels_near(N, 30.0, 0, 0.0, -0.6)[0]
    Es = np.array([levels_near(N, 30.0, 5, F, -0.6)[0] for F in Fs])
    c = np.linalg.lstsq(np.vstack([Fs**2, Fs**4, Fs**6]).T, Es - E0, rcond=None)[0]
    fits[N] = (-2 * c[0], c[1])
    print(f"N = {N}: E0 + 0.5 = {E0 + 0.5:.2e}, alpha = {-2 * c[0]:.8f}, F^4 coefficient = {c[1]:.4f}")
alpha_ED = (4 * fits[4000][0] - fits[2000][0]) / 3
c4_ED = (4 * fits[4000][1] - fits[2000][1]) / 3
print(f"Richardson: alpha = {alpha_ED:.8f}; F^4 coefficient = {c4_ED:.4f} (Rayleigh-Schroedinger series: -3555/64 = {-3555 / 64:.4f})")
print(f"time {time.perf_counter() - t0:.1f} s")
L_dep = [levels_near(2000, 30.0, L, 0.01, -0.6)[0] for L in (1, 2, 3, 5)]
print("ground-state energy at F = 0.01 vs L_max = 1, 2, 3, 5:", ", ".join(f"{e:.12f}" for e in L_dep))
assert abs(alpha_ED - 4.5) < 1e-4 and abs(c4_ED + 3555 / 64) < 0.1
''')

md(r"""
Exact diagonalization reproduces $\alpha=4.5$ and also the fourth-order coefficient $-3555/64$ of the perturbation series. The $\ell$-expansion converges very quickly at small fields. $L=1$ already
captures $\alpha$ exactly (only $p$ waves are reached at first order), and higher $\ell$ matter only at order $F^4$.

### 5.5 Linear Stark effect in $n=2$
""")

code(r'''
N2, R2 = 3000, 60.0
E2_0 = levels_near(N2, R2, 0, 0.0, -0.13)[0]          # FD 2s energy (2p is degenerate to O(h^2))
F2 = np.array([1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4])
branches = np.array([levels_near(N2, R2, 5, F, -0.13, k=2) for F in F2])
coef = []
for b in range(2):
    c = np.polyfit(F2, branches[:, b] - E2_0, 3)
    coef.append((c[2], c[1]))
    print(f"branch {b}: linear coefficient {c[2]:+.5f} (theory {(-3, 3)[b]:+d}), quadratic {c[1]:.2f} (theory -84)")
lin_ok = abs(coef[0][0] + 3) < 1e-2 and abs(coef[1][0] - 3) < 1e-2
quad_ok = all(abs(c[1] + 84) < 3 for c in coef)
assert lin_ok and quad_ok
''')

md(r"""
The $n=2$ levels split linearly by $\pm3F$, and both branches have the second-order coefficient $-84$ predicted by the parabolic-coordinate theory. The mixed states $\frac1{\sqrt2}(2s\mp2p_0)$ have
permanent dipole moments $\pm3$ bohr, oriented along and against the field.

## 6. Comparison of numerical methods for $\alpha_{1s}$

| Method | Result | Remarks |
|---|---|---|
| Dalgarno–Lewis (analytic, SymPy) | $9/2$ exactly | requires solving an inhomogeneous equation in closed form |
| Sum over bound states | $3.66$ | misses the continuum (19 %) |
| Dalgarno–Lewis on a grid | $4.5\pm10^{-6}$ | one sparse linear solve; implicitly includes the continuum |
| Exact diagonalization, fit of $E(F)$ | $4.5\pm10^{-5}$ | also gives higher orders ($F^4$) and works beyond perturbation theory |
""")

code(r'''
print(f"{'method':<36} {'alpha':>12}")
for name, val in [("Dalgarno-Lewis (SymPy)", float(alpha_exact)), ("bound-state sum", alpha_bound),
                  ("Dalgarno-Lewis grid + Richardson", alpha_DL_rich), ("exact diagonalization + Richardson", alpha_ED)]:
    print(f"{name:<36} {val:>12.7f}")
''')

md(r"""
## 7. Visualization

### 7.1 Selection rules and Stark maps
""")

code(r'''
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
im = axs[0].imshow(np.abs(Zmat), cmap="magma_r", norm=plt.matplotlib.colors.LogNorm(vmin=1e-2, vmax=np.abs(Zmat).max()))
lab = [f"{n}{'spdf'[l]}{m:+d}" if l else f"{n}s" for n, l, m in states]
axs[0].set_xticks(range(len(states))); axs[0].set_xticklabels(lab, rotation=90, fontsize=5)
axs[0].set_yticks(range(len(states))); axs[0].set_yticklabels(lab, fontsize=5)
axs[0].set_title(r"$|\langle n\ell m|z|n'\ell'm'\rangle|$: only $\Delta\ell=\pm1$, $\Delta m=0$")
plt.colorbar(im, ax=axs[0], fraction=0.046)

Fg = np.linspace(0, 6e-4, 13)
br = np.array([levels_near(N2, R2, 5, F, -0.13, k=2) for F in Fg])
axs[1].plot(Fg * 1e4, br[:, 0], "o", ms=4, label="exact diag. (m = 0)")
axs[1].plot(Fg * 1e4, br[:, 1], "o", ms=4, color="C0")
for s_ in (-1, 1):
    axs[1].plot(Fg * 1e4, E2_0 + s_ * 3 * Fg - 84 * Fg**2, "k--", lw=1)
axs[1].axhline(E2_0, color="gray", lw=0.8, ls=":", label=r"$2p_{\pm1}$ (first order)")
axs[1].set_xlabel(r"$F$ ($10^{-4}$ a.u.)"); axs[1].set_ylabel("E (Ha)"); axs[1].legend(fontsize=8)
axs[1].set_title(r"Linear Stark effect of $n=2$: $\pm3F-84F^2$ (dashed)")

Fq = np.linspace(0, 0.016, 17)          # F < 1/(2R): see Section 8
E1 = np.array([levels_near(2000, 30.0, 5, F, -0.6)[0] for F in Fq])
axs[2].plot(Fq, E1 - E1[0] - 0.5, "o", ms=4, label="exact diag. (FD offset at F = 0 removed)")
axs[2].plot(Fq, -0.5 - 2.25 * Fq**2, "k--", lw=1, label=r"$-\frac{1}{2}-\frac{9}{4}F^2$")
axs[2].plot(Fq, -0.5 - 2.25 * Fq**2 - 3555 / 64 * Fq**4, "r:", lw=1.5, label=r"$\ldots-\frac{3555}{64}F^4$")
axs[2].set_xlabel("F (a.u.)"); axs[2].set_ylabel("E (Ha)"); axs[2].legend(fontsize=8)
axs[2].set_title("Quadratic Stark effect of 1s")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 The induced dipole: perturbed density
""")

code(r'''
rr = np.linspace(1e-3, 8, 300)
tt = np.linspace(0, np.pi, 200)
RR, TT = np.meshgrid(rr, tt)
p0 = np.exp(-RR) / np.sqrt(np.pi)
p1 = -(RR + RR**2 / 2) * np.cos(TT) * p0
Fp = 0.05
dens_change = 2 * Fp * p0 * p1                       # first-order change of |psi|^2
X, Zc = RR * np.sin(TT), RR * np.cos(TT)
fig, ax = plt.subplots(figsize=(6, 5))
v = np.abs(dens_change).max()
for sgn in (1, -1):
    pc = ax.pcolormesh(sgn * X, Zc, dens_change, cmap="RdBu_r", vmin=-v, vmax=v, shading="gouraud")
ax.set_aspect("equal"); ax.set_xlabel("x (bohr)"); ax.set_ylabel("z (bohr)")
ax.set_title(r"First-order density change $2F\psi_0\psi_1$ (field along $+z$)")
plt.colorbar(pc, ax=ax)
plt.show()
''')

md(r"""
The electron density moves to $-z$, against the field direction, because the electron is negatively charged. The induced dipole $\mathbf d=-\langle\mathbf r\rangle=\alpha\mathbf F$ points along $\mathbf F$.

### 7.3 Interactive exploration (optional)
""")

code(r'''
def explore(F=0.01, L=3):
    E = levels_near(1500, 30.0, L, F, -0.6)[0]
    print(f"F = {F:.4f} a.u. ({F * 5.142e11:.2e} V/m), L = {L}: E = {E:.10f} Ha;  -1/2 - 9F^2/4 = {-0.5 - 2.25 * F * F:.10f}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, F=widgets.FloatSlider(value=0.01, min=0, max=0.05, step=0.001, readout_format=".3f"),
                     L=widgets.IntSlider(value=3, min=1, max=8))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: Stark maps of hydrogen manifolds

Diagonalize $H_0+Fz$ in the basis of all bound states with $n\le n_\text{max}$ at fixed $m$ (atomic units). Parameters: $n_\text{max}$, $m$, the largest field (in units of the classical ionization field $1/16n_\text{max}^4$) and the state whose composition is shown.

**Experiments:** (1) Check that the levels of the top manifold are straight lines with spacing $3nF$. (2) Raise $m$: how many lines remain, and why? (3) At which field do neighbouring manifolds cross? Compare with $F\approx1/3n^5$. This basis contains no continuum states, so it cannot describe ionization, and the quadratic shifts are incomplete.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_stark(n_max=5, m=0, f_scaled=0.8, state=0):
    from scipy.special import eval_genlaguerre, gammaln
    m = min(m, n_max - 1)
    basis = [(n, l) for n in range(m + 1, n_max + 1) for l in range(m, n)]
    r = np.linspace(1e-6, 6 * n_max**2 + 30, 8000); dr = r[1] - r[0]
    def u_nl(n, l):
        rho = 2 * r / n
        return r * np.sqrt((2 / n) ** 3 * np.exp(gammaln(n - l) - gammaln(n + l + 1)) / (2 * n)) * np.exp(-rho / 2) * rho**l * eval_genlaguerre(n - l - 1, 2 * l + 1, rho)
    u = np.array([u_nl(*b) for b in basis]); rad = (u * r) @ u.T * dr
    z = np.zeros_like(rad)
    for i, (_, l1) in enumerate(basis):
        for j, (_, l2) in enumerate(basis):
            if l1 == l2 + 1:
                z[i, j] = z[j, i] = rad[i, j] * np.sqrt((l1**2 - m**2) / (4 * l1**2 - 1))
    e0 = np.array([-0.5 / n**2 for n, _ in basis])
    fields = np.linspace(0, f_scaled / (16 * n_max**4), 60)
    ev = np.array([np.linalg.eigvalsh(np.diag(e0) + f * z) for f in fields])
    w, c = np.linalg.eigh(np.diag(e0) + fields[-1] * z)
    top = np.arange(len(basis) - (n_max - m), len(basis)); pick = top[min(state, len(top) - 1)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(fields * 1e6, ev, color="C0", lw=0.8); ax[0].plot(fields * 1e6, ev[:, pick], color="C3", lw=2)
    span = max(0.5 / (n_max - 1) ** 2 - 0.5 / n_max**2, 1e-3) if n_max > 1 else 0.1
    ax[0].set(xlabel="field ($10^{-6}$ a.u.)", ylabel="$E$ (Ha)", title=f"Stark map, $m={m}$", ylim=(-0.5 / n_max**2 - 1.6 * span, -0.5 / n_max**2 + span))
    ax[1].bar(range(len(basis)), c[:, pick] ** 2); ax[1].set_xticks(range(len(basis)), [f"{n},{l}" for n, l in basis], rotation=90, fontsize=6)
    ax[1].set(xlabel="$n,\\ell$", ylabel="weight", title="composition of the red state at the largest field")
    plt.tight_layout(); plt.show()
    dip = np.sum(c[:, pick] * (z @ c[:, pick]))
    print(f"mean dipole <z> of the red state = {dip:.3f} a0 (largest linear-Stark value 1.5 n(n-1) = {1.5 * n_max * (n_max - 1):.1f})")

try:
    import ipywidgets as widgets
    widgets.interact(lab_stark, n_max=widgets.IntSlider(value=5, min=2, max=8, step=1, continuous_update=False),
                     m=widgets.IntSlider(value=0, min=0, max=3, step=1, continuous_update=False),
                     f_scaled=widgets.FloatSlider(value=0.8, min=0.1, max=3.0, step=0.1, continuous_update=False),
                     state=widgets.IntSlider(value=0, min=0, max=7, step=1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_stark()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Linear versus quadratic.** A linear shift requires a permanent dipole moment, which requires a degeneracy between states of opposite parity. Hydrogen's $\ell$-degeneracy provides it. In alkali
atoms, quantum defects lift the $s$–$p$ degeneracy, and the Stark effect of low-lying states becomes quadratic, though large in Rydberg states.

**The continuum matters.** 19 % of the ground-state polarizability comes from virtual transitions to unbound states. Any spectral method must represent the continuum. Grids in a box do this through
discretized continuum states.

**What the matrix cannot show.** In a field, the potential $-1/r+Fz$ is unbounded below as $z\to-\infty$. No true bound states exist, and every level is a resonance that decays by tunnelling (field
ionization), at a rate $\Gamma\approx\frac4Fe^{-2/3F}$ for $1s$ (Oppenheimer, 1928). A finite box or a truncated basis turns these resonances into real eigenvalues. At small $F$ the error is exponentially
small. The box also creates artefacts: on the "downhill" side the potential at $z=-R$ is $-FR$, so for $F>1/(2R)$ (here $F>0.017$ with $R=30$) box states localized near $z=-R$ fall *below* the atomic
level, and an eigensolver targeting $Epprox-0.5$ finds them instead. At large $F$ the atomic eigenvalue also starts to depend on the box size, which is the Level 3 challenge.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: detecting and protecting a Rydberg atom

**Problem.** Rydberg atoms are used in quantum computers and as field sensors. An experiment uses hydrogen-like states with $n=30$. (a) Which field must the detector apply to ionize them? (b) How well must stray electric fields be controlled if the most sensitive state may shift by at most 1 MHz?

**Method.** (a) Classically the electron escapes over the saddle point of $-1/r+Fz$, which lies at the energy $-2\sqrt F$. Setting this equal to $-1/2n^2$ gives $F_c=1/16n^4$ (the Stark shift itself is neglected).
(b) Diagonalize $z$ in the 30-dimensional $n=30$, $m=0$ manifold. The radial integrals are known: $\langle n\ell|r|n,\ell-1\rangle=-\tfrac32n\sqrt{n^2-\ell^2}$. The eigenvalues must be $\tfrac32nk$ with $k=n-1,n-3,\dots$, which tests the matrix.
""")

code(r'''
from scipy import constants as SI

F_au = SI.physical_constants["atomic unit of electric field"][0] / 100     # V/cm
MHz_per_Vcm = SI.e * SI.physical_constants["Bohr radius"][0] * 100 / SI.h * 1e-6   # shift of a dipole e a0 in 1 V/cm

def z_manifold(n):
    """Eigenvalues of z (a0) in the hydrogen manifold n, m = 0."""
    l = np.arange(1, n)
    off = -1.5 * n * np.sqrt(n**2 - l**2) * l / np.sqrt(4 * l**2 - 1)
    return np.linalg.eigvalsh(np.diag(off, 1) + np.diag(off, -1))

z30 = z_manifold(30)
err_z30 = np.abs(z30 - 1.5 * 30 * np.arange(-29, 30, 2)).max()
print(f"n = 30: largest dipole {z30[-1]:.1f} e a0, deviation from (3/2) n k: {err_z30:.1e}")
print("  n    ionization field (V/cm)   shift of the outer state (MHz per V/cm)   stray field for 1 MHz (mV/cm)")
ryd = {}
for n_ryd in (20, 30, 50, 70):
    slope_ryd = z_manifold(n_ryd)[-1] * MHz_per_Vcm
    ryd[n_ryd] = (F_au / (16 * n_ryd**4), slope_ryd)
    print(f"{n_ryd:4d}   {ryd[n_ryd][0]:22.1f}   {slope_ryd:38.0f}   {1e3 / slope_ryd:29.3f}")
''')

md(r"""
**Conclusion.** About 400 V/cm ionizes an $n=30$ atom, a field that is easy to apply between plates a centimetre apart; a ground-state atom would need about $3\times10^8$ V/cm by the same criterion. This selectivity is the basis of *selective field ionization*, the standard Rydberg detector. The price is sensitivity: the outermost $n=30$ state shifts by 1.7 GHz per V/cm, so a
1 MHz tolerance requires stray fields below 0.6 mV/cm. The scalings $F_c\propto n^{-4}$ and $\Delta E\propto n^2$ make both trends stronger at high $n$. Experiments therefore use compensation electrodes and, with alkali atoms, low-$\ell$ states whose quantum defects remove the linear shift. The classical criterion ignores tunnelling and the Stark shift: red-shifted states of
hydrogen in fact ionize near $1/9n^4$, and blue-shifted ones at higher fields still.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does the ground state of hydrogen have no linear Stark effect?
2. Express the $n=2$ splitting for $F=10^7$ V/m in meV and in GHz.
3. Why is $L=1$ sufficient for the polarizability but not for the $F^4$ coefficient?

### B. Guided mathematical exercises
4. Compute $\langle2s|z|2p_0\rangle=-3$ by hand.
5. Verify the Dalgarno–Lewis solution $\psi_1=-(r+r^2/2)\cos\theta\,\psi_0$ and derive $\alpha=9/2$.
6. Use the Unsöld approximation (replace all energy denominators by an average $\bar\Delta$) to estimate $\alpha$. What value of $\bar\Delta$ reproduces the exact result?

### C. Programming exercises
7. Extend the $n=2$ analysis to $n=3$. Find the linear splittings $0,\pm\frac{9}{2}F,\pm9F$ and their $m$ assignments ($m=0$ only in this code).
8. Implement the coupled equations on the logarithmic grid of 3D-03, and compare the accuracy for $\alpha$.

### D. Numerical investigation
9. Compute the polarizabilities of the $2s$ and $2p_{\pm1}$ states from exact diagonalization, and compare with the parabolic formula.
10. Study how the ground-state energy at $F=0.08$ depends on the box radius $R$. Explain the result.

### E. Independent problem
11. **Polarizability of He$^+$.** Repeat the calculations for $Z=2$ and verify the scaling $\alpha\propto Z^{-4}$.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.3–§5.5 with $R$ and $N$ chosen so that $\alpha$ is accurate to $10^{-7}$. Document the convergence in $h$, $R$ and $L$.

### Level 2 — Independent investigation: the perturbation series
Fit $E(F)$ to higher orders and estimate the $F^6$ coefficient. Compare with the known Rayleigh–Schrödinger coefficient $-2512779/512$, and discuss why the series is only asymptotic (zero radius of
convergence), as follows from the instability of the atom in any field.

### Level 3 — Research question: field ionization
*Hypothesis:* "For $F\gtrsim0.05$ a.u., the box-diagonalized ground-state energy depends on the box size $R$ in a way that signals a resonance. Adding a complex absorbing potential (as in TD-04) gives complex
eigenvalues $E-i\Gamma/2$ whose widths agree with the Oppenheimer–Landau estimate $\Gamma\approx\frac4Fe^{-2/3F}$ up to a slowly varying prefactor."

Implement a complex absorbing potential in the coupled-channel matrix, compute $\Gamma(F)$, and compare with the asymptotic formula and with literature values (e.g. Damburg and Kolosov, 1979).
""")

md(r"""
## 11. References

### Foundational
1. J. Stark, "Beobachtungen über den Effekt des elektrischen Feldes auf Spektrallinien", *Ann. Phys.* **348**, 965 (1914).
2. E. Schrödinger, "Quantisierung als Eigenwertproblem (Dritte Mitteilung)", *Ann. Phys.* **80**, 437 (1926).
3. H. A. Bethe and E. E. Salpeter, *Quantum Mechanics of One- and Two-Electron Atoms*, Springer (1957), §§51–54, 59–63.
4. A. Dalgarno and J. T. Lewis, "The exact calculation of long-range forces between atoms by perturbation theory", *Proc. R. Soc. Lond. A* **233**, 70 (1955).
5. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), problems on the Stark effect (ch. 7).

### Further reading (optional)
6. J. R. Oppenheimer, "Three notes on the quantum theory of aperiodic effects", *Phys. Rev.* **31**, 66 (1928).
7. R. J. Damburg and V. V. Kolosov, "A hydrogen atom in a uniform electric field. III", *J. Phys. B* **12**, 2637 (1979).
""")

self_test_cell(B, r'''
checks["real problem: Rydberg n = 30 dipoles equal (3/2) n k, ionization field near 400 V/cm"] = err_z30 < 1e-9 and abs(ryd[30][0] - 397) < 1 and abs(ryd[30][1] / 1670 - 1) < 0.01  # added: real-world
checks["SymPy: Dalgarno-Lewis solution, alpha = 9/2"] = DL_res == 0 and alpha_exact == smp.Rational(9, 2)
checks["SymPy: <2s|z|2p0> = -3, splitting +-3F"] = smp.simplify(z_2s2p + 3) == 0
checks["angular factors"] = ang_dev < 1e-12
checks["selection rules: no forbidden elements"] = viol == 0
checks["oscillator strengths (formula = quadrature)"] = f_check < 1e-8
checks["bound states give 81% of alpha, 56.5% of TRK"] = abs(alpha_bound / 4.5 - 0.81) < 0.01 and abs(trk_bound - 0.565) < 0.002
checks["Dalgarno-Lewis on grid: alpha = 4.5"] = abs(alpha_DL_rich - 4.5) < 1e-5
checks["exact diagonalization: alpha = 4.5"] = abs(alpha_ED - 4.5) < 1e-4
checks["F^4 coefficient = -3555/64"] = abs(c4_ED + 3555 / 64) < 0.1
checks["n = 2: linear splitting +-3F"] = lin_ok
checks["n = 2: second-order coefficient -84"] = quad_ok
''')

OUTPUT = B.save("notebooks/03_three_dimensional_qm/3D-04_stark_effect.ipynb")
