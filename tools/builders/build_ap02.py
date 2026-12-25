"""Builder for AP-02: Perturbation Theory."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("AP-02", "Time-Independent Perturbation Theory in Matrix Form", module=5, week=10)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Anharmonic oscillator, coupled 2D oscillators (degenerate levels), two-level system"),
    ("Analytical methods", "Rayleigh–Schrödinger expansion, degenerate PT and effective Hamiltonians, symbolic ladder-operator sums, radius of convergence"),
    ("Numerical methods", "Matrix-form PT to arbitrary order (recursion), exact diagonalization, log-log error-scaling fits"),
    ("Prerequisites", "QM-04 (harmonic oscillator), QM-08 (matrix methods), AP-01 (variational method)"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 10 s"),
], ["Matrix perturbation theory", "Exact diagonalization", "Series analysis"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** Rayleigh–Schrödinger perturbation theory (RSPT) to second order, and write it as matrix operations on $H_0$ and $V$.
2. **Treat** degenerate levels by diagonalizing $V$ in the degenerate subspace, and build the second-order effective Hamiltonian.
3. **Verify** against exact diagonalization that first- and second-order energies have errors $O(\lambda^2)$ and $O(\lambda^3)$.
4. **Apply** the validity criterion $|\lambda V_{mn}|\ll|E_m-E_n|$. Relate it to the radius of convergence, and recognize asymptotic (divergent) series.
""")

md(r"""
## 2. Physical background

Most quantum systems of interest are not exactly solvable, but many are *close* to one that is. Examples: an anharmonic molecular vibration, an atom in a weak field (Stark and Zeeman, 3D-04 and 3D-05),
fine structure, or a crystal with a weak periodic potential. Perturbation theory organizes the corrections as a power series in the strength $\lambda$ of the deviation. It is also the language of many-body physics:
Feynman diagrams, Møller–Plesset energies and van der Waals coefficients are all perturbative.

Two questions decide whether perturbation theory can be trusted. **Is the perturbation small compared with the level spacings it connects?** And **does the series converge at all?** For the
anharmonic oscillator the answer to the second is no, at any $\lambda\neq0$ (Bender and Wu, 1969). Yet its first terms are excellent.

**Questions investigated**

1. How do errors of first- and second-order energies scale with $\lambda$?
2. What goes wrong at degeneracies, and how is it repaired?
3. When does the full series converge, and what does a divergent series still tell us?
""")

md(r"""
## 3. Mathematical formulation

$$
H(\lambda)=H_0+\lambda V,\qquad H_0|n\rangle=E_n^{(0)}|n\rangle,\qquad E_n(\lambda)=\sum_{k\geq0}\lambda^kE_n^{(k)}.
$$

| System | $H_0$ | $V$ |
|---|---|---|
| anharmonic oscillator | $\frac12p^2+\frac12x^2$ | $x^4$ (non-degenerate); $x$ (exactly solvable check) |
| coupled 2D oscillator | $\frac12(p_x^2+p_y^2+x^2+y^2)$ | $xy$ (degenerate levels $N=n_x+n_y$) |
| two-level system | $\mathrm{diag}(0,\Delta)$ | $v\sigma_x$ |

Units: $\hbar=m=\omega=1$. Throughout, the reduced resolvent is $R_n=\sum_{m\neq n}\frac{|m\rangle\langle m|}{E_n^{(0)}-E_m^{(0)}}$.
""")

code(STANDARD_IMPORTS + r'''
from scipy.special import gamma as Gamma

print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Rayleigh–Schrödinger expansion

Insert $|\psi_n\rangle=|n\rangle+\lambda|n^{(1)}\rangle+\dots$ (intermediate normalization $\langle n|\psi_n\rangle=1$) into $(H_0+\lambda V)|\psi_n\rangle=E_n|\psi_n\rangle$, and collect powers of $\lambda$:

$$
E_n^{(1)}=V_{nn},\qquad |n^{(1)}\rangle=R_nV|n\rangle,\qquad E_n^{(2)}=\langle n|VR_nV|n\rangle=\sum_{m\neq n}\frac{|V_{mn}|^2}{E_n^{(0)}-E_m^{(0)}}.
$$

In general, $E_n^{(k)}=\langle n|V|n^{(k-1)}\rangle$ and $|n^{(k)}\rangle=R_n\big[V|n^{(k-1)}\rangle-\sum_{j=1}^kE_n^{(j)}|n^{(k-j)}\rangle\big]$. This **recursion needs only matrix–vector products**, and §5.4 uses it to order 30.
The second-order shift of the ground state is always negative: levels repel.

**Validity.** The expansion of $|n^{(1)}\rangle$ has coefficients $\lambda V_{mn}/(E_n^{(0)}-E_m^{(0)})$. These must be small, $|\lambda V_{mn}|\ll|E_n^{(0)}-E_m^{(0)}|$, for the correction to be a perturbation.

### 4.2 Degenerate levels

If $E_m^{(0)}=E_n^{(0)}$ and $V_{mn}\neq0$, $R_n$ is singular. The cure is to choose the zeroth-order states within the degenerate subspace (projector $P$) so that $PVP$ is diagonal. The first-order
energies are the eigenvalues of $PVP$. To second order, the energies are the eigenvalues of the **effective Hamiltonian**

$$
H_\text{eff}=E^{(0)}P+\lambda PVP+\lambda^2PVR\,VP,\qquad R=\frac{Q}{E^{(0)}-H_0},\ \ Q=1-P.
$$

### 4.3 Exact benchmarks

* **Linear perturbation** $\lambda x$: completing the square gives $E_n=n+\frac12-\frac{\lambda^2}2$. Second-order PT is exact.
* **Coupled oscillators** $\lambda xy$: normal modes $(x\pm y)/\sqrt2$ have frequencies $\omega_\pm=\sqrt{1\pm\lambda}$, so $E_{n_+n_-}=(n_++\frac12)\omega_++(n_-+\frac12)\omega_-$. Expanding,
  $E=N+1+\frac\lambda2(n_+-n_-)-\frac{\lambda^2}8(N+1)+O(\lambda^3)$. The level $N$ is $(N+1)$-fold degenerate and splits linearly.
* **Two-level system**: $E_-=\frac\Delta2-\sqrt{\frac{\Delta^2}4+\lambda^2v^2}$. Its branch points at $\lambda=\pm i\Delta/(2v)$ ("exceptional points") limit the radius of convergence of the series to $|\lambda|<\Delta/(2|v|)$.

### 4.4 Anharmonic oscillator, symbolically

With $x=(a+a^\dagger)/\sqrt2$: $\langle n|x^4|n\rangle=\frac34(2n^2+2n+1)$. The off-diagonal elements connect $n\pm2$ and $n\pm4$. SymPy performs the second-order sum.
""")

code(r'''
n = smp.symbols("n", integer=True, nonnegative=True)
V_n2 = smp.Rational(1, 4) * (4 * n + 6) * smp.sqrt((n + 1) * (n + 2))            # <n+2|x^4|n>
V_n4 = smp.Rational(1, 4) * smp.sqrt((n + 1) * (n + 2) * (n + 3) * (n + 4))       # <n+4|x^4|n>
E1_sym = smp.Rational(3, 4) * (2 * n**2 + 2 * n + 1)
E2_sym = (V_n2**2 / (-2) + V_n4**2 / (-4) + V_n2.subs(n, n - 2)**2 / 2 + V_n4.subs(n, n - 4)**2 / 4)
E2_sym = smp.factor(smp.expand(E2_sym))
print("E^(1)_n =", E1_sym, "   E^(2)_n =", E2_sym)
target = -(34 * n**3 + 51 * n**2 + 59 * n + 21) / smp.Integer(8)
assert smp.simplify(E2_sym - target) == 0

# two-level system: exact eigenvalue expanded in lambda reproduces RSPT
lam, D, v = smp.symbols("lambda Delta v", positive=True)
E_exact2 = D / 2 - smp.sqrt(D**2 / 4 + lam**2 * v**2)
ser = smp.series(E_exact2, lam, 0, 7).removeO()
print("two-level ground state:", smp.expand(ser))
lc = smp.symbols("lambda_c")
print("branch points of E(lambda), zeros of the square root:", smp.solve(D**2 / 4 + lc**2 * v**2, lc))
sym_ok = smp.simplify(E2_sym - target) == 0 and smp.simplify(ser.coeff(lam, 2) + v**2 / D) == 0
''')

md(r"""
The ground-state values are $E_0=\frac12+\frac34\lambda-\frac{21}8\lambda^2+\dots$; the second-order term of the two-level system is $-\lambda^2v^2/\Delta$, as RSPT predicts.

## 5. Numerical methods

### 5.1 RSPT in matrix form

**Algorithm.** Given the diagonal of $H_0$ and the matrix $V$ in the $H_0$ eigenbasis, build $R_n$ as a diagonal vector and compute energies to order $K$ by the recursion of §4.1. The cost is $O(KN^2)$ for dense $V$
and $O(KN)$ for banded $V$. Oscillator matrices are built from the ladder operators in a truncated space. A $k$-th order correction of $x^4$ reaches at most $|n+4k\rangle$, so a basis of $n+4K+8$ states makes all
coefficients up to order $K$ **exact**. Truncation affects only the exact diagonalization used for comparison.
""")

code(r'''
def x_matrix(M):
    adag = np.diag(np.sqrt(np.arange(1, M)), -1)
    return (adag + adag.T) / np.sqrt(2)


def x_power(M, p):
    X = x_matrix(M + p)                                # build larger and truncate after multiplying
    return np.linalg.matrix_power(X, p)[:M, :M]


def rs_series(h0, V, i, K):
    """Rayleigh-Schrodinger energy coefficients E^(0..K) for the non-degenerate level i."""
    d = h0[i] - h0
    if np.any((np.abs(d) < 1e-12) & (np.arange(len(h0)) != i)):
        raise ValueError("level is degenerate: use degenerate perturbation theory")
    R = np.zeros_like(h0)
    R[np.arange(len(h0)) != i] = 1 / d[np.arange(len(h0)) != i]
    psi = [np.eye(len(h0))[i]]
    E = [h0[i]]
    for k in range(1, K + 1):
        E.append(V[i] @ psi[k - 1])
        rhs = V @ psi[k - 1] - sum(E[j] * psi[k - j] for j in range(1, k + 1))
        psi.append(R * rhs)
    return np.array(E)


M = 120
h0_ho = np.arange(M) + 0.5
X4 = x_power(M, 4)
coef = {i: rs_series(h0_ho, X4, i, 2) for i in range(4)}
print(f"{'n':>2} {'E1 (matrix)':>12} {'E1 (SymPy)':>11} {'E2 (matrix)':>12} {'E2 (SymPy)':>11}")
pt_vs_sym = 0.0
for i in range(4):
    e1s, e2s = float(E1_sym.subs(n, i)), float(E2_sym.subs(n, i))
    pt_vs_sym = max(pt_vs_sym, abs(coef[i][1] - e1s), abs(coef[i][2] - e2s))
    print(f"{i:>2} {coef[i][1]:>12.6f} {e1s:>11.6f} {coef[i][2]:>12.6f} {e2s:>11.6f}")
print(f"max deviation matrix vs symbolic: {pt_vs_sym:.1e}")

X1 = x_power(M, 1)
c_lin = rs_series(h0_ho, X1, 0, 6)
print(f"linear perturbation lambda*x, ground state: coefficients {np.round(c_lin, 14)}  (exact: 1/2, 0, -1/2, 0, ...)")
assert pt_vs_sym < 1e-10 and abs(c_lin[2] + 0.5) < 1e-14 and np.all(np.abs(c_lin[3:]) < 1e-12)
''')

md(r"""
### 5.2 Error scaling against exact diagonalization

**Algorithm.** For $\lambda\in[10^{-4},10^{-1}]$, diagonalize $H_0+\lambda x^4$ in the 120-state basis; this is converged far below the PT errors studied. Then fit the log-log slopes of $|E_\text{exact}-E_\text{PT}^{(1)}|$ and $|E_\text{exact}-E_\text{PT}^{(2)}|$.
Expected slopes: 2 and 3.
""")

code(r'''
lams = np.logspace(-4, -1, 13)
err1 = np.zeros((len(lams), 3)); err2 = np.zeros((len(lams), 3))
for j, lm in enumerate(lams):
    Ex = np.linalg.eigvalsh(np.diag(h0_ho) + lm * X4)[:3]
    for i in range(3):
        err1[j, i] = abs(Ex[i] - (coef[i][0] + lm * coef[i][1]))
        err2[j, i] = abs(Ex[i] - (coef[i][0] + lm * coef[i][1] + lm**2 * coef[i][2]))
slope1 = [np.polyfit(np.log(lams[:5]), np.log(err1[:5, i]), 1)[0] for i in range(3)]
slope2 = [np.polyfit(np.log(lams[:5]), np.log(err2[:5, i]), 1)[0] for i in range(3)]
print("anharmonic oscillator, fit over lambda = 1e-4 .. 1e-3:")
for i in range(3):
    print(f"  n = {i}: 1st-order error slope {slope1[i]:.3f},  2nd-order error slope {slope2[i]:.3f};  err2/lambda^3 at lambda=1e-4: {err2[0, i] / lams[0]**3:.2f}  (E^(3)_n = {rs_series(h0_ho, X4, i, 3)[3]:.2f})")
basis_check = abs(np.linalg.eigvalsh(np.diag(h0_ho) + 0.1 * X4)[0] - np.linalg.eigvalsh(np.diag(np.arange(80) + 0.5) + 0.1 * x_power(80, 4))[0])
print(f"basis convergence of exact reference at lambda = 0.1 (N = 80 vs 120): {basis_check:.1e}")
assert all(abs(s - 2) < 0.05 for s in slope1) and all(abs(s - 3) < 0.05 for s in slope2)
''')

md(r"""
The second-order error divided by $\lambda^3$ tends to the third-order coefficient $E^{(3)}_n$, as it must. Note how fast the coefficients grow with $n$: higher levels leave the perturbative regime at much smaller
$\lambda$, because $\langle x^4\rangle$ grows like $n^2$ while the level spacing stays 1.

### 5.3 Degenerate perturbation theory: coupled oscillators

**Algorithm.**
1. Product basis $|n_x,n_y\rangle$ with $n_x,n_y<N_1=24$, so $H_0=\mathrm{diag}(n_x+n_y+1)$ and $V=X\otimes X$.
2. For each level $N$, find the degenerate subspace $P$.
3. Build $H_\text{eff}$ of §4.2 and diagonalize it.
4. Compare with the exact normal-mode energies and with exact numerical diagonalization.

The naive non-degenerate formula fails: it raises an error here, and with a nearly degenerate partner it would produce huge, meaningless corrections.
""")

code(r'''
N1 = 24
X = x_power(N1, 1)
nx, ny = np.divmod(np.arange(N1 * N1), N1)
h0_2d = (nx + ny + 1).astype(float)
V2d = np.kron(X, X)

try:
    rs_series(h0_2d, V2d, int(np.where((nx == 1) & (ny == 0))[0][0]), 2)
except ValueError as e:
    print("non-degenerate RSPT for |1,0>:", e)


def degenerate_pt(h0, V, E0, lam):
    P = np.where(np.abs(h0 - E0) < 1e-12)[0]
    Q = np.where(np.abs(h0 - E0) >= 1e-12)[0]
    VPP = V[np.ix_(P, P)]
    VQP = V[np.ix_(Q, P)]
    W2 = VQP.T @ (VQP / (E0 - h0[Q])[:, None])           # P V R V P
    first = np.linalg.eigvalsh(VPP)
    second = np.linalg.eigvalsh(E0 * np.eye(len(P)) + lam * VPP + lam**2 * W2)
    return E0 + lam * first, second, W2


def exact_2d(Nlev, lam):
    wp, wm = np.sqrt(1 + lam), np.sqrt(1 - lam)
    return np.sort([(npl + 0.5) * wp + (Nlev - npl + 0.5) * wm for npl in range(Nlev + 1)])


lam0 = 0.05
for Nlev in (1, 2, 3):
    E1st, E2nd, W2 = degenerate_pt(h0_2d, V2d, Nlev + 1.0, lam0)
    print(f"N = {Nlev}: PVP eigenvalues {np.round(np.linalg.eigvalsh(V2d[np.ix_(*(2 * [np.where(h0_2d == Nlev + 1)[0]]))]), 6)};  "
          f"PVRVP = {np.round(np.unique(np.round(np.linalg.eigvalsh(W2), 12)), 6)}  (expected -(N+1)/8 = {-(Nlev + 1) / 8})")
    print(f"        exact {np.round(exact_2d(Nlev, lam0), 8)}\n        2nd   {np.round(E2nd, 8)}")

Eex_num = np.linalg.eigvalsh(np.diag(h0_2d) + lam0 * V2d)[:10]
Eex_an = np.sort(np.concatenate([exact_2d(Nl, lam0) for Nl in range(4)]))
print(f"numerical diagonalization vs normal-mode formula (10 lowest levels): {np.max(np.abs(Eex_num - Eex_an)):.1e}")

lams_d = np.logspace(-4, -1, 13)
d_err1, d_err2 = [], []
for lm in lams_d:
    e1, e2, _ = degenerate_pt(h0_2d, V2d, 3.0, lm)
    ex = exact_2d(2, lm)
    d_err1.append(np.max(np.abs(ex - e1))); d_err2.append(np.max(np.abs(ex - e2)))
d_slope1 = np.polyfit(np.log(lams_d[:5]), np.log(d_err1[:5]), 1)[0]
d_slope2 = np.polyfit(np.log(lams_d[:5]), np.log(d_err2[:5]), 1)[0]
print(f"degenerate level N = 2: 1st-order error slope {d_slope1:.3f}, 2nd-order (H_eff) error slope {d_slope2:.3f}")
deg_ok = np.max(np.abs(Eex_num - Eex_an)) < 1e-10 and abs(d_slope1 - 2) < 0.05 and abs(d_slope2 - 3) < 0.05
assert deg_ok
''')

md(r"""
In this example $PVRVP=-\frac{N+1}8P$ is proportional to the identity, so second order shifts all sublevels of a multiplet equally, exactly as the expansion in §4.3 predicts. The error scaling $O(\lambda^2)$ and $O(\lambda^3)$ survives the
degeneracy once the zeroth-order states are chosen correctly.

### 5.4 Validity and convergence of the full series

**Algorithm.** Run the recursion to high order.

1. **Two-level system** ($\Delta=v=1$): the radius of convergence is $\lambda_c=\frac12$. Compare partial sums for $\lambda$ below and above it.
2. **Validity criterion**: the relative error of the second-order energy depends only on $x=\lambda v/\Delta$.
3. **Anharmonic oscillator**: coefficients to order 30. Compare them with the large-order (Bender–Wu) asymptotics
   $E^{(k)}_0\sim(-1)^{k+1}\frac{\sqrt6}{\pi^{3/2}}3^k\,\Gamma(k+\tfrac12)$, and demonstrate optimal truncation.
""")

code(r'''
h0_tl = np.array([0.0, 1.0]); V_tl = np.array([[0.0, 1.0], [1.0, 0.0]])
K_tl = 60
c_tl = rs_series(h0_tl, V_tl, 0, K_tl)
exact_tl = lambda lm: 0.5 - np.sqrt(0.25 + lm**2)
ps_err_tl = {}
for lm in (0.3, 0.45, 0.55, 0.7):
    ps = np.cumsum(c_tl * lm**np.arange(K_tl + 1))
    ps_err_tl[lm] = np.abs(ps - exact_tl(lm))
    print(f"two-level, lambda = {lm}: partial-sum error at orders 2, 10, 30, 60: {np.array2string(ps_err_tl[lm][[2, 10, 30, 60]], precision=2)}")
conv_ok = ps_err_tl[0.3][60] < 1e-12 and ps_err_tl[0.7][60] > 1e3

xr = np.array([0.01, 0.03, 0.1, 0.3, 1.0])
rel2 = np.abs((-xr**2) - exact_tl(xr)) / np.abs(exact_tl(xr))
print("validity: x = lambda v/Delta ->", xr, " relative error of 2nd order", np.array2string(rel2, precision=2))

K_aho = 30
c_aho = rs_series(np.arange(4 * K_aho + 8) + 0.5, x_power(4 * K_aho + 8, 4), 0, K_aho)
rat_ok = abs(c_aho[3] - 333 / 16) < 1e-12 and abs(c_aho[4] + 30885 / 128) < 1e-10
print(f"anharmonic ground state: E3 - 333/16 = {c_aho[3] - 333 / 16:.1e}, E4 + 30885/128 = {c_aho[4] + 30885 / 128:.1e}")
ks = np.arange(1, K_aho + 1)
bw = np.array([(-1)**(k + 1) * np.sqrt(6) / np.pi**1.5 * 3**k * Gamma(k + 0.5) for k in ks])
ratio = c_aho[1:] / bw
ratio_rich = ks[1:] * ratio[1:] - ks[:-1] * ratio[:-1]          # removes a 1/k correction
print(f"E^(k)/Bender-Wu at k = 5, 10, 20, 30: {np.round(ratio[[4, 9, 19, 29]], 4)};  after 1/k Richardson at k = 30: {ratio_rich[-1]:.4f}")
E_aho_ex = {lm: np.linalg.eigvalsh(np.diag(h0_ho) + lm * X4)[0] for lm in (0.02, 0.05, 0.1)}
opt = {}
for lm, Eex in E_aho_ex.items():
    err = np.abs(np.cumsum(c_aho * lm**np.arange(K_aho + 1)) - Eex)
    opt[lm] = (int(np.argmin(err)), err.min(), err)
    print(f"anharmonic lambda = {lm}: best truncation at order {opt[lm][0]} (error {opt[lm][1]:.1e}); estimate 1/(3 lambda) = {1 / (3 * lm):.1f}; error at order 30: {err[-1]:.1e}")
asym_ok = abs(ratio_rich[-1] - 1) < 0.01 and all(opt[lm][2][-1] > opt[lm][1] * 10 for lm in (0.05, 0.1))
assert conv_ok and asym_ok
''')

md(r"""
**Two kinds of failure.** For the two-level system the series converges inside the radius set by the nearest complex singularity, and diverges geometrically outside it. For the anharmonic oscillator the
coefficients grow factorially, so the radius of convergence is **zero**. The reason (Dyson's argument): for $\lambda<0$ the potential is unbounded below and the states become unstable. Still, the
partial sums first approach the exact value. The best truncation is near the smallest term, at order $\approx1/(3\lambda)$, and its error is exponentially small, $\sim e^{-1/(3\lambda)}$. **An asymptotic series is useful
when truncated wisely.**

## 6. Comparison of numerical methods

| Approach | Error | Cost | Use |
|---|---|---|---|
| 1st-order PT | $O(\lambda^2)$ | one matrix element | quick estimate, selection rules |
| 2nd-order PT | $O(\lambda^3)$ | one sum over states | polarizabilities, van der Waals, level repulsion |
| high-order RS recursion | convergent or asymptotic | $O(K\cdot\text{nnz})$ | series analysis, resummation |
| degenerate PT ($H_\text{eff}$) | $O(\lambda^3)$ | small diagonalization | multiplets, Stark/Zeeman |
| exact diagonalization | basis truncation only | $O(N^3)$ | benchmark, strong coupling |
""")

code(r'''
print(f"anharmonic n=0, lambda=0.01: 1st-order error {err1[8, 0]:.1e}, 2nd-order error {err2[8, 0]:.1e}; degenerate N=2 at lambda=0.01: {d_err1[8]:.1e} -> {d_err2[8]:.1e}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
for i, c in zip(range(3), ["C0", "C1", "C2"]):
    ax.loglog(lams, err1[:, i], "o-", color=c, ms=4, label=f"n={i}, 1st order")
    ax.loglog(lams, err2[:, i], "s--", color=c, ms=4, label=f"n={i}, 2nd order")
ax.loglog(lams_d, d_err2, "k^:", ms=4, label="degenerate N=2, $H_\\mathrm{eff}$")
ax.loglog(lams, 3 * lams**2, color="gray", lw=0.8); ax.loglog(lams, 30 * lams**3, color="gray", lw=0.8)
ax.text(2e-4, 3 * 2e-4**2 * 2.5, r"$\propto\lambda^2$", color="gray"); ax.text(2e-4, 30 * 2e-4**3 / 6, r"$\propto\lambda^3$", color="gray")
ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("|E_exact - E_PT|"); ax.legend(fontsize=7, ncol=2); ax.set_title(r"Error scaling: $O(\lambda^2)$ and $O(\lambda^3)$")

ax = axs[0, 1]
lg = np.linspace(0, 0.3, 200)
for Nlev, c in zip((1, 2), ("C0", "C3")):
    ex = np.array([exact_2d(Nlev, l) for l in lg])
    p1 = np.array([degenerate_pt(h0_2d, V2d, Nlev + 1.0, l)[0] for l in lg[::10]])
    p2 = np.array([degenerate_pt(h0_2d, V2d, Nlev + 1.0, l)[1] for l in lg[::10]])
    ax.plot(lg, ex, color=c, lw=1.5)
    ax.plot(lg[::10], p1, "x", color=c, ms=5)
    ax.plot(lg[::10], p2, "o", mfc="none", color=c, ms=5)
ax.plot([], [], "k-", label="exact"); ax.plot([], [], "kx", label="1st order"); ax.plot([], [], "ko", mfc="none", label=r"2nd order $H_\mathrm{eff}$")
ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("E"); ax.legend(fontsize=8); ax.set_title(r"Coupled oscillators: splitting of N=1, 2 by $\lambda xy$")

ax = axs[1, 0]
for lm, c in zip((0.3, 0.45, 0.55, 0.7), ("C0", "C2", "C1", "C3")):
    ax.semilogy(np.arange(K_tl + 1), np.maximum(ps_err_tl[lm], 1e-17), color=c, label=fr"$\lambda={lm}$" + (" (< $\\lambda_c$)" if lm < 0.5 else " (> $\\lambda_c$)"))
ax.set_ylim(1e-17, 1e6); ax.set_xlabel("order K"); ax.set_ylabel("|partial sum - exact|"); ax.legend(fontsize=8)
ax.set_title(r"Two-level system: convergence radius $\lambda_c=\Delta/2v$")

ax = axs[1, 1]
for lm, c in zip((0.02, 0.05, 0.1), ("C0", "C2", "C3")):
    ax.semilogy(np.arange(K_aho + 1), opt[lm][2], "o-", ms=3, color=c, label=fr"$\lambda={lm}$")
    ax.axvline(1 / (3 * lm), color=c, ls=":", lw=1)
ax.set_xlabel("order K"); ax.set_ylabel("|partial sum - exact|"); ax.legend(fontsize=8)
ax.set_title(r"Anharmonic oscillator: asymptotic series (dotted: $K\approx1/3\lambda$)")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(lam=0.05, level=0):
    Ex = np.linalg.eigvalsh(np.diag(h0_ho) + lam * X4)[level]
    c3 = rs_series(h0_ho, X4, level, 3)
    for K in range(4):
        print(f"order {K}: E = {np.sum(c3[:K + 1] * lam**np.arange(K + 1)):.10f}   error {abs(np.sum(c3[:K + 1] * lam**np.arange(K + 1)) - Ex):.2e}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, lam=widgets.FloatLogSlider(value=0.05, base=10, min=-3, max=0, step=0.1), level=widgets.IntSlider(value=0, min=0, max=5))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

md(r"""
## 8. Physical interpretation

**Level repulsion.** The second-order correction $\sum_m|V_{mn}|^2/(E_n-E_m)$ pushes each level away from the levels it couples to. The ground state is always lowered. The same mechanism produces the
polarizability of atoms (3D-04), van der Waals attraction and the Lamb–Dicke regime of trapped ions.

**Degeneracy is not a nuisance but a selection.** The perturbation itself picks the "good" zeroth-order states: here the normal modes $x\pm y$. Physically these are the states that are stable against the
perturbation. The same idea explains why the Stark effect of hydrogen is linear in the field (3D-04), and why Zeeman sublevels are labelled by $m_j$ (3D-05).

**When to stop.** The criterion $|\lambda V_{mn}|\ll|\Delta E|$ is local: it compares the coupling with the energy gaps. Convergence of the whole series is global and is controlled by singularities in the complex $\lambda$ plane. Many important
series in physics, QED among them, are asymptotic. Their first few terms are extraordinarily accurate.
""")

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is the second-order correction to the ground-state energy always negative?
2. Why is second-order PT exact for the linear perturbation $\lambda x$?
3. What determines the radius of convergence of a perturbation series?

### B. Guided mathematical exercises
4. Derive $E_n^{(2)}=-\frac18(34n^3+51n^2+59n+21)$ for $\lambda x^4$ by hand from the ladder-operator matrix elements.
5. Show that $PVRVP=-\frac{N+1}8P$ for the coupled oscillators. *Hint*: $(X\otimes X)^2$ and the energy denominators $\pm2$.
6. Expand the two-level eigenvalue to fourth order and check $E^{(4)}=v^4/\Delta^3$.

### C. Programming exercises
7. Extend `rs_series` to return the wave-function corrections. Compute $\langle x^2\rangle$ to first order for the anharmonic oscillator, and compare with exact diagonalization.
8. Apply degenerate PT to the 2D oscillator with perturbation $\lambda x^2y^2$. Which multiplets split at first order?

### D. Numerical investigation
9. Find, for each level $n=0,\dots,10$ of the anharmonic oscillator, the largest $\lambda$ for which second-order PT has relative error below 1 %. How does it scale with $n$?
10. Apply Padé approximants (`scipy.interpolate.pade`) to the anharmonic series. Do they improve on optimal truncation at $\lambda=0.1$?

### E. Independent problem
11. **Quasi-degenerate levels.** For $H_0=\mathrm{diag}(0,\delta,5)$ with a random symmetric $V$, compare non-degenerate PT, degenerate PT (treating levels 0 and $\delta$ as one subspace), and exact diagonalization as $\delta\to0$.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.2 for the cubic perturbation $\lambda x^3$. Why does first-order PT vanish? Which order governs the error?

### Level 2 — Independent investigation: resummation
For the anharmonic oscillator, compare optimal truncation, Padé approximants and Borel–Padé summation of the 30 coefficients for $\lambda\in[0.01,1]$, using exact diagonalization as the reference.

### Level 3 — Research question: Brillouin–Wigner vs Rayleigh–Schrödinger
*Hypothesis:* "Brillouin–Wigner perturbation theory, with energy denominators $E-E_m^{(0)}$ evaluated self-consistently, converges for larger $\lambda$ than RSPT at the same order, but is not size-extensive."

Implement BW PT to order $K$ by fixed-point iteration $E=E_n^{(0)}+\lambda V_{nn}+\lambda^2\sum_m\frac{|V_{mn}|^2}{E-E_m^{(0)}}+\dots$. Compare with RSPT for the two-level and anharmonic systems.
Test size-extensivity on $M$ non-interacting copies of the two-level system: does $E(M)=ME(1)$ hold at fixed order?
""")

md(r"""
## 11. References

### Foundational
1. E. Schrödinger, "Quantisierung als Eigenwertproblem (Dritte Mitteilung: Störungstheorie, mit Anwendung auf den Starkeffekt der Balmerlinien)", *Ann. Phys.* **385**, 437 (1926).
2. C. M. Bender and T. T. Wu, "Anharmonic oscillator", *Phys. Rev.* **184**, 1231 (1969).
3. F. J. Dyson, "Divergence of perturbation theory in quantum electrodynamics", *Phys. Rev.* **85**, 631 (1952).
4. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 3rd ed., Cambridge University Press (2020), ch. 5.
5. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), ch. 7.

### Further reading (optional)
6. C. M. Bender and S. A. Orszag, *Advanced Mathematical Methods for Scientists and Engineers*, Springer (1999), ch. 7–8.
7. I. Shavitt and R. J. Bartlett, *Many-Body Methods in Chemistry and Physics*, Cambridge University Press (2009), ch. 2 (Rayleigh–Schrödinger vs Brillouin–Wigner).
""")

self_test_cell(B, r'''
checks["SymPy: E2 of x^4 and two-level expansion"] = sym_ok
checks["matrix RSPT reproduces symbolic E1, E2"] = pt_vs_sym < 1e-10
checks["linear perturbation: 2nd order exact, higher orders zero"] = abs(c_lin[2] + 0.5) < 1e-14 and np.all(np.abs(c_lin[3:]) < 1e-12)
checks["1st-order error O(lambda^2)"] = all(abs(s - 2) < 0.05 for s in slope1)
checks["2nd-order error O(lambda^3)"] = all(abs(s - 3) < 0.05 for s in slope2)
checks["degenerate PT: exact benchmark and O(lambda^3)"] = deg_ok
checks["two-level series converges below, diverges above lambda_c"] = conv_ok
checks["anharmonic: Bender-Wu growth and optimal truncation"] = asym_ok
checks["coefficients 333/16, -30885/128 reproduced"] = rat_ok
''')

OUTPUT = B.save("notebooks/05_approximation_methods/AP-02_perturbation_theory.ipynb")
