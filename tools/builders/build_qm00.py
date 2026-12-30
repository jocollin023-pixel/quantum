"""Builder for QM-00: Numerical Toolkit Primer."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("QM-00", "Numerical Toolkit Primer", module=1, week=1)
md, code = B.md, B.code

header(B, [
    ("Guiding question", "How accurately can a computer represent a second derivative, and what does that imply for solving the Schrödinger equation?"),
    ("Analytical methods", "Taylor expansions; derivation of finite-difference stencils; truncation versus round-off error; optimal step size; eigenvalue perturbation bounds"),
    ("Numerical methods", "Vectorization · forward/central/5-point differences · Richardson extrapolation · dense, tridiagonal and sparse Hermitian eigensolvers · timing and memory estimates"),
    ("Prerequisites", "Calculus, linear algebra, basic Python"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`"),
    ("Resources", "1 CPU core, < 500 MB RAM, about one minute (*optional, self-study*)"),
], ["Floating point and vectorization", "Finite-difference stencils", "Round-off versus truncation",
    "Richardson extrapolation", "Eigensolvers: dense, banded, sparse"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Write** vectorized NumPy code, and measure the speed-up over Python loops.
2. **Explain** floating-point numbers, machine epsilon and catastrophic cancellation.
3. **Derive** finite-difference stencils of any order from Taylor series, by hand and with SymPy.
4. **Measure** convergence orders on log–log plots, and predict the optimal step size $h_\text{opt}\sim\epsilon^{1/4}$ of the central second difference.
5. **Improve** accuracy with Richardson extrapolation.
6. **Choose** between dense, banded and sparse eigensolvers, and estimate the runtime and memory of a calculation before running it.
""")

md(r"""
## 2. Physical background

Every notebook in this course replaces the kinetic-energy operator $-\frac{\hbar^2}{2m}\frac{d^2}{dx^2}$ by a matrix and asks a
linear-algebra library for its eigenvalues or its exponential. Three questions decide whether the answer is trustworthy:

1. **Truncation:** how well does the matrix approximate the derivative? (Answer: a power of the grid spacing $h$.)
2. **Round-off:** how much accuracy is lost because computers store only about 16 significant digits? (Answer: more as $h\to0$.)
3. **Cost:** how do time and memory grow with the matrix size $N$? (Answer: from $O(N)$ to $O(N^3)$, depending on the solver.)

This primer studies these questions on simple functions, so that later notebooks can concentrate on the physics.
""")

md(r"""
## 3. Mathematical formulation

We approximate derivatives of a smooth test function from samples on a grid with spacing $h$. The test function is
$f(x)=\sin x$ at $x_0=1$, which has known derivatives. A finite-difference formula $D_h f$ has **order $p$** if

$$
D_hf(x_0) - f^{(k)}(x_0) = C\,h^p + O(h^{p+1}).
$$

On a log–log plot of error versus $h$, the slope is $p$. The second derivative leads directly to the matrix

$$
\mathsf D_2 = \frac{1}{h^2}\,\mathrm{tridiag}(1,-2,1)\in\mathbb R^{N\times N},
$$

whose eigenvalues approximate those of $d^2/dx^2$ with Dirichlet conditions, that is, the particle in a box (QM-01).

| Symbol | Meaning |
|---|---|
| $h$ | grid spacing / step size |
| $p$ | order of accuracy |
| $\epsilon$ | machine epsilon, $2^{-52}\approx2.2\times10^{-16}$ in double precision |
| $N$ | number of grid points (matrix dimension) |
""")

code(STANDARD_IMPORTS + r'''
from scipy.linalg import eigh_tridiagonal

print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
x0 = 1.0
f, df, d2f = np.sin, np.cos, lambda x: -np.sin(x)
''')

md(r"""
## 4. Analytical derivation

### 4.1 Floating-point numbers

A double-precision number is stored as $\pm(1.b_1b_2\dots b_{52})_2\times2^{e}$. The spacing between 1 and the next representable
number is the **machine epsilon** $\epsilon = 2^{-52}$. Every arithmetic operation is exact up to a relative error of
at most $\epsilon/2$ (the unit round-off). Subtracting two nearly equal numbers keeps their *absolute* error but
loses relative accuracy: this is **catastrophic cancellation**, the root of all round-off trouble in finite differences.
""")

code(r'''
eps = np.finfo(float).eps
print(f"machine epsilon (float64) = {eps:.3e} = 2^{np.log2(eps):.0f};  float32: {np.finfo(np.float32).eps:.3e}")
print(f"0.1 + 0.2 == 0.3 ? {0.1 + 0.2 == 0.3};   difference = {0.1 + 0.2 - 0.3:.3e}")
print(f"1 + eps/2 == 1 ? {1 + eps / 2 == 1};   1 + eps == 1 ? {1 + eps == 1}")
# cancellation: (1 - cos x)/x^2 -> 1/2 for small x
for xs in [1e-4, 1e-6, 1e-8]:
    naive = (1 - np.cos(xs)) / xs**2
    stable = 2 * np.sin(xs / 2)**2 / xs**2
    print(f"x = {xs:.0e}: naive (1-cos x)/x^2 = {naive:.10f},  stable 2 sin^2(x/2)/x^2 = {stable:.10f}")
assert 1 + eps / 2 == 1 and 1 + eps != 1
''')

md(r"""
The naive formula fails completely at $x=10^{-8}$, since $\cos x$ rounds to exactly 1. The algebraically equivalent form avoids
the subtraction. **Rewriting formulas to avoid cancellation** is often more effective than higher precision.

### 4.2 Finite-difference stencils from Taylor series

Expanding $f(x_0\pm h) = f \pm hf' + \frac{h^2}{2}f'' \pm\frac{h^3}{6}f''' + \frac{h^4}{24}f'''' + \dots$ gives:

| Formula | Expression | Leading error |
|---|---|---|
| forward first derivative | $\dfrac{f(x+h)-f(x)}{h}$ | $\tfrac{h}{2}f''$ (order 1) |
| central first derivative | $\dfrac{f(x+h)-f(x-h)}{2h}$ | $\tfrac{h^2}{6}f'''$ (order 2) |
| central second derivative | $\dfrac{f(x+h)-2f(x)+f(x-h)}{h^2}$ | $\tfrac{h^2}{12}f''''$ (order 2) |
| 5-point second derivative | $\dfrac{-f_{2}+16f_{1}-30f_0+16f_{-1}-f_{-2}}{12h^2}$ | $-\tfrac{h^4}{90}f^{(6)}$ (order 4) |

**General recipe.** For a stencil with offsets $s_j$ and weights $w_j$, require $\sum_jw_js_j^n/n! = \delta_{nk}$ for
$n=0,\dots,M-1$ (a Vandermonde system). SymPy solves this exactly and also gives the error term.
""")

code(r'''
def stencil_weights(offsets, k):
    """Exact weights w_j with sum_j w_j f(x + s_j h) / h^k = f^(k)(x) + O(h^p)."""
    s = [smp.Integer(o) for o in offsets]
    w = smp.symbols(f"w0:{len(s)}")
    eqs = [sum(w[j] * s[j]**n for j in range(len(s))) / smp.factorial(n) - (1 if n == k else 0) for n in range(len(s))]
    sol = smp.solve(eqs, w)
    return [sol[wi] for wi in w]


def leading_error(offsets, weights, k):
    """Leading truncation-error term, obtained by expanding the stencil in h."""
    h, x = smp.symbols("h x")
    g = smp.Function("f")
    expr = sum(wj * g(x + sj * h) for sj, wj in zip(offsets, weights)) / h**k - smp.diff(g(x), x, k)
    ser = smp.series(expr, h, 0, 8).removeO()
    terms = smp.Poly(smp.expand(ser.doit()), h).terms()
    deg, coeff = min(terms, key=lambda t: t[0][0])
    return smp.simplify(coeff) * h**deg[0]


for name, offs, k in [("central 2nd", [-1, 0, 1], 2), ("5-point 2nd", [-2, -1, 0, 1, 2], 2),
                      ("forward 1st", [0, 1], 1), ("central 1st", [-1, 1], 1)]:
    wts = stencil_weights(offs, k)
    print(f"{name:<12} offsets {offs}: weights {wts},  leading error {leading_error(offs, wts, k)}")
w5 = stencil_weights([-2, -1, 0, 1, 2], 2)
assert w5 == [smp.Rational(-1, 12), smp.Rational(4, 3), smp.Rational(-5, 2), smp.Rational(4, 3), smp.Rational(-1, 12)]
''')

md(r"""
### 4.3 Truncation versus round-off: the optimal step

The samples $f(x_0+jh)$ carry relative errors of size $\epsilon$. In the central second difference these errors are divided by $h^2$,
while the truncation error shrinks like $h^2$:

$$
E(h)\approx \underbrace{\frac{h^2}{12}|f''''|}_{\text{truncation}} + \underbrace{\frac{c\,\epsilon|f|}{h^2}}_{\text{round-off}},\qquad c = O(1).
$$

Minimizing gives

$$
h_\text{opt} = \Big(\frac{12\,c\,\epsilon|f|}{|f''''|}\Big)^{1/4}\sim\epsilon^{1/4}\approx10^{-4},\qquad E_\text{min}\sim\sqrt{\epsilon}\approx10^{-8}.
$$

In general, a $k$-th derivative of order $p$ has $h_\text{opt}\sim\epsilon^{1/(p+k)}$ and $E_\text{min}\sim\epsilon^{p/(p+k)}$. **Higher order helps twice:**
the curve falls faster *and* its minimum is deeper. For the forward first difference $h_\text{opt}\sim\epsilon^{1/2}$ and $E_\text{min}\sim10^{-8}$.
For the 5-point second derivative $E_\text{min}\sim\epsilon^{2/3}\approx 10^{-11}$.

**Consequence for eigenproblems.** The FD matrix has norm $\|\mathsf D_2\|\approx 4/h^2$. A backward-stable eigensolver returns eigenvalues
with absolute errors of about $\epsilon\|\mathsf D_2\|$, which grow like $h^{-2}$. This is the round-off floor seen in QM-01.

### 4.4 Richardson extrapolation

If $D_h = D + Ch^p + O(h^{q})$ with $q>p$, then $\dfrac{2^pD_{h/2} - D_h}{2^p-1} = D + O(h^q)$. Two cheap low-order results combine into a
higher-order one. For the symmetric central difference $q = p+2$.
""")

md(r"""
## 5. Numerical methods

### 5.1 Vectorization

Python loops are interpreted one element at a time. NumPy array operations run in compiled code. We evaluate the central
second difference of $\sin x$ on a grid with $2\times10^5$ points both ways.
""")

code(r'''
xg = np.linspace(0, 10, 200_001)
hg = xg[1] - xg[0]
yg = np.sin(xg)


def d2_loop(y, h):
    out = np.empty(len(y) - 2)
    for i in range(1, len(y) - 1):
        out[i - 1] = (y[i + 1] - 2 * y[i] + y[i - 1]) / h**2
    return out


def d2_vec(y, h):
    return (y[2:] - 2 * y[1:-1] + y[:-2]) / h**2


t0 = time.perf_counter(); r_loop = d2_loop(yg, hg); t_loop = time.perf_counter() - t0
t0 = time.perf_counter()
for _ in range(10):
    r_vec = d2_vec(yg, hg)
t_vec = (time.perf_counter() - t0) / 10
same = np.array_equal(r_loop, r_vec)
print(f"loop: {t_loop * 1e3:.1f} ms,  vectorized: {t_vec * 1e3:.2f} ms,  speed-up {t_loop / t_vec:.0f}x,  identical results: {same}")
print(f"max error vs -sin(x): {np.max(np.abs(r_vec + np.sin(xg[1:-1]))):.1e}  (h = {hg:.0e})")
assert same and t_loop / t_vec > 10
''')

md(r"""
The results are bit-for-bit identical, because the same floating-point operations run in the same order, and the vectorized version
is about two orders of magnitude faster. All notebooks in this course use vectorized expressions or library routines.

### 5.2 Measuring convergence orders
""")

code(r'''
h_conv = 2.0**-np.arange(1, 9)
stencils = {
    "forward 1st (p=1)": (lambda h: (f(x0 + h) - f(x0)) / h, df(x0)),
    "central 1st (p=2)": (lambda h: (f(x0 + h) - f(x0 - h)) / (2 * h), df(x0)),
    "central 2nd (p=2)": (lambda h: (f(x0 + h) - 2 * f(x0) + f(x0 - h)) / h**2, d2f(x0)),
    "5-point 2nd (p=4)": (lambda h: (-f(x0 + 2 * h) + 16 * f(x0 + h) - 30 * f(x0) + 16 * f(x0 - h) - f(x0 - 2 * h)) / (12 * h**2), d2f(x0)),
}
orders = {}
for name, (D, exact) in stencils.items():
    err = np.abs(np.array([D(h) for h in h_conv]) - exact)
    orders[name] = np.polyfit(np.log(h_conv[:6]), np.log(err[:6]), 1)[0]
    print(f"{name:<20} errors {err[0]:.1e} ... {err[5]:.1e}   fitted order {orders[name]:.3f}")
assert abs(orders["forward 1st (p=1)"] - 1) < 0.05 and abs(orders["central 1st (p=2)"] - 2) < 0.05
assert abs(orders["central 2nd (p=2)"] - 2) < 0.05 and abs(orders["5-point 2nd (p=4)"] - 4) < 0.1
''')

md(r"""
### 5.3 The V-shaped error curve
""")

code(r'''
h_v = np.logspace(-9, 0, 400)
D2c = stencils["central 2nd (p=2)"][0]
D2_5 = stencils["5-point 2nd (p=4)"][0]
Df = stencils["forward 1st (p=1)"][0]
err_c = np.abs(np.array([D2c(h) for h in h_v]) - d2f(x0))
err_5 = np.abs(np.array([D2_5(h) for h in h_v]) - d2f(x0))
err_f = np.abs(np.array([Df(h) for h in h_v]) - df(x0))
model_c = h_v**2 / 12 * np.abs(np.sin(x0)) + 4 * eps * np.abs(np.sin(x0)) / h_v**2      # c = 4 (worst case)

fig, ax = plt.subplots(figsize=(8, 5))
ax.loglog(h_v, err_f, lw=1, label="forward first difference (p = 1)")
ax.loglog(h_v, err_c, lw=1, label="central second difference (p = 2)")
ax.loglog(h_v, err_5, lw=1, label="5-point second difference (p = 4)")
ax.loglog(h_v, model_c, "k--", lw=1, label=r"model $\frac{h^2}{12}|f^{(4)}| + 4\epsilon|f|/h^2$ (worst-case round-off)")
ax.axvline(eps**0.25, color="gray", ls=":", label=r"$\epsilon^{1/4}$")
ax.set_xlabel("$h$")
ax.set_ylabel("absolute error")
ax.set_ylim(1e-14, 1e2)
ax.set_title(r"Truncation (right) versus round-off (left) for $f(x)=\sin x$ at $x_0=1$")
ax.legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.show()

# robust location of the minimum: smooth log error with a running median
def min_location(err, h):
    le = np.log10(err + 1e-300)
    sm = np.array([np.median(le[max(0, i - 7): i + 8]) for i in range(len(le))])
    i = np.argmin(sm)
    return h[i], 10**sm[i]


h_opt_c, e_min_c = min_location(err_c, h_v)
h_opt_5, e_min_5 = min_location(err_5, h_v)
h_opt_f, e_min_f = min_location(err_f, h_v)
print(f"central 2nd : h_opt = {h_opt_c:.1e} (eps^1/4 = {eps**0.25:.1e}),  E_min = {e_min_c:.1e} (sqrt eps = {eps**0.5:.1e})")
print(f"5-point 2nd : h_opt = {h_opt_5:.1e} (eps^1/6 = {eps**(1 / 6):.1e}),  E_min = {e_min_5:.1e} (eps^2/3 = {eps**(2 / 3):.1e})")
print(f"forward 1st : h_opt = {h_opt_f:.1e} (eps^1/2 = {eps**0.5:.1e}),  E_min = {e_min_f:.1e} (sqrt eps = {eps**0.5:.1e})")
assert 0.1 < h_opt_c / eps**0.25 < 10 and 0.01 < e_min_c / eps**0.5 < 100
assert e_min_5 < 1e-2 * e_min_c
''')

md(r"""
To the right of the minimum, the slopes are the truncation orders. To the left, the error rises like $h^{-2}$ (second derivatives)
or $h^{-1}$ (first derivative) and is noisy, because round-off errors are essentially random. The measured optima agree with the
estimates of §4.3 within the expected $O(1)$ factors, and the 5-point formula reaches a minimum about two orders of magnitude lower.

**Practical rule.** Grid spacings in this course are typically $h\sim10^{-2}$–$10^{-3}$, far to the right of $h_\text{opt}$. Round-off
becomes visible only for very fine grids or very accurate methods, for example in eigenvalues near the $\epsilon\|\mathsf H\|$ floor.

### 5.4 Richardson extrapolation
""")

code(r'''
D_h = np.array([D2c(h) for h in h_conv])
R = (4 * D_h[1:] - D_h[:-1]) / 3
err_R = np.abs(R - d2f(x0))
p_R = np.polyfit(np.log(h_conv[1:6]), np.log(err_R[:5]), 1)[0]
print("Richardson-extrapolated central difference: errors", np.array2string(err_R[:6], precision=2))
print(f"fitted order after extrapolation: {p_R:.3f} (expected 4)")
assert abs(p_R - 4) < 0.1
''')

md(r"""
### 5.5 Matrices and eigensolvers

The matrix $-\frac12\mathsf D_2$ (with $\hbar=m=1$) on $N$ interior points of $[0,1]$ is the particle-in-a-box Hamiltonian. Its eigenvalues are known exactly:

$$
\lambda_j = \frac{1}{h^2}\Big(1-\cos\frac{j\pi}{N+1}\Big),\qquad j=1,\dots,N,\qquad h = \frac{1}{N+1}.
$$

Three storage formats and solvers are available:

| Solver | Storage | Cost (all / few eigenvalues) | Memory |
|---|---|---|---|
| `numpy.linalg.eigh` (dense) | $N^2$ numbers | $O(N^3)$ | $8N^2$ bytes |
| `scipy.linalg.eigh_tridiagonal` | 2 vectors | $O(N^2)$ / $O(Nk)$ | $O(N)$ |
| `scipy.sparse.linalg.eigsh` (shift-invert) | sparse, $\sim3N$ entries | $O(Nk)$ for $k$ eigenvalues near a shift | $O(N)$ |
""")

code(r'''
def box_matrices(N):
    h = 1.0 / (N + 1)
    d = np.full(N, 1.0 / h**2)
    e = np.full(N - 1, -0.5 / h**2)
    return d, e, h


def exact_box(N, k):
    h = 1.0 / (N + 1)
    j = np.arange(1, k + 1)
    return (1 - np.cos(j * np.pi / (N + 1))) / h**2


N_t, k_t = 1000, 6
d, e, h = box_matrices(N_t)
Hd = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
ev_dense = np.linalg.eigh(Hd)[0][:k_t]
ev_tri = eigh_tridiagonal(d, e, select="i", select_range=(0, k_t - 1), eigvals_only=True)
Hs = sp.diags([e, d, e], [-1, 0, 1], format="csc")
ev_sparse = np.sort(spla.eigsh(Hs, k=k_t, sigma=0.0, which="LM", return_eigenvectors=False))
ref = exact_box(N_t, k_t)
solver_dev = max(np.max(np.abs(ev_dense - ref)), np.max(np.abs(ev_tri - ref)), np.max(np.abs(ev_sparse - ref)))
print(f"N = {N_t}: lowest eigenvalues {np.round(ref, 6)}")
print(f"max |solver - exact discrete eigenvalue| (dense, tridiagonal, sparse): {solver_dev:.1e};  eps * ||H|| = {eps * 2 / h**2:.1e}")
print(f"continuum limit pi^2/2 = {np.pi**2 / 2:.6f};  discretization error of lambda_1 = {ref[0] - np.pi**2 / 2:.2e}")

# SI: an electron in a 1 nm box
L_si = 1e-9
E1_si = constants.hbar**2 / (constants.m_e * L_si**2) * ref[0]          # lambda is in units hbar^2/(m L^2)
print(f"electron in a 1 nm box: E_1 = {E1_si / constants.e:.4f} eV")
mutual = max(np.max(np.abs(ev_dense - ev_tri) / ref), np.max(np.abs(ev_sparse - ev_tri) / ref))
print(f"max relative difference between the three solvers: {mutual:.1e}")
assert solver_dev < 1e-6 and mutual < 1e-10
''')

md(r"""
All three solvers agree with the exact discrete eigenvalues at the level of $\epsilon\|\mathsf H\|$. The *discretization* error relative to
the continuum, $\lambda_1-\pi^2/2$, is far larger. This is typical: the solver is rarely the weakest link.

**Timing and memory.** We now measure how the cost grows with $N$.
""")

code(r'''
def time_it(fn, repeats=2):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best


N_dense = np.array([200, 400, 800, 1600, 3200])
N_fast = np.array([1_000, 4_000, 16_000, 64_000, 256_000])
t_dense, t_tri, t_sparse = [], [], []
for N in N_dense:
    d, e, h = box_matrices(N)
    Hd = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    t_dense.append(time_it(lambda: np.linalg.eigvalsh(Hd)))
for N in N_fast:
    d, e, h = box_matrices(N)
    t_tri.append(time_it(lambda: eigh_tridiagonal(d, e, select="i", select_range=(0, 5), eigvals_only=True)))
    Hs = sp.diags([e, d, e], [-1, 0, 1], format="csc")
    t_sparse.append(time_it(lambda: spla.eigsh(Hs, k=6, sigma=0.0, which="LM", return_eigenvectors=False)))
t_dense, t_tri, t_sparse = map(np.array, (t_dense, t_tri, t_sparse))
s_dense = np.polyfit(np.log(N_dense[2:]), np.log(t_dense[2:]), 1)[0]
s_dense_last = np.log(t_dense[-1] / t_dense[-2]) / np.log(N_dense[-1] / N_dense[-2])
s_tri = np.polyfit(np.log(N_fast[2:]), np.log(t_tri[2:]), 1)[0]
s_sparse = np.polyfit(np.log(N_fast[2:]), np.log(t_sparse[2:]), 1)[0]

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.loglog(N_dense, t_dense, "o-", label=f"dense eigvalsh, all eigenvalues (slope {s_dense:.1f})")
ax.loglog(N_fast, t_tri, "s-", label=f"eigh_tridiagonal, 6 lowest (slope {s_tri:.1f})")
ax.loglog(N_fast, t_sparse, "^-", label=f"sparse eigsh shift-invert, 6 lowest (slope {s_sparse:.1f})")
ax.set_xlabel("matrix size $N$")
ax.set_ylabel("time [s]")
ax.set_title("Runtime versus matrix size")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
for N in [1_000, 10_000, 100_000]:
    print(f"dense storage for N = {N:>7}: {8 * N**2 / 1e9:10.3f} GB    sparse tridiagonal: {8 * 3 * N / 1e6:7.3f} MB")
print(f"fitted slopes: dense {s_dense:.2f} (last pair {s_dense_last:.2f}; theory 3 asymptotically), "
      f"tridiagonal {s_tri:.2f} (theory 1), sparse {s_sparse:.2f} (theory 1)")
# Timings depend on the machine, so this is reported rather than asserted:
if not (s_dense_last > s_tri + 0.5 and s_tri < 1.5 and s_sparse < 1.5):
    print("note: on this machine the measured scaling deviates from the ideal behaviour (background load, BLAS threads).")
''')

md(r"""
The dense solver approaches $N^3$ scaling only for large $N$. At moderate sizes, overheads, cache effects and multithreading make
the measured slope smaller (here about 2 over the whole range, steeper for the last pair). Its cost grows much faster than that of the other two solvers. The tridiagonal and sparse solvers scale linearly when only a few eigenvalues are wanted. Memory decides as well: a dense
$10^5\times10^5$ matrix needs 80 GB, while its tridiagonal version needs about 2 MB.

### 5.6 Conditioning of Hermitian eigenproblems

For Hermitian matrices, eigenvalues are **perfectly conditioned** (Weyl's inequality): a perturbation $\delta\mathsf A$ moves each
eigenvalue by at most $\|\delta\mathsf A\|_2$. Eigenvectors are sensitive to the **gap** to neighbouring eigenvalues
(Davis–Kahan). Their angle changes by about $\|\delta\mathsf A\|/\text{gap}$. Nearly degenerate states (like the double-well doublet of QM-05)
therefore need care with eigenvectors, but not with eigenvalues.
(Note in the code below: an angle is computed from $\arcsin|\mathbf v_0\times\mathbf v_1|$, not from $\arccos(\mathbf v_0\cdot\mathbf v_1)$, which suffers from cancellation for small angles, just like §4.1.)
""")

code(r'''
rng = np.random.default_rng(1)
Nw = 200
Arand = rng.normal(size=(Nw, Nw)); Arand = (Arand + Arand.T) / 2
dA = rng.normal(size=(Nw, Nw)); dA = 1e-6 * (dA + dA.T) / 2
lam0 = np.linalg.eigvalsh(Arand)
lam1 = np.linalg.eigvalsh(Arand + dA)
shift = np.max(np.abs(lam1 - lam0))
bound = np.linalg.norm(dA, 2)
print(f"max eigenvalue shift = {shift:.2e} <= ||dA||_2 = {bound:.2e}  (Weyl): {shift <= bound}")

# eigenvector sensitivity: 2x2 example with a tiny gap
for gap in [1e-1, 1e-4, 1e-8]:
    M0 = np.diag([0.0, gap])
    pert = 1e-9 * np.array([[0, 1], [1, 0]])
    v0 = np.linalg.eigh(M0)[1][:, 0]
    v1 = np.linalg.eigh(M0 + pert)[1][:, 0]
    angle = np.arcsin(abs(v0[0] * v1[1] - v0[1] * v1[0]))     # arccos(v0 . v1) would lose all digits for tiny angles
    print(f"gap = {gap:.0e}: perturbation 1e-9 rotates the ground-state vector by {angle:.1e} rad (estimate {1e-9 / gap:.0e})")
assert shift <= bound
''')

md(r"""
## 6. Comparison of numerical methods

| Task | Method | Accuracy | Cost | When to use |
|---|---|---|---|---|
| derivative | forward difference | $O(h)$, $E_\text{min}\sim10^{-8}$ | 2 evaluations | almost never: use central |
| derivative | central difference | $O(h^2)$ | 2–3 evaluations | default |
| derivative | 5-point / higher order | $O(h^4)$, deeper minimum | 5 evaluations | smooth functions, high accuracy |
| derivative | Richardson | raises the order by 2 | 2 grids | when only low-order code is available |
| eigenvalues | dense `eigh` | backward stable | $O(N^3)$, $8N^2$ bytes | $N\lesssim 5000$, all eigenpairs, non-sparse matrices |
| eigenvalues | `eigh_tridiagonal` | backward stable | $O(Nk)$ | 1D tridiagonal Hamiltonians |
| eigenvalues | sparse `eigsh` (shift-invert) | backward stable | $\approx O(N)$ per factorization | large sparse matrices, few eigenpairs near a target |

**Pitfall (from QM-01).** `scipy.linalg.eig_banded` with eigenvectors builds an $N\times N$ matrix internally and can be dramatically slower than
`eigsh`. Measure before trusting a "banded" label.

## 7. Visualization

The two central figures, the V-shaped error curve and runtime versus $N$, appear in §5.3 and §5.5. Here we add the stencil weights as a picture
of where "information" comes from.
""")

code(r'''
fig, ax = plt.subplots(figsize=(7, 3.2))
for i, (offs, lab) in enumerate([([-1, 0, 1], "3-point (order 2)"), ([-2, -1, 0, 1, 2], "5-point (order 4)"),
                                 ([-3, -2, -1, 0, 1, 2, 3], "7-point (order 6)")]):
    wts = np.array([float(w) for w in stencil_weights(offs, 2)])
    ax.bar(np.array(offs) + (i - 1) * 0.25, wts, width=0.25, label=lab)
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("offset $j$ (in units of $h$)")
ax.set_ylabel(r"weight $\times h^2$")
ax.set_title("Second-derivative stencils: wider stencils, higher order")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
''')

# >>> added: interactive laboratory
md(r"""
### 7.1 Interactive parameter laboratory: step size, stencil and noise

The error of a finite-difference derivative has a truncation part $\propto h^p$ and a noise part $\propto\epsilon/h^d$ ($d$ = derivative order). Four parameters
control their competition: the function, the stencil, the point $x_0$ and the noise level $\epsilon$ of the function values.

**Experiments:** (1) Raise the noise from $10^{-16}$ to $10^{-6}$ and watch the optimal step move. (2) Switch from the 3-point to the 5-point stencil: when does the higher order stop helping?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
import numpy as np
import matplotlib.pyplot as plt

def lab_derivative(func="sin(x)", x0=1.0, stencil="3-point", log10_noise=-16.0):
    fs = {"sin(x)": (np.sin, lambda x: -np.sin(x)), "exp(x)": (np.exp, np.exp),
          "1/(1+x^2)": (lambda x: 1 / (1 + x**2), lambda x: (6 * x**2 - 2) / (1 + x**2) ** 3)}
    f, d2 = fs[func]
    w = {"3-point": ([1, -2, 1], [-1, 0, 1], 2), "5-point": ([-1/12, 4/3, -5/2, 4/3, -1/12], [-2, -1, 0, 1, 2], 4)}[stencil]
    rng = np.random.default_rng(0)
    eps = max(10.0**log10_noise, np.finfo(float).eps)
    hs = np.logspace(-6, 0, 121)
    err = []
    for h in hs:
        vals = [f(x0 + k * h) + 10.0**log10_noise * rng.standard_normal() for k in w[1]]
        err.append(abs(np.dot(w[0], vals) / h**2 - d2(x0)) + 1e-18)
    err = np.array(err)
    ib = np.argmin(err)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(hs, err, lw=1)
    ax.loglog(hs, 4 * eps * abs(f(x0)) / hs**2, "k--", lw=0.8, label="noise $\\sim4\\epsilon|f|/h^2$")
    ax.loglog(hs, err[-20] * (hs / hs[-20]) ** w[2], "k:", lw=0.8, label=f"truncation $\\propto h^{w[2]}$")
    ax.plot(hs[ib], err[ib], "ro", label=f"best: h = {hs[ib]:.1e}, error {err[ib]:.1e}")
    ax.set(xlabel="$h$", ylabel="error of $f''(x_0)$", title=f"{func}, {stencil} stencil, noise $10^{{{log10_noise:.0f}}}$", ylim=(1e-13, 1e3))
    ax.legend(fontsize=8); plt.show()

try:
    import ipywidgets as widgets
    widgets.interact(lab_derivative, func=["sin(x)", "exp(x)", "1/(1+x^2)"], stencil=["3-point", "5-point"],
                     x0=widgets.FloatSlider(value=1.0, min=-3, max=3, step=0.1, continuous_update=False),
                     log10_noise=widgets.FloatSlider(value=-16, min=-16, max=-3, step=0.5, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_derivative()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Accuracy has two enemies.** Truncation error favours small $h$ and round-off error favours large $h$. The balance point depends on
the order of the method and on the derivative. For second derivatives in double precision it lies near $h\approx10^{-4}$, with at best
about 8 correct digits for the simplest stencil.

**Eigenvalues inherit both errors.** An FD Hamiltonian has eigenvalue errors $\propto h^p$ (truncation, verified in every notebook) plus about
$\epsilon\|\mathsf H\|\propto\epsilon/h^2$ (round-off). The latter explains why convergence plots in QM-01 flatten for very fine grids.

**Cost scales.** Choosing the right solver changes the feasible problem size by orders of magnitude. A 1D Schrödinger problem never
needs a dense matrix. In 2D/3D (3D-01, 3D-03) sparse methods are essential.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: the vibrational frequency of H$_2$ from noisy energies

**Problem.** Quantum-chemistry programs return a molecule's energy $E(R)$ at chosen bond lengths, with noise from the finite convergence threshold of the self-consistent iterations. To obtain the
vibrational wavenumber, one needs $k=E''(R_e)$ from finite differences and then $\tilde\nu=\frac1{2\pi c}\sqrt{k/\mu}$. *Which displacement $h$ should one use?*

**Model.** We stand in for the electronic-structure program with a Morse potential $E(R)=D_e(1-e^{-a(R-R_e)})^2$ for H$_2$ ($D_e=4.747$ eV, $a=1.9426$ Å$^{-1}$, $R_e=0.7414$ Å), whose exact
curvature is $k=2D_ea^2$. To the energies we add random noise of $10^{-8}$ Hartree, a typical convergence threshold. The spectroscopic value is $\omega_e=4401.2$ cm$^{-1}$ (Huber and Herzberg, 1979).

**Theory.** Minimizing $\frac{h^2}{12}E''''+\frac{\sqrt6\,\epsilon}{h^2}$ gives $h_\text{opt}=\big(12\sqrt6\,\epsilon/|E''''|\big)^{1/4}$, with $E''''(R_e)=14D_ea^4$ for the Morse potential.
""")

code(r'''
from scipy import constants as C

mu_H2 = 1.00782503 / 2 * C.atomic_mass                       # reduced mass of H2, kg
De_J, a_M, Re = 4.747 * C.e, 1.9426e10, 0.7414e-10            # Morse parameters (SI)
E_morse = lambda R: De_J * (1 - np.exp(-a_M * (R - Re))) ** 2
k_exact = 2 * De_J * a_M**2
to_cm = lambda k: np.sqrt(k / mu_H2) / (2 * np.pi * C.c * 100)
noise_J = 1e-8 * C.physical_constants["Hartree energy"][0]
E4 = 14 * De_J * a_M**4
h_opt = (12 * np.sqrt(6) * noise_J / E4) ** 0.25

rng_h2 = np.random.default_rng(1)
def nu_fd(h, n_rep=200):
    """Mean and spread of the wavenumber (cm^-1) from noisy 3-point differences."""
    vals = []
    for _ in range(n_rep):
        e = [E_morse(Re + s * h) + noise_J * rng_h2.standard_normal() for s in (-1, 0, 1)]
        vals.append(to_cm((e[0] - 2 * e[1] + e[2]) / h**2))
    return np.mean(vals), np.std(vals)

print(f"exact Morse frequency: {to_cm(k_exact):.2f} cm^-1  (experimental omega_e = 4401.2 cm^-1)")
print(f"predicted optimal displacement: h = {h_opt * 1e10:.4f} Angstrom")
print("  h (A)     mean nu (cm^-1)   spread    bias")
rw_h = {}
for hA in (0.001, 0.003, h_opt * 1e10, 0.02, 0.05, 0.1):
    m, sd = nu_fd(hA * 1e-10); rw_h[hA] = (m, sd)
    print(f"{hA:8.4f}   {m:12.2f}     {sd:7.2f}   {m - to_cm(k_exact):+7.2f}")
rw_total = {hA: np.hypot(m - to_cm(k_exact), sd) for hA, (m, sd) in rw_h.items()}
rw_best = min(rw_total, key=rw_total.get)
print(f"smallest total error at h = {rw_best:.4f} A")
''')

md(r"""
**Conclusion.** Too small a step amplifies the $10^{-8}$ Hartree noise into errors of tens of cm$^{-1}$; too large a step adds a truncation bias (about $+48$ cm$^{-1}$ at $0.1$ Å). The predicted optimum of
$\approx0.01$ Å keeps the error at the level of a wavenumber. That is why quantum-chemistry codes use displacements of about 0.005–0.01 Å for numerical Hessians: the same $h\sim\epsilon^{1/4}$ law as in §5, with an application.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does $(1-\cos x)/x^2$ fail for small $x$ while $2\sin^2(x/2)/x^2$ works? Find another formula in physics with the same problem.
2. Explain why the left branch of the V-curve is noisy while the right branch is smooth.

### B. Guided mathematical exercises
3. Derive the 5-point stencil for $f''$ and its error term $-\frac{h^4}{90}f^{(6)}$ by hand, and check with `stencil_weights` and `leading_error`.
4. Derive $h_\text{opt}$ and $E_\text{min}$ for a $k$-th derivative stencil of order $p$, and evaluate them for the 5-point formula.

### C. Programming exercises
5. Vectorize a double loop that builds the matrix $A_{ij} = e^{-|i-j|}$, using broadcasting, and time both versions for $N=2000$.
6. Write a function that returns the FD second-derivative matrix of any even order as a sparse matrix, using `stencil_weights`.

### D. Numerical investigation
7. Find $h_\text{opt}$ experimentally for the central *first* derivative and compare with $\epsilon^{1/3}$.
8. Measure the eigenvalue error of the box Hamiltonian for $N$ up to $10^6$ with `eigsh`. Where does the round-off floor appear?

### E. Independent problem
9. **Complex-step derivative.** Show that $f'(x)\approx\operatorname{Im}f(x+ih)/h$ has no subtractive cancellation, and demonstrate that it reaches machine precision for $h=10^{-20}$.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the V-curve of §5.3 for $f(x)=e^x$ at $x_0=0$ and verify the predicted $h_\text{opt}$ and $E_\text{min}$ for all three stencils.

### Level 2 — Independent investigation: single versus double precision
Repeat §5.3 and the eigenvalue calculation of §5.5 in `float32`. Predict $h_\text{opt}$ and $E_\text{min}$ from $\epsilon_{32}=2^{-23}$ before computing.
At which grid size does a float32 particle-in-a-box calculation stop improving? Discuss when single precision is acceptable (GPUs, large-scale codes).

### Level 3 — Open question: the cheapest route to a target accuracy
*Hypothesis:* "To compute the ground-state energy of a smooth 1D potential to $10^{-10}$, a fourth-order method on a coarse grid is always cheaper
than Richardson-extrapolated second-order FD."

Design a fair benchmark (time to solution versus target accuracy) for FD2, FD2 + Richardson, FD4, matrix Numerov (QM-02) and a spectral basis (QM-03),
using the harmonic and the Gaussian potentials. Test the hypothesis and identify where round-off limits each method.
""")

md(r"""
## 11. References

### Foundational
1. M. Newman, *Computational Physics*, CreateSpace (2013), ch. 5 (numerical derivatives, round-off error).
2. R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations*, SIAM (2007), ch. 1.
3. L. N. Trefethen and D. Bau, *Numerical Linear Algebra*, SIAM (1997), lectures 24–27 (eigenvalue problems).

### Further reading (optional)
4. D. Goldberg, "What every computer scientist should know about floating-point arithmetic", *ACM Comput. Surv.* **23**, 5 (1991).
5. N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM (2002).
6. B. Fornberg, "Generation of finite difference formulas on arbitrarily spaced grids", *Math. Comp.* **51**, 699 (1988).
""")

self_test_cell(B, r'''
checks["real problem: H2 frequency from noisy energies, optimal h near 0.01 A"] = abs(to_cm(k_exact) - 4401.2) < 10 and 0.5 < rw_best / (h_opt * 1e10) < 2 and rw_total[rw_best] < 3  # added: real-world
checks["machine epsilon"] = (1 + eps / 2 == 1) and (1 + eps != 1)
checks["5-point weights exact"] = w5 == [smp.Rational(-1, 12), smp.Rational(4, 3), smp.Rational(-5, 2), smp.Rational(4, 3), smp.Rational(-1, 12)]
checks["vectorized = loop"] = bool(same)
checks["orders 1, 2, 2, 4"] = (abs(orders["forward 1st (p=1)"] - 1) < 0.05 and abs(orders["central 1st (p=2)"] - 2) < 0.05
                              and abs(orders["central 2nd (p=2)"] - 2) < 0.05 and abs(orders["5-point 2nd (p=4)"] - 4) < 0.1)
checks["h_opt ~ eps^(1/4), E_min ~ sqrt(eps)"] = 0.1 < h_opt_c / eps**0.25 < 10 and 0.01 < e_min_c / eps**0.5 < 100
checks["Richardson order 4"] = abs(p_R - 4) < 0.1
checks["solvers agree (1e-10 relative) and match exact discrete eigenvalues"] = solver_dev < 1e-6 and mutual < 1e-10
checks["Weyl bound"] = bool(shift <= bound)
''')

OUTPUT = B.save("notebooks/01_foundations/QM-00_numerical_toolkit_primer.ipynb")
