"""Builder for QM-04: Anharmonic Oscillator."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("QM-04", "Anharmonic Oscillator", module=1, week=2)
md, code = B.md, B.code

header(B, [
    ("Physical problem", r"The quartic oscillator $V(x)=\tfrac12 m\omega^2x^2+\lambda x^4$ and the pure quartic potential"),
    ("Analytical methods", "Ladder-operator matrix elements, Rayleigh–Schrödinger perturbation theory, scaling arguments"),
    ("Numerical methods", "Oscillator-basis diagonalization with an optimized basis · perturbation theory to high order by matrix recursion · finite-difference cross-check"),
    ("Prerequisites", "QM-03 (ladder operators, oscillator basis, variational method)"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, runs in well under a minute"),
], ["Matrix elements of $x^4$ from ladder operators", "Basis diagonalization and the choice of basis frequency",
    "Perturbation theory: first and second order", "Perturbation theory to high order: an asymptotic series",
    "Finite-difference cross-check"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Compute** matrix elements of polynomial perturbations ($x^3$, $x^4$) in the oscillator basis from ladder operators, and verify them independently.
2. **Diagonalize** the anharmonic Hamiltonian in a truncated basis and accelerate convergence by choosing the basis frequency variationally.
3. **Derive** first- and second-order perturbative energies, $E_n = \hbar\omega(n+\tfrac12) + \tfrac34\lambda(2n^2+2n+1)\ell^4 - \tfrac{\lambda^2\ell^8}{8\hbar\omega}(34n^3+51n^2+59n+21)+\dots$
4. **Generate** perturbation coefficients to high order numerically, and demonstrate that the series is **divergent but asymptotic**.
5. **Determine** the optimal truncation order of an asymptotic series and the regime of validity of perturbation theory.
6. **Use** scaling arguments to obtain the $\lambda^{1/3}$ behaviour of strongly anharmonic systems and the $n^{4/3}$ growth of quartic levels.
""")

md(r"""
## 2. Physical background

Real potentials are never exactly harmonic. The vibrational levels of a molecule are not equally spaced, crystals
expand thermally, and an ion in a trap experiences small higher-order terms. Expanding a symmetric potential
around its minimum gives

$$
V(x) = \tfrac12 m\omega^2x^2 + \lambda x^4 + \dots
$$

The quartic oscillator is the textbook testing ground for approximation methods. It also has a famous place in the
history of physics: Bender and Wu (1969) showed that its perturbation series in $\lambda$ **diverges for every
$\lambda\neq0$**, because its coefficients grow factorially. The same structure appears in quantum field theory
(the $\phi^4$ theory is the field-theoretic version of this model), where perturbation series are also asymptotic.

The quartic oscillator has no closed-form solution. The exact diagonalization developed here provides the reference
against which perturbation theory, variational estimates and WKB (AP-03) can be measured.

**Questions investigated**

1. How efficiently can the spectrum be computed for weak and strong anharmonicity?
2. How good is low-order perturbation theory, and what happens at high order?
3. How do the levels behave in the strong-coupling limit $\lambda\to\infty$?
""")

md(r"""
## 3. Mathematical formulation

$$
\hat H = \frac{\hat p^2}{2m} + \frac12 m\omega^2\hat x^2 + \lambda\hat x^4 \equiv \hat H_0 + \lambda\hat x^4,\qquad \lambda\ge0 .
$$

For $\lambda>0$ the potential is confining, the spectrum is discrete and non-degenerate, and parity is conserved.

**Units.** $\hbar = m = \omega = 1$ (lengths in $\ell=\sqrt{\hbar/m\omega}$, energies in $\hbar\omega$). The coupling
$\lambda$ is then measured in units of $\hbar\omega/\ell^4$, and the dimensionless anharmonicity is
$g = \lambda\ell^4/\hbar\omega = \lambda$ in code.

| Symbol | Meaning | Value in code |
|---|---|---|
| $\lambda$ | quartic coupling | `LAM = 0.1` (default), scanned |
| $|n\rangle$ | eigenstates of $\hat H_0$ (frequency $\omega$) | — |
| $\Omega$ | basis frequency used for diagonalization | optimized |
| $N$ | basis size | varies |
| $E_n^{(k)}$ | $k$-th order perturbative correction | — |
""")

code(STANDARD_IMPORTS + r'''
from math import gamma, factorial
from scipy.optimize import minimize_scalar

HBAR = MASS = OMEGA = 1.0
LAM = 0.1
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Matrix elements of $\hat x^4$

With $\hat x = \frac{\ell}{\sqrt2}(\hat a + \hat a^\dagger)$, $\hat x^4$ contains all 16 orderings of four ladder
operators. Only terms with equal numbers of $\hat a$ and $\hat a^\dagger$ contribute to the diagonal, and a term with
$k$ more raising than lowering operators connects $|n\rangle$ to $|n+2k'\rangle$. Collecting terms (and verifying with
SymPy below):

$$
\begin{aligned}
\langle n|\hat x^4|n\rangle &= \frac{\ell^4}{4}\big(6n^2+6n+3\big),\\
\langle n+2|\hat x^4|n\rangle &= \frac{\ell^4}{2}\,(2n+3)\sqrt{(n+1)(n+2)},\\
\langle n+4|\hat x^4|n\rangle &= \frac{\ell^4}{4}\sqrt{(n+1)(n+2)(n+3)(n+4)} .
\end{aligned}
$$

The matrix is **banded** (bandwidth 4) and couples only states of equal parity.

### 4.2 First-order perturbation theory

$$
E_n^{(1)} = \lambda\langle n|\hat x^4|n\rangle = \frac{3\lambda\ell^4}{4}\,(2n^2+2n+1).
$$

The correction grows like $n^2$, while the unperturbed level spacing stays constant. So **for any fixed $\lambda$,
perturbation theory fails for sufficiently high $n$**. The relevant small parameter is $\lambda n\,\ell^4/\hbar\omega$,
not $\lambda$ alone.

### 4.3 Second-order perturbation theory

$$
E_n^{(2)} = -\lambda^2\sum_{k\neq n}\frac{|\langle k|\hat x^4|n\rangle|^2}{(k-n)\hbar\omega},
$$

with only $k = n\pm2, n\pm4$ contributing. For $n=0$:
$|\langle2|\hat x^4|0\rangle|^2 = \tfrac92\ell^8$ and $|\langle4|\hat x^4|0\rangle|^2 = \tfrac32\ell^8$, so

$$
E_0^{(2)} = -\frac{\lambda^2\ell^8}{\hbar\omega}\Big(\frac{9/2}{2} + \frac{3/2}{4}\Big) = -\frac{21}{8}\frac{\lambda^2\ell^8}{\hbar\omega},
$$

and in general (Exercise 4) $E_n^{(2)} = -\frac{\lambda^2\ell^8}{8\hbar\omega}(34n^3 + 51n^2 + 59n + 21)$. Second-order
corrections are always negative for the ground state, since they lower the energy by mixing in higher states.

### 4.4 Why the series cannot converge (Dyson's argument)

If $E_0(\lambda)$ were analytic at $\lambda = 0$, it would also be analytic for small **negative** $\lambda$. But for
$\lambda<0$ the potential $\tfrac12x^2 - |\lambda|x^4$ is unbounded from below, and the "ground state" can tunnel out.
It becomes a resonance with a complex energy whose imaginary part behaves like $e^{-\text{const}/|\lambda|}$, and the
function has an essential singularity at $\lambda=0$. The radius of convergence of the Taylor series is therefore
**zero**: the coefficients must grow faster than any geometric sequence. Bender and Wu (1969) found

$$
E_0^{(k)} \sim (-1)^{k+1}\frac{\sqrt6}{\pi^{3/2}}\,3^k\,\Gamma\big(k+\tfrac12\big)\qquad(k\to\infty).
$$

### 4.5 Scaling and the strong-coupling limit

Rescaling $x = \lambda^{-1/6}y$ in $\hat H = \frac{p^2}{2} + \lambda x^4$ (pure quartic) gives
$\hat H = \lambda^{1/3}\big(\frac{p_y^2}{2} + y^4\big)$. Hence **$E_n = \lambda^{1/3}\epsilon_n$** exactly, where
$\epsilon_n$ are the levels of $\frac{p^2}{2}+y^4$. For the full model, $E_n\approx\lambda^{1/3}\epsilon_n$ as
$\lambda\to\infty$. A Bohr–Sommerfeld estimate (AP-03) gives $\epsilon_n\propto(n+\tfrac12)^{4/3}$ for large $n$.
""")

code(r'''
xs = smp.symbols("x", real=True)
# Symbolic check of the x^4 matrix elements using exact Hermite functions (hbar = m = omega = 1).
def psi_sym(n):
    return smp.hermite(n, xs) * smp.exp(-xs**2 / 2) / smp.sqrt(2**n * smp.factorial(n) * smp.sqrt(smp.pi))

def x4_formula(m, n):
    if m == n:
        return smp.Rational(6 * n**2 + 6 * n + 3, 4)
    if m == n + 2:
        return smp.Rational(2 * n + 3, 2) * smp.sqrt((n + 1) * (n + 2))
    if m == n + 4:
        return smp.sqrt((n + 1) * (n + 2) * (n + 3) * (n + 4)) / 4
    if n > m:
        return x4_formula(n, m)
    return 0

for n in range(0, 5):
    for m in range(n, n + 7):
        val = smp.integrate(psi_sym(m) * xs**4 * psi_sym(n), (xs, -smp.oo, smp.oo))
        assert smp.simplify(val - x4_formula(m, n)) == 0, (m, n)
print("x^4 matrix elements verified symbolically for n <= 4, m <= n + 6.")
''')

# ---------------------------------------------------------------------------
md(r"""
## 5. Numerical methods

### 5.1 Matrix elements of $x^4$ from ladder operators

In code we use the closed-form bands derived above. As an *independent* check we also compute
$\mathsf X^4$ by multiplying position matrices in a basis that is **4 states larger** and then truncating. The
intermediate states $|n\pm1\rangle,\ |n\pm2\rangle$ then lie inside the larger basis, so the product equals the exact
projection (compare the pitfall in QM-03 §5.3.3). We allow a general basis frequency $\Omega$, with
$\ell_\Omega = \sqrt{\hbar/m\Omega}$; the matrix elements scale as $\ell_\Omega^4$.
""")

code(r'''
def x_matrix(N, Omega=1.0):
    """Truncated position matrix <m|x|n> in the oscillator basis of frequency Omega."""
    n = np.arange(1, N)
    return np.sqrt(HBAR / (2 * MASS * Omega)) * (np.diag(np.sqrt(n), 1) + np.diag(np.sqrt(n), -1))


def symmetric_bands(N, bands):
    """N x N symmetric matrix from {offset k: values f(n) for n = 0..N-1-k}; empty bands are skipped."""
    M = np.zeros((N, N))
    n = np.arange(N)
    for k, f in bands.items():
        if N > k:
            vals = f(n[: N - k])
            M += np.diag(vals, k)
            if k:
                M += np.diag(vals, -k)
    return M


def x2_matrix(N, Omega=1.0):
    """Exact projection <m|x^2|n>."""
    return HBAR / (2 * MASS * Omega) * symmetric_bands(N, {0: lambda n: 2 * n + 1.0,
                                                          2: lambda n: np.sqrt((n + 1.0) * (n + 2))})


def p2_matrix(N, Omega=1.0):
    """Exact projection <m|p^2|n>."""
    return HBAR * MASS * Omega / 2 * symmetric_bands(N, {0: lambda n: 2 * n + 1.0,
                                                        2: lambda n: -np.sqrt((n + 1.0) * (n + 2))})


def x4_matrix(N, Omega=1.0):
    """Exact projection <m|x^4|n> from the closed-form bands."""
    l4 = (HBAR / (MASS * Omega))**2
    return l4 * symmetric_bands(N, {
        0: lambda n: (6 * n**2 + 6 * n + 3) / 4.0,
        2: lambda n: (2 * n + 3) / 2.0 * np.sqrt((n + 1.0) * (n + 2)),
        4: lambda n: np.sqrt((n + 1.0) * (n + 2) * (n + 3) * (n + 4)) / 4.0,
    })


# Independent check: product of position matrices in an enlarged basis, then truncated.
for Om in [1.0, 0.7]:
    N = 30
    X_big = x_matrix(N + 4, Om)
    assert np.allclose(np.linalg.matrix_power(X_big, 4)[:N, :N], x4_matrix(N, Om), atol=1e-10)
    assert np.allclose((X_big @ X_big)[:N, :N], x2_matrix(N, Om), atol=1e-12)
print("closed-form x^4 bands agree with the enlarged-basis product X^4.")
''')

md(r"""
### 5.2 Basis diagonalization and the choice of basis frequency

#### 5.2.1 Hamiltonian matrix

In the basis of frequency $\Omega$ (the Rayleigh–Ritz method of QM-03),

$$
\mathsf H = \frac{1}{2m}\mathsf P^2_\Omega + \frac12m\omega^2\mathsf X^2_\Omega + \lambda\mathsf X^4_\Omega ,
$$

a real symmetric matrix with bandwidth 4. Its eigenvalues are variational upper bounds that decrease monotonically
with $N$.

#### 5.2.2 Choosing $\Omega$

The quartic term squeezes the wavefunction: the true ground state is narrower than the $\omega$-oscillator ground
state. A basis built from functions of the *right width* converges much faster. A natural choice is the $\Omega$ that
minimizes the energy of the **one-function** trial state $|0_\Omega\rangle$, i.e. a Gaussian variational calculation:

$$
E(\Omega) = \langle0_\Omega|\hat H|0_\Omega\rangle = \frac{\hbar\Omega}{4} + \frac{\hbar\omega^2}{4\Omega} + \frac{3\lambda\hbar^2}{4m^2\Omega^2}.
$$

Setting $dE/d\Omega = 0$ gives the cubic equation $\Omega^3 - \omega^2\Omega - 6\lambda\hbar/m^2 = 0$.
""")

code(r'''
def H_matrix(N, lam=LAM, Omega=1.0):
    """Anharmonic Hamiltonian in the oscillator basis of frequency Omega."""
    return p2_matrix(N, Omega) / (2 * MASS) + 0.5 * MASS * OMEGA**2 * x2_matrix(N, Omega) + lam * x4_matrix(N, Omega)


def basis_levels(N, k, lam=LAM, Omega=1.0):
    return sla.eigh(H_matrix(N, lam, Omega), eigvals_only=True, subset_by_index=[0, k - 1])


def optimal_Omega(lam, omega=OMEGA):
    """Gaussian-variational basis frequency: largest real root of Omega^3 - omega^2 Omega - 6 lam = 0."""
    roots = np.roots([1.0, 0.0, -omega**2, -6.0 * lam * HBAR / MASS**2])
    return float(np.max(roots[np.abs(roots.imag) < 1e-12].real))


# Gaussian-variational energy as a check of the formula
E_gauss = lambda Om, lam: HBAR * Om / 4 + HBAR * OMEGA**2 / (4 * Om) + 3 * lam * HBAR**2 / (4 * MASS**2 * Om**2)
for lam in [0.1, 1.0, 10.0]:
    Om_opt = optimal_Omega(lam)
    res = minimize_scalar(lambda Om: E_gauss(Om, lam), bounds=(0.1, 20), method="bounded", options={"xatol": 1e-12})
    assert abs(res.x - Om_opt) < 1e-6
    assert np.isclose(E_gauss(Om_opt, lam), basis_levels(1, 1, lam, Om_opt)[0])
    print(f"lambda = {lam:5}: Omega_opt = {Om_opt:.5f}, Gaussian variational E0 = {E_gauss(Om_opt, lam):.6f}")

# Reference values: converged diagonalization (N = 150, optimal Omega), checked against N = 120.
# (Agreement is limited by round-off ~ eps * ||H||, which grows like lambda N^2.)
lam_ref = [0.1, 1.0, 10.0]
E_ref = {lam: basis_levels(150, 6, lam, optimal_Omega(lam)) for lam in lam_ref}
for lam in lam_ref:
    check = basis_levels(120, 6, lam, optimal_Omega(lam))
    assert np.max(np.abs(check - E_ref[lam])) < 1e-10, "reference not converged"
    print(f"lambda = {lam:5}: E_0..E_5 = {np.array2string(E_ref[lam], precision=10)}")
''')

code(r'''
N_list = np.arange(4, 81, 4)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
conv = {}
for ax, lam in zip(axes, lam_ref):
    for Om, style in [(1.0, "o-"), (optimal_Omega(lam), "s-")]:
        errs = np.array([max(basis_levels(N, 1, lam, Om)[0] - E_ref[lam][0], 1e-16) for N in N_list])
        ax.semilogy(N_list, errs, style, ms=3, label=fr"$\Omega = {Om:.2f}$" + (" (optimal)" if Om != 1.0 else r" $=\omega$"))
        conv[(lam, round(Om, 3))] = errs
    ax.set_title(fr"$\lambda = {lam}$")
    ax.set_xlabel("basis size $N$")
    ax.legend(fontsize=9)
axes[0].set_ylabel(r"$E_0^{(N)} - E_0$")
plt.suptitle("Basis convergence: adapting the basis width matters more and more as $\\lambda$ grows", y=1.03)
plt.tight_layout()
plt.show()

N_needed = {}
for lam in lam_ref:
    for Om in [1.0, optimal_Omega(lam)]:
        errs = conv[(lam, round(Om, 3))]
        idx = np.argmax(errs < 1e-10) if np.any(errs < 1e-10) else None
        N_needed[(lam, round(Om, 2))] = int(N_list[idx]) if idx is not None else None
print("basis size needed for 1e-10 (None = not reached with N <= 80):", N_needed)
assert N_needed[(10.0, round(optimal_Omega(10.0), 2))] is not None
''')

md(r"""
For weak coupling the unadapted basis $\Omega=\omega$ works well. For $\lambda = 10$ it needs many more functions than
the optimized basis. A single-parameter variational calculation thus determines the best *representation* for an
accurate many-parameter calculation, a strategy used throughout computational physics (e.g. optimized Gaussian basis
sets in quantum chemistry, 3D-03).
""")

md(r"""
### 5.3 Perturbation theory: first and second order

We compare the perturbative energies $E_n^{\text{PT}(k)} = \sum_{j\le k}\lambda^jE_n^{(j)}$ with exact diagonalization.
The error of a $k$-th order result should scale as $\lambda^{k+1}$ for small $\lambda$, which we verify.
""")

code(r'''
def E_pt(n, lam, order):
    """Perturbative energy to first or second order (hbar = m = omega = 1)."""
    n = np.asarray(n, dtype=float)
    E = n + 0.5
    if order >= 1:
        E = E + 0.75 * lam * (2 * n**2 + 2 * n + 1)
    if order >= 2:
        E = E - lam**2 / 8 * (34 * n**3 + 51 * n**2 + 59 * n + 21)
    return E


# Verify the general second-order formula against the explicit sum over intermediate states.
V4 = x4_matrix(60)
for n in range(6):
    s2 = -sum(V4[k, n]**2 / (k - n) for k in range(60) if k != n)
    assert np.isclose(s2, -(34 * n**3 + 51 * n**2 + 59 * n + 21) / 8)
print("Second-order formula verified for n = 0..5.")

lams = np.logspace(-4, -1, 7)
exact0 = np.array([basis_levels(80, 1, l, optimal_Omega(l))[0] for l in lams])
err1 = np.abs(E_pt(0, lams, 1) - exact0)
err2 = np.abs(E_pt(0, lams, 2) - exact0)
slope1 = np.polyfit(np.log(lams[:4]), np.log(err1[:4]), 1)[0]
slope2 = np.polyfit(np.log(lams[:4]), np.log(err2[:4]), 1)[0]
print(f"error of 1st-order PT ~ lambda^{slope1:.3f} (expected 2)")
print(f"error of 2nd-order PT ~ lambda^{slope2:.3f} (expected 3)")
assert abs(slope1 - 2) < 0.05 and abs(slope2 - 3) < 0.05

print(f"\nlambda = {LAM}:  n   exact          PT1           PT2           rel.err PT2")
for n in range(6):
    ex = E_ref[LAM][n]
    print(f"            {n}   {ex:.8f}   {E_pt(n, LAM, 1):.8f}   {E_pt(n, LAM, 2):.8f}   {(E_pt(n, LAM, 2) - ex) / ex:+.2e}")
''')

md(r"""
At $\lambda = 0.1$ second-order PT is accurate to about 2 % for the ground state, but its error grows rapidly with $n$,
as predicted by the $\lambda n$ criterion.

### 5.4 Perturbation theory to high order: an asymptotic series

#### 5.4.1 Matrix recursion

Write $\hat H = \hat H_0 + \lambda\hat V$ and expand $|\psi\rangle = \sum_k\lambda^k|\psi^{(k)}\rangle$,
$E = \sum_k\lambda^kE^{(k)}$, with *intermediate normalization* $\langle n|\psi^{(k)}\rangle = \delta_{k0}$. Collecting
powers of $\lambda$ in $(\hat H_0 - E^{(0)})|\psi\rangle = (E - E^{(0)} - \lambda\hat V)|\psi\rangle$ gives, for $k\ge1$,

$$
E^{(k)} = \langle n|\hat V|\psi^{(k-1)}\rangle,\qquad
|\psi^{(k)}\rangle = \hat R\Big[-\hat V|\psi^{(k-1)}\rangle + \sum_{j=1}^{k}E^{(j)}|\psi^{(k-j)}\rangle\Big],
$$

with the reduced resolvent $\hat R = \sum_{m\neq n}\frac{|m\rangle\langle m|}{E_m^{(0)} - E_n^{(0)}}$. In the oscillator
basis everything is a small matrix–vector product. Since $\hat V = \hat x^4$ raises $n$ by at most 4 per order, a basis
of size $4K + n + 1$ gives the first $K$ coefficients **exactly** (up to round-off). This is how Bender and Wu computed
their coefficients, by hand-derived recursions.
""")

code(r'''
def rs_coefficients(n, K):
    """Rayleigh-Schroedinger coefficients E_n^(0..K) for V = x^4, exact in a basis of size 4K + n + 5."""
    N = 4 * K + n + 5
    V = x4_matrix(N)
    E0 = np.arange(N) + 0.5
    R = np.zeros(N)
    mask = np.arange(N) != n
    R[mask] = 1.0 / (E0[mask] - E0[n])
    psi = [np.eye(N)[n]]
    E = [E0[n]]
    for k in range(1, K + 1):
        E.append(V[n] @ psi[k - 1])
        rhs = -V @ psi[k - 1] + sum(E[j] * psi[k - j] for j in range(1, k + 1))
        psi.append(R * rhs)
    return np.array(E)


K = 25
c0 = rs_coefficients(0, K)
known = [0.5, 3 / 4, -21 / 8, 333 / 16, -30885 / 128, 916731 / 256]       # Bender & Wu (1969)
print("first coefficients:", np.array2string(c0[:6], precision=8))
assert np.allclose(c0[:6], known, rtol=1e-12)

ks = np.arange(1, K + 1)
asym = np.array([(-1)**(k + 1) * np.sqrt(6) / np.pi**1.5 * 3.0**k * gamma(k + 0.5) for k in ks])
ratio = c0[1:] / asym
print(f"{'k':>3} {'E_0^(k)':>14} {'asymptotic':>14} {'ratio':>8}")
for k in [1, 2, 5, 10, 15, 20, 25]:
    print(f"{k:>3} {c0[k]:>14.5e} {asym[k-1]:>14.5e} {ratio[k-1]:>8.4f}")
assert np.all(np.sign(c0[1:]) == np.sign(asym)) and ratio[-1] > 0.9 and np.all(np.diff(ratio[4:]) > 0)
''')

md(r"""
The computed coefficients reproduce the known rational values and approach the Bender–Wu asymptotic formula
(the ratio tends to 1, with $O(1/k)$ corrections). The coefficients grow **factorially**: $E^{(25)}_0$ exceeds $10^{35}$.

#### 5.4.2 Optimal truncation

For an asymptotic series the partial sums first approach the exact value and then diverge. The terms
$|E^{(k)}\lambda^k|\sim 3^k\Gamma(k+\tfrac12)\lambda^k$ are smallest near $k^\star\approx 1/(3\lambda)$, and truncating
there gives an error of the order of the smallest term, roughly $e^{-1/(3\lambda)}$. **Perturbation theory can
therefore never be more accurate than this limit**, however many orders are computed.
""")

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
best = {}
for lam, mk in [(0.02, "o-"), (0.05, "s-"), (0.1, "^-")]:
    ex = basis_levels(120, 1, lam, optimal_Omega(lam))[0]
    partial = np.cumsum(c0 * lam**np.arange(K + 1))
    err = np.abs(partial - ex)
    axes[0].semilogy(np.arange(K + 1), err, mk, ms=3, label=fr"$\lambda={lam}$")
    k_best = int(np.argmin(err))
    best[lam] = (k_best, err[k_best])
    axes[0].plot(k_best, err[k_best], "k*", ms=10)
axes[0].set_xlabel("truncation order $k$")
axes[0].set_ylabel("|partial sum - exact|")
axes[0].set_title("Asymptotic series: errors first fall, then grow")
axes[0].legend()

lam_scan = np.linspace(0.005, 0.12, 40)
best_err = []
for lam in lam_scan:
    ex = basis_levels(120, 1, lam, optimal_Omega(lam))[0]
    best_err.append(np.min(np.abs(np.cumsum(c0 * lam**np.arange(K + 1)) - ex)))
axes[1].semilogy(1 / lam_scan, best_err, "o", ms=3, label="best achievable PT error")
axes[1].semilogy(1 / lam_scan, np.exp(-1 / (3 * lam_scan)), "k--", label=r"$e^{-1/(3\lambda)}$")
axes[1].set_xlabel(r"$1/\lambda$")
axes[1].set_title("Optimal truncation error vs. coupling")
axes[1].legend()
plt.tight_layout()
plt.show()
for lam, (k, e) in best.items():
    print(f"lambda = {lam}: optimal order k* = {k:2d} (1/(3 lambda) = {1/(3*lam):.1f}), error {e:.1e}")
slope_opt = np.polyfit(1 / lam_scan[lam_scan > 0.03], np.log(np.array(best_err)[lam_scan > 0.03]), 1)[0]
print(f"fitted exponent of the optimal error: {slope_opt:.3f} per unit of 1/lambda (expected about -1/3)")
assert -0.45 < slope_opt < -0.25
''')

md(r"""
### 5.5 Finite-difference cross-check

An independent method protects against systematic errors in the matrix elements. FD needs no matrix elements at all,
only $V(x)$ on a grid. We extrapolate two grids with Richardson extrapolation (QM-01) and compare.
""")

code(r'''
def fd_levels(N, k, lam, X=8.0):
    h = 2 * X / (N + 1)
    x = -X + h * np.arange(1, N + 1)
    t = 1 / (2 * h**2)
    H = sp.diags([-t * np.ones(N - 1), 2 * t + 0.5 * x**2 + lam * x**4, -t * np.ones(N - 1)], [-1, 0, 1], format="csc")
    return np.sort(spla.eigsh(H, k=k, sigma=0, which="LM", return_eigenvectors=False))


for lam in lam_ref:
    X = 8.0 if lam < 1 else 5.0
    Ec, Ef = fd_levels(2047, 6, lam, X), fd_levels(4095, 6, lam, X)
    E_rich = (4 * Ef - Ec) / 3
    dev = np.max(np.abs(E_rich - E_ref[lam]))
    print(f"lambda = {lam:5}: max |FD (Richardson) - basis| = {dev:.2e}")
    assert dev < 1e-7
''')

# ---------------------------------------------------------------------------
md(r"""
## 6. Comparison of numerical methods

Accuracy and cost for the lowest six levels at three couplings.
""")

code(r'''
def timed(fn, repeats=3):
    best_t = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best_t = min(best_t, time.perf_counter() - t0)
    return best_t, out


print(f"{'lambda':>7} {'method':<30} {'max |error|, n<6':>18} {'time [s]':>10}")
summary = {}
for lam in lam_ref:
    entries = [
        ("basis N=40, Omega = omega", lambda: basis_levels(40, 6, lam, 1.0)),
        ("basis N=40, Omega optimal", lambda: basis_levels(40, 6, lam, optimal_Omega(lam))),
        ("FD N=4095", lambda: fd_levels(4095, 6, lam, 8.0 if lam < 1 else 5.0)),
        ("PT, 2nd order", lambda: E_pt(np.arange(6), lam, 2)),
    ]
    for name, fn in entries:
        t, out = timed(fn)
        err = np.max(np.abs(out - E_ref[lam]))
        summary[(lam, name)] = err
        print(f"{lam:>7} {name:<30} {err:>18.2e} {t:>10.4f}")
assert summary[(10.0, "basis N=40, Omega optimal")] < 1e-8 and summary[(10.0, "PT, 2nd order")] > 1
''')

md(r"""
| Criterion | Basis ($\Omega=\omega$) | Basis (optimized $\Omega$) | Finite differences | Perturbation theory |
|---|---|---|---|---|
| Accuracy | exponential, rate degrades with $\lambda$ | exponential, robust for all $\lambda$ | $O(h^2)$ (Richardson: $O(h^4)$) | limited by divergence: $\gtrsim e^{-1/3\lambda}$ |
| Cost | $N\sim40$–$200$ dense | $N\sim 30$–$40$ | $N\sim10^3$–$10^4$ sparse | negligible (closed form) |
| Requires | matrix elements of $V$ | matrix elements + one variational step | only $V(x)$ | matrix elements, small $\lambda n$ |
| Insight | spectrum, eigenvectors | spectrum, eigenvectors | wavefunctions on a grid | analytic $\lambda$-dependence |
| Fails when | strong coupling, small basis | potential not polynomial (use quadrature) | very high precision needed | $\lambda n\gtrsim0.1$ |

**Conclusions**

1. Exact diagonalization in a well-chosen basis is the method of choice for polynomial potentials: machine precision with $N\approx40$.
2. Low-order perturbation theory is valuable for analytic insight at weak coupling, but its validity depends on $\lambda n$, and the series is fundamentally divergent.
3. Independent cross-checks (FD vs. basis) are essential when matrix elements are derived by hand.
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Visualization

### 7.1 Levels versus coupling
""")

code(r'''
lam_plot = np.linspace(0, 1.0, 60)
levels = np.array([basis_levels(80, 6, l, optimal_Omega(l)) for l in lam_plot])
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for n in range(6):
    line, = ax.plot(lam_plot, levels[:, n], lw=2, label=f"$n={n}$")
    ax.plot(lam_plot, E_pt(n, lam_plot, 1), ":", color=line.get_color(), lw=1)
    ax.plot(lam_plot, E_pt(n, lam_plot, 2), "--", color=line.get_color(), lw=1)
ax.set_ylim(0, 16)
ax.set_xlabel(r"$\lambda$  [$\hbar\omega/\ell^4$]")
ax.set_ylabel(r"$E_n$  [$\hbar\omega$]")
ax.set_title("Exact (solid), 1st-order PT (dotted), 2nd-order PT (dashed)")
ax.legend(ncol=3, fontsize=9)
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 Wavefunctions and the strong-coupling scaling
""")

code(r'''
def hermite_functions(n_max, x, ell=1.0):
    xi = np.asarray(x) / ell
    psi = np.zeros((n_max + 1, xi.size))
    psi[0] = np.pi**-0.25 / np.sqrt(ell) * np.exp(-xi**2 / 2)
    if n_max >= 1:
        psi[1] = np.sqrt(2.0) * xi * psi[0]
    for n in range(1, n_max):
        psi[n + 1] = np.sqrt(2.0 / (n + 1)) * xi * psi[n] - np.sqrt(n / (n + 1)) * psi[n - 1]
    return psi


fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
xx = np.linspace(-3.5, 3.5, 600)
for lam, ls in [(0.0, "-"), (1.0, "--"), (10.0, ":")]:
    Om = optimal_Omega(lam) if lam > 0 else 1.0
    E, C = np.linalg.eigh(H_matrix(60, lam, Om))
    phi = hermite_functions(59, xx, ell=1 / np.sqrt(Om))
    psi0 = C[:, 0] @ phi
    axes[0].plot(xx, np.abs(psi0)**2, ls, lw=2, label=fr"$\lambda={lam}$, $E_0={E[0]:.4f}$")
axes[0].set_xlabel(r"$x/\ell$")
axes[0].set_ylabel(r"$|\psi_0|^2$")
axes[0].set_title("The quartic term squeezes the ground state")
axes[0].legend(fontsize=9)

lam_big = np.logspace(-2, 4, 25)
E0_big = np.array([basis_levels(80, 1, l, optimal_Omega(l))[0] for l in lam_big])
axes[1].loglog(lam_big, E0_big, "o", ms=4, label="exact $E_0(\\lambda)$")
# Pure quartic p^2/2 + y^4: diagonalize with omega -> 0 by building the Hamiltonian directly.
def pure_quartic_levels(N, k, Om):
    H = p2_matrix(N, Om) / 2 + x4_matrix(N, Om)
    return sla.eigh(H, eigvals_only=True, subset_by_index=[0, k - 1])
Om_q = (6.0)**(1 / 3)                         # Gaussian-optimal Omega for p^2/2 + y^4 (root of Omega^3 = 6)
eps = pure_quartic_levels(150, 30, Om_q)
assert np.allclose(eps, pure_quartic_levels(200, 30, Om_q), atol=1e-10)
axes[1].loglog(lam_big, eps[0] * lam_big**(1 / 3), "k--", label=r"$\epsilon_0\lambda^{1/3}$ (pure quartic)")
axes[1].loglog(lam_big, 0.5 + 0.75 * lam_big, ":", label="1st-order PT")
axes[1].set_ylim(0.3, 100)
axes[1].set_xlabel(r"$\lambda$")
axes[1].set_title("Crossover from harmonic to quartic scaling")
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.show()

print(f"pure quartic p^2/2 + y^4: epsilon_0 = {eps[0]:.10f}, epsilon_1 = {eps[1]:.10f}")
rel = abs(E0_big[-1] / (eps[0] * lam_big[-1]**(1 / 3)) - 1)
print(f"E_0 / (epsilon_0 lambda^1/3) - 1 at lambda = 1e4: {rel:.2e}")
n_idx = np.arange(10, 30)
slope_n = np.polyfit(np.log(n_idx + 0.5), np.log(eps[n_idx]), 1)[0]
print(f"high-level growth: epsilon_n ~ (n+1/2)^{slope_n:.4f}   (semiclassical prediction 4/3 = {4/3:.4f})")
assert rel < 0.01 and abs(slope_n - 4 / 3) < 0.01
''')

md(r"""
### 7.3 Interactive exploration (optional)

Move $\lambda$ and the basis size, and watch the convergence of each level.
""")

code(r'''
def explore(lam=0.5, N=20, use_opt=True):
    Om = optimal_Omega(lam) if use_opt else 1.0
    ref = basis_levels(150, 8, lam, optimal_Omega(lam))
    E = basis_levels(N, min(8, N), lam, Om)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.semilogy(np.arange(len(E)), np.maximum(E - ref[:len(E)], 1e-16), "o-")
    ax.set_xlabel("level n")
    ax.set_ylabel("error")
    ax.set_title(f"lambda = {lam}, N = {N}, Omega = {Om:.3f}")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore,
                     lam=widgets.FloatLogSlider(value=0.5, base=10, min=-3, max=3, description="lambda"),
                     N=widgets.IntSlider(value=20, min=8, max=100, description="N"),
                     use_opt=widgets.Checkbox(value=True, description="optimal Omega"))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: when does perturbation theory work?

Compare the partial sums of the perturbation series $E_n=\sum_k E_n^{(k)}\lambda^k$ of $H=\frac{p^2}2+\frac{x^2}2+\lambda x^4$ with exact diagonalization. Parameters: the coupling $\lambda$, the level $n$, the maximal order $K$ and the basis size.

**Experiments:** (1) Find the order at which the error is smallest for $\lambda=0.1$ and $\lambda=0.3$. (2) Why does the perturbative region shrink for higher levels? (3) Reduce the basis size: when does "exact" stop being exact?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_x4(nb):
    A = np.diag(np.sqrt(np.arange(1, nb + 4)), 1); X = (A + A.T) / np.sqrt(2)
    return np.linalg.matrix_power(X, 4)[:nb, :nb]

def lab_rs_coeffs(n, K, nb=None):
    """Rayleigh-Schroedinger energy coefficients E^(1)...E^(K) for the perturbation x^4."""
    nb = nb or n + 4 * K + 10
    V = lab_x4(nb); E0 = np.arange(nb) + 0.5
    R = np.array([0 if m == n else 1 / (E0[n] - E0[m]) for m in range(nb)])
    psi = [np.eye(nb)[n]]; E = []
    for k in range(1, K + 1):
        E.append(V[n] @ psi[-1])
        rhs = V @ psi[-1] - sum(E[j - 1] * psi[k - j] for j in range(1, k + 1))
        psi.append(R * rhs)
    return np.array(E)

def lab_quartic(lam=0.1, n=0, K=8, nb=80):
    E_ex = np.linalg.eigvalsh(np.diag(np.arange(nb) + 0.5) + lam * lab_x4(nb))[n]
    c = lab_rs_coeffs(n, K)
    partial = n + 0.5 + np.cumsum(np.r_[0, c * lam ** np.arange(1, K + 1)])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(K + 1), partial, "o-", label="partial sums")
    ax[0].axhline(E_ex, color="k", ls="--", label="diagonalization")
    lo, hi = min(E_ex, n + 0.5), max(E_ex, partial[1])
    ax[0].set(xlabel="order $K$", ylabel="$E_n$", ylim=(lo - 0.5 * (hi - lo + 0.1), hi + 1.0 * (hi - lo + 0.1)), title=f"$\\lambda={lam:g}$, $n={n}$"); ax[0].legend(fontsize=8)
    err = np.abs(partial - E_ex) + 1e-17
    ax[1].semilogy(range(K + 1), err, "o-"); kb = int(np.argmin(err))
    ax[1].semilogy(kb, err[kb], "rs", label=f"best order {kb}: error {err[kb]:.1e}")
    ax[1].set(xlabel="order $K$", ylabel="|error|", title="optimal truncation"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()

try:
    import ipywidgets as widgets
    widgets.interact(lab_quartic, lam=widgets.FloatLogSlider(value=0.1, base=10, min=-3, max=0.5, step=0.05, continuous_update=False),
                     n=widgets.IntSlider(value=0, min=0, max=8, continuous_update=False),
                     K=widgets.IntSlider(value=8, min=1, max=20, continuous_update=False),
                     nb=widgets.IntSlider(value=80, min=10, max=150, step=5, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_quartic()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Stiffening.** The quartic term makes the potential steeper than harmonic, so the levels spread apart: the spacing
grows with $n$, approaching $\Delta E\propto n^{1/3}$ for the pure quartic. Molecular potentials soften at large
amplitude instead (anharmonic constants have the opposite sign), and there the spacing *decreases* towards dissociation.

**Squeezing.** The ground state narrows as $\lambda$ grows, its width scaling like $\lambda^{-1/6}$ at strong
coupling. The optimized basis frequency $\Omega$ encodes exactly this physical length scale.

**Why perturbation theory breaks down.** The series fails for two physical reasons:
(i) for fixed $\lambda$, highly excited states explore large $x$ where $\lambda x^4$ dominates $\tfrac12x^2$
(the criterion $\lambda n\ll1$); and (ii) even for the ground state, the expansion in $\lambda$ is blind to
non-perturbative physics (tunneling for $\lambda<0$), which produces factorially growing coefficients. An asymptotic
series is not useless: truncated optimally, it is extremely accurate for small $\lambda$. But it has an intrinsic
accuracy limit, a lesson that carries over to quantum field theory.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: anharmonicity in the HCl infrared spectrum

**Problem.** The infrared spectrum of H$^{35}$Cl gas shows a fundamental band ($v=0\to1$) at $2885.98$ cm$^{-1}$ and a weak first overtone ($v=0\to2$) at $5667.98$ cm$^{-1}$: *less than twice* the fundamental. How does this measure the bond's
anharmonicity and dissociation energy?

**Model.** The spectroscopic constants $\omega_e=2990.95$ cm$^{-1}$ and $\omega_ex_e=52.82$ cm$^{-1}$ (Huber and Herzberg, 1979) define a Morse potential with $D_e=\omega_e^2/4\omega_ex_e$. Its levels are exactly
$G(v)=\omega_e(v+\frac12)-\omega_ex_e(v+\frac12)^2$. We solve the Morse potential in physical units with finite differences, and compare the bands with experiment and with the second-order perturbation theory of the cubic + quartic Taylor expansion (the method of §4).
""")

code(r'''
from scipy import constants as SI
import scipy.linalg as sla_hcl

we, wexe = 2990.95, 52.82                                     # cm^-1
cm = 100 * SI.h * SI.c                                          # J per cm^-1
mu_HCl = 1.00782503 * 34.96885268 / (1.00782503 + 34.96885268) * SI.atomic_mass
De_cm = we**2 / (4 * wexe)
w_e = 2 * np.pi * SI.c * 100 * we
a_HCl = w_e * np.sqrt(mu_HCl / (2 * De_cm * cm))
r = np.linspace(-0.6e-10, 4.0e-10, 8000); h_r = r[1] - r[0]
s = SI.hbar**2 / (mu_HCl * h_r**2) / cm                         # hbar^2/(mu h^2) in cm^-1
V_M = De_cm * (1 - np.exp(-a_HCl * r)) ** 2
E_v = sla_hcl.eigh_tridiagonal(s + V_M, np.full(len(r) - 1, -0.5 * s), eigvals_only=True, select="i", select_range=(0, 2))
band1, band2 = E_v[1] - E_v[0], E_v[2] - E_v[0]
f1, f2 = we - 2 * wexe, 2 * we - 6 * wexe
print(f"Morse potential: D_e = {De_cm:.0f} cm^-1 = {De_cm * cm / SI.e:.2f} eV, a = {a_HCl * 1e-10:.3f} A^-1")
print(f"{'band':18s} {'FD (cm^-1)':>12s} {'formula':>10s} {'measured':>10s} {'2 x fund.':>10s}")
print(f"{'fundamental 0->1':18s} {band1:12.2f} {f1:10.2f} {2885.98:10.2f}")
print(f"{'overtone 0->2':18s} {band2:12.2f} {f2:10.2f} {5667.98:10.2f} {2 * 2885.98:10.2f}")
# second-order perturbation theory for V = 1/2 k x^2 - a k x^3/2 + 7 a^2 k x^4/24 (Morse Taylor expansion)
wx_pt = SI.hbar**2 * a_HCl**2 / (2 * mu_HCl) / cm
print(f"perturbation theory (cubic + quartic, 2nd order): omega_e x_e = hbar^2 a^2/2mu = {wx_pt:.2f} cm^-1")
''')

md(r"""
**Conclusion.** The Morse model reproduces both measured bands within 0.05 %. The overtone lies 104 cm$^{-1}$ below twice the fundamental, a direct fingerprint of the anharmonic potential: a harmonic oscillator would show no overtone shift at all (and, by
selection rules, no overtone). The second-order perturbation theory of §4 gives exactly the Morse anharmonicity $\omega_ex_e$. The extrapolated $D_e\approx5.2$ eV is larger than the true value (about 4.6 eV), because the Morse shape is only a good approximation
near the minimum. This is the classical "Birge–Sponer" caveat in spectroscopy.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does $\hat x^4$ couple $|n\rangle$ only to $|n\rangle$, $|n\pm2\rangle$, $|n\pm4\rangle$?
2. For which $n$ does first-order PT at $\lambda=0.01$ predict a correction equal to the level spacing $\hbar\omega$?
3. Explain why the Gaussian-variational $E_0$ is an upper bound, while second-order PT need not be.

### B. Guided mathematical exercises
4. Derive the general second-order formula $E_n^{(2)} = -\frac{\lambda^2}{8}(34n^3+51n^2+59n+21)$.
5. Show that $\Omega_\text{opt}$ satisfies $\Omega^3 - \omega^2\Omega - 6\lambda = 0$ (units $\hbar=m=1$), and find its strong-coupling form $\Omega\approx(6\lambda)^{1/3}$. Show that the resulting Gaussian estimate is $E_0\approx\tfrac38(6\lambda)^{1/3}$ and compare it with $\epsilon_0\lambda^{1/3}$.
6. Using Bohr–Sommerfeld quantization $\oint p\,dx = 2\pi\hbar(n+\tfrac12)$, derive $\epsilon_n \approx C(n+\tfrac12)^{4/3}$ for $p^2/2+y^4$ and compute $C$ (Beta function). Compare with the numerical $\epsilon_n$.

### C. Programming exercises
7. Add a cubic term $\mu x^3$. Derive its matrix elements, and show that first-order PT vanishes while second-order PT lowers all levels. Why must the cubic potential eventually be treated as metastable?
8. Compute high-order PT coefficients for the excited state $n = 1$ and compare their growth with $n = 0$.

### D. Numerical investigation
9. **Padé resummation.** Construct $[M/M]$ Padé approximants from the coefficients $E_0^{(k)}$ and compare their accuracy with optimal truncation at $\lambda = 0.2$ and $\lambda = 1$.
10. Measure the error of the basis method as a function of $\Omega$ for $\lambda = 1$, $N=20$. Is the variational $\Omega$ close to the optimum for the 20-function basis?

### E. Independent problem
11. **Double well preview.** For $\lambda>0$ and a *negative* quadratic term, $V = -\tfrac12x^2 + \lambda x^4$, compute the lowest two levels as a function of $\lambda$ with the basis method. Explain why convergence becomes slow for small $\lambda$ and relate this to the tunneling splitting (QM-05).
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the first ten Rayleigh–Schrödinger coefficients of the ground state and the large-order formula of Bender
and Wu (1969) to within the accuracy shown in §5.4. Plot $E^{(k)}/[(-1)^{k+1}3^k\Gamma(k+\tfrac12)]$ versus $1/k$ and
extrapolate to $1/k\to0$ to recover $\sqrt6/\pi^{3/2}$.

### Level 2 — Independent investigation: Borel–Padé summation
Divergent series can often be summed by the Borel transform $B(t) = \sum_k E^{(k)}t^k/k!$, analytically continued by
Padé approximants, followed by the Laplace integral $E(\lambda) = \int_0^\infty e^{-t}B(\lambda t)\,dt$. Implement
Borel–Padé summation with the coefficients of §5.4 and determine for which $\lambda$ it reproduces exact
diagonalization to $10^{-6}$. Explain the role of the singularities of $B(t)$ on the negative axis.

### Level 3 — Research question: complex coupling and the instability for $\lambda<0$
For $\lambda<0$ the ground state becomes a resonance with energy $E = E_r - i\Gamma/2$.

*Hypothesis:* "The decay width behaves as $\Gamma \propto |\lambda|^{-1/2}e^{-1/(3|\lambda|)}$, and this exponent
determines the large-order growth $3^k$ of the perturbation coefficients through a dispersion relation."

Compute resonance energies with **complex scaling** ($x\to xe^{i\theta}$ makes the resonance a square-integrable
eigenstate of a non-Hermitian matrix in the oscillator basis), verify $\theta$-independence of the resonance
eigenvalue, fit $\Gamma(\lambda)$, and relate your result to the dispersion-relation argument of Bender and Wu.
""")

md(r"""
## 11. References

### Foundational
1. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 3rd ed., Cambridge University Press (2020), §5.1 (time-independent perturbation theory).
2. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), ch. 7 (perturbation theory).
3. C. M. Bender and T. T. Wu, "Anharmonic oscillator", *Phys. Rev.* **184**, 1231 (1969).

### Further reading (optional)
4. F. J. Dyson, "Divergence of perturbation theory in quantum electrodynamics", *Phys. Rev.* **85**, 631 (1952) — the argument of §4.4.
5. C. M. Bender and S. A. Orszag, *Advanced Mathematical Methods for Scientists and Engineers*, McGraw-Hill (1978), ch. 8 (summation of series, Padé and Borel methods).
6. J. M. Thijssen, *Computational Physics*, 2nd ed., Cambridge University Press (2007), ch. 3 (variational and basis methods).
""")

self_test_cell(B, r'''
checks["real problem: HCl bands (Morse FD = formula, within 0.1% of experiment)"] = abs(band1 - f1) < 0.05 and abs(band1 / 2885.98 - 1) < 1e-3 and abs(band2 / 5667.98 - 1) < 1e-3 and abs(wx_pt - wexe) < 0.01  # added: real-world
checks["x^4 bands = enlarged-basis X^4"] = bool(np.allclose(np.linalg.matrix_power(x_matrix(24), 4)[:20, :20], x4_matrix(20)))
checks["reference converged (N = 120 vs 150)"] = all(np.max(np.abs(basis_levels(120, 6, l, optimal_Omega(l)) - E_ref[l])) < 1e-10 for l in lam_ref)
checks["PT error scaling lambda^2 and lambda^3"] = abs(slope1 - 2) < 0.05 and abs(slope2 - 3) < 0.05
checks["RS coefficients = Bender-Wu values"] = bool(np.allclose(c0[:6], known, rtol=1e-12))
checks["large-order ratio -> 1"] = bool(ratio[-1] > 0.9)
checks["optimal truncation ~ exp(-1/(3 lambda))"] = -0.45 < slope_opt < -0.25
checks["FD cross-check"] = all(np.max(np.abs((4 * fd_levels(4095, 6, l, 8.0 if l < 1 else 5.0) - fd_levels(2047, 6, l, 8.0 if l < 1 else 5.0)) / 3 - E_ref[l])) < 1e-7 for l in lam_ref)
checks["strong coupling lambda^(1/3), n^(4/3)"] = rel < 0.01 and abs(slope_n - 4 / 3) < 0.01
''')

OUTPUT = B.save("notebooks/01_foundations/QM-04_anharmonic_oscillator.ipynb")
