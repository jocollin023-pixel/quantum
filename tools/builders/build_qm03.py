"""Builder for QM-03: Quantum Harmonic Oscillator."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("QM-03", "Quantum Harmonic Oscillator", module=1, week=2)
md, code = B.md, B.code

header(B, [
    ("Physical problem", r"A particle in the potential $V(x)=\tfrac12 m\omega^2x^2$"),
    ("Analytical methods", "Ladder operators, Hermite functions, SymPy verification"),
    ("Numerical methods", "Finite differences · harmonic-oscillator basis expansion and matrix diagonalization · variational method"),
    ("Prerequisites", "QM-01 (finite differences, convergence); commutators and operator algebra"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, runs in well under a minute"),
], ["Stable evaluation of Hermite functions", "Finite differences", "Basis expansion and matrix diagonalization",
    "The variational method"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** the oscillator spectrum $E_n=\hbar\omega(n+\tfrac12)$ algebraically with ladder operators, and construct all eigenfunctions from the ground state.
2. **Evaluate** Hermite functions stably for large $n$ by a three-term recursion, avoiding overflow.
3. **Solve** the oscillator with finite differences and identify both discretization and domain-truncation errors.
4. **Build** Hamiltonian matrices in a truncated oscillator basis from ladder-operator matrix elements, and explain the difference between the *projection* of $x^2$ and the product of truncated matrices $\mathsf X\mathsf X$.
5. **Explain** why basis expansion converges exponentially here, while finite differences converge algebraically.
6. **Apply** the variational principle with trial functions, and relate the energy error to the wavefunction error.
7. **Verify** results with the virial theorem and the correspondence principle.
""")

md(r"""
## 2. Physical background

The harmonic oscillator is the most important model in physics. Any smooth potential near a minimum $x_0$ is
approximately harmonic,

$$
V(x)\approx V(x_0) + \tfrac12 V''(x_0)\,(x-x_0)^2 ,
$$

so the oscillator describes small vibrations of molecules and crystal lattices (phonons), the modes of the
electromagnetic field (photons), ions in traps, superconducting circuits, and the starting point of perturbative
quantum field theory.

Its spectrum is **equally spaced**, $E_n = \hbar\omega(n+\tfrac12)$, with zero-point energy $\hbar\omega/2$. Its
eigenfunctions are Gaussians times Hermite polynomials.

For computation, the oscillator plays a second role: its eigenfunctions form the **harmonic-oscillator basis**, the most
widely used basis set for expanding wavefunctions in confining potentials. We use it here to introduce the **basis
expansion method** and the **variational method**, which return throughout the course (QM-04, QM-05, AP-01, 3D-03).

**Questions investigated**

1. How do the algebraic (ladder-operator) solution and the numerical methods compare in accuracy and cost?
2. Why can a basis expansion converge much faster than a grid method, and how can it go wrong?
3. How good is an energy computed from an approximate wavefunction?
""")

md(r"""
## 3. Mathematical formulation

$$
\hat H = \frac{\hat p^2}{2m} + \frac12 m\omega^2\hat x^2,\qquad \hat p = -i\hbar\frac{d}{dx},\qquad x\in(-\infty,\infty),
$$

with the normalizability condition $\psi\to0$ as $|x|\to\infty$.

**Natural units.** The oscillator length $\ell = \sqrt{\hbar/(m\omega)}$ and energy $\hbar\omega$ are the natural
scales. With $\hbar=m=\omega=1$, lengths are measured in units of $\ell$ and energies in units of $\hbar\omega$.

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar,\ m,\ \omega$ | Planck constant, mass, angular frequency | `HBAR = MASS = OMEGA = 1` |
| $\ell$ | oscillator length $\sqrt{\hbar/m\omega}$ | 1 |
| $\hat a,\ \hat a^\dagger$ | lowering and raising operators | — |
| $\psi_n$ | $n$-th eigenfunction (Hermite function), $n = 0,1,2,\dots$ | — |
| $\Omega$ | frequency of the oscillator **basis** (may differ from $\omega$) | varies |
| $N$ | number of basis functions or grid points | varies |
| $X$ | half-length of the FD domain | `X_BOX = 10` |
""")

code(STANDARD_IMPORTS + r'''
from scipy.optimize import minimize_scalar
from scipy.integrate import quad
import scipy.special

HBAR = 1.0
MASS = 1.0
OMEGA = 1.0
X_BOX = 10.0          # FD domain [-X_BOX, X_BOX] in units of the oscillator length

print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")


def exact_energy(n, omega=OMEGA, hbar=HBAR):
    """E_n = hbar omega (n + 1/2), n = 0, 1, 2, ..."""
    return hbar * omega * (np.asarray(n) + 0.5)
''')

md(r"""
## 4. Analytical derivation

### 4.1 Ladder operators

Define the dimensionless operators

$$
\hat a = \sqrt{\frac{m\omega}{2\hbar}}\Big(\hat x + \frac{i\hat p}{m\omega}\Big),\qquad
\hat a^\dagger = \sqrt{\frac{m\omega}{2\hbar}}\Big(\hat x - \frac{i\hat p}{m\omega}\Big).
$$

From $[\hat x,\hat p] = i\hbar$:

$$
[\hat a,\hat a^\dagger] = \frac{m\omega}{2\hbar}\Big(-\frac{i}{m\omega}[\hat x,\hat p] + \frac{i}{m\omega}[\hat p,\hat x]\Big) = 1 .
$$

Expanding $\hat a^\dagger\hat a = \frac{m\omega}{2\hbar}\big(\hat x^2 + \frac{\hat p^2}{m^2\omega^2}\big) + \frac{i}{2\hbar}[\hat x,\hat p]$ gives

$$
\boxed{\hat H = \hbar\omega\Big(\hat a^\dagger\hat a + \frac12\Big) = \hbar\omega\Big(\hat N + \frac12\Big)}
$$

### 4.2 Spectrum

Using $[\hat N,\hat a] = -\hat a$ and $[\hat N,\hat a^\dagger] = \hat a^\dagger$: if $\hat N|\nu\rangle=\nu|\nu\rangle$, then
$\hat a|\nu\rangle$ is an eigenvector with eigenvalue $\nu-1$ (lowering), and $\hat a^\dagger|\nu\rangle$ one with $\nu+1$.
Since $\nu = \langle\nu|\hat a^\dagger\hat a|\nu\rangle = \|\hat a|\nu\rangle\|^2 \ge 0$, lowering must terminate. This
requires a state with $\hat a|0\rangle = 0$, so the eigenvalues of $\hat N$ are $n=0,1,2,\dots$ and

$$
E_n = \hbar\omega\Big(n+\frac12\Big),\qquad
\hat a|n\rangle = \sqrt n\,|n-1\rangle,\qquad \hat a^\dagger|n\rangle = \sqrt{n+1}\,|n+1\rangle .
$$

### 4.3 Eigenfunctions

In position space, $\hat a\psi_0=0$ reads $\big(x + \frac{\hbar}{m\omega}\frac{d}{dx}\big)\psi_0 = 0$, whose normalized solution is

$$
\psi_0(x) = \Big(\frac{m\omega}{\pi\hbar}\Big)^{1/4} e^{-m\omega x^2/2\hbar}.
$$

Repeated application of $\hat a^\dagger$ gives $\psi_n = \frac{(\hat a^\dagger)^n}{\sqrt{n!}}\psi_0$, or, with
$\xi = x/\ell$,

$$
\psi_n(x) = \frac{1}{\sqrt{2^n n!}}\Big(\frac{1}{\pi\ell^2}\Big)^{1/4} H_n(\xi)\,e^{-\xi^2/2},
$$

where $H_n$ are the (physicists') Hermite polynomials.

### 4.4 Matrix elements: the key to the basis method

From $\hat x = \frac{\ell}{\sqrt2}(\hat a + \hat a^\dagger)$ and $\hat p = \frac{i\hbar}{\sqrt2\,\ell}(\hat a^\dagger - \hat a)$:

$$
\langle m|\hat x|n\rangle = \frac{\ell}{\sqrt2}\big(\sqrt n\,\delta_{m,n-1} + \sqrt{n+1}\,\delta_{m,n+1}\big),
\qquad
\langle m|\hat x^2|n\rangle = \frac{\ell^2}{2}\big[(2n+1)\delta_{mn} + \sqrt{(n+1)(n+2)}\,\delta_{m,n+2} + \sqrt{n(n-1)}\,\delta_{m,n-2}\big].
$$

Every polynomial in $\hat x$ and $\hat p$ therefore has a **banded** matrix in the oscillator basis.

### 4.5 Expectation values and the virial theorem

$\langle n|\hat x|n\rangle = \langle n|\hat p|n\rangle = 0$ and $\langle n|\hat x^2|n\rangle = \ell^2(n+\tfrac12)$, so

$$
\langle V\rangle_n = \langle T\rangle_n = \frac{E_n}{2},\qquad \Delta x\,\Delta p = \hbar\Big(n + \frac12\Big)\ge\frac\hbar2 .
$$

The ground state saturates the uncertainty relation: it is a **minimum-uncertainty** state. The equality
$\langle T\rangle = \langle V\rangle$ is the **virial theorem** for a quadratic potential.

The next cell verifies these statements symbolically.
""")

code(r'''
xs = smp.symbols("x", real=True)
f = smp.Function("f")

def a_op(g):      # lowering operator (hbar = m = omega = 1): (x + d/dx)/sqrt(2)
    return (xs * g + smp.diff(g, xs)) / smp.sqrt(2)

def ad_op(g):     # raising operator: (x - d/dx)/sqrt(2)
    return (xs * g - smp.diff(g, xs)) / smp.sqrt(2)

# (a) [a, a^dagger] = 1 acting on an arbitrary function
comm = smp.simplify(a_op(ad_op(f(xs))) - ad_op(a_op(f(xs))))
assert smp.simplify(comm - f(xs)) == 0

# (b) Eigenfunctions built by repeated raising satisfy H psi_n = (n + 1/2) psi_n, are normalized and orthogonal
psi0 = smp.pi**smp.Rational(-1, 4) * smp.exp(-xs**2 / 2)
psis = [psi0]
for n in range(1, 6):
    psis.append(smp.simplify(ad_op(psis[-1]) / smp.sqrt(n)))
H_op = lambda g: -smp.diff(g, xs, 2) / 2 + xs**2 * g / 2
for n, p in enumerate(psis):
    assert smp.simplify(H_op(p) - (n + smp.Rational(1, 2)) * p) == 0
    assert smp.simplify(smp.integrate(p**2, (xs, -smp.oo, smp.oo)) - 1) == 0
    # agreement with the Hermite-polynomial formula
    formula = smp.hermite(n, xs) * smp.exp(-xs**2 / 2) / smp.sqrt(2**n * smp.factorial(n) * smp.sqrt(smp.pi))
    assert smp.simplify(p - formula) == 0
assert smp.integrate(psis[1] * psis[3], (xs, -smp.oo, smp.oo)) == 0

# (c) <n|x^2|n> = n + 1/2 (virial theorem)
for n, p in enumerate(psis):
    assert smp.simplify(smp.integrate(xs**2 * p**2, (xs, -smp.oo, smp.oo)) - (n + smp.Rational(1, 2))) == 0
print("psi_3(x) =", smp.simplify(psis[3]))
print("All symbolic checks passed: [a, a+] = 1, H psi_n = (n+1/2) psi_n, normalization, Hermite formula, virial theorem.")
''')

md(r"""
### 4.6 Physical scales

Two examples: the vibration of the CO molecule, whose fundamental vibrational wavenumber is close to
$2143\ \text{cm}^{-1}$, and a $^{87}$Rb atom in an optical trap with $\omega/2\pi = 100$ Hz.
""")

code(r'''
c_cm = constants.c * 100                                       # speed of light in cm/s
omega_CO = 2 * np.pi * c_cm * 2143.0                           # rad/s
mu_CO = 12.0 * 15.995 / (12.0 + 15.995) * constants.atomic_mass
print(f"CO:  hbar*omega = {constants.hbar * omega_CO / constants.electron_volt * 1e3:.1f} meV, "
      f"zero-point amplitude ell = {np.sqrt(constants.hbar / (mu_CO * omega_CO)) * 1e12:.2f} pm")
m_Rb = 86.909 * constants.atomic_mass
omega_trap = 2 * np.pi * 100.0
print(f"Rb trap: hbar*omega/k_B = {constants.hbar * omega_trap / constants.k * 1e9:.2f} nK, "
      f"ell = {np.sqrt(constants.hbar / (m_Rb * omega_trap)) * 1e6:.2f} micrometres")
''')

md(r"""
The CO zero-point amplitude (a few pm) is a small fraction of the bond length ($\approx113$ pm), which justifies the
harmonic approximation for low vibrational states. The cold-atom ground state is a micrometre-sized wave packet,
whose energy scale of a few nanokelvin explains why such systems must be cooled so far.
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Numerical methods

### 5.1 Stable evaluation of Hermite functions

The textbook formula involves $H_n(\xi)$, which grows like $(2\xi)^n$, and $\sqrt{2^nn!}$, which overflows double
precision for $n\gtrsim170$. Both problems are avoided by a recursion for the **normalized** functions themselves.
Applying $\hat x = \frac{\ell}{\sqrt2}(\hat a + \hat a^\dagger)$ to $\psi_n$:

$$
\xi\,\psi_n = \frac{1}{\sqrt2}\big(\sqrt n\,\psi_{n-1} + \sqrt{n+1}\,\psi_{n+1}\big)
\quad\Longrightarrow\quad
\boxed{\psi_{n+1} = \sqrt{\frac{2}{n+1}}\,\xi\,\psi_n - \sqrt{\frac{n}{n+1}}\,\psi_{n-1}}
$$

starting from $\psi_0$ and $\psi_1 = \sqrt2\,\xi\,\psi_0$. Each step involves only numbers of order one, so the
recursion is numerically stable (it is the forward recursion of the dominant solution).
""")

code(r'''
def hermite_functions(n_max, x, ell=1.0):
    """Normalized oscillator eigenfunctions psi_0..psi_n_max at points x (array of shape (n_max+1, len(x)))."""
    xi = np.asarray(x, dtype=float) / ell
    psi = np.zeros((n_max + 1, xi.size))
    psi[0] = np.pi**-0.25 / np.sqrt(ell) * np.exp(-xi**2 / 2)
    if n_max >= 1:
        psi[1] = np.sqrt(2.0) * xi * psi[0]
    for n in range(1, n_max):
        psi[n + 1] = np.sqrt(2.0 / (n + 1)) * xi * psi[n] - np.sqrt(n / (n + 1)) * psi[n - 1]
    return psi


# Orthonormality check by quadrature, including high n where the textbook formula overflows.
x_q = np.linspace(-40, 40, 40001)
psi_q = hermite_functions(400, x_q)
gram = np.trapezoid(psi_q[:, None, :] * psi_q[None, ::50, :], x_q, axis=2)      # columns n = 0, 50, ..., 400
orth_err = np.max(np.abs(gram - (np.arange(401)[:, None] == np.arange(0, 401, 50)[None, :])))
print(f"max deviation from orthonormality for n <= 400: {orth_err:.2e}")
assert orth_err < 1e-10
''')

md(r"""
### 5.2 Finite differences

Exactly as in QM-01 and QM-02: truncate to $[-X, X]$ with $\psi(\pm X) = 0$ and use the three-point stencil. Two
errors compete:

* **discretization**, $O(h^2)$, relative error $\approx k_\text{loc}^2h^2/12$ with local wavenumber $k_\text{loc}\sim\sqrt{2n+1}/\ell$;
* **truncation**, which is negligible when $X$ lies well beyond the classical turning point $x_n=\ell\sqrt{2n+1}$, since the tails decay like $e^{-x^2/2\ell^2}$.

The potential is smooth, so no interface treatment is needed and the convergence is a clean second order.
""")

code(r'''
def fd_oscillator(N, k, X=X_BOX, V=lambda x: 0.5 * x**2, hbar=HBAR, mass=MASS):
    """k lowest eigenpairs of the 3-point FD Hamiltonian on [-X, X] (grid-normalized eigenvectors)."""
    h = 2 * X / (N + 1)
    x = -X + h * np.arange(1, N + 1)
    t = hbar**2 / (2 * mass * h**2)
    H = sp.diags([-t * np.ones(N - 1), 2 * t + V(x), -t * np.ones(N - 1)], [-1, 0, 1], format="csc")
    E, vec = spla.eigsh(H, k=k, sigma=0.0, which="LM")
    idx = np.argsort(E)
    vec = vec[:, idx] / np.sqrt(h)
    vec *= np.sign(vec[np.argmax(np.abs(vec), axis=0), np.arange(k)])     # deterministic sign
    return E[idx], vec, x, h


n_lv = 6
E_ref = exact_energy(np.arange(n_lv))
N_fd_list = 2**np.arange(5, 13) - 1
err_fd = np.array([np.max(np.abs(fd_oscillator(N, n_lv)[0] - E_ref)) for N in N_fd_list])
p_fd = np.log2(err_fd[:-1] / err_fd[1:])
for N, e in zip(N_fd_list, err_fd):
    print(f"N = {N:5d}: max |E_n - (n+1/2)|, n < {n_lv}:  {e:.3e}")
print("observed orders:", np.round(p_fd, 3))
assert np.allclose(p_fd[2:], 2.0, atol=0.02)

# Virial theorem and comparison with exact eigenfunctions for N = 1023.
E_v, vec_v, x_v, h_v = fd_oscillator(1023, n_lv)
T_exp = E_v - h_v * np.sum(0.5 * x_v[:, None]**2 * vec_v**2, axis=0)
V_exp = h_v * np.sum(0.5 * x_v[:, None]**2 * vec_v**2, axis=0)
psi_exact_grid = hermite_functions(n_lv - 1, x_v).T
vec_v = vec_v * np.sign(np.sum(vec_v * psi_exact_grid, axis=0))      # fix signs by overlap
print("\n<T>/<V> for the lowest states:", np.round(T_exp / V_exp, 6))
print("max |psi_FD - psi_exact|:", f"{np.max(np.abs(vec_v - psi_exact_grid)):.2e}")
# The virial ratio itself carries the O(h^2) discretization error (h = 0.02 here).
assert np.allclose(T_exp / V_exp, 1.0, atol=5e-4)
assert np.max(np.abs(vec_v - psi_exact_grid)) < 1e-3
''')

md(r"""
### 5.3 Basis expansion and matrix diagonalization

#### 5.3.1 The Rayleigh–Ritz method

Expand the unknown state in a **finite** orthonormal basis $\{\phi_0,\dots,\phi_{N-1}\}$:
$\psi = \sum_{n<N} c_n\phi_n$. Requiring the energy functional $\langle\psi|\hat H|\psi\rangle/\langle\psi|\psi\rangle$
to be stationary with respect to the $c_n$ gives the matrix eigenvalue problem

$$
\mathsf H\,\mathbf c = E\,\mathbf c,\qquad \mathsf H_{mn} = \langle\phi_m|\hat H|\phi_n\rangle .
$$

Two properties make this method powerful:

* **Variational bounds (Hylleraas–Undheim–MacDonald theorem).** The $k$-th eigenvalue of the projected matrix is an *upper bound* to the exact $E_k$, and it decreases monotonically as the basis grows.
* **Spectral convergence.** If the exact eigenfunction is smooth and the basis is well adapted, the expansion coefficients decay faster than any power of $n$, and so does the error.

#### 5.3.2 Oscillator basis with a "wrong" frequency

In the basis of an oscillator with frequency $\omega$ the matrix is diagonal, which is trivial. To study the method
honestly (as in QM-04/05, where the potential is not harmonic) we use basis functions of a *different* frequency
$\Omega$, with length $\ell_\Omega = \sqrt{\hbar/m\Omega}$. From §4.4,

$$
\mathsf X^2_{mn} = \frac{\ell_\Omega^2}{2}\big[(2n+1)\delta_{mn} + \sqrt{(n+1)(n+2)}\delta_{m,n+2} + \sqrt{n(n-1)}\delta_{m,n-2}\big],
\qquad
\mathsf P^2_{mn} = \frac{\hbar^2}{2\ell_\Omega^2}\big[(2n+1)\delta_{mn} - \sqrt{(n+1)(n+2)}\delta_{m,n+2} - \sqrt{n(n-1)}\delta_{m,n-2}\big],
$$

and $\mathsf H = \mathsf P^2/2m + \tfrac12m\omega^2\mathsf X^2$ is pentadiagonal and couples only states of equal parity.

#### 5.3.3 A common pitfall: projecting products vs. multiplying projections

It is tempting to build the truncated $N\times N$ matrix $\mathsf X$ and then compute $\mathsf X^2$ as the matrix
product $\mathsf X\mathsf X$. This is **not** the projection of $\hat x^2$. The product $\hat x\hat x$ passes through the
intermediate state $|N\rangle$, which has been truncated away, so the last diagonal entry is wrong:

$$
(\mathsf X\mathsf X)_{N-1,N-1} = \frac{\ell_\Omega^2}{2}(N-1) \;\neq\; \frac{\ell_\Omega^2}{2}(2N-1) = (\mathsf X^2)_{N-1,N-1}.
$$

A wrong matrix element at the edge of the basis might seem harmless, but it destroys the variational property, as we
now show.
""")

code(r'''
def ho_basis_matrices(N, Omega, hbar=HBAR, mass=MASS):
    """Exact projections X2 = <m|x^2|n>, P2 = <m|p^2|n> and the truncated X = <m|x|n> in the Omega-basis."""
    n = np.arange(N)
    ell2 = hbar / (mass * Omega)
    off = np.sqrt((n[:-2] + 1) * (n[:-2] + 2))
    X2 = 0.5 * ell2 * (np.diag(2 * n + 1.0) + np.diag(off, 2) + np.diag(off, -2))
    P2 = 0.5 * hbar**2 / ell2 * (np.diag(2 * n + 1.0) - np.diag(off, 2) - np.diag(off, -2))
    X = np.sqrt(0.5 * ell2) * (np.diag(np.sqrt(n[1:]), 1) + np.diag(np.sqrt(n[1:]), -1))
    return X2, P2, X


def basis_energies(N, Omega, k, use_product=False, omega=OMEGA, mass=MASS):
    """Lowest k eigenvalues of H = P^2/2m + m omega^2 x^2/2 in the truncated Omega-basis."""
    X2, P2, X = ho_basis_matrices(N, Omega)
    if use_product:
        X2 = X @ X
    H = P2 / (2 * mass) + 0.5 * mass * omega**2 * X2
    assert np.allclose(H, H.T)
    return sla.eigh(H, eigvals_only=True, subset_by_index=[0, k - 1])


Omega = 0.6
print(f"Basis frequency Omega = {Omega} (exact omega = {OMEGA})")
print(f"{'N':>4} {'error (projection)':>40} {'error (X @ X)':>40}")
for N in [4, 8, 16, 32]:
    e_proj = basis_energies(N, Omega, 3) - exact_energy(np.arange(3))
    e_prod = basis_energies(N, Omega, 3, use_product=True) - exact_energy(np.arange(3))
    print(f"{N:>4} {np.array2string(e_proj, precision=2):>40} {np.array2string(e_prod, precision=2):>40}")

# Variational property: projected energies are upper bounds; the X @ X version violates it.
upper_bound_ok = all(np.all(basis_energies(N, Omega, 3) >= exact_energy(np.arange(3)) - 1e-12) for N in range(3, 40))
violated = any(np.any(basis_energies(N, Omega, 3, True) < exact_energy(np.arange(3)) - 1e-6) for N in range(3, 40))
print("\nprojection: all eigenvalues are upper bounds ->", upper_bound_ok)
print("X @ X     : some eigenvalues fall below the exact ones ->", violated)
assert upper_bound_ok and violated
''')

md(r"""
With the correct projection, every eigenvalue is an upper bound and converges from above. With $\mathsf X\mathsf X$,
the odd states (which "see" the corrupted last odd basis function) drop **below** the exact energy: the result is no
longer variational and can mislead badly at small $N$.

> **Rule.** Build operator matrices from exact matrix elements of the full operator. If you must form products of
> truncated matrices, keep a margin of extra basis states and discard the eigenvalues that depend on the edge.

#### 5.3.4 Convergence with basis size

The ground state of frequency $\omega$ is a *squeezed* state of the $\Omega$-oscillator. Its expansion coefficients
fall off geometrically, $|c_{2j}|\propto r^j$ with $r = \big|\frac{\Omega-\omega}{\Omega+\omega}\big|$ (Exercise 7),
so the error decreases **exponentially** with $N$. The ideal basis has $\Omega=\omega$, but any $\Omega$ converges.
""")

code(r'''
N_basis = np.arange(2, 61, 2)
fig, ax = plt.subplots(figsize=(7, 4.2))
rates = {}
for Om in [0.3, 0.6, 1.5, 3.0]:
    errs = np.array([max(basis_energies(N, Om, 1)[0] - 0.5, 1e-17) for N in N_basis])
    ax.semilogy(N_basis, errs, "o-", ms=3, label=fr"$\Omega = {Om}$")
    mask = (errs > 1e-13) & (errs < 1e-2)
    rates[Om] = np.polyfit(N_basis[mask], np.log(errs[mask]), 1)[0]
ax.set_xlabel("basis size $N$")
ax.set_ylabel(r"$E_0^{(N)} - E_0$")
ax.set_title("Exponential convergence of the oscillator-basis expansion")
ax.set_ylim(1e-16, 1)
ax.legend()
plt.tight_layout()
plt.show()

# Energy error ~ |c_N|^2 ~ r^N  ->  log-slope per basis function ~ log r
for Om, slope in rates.items():
    r = abs((Om - OMEGA) / (Om + OMEGA))
    print(f"Omega = {Om}: fitted slope = {slope:.3f},  predicted ln r = {np.log(r):.3f}")
    assert abs(slope - np.log(r)) < 0.15 * abs(np.log(r))
''')

md(r"""
The fitted decay rates agree with the prediction $\ln r$. (Each step of 2 in $N$ adds one more even basis function,
and the energy error is quadratic in the neglected coefficient.)

**Advantages and limitations of basis expansion**

| Advantages | Limitations |
|---|---|
| Exponential convergence for smooth, well-adapted problems | Needs analytical (or accurately computed) matrix elements |
| Variational upper bounds, monotone convergence | Poorly adapted bases converge slowly (e.g. double wells, QM-05; Coulomb cusp, 3D-03) |
| Small matrices: $N\sim30$ gives machine precision here | Dense matrices in general; cost $O(N^3)$ |
| No domain truncation: the basis covers all of $\mathbb R$ | Edge-of-basis artifacts if matrices are built incorrectly |
""")

md(r"""
### 5.4 The variational method

#### 5.4.1 The variational principle

For any normalizable trial state $|\psi\rangle$,

$$
E[\psi] = \frac{\langle\psi|\hat H|\psi\rangle}{\langle\psi|\psi\rangle} \ge E_0 .
$$

*Proof.* Expand $|\psi\rangle = \sum c_n|n\rangle$. Then $E[\psi] - E_0 = \sum|c_n|^2(E_n - E_0)/\sum|c_n|^2 \ge 0$.
The same expansion gives the sharper **Eckart bound**, which links energy and wavefunction quality:

$$
1 - |\langle\psi_0|\psi\rangle|^2 \le \frac{E[\psi]-E_0}{E_1-E_0}\qquad(\text{normalized }\psi).
$$

The energy error is thus **quadratic** in the wavefunction error: a 10 % error in $\psi$ gives roughly a 1 % error in $E$.

#### 5.4.2 Trial function 1: Gaussian

$\psi_\alpha = (2\alpha/\pi)^{1/4}e^{-\alpha x^2}$ gives $\langle T\rangle = \frac{\hbar^2\alpha}{2m}$ and
$\langle V\rangle = \frac{m\omega^2}{8\alpha}$, so $E(\alpha) = \frac{\hbar^2\alpha}{2m} + \frac{m\omega^2}{8\alpha}$.
The minimum at $\alpha = m\omega/2\hbar$ gives $E = \hbar\omega/2$: the **exact** ground state, because the trial
family contains it.

#### 5.4.3 Trial function 2: $\mathrm{sech}$

The family $\psi_\beta\propto\mathrm{sech}(\beta x)$ does *not* contain the exact state (it decays exponentially rather
than as a Gaussian). With $\hbar=m=\omega=1$, using $\int\mathrm{sech}^2 = 2/\beta$,
$\int(\psi')^2 = 2\beta/3$ and $\int x^2\mathrm{sech}^2 = \pi^2/(6\beta^3)$:

$$
E(\beta) = \frac{\beta^2}{6} + \frac{\pi^2}{24\beta^2},\qquad \beta_\star^2 = \frac{\pi}{2},\qquad E_\star = \frac{\pi}{6}\approx 0.5236 .
$$

The bound lies only 4.7 % above the exact $0.5$. We verify this with SymPy, then compute the same minimum purely
numerically (quadrature + `minimize_scalar`), which is what one does when the integrals have no closed form.
""")

code(r'''
# Substituting u = beta x reduces every integral to three beta-independent ones:
#   I1 = int sech^2 u du = 2,  I2 = int tanh^2 u sech^2 u du = 2/3,  I3 = int u^2 sech^2 u du = pi^2/6.
u = smp.symbols("u", real=True)
# Antiderivatives, verified by differentiation; tanh(u) -> +-1 as u -> +-oo.
F1, F2 = smp.tanh(u), smp.tanh(u)**3 / 3
assert smp.simplify(smp.diff(F1, u) - smp.sech(u)**2) == 0
assert smp.simplify(smp.diff(F2, u) - smp.tanh(u)**2 * smp.sech(u)**2) == 0
I1 = F1.subs(smp.tanh(u), 1) - F1.subs(smp.tanh(u), -1)
I2 = F2.subs(smp.tanh(u), 1) - F2.subs(smp.tanh(u), -1)
assert I1 == 2 and I2 == smp.Rational(2, 3)
# I3 has no elementary antiderivative; verify the closed form with 30-digit quadrature.
import mpmath
mpmath.mp.dps = 30
I3_num = mpmath.quad(lambda t: t**2 * mpmath.sech(t)**2, [-mpmath.inf, 0, mpmath.inf])
assert abs(I3_num - mpmath.pi**2 / 6) < mpmath.mpf(10)**-25
I3 = smp.pi**2 / 6

b = smp.symbols("beta", positive=True)
norm2 = I1 / b                          # int sech^2(beta x) dx
kin = b**2 * I2 / b / 2                 # (1/2) int psi'^2 dx,  psi' = -beta sech tanh
pot = I3 / b**3 / 2                     # (1/2) int x^2 sech^2(beta x) dx
E_beta = smp.simplify((kin + pot) / norm2)
beta_star = [r for r in smp.solve(smp.diff(E_beta, b), b) if r.is_positive][0]
E_star = smp.simplify(E_beta.subs(b, beta_star))
print("E(beta) =", E_beta, "   beta* =", beta_star, "   E* =", E_star, "=", float(E_star))
assert smp.simplify(E_star - smp.pi / 6) == 0


def sech(x):
    """Overflow-free sech(x) = 2 e^{-|x|} / (1 + e^{-2|x|})."""
    ax = np.abs(x)
    return 2 * np.exp(-ax) / (1 + np.exp(-2 * ax))


def energy_functional(psi, dpsi, hbar=HBAR, mass=MASS, omega=OMEGA, L=np.inf):
    """<H> for a real trial function by numerical quadrature: (hbar^2/2m)|psi'|^2 + V |psi|^2."""
    num = quad(lambda x: hbar**2 / (2 * mass) * dpsi(x)**2 + 0.5 * mass * omega**2 * x**2 * psi(x)**2, -L, L, limit=200)[0]
    den = quad(lambda x: psi(x)**2, -L, L, limit=200)[0]
    return num / den


E_sech = lambda beta: energy_functional(lambda x: sech(beta * x),
                                        lambda x: -beta * np.tanh(beta * x) * sech(beta * x))
E_gauss = lambda alpha: energy_functional(lambda x: np.exp(-alpha * x**2), lambda x: -2 * alpha * x * np.exp(-alpha * x**2))
res_s = minimize_scalar(E_sech, bounds=(0.2, 5), method="bounded", options={"xatol": 1e-10})
res_g = minimize_scalar(E_gauss, bounds=(0.05, 5), method="bounded", options={"xatol": 1e-10})
print(f"numerical: Gaussian alpha* = {res_g.x:.6f}, E = {res_g.fun:.10f}   (exact 0.5)")
print(f"numerical: sech     beta*  = {res_s.x:.6f}, E = {res_s.fun:.10f}   (pi/6 = {np.pi/6:.10f})")
assert abs(res_g.fun - 0.5) < 1e-9 and abs(res_s.fun - np.pi / 6) < 1e-9

# Eckart bound: fidelity of the optimal sech state with the exact ground state.
bs = res_s.x
nrm = np.sqrt(quad(lambda x: sech(bs * x)**2, -np.inf, np.inf)[0])
fid = quad(lambda x: hermite_functions(0, np.array([x]))[0, 0] * sech(bs * x) / nrm, -np.inf, np.inf)[0]**2
infidelity = 1 - fid
eckart = (res_s.fun - 0.5) / (1.5 - 0.5)
print(f"infidelity 1-|<psi0|psi>|^2 = {infidelity:.5f}  <=  Eckart bound (E-E0)/(E1-E0) = {eckart:.5f}")
assert infidelity <= eckart
''')

code(r'''
alphas = np.linspace(0.15, 1.5, 120)
betas = np.linspace(0.6, 2.5, 120)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
ax.plot(alphas, [E_gauss(a_) for a_ in alphas], label=r"Gaussian $e^{-\alpha x^2}$ (vs. $\alpha$)")
ax.plot(betas, [E_sech(b_) for b_ in betas], label=r"$\mathrm{sech}(\beta x)$ (vs. $\beta$)")
ax.axhline(0.5, color="k", ls="--", lw=1, label="exact $E_0$")
ax.plot(res_g.x, res_g.fun, "o", color="C0")
ax.plot(res_s.x, res_s.fun, "o", color="C1")
ax.set_xlabel("variational parameter")
ax.set_ylabel(r"$E[\psi]$")
ax.set_ylim(0.45, 1.0)
ax.set_title("Energy functional: always above $E_0$")
ax.legend(fontsize=9)

ax = axes[1]
xx = np.linspace(-4, 4, 600)
ax.plot(xx, hermite_functions(0, xx)[0], "k", lw=2, label="exact $\\psi_0$")
ax.plot(xx, sech(bs * xx) / nrm, "--", label=fr"optimal sech, $E = \pi/6$")
ax.set_xlabel("$x/\\ell$")
ax.set_title(f"Wavefunctions: infidelity {infidelity:.3f}, energy error {res_s.fun - 0.5:.3f}")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()
''')

md(r"""
**Advantages and limitations of the variational method**

| Advantages | Limitations |
|---|---|
| Rigorous upper bound for the ground state; energy error is second order | Accuracy limited by the trial family; no systematic error estimate |
| Few parameters, physical insight (e.g. size and shape of the state) | Excited states need orthogonality constraints (e.g. odd trial functions) |
| Works when no basis or grid is practical (many-body problems) | Expectation values other than $E$ are only first-order accurate |

The Rayleigh–Ritz basis method of §5.3 is the **linear** version of the variational method (the parameters $c_n$
enter linearly). AP-01 develops both in general.
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Comparison of numerical methods

We compare the methods for the lowest six levels (with an odd trial function $x\,e^{-\alpha x^2}$ the variational
method also gives $E_1$). Same physical parameters, same accuracy measure: maximal absolute energy error.
""")

code(r'''
def time_best(fn, repeats=5):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


rows = []
for N in [255, 1023, 4095]:
    t, out = time_best(lambda: fd_oscillator(N, n_lv)[0])
    rows.append((f"FD, N = {N}", N, np.max(np.abs(out - E_ref)), t))
for N in [20, 40, 60]:
    t, out = time_best(lambda: basis_energies(N, 0.6, n_lv))
    rows.append((f"basis (Omega=0.6), N = {N}", N, np.max(np.abs(out - E_ref)), t))
t, _ = time_best(lambda: minimize_scalar(E_sech, bounds=(0.2, 5), method="bounded"), repeats=1)
rows.append(("variational sech (E_0 only)", 1, res_s.fun - 0.5, t))

print(f"{'method':<30} {'size':>6} {'max |error|':>12} {'time [s]':>10}")
for name, n, e, t in rows:
    print(f"{name:<30} {n:>6} {e:>12.2e} {t:>10.4f}")
assert rows[5][2] < 1e-10 and rows[2][2] > 1e-7
''')

md(r"""
| Criterion | Finite differences | Oscillator basis | Variational (parametric) |
|---|---|---|---|
| Convergence | algebraic, $O(h^2)$ | exponential in $N$ | none (fixed family) |
| Error control | systematic ($h$, $X$) | systematic ($N$), upper bounds | upper bound only |
| Matrix | sparse $N\times N$, $N\sim10^3$–$10^4$ | dense, $N\sim 30$–$60$ | none |
| Needs | only $V(x)$ on a grid | matrix elements of $V$ in the basis | integrals of trial functions |
| Robustness | very robust, any $V$ | depends on basis adaptation | depends on intuition |
| Best for | arbitrary 1D potentials, quick answers | smooth confining potentials, high precision | insight, many-body problems |

**Conclusions.** For the oscillator the basis method reaches machine precision with $N\approx 40$ functions, while
FD with 4000 grid points is still at a few $10^{-5}$. This advantage relies on the basis being well suited to the problem.
QM-05 (double well) shows how it shrinks when the basis is poorly matched, and QM-04 applies the method to
anharmonic potentials, where no closed form exists.
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Visualization

### 7.1 Eigenfunctions in the potential
""")

code(r'''
x_p = np.linspace(-5, 5, 800)
psi_p = hermite_functions(5, x_p)
E_fd6, vec6, x6, h6 = fd_oscillator(255, 6)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
for ax, dens in [(axes[0], False), (axes[1], True)]:
    ax.plot(x_p, 0.5 * x_p**2, "k", lw=2)
    for n in range(6):
        En = exact_energy(n)
        xt = np.sqrt(2 * En)
        ax.plot([-xt, xt], [En, En], color="gray", lw=0.6, ls="--")
        y = psi_p[n]**2 if dens else psi_p[n]
        ax.plot(x_p, En + 0.7 * y, lw=1.6, label=f"$n={n}$")
        if not dens:
            sel = slice(0, None, 6)
            sgn = np.sign(np.sum(vec6[:, n] * hermite_functions(n, x6)[n]))
            ax.plot(x6[sel], En + 0.7 * sgn * vec6[sel, n], ".", ms=3, color="k")
    ax.set_xlim(-5, 5)
    ax.set_ylim(0, 6.5)
    ax.set_xlabel(r"$x/\ell$")
axes[0].set_ylabel(r"energy [$\hbar\omega$]")
axes[0].set_title(r"$\psi_n(x)$ (lines: exact, dots: FD $N=255$)")
axes[1].set_title(r"$|\psi_n(x)|^2$; dashed: classically allowed region")
axes[0].legend(fontsize=8, loc="upper center", ncol=3)
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 Correspondence principle

A classical oscillator with energy $E$ spends most of its time near the turning points, where it moves slowly:
$P_\text{cl}(x) = \frac{1}{\pi\sqrt{x_t^2 - x^2}}$ for $|x|<x_t=\sqrt{2E/m\omega^2}$. For large $n$ the
quantum density oscillates around this curve and leaks slightly beyond the turning points.
""")

code(r'''
n_big = 40
xx = np.linspace(-10, 10, 4000)
dens = hermite_functions(n_big, xx)[n_big]**2
xt = np.sqrt(2 * exact_energy(n_big))
inside = np.abs(xx) < xt
P_cl = np.zeros_like(xx)
P_cl[inside] = 1 / (np.pi * np.sqrt(xt**2 - xx[inside]**2))
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(xx, dens, lw=0.9, label=fr"$|\psi_{{{n_big}}}|^2$")
ax.plot(xx[inside], P_cl[inside], "k", lw=2, label="classical $P_{cl}(x)$")
ax.axvline(xt, color="gray", ls=":")
ax.axvline(-xt, color="gray", ls=":")
ax.set_ylim(0, 0.35)
ax.set_xlabel(r"$x/\ell$")
ax.set_title(f"Quantum vs. classical probability density, $n = {n_big}$")
ax.legend()
plt.tight_layout()
plt.show()
p_out = np.trapezoid(np.where(inside, 0.0, dens), xx)
print(f"probability beyond the classical turning points for n = {n_big}: {p_out:.4f}")
p0_out = 1 - scipy.special.erf(1.0)          # n = 0: turning points at x = +-1
print(f"(for n = 0 it is 1 - erf(1) = {p0_out:.4f}: the leakage fraction shrinks as n grows)")
assert 0 < p_out < p0_out
''')

md(r"""
### 7.3 Interactive exploration (optional)

Explore basis convergence: choose the basis frequency $\Omega$ and size $N$ and compare the reconstructed ground state
$\psi^{(N)}(x) = \sum_n c_n\phi_n^{\Omega}(x)$ with the exact one.
""")

code(r'''
def plot_basis(Omega=0.4, N=6):
    X2, P2, _ = ho_basis_matrices(N, Omega)
    H = P2 / 2 + 0.5 * X2
    E, C = np.linalg.eigh(H)
    ell_O = 1 / np.sqrt(Omega)
    xx = np.linspace(-5, 5, 500)
    phi = hermite_functions(N - 1, xx, ell=ell_O)
    psi = C[:, 0] @ phi
    psi *= np.sign(psi[250])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].plot(xx, hermite_functions(0, xx)[0], "k", lw=2, label="exact")
    axes[0].plot(xx, psi, "--", label=f"N = {N}")
    axes[0].set_title(f"E_0 error = {E[0] - 0.5:.2e}")
    axes[0].legend()
    axes[1].semilogy(np.arange(N), np.abs(C[:, 0]) + 1e-18, "o")
    axes[1].set_title("|c_n| (odd ones vanish by parity)")
    axes[1].set_xlabel("n")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(plot_basis,
                     Omega=widgets.FloatSlider(value=0.4, min=0.1, max=4.0, step=0.05, description="Omega"),
                     N=widgets.IntSlider(value=6, min=1, max=40, description="N"))
except ImportError:
    print("ipywidgets not installed: static example.")
    plot_basis()
''')

# ---------------------------------------------------------------------------
# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: a molecular vibration

A harmonic oscillator described by the parameters a spectroscopist uses: wavenumber $\tilde\nu$, reduced mass $\mu$, temperature $T$ and the state $n$. Left: levels with thermal populations. Right: $|\psi_n|^2$ against the classical distribution
$1/(\pi\sqrt{A^2-x^2})$ with the same energy.

**Experiments:** (1) At which temperature is the $n=1$ level populated by 5 %? (2) How large is the zero-point amplitude compared with a bond length of about 1 Å? (3) Watch the quantum density approach the classical one as $n$ grows.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
from scipy import constants as C
from scipy.special import eval_hermite, gammaln

def lab_vibration(nu_cm=2170.0, mu_u=6.86, T=300.0, n=0):
    w = 2 * np.pi * C.c * 100 * nu_cm; mu = mu_u * C.atomic_mass
    x0 = np.sqrt(C.hbar / (mu * w))                                # oscillator length
    k = mu * w**2
    levels = np.arange(0, max(8, n + 4))
    pops = np.exp(-(levels) * C.h * C.c * 100 * nu_cm / (C.k * T)); pops /= pops.sum()
    A = x0 * np.sqrt(2 * n + 1)
    xs = np.linspace(-1.6 * A, 1.6 * A, 1201); q = xs / x0
    logc = -0.5 * (n * np.log(2) + gammaln(n + 1)) - 0.25 * np.log(np.pi)
    dens = (np.exp(logc - q**2 / 2) * eval_hermite(n, q)) ** 2 / (x0 * 1e12)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].barh(levels, pops, color="C1", alpha=0.7)
    ax[0].set(xlabel="population", ylabel="level $n$", title=f"Boltzmann populations at {T:.0f} K")
    ax[1].plot(xs * 1e12, dens, label=f"$|\\psi_{{{n}}}|^2$")
    inside = np.abs(xs) < A * 0.999
    ax[1].plot(xs[inside] * 1e12, 1 / (np.pi * np.sqrt(A**2 - xs[inside] ** 2)) / 1e12, "k--", lw=1, label="classical")
    ax[1].set(xlabel="displacement (pm)", ylabel="density (1/pm)", title=f"$n={n}$"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    print(f"force constant k = {k:.0f} N/m; hbar*omega = {C.h * C.c * 100 * nu_cm / C.e * 1e3:.1f} meV; zero-point rms displacement {x0 / np.sqrt(2) * 1e12:.2f} pm; P(n>=1) = {1 - pops[0]:.3g}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_vibration, nu_cm=widgets.FloatSlider(value=2170, min=50, max=4500, step=10, continuous_update=False),
                     mu_u=widgets.FloatSlider(value=6.86, min=0.5, max=50, step=0.1, continuous_update=False),
                     T=widgets.FloatSlider(value=300, min=10, max=4000, step=10, continuous_update=False),
                     n=widgets.IntSlider(value=0, min=0, max=30, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_vibration()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Equal spacing.** The ladder structure $\hat H = \hbar\omega(\hat N + \tfrac12)$ means the oscillator absorbs and emits
energy only in quanta $\hbar\omega$. These quanta are the phonons of a crystal and the photons of a field mode. The
spectrum of the infinite well grows as $n^2$ and that of hydrogen accumulates at zero; the level spacing reflects the
shape of the potential (compare WKB in AP-03).

**Zero-point motion.** Even at $T = 0$ the oscillator has energy $\hbar\omega/2$ and position spread $\ell/\sqrt2$.
This is measurable: it causes isotope shifts in molecular binding energies, keeps helium liquid at ambient pressure,
and underlies the Casimir effect.

**Minimum uncertainty.** The ground state saturates $\Delta x\Delta p = \hbar/2$. The oscillator is the system in which
quantum mechanics is "as classical as possible"; its displaced ground states (coherent states, TD-02) move exactly
like a classical oscillator.

**Why the basis method wins here.** The exact eigenfunctions are analytic (entire) functions with Gaussian decay.
In a matched basis they need only a few terms, while a grid must resolve the oscillations point by point. The
numerical lesson is general: **choose a representation in which the solution is simple.**
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: reading a CO spectrum

**Problem.** Carbon monoxide's infrared spectrum gives $\omega_e=2169.81$ cm$^{-1}$ (Huber and Herzberg, 1979). From this one number determine (a) the bond's force constant, (b) the zero-point energy and rms bond-length fluctuation, (c) the
fraction of vibrationally excited molecules at 300 K and 1000 K, and (d) where the $^{13}$C$^{16}$O line will appear, a shift used in geochemistry and astronomy to measure isotope ratios.

**Model.** The bond is a harmonic oscillator with the reduced mass $\mu=m_Cm_O/(m_C+m_O)$. The force constant does not depend on the isotope, so $\omega\propto\mu^{-1/2}$.
""")

code(r'''
nu_CO = 2169.81                                               # omega_e of 12C16O, cm^-1
mu_12 = 12.0 * 15.99491462 / (12.0 + 15.99491462) * C.atomic_mass
mu_13 = 13.00335484 * 15.99491462 / (13.00335484 + 15.99491462) * C.atomic_mass
w_CO = 2 * np.pi * C.c * 100 * nu_CO
k_CO = mu_12 * w_CO**2
E0_CO = 0.5 * C.hbar * w_CO
xrms = np.sqrt(C.hbar / (2 * mu_12 * w_CO))
print(f"(a) force constant: k = {k_CO:.0f} N/m")
print(f"(b) zero-point energy {E0_CO / C.e * 1e3:.1f} meV = {E0_CO * C.N_A / 1e3:.2f} kJ/mol; rms fluctuation {xrms * 1e12:.2f} pm (bond length 112.8 pm)")
beta = lambda T: C.h * C.c * 100 * nu_CO / (C.k * T)
pops = {T: np.exp(-beta(T)) for T in (300, 1000)}
print("(c) P(n >= 1) = exp(-hbar w / kT):", {T: f"{p:.2e}" for T, p in pops.items()})
nu_13 = nu_CO * np.sqrt(mu_12 / mu_13)
print(f"(d) predicted 13C16O: {nu_13:.2f} cm^-1, shift {nu_CO - nu_13:.2f} cm^-1")
# check (b) and the level spacing with the notebook's finite-difference method (dimensionless oscillator)
import scipy.linalg as sla_co
q = np.linspace(-6, 6, 1201); hq = q[1] - q[0]
e_ho = sla_co.eigh_tridiagonal(1 / hq**2 + 0.5 * q**2, np.full(len(q) - 1, -0.5 / hq**2), eigvals_only=True, select="i", select_range=(0, 1))
print(f"finite-difference check: E_0/(hbar w) = {e_ho[0]:.6f}, (E_1 - E_0)/(hbar w) = {e_ho[1] - e_ho[0]:.6f}")
''')

md(r"""
**Conclusion.** The CO bond is very stiff: about 1900 N/m, comparable to a triple bond and several times stiffer than typical single bonds. Even in its ground state the bond length fluctuates by 3 pm. At room temperature only $3\times10^{-5}$ of the
molecules vibrate; at 1000 K it is 4 %, which is why hot CO in stars and flames shows additional "hot bands". The predicted isotope shift of about 48 cm$^{-1}$ is far larger than infrared line widths, so spectroscopy separates the isotopes cleanly.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is $E_0 = 0$ impossible? Give an argument based on the uncertainty principle that yields $E_0\ge\hbar\omega/2$.
2. What fraction of the probability lies in the classically forbidden region for $n=0$? Compute it numerically and analytically (error function).
3. Explain why $\mathsf H$ in the $\Omega$-basis couples only states $n$ and $n\pm2$.

### B. Guided mathematical exercises
4. Derive $\langle n|\hat x^4|n\rangle = \frac{3\ell^4}{4}(2n^2+2n+1)$ using ladder operators. (Needed in QM-04.)
5. Prove the Eckart bound stated in §5.4.1.
6. For the trial function $\psi = (1 - x^2/b^2)^2$ on $|x|<b$ (zero outside), compute $E(b)$ analytically with SymPy and minimize it. Compare with the sech result.
7. Show that the ground state of frequency $\omega$ expanded in the $\Omega$-basis has $c_{2j}\propto\frac{\sqrt{(2j)!}}{2^jj!}r^j$ with $r = \frac{\Omega-\omega}{\Omega+\omega}$ (up to sign conventions). Hint: use the generating function of the Hermite polynomials or the squeezing operator.

### C. Programming exercises
8. Implement the three-point FD method with the **matrix Numerov** improvement from QM-02 and verify fourth-order convergence for the oscillator.
9. Compute $\langle x^2\rangle$ and $\langle p^2\rangle$ in the basis representation and verify $\Delta x\Delta p = \hbar(n+\tfrac12)$ for $n\le5$.

### D. Numerical investigation
10. For fixed $N=10$, find the optimal $\Omega$ for $E_0$ and for $E_4$. Explain why they differ.
11. Measure how large $X$ must be for the FD energy of level $n$ to have truncation error below $10^{-10}$. Relate the result to the classical turning point.

### E. Independent problem
12. Use the *odd* trial function $x\,\mathrm{sech}(\beta x)$ to bound $E_1$. Why is this a valid upper bound even though $E_1$ is not the ground state?
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the exponential convergence plot of §5.3.4 for the first *five* levels and determine, for each $\Omega$,
the basis size required for $10^{-10}$. Verify the predicted rate $\ln r$.

### Level 2 — Independent investigation: optimal basis and Hamiltonian truncation
Use the oscillator basis for $V(x) = \tfrac12x^2 + \lambda x^4$ (preview of QM-04). Build $\hat x^4$ both as an exact
projection (from ladder operators) and as $(\mathsf X^2)^2$ from the projected $\mathsf X^2$. Quantify the
edge artifacts for both, and devise a rule for how many basis states must be discarded.

### Level 3 — Research question: Wigner functions and classicality
The Wigner function $W(x,p) = \frac{1}{\pi\hbar}\int\psi^*(x+y)\psi(x-y)e^{2ipy/\hbar}dy$ is a phase-space representation
of a quantum state.

*Hypothesis:* "The Wigner functions of oscillator eigenstates become negative in regions whose total area does not
vanish as $n\to\infty$, even though the marginals approach the classical distribution."

Compute $W_n(x,p)$ numerically (FFT over $y$, using the stable Hermite functions), visualize it, measure the negative
volume $\int|W| - 1$ as a function of $n$, and compare with the analytical result $W_n\propto(-1)^nL_n(2H/\hbar\omega)e^{-2H/\hbar\omega}$
($L_n$: Laguerre polynomials). Relate your findings to the literature on Wigner negativity as a measure of nonclassicality.
""")

md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §2.3 (harmonic oscillator, algebraic and analytic methods) and §7.1 (variational principle).
2. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 3rd ed., Cambridge University Press (2020), §2.3.
3. R. Shankar, *Principles of Quantum Mechanics*, 2nd ed., Springer (1994), ch. 7.

### Further reading (optional)
4. J. M. Thijssen, *Computational Physics*, 2nd ed., Cambridge University Press (2007), ch. 3 (variational calculus and linear variational problems).
5. C. Eckart, "The theory and calculation of screened ionization potentials", *Phys. Rev.* **36**, 878 (1930) — Eckart bound for variational wavefunctions.
6. E. A. Hylleraas and B. Undheim, *Z. Phys.* **65**, 759 (1930); J. K. L. MacDonald, *Phys. Rev.* **43**, 830 (1933) — interleaving theorem for linear variational problems.
""")

self_test_cell(B, r'''
checks["real problem: CO force constant, populations, isotope shift"] = abs(k_CO - 1902) < 5 and abs(e_ho[0] - 0.5) < 1e-4 and 40 < nu_CO - nu_13 < 55  # added: real-world
checks["Hermite functions orthonormal to n = 400"] = orth_err < 1e-10
checks["FD second order"] = bool(np.allclose(p_fd[2:], 2.0, atol=0.02))
checks["virial theorem <T> = <V> (to O(h^2))"] = bool(np.allclose(T_exp / V_exp, 1.0, atol=5e-4))
checks["basis: projected energies are upper bounds"] = upper_bound_ok
checks["basis: X@X violates the bound"] = violated
checks["basis: exponential rate = ln r"] = all(abs(s - np.log(abs((O - 1) / (O + 1)))) < 0.15 * abs(np.log(abs((O - 1) / (O + 1)))) for O, s in rates.items())
checks["variational: Gaussian exact, sech = pi/6"] = abs(res_g.fun - 0.5) < 1e-9 and abs(res_s.fun - np.pi / 6) < 1e-9
checks["Eckart bound satisfied"] = infidelity <= eckart
''')

OUTPUT = B.save("notebooks/01_foundations/QM-03_harmonic_oscillator.ipynb")
