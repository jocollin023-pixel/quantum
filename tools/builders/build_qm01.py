"""Builder for QM-01: Particle in an Infinite Square Well."""
from nbtools import NotebookBuilder

B = NotebookBuilder("QM-01", "Particle in an Infinite Square Well", module=1, week=1)
md, code = B.md, B.code


# ---------------------------------------------------------------------------
md(r"""
# QM-01 · Particle in an Infinite Square Well

**Computational Quantum Mechanics: From Fundamental Problems to Research Applications**
Module 1 — Foundations of Computational Quantum Mechanics · Week 1

---

| | |
|---|---|
| **Physical problem** | A particle of mass $m$ confined to $0<x<L$ by infinitely high walls |
| **Analytical methods** | Separation of variables, Dirichlet boundary conditions, quantization |
| **Numerical methods** | Second-order finite differences · dense / tridiagonal / sparse eigensolvers · fourth-order finite differences · Richardson extrapolation |
| **Prerequisites** | Introductory quantum mechanics, linear algebra (Hermitian eigenproblems), Taylor series. QM-00 (optional) reviews the numerical background. |
| **Packages** | `numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets` |
| **Resources** | 1 CPU core, < 300 MB RAM, full notebook runs in well under a minute |

This notebook is **self-contained**: run it top to bottom from a fresh kernel (*Kernel → Restart & Run All*).
""")

md(r"""
## Contents

1. [Learning objectives](#1.-Learning-objectives)
2. [Physical background](#2.-Physical-background)
3. [Mathematical formulation](#3.-Mathematical-formulation)
4. [Analytical derivation](#4.-Analytical-derivation)
5. [Numerical methods](#5.-Numerical-methods)
   - 5.1 Second-order finite differences
   - 5.2 Choosing an eigensolver: dense, tridiagonal, sparse
   - 5.3 Grid-size convergence
   - 5.4 Fourth-order finite differences
   - 5.5 Richardson extrapolation
6. [Comparison of numerical methods](#6.-Comparison-of-numerical-methods)
7. [Visualization](#7.-Visualization)
8. [Physical interpretation](#8.-Physical-interpretation)
9. [Exercises](#9.-Exercises)
10. [Research challenge](#10.-Research-challenge)
11. [References](#11.-References)
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** the energy eigenvalues and normalized eigenfunctions of the infinite square well, and explain how the boundary conditions cause quantization.
2. **Compute** expectation values $\langle x\rangle$, $\langle x^2\rangle$, $\langle p^2\rangle$ and verify the uncertainty principle for every eigenstate.
3. **Derive** the second-order finite-difference (FD) approximation of the kinetic-energy operator from Taylor series, including its leading truncation error.
4. **Construct** the FD Hamiltonian matrix, and explain why it is real, symmetric and tridiagonal.
5. **Derive** the *exact* eigenvalues of the FD matrix and use them to predict the numerical error *before* computing anything.
6. **Choose** between dense, tridiagonal and sparse eigensolvers based on cost and memory.
7. **Measure** the convergence order of a numerical method and improve its accuracy with a higher-order stencil or Richardson extrapolation, **without** increasing the grid size.
8. **Interpret** the numerical error physically, as the dispersion relation of a particle on a lattice.
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Physical background

The infinite square well (the "particle in a box") is the simplest quantum system with a **discrete energy spectrum**.
Despite its simplicity it captures three central features of quantum mechanics:

* **Quantization from boundary conditions.** Confinement alone, with no restoring force, makes only certain energies allowed.
* **Zero-point energy.** The lowest energy is *not* zero, which is a direct consequence of the uncertainty principle.
* **Nodes and orthogonality.** The $n$-th eigenstate has $n-1$ nodes, and different eigenstates are orthogonal.

It is also a good *physical* model. Electrons in semiconductor quantum wells (thin GaAs layers between AlGaAs
barriers), conjugated $\pi$-electrons in linear dye molecules, and electrons in metallic nanostructures are all
approximately described by box-like confinement at the nanometre scale.

**Why compute something we can solve by hand?** Because it is a perfect **benchmark**. Every numerical method in
this course (finite differences, Numerov, basis expansions, time propagation) will be tested first against
problems whose exact answer is known. Here we go one step further: even the *numerical* error of the
finite-difference method can be derived exactly, so we can understand it completely before moving on to
problems with no analytical solution.

**Questions investigated in this notebook**

1. How accurately does a finite grid of $N$ points reproduce the exact spectrum?
2. Which eigenvalues are accurate, and which are not? Why?
3. How fast does the error decrease as the grid is refined, and can we do better without more grid points?
4. What is the cheapest way to obtain the lowest few eigenvalues of a large Hamiltonian matrix?
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Mathematical formulation

### 3.1 Hamiltonian and potential

The potential is

$$
V(x) = \begin{cases} 0, & 0 < x < L,\\ \infty, & \text{otherwise.}\end{cases}
$$

Inside the well the time-independent Schrödinger equation (TISE) is

$$
\hat H\psi(x) = -\frac{\hbar^2}{2m}\,\frac{d^2\psi}{dx^2} = E\,\psi(x), \qquad 0<x<L .
$$

### 3.2 Boundary conditions

Outside the well $V=\infty$, so $\psi(x)=0$ there (any non-zero amplitude would give infinite energy). Continuity of
$\psi$ at the walls then requires the **Dirichlet boundary conditions**

$$
\psi(0) = 0, \qquad \psi(L) = 0 .
$$

The derivative $\psi'$ is **not** continuous at the walls. This is allowed only because the potential jump is infinite.

### 3.3 Symbols and parameters

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$ | reduced Planck constant | `HBAR = 1` |
| $m$ | particle mass | `MASS = 1` |
| $L$ | well width | `L = 1` |
| $n$ | quantum number, $n = 1, 2, 3, \dots$ | — |
| $E_n$ | exact energy eigenvalue | — |
| $N$ | number of **interior** grid points | varies |
| $h$ | grid spacing, $h = L/(N+1)$ | — |
| $x_j$ | grid points, $x_j = jh$, $j = 0,\dots,N+1$ | — |
| $\mathsf H$ | $N\times N$ Hamiltonian matrix | — |
| $E_n^{(N)}$ | $n$-th numerical eigenvalue on an $N$-point grid | — |

**Units.** With $\hbar = m = L = 1$, energies are measured in units of $\hbar^2/(mL^2)$, and lengths in units of $L$.
Section 4.5 converts the results to SI units for an electron in a nanometre-sized well.

### 3.4 Quantities to compute

* Eigenvalues $E_n$ and eigenfunctions $\psi_n(x)$.
* Expectation values $\langle x\rangle$, $\langle x^2\rangle$, $\langle p^2\rangle$ and the uncertainty product $\Delta x\,\Delta p$.
* Numerical errors $E_n^{(N)} - E_n$, their dependence on $N$ and $n$, and the computational cost.
""")

code(r"""
# ---------------------------------------------------------------------------
# Imports: every package used in this notebook is imported here, explicitly.
# ---------------------------------------------------------------------------
import time

import numpy as np
import scipy
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import constants
import sympy as smp
import matplotlib
import matplotlib.pyplot as plt

%matplotlib inline
plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Physical parameters in natural units (hbar = m = L = 1).
HBAR = 1.0
MASS = 1.0
L = 1.0

print(f"numpy {np.__version__} | scipy {scipy.__version__} | "
      f"matplotlib {matplotlib.__version__} | sympy {smp.__version__}")
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Analytical derivation

### 4.1 General solution

Define the wavenumber $k$ through $E = \hbar^2k^2/(2m)$, with $k > 0$ for $E > 0$. The TISE becomes

$$
\psi''(x) + k^2\psi(x) = 0,
$$

a linear ODE with constant coefficients, whose general solution is

$$
\psi(x) = A\sin(kx) + B\cos(kx).
$$

*Could $E \le 0$?* For $E<0$ the solutions are $\psi = Ae^{\kappa x} + Be^{-\kappa x}$, and for $E = 0$ they are
$\psi = A + Bx$. In both cases the two boundary conditions force $A = B = 0$ (check this). So all eigenvalues are positive.

### 4.2 Applying the boundary conditions → quantization

* $\psi(0) = 0 \;\Rightarrow\; B = 0$.
* $\psi(L) = A\sin(kL) = 0$. Since $A \neq 0$ for a non-trivial solution, $\sin(kL)=0$, so

$$
k_n = \frac{n\pi}{L}, \qquad n = 1, 2, 3, \dots
$$

($n = 0$ gives $\psi\equiv0$, and negative $n$ reproduces the same states up to a sign). Therefore

$$
\boxed{E_n = \frac{\hbar^2 k_n^2}{2m} = \frac{n^2\pi^2\hbar^2}{2mL^2}}
$$

The quantization comes entirely from requiring the wave to fit between the walls: $L$ must be an integer number of half-wavelengths, $L = n\lambda_n/2$.

### 4.3 Normalization and orthogonality

Normalization, $\int_0^L|\psi_n|^2dx = 1$, gives

$$
|A|^2\int_0^L \sin^2\!\Big(\frac{n\pi x}{L}\Big)dx = |A|^2\,\frac{L}{2} = 1
\;\Rightarrow\;
\boxed{\psi_n(x) = \sqrt{\frac{2}{L}}\,\sin\Big(\frac{n\pi x}{L}\Big)}
$$

Using $\sin a\sin b = \tfrac12[\cos(a-b)-\cos(a+b)]$, one finds $\int_0^L\psi_n\psi_m\,dx = \delta_{nm}$.
The functions $\{\psi_n\}$ form a complete orthonormal set on $[0,L]$ (the Fourier sine series).

### 4.4 Expectation values and the uncertainty principle

By the symmetry $|\psi_n(x)|^2 = |\psi_n(L-x)|^2$ we have $\langle x\rangle = L/2$. Integrating by parts twice gives

$$
\langle x^2\rangle_n = L^2\left(\frac13 - \frac{1}{2n^2\pi^2}\right), \qquad
\langle p\rangle_n = 0, \qquad
\langle p^2\rangle_n = 2mE_n = \Big(\frac{n\pi\hbar}{L}\Big)^2 .
$$

Hence $\Delta x_n = L\sqrt{\tfrac1{12} - \tfrac1{2n^2\pi^2}}$, $\Delta p_n = n\pi\hbar/L$, and

$$
\Delta x_n\,\Delta p_n = \frac{\hbar}{2}\sqrt{\frac{n^2\pi^2}{3} - 2}\;\;\ge\;\; 0.568\,\hbar \;>\; \frac{\hbar}{2}.
$$

**Physical meaning.** The zero-point energy $E_1>0$ follows from the uncertainty principle. Confining the particle
to $\Delta x\lesssim L$ forces $\Delta p\gtrsim\hbar/L$, and therefore $\langle p^2\rangle/2m\gtrsim\hbar^2/(2mL^2)$.

The next cell verifies these results symbolically with SymPy, so we never rely on hand algebra alone.
""")

code(r"""
# Symbolic verification of the analytical results with SymPy.
x_s = smp.symbols("x", real=True)
L_s, hbar_s, m_s = smp.symbols("L hbar m", positive=True)
n_s = smp.symbols("n", integer=True, positive=True)

psi_n = smp.sqrt(2 / L_s) * smp.sin(n_s * smp.pi * x_s / L_s)

# (a) The TISE is satisfied with E_n = n^2 pi^2 hbar^2 / (2 m L^2).
E_n_sym = n_s**2 * smp.pi**2 * hbar_s**2 / (2 * m_s * L_s**2)
residual = -hbar_s**2 / (2 * m_s) * smp.diff(psi_n, x_s, 2) - E_n_sym * psi_n
assert smp.simplify(residual) == 0

# (b) Boundary conditions.
assert psi_n.subs(x_s, 0) == 0 and smp.simplify(psi_n.subs(x_s, L_s)) == 0

# (c) Normalization for general integer n.
norm = smp.simplify(smp.integrate(psi_n**2, (x_s, 0, L_s)))
assert norm == 1

# (d) Orthogonality, checked explicitly for n, m = 1..5.
for n_val in range(1, 6):
    for m_val in range(1, 6):
        overlap = smp.integrate(psi_n.subs(n_s, n_val) * psi_n.subs(n_s, m_val), (x_s, 0, L_s))
        assert smp.simplify(overlap - (1 if n_val == m_val else 0)) == 0

# (e) Expectation values <x>, <x^2>, <p^2>.
x_mean = smp.simplify(smp.integrate(x_s * psi_n**2, (x_s, 0, L_s)))
x2_mean = smp.simplify(smp.integrate(x_s**2 * psi_n**2, (x_s, 0, L_s)))
p2_mean = smp.simplify(smp.integrate(psi_n * (-hbar_s**2) * smp.diff(psi_n, x_s, 2), (x_s, 0, L_s)))

assert smp.simplify(x_mean - L_s / 2) == 0
assert smp.simplify(x2_mean - L_s**2 * (smp.Rational(1, 3) - 1 / (2 * n_s**2 * smp.pi**2))) == 0
assert smp.simplify(p2_mean - (n_s * smp.pi * hbar_s / L_s)**2) == 0

uncertainty = smp.simplify(smp.sqrt((x2_mean - x_mean**2) * p2_mean))
print("<x>     =", x_mean)
print("<x^2>   =", smp.factor(x2_mean))
print("<p^2>   =", p2_mean)
print("dx*dp   =", uncertainty)
print("dx*dp (n=1) =", smp.N(uncertainty.subs({n_s: 1, hbar_s: 1})), "hbar  (> 0.5 hbar)")
print("All symbolic checks passed.")
""")

md(r"""
We now define the analytical results as Python functions. They serve as the **reference solution** for every
numerical method below.
""")

code(r'''
def exact_energy(n, L=L, hbar=HBAR, mass=MASS):
    """Exact eigenvalue E_n = n^2 pi^2 hbar^2 / (2 m L^2), n = 1, 2, ..."""
    n = np.asarray(n, dtype=float)
    return (n * np.pi * hbar / L) ** 2 / (2.0 * mass)


def exact_wavefunction(n, x, L=L):
    """Exact normalized eigenfunction psi_n(x) = sqrt(2/L) sin(n pi x / L) on 0 <= x <= L."""
    return np.sqrt(2.0 / L) * np.sin(n * np.pi * x / L)


print("Exact energies E_1..E_5 (units of hbar^2/(m L^2)):", np.round(exact_energy(np.arange(1, 6)), 6))
''')

md(r"""
### 4.5 Physical scale: an electron in a nanometre well

To get a feel for the numbers, take an electron ($m = m_e$) in a well of width $L = 1\,$nm.
""")

code(r"""
# SI conversion: electron in a 1 nm wide infinite well.
m_e = constants.m_e            # kg
hbar_SI = constants.hbar       # J s
eV = constants.electron_volt   # J
L_SI = 1e-9                    # m

E1_SI = (np.pi * hbar_SI / L_SI) ** 2 / (2 * m_e)
print(f"E_1 = {E1_SI:.4e} J = {E1_SI / eV:.4f} eV")
for n in range(1, 5):
    print(f"  n = {n}:  E_n = {n**2 * E1_SI / eV:7.4f} eV")

# Wavelength of a photon emitted in the 2 -> 1 transition.
lam = constants.h * constants.c / (3 * E1_SI)
print(f"Photon wavelength for 2 -> 1: {lam * 1e9:.0f} nm (near infrared)")
""")

md(r"""
Energies of order $0.1$–$1\,$eV and transition wavelengths in the infrared are characteristic of semiconductor
quantum wells, which is why such structures are used in infrared lasers and photodetectors. (Real wells have finite
barriers and an effective mass $m^*\neq m_e$; see QM-02.)
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Numerical methods

### 5.1 Second-order finite differences

#### 5.1.1 Mathematical foundation

We replace the continuous function $\psi(x)$ by its values on a uniform grid

$$
x_j = jh, \quad j = 0, 1, \dots, N+1, \qquad h = \frac{L}{N+1}, \qquad \psi_j \equiv \psi(x_j).
$$

The boundary values $\psi_0=\psi_{N+1}=0$ are fixed by the Dirichlet conditions, so the **unknowns** are the $N$
interior values $\psi_1,\dots,\psi_N$.

#### 5.1.2 Derivation of the three-point stencil

Taylor-expand $\psi$ about $x_j$:

$$
\psi_{j\pm1} = \psi_j \pm h\psi_j' + \frac{h^2}{2}\psi_j'' \pm \frac{h^3}{6}\psi_j''' + \frac{h^4}{24}\psi_j^{(4)} \pm \cdots
$$

Adding the two expansions cancels all odd derivatives:

$$
\psi_{j+1} + \psi_{j-1} = 2\psi_j + h^2\psi_j'' + \frac{h^4}{12}\psi_j^{(4)} + O(h^6),
$$

$$
\boxed{\psi''(x_j) = \frac{\psi_{j+1} - 2\psi_j + \psi_{j-1}}{h^2} \;-\; \frac{h^2}{12}\,\psi^{(4)}(x_j) + O(h^4)}
$$

The **local truncation error** is $O(h^2)$, so this is a *second-order* scheme. For an eigenfunction $\psi\propto\sin(kx)$
we have $\psi^{(4)} = k^4\psi$. The stencil therefore underestimates $-\psi''$ (and thus the kinetic energy) by a
relative amount $\approx k^2h^2/12$. We will confirm this prediction exactly below.

#### 5.1.3 Matrix formulation

Inserting the stencil into the TISE at each interior point $j = 1,\dots,N$ gives

$$
-\frac{\hbar^2}{2mh^2}\left(\psi_{j+1} - 2\psi_j + \psi_{j-1}\right) + V(x_j)\,\psi_j = E\,\psi_j ,
$$

which is a **matrix eigenvalue problem** $\mathsf H\boldsymbol\psi = E\boldsymbol\psi$ with $\boldsymbol\psi = (\psi_1,\dots,\psi_N)^T$ and

$$
\mathsf H = \frac{\hbar^2}{2mh^2}
\begin{pmatrix}
 2 & -1 &        &        \\
-1 &  2 & -1     &        \\
   & \ddots & \ddots & \ddots \\
   &        & -1     &  2
\end{pmatrix}
+ \operatorname{diag}\big(V(x_1),\dots,V(x_N)\big).
$$

The boundary conditions are built in: in the equations for $j=1$ and $j=N$, the terms $\psi_0$ and $\psi_{N+1}$ are zero and simply drop out.
Inside the well $V = 0$, but we keep a general $V$ in the code so that the same function can be reused for other potentials.

**Properties of $\mathsf H$.**
* **Real symmetric.** The discrete operator inherits the Hermiticity of $\hat H$, so its eigenvalues are real and its eigenvectors orthogonal.
* **Tridiagonal.** Only $3N-2$ non-zero entries out of $N^2$. This sparsity will matter in §5.2.
* **Positive definite** for $V\ge0$. All eigenvalues are positive, as in the continuum.

#### 5.1.4 Normalization on the grid

The continuous normalization $\int_0^L|\psi|^2dx = 1$ becomes, with the trapezoidal rule (the boundary values vanish),

$$
h\sum_{j=1}^{N}|\psi_j|^2 = 1 .
$$

A numerical eigensolver returns unit vectors ($\sum_j|\psi_j|^2 = 1$), so we divide them by $\sqrt h$. Eigenvectors
are also defined only up to a sign; we fix the sign by requiring $\psi_1 > 0$ (positive slope at the left wall), which
matches the analytical $\sin(n\pi x/L)$.

#### 5.1.5 Algorithm

1. Choose $N$; set $h = L/(N+1)$ and the interior grid $x_j$.
2. Build the diagonal ($\hbar^2/mh^2 + V_j$) and off-diagonal ($-\hbar^2/2mh^2$) entries.
3. Diagonalize $\mathsf H$ to obtain the lowest $k$ eigenpairs.
4. Normalize the eigenvectors ($\div\sqrt h$), fix their signs, and append the boundary zeros for plotting.
""")

code(r'''
def make_grid(N, L=L):
    """Interior grid for Dirichlet problems on [0, L].

    Returns the N interior points x_j = j h (j = 1..N) and the spacing h = L/(N+1).
    """
    h = L / (N + 1)
    x = h * np.arange(1, N + 1)
    return x, h


def fd2_tridiagonal(N, L=L, V=None, hbar=HBAR, mass=MASS):
    """Diagonal and off-diagonal of the 3-point FD Hamiltonian with Dirichlet BCs.

    Parameters
    ----------
    N : int            number of interior grid points
    V : callable|None  potential V(x); None means V = 0 (infinite square well)

    Returns
    -------
    diag : (N,) array   hbar^2/(m h^2) + V(x_j)
    off  : (N-1,) array -hbar^2/(2 m h^2)
    x, h : grid and spacing
    """
    x, h = make_grid(N, L)
    t = hbar**2 / (2.0 * mass * h**2)          # "hopping" energy scale
    diag = 2.0 * t * np.ones(N)
    if V is not None:
        diag = diag + V(x)
    off = -t * np.ones(N - 1)
    return diag, off, x, h


def fd2_hamiltonian_dense(N, **kwargs):
    """Dense N x N 3-point FD Hamiltonian (for small N and for teaching)."""
    diag, off, x, h = fd2_tridiagonal(N, **kwargs)
    H = np.diag(diag) + np.diag(off, k=1) + np.diag(off, k=-1)
    return H, x, h


def normalize_and_fix_sign(vecs, h):
    """Normalize columns so that h * sum |psi_j|^2 = 1 and make psi_1 > 0."""
    vecs = vecs / np.sqrt(h)
    signs = np.sign(vecs[0, :])
    signs[signs == 0] = 1.0
    return vecs * signs


def solve_fd2_dense(N, n_states, **kwargs):
    """Lowest n_states eigenpairs of the 3-point FD Hamiltonian using dense LAPACK (eigh)."""
    H, x, h = fd2_hamiltonian_dense(N, **kwargs)
    E, vecs = sla.eigh(H, subset_by_index=[0, n_states - 1])
    return E, normalize_and_fix_sign(vecs, h), x, h
''')

md(r"""
#### 5.1.6 First results

We start with a deliberately coarse grid, $N = 100$, and compare the lowest eigenvalues with the exact ones.
""")

code(r"""
N = 100
n_states = 8
H, x, h = fd2_hamiltonian_dense(N)

# --- Structural checks on the matrix itself ---------------------------------
assert np.allclose(H, H.T), "H must be symmetric"
nonzero = np.count_nonzero(H)
print(f"N = {N}, h = {h:.5f}, non-zero entries: {nonzero} of {N*N} ({100*nonzero/N**2:.1f} %)")

E_fd, psi_fd, x, h = solve_fd2_dense(N, n_states)
n = np.arange(1, n_states + 1)
E_ex = exact_energy(n)
rel_err = (E_fd - E_ex) / E_ex

print(f"\n{'n':>3} {'E_exact':>14} {'E_FD':>14} {'rel. error':>12}")
for k in range(n_states):
    print(f"{n[k]:>3} {E_ex[k]:>14.8f} {E_fd[k]:>14.8f} {rel_err[k]:>12.2e}")
""")

md(r"""
Two observations:

1. **All FD eigenvalues lie *below* the exact ones.** This agrees with the Taylor analysis, which showed that the stencil underestimates the kinetic energy.
2. **The error grows with $n$.** The ratio of errors for $n=8$ and $n=1$ is close to $64 = 8^2$, consistent with the predicted relative error $\approx k_n^2h^2/12 \propto n^2$.

These are not just empirical observations. For this problem the FD spectrum can be found **exactly**.

#### 5.1.7 Exact eigenvalues of the finite-difference matrix

Try the discrete sine vector $\psi_j = \sin(k jh)$ as an eigenvector. It satisfies $\psi_0 = 0$ automatically, and
$\psi_{N+1}=0$ requires $k(N+1)h = kL = n\pi$, i.e. the **same** wavenumbers $k_n = n\pi/L$ as in the continuum.
Using $\sin(a+b)+\sin(a-b) = 2\sin a\cos b$,

$$
\psi_{j+1} - 2\psi_j + \psi_{j-1} = 2\big(\cos(kh) - 1\big)\sin(kjh) = -4\sin^2\!\Big(\frac{kh}{2}\Big)\,\psi_j .
$$

Therefore $\psi_j = \sin(k_njh)$, $n = 1,\dots,N$, are **exact** eigenvectors of $\mathsf H$ with eigenvalues

$$
\boxed{E_n^{(N)} = \frac{2\hbar^2}{mh^2}\,\sin^2\!\Big(\frac{k_nh}{2}\Big), \qquad k_n = \frac{n\pi}{L}}
$$

and

$$
\frac{E_n^{(N)}}{E_n} = \left[\frac{\sin(\theta_n)}{\theta_n}\right]^2, \qquad \theta_n = \frac{k_nh}{2} = \frac{n\pi h}{2L}.
$$

Expanding for small $\theta_n$ gives $E_n^{(N)}/E_n = 1 - \theta_n^2/3 + O(\theta_n^4)$, i.e. a relative error of
$-k_n^2h^2/12$, exactly as predicted by the truncation error. Three consequences follow:

* The eigen**vectors** are *exact* samples of the continuum eigenfunctions at the grid points. Only the eigen**values** carry the discretization error.
* Since $\sin^2\theta\le1$, the FD spectrum is **bounded** by $2\hbar^2/(mh^2)$. The exact spectrum is unbounded, so the highest FD states are completely wrong.
* The error depends only on $\theta_n = n\pi h/(2L)$, the number of grid points per half-wavelength. This is the key to deciding which states are accurate (§5.3).

Let us verify this to machine precision.
""")

code(r'''
def fd2_exact_eigenvalues(n, N, L=L, hbar=HBAR, mass=MASS):
    """Closed-form eigenvalues of the 3-point FD matrix (Dirichlet, V = 0)."""
    h = L / (N + 1)
    k = np.asarray(n) * np.pi / L
    return 2.0 * hbar**2 / (mass * h**2) * np.sin(k * h / 2.0) ** 2


E_fd_formula = fd2_exact_eigenvalues(n, N)
max_dev = np.max(np.abs(E_fd - E_fd_formula) / E_fd_formula)
print(f"max |E_FD(numerical) - E_FD(closed form)| / E = {max_dev:.2e}")
assert max_dev < 1e-10

# Eigenvectors are exact samples of sin(n pi x / L): compare on the grid.
max_vec_dev = max(np.max(np.abs(psi_fd[:, k] - exact_wavefunction(k + 1, x))) for k in range(n_states))
print(f"max |psi_FD - psi_exact| on grid points       = {max_vec_dev:.2e}")
assert max_vec_dev < 1e-8
''')

md(r"""
#### 5.1.8 Verification of the eigenvectors

Before we trust the eigenvectors, we check:
* **orthonormality** with the grid inner product $h\sum_j\psi_{n,j}\psi_{m,j} = \delta_{nm}$;
* **node count**: the $n$-th state must have $n-1$ interior sign changes;
* **expectation values** $\langle x\rangle$, $\langle x^2\rangle$ and the uncertainty product against §4.4.

For $\langle p^2\rangle$ we use $\langle p^2\rangle = 2m\langle\psi|\mathsf H|\psi\rangle$ (valid since $V=0$ inside),
which on the grid is simply $2mE_n^{(N)}$. It inherits the eigenvalue error.
""")

code(r"""
# Orthonormality: h * Psi^T Psi = identity.
overlap = h * psi_fd.T @ psi_fd
orth_err = np.max(np.abs(overlap - np.eye(n_states)))
print(f"max |h Psi^T Psi - I| = {orth_err:.2e}")
assert orth_err < 1e-10

# Node counting: number of sign changes between interior points.
nodes = [int(np.sum(np.diff(np.sign(psi_fd[:, k])) != 0)) for k in range(n_states)]
print("nodes per state:", nodes)
assert nodes == list(range(n_states))

# Expectation values with the grid quadrature.
prob = psi_fd**2                         # |psi|^2, columns are states
x_mean_num = h * x @ prob
x2_mean_num = h * (x**2) @ prob
p2_mean_num = 2 * MASS * E_fd
dxdp_num = np.sqrt((x2_mean_num - x_mean_num**2) * p2_mean_num)

x2_exact = L**2 * (1 / 3 - 1 / (2 * n**2 * np.pi**2))
dxdp_exact = HBAR / 2 * np.sqrt(n**2 * np.pi**2 / 3 - 2)

print(f"\n{'n':>3} {'<x>':>9} {'<x^2> num':>11} {'<x^2> exact':>12} {'dx dp num':>10} {'dx dp exact':>12}")
for k in range(n_states):
    print(f"{n[k]:>3} {x_mean_num[k]:>9.6f} {x2_mean_num[k]:>11.7f} {x2_exact[k]:>12.7f}"
          f" {dxdp_num[k]:>10.5f} {dxdp_exact[k]:>12.5f}")

assert np.allclose(x_mean_num, L / 2, atol=1e-12)
assert np.allclose(x2_mean_num, x2_exact, rtol=1e-3)
assert np.all(dxdp_num > HBAR / 2)
""")

md(r"""
The agreement for $\langle x^2\rangle$ is limited by the trapezoidal rule. For smooth functions that vanish at the
ends of a full period it is in fact much better than its nominal $O(h^2)$ accuracy. The uncertainty product obeys
$\Delta x\Delta p > \hbar/2$ for every state, as it must.

#### 5.1.9 Advantages and limitations

| Advantages | Limitations |
|---|---|
| Simple to derive and implement; works for *any* potential $V(x)$ | Only second-order accurate: error $\propto h^2$ |
| Sparse, symmetric matrix: Hermiticity preserved exactly | Only a fraction of the $N$ eigenvalues are accurate (§5.3) |
| Boundary conditions built in naturally | Uniform grid wastes points where $\psi$ varies slowly |
| Eigenvalues converge monotonically from below (here) | Unbounded domains require truncation (QM-02) |
""")

# ---------------------------------------------------------------------------
md(r"""
### 5.2 Choosing an eigensolver: dense, tridiagonal, sparse

A general dense symmetric eigensolver (`scipy.linalg.eigh`, LAPACK) costs $O(N^3)$ operations and $O(N^2)$ memory,
regardless of how many eigenpairs we need. Our matrix, however, is **tridiagonal**, and we usually want only the
**lowest few** eigenvalues. Two better options exist:

1. **Tridiagonal solver** (`scipy.linalg.eigh_tridiagonal`). It stores only the $2N-1$ non-zero numbers and, with
   `select='i'`, computes only the requested eigenvalues by bisection (Sturm sequences), at about $O(N)$ cost per
   eigenvalue. Eigenvectors are obtained by inverse iteration.
2. **Sparse iterative solver** (`scipy.sparse.linalg.eigsh`, ARPACK Lanczos). It needs only matrix–vector products
   or linear solves. In **shift-invert mode** with shift $\sigma$ it computes the largest eigenvalues of
   $(\mathsf H-\sigma)^{-1}$, which are the eigenvalues of $\mathsf H$ **closest to $\sigma$**. With $\sigma = 0$
   these are the lowest states. The sparse LU factorization of a tridiagonal matrix costs only $O(N)$.

The sparse approach generalizes to 2D/3D grids and many-body Hamiltonians, where the matrix is sparse but no longer
tridiagonal. This is why we introduce it already here; we will need it in 3D-01, ADV-01, ADV-05 and ADV-06.
""")

code(r'''
def solve_fd2_tridiagonal(N, n_states, **kwargs):
    """Lowest eigenpairs via LAPACK's tridiagonal solver (stores only 2N-1 numbers)."""
    diag, off, x, h = fd2_tridiagonal(N, **kwargs)
    E, vecs = sla.eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    return E, normalize_and_fix_sign(vecs, h), x, h


def fd2_hamiltonian_sparse(N, **kwargs):
    """Sparse (CSC) 3-point FD Hamiltonian."""
    diag, off, x, h = fd2_tridiagonal(N, **kwargs)
    H = sp.diags([off, diag, off], offsets=[-1, 0, 1], format="csc")
    return H, x, h


def solve_fd2_sparse(N, n_states, sigma=0.0, **kwargs):
    """Lowest eigenpairs via ARPACK (Lanczos) in shift-invert mode around sigma."""
    H, x, h = fd2_hamiltonian_sparse(N, **kwargs)
    E, vecs = spla.eigsh(H, k=n_states, sigma=sigma, which="LM")
    order = np.argsort(E)
    return E[order], normalize_and_fix_sign(vecs[:, order], h), x, h


# All three solvers must agree.
N_test, k_test = 400, 6
E_d, V_d, _, _ = solve_fd2_dense(N_test, k_test)
E_t, V_t, _, _ = solve_fd2_tridiagonal(N_test, k_test)
E_s, V_s, _, _ = solve_fd2_sparse(N_test, k_test)
print("max |E_dense - E_tridiag| =", np.max(np.abs(E_d - E_t)))
print("max |E_dense - E_sparse|  =", np.max(np.abs(E_d - E_s)))
print("max |psi_dense - psi_sparse| =", np.max(np.abs(V_d - V_s)))
assert np.allclose(E_d, E_t, rtol=1e-11) and np.allclose(E_d, E_s, rtol=1e-11)
assert np.allclose(V_d, V_t, atol=1e-7) and np.allclose(V_d, V_s, atol=1e-7)
''')

md(r"""
#### Cost and memory comparison

We time each solver for the lowest $k = 6$ eigenpairs (best of three runs). The dense solver is limited to
moderate $N$ to keep the runtime short. Timings depend on your machine, but the **scaling** does not.
""")

code(r'''
def best_time(func, *args, repeats=3, **kwargs):
    """Best-of-`repeats` wall-clock time of func(*args, **kwargs) in seconds."""
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        func(*args, **kwargs)
        best = min(best, time.perf_counter() - t0)
    return best


k_eig = 6
N_values = np.array([250, 500, 1000, 2000, 4000, 16000, 64000, 256000])
N_dense_max = 2000          # dense eigh beyond this is slow and memory-hungry

timings = {"dense": [], "tridiagonal": [], "sparse": []}
for N_i in N_values:
    timings["dense"].append(best_time(solve_fd2_dense, N_i, k_eig) if N_i <= N_dense_max else np.nan)
    timings["tridiagonal"].append(best_time(solve_fd2_tridiagonal, N_i, k_eig))
    timings["sparse"].append(best_time(solve_fd2_sparse, N_i, k_eig))

print(f"{'N':>8} {'dense [s]':>11} {'tridiag [s]':>12} {'sparse [s]':>11} {'dense memory':>14}")
for i, N_i in enumerate(N_values):
    mem_mb = 8 * N_i**2 / 1e6
    print(f"{N_i:>8} {timings['dense'][i]:>11.4f} {timings['tridiagonal'][i]:>12.4f} "
          f"{timings['sparse'][i]:>11.4f} {mem_mb:>11.1f} MB")
''')

code(r"""
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for label, marker in [("dense", "o"), ("tridiagonal", "s"), ("sparse", "^")]:
    ax.loglog(N_values, timings[label], marker=marker, label=label)
# Reference slopes, anchored to the measured data.
N_ref = N_values[N_values <= N_dense_max]
t_dense_last = np.array(timings["dense"])[N_values <= N_dense_max][-1]
ax.loglog(N_ref, t_dense_last * (N_ref / N_ref[-1])**3,
          "k--", lw=1, label=r"$\propto N^3$")
ax.loglog(N_values, timings["sparse"][-1] * (N_values / N_values[-1]), "k:", lw=1, label=r"$\propto N$")
ax.set_xlabel("number of grid points $N$")
ax.set_ylabel("wall time for 6 lowest eigenpairs [s]")
ax.set_title("Eigensolver cost for the tridiagonal FD Hamiltonian")
ax.legend()
plt.tight_layout()
plt.show()
""")

md(r"""
**Interpretation.** The dense solver follows the $N^3$ trend and would need $8N^2$ bytes, i.e. 128 MB at $N = 4000$
and 0.5 TB at $N = 256\,000$. Both structure-exploiting solvers scale roughly linearly in $N$ (with some overhead at
small $N$), handling a quarter of a million grid points in a fraction of a second within a few MB of memory.

> **Lesson.** Use the structure of your matrix. For the rest of the course, small problems ($N\lesssim 2000$) may use
> dense `eigh` for simplicity, but large problems must use banded or sparse solvers.
""")

# ---------------------------------------------------------------------------
md(r"""
### 5.3 Grid-size convergence

#### 5.3.1 Measuring the order of convergence

If the error behaves as $\varepsilon(h)\approx Ch^p$, then halving the grid spacing gives

$$
p \approx \log_2\frac{\varepsilon(h)}{\varepsilon(h/2)} .
$$

We choose $N+1 = 2^q$ so that $h = L/2^q$ halves exactly at each step, and we measure the relative error of
$E_1$, $E_3$ and $E_{10}$.
""")

code(r"""
q_values = np.arange(4, 14)                 # N + 1 = 16 ... 8192
N_conv = 2**q_values - 1
h_conv = L / (N_conv + 1)
levels = np.array([1, 3, 10])

err_fd2 = np.empty((len(N_conv), len(levels)))
for i, N_i in enumerate(N_conv):
    E_i, _, _, _ = solve_fd2_tridiagonal(N_i, levels.max())
    err_fd2[i] = np.abs(E_i[levels - 1] - exact_energy(levels)) / exact_energy(levels)

orders_fd2 = np.log2(err_fd2[:-1] / err_fd2[1:])
print(f"{'N':>6} {'h':>10} " + " ".join(f"{'err E_'+str(l):>11}" for l in levels)
      + "   " + " ".join(f"{'p(E_'+str(l)+')':>8}" for l in levels))
for i in range(len(N_conv)):
    order_str = " ".join(f"{o:>8.3f}" for o in orders_fd2[i]) if i < len(N_conv) - 1 else ""
    print(f"{N_conv[i]:>6} {h_conv[i]:>10.2e} " + " ".join(f"{e:>11.3e}" for e in err_fd2[i])
          + "   " + order_str)

# Asymptotic regime: fine enough for O(h^2) to dominate, coarse enough to avoid round-off.
asym = slice(3, 7)            # grid pairs N = 127 -> 255, ..., 1023 -> 2047
assert np.allclose(orders_fd2[asym], 2.0, atol=0.01)

# Round-off estimate: eps_mach * ||H|| / E_1, with ||H|| ~ 2 hbar^2 / (m h^2).
roundoff_E1 = np.finfo(float).eps * (2 * HBAR**2 / (MASS * h_conv**2)) / exact_energy(1)
print("\nround-off estimate for E_1 on the two finest grids:", np.array2string(roundoff_E1[-2:], precision=1))
""")

md(r"""
The measured order converges to $p = 2$ for every level, confirming the second-order truncation error. The
**prefactor**, however, grows like $n^2$: at a fixed grid, $E_{10}$ is about $100$ times less accurate than $E_1$.

**Why does the order of $E_1$ drop on the finest grids?** The matrix entries are of size $\hbar^2/(mh^2)$. A
backward-stable eigensolver working in double precision only guarantees an *absolute* eigenvalue error of order
$\epsilon_\text{mach}\lVert\mathsf H\rVert\sim\epsilon_\text{mach}\,2\hbar^2/(mh^2)$, and the bisection algorithm used
by `eigh_tridiagonal` essentially attains this bound. Relative to $E_1$ this **round-off error grows like $h^{-2}$**,
while the truncation error falls like $h^2$. For $N\approx 8000$ the round-off estimate (printed above) becomes
comparable to the truncation error of $E_1$, and refining the grid further makes $E_1$ *worse*. (Shift-invert Lanczos happens to be more accurate
for the lowest eigenvalues, but it also degrades as $N$ grows. §6 shows that this difference decides whether a target
accuracy is reachable at all.) A convergence study must therefore always identify
the **asymptotic range**: fine enough for the leading error term to dominate, and coarse enough for round-off to be
negligible. We measure orders only in that range.

#### 5.3.2 Which eigenvalues can we trust? The lattice dispersion relation

Since $E_n^{(N)}/E_n$ depends only on $\theta_n = k_nh/2$, plotting the relative error of *all* $N$ eigenvalues of one
grid against $k_nh$ should give a single universal curve. Physically, $k_nh = 2\pi h/\lambda_n$ measures how well
the grid resolves the wavelength.

Requiring a relative error below $\epsilon$ gives $1 - (\sin\theta/\theta)^2 < \epsilon$, i.e. $\theta_n < \theta_\epsilon$
with $\theta_\epsilon\approx\sqrt{3\epsilon}$, so that

$$
n_\text{max} \approx \frac{2\theta_\epsilon}{\pi}\,(N+1).
$$

For $\epsilon = 1\%$ this gives $n_\text{max}\approx 0.11\,(N+1)$: **only about 11 % of the computed eigenvalues
are accurate to 1 %**. Equivalently, one needs roughly $\lambda/h \gtrsim 18$ grid points per wavelength.
""")

code(r"""
from scipy.optimize import brentq

N_disp = 200
diag, off, x_disp, h_disp = fd2_tridiagonal(N_disp)
E_all = sla.eigh_tridiagonal(diag, off, eigvals_only=True)      # all N eigenvalues
n_all = np.arange(1, N_disp + 1)
kh = n_all * np.pi * h_disp
rel_all = (exact_energy(n_all) - E_all) / exact_energy(n_all)

theta_fine = np.linspace(1e-3, np.pi / 2, 400)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(kh, E_all, ".", ms=3, label=r"FD eigenvalues ($N=200$)")
ax.plot(kh, exact_energy(n_all), "-", lw=1.5, label=r"exact $E_n=\hbar^2k_n^2/2m$")
ax.plot(2 * theta_fine, 2 * HBAR**2 / (MASS * h_disp**2) * np.sin(theta_fine)**2, "k--", lw=1,
        label=r"lattice dispersion $\frac{2\hbar^2}{mh^2}\sin^2(kh/2)$")
ax.set_xlabel(r"$k_n h$")
ax.set_ylabel("energy")
ax.set_title("Spectrum: continuum vs. lattice")
ax.set_ylim(0, 1.3 * E_all.max())
ax.legend(fontsize=9)

ax = axes[1]
ax.semilogy(kh, rel_all, ".", ms=3, label="numerical")
ax.semilogy(2 * theta_fine, 1 - (np.sin(theta_fine) / theta_fine)**2, "k--", lw=1, label=r"$1-(\sin\theta/\theta)^2$")
ax.semilogy(2 * theta_fine, (2 * theta_fine)**2 / 12, ":", lw=1.2, label=r"leading term $(kh)^2/12$")
eps_target = 0.01
theta_eps = brentq(lambda t: 1 - (np.sin(t) / t)**2 - eps_target, 1e-6, np.pi / 2)
ax.axhline(eps_target, color="gray", lw=0.8)
ax.axvline(2 * theta_eps, color="gray", lw=0.8)
ax.set_xlabel(r"$k_n h$")
ax.set_ylabel(r"relative error $|E_n^{(N)}-E_n|/E_n$")
ax.set_title("Universal error curve")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()

n_max_pred = 2 * theta_eps / np.pi * (N_disp + 1)
n_max_obs = int(np.sum(rel_all < eps_target))
print(f"theta_eps = {theta_eps:.4f}  (sqrt(3 eps) = {np.sqrt(3*eps_target):.4f})")
print(f"States accurate to 1%: predicted {n_max_pred:.1f}, observed {n_max_obs} of N = {N_disp}")
print(f"Grid points per wavelength needed: lambda/h = pi/theta_eps = {np.pi/theta_eps:.1f}")
assert abs(n_max_obs - n_max_pred) <= 1
""")

md(r"""
The left panel shows that the FD spectrum follows the dispersion relation of a **particle hopping on a lattice**,
$E(k) = \frac{2\hbar^2}{mh^2}\sin^2(kh/2)$. It coincides with the free-particle parabola only for $kh\ll1$. This is
the same cosine band structure that appears in tight-binding models of crystals (QM-08, ADV-01): the FD
Hamiltonian *is* a tight-binding chain with hopping $t = \hbar^2/(2mh^2)$.
""")

# ---------------------------------------------------------------------------
md(r"""
### 5.4 Fourth-order finite differences

#### 5.4.1 Derivation of the five-point stencil

To cancel the $h^2$ error term we also use $\psi_{j\pm2}$. Their Taylor expansions give

$$
\psi_{j+2}+\psi_{j-2} = 2\psi_j + 4h^2\psi_j'' + \tfrac{4}{3}h^4\psi_j^{(4)} + \tfrac{8}{45}h^6\psi_j^{(6)} + \dots
$$

$$
\psi_{j+1}+\psi_{j-1} = 2\psi_j + h^2\psi_j'' + \tfrac{1}{12}h^4\psi_j^{(4)} + \tfrac{1}{360}h^6\psi_j^{(6)} + \dots
$$

Taking $16\times$(second) $-$ (first) eliminates the $h^4$ terms:

$$
\boxed{\psi''_j = \frac{-\psi_{j-2} + 16\psi_{j-1} - 30\psi_j + 16\psi_{j+1} - \psi_{j+2}}{12h^2} + \frac{h^4}{90}\psi^{(6)}_j + O(h^6)}
$$

#### 5.4.2 Boundary treatment

At $j=1$ the stencil needs $\psi_{-1}$, a point **outside** the well. For this problem every eigenfunction is odd
about each wall ($\sin(k(-x)) = -\sin(kx)$, and similarly about $x=L$), so we use the **odd reflection**
$\psi_{-1} = -\psi_1$ and $\psi_{N+2} = -\psi_N$. Substituting into row $j=1$:

$$
-\psi_{-1} + 16\psi_0 - 30\psi_1 + \dots = (+1 - 30)\psi_1 + \dots
$$

so the first and last diagonal entries change from $30$ to $29$. The matrix remains **symmetric** and **pentadiagonal**.

> *Caveat.* The odd reflection is exact here because $V$ is symmetric under reflection about each wall (it is zero
> inside). For a general potential near a hard wall, a one-sided boundary stencil is needed and symmetry may be lost.
> This is one reason why higher-order FD methods are less popular than Numerov (QM-02) or spectral methods.

#### 5.4.3 Exact eigenvalues

Repeating the calculation of §5.1.7 with the five-point stencil (the discrete sines still satisfy the reflected
boundary conditions exactly) gives

$$
E_n^{(4)} = \frac{\hbar^2}{2m}\,\frac{30 - 32\cos(k_nh) + 2\cos(2k_nh)}{12h^2}
= \frac{\hbar^2k_n^2}{2m}\left[1 - \frac{(k_nh)^4}{90} + O\big((k_nh)^6\big)\right].
$$

#### 5.4.4 Implementation

The matrix is pentadiagonal, so we store it as a sparse matrix and reuse the shift-invert Lanczos solver of §5.2.

> *A practical warning.* SciPy also offers a dense-banded driver, `scipy.linalg.eig_banded`. When eigen**vectors**
> are requested, the underlying LAPACK routine first reduces the band matrix to tridiagonal form and **stores the
> full $N\times N$ orthogonal transformation**. That means $O(N^2)$ memory and $O(N^3)$ work, exactly what we wanted to
> avoid. "Banded" in a function name does not guarantee banded cost: always check what a library routine actually
> computes.
""")

code(r'''
def fd4_hamiltonian_sparse(N, L=L, V=None, hbar=HBAR, mass=MASS):
    """Sparse pentadiagonal 5-point FD Hamiltonian with odd-reflection walls.

    Stencil for -hbar^2/(2m) psi'': c * (psi_{j-2} - 16 psi_{j-1} + 30 psi_j - 16 psi_{j+1} + psi_{j+2}),
    with c = hbar^2 / (24 m h^2). The ghost points psi_{-1} = -psi_1 and psi_{N+2} = -psi_N
    change the first and last diagonal entries from 30c to 29c.
    """
    x, h = make_grid(N, L)
    c = hbar**2 / (2.0 * mass * 12.0 * h**2)
    main = 30.0 * c * np.ones(N)
    main[0] -= c
    main[-1] -= c
    if V is not None:
        main = main + V(x)
    off1 = -16.0 * c * np.ones(N - 1)
    off2 = 1.0 * c * np.ones(N - 2)
    H = sp.diags([off2, off1, main, off1, off2], offsets=[-2, -1, 0, 1, 2], format="csc")
    return H, x, h


def solve_fd4_sparse(N, n_states, sigma=0.0, **kwargs):
    """Lowest eigenpairs of the 5-point FD Hamiltonian (shift-invert Lanczos)."""
    H, x, h = fd4_hamiltonian_sparse(N, **kwargs)
    E, vecs = spla.eigsh(H, k=n_states, sigma=sigma, which="LM")
    order = np.argsort(E)
    return E[order], normalize_and_fix_sign(vecs[:, order], h), x, h


def fd4_exact_eigenvalues(n, N, L=L, hbar=HBAR, mass=MASS):
    """Closed-form eigenvalues of the 5-point FD matrix with odd-reflection boundaries."""
    h = L / (N + 1)
    kh = np.asarray(n) * np.pi / L * h
    return hbar**2 / (2 * mass) * (30 - 32 * np.cos(kh) + 2 * np.cos(2 * kh)) / (12 * h**2)


# Verify symmetry and the closed form.
N4 = 100
H4, x4, h4 = fd4_hamiltonian_sparse(N4)
assert abs(H4 - H4.T).max() == 0.0, "H4 must be symmetric"

E4, psi4, _, _ = solve_fd4_sparse(N4, n_states)
dev4 = np.max(np.abs(E4 - fd4_exact_eigenvalues(n, N4)) / E4)
print(f"max relative deviation from closed form: {dev4:.2e}")
assert dev4 < 1e-10

print(f"\n{'n':>3} {'rel. err FD2':>14} {'rel. err FD4':>14}")
for k in range(n_states):
    print(f"{n[k]:>3} {rel_err[k]:>14.2e} {(E4[k]-E_ex[k])/E_ex[k]:>14.2e}")
''')

md(r"""
On the same $N=100$ grid the fourth-order stencil is several orders of magnitude more accurate for the low states,
at essentially the same cost (a pentadiagonal instead of a tridiagonal matrix). The eigenvalues still lie *below*
the exact ones, as predicted by $E_n^{(4)} = E_n[1-(k_nh)^4/90+\dots]$, and the error ratio between $n=8$ and $n=1$ is
now close to $8^4\approx 4000$ instead of $8^2$.
""")

code(r"""
err_fd4 = np.empty((len(N_conv), len(levels)))
for i, N_i in enumerate(N_conv):
    E_i, _, _, _ = solve_fd4_sparse(N_i, levels.max())
    err_fd4[i] = np.abs(E_i[levels - 1] - exact_energy(levels)) / exact_energy(levels)

orders_fd4 = np.log2(err_fd4[:-1] / err_fd4[1:])
print(f"{'N':>6} " + " ".join(f"{'err E_'+str(l):>11}" for l in levels)
      + "   " + " ".join(f"{'p(E_'+str(l)+')':>8}" for l in levels))
for i in range(len(N_conv)):
    order_str = " ".join(f"{o:>8.3f}" for o in orders_fd4[i]) if i < len(N_conv) - 1 else ""
    print(f"{N_conv[i]:>6} " + " ".join(f"{e:>11.3e}" for e in err_fd4[i]) + "   " + order_str)

# Order 4 in the asymptotic regime but before round-off dominates (E_10, moderate N).
mid = slice(2, 5)
print("\nmeasured orders for E_10 on intermediate grids:", np.round(orders_fd4[mid, 2], 3))
assert np.allclose(orders_fd4[mid, 2], 4.0, atol=0.05)
""")

md(r"""
**Round-off floor.** On fine grids the fourth-order error of $E_1$ stops decreasing at about $10^{-11}$ and then
*grows* again, while $E_{10}$ (larger truncation error) keeps converging longer. As in §5.3, the matrix entries grow
like $1/h^2$ and the low eigenvalues come from cancellation between large numbers, so round-off of relative size
$\sim\epsilon_\text{mach}\,(L/h)^2$ (times a solver-dependent factor) eventually exceeds the truncation error.
Higher order therefore does not only reduce the number of grid points needed; it also reaches a given accuracy
*before* round-off becomes important.
""")

# ---------------------------------------------------------------------------
md(r"""
### 5.5 Richardson extrapolation

The second-order FD eigenvalue has an expansion in **even** powers of $h$ (it depends on $h$ only through
$\sin^2(kh/2)$):

$$
E^{(h)} = E + c_2h^2 + c_4h^4 + O(h^6).
$$

Combining results at $h$ and $h/2$ eliminates the $h^2$ term:

$$
\boxed{E_\text{R} = \frac{4E^{(h/2)} - E^{(h)}}{3} = E - \frac{c_4}{4}h^4 + O(h^6)}
$$

This raises the order from 2 to 4 using only the existing second-order code, at the cost of one extra solve on a
grid twice as fine. Richardson extrapolation is a general tool: it works whenever the error has a known asymptotic
expansion, e.g. for time steps, basis sizes or box lengths. We will use it repeatedly in this course.
""")

code(r"""
def richardson(E_coarse, E_fine, p=2):
    # Eliminate the leading h^p error term from results at h (coarse) and h/2 (fine).
    return (2**p * E_fine - E_coarse) / (2**p - 1)


err_rich = np.empty((len(N_conv) - 1, len(levels)))
for i in range(len(N_conv) - 1):
    E_c, _, _, _ = solve_fd2_tridiagonal(N_conv[i], levels.max())
    E_f, _, _, _ = solve_fd2_tridiagonal(N_conv[i + 1], levels.max())
    E_R = richardson(E_c[levels - 1], E_f[levels - 1])
    err_rich[i] = np.abs(E_R - exact_energy(levels)) / exact_energy(levels)

orders_rich = np.log2(err_rich[:-1] / err_rich[1:])
print("Richardson-extrapolated FD2 (coarse grid N shown):")
print(f"{'N':>6} " + " ".join(f"{'err E_'+str(l):>11}" for l in levels))
for i in range(len(N_conv) - 1):
    print(f"{N_conv[i]:>6} " + " ".join(f"{e:>11.3e}" for e in err_rich[i]))
print("\nmeasured orders for E_10 on intermediate grids:", np.round(orders_rich[mid, 2], 3))
assert np.allclose(orders_rich[mid, 2], 4.0, atol=0.05)
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Comparison of numerical methods

All methods use the same physical parameters. We compare them with the **same accuracy requirement**: find the
smallest grid ($N+1 = 2^q$) that gives the lowest **ten** eigenvalues to a relative accuracy of $10^{-8}$, and record
the cost of reaching that accuracy.
""")

code(r'''
tol = 1e-8
n_req = 10
n_vec = np.arange(1, n_req + 1)
E_ref = exact_energy(n_vec)


def fd2_rich_solver(N, k):
    # Richardson-extrapolated FD2 using grids N and 2N+1 (h and h/2).
    E_c, _, _, _ = solve_fd2_tridiagonal(N, k)
    E_f, _, _, _ = solve_fd2_tridiagonal(2 * N + 1, k)
    return richardson(E_c, E_f)


methods = {
    "FD2 (tridiagonal)": lambda N, k: solve_fd2_tridiagonal(N, k)[0],
    "FD2 (sparse eigsh)": lambda N, k: solve_fd2_sparse(N, k)[0],
    "FD4 (sparse eigsh)": lambda N, k: solve_fd4_sparse(N, k)[0],
    "FD2 + Richardson": fd2_rich_solver,
}
q_max = 17                                    # largest grid tried: N = 2^17 - 1 = 131071

results = {}
for name, solver in methods.items():
    best_err = np.inf
    results[name] = None
    for q in range(5, q_max + 1):
        N_i = 2**q - 1
        max_err = np.max(np.abs(solver(N_i, n_req) - E_ref) / E_ref)
        best_err = min(best_err, max_err)
        if max_err < tol:
            results[name] = (N_i, max_err, best_time(solver, N_i, n_req))
            break
    if results[name] is None:
        results[name] = (None, best_err, None)

print(f"Target: lowest {n_req} eigenvalues to relative accuracy {tol:.0e} (grids up to N = {2**q_max - 1})\n")
print(f"{'method':<22} {'N required':>11} {'max rel. err':>13} {'time [s]':>10} {'memory':>10}")
for name, (N_i, e, t) in results.items():
    if N_i is None:
        print(f"{name:<22} {'not reached':>11} {e:>13.2e} {'-':>10} {'-':>10}   (best error achieved)")
        continue
    bands = 5 if "FD4" in name else 3
    extra = 3 if "Richardson" in name else 1        # coarse + fine grid
    mem_kb = 8 * bands * N_i * extra / 1e3
    print(f"{name:<22} {N_i:>11d} {e:>13.2e} {t:>10.4f} {mem_kb:>7.0f} kB")

N_fd2 = results["FD2 (sparse eigsh)"][0]
print(f"\n(Dense eigh at N = {N_fd2} would require {8*N_fd2**2/1e9:.0f} GB of memory.)")
assert results["FD4 (sparse eigsh)"][0] < results["FD2 (sparse eigsh)"][0] / 10
assert results["FD2 + Richardson"][0] < results["FD2 (sparse eigsh)"][0] / 10
''')

md(r"""
**Reading the results.** The plain second-order method needs over $10^5$ grid points. With the bisection solver it
**never reaches** the target: before the truncation error drops to $10^{-8}$, the round-off error ($\propto
\epsilon_\text{mach}/h^2$, §5.3) has grown above it. Only the shift-invert solver, which is more accurate for the
lowest eigenvalues, gets there. The two fourth-order approaches reach the target with about 100 times fewer points,
in milliseconds, far above the round-off floor. *A low-order method is not only slower; in finite precision it may be
unable to reach a given accuracy at all.*

### Summary table

| Criterion | FD2 + dense `eigh` | FD2 + tridiagonal / sparse | FD4 (sparse) | FD2 + Richardson |
|---|---|---|---|---|
| Truncation error | $O(h^2)$ | $O(h^2)$ | $O(h^4)$ | $O(h^4)$ |
| Cost for $k$ lowest states | $O(N^3)$ | $\approx O(kN)$ | $\approx O(kN)$ | $\approx O(kN)$, two grids |
| Memory | $O(N^2)$ | $O(N)$ | $O(N)$ | $O(N)$ |
| Grid needed for $10^{-8}$ (10 states) | infeasible (memory) | $\sim10^5$; bisection hits round-off first | $\sim10^3$ | $\sim10^3$ (two grids) |
| Stability / robustness | robust | robust | robust; boundary closure needs care | robust; needs a clean asymptotic regime |
| Hermiticity preserved | yes | yes | yes (with symmetric closure) | yes (each grid) |
| Generality | any $V(x)$, small $N$ | any $V(x)$; extends to 2D/3D (sparse) | needs boundary stencils for general $V$ | any method with a known error expansion |
| Scalability to 2D/3D | poor | good (sparse) | good, wider stencil | good |

**Main conclusions**

1. **Exploit structure first.** Switching from dense to banded/sparse solvers changes *feasibility*, not just speed.
2. **Improve the method, not the hardware.** Raising the order from 2 to 4 (via the stencil or via Richardson) reduces the required $N$ by orders of magnitude for the same accuracy.
3. **Accuracy depends on resolution per wavelength.** Highly excited states always need finer grids: $kh$, not $N$ alone, controls the error.
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Visualization

### 7.1 Energy levels and eigenfunctions

The standard picture: the potential, the energy levels, and each eigenfunction drawn at the height of its energy.
FD results (markers) are overlaid on the exact solutions (lines).
""")

code(r"""
N_plot = 60
n_show = 5
E_p, psi_p, x_p, h_p = solve_fd2_tridiagonal(N_plot, n_show)
x_full = np.concatenate(([0.0], x_p, [L]))           # include boundary points
psi_full = np.vstack((np.zeros(n_show), psi_p, np.zeros(n_show)))
x_fine = np.linspace(0, L, 400)

scale = 0.35 * (exact_energy(2) - exact_energy(1)) / np.sqrt(2 / L)   # visual scaling of psi
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
colors = plt.cm.viridis(np.linspace(0, 0.85, n_show))

for ax, title, density in [(axes[0], r"Eigenfunctions $\psi_n(x)$", False),
                           (axes[1], r"Probability densities $|\psi_n(x)|^2$", True)]:
    # Infinite walls
    wall_top = 1.15 * exact_energy(n_show + 0.6)
    ax.fill_between([-0.08, 0], 0, wall_top, color="0.75")
    ax.fill_between([L, L + 0.08], 0, wall_top, color="0.75")
    ax.plot([0, 0, L, L], [wall_top, 0, 0, wall_top], "k", lw=1.5)
    for k in range(n_show):
        En = exact_energy(k + 1)
        ax.axhline(En, color=colors[k], lw=0.6, ls="--")
        f_exact = exact_wavefunction(k + 1, x_fine)
        f_num = psi_full[:, k]
        if density:
            f_exact, f_num = f_exact**2 / (2 / L), f_num**2 / (2 / L)
        ax.plot(x_fine, En + scale * 2 * f_exact if density else En + scale * f_exact, color=colors[k], lw=1.5)
        ax.plot(x_full, En + (scale * 2 * f_num if density else scale * f_num), "o", ms=2.5, color=colors[k])
        ax.text(L + 0.1, En, f"$n={k+1}$", va="center", fontsize=9)
    ax.set_xlim(-0.08, L + 0.25)
    ax.set_ylim(0, wall_top)
    ax.set_xlabel("$x/L$")
    ax.set_title(title)
axes[0].set_ylabel(r"energy [$\hbar^2/(mL^2)$]")
plt.suptitle(f"Infinite square well: exact (lines) vs. FD with N = {N_plot} (dots)", y=1.0)
plt.tight_layout()
plt.show()
""")

md(r"""
### 7.2 Correspondence principle

Classically, a particle bouncing between the walls with constant speed is equally likely to be found anywhere, so
$P_\text{cl}(x) = 1/L$. Quantum mechanically, $|\psi_n|^2 = \tfrac{2}{L}\sin^2(n\pi x/L)$ oscillates faster and
faster as $n$ grows. Its **local average** over a small interval approaches $1/L$, as Bohr's correspondence
principle requires. Note that we need a fine enough grid to resolve high-$n$ states; by §5.3 we use $N\approx 20n$.
""")

code(r"""
n_list = [1, 2, 10, 50]
fig, axes = plt.subplots(1, len(n_list), figsize=(13, 3), sharey=True)
for ax, n_c in zip(axes, n_list):
    N_c = max(200, 20 * n_c)
    E_c, psi_c, x_c, h_c = solve_fd2_tridiagonal(N_c, n_c)
    dens = psi_c[:, -1]**2
    ax.plot(x_c, dens, lw=1, label=r"$|\psi_n|^2$")
    # Moving average over one oscillation period L/n of the density.
    window = max(1, int(round((L / n_c) / h_c)))
    avg = np.convolve(dens, np.ones(window) / window, mode="same")
    if n_c >= 10:
        ax.plot(x_c[window:-window], avg[window:-window], lw=2, label="local average")
    ax.axhline(1 / L, color="k", ls="--", lw=1, label=r"classical $1/L$")
    ax.set_title(f"$n = {n_c}$")
    ax.set_xlabel("$x/L$")
axes[0].set_ylabel("probability density")
axes[-1].legend(fontsize=8, loc="upper right")
plt.tight_layout()
plt.show()
""")

md(r"""
### 7.3 Convergence summary

The log–log plot below summarizes §5.3–5.5. The slopes give the convergence orders; the curves flatten at the
round-off floor.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, idx in zip(axes, [0, 2]):
    lvl = levels[idx]
    ax.loglog(h_conv, err_fd2[:, idx], "o-", label="FD2")
    ax.loglog(h_conv, err_fd4[:, idx], "s-", label="FD4")
    ax.loglog(h_conv[:-1], err_rich[:, idx], "^-", label="FD2 + Richardson")
    ax.loglog(h_conv, 0.5 * err_fd2[0, idx] * (h_conv / h_conv[0])**2, "k--", lw=0.8, label=r"$\propto h^2$")
    ax.loglog(h_conv, 0.5 * err_fd4[0, idx] * (h_conv / h_conv[0])**4, "k:", lw=0.8, label=r"$\propto h^4$")
    ax.axhline(np.finfo(float).eps, color="gray", lw=0.8)
    ax.text(h_conv[-1], 2.2 * np.finfo(float).eps, "machine epsilon", fontsize=8, color="gray")
    ax.set_xlabel("grid spacing $h/L$")
    ax.set_title(f"Relative error of $E_{{{lvl}}}$")
    ax.invert_xaxis()
axes[0].set_ylabel("relative error")
axes[0].legend(fontsize=9)
plt.tight_layout()
plt.show()
""")

md(r"""
### 7.4 Interactive exploration (optional)

Use the sliders to change the number of grid points $N$ and the quantum number $n$. Watch how the error depends on
the number of grid points per wavelength. This cell requires `ipywidgets`; if it is not available the cell prints a
message and the rest of the notebook is unaffected.
""")

code(r"""
def plot_state(N=20, n=3, method="FD2"):
    # Compare one numerical eigenstate with the exact solution.
    n = min(n, N)
    if method == "FD2":
        E_w, psi_w, x_w, _ = solve_fd2_tridiagonal(N, n)
    else:
        E_w, psi_w, x_w, _ = solve_fd4_sparse(N, n)
    x_w = np.concatenate(([0.0], x_w, [L]))
    psi_w = np.concatenate(([0.0], psi_w[:, -1], [0.0]))
    xf = np.linspace(0, L, 500)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(xf, exact_wavefunction(n, xf), "k-", lw=1, label="exact")
    ax.plot(x_w, psi_w, "o-", ms=4, lw=1, label=f"{method}, N = {N}")
    rel = (E_w[-1] - exact_energy(n)) / exact_energy(n)
    ppw = 2 * (N + 1) / n                      # grid points per wavelength
    ax.set_title(f"n = {n}:  rel. energy error = {rel:+.2e},  grid points per wavelength = {ppw:.1f}")
    ax.set_xlabel("$x/L$")
    ax.set_ylabel(r"$\psi_n(x)$")
    ax.legend(loc="upper right", fontsize=9)
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(plot_state,
                     N=widgets.IntSlider(value=20, min=3, max=200, step=1, description="N"),
                     n=widgets.IntSlider(value=3, min=1, max=20, step=1, description="n"),
                     method=widgets.Dropdown(options=["FD2", "FD4"], value="FD2", description="method"))
except ImportError:
    print("ipywidgets not installed: showing a static example instead.")
    plot_state(N=20, n=3)
""")

# ---------------------------------------------------------------------------
# >>> added: interactive laboratory
md(r"""
### 7.5 Interactive parameter laboratory: a quantum well you can design

Four parameters of a semiconductor quantum well (idealized with infinite walls): the well width, the effective mass, the state and the number of grid points. The left panel shows the levels and wave
functions in physical units (meV, nm); the right panel shows the finite-difference error of each level.

**Experiments:** (1) Find the width that gives a $1\to2$ transition at 10 µm for GaAs ($m^*=0.067$). (2) How many grid points does level 6 need for a 1 meV error? Compare with the $(k_nh)^2/12$ rule of §5.3.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
import scipy.linalg as sla_lab
from scipy import constants as C

def lab_well(L_nm=10.0, m_eff=0.067, n_states=4, N=60):
    Lw, m = L_nm * 1e-9, m_eff * C.m_e
    unit = C.hbar**2 / (m * Lw**2) / C.e * 1e3                 # energy unit hbar^2/(m L^2) in meV
    h = 1.0 / (N + 1)
    E, U = sla_lab.eigh_tridiagonal(np.full(N, 1 / h**2), np.full(N - 1, -0.5 / h**2), select="i", select_range=(0, n_states - 1))
    n = np.arange(1, n_states + 1)
    E_ex = (n * np.pi) ** 2 / 2 * unit
    E = E * unit
    xg = h * np.arange(1, N + 1) * L_nm
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    scale = 0.35 * (E_ex[-1] - E_ex[0] + 1e-9) / n_states if n_states > 1 else 0.3 * E_ex[0]
    for i in range(n_states):
        psi = U[:, i] / np.max(np.abs(U[:, i])) * np.sign(U[np.argmax(np.abs(U[:, i])), i])
        ax[0].axhline(E_ex[i], color=f"C{i}", lw=0.8, ls="--")
        ax[0].plot(xg, E[i] + scale * psi, color=f"C{i}")
        ax[0].text(L_nm * 1.02, E_ex[i], f"n={i+1}: {E_ex[i]:.1f} meV", fontsize=8, va="center")
    ax[0].set(xlabel="$x$ (nm)", ylabel="$E$ (meV)", title=f"$L={L_nm:g}$ nm, $m^*={m_eff:g}\\,m_e$", xlim=(0, L_nm * 1.35))
    ax[1].semilogy(n, np.abs(E - E_ex), "o-", label="FD error")
    ax[1].semilogy(n, E_ex * (n * np.pi * h) ** 2 / 12, "k--", lw=0.8, label="prediction $E_n(k_nh)^2/12$")
    ax[1].set(xlabel="$n$", ylabel="|error| (meV)", title=f"N = {N} grid points"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    if n_states > 1:
        E21 = E_ex[1] - E_ex[0]
        print(f"E_2 - E_1 = {E21:.1f} meV  ->  absorption wavelength {C.h * C.c / (E21 * 1e-3 * C.e) * 1e6:.2f} um")

try:
    import ipywidgets as widgets
    widgets.interact(lab_well, L_nm=widgets.FloatSlider(value=10, min=2, max=40, step=0.5, continuous_update=False),
                     m_eff=widgets.FloatSlider(value=0.067, min=0.02, max=1.0, step=0.001, readout_format=".3f", continuous_update=False),
                     n_states=widgets.IntSlider(value=4, min=1, max=8, continuous_update=False),
                     N=widgets.IntSlider(value=60, min=10, max=400, step=10, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_well()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Quantization is a boundary-value effect.** Nothing in the differential equation $\psi'' = -k^2\psi$ singles out
particular energies. Quantization appears only when we require the solution to vanish at both walls. The same
mechanism (a wave fitting into a finite region) explains the discrete modes of a guitar string and of an
electromagnetic cavity. In the numerical problem it appears as the *finite* matrix having a discrete spectrum.

**Zero-point energy.** $E_1 = \pi^2\hbar^2/(2mL^2) > 0$ scales as $1/L^2$: squeezing a particle raises its energy.
For an electron in a 1 nm well this is about 0.38 eV, comparable to chemical bond energies. Confinement energy is
therefore a significant contribution in nanostructures (quantum dots emit at colours that depend on their size for
exactly this reason).

**Level spacing grows with $n$.** $E_{n+1}-E_n\propto 2n+1$, unlike the equally spaced harmonic oscillator (QM-03).
The level spacing is a fingerprint of the potential's shape, and comparing spectra of different potentials is a
recurring theme of Module 1.

**What the numerical error means physically.** Discretizing space replaces the free particle by a particle hopping
between lattice sites with amplitude $t = \hbar^2/(2mh^2)$. Its energy $E(k) = 4t\sin^2(kh/2)$ forms a band of
finite width $4t$: a lattice cannot support arbitrarily short wavelengths. Low-energy states, whose wavelengths span
many lattice sites, do not notice the lattice; high-energy states do. Hence

* the error depends on $kh$ (wavelength resolution), not on $n$ or $N$ separately;
* only about 10 % of the FD eigenvalues of a grid are accurate to 1 %;
* the low-energy physics of a lattice model is that of a free particle with an effective mass. In crystals this is not an artifact but real physics, and we will meet it in QM-08 and ADV-01.

**Why the eigenvectors are exact here.** The continuum eigenfunctions $\sin(k_nx)$ are also eigenvectors of the
discrete second-difference operator, because both are translation-invariant and the sine satisfies the same
boundary condition. For a general potential this no longer holds and both eigenvalues and eigenvectors carry
$O(h^2)$ errors. This makes the infinite well an unusually clean benchmark.
""")

# ---------------------------------------------------------------------------
# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: designing an infrared detector (first estimate)

**Problem.** A quantum-well infrared photodetector (QWIP) absorbs light by lifting an electron from the lowest to the second subband of a thin GaAs layer. Design a well that absorbs CO$_2$-laser
light ($\lambda=10.6$ µm). How thick must the GaAs layer be, and how precisely must it be grown?

**Model.** To first approximation, the layer is an infinite well with GaAs effective mass $m^*=0.067\,m_e$. Then
$E_2-E_1=\frac{3\pi^2\hbar^2}{2m^*L^2}=\frac{hc}\lambda$, so $L=\pi\hbar\sqrt{3/(2m^*E_{21})}$, and $\delta\lambda/\lambda=2\,\delta L/L$.

We solve for $L$ analytically, then check it by using the finite-difference solver of §5 inside a root search.
""")

code(r'''
from scipy.optimize import brentq

m_GaAs = 0.067 * C.m_e
lam_CO2 = 10.6e-6
E21 = C.h * C.c / lam_CO2
L_inf = np.pi * C.hbar * np.sqrt(3 / (2 * m_GaAs * E21))

def E21_fd(Lw, N=400):
    """E_2 - E_1 (J) from finite differences for a well of width Lw (m)."""
    h = 1 / (N + 1)
    e = sla_lab.eigh_tridiagonal(np.full(N, 1 / h**2), np.full(N - 1, -0.5 / h**2), eigvals_only=True, select="i", select_range=(0, 1))
    return (e[1] - e[0]) * C.hbar**2 / (m_GaAs * Lw**2)

L_fd = brentq(lambda x: E21_fd(x * 1e-9) - E21, 5, 30) * 1e-9
a_GaAs = 0.56533e-9                                             # GaAs lattice constant; one monolayer = a/2
print(f"photon energy {E21 / C.e * 1e3:.1f} meV")
print(f"well width: analytic {L_inf * 1e9:.3f} nm, finite differences {L_fd * 1e9:.3f} nm  ({L_inf / (a_GaAs / 2):.1f} monolayers)")
dlam = 2 * (a_GaAs / 2) / L_inf * lam_CO2
print(f"growth error of one monolayer (0.28 nm) shifts the absorption by {dlam * 1e6:.2f} um")
''')

md(r"""
**Conclusion.** A 12 nm layer (about 42 monolayers) absorbs at 10.6 µm in this model, and a growth error of a single monolayer shifts the absorption by about 0.5 µm. Molecular-beam epitaxy controls thickness at the
monolayer level, which is just good enough. The infinite walls overestimate the energies: real barriers are only a few tenths of an eV high. QM-02 §8 repeats the design with finite barriers and finds a much thinner well.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Explain why $\psi$ must vanish at the walls, and why $\psi'$ need not be continuous there.
2. Compute $E_1$ for a proton in a box of width $5\,$fm (nuclear scale) and for an electron in a box of width $1\,$cm. Comment on the observability of quantization in each case.
3. How many nodes does $\psi_7$ have? Where are they located?
4. Why are all FD eigenvalues of the 3-point stencil *smaller* than the exact ones?

### B. Guided mathematical exercises
5. Derive $\langle x^2\rangle_n = L^2\left(\frac13 - \frac{1}{2n^2\pi^2}\right)$ by integrating by parts, and show that $\Delta x_n \to L/\sqrt{12}$ as $n\to\infty$. Interpret this limit classically.
6. Starting from $E_n^{(N)} = \frac{2\hbar^2}{mh^2}\sin^2(k_nh/2)$, expand to fourth order in $h$ and determine $c_2$ and $c_4$ in $E^{(h)} = E + c_2h^2 + c_4h^4$. Use them to predict the error of the Richardson-extrapolated value and compare with the table in §5.5.
7. Show that $\sum_{j=1}^{N}\sin(k_njh)\sin(k_mjh) = \frac{N+1}{2}\delta_{nm}$ for $1\le n,m\le N$, i.e. the discrete sine vectors are orthogonal. (Hint: use the geometric sum of $e^{i\pi(n\pm m)j/(N+1)}$.)

### C. Programming exercises
8. **Neumann boundary conditions.** Modify `fd2_tridiagonal` for $\psi'(0) = \psi'(L) = 0$ (use ghost points $\psi_{-1} = \psi_1$ on a grid that *includes* the boundary points). Derive the analytical spectrum, including the $n=0$ state, and verify second-order convergence. Is the matrix still symmetric? If not, how can it be symmetrized?
9. **Periodic boundary conditions.** Build the FD Hamiltonian for a ring of circumference $L$ (add corner elements). Explain the twofold degeneracy of the spectrum and its physical origin (clockwise/counter-clockwise motion).
10. Use `solve_fd2_dense` with a potential argument to add a small step $V(x) = V_1\,\Theta(x - L/2)$ inside the well. Compare $E_1(V_1)$ with first-order perturbation theory $E_1 + V_1/2$ for small $V_1$.

### D. Numerical investigation
11. For $N = 500$, plot the relative error of *all* $N$ eigenvalues for FD2 and FD4 against $kh$ on one graph. For each method, find the fraction of eigenvalues accurate to $10^{-4}$.
12. Determine experimentally the grid spacing at which round-off starts to dominate the FD4 error for $E_1$. Estimate it theoretically from $\epsilon_\text{mach}(L/h)^2 \sim (kh)^4/90$ and compare.

### E. Independent problem
13. **Non-uniform grid.** Using the variable transformation $x = L\,\frac{1 - \cos(\pi s)}{2}$ with $s\in[0,1]$, points cluster near the walls. Derive the transformed kinetic-energy operator, discretize it on a uniform $s$-grid, and decide whether this helps for the infinite well. Justify your answer with the error analysis of this notebook. *(Hint: where do the eigenfunctions of high $n$ vary most rapidly?)*
""")

# ---------------------------------------------------------------------------
md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the universal error curve of §5.3.2 for **FD4**, deriving the analytical curve from §5.4.3, and determine
$n_\text{max}(\epsilon)$ for FD2 and FD4 at $\epsilon = 10^{-2}, 10^{-4}, 10^{-6}$. Present a table of grid points
per wavelength required by each method.

### Level 2 — Independent investigation: arbitrarily high order
The FD stencils of order $2p$ can be generated systematically (e.g. by solving the Vandermonde system for the
Taylor coefficients, or with `sympy`'s `finite_diff_weights`).

1. Implement stencils of order 2, 4, 6, 8 for the infinite well (odd reflection works for all orders here).
2. Measure their convergence orders and their round-off floors.
3. For a fixed target accuracy of the lowest 10 states, find the order that minimizes *runtime*.
4. Explain why the limit $p\to\infty$ on a periodic grid leads to the **Fourier spectral method** (TD-01), and how its error decreases faster than any power of $h$ for smooth functions.

### Level 3 — Research question: the box as a crystal
The FD Hamiltonian is mathematically a finite tight-binding chain with hopping $t=\hbar^2/(2mh^2)$.

*Hypothesis to test:* "The finite-size spectrum of a tight-binding chain with open ends is the infinite-chain band
$E(k) = 2t(1-\cos ka)$ sampled at $k = n\pi/[(N+1)a]$."

1. Verify the hypothesis numerically and analytically (you already have most of the proof).
2. Now add a single impurity, $V_j = U\,\delta_{j,j_0}$. Find numerically the critical $|U|$ at which a state splits off the band, as a function of $N$ and $j_0$ (bulk vs. near the edge). Explain the result with the infinite-chain Green's function.
3. Relate your findings to bound states of a $\delta$-function potential in the continuum (QM-02) and to the impurity problem discussed in solid-state texts (e.g. Ashcroft & Mermin, or the tight-binding sections of Thijssen).

Write a short report (2–3 pages) with figures, convergence evidence and references.
""")

# ---------------------------------------------------------------------------
md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §2.2 (the infinite square well) and §3.5 (uncertainty principle).
2. R. Shankar, *Principles of Quantum Mechanics*, 2nd ed., Springer (1994), ch. 5 (simple problems in one dimension).
3. R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations*, SIAM (2007), ch. 1–2 (finite-difference approximations, truncation error, eigenvalues of the discrete Laplacian).
4. M. Newman, *Computational Physics*, CreateSpace (2013), ch. 5 (derivatives) and ch. 6 (eigenvalue problems).

### Further reading (optional)
5. J. M. Thijssen, *Computational Physics*, 2nd ed., Cambridge University Press (2007), ch. 2–3 (eigenvalue problems for the Schrödinger equation).
6. L. N. Trefethen and D. Bau III, *Numerical Linear Algebra*, SIAM (1997), Lectures 24–31 (symmetric eigenvalue algorithms) and 32–36 (iterative methods, Lanczos).
7. L. F. Richardson, "The deferred approach to the limit", *Phil. Trans. R. Soc. Lond. A* **226**, 299 (1927) — origin of Richardson extrapolation.

### Software documentation
* `scipy.linalg.eigh`, `eigh_tridiagonal`, `eig_banded`: <https://docs.scipy.org/doc/scipy/reference/linalg.html>
* `scipy.sparse.linalg.eigsh` (ARPACK, shift-invert mode): <https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html>
""")

md(r"""
---
### Notebook self-test

The final cell repeats the essential checks in one place. If it prints **ALL CHECKS PASSED**, the notebook's
numerical results are consistent with the analytical theory.
""")

code(r"""
checks = {}
checks["real problem: QWIP width for 10.6 um (FD = analytic)"] = abs(L_fd / L_inf - 1) < 1e-4 and 11.5e-9 < L_inf < 12.5e-9  # added: real-world
# 1. Closed-form FD2 spectrum reproduced by the solver
E_chk, psi_chk, x_chk, h_chk = solve_fd2_tridiagonal(127, 10)
checks["FD2 spectrum = closed form"] = np.allclose(E_chk, fd2_exact_eigenvalues(np.arange(1, 11), 127), rtol=1e-11)
# 2. Orthonormality with grid inner product
checks["orthonormal eigenvectors"] = np.allclose(h_chk * psi_chk.T @ psi_chk, np.eye(10), atol=1e-10)
# 3. Node theorem
checks["n-1 nodes"] = all(int(np.sum(np.diff(np.sign(psi_chk[:, k])) != 0)) == k for k in range(10))
# 4. Convergence orders
checks["FD2 order 2"] = np.allclose(orders_fd2[asym], 2.0, atol=0.01)
checks["FD4 order 4"] = np.allclose(orders_fd4[mid, 2], 4.0, atol=0.05)
checks["Richardson order 4"] = np.allclose(orders_rich[mid, 2], 4.0, atol=0.05)
# 5. Solvers agree
checks["dense = tridiagonal = sparse"] = np.allclose(E_d, E_t, rtol=1e-11) and np.allclose(E_d, E_s, rtol=1e-11)
# 6. Uncertainty principle
checks["dx dp > hbar/2"] = bool(np.all(dxdp_num > HBAR / 2))

for name, ok in checks.items():
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
assert all(checks.values()), "Some checks failed."
print("\nALL CHECKS PASSED")
""")

OUTPUT = B.save("notebooks/01_foundations/QM-01_infinite_square_well.ipynb")
