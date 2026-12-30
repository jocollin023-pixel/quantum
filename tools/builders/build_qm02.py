"""Builder for QM-02: Finite Square Well."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("QM-02", "Finite Square Well", module=1, week=1)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "A particle in a well of depth $V_0$ and width $2a$: finitely many bound states plus a continuum"),
    ("Analytical methods", "Matching conditions, transcendental eigenvalue equations, graphical solution, root finding"),
    ("Numerical methods", "Finite differences on a truncated domain · matrix Numerov method · shooting with Numerov integration"),
    ("Prerequisites", "QM-01 (finite differences, convergence orders); bound states and tunneling from introductory QM"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, runs in well under a minute"),
], ["Finite differences on a truncated domain", "The Numerov method (matrix form)",
    "The shooting method", "Domain truncation and spurious continuum states"])

# ---------------------------------------------------------------------------
md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** the even and odd transcendental eigenvalue equations of the finite square well from the matching conditions, and solve them graphically and numerically.
2. **Predict** the number of bound states from the single dimensionless parameter $z_0 = a\sqrt{2mV_0}/\hbar$.
3. **Treat an infinite domain numerically** by truncation, and quantify the truncation error through the decay constant $\kappa$.
4. **Recognize** how a *discontinuous* potential degrades the convergence order of grid methods, and restore it by a correct treatment of the interface.
5. **Derive and implement** the Numerov method, both as a recursion and as a generalized matrix eigenvalue problem.
6. **Implement** the shooting method: integrate from the classically forbidden side, impose a symmetry condition, and locate eigenvalues by root finding with node counting.
7. **Distinguish** true bound states from spurious "box" states produced by domain truncation.
""")

md(r"""
## 2. Physical background

Real confining potentials have **finite** depth. Electrons in a semiconductor quantum well (for example a thin GaAs
layer between AlGaAs barriers), nucleons in a nucleus and electrons in a molecule are all bound by potentials of
finite strength. Compared with the infinite well (QM-01), three qualitatively new features appear:

* **Finitely many bound states.** Only energies $-V_0 < E < 0$ give normalizable states, and there are only finitely many of them.
* **Tunneling into the classically forbidden region.** The wavefunction leaks outside the well with an exponential tail $e^{-\kappa|x|}$, so the particle is found where a classical particle could never be.
* **A continuum.** For $E>0$ the particle is unbound and every energy is allowed (scattering states, Module 6).

Numerically, the finite well is the first problem where the **domain is infinite**, where the potential is
**discontinuous**, and where there is **no closed-form spectrum**: the energies follow from a transcendental
equation. It therefore introduces the core techniques for bound states of arbitrary 1D potentials: domain
truncation, the Numerov method and the shooting method.

**Questions investigated**

1. How many bound states are there, and how do they depend on depth and width?
2. How far does the wavefunction penetrate into the barrier?
3. How large must the computational box be, and how fine the grid?
4. Why do high-order methods sometimes perform no better than low-order ones?
""")

md(r"""
## 3. Mathematical formulation

### 3.1 Hamiltonian

$$
\hat H = -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + V(x),\qquad
V(x) = \begin{cases} -V_0, & |x| < a,\\ 0, & |x| > a,\end{cases}\qquad V_0>0 .
$$

We look for **bound states** with $-V_0 < E < 0$ (no state can have $E<-V_0$, since then $\langle \hat T\rangle<0$).

### 3.2 Boundary and matching conditions

* **Normalizability:** $\psi(x)\to 0$ as $|x|\to\infty$.
* **Matching at $x=\pm a$:** integrating the TISE over $[a-\epsilon, a+\epsilon]$ shows that $\psi'$ jumps by $\frac{2m}{\hbar^2}\int(V-E)\psi\,dx\to0$, since $V$ is *finite*. Hence **$\psi$ and $\psi'$ are continuous**, while $\psi''$ jumps together with $V$.
* **Parity:** $V(-x)=V(x)$, so $\hat H$ commutes with parity, and the (non-degenerate) bound states are either even or odd.

### 3.3 Symbols and parameters

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar,\ m$ | reduced Planck constant, mass | `HBAR = MASS = 1` |
| $a$ | half-width of the well | `A_HALF = 1` |
| $V_0$ | depth of the well | `V0 = 15` |
| $k$ | wavenumber inside, $k=\sqrt{2m(E+V_0)}/\hbar$ | — |
| $\kappa$ | decay constant outside, $\kappa=\sqrt{-2mE}/\hbar$ | — |
| $z,\ z_0$ | $z = ka$, $z_0 = a\sqrt{2mV_0}/\hbar$ (dimensionless well strength) | $z_0=\sqrt{30}\approx5.48$ |
| $X$ | half-length of the truncated computational domain $[-X, X]$ | varies |
| $h$ | grid spacing | varies |
""")

code(STANDARD_IMPORTS + r'''
from scipy.optimize import brentq

# Physical parameters (natural units hbar = m = 1, lengths in units of the half-width a).
HBAR = 1.0
MASS = 1.0
A_HALF = 1.0
V0 = 15.0

z0 = A_HALF * np.sqrt(2 * MASS * V0) / HBAR
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
print(f"z0 = {z0:.6f}")


def potential(x, V0=V0, a=A_HALF):
    """Finite square well: -V0 for |x| < a, 0 outside."""
    return np.where(np.abs(x) < a, -V0, 0.0)
''')

# ---------------------------------------------------------------------------
md(r"""
## 4. Analytical derivation

### 4.1 Solutions in each region

* **Inside** ($|x|<a$): $\psi'' = -k^2\psi$, so $\psi = A\cos kx + B\sin kx$.
* **Outside** ($|x|>a$): $\psi'' = \kappa^2\psi$, and normalizability selects $\psi = Ce^{-\kappa|x|}$ (the growing exponential is discarded).

The two parameters are tied together by energy conservation:

$$
k^2 + \kappa^2 = \frac{2mV_0}{\hbar^2}\quad\Longleftrightarrow\quad z^2 + (\kappa a)^2 = z_0^2 .
$$

### 4.2 Matching → transcendental equations

Continuity of $\psi$ and $\psi'$ at $x=a$ is equivalent to continuity of $\psi$ and of the **logarithmic derivative**
$\psi'/\psi$, which does not depend on the unknown amplitudes:

* **Even states** ($\psi=A\cos kx$ inside): $\;-k\tan(ka) = -\kappa$, i.e.

$$
\boxed{z\tan z = \sqrt{z_0^2 - z^2}}
$$

* **Odd states** ($\psi=B\sin kx$ inside): $\;k\cot(ka) = -\kappa$, i.e.

$$
\boxed{-z\cot z = \sqrt{z_0^2 - z^2}}
$$

The energy follows from $E = \dfrac{\hbar^2z^2}{2ma^2} - V_0$. Parity makes the conditions at $x=-a$ automatically satisfied.

### 4.3 Counting bound states

The left-hand sides $z\tan z$ (even) and $-z\cot z$ (odd) increase from $0$ to $+\infty$ on the alternating intervals
$z\in[n\pi/2, (n+1)\pi/2)$, with even states for even $n$ and odd states for odd $n$. The right-hand side is a
quarter circle of radius $z_0$, which decreases from $z_0$ to $0$. Hence there is **exactly one root in every interval
that starts below $z_0$**, and

$$
N_\text{bound} = \left\lceil \frac{2z_0}{\pi}\right\rceil .
$$

Consequences:
* **In 1D an attractive square well always has at least one bound state** (the even ground state), however shallow it is.
* A new state appears whenever $z_0$ passes an integer multiple of $\pi/2$. At that moment it sits exactly at $E=0$ with $\kappa=0$, i.e. it is not yet localized.
* **Deep-well limit** $z_0\to\infty$: the roots approach $z_n\to n\pi/2$, i.e. $k_n\to n\pi/(2a)$. These are the infinite-well wavenumbers for width $2a$ (QM-01).

### 4.4 Normalization

For an even state, $\psi = A\cos kx$ inside and $\psi = A\cos(ka)\,e^{-\kappa(|x|-a)}$ outside, so

$$
\frac{1}{A^2} = a + \frac{\sin 2ka}{2k} + \frac{\cos^2 ka}{\kappa},
$$

and for an odd state ($\sin$ instead of $\cos$) $\;1/B^2 = a - \frac{\sin 2ka}{2k} + \frac{\sin^2 ka}{\kappa}$.

### 4.5 Penetration depth

The probability density decays outside as $e^{-2\kappa(|x|-a)}$. The **penetration depth** $\delta = 1/\kappa =
\hbar/\sqrt{2m|E|}$ diverges as $E\to0^-$: weakly bound states are very extended. This will control how large the
computational domain must be (§5.4).

The next cell checks the matching algebra symbolically.
""")

code(r'''
# Symbolic check: the log-derivative matching reproduces the transcendental equations.
x_s, k_s, kap_s, a_s = smp.symbols("x k kappa a", positive=True)
inside_even, inside_odd = smp.cos(k_s * x_s), smp.sin(k_s * x_s)
outside = smp.exp(-kap_s * x_s)

def log_derivative(f):
    return smp.simplify(smp.diff(f, x_s) / f)

# Even: psi'/psi matches at x = a  <=>  -k tan(ka) = -kappa
cond_even = smp.simplify((log_derivative(inside_even) - log_derivative(outside)).subs(x_s, a_s))
cond_odd = smp.simplify((log_derivative(inside_odd) - log_derivative(outside)).subs(x_s, a_s))
print("even matching:", cond_even, "= 0")
print("odd  matching:", cond_odd, "= 0")
assert smp.simplify(cond_even - (kap_s - k_s * smp.tan(a_s * k_s))) == 0
assert smp.simplify(cond_odd - (kap_s + k_s / smp.tan(a_s * k_s))) == 0
print("Matching conditions verified.")
''')

md(r"""
### 4.6 Reference solution by root finding

The transcendental equations cannot be solved in closed form, but each root is **bracketed** in a known interval, so
Brent's method (`scipy.optimize.brentq`) finds it to machine precision. To avoid the poles of $\tan$ and $\cot$ we
solve the equivalent pole-free forms $z\sin z - \sqrt{z_0^2-z^2}\cos z = 0$ (even) and
$z\cos z + \sqrt{z_0^2-z^2}\sin z = 0$ (odd). These roots are the **reference values** for all numerical methods.
""")

code(r'''
def exact_bound_states(V0=V0, a=A_HALF, hbar=HBAR, mass=MASS):
    """Bound-state energies of the finite square well by bracketed root finding.

    Returns arrays (E, z, parity) sorted by energy; parity is +1 (even) or -1 (odd).
    """
    z0 = a * np.sqrt(2 * mass * V0) / hbar
    even = lambda z: z * np.sin(z) - np.sqrt(max(z0**2 - z**2, 0.0)) * np.cos(z)
    odd = lambda z: z * np.cos(z) + np.sqrt(max(z0**2 - z**2, 0.0)) * np.sin(z)
    E, Z, P = [], [], []
    n = 0
    while n * np.pi / 2 < z0:
        lo, hi = n * np.pi / 2, min((n + 1) * np.pi / 2, z0)
        f = even if n % 2 == 0 else odd
        z = brentq(f, lo + 1e-14, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps)
        Z.append(z)
        E.append(hbar**2 * z**2 / (2 * mass * a**2) - V0)
        P.append(+1 if n % 2 == 0 else -1)
        n += 1
    return np.array(E), np.array(Z), np.array(P)


def exact_wavefunction(x, E, parity, V0=V0, a=A_HALF, hbar=HBAR, mass=MASS):
    """Normalized analytical bound state (sign chosen positive just inside x = +a for even, x -> 0+ slope > 0 for odd)."""
    k = np.sqrt(2 * mass * (E + V0)) / hbar
    kap = np.sqrt(-2 * mass * E) / hbar
    trig_in = np.cos if parity > 0 else np.sin
    s = 1.0 if parity > 0 else -1.0
    norm = 1.0 / np.sqrt(a + s * np.sin(2 * k * a) / (2 * k) + trig_in(k * a) ** 2 / kap)
    ax = np.abs(x)
    inside = trig_in(k * x)
    outside = trig_in(k * a) * np.exp(-kap * (ax - a)) * (np.sign(x) if parity < 0 else 1.0)
    return norm * np.where(ax < a, inside, outside)


E_exact, z_exact, parity_exact = exact_bound_states()
n_bound = len(E_exact)
print(f"Number of bound states: {n_bound}  (ceil(2 z0/pi) = {int(np.ceil(2 * z0 / np.pi))})")
print(f"{'n':>2} {'parity':>7} {'z':>14} {'E_n':>18} {'1/kappa':>10}")
for i in range(n_bound):
    print(f"{i+1:>2} {'even' if parity_exact[i] > 0 else 'odd':>7} {z_exact[i]:>14.10f} {E_exact[i]:>18.12f}"
          f" {HBAR / np.sqrt(-2 * MASS * E_exact[i]):>10.4f}")

# Check normalization of the analytical states by quadrature.
x_q = np.linspace(-15, 15, 300001)
norms = [np.trapezoid(exact_wavefunction(x_q, E_exact[i], parity_exact[i])**2, x_q) for i in range(n_bound)]
print("norms:", np.round(norms, 10))
assert n_bound == int(np.ceil(2 * z0 / np.pi))
assert np.allclose(norms, 1.0, atol=1e-8)
''')

code(r'''
# Graphical solution of the transcendental equations.
z = np.linspace(1e-4, z0, 4000)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
lhs_even = z * np.tan(z)
lhs_odd = -z / np.tan(z)
# Mask the branches near the poles so they are not joined by vertical lines.
lhs_even[np.abs(np.cos(z)) < 0.03] = np.nan
lhs_odd[np.abs(np.sin(z)) < 0.03] = np.nan
ax.plot(z, lhs_even, label=r"$z\tan z$ (even)")
ax.plot(z, lhs_odd, label=r"$-z\cot z$ (odd)")
ax.plot(z, np.sqrt(z0**2 - z**2), "k", lw=2, label=r"$\sqrt{z_0^2-z^2}$")
ax.plot(z_exact, np.sqrt(z0**2 - z_exact**2), "ro", ms=7, label="bound states")
for n in range(1, int(2 * z0 / np.pi) + 1):
    ax.axvline(n * np.pi / 2, color="gray", lw=0.6, ls=":")
ax.set_ylim(0, 1.3 * z0)
ax.set_xlim(0, z0 * 1.02)
ax.set_xlabel("$z = ka$")
ax.set_title(f"Graphical solution, $z_0 = {z0:.3f}$: {n_bound} bound states")
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.show()
''')

md(r"""
### 4.7 Physical scale: a GaAs quantum well

For an electron in GaAs the effective mass is $m^*\approx0.067\,m_e$. A typical AlGaAs/GaAs conduction-band offset of
order $0.2$–$0.3\,$eV gives the well depth. We take $V_0=0.25\,$eV and a width $2a = 10\,$nm as an illustrative example.
""")

code(r'''
m_eff = 0.067 * constants.m_e
V0_SI = 0.25 * constants.electron_volt
a_SI = 5e-9
z0_SI = a_SI * np.sqrt(2 * m_eff * V0_SI) / constants.hbar
E_SI, _, _ = exact_bound_states(V0=V0_SI, a=a_SI, hbar=constants.hbar, mass=m_eff)
print(f"z0 = {z0_SI:.3f}  ->  {len(E_SI)} bound states")
print("binding energies below the barrier top [meV]:", np.round(E_SI / constants.electron_volt * 1e3, 1))
E_inf = (np.arange(1, len(E_SI) + 1) * np.pi * constants.hbar / (2 * a_SI))**2 / (2 * m_eff) - V0_SI
print("infinite-well estimate                    [meV]:", np.round(E_inf / constants.electron_volt * 1e3, 1))
''')

md(r"""
The infinite-well estimate overestimates every level, increasingly so for higher states: the wavefunction leaks
into the barrier and the *effective* width of the well is larger than $2a$.
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Numerical methods

### 5.1 Finite differences on a truncated domain

#### 5.1.1 Truncation

A grid cannot cover $(-\infty,\infty)$. We replace the problem by the same Hamiltonian on $[-X, X]$ with
$\psi(\pm X)=0$, i.e. we put the finite well **inside a large infinite well**. Since bound states decay like
$e^{-\kappa|x|}$, this introduces an error that is exponentially small in $\kappa(X-a)$ (quantified in §5.4). Then we
apply the three-point FD Hamiltonian of QM-01:

$$
\mathsf H_{jj} = \frac{\hbar^2}{mh^2} + V_j,\qquad \mathsf H_{j,j\pm1} = -\frac{\hbar^2}{2mh^2},\qquad h = \frac{2X}{N+1}.
$$

#### 5.1.2 The discontinuity problem

In QM-01 the FD error was $O(h^2)$ because the Taylor expansion assumed a smooth $\psi$. Here $\psi''$ **jumps** at
$x = \pm a$, and the stencil straddling the jump is only first-order accurate there. How much damage this does depends
on how $V$ is sampled:

1. **Naive sampling** $V_j = V(x_j)$: the effective well width depends on where the grid points fall relative to $x=\pm a$ and changes by $O(h)$. The eigenvalues are then only $O(h)$ accurate (and converge erratically).
2. **Interface-aware sampling:** place grid points exactly on $x=\pm a$ and assign them the mean value $V(\pm a) = -V_0/2$. Equivalently, use the **cell average** $V_j = \frac1h\int_{x_j-h/2}^{x_j+h/2}V\,dx$, which also works when the points are not aligned. The effective width is then exact and the $O(h)$ error cancels, leaving $O(h^2)$.

Let us verify this.
""")

code(r'''
def fd_hamiltonian(N, X, V_mode="cell", V0=V0, a=A_HALF, hbar=HBAR, mass=MASS, shift=0.0):
    """Sparse 3-point FD Hamiltonian on [-X, X] with Dirichlet walls.

    V_mode = "naive": V_j = V(x_j)
    V_mode = "cell" : V_j = cell average of V over [x_j - h/2, x_j + h/2]
                      (equals -V0/2 on a grid point that sits exactly on the edge)
    shift: displaces the well centre to x = shift (used to test sensitivity to grid placement)
    """
    h = 2 * X / (N + 1)
    x = -X + h * np.arange(1, N + 1)
    xs = x - shift
    if V_mode == "naive":
        V = potential(xs, V0, a)
    elif V_mode == "cell":
        overlap = np.clip(np.minimum(xs + h / 2, a) - np.maximum(xs - h / 2, -a), 0.0, h)
        V = -V0 * overlap / h
    else:
        raise ValueError(V_mode)
    t = hbar**2 / (2 * mass * h**2)
    H = sp.diags([-t * np.ones(N - 1), 2 * t + V, -t * np.ones(N - 1)], [-1, 0, 1], format="csc")
    return H, x, h


def solve_fd(N, X, k, V_mode="cell", **kw):
    """k lowest eigenpairs (shift-invert around the well bottom), eigenvectors normalized on the grid."""
    H, x, h = fd_hamiltonian(N, X, V_mode, **kw)
    E, vecs = spla.eigsh(H, k=k, sigma=-kw.get("V0", V0), which="LM")
    order = np.argsort(E)
    vecs = vecs[:, order] / np.sqrt(h)
    return E[order], vecs, x, h


X_box = 8.0
print(f"{'points per a':>13} {'max |err| naive':>16} {'max |err| cell avg':>19}")
M_list = np.array([4, 8, 16, 32, 64, 128])
err_naive, err_cell = [], []
for M in M_list:
    N = int(round(2 * X_box * M)) - 1                     # grid points fall exactly on x = +/- a
    E_n, *_ = solve_fd(N, X_box, n_bound, "naive")
    E_c, *_ = solve_fd(N, X_box, n_bound, "cell")
    err_naive.append(np.max(np.abs(E_n - E_exact)))
    err_cell.append(np.max(np.abs(E_c - E_exact)))
    print(f"{M:>13d} {err_naive[-1]:>16.3e} {err_cell[-1]:>19.3e}")
err_naive, err_cell = np.array(err_naive), np.array(err_cell)
p_naive = np.log2(err_naive[:-1] / err_naive[1:])
p_cell = np.log2(err_cell[:-1] / err_cell[1:])
print("orders naive:", np.round(p_naive, 2))
print("orders cell :", np.round(p_cell, 2))
assert np.all(p_naive[-3:] < 1.2) and np.allclose(p_cell[-3:], 2.0, atol=0.05)
''')

code(r'''
# Misaligned grids: the cell average keeps second order, naive sampling is erratic.
offsets = np.linspace(0, 1, 11)[:-1]          # shift of the grid relative to the well edge, in units of h
M = 32
h = A_HALF / M
errs = {"naive": [], "cell": []}
N = int(round(2 * X_box * M)) - 1
for s in offsets:
    for mode in errs:
        E_m, *_ = solve_fd(N, X_box, n_bound, mode, shift=s * h)   # move the well by s*h relative to the grid
        errs[mode].append(np.max(np.abs(E_m - E_exact)))
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for mode, mk in [("naive", "o-"), ("cell", "s-")]:
    ax.semilogy(offsets, errs[mode], mk, label=mode)
ax.set_xlabel("grid offset relative to the well edge [units of $h$]")
ax.set_ylabel("max |E error|")
ax.set_title(f"Sensitivity to grid placement ({M} points per $a$)")
ax.legend()
plt.tight_layout()
plt.show()
print(f"naive: error varies by a factor {max(errs['naive']) / min(errs['naive']):.0f} with grid placement")
print(f"cell : error varies by a factor {max(errs['cell']) / min(errs['cell']):.1f}")
''')

md(r"""
**Lesson.** A discretization is only as accurate as its treatment of the least smooth feature of the problem. With
the cell average, FD is second order again and insensitive to where the grid points fall. Naive sampling is first
order, and its error changes by about an order of magnitude depending on the grid offset. Such an *erratic* convergence
history is a typical symptom of an unresolved discontinuity.

**Advantages and limitations of FD here.** Simple, robust, and gives all bound states at once together with their
wavefunctions. However, it needs a truncated box (error $\propto e^{-2\kappa(X-a)}$, §5.4), spends most grid points in
the barrier region where little happens, and is limited to second order.
""")

# ---------------------------------------------------------------------------
md(r"""
### 5.2 The Numerov method (matrix form)

#### 5.2.1 Derivation

Write the TISE as $\psi'' = f(x)\psi$ with $f(x) = \frac{2m}{\hbar^2}[V(x)-E]$. From QM-01,

$$
\frac{\psi_{j+1} - 2\psi_j + \psi_{j-1}}{h^2} = \psi''_j + \frac{h^2}{12}\psi^{(4)}_j + O(h^4).
$$

The trick of Numerov (1924) is that the differential equation itself gives $\psi^{(4)} = (f\psi)''$, which can be
approximated by the same three-point stencil applied to $f\psi$, with an error that only enters at $O(h^4)$:

$$
\psi^{(4)}_j = \frac{(f\psi)_{j+1} - 2(f\psi)_j + (f\psi)_{j-1}}{h^2} + O(h^2).
$$

Substituting $\psi''_j = f_j\psi_j$ and collecting terms gives the **Numerov relation**, with local error $O(h^6)$:

$$
\boxed{\Big(1 - \tfrac{h^2}{12}f_{j+1}\Big)\psi_{j+1} - 2\Big(1 + \tfrac{5h^2}{12}f_j\Big)\psi_j + \Big(1 - \tfrac{h^2}{12}f_{j-1}\Big)\psi_{j-1} = 0}
$$

#### 5.2.2 Matrix form

Collect the relation for $j=1..N$ with $\psi_0=\psi_{N+1}=0$. Define the tridiagonal matrices

$$
\mathsf A = \frac{1}{h^2}\operatorname{tridiag}(1,-2,1),\qquad \mathsf B = \frac{1}{12}\operatorname{tridiag}(1,10,1).
$$

The Numerov relation reads $\mathsf A\boldsymbol\psi = \mathsf B\,(\mathsf f\boldsymbol\psi)$ with $\mathsf f =
\operatorname{diag}(f_j)$. Inserting $f_j = \frac{2m}{\hbar^2}(V_j - E)$ gives a **generalized eigenvalue problem**
(Pillai, Goglio & Walker 2012):

$$
\boxed{\Big[-\frac{\hbar^2}{2m}\mathsf A + \mathsf B\mathsf V\Big]\boldsymbol\psi = E\,\mathsf B\boldsymbol\psi}
$$

It costs the same as FD (all matrices are tridiagonal) but is **fourth-order** accurate for smooth potentials. The
left-hand matrix is not symmetric ($\mathsf B\mathsf V\ne\mathsf V\mathsf B$), so we use the general sparse solver
`eigs`. $\mathsf B$ is symmetric positive definite, and the eigenvalues come out real to round-off.

#### 5.2.3 First test: a smooth potential

Before applying it to the square well, we check the fourth-order claim on the harmonic oscillator
$V = \tfrac12x^2$, where $E_n = n + \tfrac12$ exactly (derived in QM-03).
""")

code(r'''
def numerov_matrices(N, X):
    """Tridiagonal Numerov matrices A (second difference) and B ((1,10,1)/12) on [-X, X]."""
    h = 2 * X / (N + 1)
    x = -X + h * np.arange(1, N + 1)
    e = np.ones(N)
    A = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1]) / h**2
    Bm = sp.diags([e[:-1], 10 * e, e[:-1]], [-1, 0, 1]) / 12.0
    return A.tocsc(), Bm.tocsc(), x, h


def solve_numerov_matrix(N, X, k, V_values_fn, sigma, hbar=HBAR, mass=MASS):
    """k eigenvalues of the matrix Numerov problem closest to sigma.

    V_values_fn(x, h) returns the potential sampled on the grid.
    """
    A, Bm, x, h = numerov_matrices(N, X)
    H = -hbar**2 / (2 * mass) * A + Bm @ sp.diags(V_values_fn(x, h))
    E = spla.eigs(H.tocsc(), k=k, M=Bm, sigma=sigma, which="LM", return_eigenvectors=False)
    assert np.max(np.abs(E.imag)) < 1e-8 * np.max(np.abs(E.real))
    return np.sort(E.real)


def fd_generic(N, X, k, V_values_fn, sigma, hbar=HBAR, mass=MASS):
    """k eigenvalues of the 3-point FD Hamiltonian closest to sigma, for a sampled potential."""
    h = 2 * X / (N + 1)
    x = -X + h * np.arange(1, N + 1)
    t = hbar**2 / (2 * mass * h**2)
    H = sp.diags([-t * np.ones(N - 1), 2 * t + V_values_fn(x, h), -t * np.ones(N - 1)], [-1, 0, 1], format="csc")
    return np.sort(spla.eigsh(H, k=k, sigma=sigma, which="LM", return_eigenvectors=False))


ho = lambda x, h: 0.5 * x**2
E_ho = np.arange(4) + 0.5
print(f"{'N':>6} {'FD err':>11} {'Numerov err':>12}")
e_fd_ho, e_nu_ho = [], []
for q in range(5, 11):
    N = 2**q - 1
    e_fd_ho.append(np.max(np.abs(fd_generic(N, 8.0, 4, ho, 0.0) - E_ho)))
    e_nu_ho.append(np.max(np.abs(solve_numerov_matrix(N, 8.0, 4, ho, 0.0) - E_ho)))
    print(f"{N:>6} {e_fd_ho[-1]:>11.3e} {e_nu_ho[-1]:>12.3e}")
p_fd_ho = np.log2(np.array(e_fd_ho[:-1]) / np.array(e_fd_ho[1:]))
p_nu_ho = np.log2(np.array(e_nu_ho[:-1]) / np.array(e_nu_ho[1:]))
print("orders FD     :", np.round(p_fd_ho, 2))
print("orders Numerov:", np.round(p_nu_ho, 2))
assert np.allclose(p_nu_ho[1:4], 4.0, atol=0.1)
''')

md(r"""
#### 5.2.4 Numerov on the finite square well

Now the same method on the discontinuous potential, with the interface-aware (cell-averaged) sampling.
""")

code(r'''
cell_avg = lambda x, h: -V0 * np.clip(np.minimum(x + h / 2, A_HALF) - np.maximum(x - h / 2, -A_HALF), 0, h) / h
err_nu_sw = []
for M in M_list:
    N = int(round(2 * X_box * M)) - 1
    err_nu_sw.append(np.max(np.abs(solve_numerov_matrix(N, X_box, n_bound, cell_avg, -V0) - E_exact)))
err_nu_sw = np.array(err_nu_sw)
p_nu_sw = np.log2(err_nu_sw[:-1] / err_nu_sw[1:])
print(f"{'points per a':>13} {'FD (cell)':>11} {'Numerov (cell)':>15}")
for M, e1, e2 in zip(M_list, err_cell, err_nu_sw):
    print(f"{M:>13d} {e1:>11.3e} {e2:>15.3e}")
print("Numerov orders on the square well:", np.round(p_nu_sw, 2))
assert np.all(p_nu_sw[-3:] < 2.3)
''')

md(r"""
**The fourth order is lost.** The Numerov derivation needs $\psi^{(4)} = (f\psi)''$ to be bounded and approximated by a
smooth difference quotient, but $f$ jumps at $x=\pm a$. The interface error therefore dominates, and Numerov is only
second order here, with a somewhat smaller constant than FD.

> **General principle.** The order of a method is a statement about *smooth* problems. Near discontinuities, kinks or
> singularities (e.g. the Coulomb potential, 3D-03), every fixed-stencil method degrades. The cure is to **treat the
> singular point exactly** and use the high-order method only where the solution is smooth. The shooting method does
> exactly this.
""")

# ---------------------------------------------------------------------------
md(r"""
### 5.3 The shooting method

#### 5.3.1 Idea

Instead of diagonalizing a matrix, we treat the TISE as an **initial value problem** for a trial energy $E$.
We integrate $\psi$ across the domain and adjust $E$ until the solution satisfies the boundary condition at the far
end, as if we were adjusting the angle of a cannon until the shot hits the target. Bound-state energies are then the
roots of a scalar **mismatch function** $g(E)$.

#### 5.3.2 Design choices, derived from the physics

1. **Integrate inwards from the forbidden region.** In the barrier both $e^{-\kappa x}$ and $e^{+\kappa x}$ solve the
   equation. Integrating *outwards* (towards large $|x|$), any tiny admixture of the growing solution is amplified
   like $e^{\kappa x}$, so round-off destroys the physical solution. Integrating *inwards*, the unwanted solution
   decays: the integration is **stable**.
2. **Use the exact exterior solution.** For $x\ge a$, $V=0$ and $\psi = e^{-\kappa(x-a)}$ exactly (up to normalization). This gives
   exact starting data $\psi(a)=1$, $\psi'(a)=-\kappa$, so there is **no domain truncation** and the discontinuity sits
   exactly at the start of the integration.
3. **Use parity at the centre.** Integrate from $x=a$ to $x=0$ (and one step beyond) and impose
   * even states: $\psi'(0)=0$, imposed exactly on the grid as $g_+(E) = \psi(-h) - \psi(h) = 0$;
   * odd states: $g_-(E) = \psi(0) = 0$.

   Both mismatch functions are smooth in $E$ (no poles), so roots can be bracketed by a coarse scan and refined with `brentq`.
4. **Numerov inside the well.** On $[0, a]$ the potential is smooth (constant), so Numerov is fourth order there.

#### 5.3.3 Starting values

Numerov is a two-step recursion: it needs $\psi(a)$ *and* $\psi(a-h)$. We obtain $\psi(a-h)$ from a Taylor series
using the one-sided (inside) value $f_\text{in} = \frac{2m}{\hbar^2}(-V_0 - E)$ and the equation itself
($\psi''=f\psi$, $\psi'''=f\psi'$, $\psi^{(4)}=f^2\psi$, $\psi^{(5)} = f^2\psi'$):

$$
\psi(a-h) = \psi_a\Big(1 + \tfrac{h^2f}{2} + \tfrac{h^4f^2}{24}\Big) - h\psi'_a\Big(1 + \tfrac{h^2 f}{6} + \tfrac{h^4f^2}{120}\Big) + O(h^6).
$$

The local error $O(h^6)$ matches that of Numerov, so the global error stays $O(h^4)$.

#### 5.3.4 Algorithm

1. Choose $M$ steps across the half-well, $h=a/M$.
2. For a trial $E\in(-V_0,0)$: start at $x=a$ with the exact tail data, take the Taylor step, run Numerov down to $x=-h$, and evaluate $g_\pm(E)$.
3. Scan $E$ coarsely, detect sign changes of $g_\pm$, and refine each root with `brentq`.
4. Validate with **node counting**: the $n$-th state must have $n-1$ nodes (Sturm oscillation theorem).
""")

code(r'''
def numerov_inward(E, M, V0=V0, a=A_HALF, hbar=HBAR, mass=MASS):
    """Integrate psi from x = a (exact exterior data) to x = -h with Numerov, h = a/M.

    Returns (x, psi) with x[0] = a, x[M] = 0, x[M+1] = -h.
    """
    h = a / M
    x = a - h * np.arange(M + 2)
    f_in = 2 * mass / hbar**2 * (-V0 - E)          # constant inside the well
    kappa = np.sqrt(-2 * mass * E) / hbar
    psi = np.empty(M + 2)
    psi[0], dpsi = 1.0, -kappa                     # exact exterior data at x = a
    psi[1] = (psi[0] * (1 + h**2 * f_in / 2 + h**4 * f_in**2 / 24)
              - h * dpsi * (1 + h**2 * f_in / 6 + h**4 * f_in**2 / 120))
    c = h**2 / 12.0
    # Numerov with constant f inside: (1 - c f) psi_{j+1} = 2 (1 + 5 c f) psi_j - (1 - c f) psi_{j-1}
    w = 1 - c * f_in
    for j in range(1, M + 1):
        psi[j + 1] = (2 * (1 + 5 * c * f_in) * psi[j] - w * psi[j - 1]) / w
    return x, psi


def mismatch(E, parity, M):
    """g_+(E) = psi(-h) - psi(h) for even states, g_-(E) = psi(0) for odd states."""
    x, psi = numerov_inward(E, M)
    return psi[M + 1] - psi[M - 1] if parity > 0 else psi[M]


def shooting_bound_states(M, n_scan=400, V0=V0):
    """All bound states via scan + brentq on the even and odd mismatch functions."""
    E_grid = np.linspace(-V0 + 1e-9, -1e-9, n_scan)
    found = []
    for parity in (+1, -1):
        g = np.array([mismatch(E, parity, M) for E in E_grid])
        for i in np.nonzero(np.sign(g[:-1]) != np.sign(g[1:]))[0]:
            E_root = brentq(mismatch, E_grid[i], E_grid[i + 1], args=(parity, M), xtol=1e-14, rtol=1e-15)
            found.append((E_root, parity))
    found.sort()
    return np.array([e for e, _ in found]), np.array([p for _, p in found])


E_shoot, par_shoot = shooting_bound_states(M=200)
print(f"{'n':>2} {'parity':>7} {'E (shooting, M=200)':>22} {'E exact':>20} {'error':>10}")
for i in range(len(E_shoot)):
    print(f"{i+1:>2} {'even' if par_shoot[i] > 0 else 'odd':>7} {E_shoot[i]:>22.13f} {E_exact[i]:>20.13f}"
          f" {E_shoot[i] - E_exact[i]:>10.1e}")
assert len(E_shoot) == n_bound and np.all(par_shoot == parity_exact)
assert np.max(np.abs(E_shoot - E_exact)) < 1e-7
''')

code(r'''
# Mismatch functions and the "shooting" picture.
E_scan = np.linspace(-V0 + 1e-6, -1e-6, 800)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
for parity, lab in [(+1, r"even: $g_+(E)=\psi(-h)-\psi(h)$"), (-1, r"odd: $g_-(E)=\psi(0)$")]:
    g = np.array([mismatch(E, parity, 200) for E in E_scan])
    ax.plot(E_scan, g / np.max(np.abs(g)), label=lab)
ax.axhline(0, color="k", lw=0.8)
for E in E_exact:
    ax.axvline(E, color="r", lw=0.6, ls="--")
ax.set_xlabel("trial energy $E$")
ax.set_ylabel("mismatch (scaled)")
ax.set_title("Bound states are the zeros of the mismatch functions")
ax.legend(fontsize=9)

ax = axes[1]
E1 = E_exact[0]
for dE, style in [(-0.05, "--"), (0.0, "-"), (+0.05, ":")]:
    x_sh, psi_sh = numerov_inward(E1 + dE, 400)
    psi_full = np.concatenate((psi_sh[::-1][1:], [np.nan]))           # x from -h to a
    ax.plot(x_sh[::-1][1:], psi_sh[::-1][1:] / psi_sh[0], style, label=f"$E = E_1 {dE:+.2f}$")
ax.axvline(0, color="gray", lw=0.6)
ax.set_xlabel("$x/a$")
ax.set_ylabel(r"$\psi(x)/\psi(a)$")
ax.set_title(r"Inward integration: only $E=E_1$ gives $\psi'(0)=0$")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()
''')

code(r'''
# Node counting (Sturm oscillation theorem) on the reconstructed full wavefunctions.
def shooting_wavefunction(E, parity, M=400):
    """Full normalized wavefunction on [-X, X] assembled from the inward Numerov solution and the exact tail."""
    x_in, psi_in = numerov_inward(E, M)
    x_half, psi_half = x_in[: M + 1][::-1], psi_in[: M + 1][::-1]           # 0 ... a
    kappa = np.sqrt(-2 * MASS * E) / HBAR
    x_out = np.linspace(A_HALF, 8.0, 2000)[1:]
    psi_out = np.exp(-kappa * (x_out - A_HALF))
    xr = np.concatenate((x_half, x_out))
    pr = np.concatenate((psi_half, psi_out))
    x_full = np.concatenate((-xr[::-1], xr[1:]))
    p_full = np.concatenate((parity * pr[::-1], pr[1:]))
    p_full /= np.sqrt(np.trapezoid(p_full**2, x_full))
    return x_full, p_full


def count_nodes(x, psi, xmax=6.0):
    s = np.sign(psi[(np.abs(x) < xmax) & (np.abs(psi) > 1e-10)])
    return int(np.sum(s[1:] != s[:-1]))


nodes = []
for i, (E, p) in enumerate(zip(E_shoot, par_shoot)):
    xf, pf = shooting_wavefunction(E, p)
    nodes.append(count_nodes(xf, pf))
print("nodes:", nodes)
assert nodes == list(range(n_bound))
''')

code(r'''
# Convergence of the shooting method: fourth order, no truncation error.
M_shoot = np.array([8, 16, 32, 64, 128, 256])
err_shoot = []
for M in M_shoot:
    E_s = np.array([brentq(mismatch, E - 0.3, min(E + 0.3, -1e-9), args=(p, M), xtol=1e-15, rtol=1e-15)
                    for E, p in zip(E_exact, parity_exact)])
    err_shoot.append(np.max(np.abs(E_s - E_exact)))
err_shoot = np.array(err_shoot)
p_shoot = np.log2(err_shoot[:-1] / err_shoot[1:])
for M, e in zip(M_shoot, err_shoot):
    print(f"M = {M:4d} steps across the half-well:  max |E error| = {e:.3e}")
print("orders:", np.round(p_shoot, 3))
assert np.allclose(p_shoot[1:], 4.0, atol=0.1)
''')

md(r"""
The shooting method recovers clean **fourth-order** convergence: each halving of $h$ reduces the error 16-fold. With 256
steps across the half-well it reaches $\sim10^{-8}$, which would need more than half a million FD grid points, and it has no
domain-truncation error at all.

**Advantages and limitations of shooting**

| Advantages | Limitations |
|---|---|
| Very accurate (high-order integrator, exact treatment of interfaces and tails) | One root search per state; needs good brackets |
| No large matrix; memory $O(M)$ | Must integrate in the stable direction; needs care for general (non-symmetric) potentials (matching at a turning point) |
| Node counting identifies each state unambiguously | Does not generalize easily to 2D/3D or to many-body problems, where matrix methods dominate |
""")

# ---------------------------------------------------------------------------
md(r"""
### 5.4 Domain truncation and spurious continuum states

#### 5.4.1 Truncation error

Putting the system in a box $[-X, X]$ raises every bound-state energy, because the box squeezes the tail. To leading
order the shift is proportional to the probability "cut off" at the walls:

$$
\Delta E_n \propto e^{-2\kappa_n (X-a)} .
$$

Weakly bound states (small $\kappa$) need the largest boxes. We measure this with a fine FD grid, so that the
discretization error is negligible compared with the truncation error.
""")

code(r'''
X_list = np.linspace(1.5, 7.0, 12)
M_fine = 64
trunc_err = []
for X in X_list:
    N = int(round(2 * X * M_fine)) - 1
    E_x, *_ = solve_fd(N, X, n_bound, "cell")
    E_inf_box, *_ = solve_fd(int(round(2 * 12.0 * M_fine)) - 1, 12.0, n_bound, "cell")   # same h, huge box
    trunc_err.append(E_x - E_inf_box)
trunc_err = np.array(trunc_err)
kappas = np.sqrt(-2 * MASS * E_exact) / HBAR

fig, ax = plt.subplots(figsize=(6.8, 4))
for i in range(n_bound):
    line, = ax.semilogy(X_list, np.abs(trunc_err[:, i]), "o", ms=4, label=f"$n={i+1}$, $\\kappa={kappas[i]:.2f}$")
    ref = np.abs(trunc_err[2, i]) * np.exp(-2 * kappas[i] * (X_list - X_list[2]))
    ax.semilogy(X_list, ref, "-", color=line.get_color(), lw=0.8)
ax.set_ylim(1e-14, 10)
ax.set_xlabel("box half-length $X/a$")
ax.set_ylabel(r"$E_n(X) - E_n(\infty)$")
ax.set_title(r"Truncation error: points = FD, lines $\propto e^{-2\kappa_n X}$")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# Fitted decay rates versus 2 kappa (use the range above the round-off level).
fit_rates = []
for i in range(n_bound):
    mask = np.abs(trunc_err[:, i]) > 1e-10
    slope = np.polyfit(X_list[mask], np.log(np.abs(trunc_err[mask, i])), 1)[0]
    fit_rates.append(-slope)
print("fitted decay rates:", np.round(fit_rates, 3))
print("2 kappa_n         :", np.round(2 * kappas, 3))
assert np.allclose(fit_rates, 2 * kappas, rtol=0.05)
''')

md(r"""
#### 5.4.2 Spurious "continuum" states

The FD matrix has $N$ eigenvalues, but the physical well has only $n_\text{bound}$ bound states. The remaining
eigenvalues with $E>0$ are **states of the box**, not of the well. They are standing waves between the artificial
walls at $\pm X$, i.e. the continuum discretized by the truncation. Their spacing shrinks like $1/X^2$ as the box
grows, approaching the true continuum. They are the right tool for scattering (Module 6) only after careful
treatment; for bound-state calculations they must be recognized and discarded.
""")

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
for X, mk in [(4.0, "o"), (8.0, "s"), (16.0, "^")]:
    N = int(round(2 * X * 16)) - 1
    E_all, *_ = solve_fd(N, X, n_bound + 8, "cell")
    ax.plot(np.arange(1, len(E_all) + 1), E_all, mk + "-", ms=4, lw=0.8, label=f"$X = {X:g}a$")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("eigenvalue index")
ax.set_ylabel("$E$")
ax.set_title(f"Bound states ($E<0$) are box-independent;\n$E>0$ states crowd together as $X$ grows")
ax.legend()

ax = axes[1]
X = 8.0
N = int(round(2 * X * 16)) - 1
E_all, vecs, x_all, h_all = solve_fd(N, X, n_bound + 3, "cell")
for idx in [n_bound - 1, n_bound, n_bound + 2]:
    tag = "bound" if E_all[idx] < 0 else "box state"
    ax.plot(x_all, vecs[:, idx]**2, label=f"$E = {E_all[idx]:.2f}$ ({tag})")
ax.axvspan(-A_HALF, A_HALF, color="0.9")
ax.set_xlabel("$x/a$")
ax.set_ylabel(r"$|\psi|^2$")
ax.set_title("A box state fills the whole computational domain")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()
''')

# ---------------------------------------------------------------------------
md(r"""
## 6. Comparison of numerical methods

All methods use $V_0 = 15$, $a = 1$ (4 bound states). For the grid methods the box is large enough ($X = 8a$) that
truncation is negligible. We compare the maximal error of the four bound-state energies as a function of the grid
spacing $h$, and the cost of reaching $10^{-6}$.
""")

code(r'''
h_grid = A_HALF / M_list
h_shoot = A_HALF / M_shoot
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(h_grid, err_naive, "o-", label="FD, naive sampling")
ax.loglog(h_grid, err_cell, "s-", label="FD, cell average")
ax.loglog(h_grid, err_nu_sw, "^-", label="matrix Numerov, cell average")
ax.loglog(h_shoot, err_shoot, "D-", label="shooting (Numerov + exact tail)")
ax.loglog(h_grid, err_cell[0] * (h_grid / h_grid[0])**2, "k--", lw=0.8, label=r"$\propto h^2$")
ax.loglog(h_shoot, err_shoot[0] * (h_shoot / h_shoot[0])**4, "k:", lw=0.8, label=r"$\propto h^4$")
ax.set_xlabel("grid spacing $h/a$")
ax.set_ylabel("max |error| of the 4 bound-state energies")
ax.invert_xaxis()
ax.legend(fontsize=9)
ax.set_title("Finite square well: convergence of all methods")
plt.tight_layout()
plt.show()
''')

code(r'''
def time_it(fn, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


target = 1e-6
rows = []
# FD (cell average): error ~ C h^2 -> estimate the required M, then verify.
C_fd = err_cell[-1] * M_list[-1]**2
M_fd = int(np.ceil(1.05 * np.sqrt(C_fd / target)))
N_fd = int(round(2 * X_box * M_fd)) - 1
t_fd, E_fd_t = time_it(lambda: solve_fd(N_fd, X_box, n_bound, "cell")[0], repeats=1)
rows.append(("FD, cell average", N_fd, np.max(np.abs(E_fd_t - E_exact)), t_fd))
C_nu = err_nu_sw[-1] * M_list[-1]**2
M_nu = int(np.ceil(1.05 * np.sqrt(C_nu / target)))
N_nu = int(round(2 * X_box * M_nu)) - 1
t_nu, E_nu_t = time_it(lambda: solve_numerov_matrix(N_nu, X_box, n_bound, cell_avg, -V0), repeats=1)
rows.append(("matrix Numerov, cell avg.", N_nu, np.max(np.abs(E_nu_t - E_exact)), t_nu))
M_sh = int(M_shoot[np.argmax(err_shoot < target)])
t_sh, E_sh_t = time_it(lambda: shooting_bound_states(M_sh, n_scan=100)[0])
rows.append(("shooting (Numerov)", M_sh, np.max(np.abs(E_sh_t - E_exact)), t_sh))

print(f"Target: all bound-state energies to {target:.0e}\n")
print(f"{'method':<28} {'grid points':>12} {'max error':>11} {'time [s]':>10}")
for name, n_pts, err, t in rows:
    print(f"{name:<28} {n_pts:>12d} {err:>11.2e} {t:>10.3f}")
assert rows[2][2] < target and rows[2][1] < rows[0][1] / 300
''')

md(r"""
| Criterion | FD (naive) | FD (cell average) | Matrix Numerov | Shooting (Numerov + exact tail) |
|---|---|---|---|---|
| Order on this problem | 1 (erratic) | 2 | 2 (4 for smooth $V$) | 4 |
| Domain truncation | yes, $e^{-2\kappa X}$ | yes | yes | **none** (exact tail) |
| Output | all states + vectors | all states + vectors | all states | one state per root search |
| Cost | $O(N)$ sparse | $O(N)$ sparse | $O(N)$ sparse, non-symmetric | $O(M)$ per evaluation × ~50 evaluations |
| Robustness | sensitive to grid placement | robust | robust | needs brackets and stable direction |
| Generalization | any $V$, 2D/3D | any $V$, 2D/3D | 1D (radial) problems | 1D and radial problems |

**Conclusions**

1. **Smoothness determines accuracy.** Treating the discontinuity correctly (cell averaging) matters more than the formal order of the method.
2. **High order pays off only where the solution is smooth.** Numerov is fourth order for smooth $V$ (harmonic test) but second order across a jump.
3. **Exploit analytical knowledge.** Using the exact exterior solution removes both the discontinuity and the truncation error. For $10^{-6}$ the shooting method needs about 1000 times fewer points than FD, and the gap widens rapidly for stricter targets.
4. **Matrix methods are the robust default** when many states or wavefunctions are needed, or in higher dimensions. Shooting is the precision tool for 1D and radial problems.
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Visualization

### 7.1 Bound states and their tails

The bound states drawn at their energies. The shaded regions are classically forbidden for each state; the
wavefunctions clearly extend into them, more so for the weakly bound states.
""")

code(r'''
x_plot = np.linspace(-4, 4, 2000)
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(x_plot, potential(x_plot), "k", lw=2)
scale = 1.6
colors = plt.cm.viridis(np.linspace(0, 0.85, n_bound))
for i in range(n_bound):
    psi = exact_wavefunction(x_plot, E_exact[i], parity_exact[i])
    ax.axhline(E_exact[i], color=colors[i], lw=0.6, ls="--")
    ax.plot(x_plot, E_exact[i] + scale * psi, color=colors[i], lw=1.8, label=f"$n={i+1}$, $E={E_exact[i]:.3f}$")
    xf, pf = shooting_wavefunction(E_shoot[i], par_shoot[i])
    sel = slice(None, None, 90)
    sgn = np.sign(np.trapezoid(pf * exact_wavefunction(xf, E_exact[i], parity_exact[i]), xf))
    ax.plot(xf[sel], E_exact[i] + scale * sgn * pf[sel], "o", ms=3, color=colors[i])
    kap = np.sqrt(-2 * MASS * E_exact[i]) / HBAR
    ax.plot([A_HALF, A_HALF + 1 / kap], [E_exact[i]] * 2, color=colors[i], lw=4, alpha=0.4)
ax.axvspan(-4, -A_HALF, color="0.93", zorder=0)
ax.axvspan(A_HALF, 4, color="0.93", zorder=0)
ax.set_xlim(-4, 4)
ax.set_ylim(-V0 - 1, 3)
ax.set_xlabel("$x/a$")
ax.set_ylabel("energy")
ax.set_title("Bound states: analytical (lines) and shooting (dots); thick bars = penetration depth $1/\\kappa$")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 Spectrum versus well strength

As $z_0$ grows (deeper or wider well), new bound states emerge one by one from the continuum at $E=0$. In the
dimensionless form $E/V_0$ vs. $z_0$ the plot is universal: it holds for every finite square well.
""")

code(r'''
z0_values = np.linspace(0.05, 9, 300)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
max_states = int(np.ceil(2 * z0_values[-1] / np.pi))
levels = np.full((len(z0_values), max_states), np.nan)
for j, zz in enumerate(z0_values):
    V0_j = zz**2 / 2                       # with hbar = m = a = 1
    E_j, _, _ = exact_bound_states(V0=V0_j)
    levels[j, :len(E_j)] = E_j / V0_j
for i in range(max_states):
    ax.plot(z0_values, levels[:, i], lw=1.5, color="C0" if i % 2 == 0 else "C3")
for n in range(1, max_states):
    ax.axvline(n * np.pi / 2, color="gray", lw=0.6, ls=":")
ax.plot([], [], "C0", label="even")
ax.plot([], [], "C3", label="odd")
ax.axvline(z0, color="k", lw=1, ls="--", label=f"this notebook, $z_0={z0:.2f}$")
ax.set_xlabel(r"$z_0 = a\sqrt{2mV_0}/\hbar$")
ax.set_ylabel(r"$E_n / V_0$")
ax.set_ylim(-1.02, 0.02)
ax.set_title("Bound states appear at $z_0 = n\\pi/2$")
ax.legend(fontsize=9, loc="lower right")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Interactive exploration (optional)

Change the depth $V_0$ and half-width $a$ and watch states appear, deepen and spread.
""")

code(r'''
def plot_well(V0_w=15.0, a_w=1.0):
    E_w, _, P_w = exact_bound_states(V0=V0_w, a=a_w)
    xw = np.linspace(-4 * a_w - 2, 4 * a_w + 2, 1500)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(xw, potential(xw, V0_w, a_w), "k", lw=2)
    s = 0.25 * V0_w
    for E, P in zip(E_w, P_w):
        ax.plot(xw, E + s * exact_wavefunction(xw, E, P, V0=V0_w, a=a_w), lw=1.4)
        ax.axhline(E, color="gray", lw=0.4, ls="--")
    z0_w = a_w * np.sqrt(2 * V0_w)
    ax.set_title(f"$z_0 = {z0_w:.2f}$: {len(E_w)} bound state(s)")
    ax.set_ylim(-1.1 * V0_w, 0.3 * V0_w)
    ax.set_xlabel("$x$")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(plot_well,
                     V0_w=widgets.FloatSlider(value=15, min=0.5, max=60, step=0.5, description="V0"),
                     a_w=widgets.FloatSlider(value=1.0, min=0.2, max=3.0, step=0.1, description="a"))
except ImportError:
    print("ipywidgets not installed: static example.")
    plot_well()
''')

# ---------------------------------------------------------------------------
# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: barrier height, width and mass

A finite well in physical units: the barrier height $V_0$, the width $L$ and the effective mass decide how many electron states are bound and where the first transition lies.

**Experiments:** (1) Make the well shallower until the second state disappears: which $V_0L^2$ is critical? (2) Compare the transition energy with the infinite-well estimate. When is it wrong by a factor of 2?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
import scipy.linalg as sla_lab
from scipy import constants as C

def fd_well(L_nm, V0_meV, m_eff, n_max=8, N=1200, pad_nm=12):
    """Bound states (meV) and wave functions of a finite well of width L_nm (walls at +-L/2)."""
    X = L_nm / 2 + pad_nm
    x = np.linspace(-X, X, N); h = x[1] - x[0]
    s = C.hbar**2 / (m_eff * C.m_e * (h * 1e-9) ** 2) / C.e * 1e3       # hbar^2/(m h^2) in meV
    V = np.where(np.abs(x) < L_nm / 2, -V0_meV, 0.0)
    V[np.isclose(np.abs(x), L_nm / 2, rtol=0, atol=h / 2)] = -V0_meV / 2
    E, U = sla_lab.eigh_tridiagonal(s + V, np.full(N - 1, -0.5 * s), select="i", select_range=(0, n_max - 1))
    keep = E < 0
    return x, V, E[keep], U[:, keep]

def lab_finite_well(V0_meV=250.0, L_nm=8.0, m_eff=0.067):
    x, V, E, U = fd_well(L_nm, V0_meV, m_eff)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, V, "k", lw=1.2)
    for i in range(len(E)):
        psi = U[:, i] / np.abs(U[:, i]).max()
        ax.plot(x, E[i] + 0.12 * V0_meV * psi, color=f"C{i}")
        ax.axhline(E[i], color=f"C{i}", ls="--", lw=0.7)
    ax.set(xlabel="$x$ (nm)", ylabel="$E$ (meV, measured from the barrier top)", title=f"{len(E)} bound states")
    plt.tight_layout(); plt.show()
    z0 = L_nm / 2 * 1e-9 * np.sqrt(2 * m_eff * C.m_e * V0_meV * 1e-3 * C.e) / C.hbar
    print(f"z0 = {z0:.2f}; predicted number of bound states ceil(2 z0/pi) = {int(np.ceil(2 * z0 / np.pi))}")
    if len(E) > 1:
        E_inf = 3 * np.pi**2 * C.hbar**2 / (2 * m_eff * C.m_e * (L_nm * 1e-9) ** 2) / C.e * 1e3
        print(f"E_2 - E_1 = {E[1] - E[0]:.1f} meV (infinite well: {E_inf:.1f} meV); wavelength {1239.84 / (E[1] - E[0]):.2f} um")
    else:
        print("only one bound state: no intersubband transition between bound states")

try:
    import ipywidgets as widgets
    widgets.interact(lab_finite_well, V0_meV=widgets.FloatSlider(value=250, min=20, max=1000, step=10, continuous_update=False),
                     L_nm=widgets.FloatSlider(value=8, min=2, max=25, step=0.25, continuous_update=False),
                     m_eff=widgets.FloatSlider(value=0.067, min=0.02, max=0.5, step=0.001, readout_format=".3f", continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_finite_well()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Tunneling into the barrier.** Inside the barrier the kinetic energy $E - V$ is negative, which is impossible
classically. Quantum mechanically the wavefunction decays as $e^{-\kappa|x|}$ with penetration depth $1/\kappa =
\hbar/\sqrt{2m|E|}$. The weakly bound $n=4$ state spends a substantial fraction of its time outside the well. This
leakage is why the finite-well energies lie *below* the infinite-well values for the same width: the particle
effectively sees a wider box, so its confinement energy is lower.

**Why the number of states is finite.** A bound state needs enough "room" in phase space: roughly, the well must
accommodate the half-wavelength $\pi/k$ with $k \le \sqrt{2mV_0}/\hbar$. The criterion $N = \lceil 2z_0/\pi\rceil$ is a
precise version of the semiclassical estimate $N\approx\frac{1}{\pi\hbar}\int p_\text{max}\,dx = \frac{2a\sqrt{2mV_0}}{\pi\hbar}$
(compare AP-03, WKB).

**Always one bound state in 1D.** However shallow the well, the even ground state exists, with binding energy
$|E|\approx m V_0^2(2a)^2/(2\hbar^2)$ for $z_0\ll1$ (derive this in Exercise 6). Its wavefunction becomes extremely
extended, $1/\kappa\to\infty$. This is a special property of one dimension; in 3D a minimum depth is needed (3D-02).

**Numerical lessons with physical content.**
* The truncation error $\propto e^{-2\kappa X}$ is the tunneling probability through the artificial region between the well and the box wall.
* The spurious positive-energy states are the continuum of the true problem, made discrete by the box. Their density of states grows with $X$, as the density of continuum states should.
* The loss of order at the discontinuity reflects real physics: $\psi''$ jumps because the kinetic energy density jumps where the potential does.
""")

# ---------------------------------------------------------------------------
# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: the infrared detector with real barriers

**Problem.** Redo the 10.6 µm QWIP design of QM-01 with realistic Al$_{0.3}$Ga$_{0.7}$As barriers. Their conduction-band offset to GaAs is a few tenths of an eV; we take $V_0=0.25$ eV and $m^*=0.067\,m_e$ everywhere
(neglecting the slightly heavier mass in the barrier). Is the second state still bound?

**Method.** Solve the transcendental quantization conditions of §4 (even: $\sqrt{z_0^2-z^2}=z\tan z$, odd: $\sqrt{z_0^2-z^2}=-z\cot z$) for a trial width, and use `brentq` to match $E_2-E_1=hc/\lambda$. Then check with finite differences.
""")

code(r'''
from scipy.optimize import brentq

V0_J, m_w = 0.25 * C.e, 0.067 * C.m_e
E21_target = C.h * C.c / 10.6e-6

def levels_exact(L_m):
    """Bound-state energies (J, from the well bottom) from the exact quantization conditions."""
    a = L_m / 2
    z0 = a * np.sqrt(2 * m_w * V0_J) / C.hbar
    out = []
    for j in range(int(np.ceil(2 * z0 / np.pi))):
        lo, hi = j * np.pi / 2 + 1e-10, min((j + 1) * np.pi / 2 - 1e-10, z0)
        f = (lambda z: np.sqrt(z0**2 - z**2) - z * np.tan(z)) if j % 2 == 0 else (lambda z: np.sqrt(z0**2 - z**2) + z / np.tan(z))
        z = brentq(f, lo, hi)
        out.append((C.hbar * z / a) ** 2 / (2 * m_w))
    return np.array(out)

def E21_exact(L_m):
    e_dw = levels_exact(L_m)
    return e_dw[1] - e_dw[0]

L_min = np.pi * C.hbar / np.sqrt(2 * m_w * V0_J)              # below this width only one state is bound
L_design = brentq(lambda x: E21_exact(x) - E21_target, 1.05 * L_min, 14e-9)
e_dw = levels_exact(L_design)
x_fd, V_fd, E_fd, _ = fd_well(L_design * 1e9, 250.0, 0.067, N=4801, pad_nm=20)
print(f"second state is bound only for L > {L_min * 1e9:.2f} nm")
print(f"design width: {L_design * 1e9:.3f} nm  (infinite-well estimate: 12.00 nm)")
print(f"E_1 = {e_dw[0] / C.e * 1e3:.1f} meV, E_2 = {e_dw[1] / C.e * 1e3:.1f} meV above the well bottom; barrier top at 250 meV")
print(f"finite-difference check: E_2 - E_1 = {E_fd[1] - E_fd[0]:.2f} meV vs target {E21_target / C.e * 1e3:.2f} meV")
print(f"margin: the upper state lies {250 - e_dw[1] / C.e * 1e3:.1f} meV below the barrier top")
''')

md(r"""
**Conclusion.** Finite barriers cut the required width from 12.0 to about 8.4 nm: evanescent tails in the barriers lower the confinement energy, so the well must be thinner for the same transition. The upper state is still bound by about 90 meV.
Real QWIPs often place it *near* the barrier top, so that the excited electron escapes easily and is collected as photocurrent. This trade-off between absorption and escape is exactly what the slider for $V_0$ lets you explore.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why must $\psi'$ be continuous at $x=\pm a$ here, but not at the walls of the infinite well?
2. How many bound states does a well with $z_0 = 10$ have? How many are even?
3. Compute the probability of finding the particle outside the well for each bound state of this notebook. Which state is "most classical"?
4. Explain physically why integrating *outward* through a barrier is numerically unstable.

### B. Guided mathematical exercises
5. Show that for $z_0\to\infty$ the roots behave as $z_n \approx \frac{n\pi}{2}\big(1 - \frac{1}{z_0}\big)$. Interpret the correction as an effective width $2(a + 1/\kappa)$ of the well.
6. For a shallow well ($z_0\ll1$), show that the ground-state binding energy is $|E_1| \approx \frac{\hbar^2 z_0^4}{2ma^2}$, and compare with the numerical root finder for $z_0=0.1$.
7. Prove that the local error of the Numerov relation is $\frac{h^6}{240}\psi^{(6)} + O(h^8)$.

### C. Programming exercises
8. **General matching.** Write a shooting routine that does *not* use parity: integrate from both sides towards a matching point $x_m$ and use $g(E) = \psi'_L/\psi_L - \psi'_R/\psi_R$ at $x_m$. Discuss where $x_m$ should be placed and how to avoid the poles of $g$.
9. **Asymmetric well.** Use your routine for a well with $V=-V_0$ on $(-a,a)$, $V=0$ for $x>a$ and $V=V_1>0$ for $x<-a$. Find the critical depth for the first bound state (which now exists only above a threshold).
10. Apply the matrix Numerov method to $V = -V_0\,\mathrm{sech}^2(x/a)$ (the Pöschl–Teller well), whose exact energies are $E_n = -\frac{\hbar^2}{2ma^2}(\lambda - 1 - n)^2$ with $\lambda(\lambda-1) = 2mV_0a^2/\hbar^2$. Confirm fourth-order convergence for this smooth potential.

### D. Numerical investigation
11. Repeat the domain-truncation study for $z_0 = 4.75$ (just above $3\pi/2$). How large must $X$ be for the weakest state to reach $10^{-6}$ accuracy? Relate your answer to $1/\kappa$.
12. Implement Richardson extrapolation (QM-01) for the cell-averaged FD energies. Does it raise the order to 4? Explain.

### E. Independent problem
13. **Double finite well.** Two wells of width $2a$ separated by a barrier of width $b$. Compute the splitting of the lowest doublet as a function of $b$ with FD and with a shooting method, and show that it decreases as $e^{-\kappa b}$. This prepares QM-05.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the universal level diagram of §7.2 using the **shooting** method (not the transcendental equations) for
$0 < z_0 < 9$. Mark the thresholds $z_0 = n\pi/2$ and verify that the newly appearing state has $\kappa\to0$.

### Level 2 — Independent investigation: near-threshold states
As $z_0\to(n\pi/2)^+$ the newest bound state has $E\to0^-$. Determine numerically how $E$ approaches zero, e.g.
$|E| \propto (z_0 - n\pi/2)^\alpha$, for the first few thresholds. Derive $\alpha$ analytically from the transcendental
equations and explain why even and odd thresholds behave identically. Which numerical method can follow the state
closest to threshold, and why does FD fail there?

### Level 3 — Research question: the effective-mass discontinuity
In semiconductor heterostructures the effective mass differs between well and barrier ($m_w \neq m_b$), and the
physically appropriate matching condition becomes continuity of $\psi$ and of $\psi'/m$ (BenDaniel–Duke boundary
condition).

*Hypothesis:* "A larger barrier mass increases the binding energies and reduces the penetration depth."

1. Derive the modified transcendental equations.
2. Construct a Hermitian FD discretization of $-\frac{\hbar^2}{2}\frac{d}{dx}\frac{1}{m(x)}\frac{d}{dx}$ (use $1/m$ at half-integer grid points) and show it is second order.
3. Test the hypothesis for GaAs/AlGaAs parameters ($m_w\approx0.067m_e$, $m_b$ somewhat larger) and compare with the literature on quantum-well subband energies.
""")

md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §2.6 (the finite square well).
2. J. M. Thijssen, *Computational Physics*, 2nd ed., Cambridge University Press (2007), ch. 2–3 (Numerov method, shooting for bound states).
3. B. Numerov, *Monthly Notices of the Royal Astronomical Society* **84**, 592 (1924) — origin of the Numerov method.

### Further reading (optional)
4. M. Pillai, J. Goglio and T. G. Walker, "Matrix Numerov method for solving Schrödinger's equation", *Am. J. Phys.* **80**, 1017 (2012).
5. W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery, *Numerical Recipes*, 3rd ed., Cambridge University Press (2007), ch. 9 (root finding) and ch. 18 (two-point boundary value problems, shooting).
6. G. Bastard, *Wave Mechanics Applied to Semiconductor Heterostructures*, Les Éditions de Physique (1988) — quantum wells and effective-mass boundary conditions (for the Level-3 challenge).
""")

self_test_cell(B, r'''
checks["real problem: QWIP with finite barriers (exact = FD, 8-9 nm)"] = abs((E_fd[1] - E_fd[0]) - E21_target / C.e * 1e3) < 0.5 and 8e-9 < L_design < 9e-9  # added: real-world
checks["bound-state count = ceil(2 z0/pi)"] = n_bound == int(np.ceil(2 * z0 / np.pi))
checks["analytical states normalized"] = bool(np.allclose(norms, 1.0, atol=1e-8))
checks["FD naive is ~first order"] = bool(np.all(p_naive[-3:] < 1.2))
checks["FD cell average is second order"] = bool(np.allclose(p_cell[-3:], 2.0, atol=0.05))
checks["Numerov fourth order (smooth V)"] = bool(np.allclose(p_nu_ho[1:4], 4.0, atol=0.1))
checks["Numerov degraded by discontinuity"] = bool(np.all(p_nu_sw[-3:] < 2.3))
checks["shooting fourth order"] = bool(np.allclose(p_shoot[1:], 4.0, atol=0.1))
checks["shooting matches exact (1e-7)"] = bool(np.max(np.abs(E_shoot - E_exact)) < 1e-7)
checks["node theorem"] = nodes == list(range(n_bound))
checks["truncation error ~ exp(-2 kappa X)"] = bool(np.allclose(fit_rates, 2 * kappas, rtol=0.05))
''')

OUTPUT = B.save("notebooks/01_foundations/QM-02_finite_square_well.ipynb")
