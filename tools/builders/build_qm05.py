"""Builder for QM-05: Double-Well Potential."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("QM-05", "Double-Well Potential", module=1, week=3)
md, code = B.md, B.code

header(B, [
    ("Physical problem", r"A particle in the symmetric double well $V(x)=V_0\,(x^2/a^2-1)^2$"),
    ("Analytical methods", "Parity, harmonic approximation of each well, two-state (tight-binding) model, tunneling action"),
    ("Numerical methods", "Sparse finite differences · oscillator-basis expansion · two-state model from localized states"),
    ("Prerequisites", "QM-01 (FD), QM-03 (oscillator basis), QM-02 (tunneling into forbidden regions)"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, runs in well under a minute"),
], ["Finite differences", "Oscillator-basis expansion", "Two-state model and tunneling dynamics",
    "Barrier height, well separation and the tunneling action"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Explain** why a symmetric double well has nearly degenerate doublets of even and odd states, and why the even state is lower.
2. **Compute** the tunneling splitting $\Delta E = E_1 - E_0$ accurately, even when it is many orders of magnitude smaller than the energies themselves.
3. **Diagnose** why a basis centred between the wells converges slowly when the wells are deep, and choose a better method.
4. **Construct** a two-state model from localized states and use it to describe coherent tunneling oscillations with period $2\pi\hbar/\Delta E$.
5. **Show** that $\Delta E$ depends exponentially on the barrier action, $\ln\Delta E\approx -S/\hbar + \text{const}$, and quantify its dependence on barrier height and well separation.
6. **Describe** how a small asymmetry destroys the delocalized eigenstates (localization by bias).
""")

md(r"""
## 2. Physical background

Double-well potentials appear wherever a system has two equivalent configurations separated by an energy barrier:

* **The ammonia molecule** NH$_3$: the nitrogen atom can sit above or below the plane of the three hydrogens. Tunneling between the two configurations splits the ground vibrational level by about $0.8\ \text{cm}^{-1}$ (24 GHz), the transition used in the first maser.
* **Hydrogen bonds and proton transfer** in chemistry and biology.
* **Superconducting flux qubits**, where two circulating-current states form a double well and the tunnel splitting sets the qubit frequency.
* **Symmetry breaking** in field theory: the double-well potential is the simplest model of a vacuum with two degenerate classical minima.

Classically, a particle with energy below the barrier is trapped in one well forever. Quantum mechanically it
**tunnels** back and forth, and the stationary states are symmetric and antisymmetric superpositions of "left" and
"right". Their tiny energy difference, the tunnel splitting, is exponentially sensitive to the barrier, which makes
it both physically important and numerically challenging.

**Questions investigated**

1. How large is the splitting, and how does it depend on barrier height and well separation?
2. Which numerical method can resolve a splitting of $10^{-8}\hbar\omega$?
3. How long does it take a particle to tunnel from one well to the other?
""")

md(r"""
## 3. Mathematical formulation

$$
\hat H = -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + V_0\Big(\frac{x^2}{a^2} - 1\Big)^2 .
$$

* Minima at $x=\pm a$ with $V=0$; barrier of height $V_0$ at $x=0$.
* Near each minimum $V\approx\tfrac12m\omega^2(x\mp a)^2$ with $\omega = \sqrt{8V_0/(ma^2)}$.
* Parity symmetry $V(-x) = V(x)$, so the eigenstates are even or odd.

**Units.** $\hbar = m = a = 1$. Energies are in units of $\hbar^2/(ma^2)$. The single parameter $V_0$ then fixes the
barrier height *and*, through $\omega=\sqrt{8V_0}$, the number of levels below the barrier, $\approx V_0/\hbar\omega =
\sqrt{V_0/8}$.

| Symbol | Meaning | Value in code |
|---|---|---|
| $V_0$ | barrier height | `V0 = 6` (default), scanned |
| $a$ | position of the minima | 1 |
| $\omega$ | harmonic frequency in each well, $\sqrt{8V_0/ma^2}$ | — |
| $\Delta E$ | tunnel splitting $E_1 - E_0$ | — |
| $S$ | tunneling action $\int\lvert p\rvert\,dx$ across the barrier | — |
""")

code(STANDARD_IMPORTS + r'''
from scipy.integrate import quad
from scipy.optimize import brentq

HBAR = MASS = A = 1.0
V0 = 6.0


def potential(x, V0=V0, a=A, tilt=0.0):
    """Double well V0 (x^2/a^2 - 1)^2, optionally tilted by tilt * x."""
    return V0 * (x**2 / a**2 - 1.0)**2 + tilt * x


omega_well = np.sqrt(8 * V0 / (MASS * A**2))
print(f"numpy {np.__version__} | scipy {scipy.__version__}")
print(f"V0 = {V0}: harmonic frequency in each well omega = {omega_well:.4f}, "
      f"V0 / (hbar omega) = {V0 / (HBAR * omega_well):.3f} levels below the barrier")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Doublets from parity

Imagine first an infinitely high barrier: the wells decouple, and every level of a single well appears twice, once in
each well, with localized states $\phi_L(x)$ and $\phi_R(x) = \phi_L(-x)$. For a finite barrier the two localized
states are coupled by tunneling. Parity forces the eigenstates to be

$$
\psi_\pm = \frac{1}{\sqrt{2(1\pm s)}}\big(\phi_L \pm \phi_R\big),\qquad s = \langle\phi_L|\phi_R\rangle .
$$

### 4.2 Two-state model

In the (non-orthogonal) basis $\{\phi_L,\phi_R\}$, define the on-site energy $\varepsilon = \langle\phi_L|\hat H|\phi_L\rangle$
and the coupling $t = -\langle\phi_L|\hat H|\phi_R\rangle$. For small overlap $s$,

$$
E_\pm \approx \varepsilon \mp t,\qquad \Delta E = E_- - E_+ \approx 2t .
$$

In a double well $t>0$: the **even** combination, which has no node, lies lower, in agreement with the node
theorem. The splitting is controlled by the overlap of the tails of $\phi_L$ and $\phi_R$ under the barrier.

### 4.3 Herring's formula

A more precise relation (Landau & Lifshitz §50; Herring 1962) follows from the two Schrödinger equations
$\hat H\psi_\pm = E_\pm\psi_\pm$. Multiply the first by $\phi_L$, the localized equation by $\psi_+$, subtract, and
integrate over $x>0$. With $\phi_L$ normalized and small at $x>0$:

$$
\boxed{\Delta E \approx \frac{2\hbar^2}{m}\,\phi_L(0)\,\phi_L'(0)}
$$

where $\phi_L$ is the state localized in the left well, evaluated at the barrier top. The splitting is set by the
wavefunction *in the middle of the barrier*, which is exponentially small.

### 4.4 Exponential dependence on the action

Under the barrier a WKB wavefunction decays as $\exp(-\frac1\hbar\int|p|\,dx)$ with $|p| = \sqrt{2m(V-E)}$.
Herring's formula involves $\phi_L(0)^2$, so

$$
\Delta E \propto \exp\Big(-\frac{S(E)}{\hbar}\Big),\qquad S(E) = \int_{-x_t}^{x_t}\sqrt{2m(V(x)-E)}\,dx ,
$$

where $\pm x_t$ are the inner turning points at energy $E$. For the ground doublet, $E\approx\hbar\omega/2$. At
$E = 0$ the integral is elementary: $S(0) = \sqrt{2mV_0}\int_{-a}^{a}(1-x^2/a^2)\,dx = \frac43a\sqrt{2mV_0}$. Thus
$\Delta E$ falls off like $e^{-\frac43a\sqrt{2mV_0}/\hbar}$. Doubling the barrier height, or doubling the
separation at fixed barrier shape, changes the splitting by orders of magnitude. The prefactor requires a careful
semiclassical (or instanton) analysis and is taken up in AP-03.
""")

code(r'''
# Symbolic check of the harmonic frequency and the E = 0 action.
xs, V0s, a_s, m_s = smp.symbols("x V_0 a m", positive=True)
Vs = V0s * (xs**2 / a_s**2 - 1)**2
assert smp.simplify(smp.diff(Vs, xs).subs(xs, a_s)) == 0
k_well = smp.simplify(smp.diff(Vs, xs, 2).subs(xs, a_s))
print("V''(a) =", k_well, "  ->  omega =", smp.sqrt(k_well / m_s))
S0 = smp.integrate(smp.sqrt(2 * m_s * V0s) * (1 - xs**2 / a_s**2), (xs, -a_s, a_s))
print("S(E=0) =", smp.simplify(S0))
assert smp.simplify(k_well - 8 * V0s / a_s**2) == 0
assert smp.simplify(S0 - smp.Rational(4, 3) * a_s * smp.sqrt(2 * m_s * V0s)) == 0
''')

md(r"""
## 5. Numerical methods

### 5.1 Finite differences

#### 5.1.1 Formulation

The FD Hamiltonian of QM-01 on $[-X, X]$, with $X$ large enough that the outer tails ($V$ grows like $x^4$) have
decayed. We use the sparse shift-invert solver to obtain the lowest levels.

#### 5.1.2 Resolving a tiny splitting

$\Delta E$ can be $10^{-8}$ of $E_0$. Is a second-order method good enough? The key observation is that the FD
errors of $E_0$ and $E_1$ are **strongly correlated**: both states look almost identical inside each well, so their
discretization errors nearly cancel in the difference. The *relative* error of $\Delta E$ is again $O(h^2)$, with a
modest constant. What does limit us is **round-off**: $\Delta E$ is computed as a difference of two numbers of size
$E_0$, so its absolute error is at least $\sim\epsilon_\text{mach}\lVert\mathsf H\rVert$ (QM-01). We monitor this.
""")

code(r'''
def fd_levels(N, k, V0=V0, X=3.0, tilt=0.0, vectors=False):
    """k lowest FD eigenpairs of the double well on [-X, X]."""
    h = 2 * X / (N + 1)
    x = -X + h * np.arange(1, N + 1)
    t = HBAR**2 / (2 * MASS * h**2)
    H = sp.diags([-t * np.ones(N - 1), 2 * t + potential(x, V0, tilt=tilt), -t * np.ones(N - 1)], [-1, 0, 1], format="csc")
    E, vec = spla.eigsh(H, k=k, sigma=0.0, which="LM")
    idx = np.argsort(E)
    if not vectors:
        return E[idx]
    vec = vec[:, idx] / np.sqrt(h)
    return E[idx], vec, x, h


# Grid convergence of E_0 and of the splitting.
N_list = 2**np.arange(8, 15) - 1
E_list = np.array([fd_levels(N, 2) for N in N_list])
dE_list = E_list[:, 1] - E_list[:, 0]
E_ref0 = (4 * E_list[-1] - E_list[-2]) / 3               # Richardson-extrapolated reference
dE_ref = E_ref0[1] - E_ref0[0]
err_E0 = np.abs(E_list[:, 0] - E_ref0[0])
err_dE = np.abs(dE_list - dE_ref)
print(f"{'N':>6} {'E_0':>16} {'Delta E':>16} {'err E_0':>10} {'rel err dE':>11}")
for N, E, d, e0, ed in zip(N_list, E_list, dE_list, err_E0, err_dE):
    print(f"{N:>6} {E[0]:>16.10f} {d:>16.10e} {e0:>10.2e} {ed / dE_ref:>11.2e}")
p_E0 = np.log2(err_E0[:-2] / err_E0[1:-1])
p_dE = np.log2(err_dE[:-2] / err_dE[1:-1])
print("orders E_0 :", np.round(p_E0, 2))
print("orders dE  :", np.round(p_dE, 2))
assert np.allclose(p_E0[1:], 2.0, atol=0.1) and np.allclose(p_dE[1:], 2.0, atol=0.1)

# Domain-size check: X = 3 vs X = 4 at the same h.
h_chk = 6.0 / (N_list[-2] + 1)
E_big = fd_levels(int(round(8.0 / h_chk)) - 1, 2, X=4.0)
print(f"\nchange of Delta E when X: 3 -> 4 : {abs((E_big[1] - E_big[0]) - dE_list[-2]):.1e}")
''')

md(r"""
The splitting converges at second order with a **relative** error comparable to that of $E_0$ itself: the
correlated errors cancel as anticipated. FD is a reliable method here, provided the grid resolves the wells.

**Advantages and limitations.** Robust and simple, handles any barrier shape and asymmetry, and gives
wavefunctions directly. Its accuracy for very small splittings is ultimately limited by round-off in $E_1 - E_0$
(see §5.4).
""")

md(r"""
### 5.2 Oscillator-basis expansion

#### 5.2.1 Formulation

Expand in the oscillator basis of frequency $\Omega$ centred at $x = 0$ (QM-03/04). The potential is a polynomial,

$$
V = \frac{V_0}{a^4}x^4 - \frac{2V_0}{a^2}x^2 + V_0,
$$

so its matrix is built from the exact projections of $x^2$ and $x^4$.

#### 5.2.2 What should we expect?

The basis functions are centred on the **barrier**, where the wavefunction is small, while the true states are two
narrow peaks at $x=\pm a$. Each function $\phi_n^\Omega$ extends over $|x|\lesssim\ell_\Omega\sqrt{2n+1}$ with local
wavelength $\sim\ell_\Omega/\sqrt n$. To reach the wells and resolve their width $\ell_\text{well}=\sqrt{\hbar/m\omega}$,
we need $\ell_\Omega\lesssim\ell_\text{well}$ and $n\gtrsim\frac12(a/\ell_\Omega)^2$. Moreover, $\Delta E$ is a difference of
two independent variational upper bounds, so each must be converged to much better than $\Delta E$.

Both arguments suggest that deep wells should be expensive. Let us measure it, for three basis widths:
matched to a single well ($\Omega=\omega$, $\ell_\Omega=\ell_\text{well}$), and wider ($\Omega=\omega/2$ and $\omega/4$,
i.e. $\ell_\Omega = \sqrt{2}\,\ell_\text{well}$ and $2\ell_\text{well}$).
""")

code(r'''
def bands(N, spec):
    M = np.zeros((N, N))
    n = np.arange(N)
    for k, f in spec.items():
        if N > k:
            v = f(n[: N - k])
            M += np.diag(v, k) + (np.diag(v, -k) if k else 0)
    return M


def basis_levels(N, k, V0=V0, Omega=None):
    """Double-well levels in the oscillator basis of frequency Omega centred at x = 0."""
    if Omega is None:
        Omega = np.sqrt(8 * V0)                  # width of a single well
    l2 = HBAR / (MASS * Omega)
    X2 = l2 / 2 * bands(N, {0: lambda n: 2 * n + 1.0, 2: lambda n: np.sqrt((n + 1.0) * (n + 2))})
    P2 = HBAR * MASS * Omega / 2 * bands(N, {0: lambda n: 2 * n + 1.0, 2: lambda n: -np.sqrt((n + 1.0) * (n + 2))})
    X4 = l2**2 * bands(N, {0: lambda n: (6 * n**2 + 6 * n + 3) / 4.0,
                          2: lambda n: (2 * n + 3) / 2.0 * np.sqrt((n + 1.0) * (n + 2)),
                          4: lambda n: np.sqrt((n + 1.0) * (n + 2) * (n + 3) * (n + 4)) / 4.0})
    H = P2 / (2 * MASS) + V0 / A**4 * X4 - 2 * V0 / A**2 * X2 + V0 * np.eye(N)
    return sla.eigh(H, eigvals_only=True, subset_by_index=[0, k - 1])


def fd_reference(v):
    """Richardson-extrapolated FD levels (N = 8191, 16383) used as reference."""
    Ec, Ef = fd_levels(8191, 2, V0=v), fd_levels(16383, 2, V0=v)
    return (4 * Ef - Ec) / 3


V0_cases = [2.0, 6.0, 12.0]                       # used again in Sections 6 and 7
V0_basis = [2.0, 12.0, 30.0, 60.0]
ref = {v: fd_reference(v) for v in sorted(set(V0_cases + V0_basis))}
fractions = [1.0, 0.5, 0.25]                      # Omega / omega
N_b = np.arange(10, 201, 10)
basis_N_needed = {}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for v in V0_basis:
    dref = ref[v][1] - ref[v][0]
    for frac in fractions:
        Om = frac * np.sqrt(8 * v)
        err = np.array([abs((lambda E: E[1] - E[0])(basis_levels(N, 2, V0=v, Omega=Om)) - dref) / dref for N in N_b])
        ok = np.nonzero(err < 1e-6)[0]
        basis_N_needed[(v, frac)] = int(N_b[ok[0]]) if len(ok) else None
        if frac == 1.0:
            axes[0].semilogy(N_b, np.maximum(err, 1e-16), "o-", ms=3, label=fr"$V_0={v:g}$, $\Delta E={dref:.1e}$")
axes[0].set_xlabel("basis size $N$")
axes[0].set_ylabel(r"relative error of $\Delta E$")
axes[0].set_title(r"Basis matched to one well ($\Omega=\omega$)")
axes[0].legend(fontsize=8)
for frac, mk in zip(fractions, "os^"):
    axes[1].plot(V0_basis, [basis_N_needed[(v, frac)] for v in V0_basis], mk + "-", label=fr"$\Omega = {frac:g}\,\omega$")
axes[1].set_xlabel("barrier height $V_0$")
axes[1].set_ylabel(r"$N$ needed for $10^{-6}$ relative accuracy")
axes[1].set_title("Cost grows slowly with depth; basis width matters")
axes[1].legend()
plt.tight_layout()
plt.show()

print(f"{'V0':>5} {'Delta E':>10} " + " ".join(f"{'N(Omega=' + str(f) + 'w)':>16}" for f in fractions))
for v in V0_basis:
    print(f"{v:>5g} {ref[v][1] - ref[v][0]:>10.2e} " + " ".join(f"{str(basis_N_needed[(v, f)]):>16}" for f in fractions))
assert all(basis_N_needed[(v, f)] is not None for v in V0_basis for f in fractions)
assert basis_N_needed[(60.0, 1.0)] >= basis_N_needed[(2.0, 1.0)]
assert all(basis_N_needed[(v, 0.25)] >= basis_N_needed[(v, 1.0)] for v in V0_basis)
''')

md(r"""
**A useful surprise.** The pessimistic estimates are wrong. With the basis width matched to a single well, the
required basis size grows only slowly with depth: from about 20 to 40–50 functions while $\Delta E$ shrinks by four
orders of magnitude. The Hermite functions with $n\sim(a/\ell_\Omega)^2$ have their outermost lobes near $\pm a$ and
can represent the two peaks efficiently, and the correlated errors of $E_0$ and $E_1$ largely cancel, as they do in FD.
The choice of **width** matters more: a basis twice as wide as a single well needs noticeably more functions.

> **Lesson.** Test convergence; do not rely on intuition alone. The decisive factor for a basis is whether its
> length scale matches the solution. Where the basis is centred is less important than one might think, provided
> it is large enough to reach the wells. For non-polynomial potentials the matrix elements require quadrature, and
> the grid method is usually more convenient.
""")

md(r"""
### 5.3 Two-state model and tunneling dynamics

#### 5.3.1 Localized states from the doublet

The lowest two eigenstates give the best localized states: $\phi_{L,R} = (\psi_0 \pm \psi_1)/\sqrt{2}$, which are
orthonormal by construction. In this basis

$$
\mathsf H_\text{eff} = \begin{pmatrix}\bar E & -\Delta E/2\\ -\Delta E/2 & \bar E\end{pmatrix},\qquad \bar E = \tfrac12(E_0+E_1).
$$

#### 5.3.2 Coherent tunneling

A particle prepared in the left well, $|\Psi(0)\rangle = |\phi_L\rangle$, evolves as

$$
|\Psi(t)\rangle = e^{-i\bar Et/\hbar}\Big[\cos\Big(\frac{\Delta E\,t}{2\hbar}\Big)|\phi_L\rangle + i\sin\Big(\frac{\Delta E\,t}{2\hbar}\Big)|\phi_R\rangle\Big],
$$

so the probability of finding it on the right is $P_R(t) = \sin^2(\Delta E\,t/2\hbar)$ if $\phi_L$ were perfectly
localized. For a shallow barrier $\phi_L$ leaks a small probability $p = \int_{x>0}\phi_L^2\,dx$ into the right half;
since $\phi_{L,R}$ are real, the cross terms cancel and the exact two-level result is
$P_R(t) = p + (1-2p)\sin^2(\Delta E\,t/2\hbar)$. The particle oscillates between the wells with **tunneling time**
$T_\text{tun} = \pi\hbar/\Delta E$ for a full transfer.

A more realistic initial state is the harmonic ground state of the left well, a Gaussian centred at $x=-a$. It
overlaps mostly, but not exclusively, with the lowest doublet. We evolve it exactly in the eigenbasis (a preview of
Module 2) and compare with the two-state prediction.

#### 5.3.3 Herring's formula as a numerical check

Using $\phi_L$ from the numerical doublet we evaluate $\frac{2\hbar^2}{m}\phi_L(0)\phi_L'(0)$ and compare with $\Delta E$.
""")

code(r'''
E_v, psi, x, h = fd_levels(4095, 8, vectors=True)
# Fix phases: psi_0 positive, psi_1 positive on the right.
psi[:, 0] *= np.sign(psi[len(x) // 2, 0])
psi[:, 1] *= np.sign(np.sum(psi[x > 0, 1]))
dE = E_v[1] - E_v[0]
phi_L = (psi[:, 0] - psi[:, 1]) / np.sqrt(2)
phi_R = (psi[:, 0] + psi[:, 1]) / np.sqrt(2)
P_left_of_phiL = h * np.sum(phi_L[x < 0]**2)
print(f"Delta E = {dE:.8e}   (E_0 = {E_v[0]:.8f})")
print(f"localization of phi_L: P(x < 0) = {P_left_of_phiL:.6f}")

# Herring's formula: Delta E ~ (2 hbar^2/m) phi_L(0) phi_L'(0), using a symmetric difference at x = 0.
i0 = np.argmin(np.abs(x))
x0 = x[i0]
phiL_0 = np.interp(0.0, x, phi_L)
dphiL_0 = np.interp(0.0, 0.5 * (x[1:] + x[:-1]), np.diff(phi_L) / h)
herring = 2 * HBAR**2 / MASS * phiL_0 * dphiL_0
print(f"Herring estimate: {abs(herring):.8e}  (ratio to Delta E: {abs(herring) / dE:.4f})")
assert abs(abs(herring) / dE - 1) < 0.05

T_tun = np.pi * HBAR / dE
t = np.linspace(0, 2 * T_tun, 400)

# (a) Initial state phi_L: exactly two-level dynamics, including the leakage p.
p_leak = h * np.sum(phi_L[x > 0]**2)
c_L = h * psi.T @ phi_L
Psi_L = psi @ (c_L[:, None] * np.exp(-1j * E_v[:, None] * t[None, :]))
P_R_L = h * np.sum(np.abs(Psi_L[x > 0])**2, axis=0)
p_R_of_phiR = h * np.sum(phi_R[x > 0]**2)       # = 1 - p - (weight of the grid point at x = 0)
P_R_two = np.cos(dE * t / (2 * HBAR))**2 * p_leak + np.sin(dE * t / (2 * HBAR))**2 * p_R_of_phiR
print(f"leakage p = {p_leak:.5f};  max |P_R - [cos^2 p + sin^2 (1 - p)]| = {np.max(np.abs(P_R_L - P_R_two)):.1e}")
assert np.max(np.abs(P_R_L - P_R_two)) < 1e-10

# (b) Initial state: Gaussian ground state of the left harmonic well (all 8 computed eigenstates).
gauss = (MASS * omega_well / (np.pi * HBAR))**0.25 * np.exp(-MASS * omega_well * (x + A)**2 / (2 * HBAR))
c = h * psi.T @ gauss
w_doublet = c[0]**2 + c[1]**2
print("overlaps of the Gaussian with eigenstates:", np.round(c, 4), f"  weight in doublet = {w_doublet:.4f}")
Psi_t = psi @ (c[:, None] * np.exp(-1j * E_v[:, None] * t[None, :]))
P_R = h * np.sum(np.abs(Psi_t[x > 0])**2, axis=0)
P_R_model = np.sin(dE * t / (2 * HBAR))**2
print(f"max |P_R(Gaussian) - sin^2(dE t / 2 hbar)| = {np.max(np.abs(P_R - P_R_model)):.3f}")
print(f"tunneling time pi hbar / dE = {T_tun:.4e}  (vs. classical oscillation period 2 pi/omega = {2*np.pi/omega_well:.4f})")
print(f"weight captured by the 8 computed eigenstates: {np.sum(c**2):.5f}")
assert np.sum(c**2) > 0.999 and w_doublet > 0.9 and np.max(np.abs(P_R - P_R_model)) < 0.15
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
ax.plot(x, potential(x) / V0 * np.max(psi[:, 0]**2) * 1.5, "k", lw=1, label=r"$V(x)$ (scaled)")
ax.plot(x, psi[:, 0], label=r"$\psi_0$ (even)")
ax.plot(x, psi[:, 1], label=r"$\psi_1$ (odd)")
ax.plot(x, phi_L, "--", label=r"$\phi_L = (\psi_0 - \psi_1)/\sqrt{2}$")
ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-1.5, 1.6)
ax.set_xlabel("$x/a$")
ax.set_title("Doublet and localized state")
ax.legend(fontsize=9)

ax = axes[1]
ax.plot(t / T_tun, P_R, lw=1.5, label="Gaussian start, exact (8 states)")
ax.plot(t / T_tun, P_R_L, lw=2, alpha=0.7, label=r"$\phi_L$ start, exact")
ax.plot(t / T_tun, P_R_model, "k--", lw=1, label=r"$\sin^2(\Delta E\,t/2\hbar)$")
ax.set_xlabel(r"$t\,/\,(\pi\hbar/\Delta E)$")
ax.set_ylabel(r"$P_R(t)$")
ax.set_title("Coherent tunneling between the wells")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()
''')

md(r"""
### 5.4 Barrier height, well separation and the tunneling action

#### 5.4.1 Splitting versus barrier height

We compute $\Delta E$ for a range of $V_0$. A plain plot of $\ln\Delta E$ against the action is not quite a straight
line of slope $-1$, because the **prefactor** also changes with $V_0$. Semiclassical (instanton) theory predicts the
form

$$
\Delta E \simeq C\,\hbar\omega\sqrt{\frac{S_0}{\hbar}}\;e^{-S_0/\hbar},\qquad S_0 = S(0) = \tfrac43a\sqrt{2mV_0},
$$

with a constant $C$ of order one. Hence $\ln\big[\Delta E/(\hbar\omega\sqrt{S_0/\hbar})\big]$ should approach a line of slope
$-1$ in $S_0/\hbar$ for deep wells. We test this, and also show the ratio that defines $C$.

#### 5.4.2 Round-off floor

Since $\Delta E = E_1 - E_0$ with $E_{0,1}\sim\hbar\omega/2$, the smallest splitting that double precision can
resolve is of order $\epsilon_\text{mach}\lVert\mathsf H\rVert\sim\epsilon_\text{mach}\hbar^2/(mh^2)$. We stop the scan
well before that limit.
""")

code(r'''
def tunneling_action(E, V0):
    """S(E) = int sqrt(2 m (V - E)) dx between the inner turning points (0 <= E < V0)."""
    x_t = np.sqrt(1 - np.sqrt(E / V0)) * A
    val, _ = quad(lambda x: np.sqrt(max(2 * MASS * (potential(x, V0) - E), 0.0)), -x_t, x_t, limit=200)
    return val


V0_scan = np.linspace(4.0, 30.0, 14)
dE_scan = []
for v in V0_scan:
    E = fd_levels(8191, 2, V0=v, X=2.6)
    dE_scan.append(E[1] - E[0])
dE_scan = np.array(dE_scan)
S0_scan = np.array([tunneling_action(0.0, v) for v in V0_scan])
assert np.allclose(S0_scan, 4 / 3 * A * np.sqrt(2 * MASS * V0_scan), rtol=1e-8)       # quadrature vs closed form
omega_scan = np.sqrt(8 * V0_scan / (MASS * A**2))
reduced = dE_scan / (HBAR * omega_scan * np.sqrt(S0_scan / HBAR))
floor = np.finfo(float).eps * HBAR**2 / (MASS * (2 * 2.6 / 8192)**2)
print(f"round-off floor for Delta E ~ {floor:.1e}; smallest splitting computed: {dE_scan.min():.1e}")
assert dE_scan.min() > 100 * floor

slope_raw = np.polyfit(S0_scan[-6:] / HBAR, np.log(dE_scan[-6:]), 1)[0]
slope = np.polyfit(S0_scan[-6:] / HBAR, np.log(reduced[-6:]), 1)[0]
print(f"d ln(Delta E)/d(S0/hbar)                       = {slope_raw:.3f}  (prefactor not removed)")
print(f"d ln(Delta E / hbar omega sqrt(S0/hbar))/d(S0/hbar) = {slope:.3f}  (expected -1)")
print("C(V0) = Delta E e^{S0/hbar} / (hbar omega sqrt(S0/hbar)):", np.array2string(reduced * np.exp(S0_scan / HBAR), precision=3))
assert abs(slope + 1) < 0.05

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].semilogy(V0_scan, dE_scan, "o-", label=r"$\Delta E$ (FD)")
axes[0].semilogy(V0_scan, omega_scan, "k:", label=r"$\hbar\omega$ (level spacing in a well)")
axes[0].set_xlabel(r"barrier height $V_0$  [$\hbar^2/ma^2$]")
axes[0].set_title("Tunnel splitting vs. barrier height")
axes[0].legend()
axes[1].semilogy(S0_scan / HBAR, dE_scan / HBAR, "o", label=r"$\Delta E$")
axes[1].semilogy(S0_scan / HBAR, reduced, "s", label=r"$\Delta E\,/\,\hbar\omega\sqrt{S_0/\hbar}$")
fit = np.polyfit(S0_scan[-6:] / HBAR, np.log(reduced[-6:]), 1)
axes[1].semilogy(S0_scan / HBAR, np.exp(np.polyval(fit, S0_scan / HBAR)), "k--", label=f"fit, slope {fit[0]:.3f}")
axes[1].set_xlabel(r"barrier action $S_0/\hbar$")
axes[1].set_title(r"Removing the prefactor reveals $e^{-S_0/\hbar}$")
axes[1].legend()
plt.tight_layout()
plt.show()
''')

md(r"""
#### 5.4.3 Splitting versus well separation

To change the separation independently of the barrier height we keep $V_0$ fixed and vary $a$, i.e. the
potential $V_0(x^2/a^2-1)^2$. The action $S(0)=\frac43a\sqrt{2mV_0}$ is proportional to $a$, so $\Delta E$ should
decay exponentially with the separation $2a$.
""")

code(r'''
a_scan = np.linspace(0.8, 2.0, 9)
dE_a = []
for a_ in a_scan:
    X = 2.6 * a_
    N = 4095
    hh = 2 * X / (N + 1)
    xg = -X + hh * np.arange(1, N + 1)
    t_ = 1 / (2 * hh**2)
    Vg = V0 * (xg**2 / a_**2 - 1)**2
    H = sp.diags([-t_ * np.ones(N - 1), 2 * t_ + Vg, -t_ * np.ones(N - 1)], [-1, 0, 1], format="csc")
    E = np.sort(spla.eigsh(H, k=2, sigma=0, which="LM", return_eigenvectors=False))
    dE_a.append(E[1] - E[0])
dE_a = np.array(dE_a)
slope_a = np.polyfit(a_scan[-5:], np.log(dE_a[-5:]), 1)[0]
print(f"d ln(Delta E)/da = {slope_a:.3f}   (crude E = 0 action estimate: -(4/3) sqrt(2 m V0)/hbar = {-4/3*np.sqrt(2*V0):.3f})")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.semilogy(2 * a_scan, dE_a, "o-")
ax.set_xlabel("well separation $2a$")
ax.set_ylabel(r"$\Delta E$")
ax.set_title(f"Exponential decay with separation ($V_0={V0}$)")
plt.tight_layout()
plt.show()
assert slope_a < 0 and abs(slope_a / (-4 / 3 * np.sqrt(2 * V0)) - 1) < 0.35
''')

md(r"""
The measured decay rate is close to the $E=0$ action estimate. The small difference has two sources that partly
compensate: the particle tunnels at $E\approx\hbar\omega/2>0$ through a thinner part of the barrier (which reduces
the rate), and the prefactor $\hbar\omega\sqrt{S_0/\hbar}$ depends on $a$ as well, since $\omega\propto1/a$ at fixed $V_0$.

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


print(f"{'V0':>5} {'method':<34} {'rel. error of Delta E':>22} {'time [s]':>9}")
rows = {}
for v in V0_cases:
    dref = ref[v][1] - ref[v][0]
    for name, fn in [("FD N = 1023", lambda: fd_levels(1023, 2, V0=v)),
                     ("FD N = 4095", lambda: fd_levels(4095, 2, V0=v)),
                     ("basis N = 30 (Omega = omega)", lambda: basis_levels(30, 2, V0=v)),
                     ("basis N = 60 (Omega = omega)", lambda: basis_levels(60, 2, V0=v))]:
        tt, E = timed(fn)
        rel = abs((E[1] - E[0]) - dref) / dref
        rows[(v, name)] = rel
        print(f"{v:>5} {name:<34} {rel:>22.2e} {tt:>9.4f}")
assert rows[(12.0, "FD N = 4095")] < 1e-4
''')

md(r"""
| Criterion | Finite differences | Oscillator basis at $x=0$ | Two-state model |
|---|---|---|---|
| Accuracy of $\Delta E$ | relative $O(h^2)$, correlated errors cancel | exponential in $N$; correlated errors also cancel | exact only if built from the true doublet; qualitative otherwise |
| Deep wells | fine until round-off ($\Delta E\sim\epsilon\lVert H\rVert$) | $N$ grows slowly if $\Omega\approx\omega$; sensitive to the basis width | ideal: captures the physics in a $2\times2$ matrix |
| Asymmetric wells | trivial | trivial (odd terms) | add a bias $\pm\epsilon$ to the diagonal |
| Output | full spectrum and wavefunctions | spectrum | dynamics, intuition |

**Conclusions.** Both FD and the oscillator basis (with its width matched to one well) resolve the splitting
reliably; the basis is far smaller but needs polynomial matrix elements, while FD works for any shape. The
two-state model, once its parameter $\Delta E$ is computed accurately, explains all the low-energy dynamics.
""")

md(r"""
## 7. Visualization

### 7.1 Spectrum of doublets
""")

code(r'''
V0_spec = 40.0
E8, psi8, x8, h8 = fd_levels(4095, 8, V0=V0_spec, vectors=True)
fig, ax = plt.subplots(figsize=(8.5, 5))
xx = np.linspace(-2, 2, 500)
ax.plot(xx, potential(xx, V0_spec), "k", lw=2)
for n in range(8):
    ax.axhline(E8[n], color="gray", lw=0.5, ls="--")
    ax.plot(x8, E8[n] + 3.0 * psi8[:, n] * np.sign(psi8[np.argmax(np.abs(psi8[:, n])), n]), lw=1.3)
ax.set_xlim(-2, 2)
ax.set_ylim(0, 75)
ax.set_xlabel("$x/a$")
ax.set_ylabel("energy")
ax.set_title(f"$V_0 = {V0_spec:g}$: nearly degenerate doublets below the barrier, ordinary levels above")
plt.tight_layout()
plt.show()
print("splittings of successive doublets:", np.array2string(E8[1::2] - E8[0::2], precision=3))
''')

md(r"""
Higher doublets tunnel through a thinner barrier, so their splitting grows rapidly. Above the barrier top the levels
become roughly evenly spaced, like those of a single wide well.

### 7.2 Localization by a small asymmetry

Add a tilt $\epsilon x$. In the two-state model the localized states acquire energies $\bar E\mp\epsilon a$, and
the Hamiltonian becomes $\begin{pmatrix}\bar E - \epsilon a & -\Delta E/2\\ -\Delta E/2 & \bar E + \epsilon a\end{pmatrix}$.
Once $2\epsilon a\gg\Delta E$ the eigenstates are localized in one well. Because $\Delta E$ is exponentially small,
a minute asymmetry suffices. This is why chiral molecules can remain left- or right-handed despite tunneling.
""")

code(r'''
tilts = np.logspace(-5, 0, 40)
V0_t = 12.0
dE0 = ref[V0_t][1] - ref[V0_t][0]
PL_ground = []
for eps in tilts:
    Et, pt, xt, ht = fd_levels(2047, 2, V0=V0_t, tilt=eps, vectors=True)
    PL_ground.append(ht * np.sum(pt[xt < 0, 0]**2))
PL_ground = np.array(PL_ground)
# two-state prediction: ground state = cos(theta/2) L + sin(theta/2) R with tan(theta) = dE / (2 eps a)
theta = np.arctan2(dE0, 2 * tilts * A)
PL_model = np.cos(theta / 2)**2
fig, ax = plt.subplots(figsize=(6.8, 4))
ax.semilogx(2 * tilts * A / dE0, PL_ground, "o", ms=4, label="FD")
ax.semilogx(2 * tilts * A / dE0, PL_model, "k-", label="two-state model")
ax.set_xlabel(r"bias / splitting  $2\epsilon a / \Delta E$")
ax.set_ylabel("ground-state probability in the left well")
ax.set_title(f"Localization by bias ($V_0 = {V0_t}$, $\\Delta E = {dE0:.1e}$)")
ax.legend()
plt.tight_layout()
plt.show()
assert np.max(np.abs(PL_ground - PL_model)[2 * tilts * A / dE0 < 30]) < 0.03
''')

md(r"""
### 7.3 Interactive exploration (optional)
""")

code(r'''
def explore(V0_w=6.0, tilt=0.0):
    E, p, xg, hg = fd_levels(2047, 4, V0=V0_w, tilt=tilt, vectors=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(xg, potential(xg, V0_w, tilt=tilt), "k", lw=1.5)
    for n in range(4):
        ax.plot(xg, E[n] + 0.25 * V0_w * p[:, n] / np.max(np.abs(p[:, n])), lw=1.3)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-0.2 * V0_w, 1.6 * V0_w + 2)
    ax.set_title(f"Delta E = {E[1] - E[0]:.3e}")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, V0_w=widgets.FloatSlider(value=6, min=0.5, max=20, step=0.5, description="V0"),
                     tilt=widgets.FloatSlider(value=0, min=-0.5, max=0.5, step=0.005, description="tilt"))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: tunnelling in a tunable double well

Four parameters of a double well: barrier height $V_b$, half-distance $x_0$ between the minima, mass and a bias (tilt). The upper panel shows the two lowest states. The lower panel shows the probability of finding the particle on the left
when it starts there, computed from the two lowest states.

**Experiments:** (1) Double the mass: by what factor does the tunnelling time grow? Relate your answer to $e^{-S_0/\hbar}$. (2) Add a tiny bias and watch tunnelling stop. How large must the bias be compared with the splitting?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
import scipy.linalg as sla_lab

def dw_solve(Vb, x0, mass, tilt, N=900, k=6):
    X = 2.0 * x0 + 1.5
    x = np.linspace(-X, X, N); h = x[1] - x[0]
    V = Vb * ((x / x0) ** 2 - 1) ** 2 + tilt * x / x0
    E, U = sla_lab.eigh_tridiagonal(1 / (mass * h**2) + V, np.full(N - 1, -0.5 / (mass * h**2)), select="i", select_range=(0, k - 1))
    return x, V, E, U / np.sqrt(h)

def lab_double_well(Vb=5.0, x0=1.5, mass=1.0, tilt=0.0):
    x, V, E, U = dw_solve(Vb, x0, mass, tilt)
    h = x[1] - x[0]
    fig, ax = plt.subplots(2, 1, figsize=(8, 6.5))
    ax[0].plot(x, V, "k", lw=1)
    sc = 0.25 * Vb
    for i in range(2):
        ax[0].plot(x, E[i] + sc * U[:, i] / np.abs(U[:, i]).max(), label=f"$E_{i}={E[i]:.4f}$")
    ax[0].set(ylim=(min(V.min(), 0) - 0.1 * Vb, 1.6 * Vb + E[1]), xlabel="$x$", ylabel="$E$"); ax[0].legend(fontsize=8)
    dE = E[1] - E[0]
    # start in the state built from the two lowest levels that is most localized on the left
    left = x < 0
    P = np.array([[np.sum(U[left, i] * U[left, j]) * h for j in range(2)] for i in range(2)])
    w, c = np.linalg.eigh(P); c = c[:, 1]
    t = np.linspace(0, 3 * 2 * np.pi / max(dE, 1e-12), 400)
    amp = sum(c[i] * c[j] * P[i, j] * np.cos((E[i] - E[j]) * t) for i in range(2) for j in range(2))
    ax[1].plot(t, amp); ax[1].set(xlabel="$t$", ylabel="$P_{left}(t)$", ylim=(-0.05, 1.05))
    plt.tight_layout(); plt.show()
    print(f"splitting dE = {dE:.3e}; tunnelling period 2 pi/dE = {2 * np.pi / dE:.3e}; bias energy difference between minima = {2 * tilt:.3e}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_double_well, Vb=widgets.FloatSlider(value=5, min=0.5, max=20, step=0.5, continuous_update=False),
                     x0=widgets.FloatSlider(value=1.5, min=0.6, max=3, step=0.1, continuous_update=False),
                     mass=widgets.FloatSlider(value=1, min=0.5, max=5, step=0.1, continuous_update=False),
                     tilt=widgets.FloatSlider(value=0, min=-0.2, max=0.2, step=0.002, readout_format=".3f", continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_double_well()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Why the even state is lower.** The even combination has no node at the barrier; its wavefunction stays finite
under the barrier and bends less, so it has less kinetic energy. The odd combination must pass through zero at $x=0$.
The energy difference is the price of that extra node, and it is tiny because the wavefunction there is
exponentially small anyway.

**Exponential sensitivity.** $\Delta E\propto e^{-S/\hbar}$ makes tunnel splittings a sensitive probe of barriers:
the ammonia inversion splitting changes by an order of magnitude in ND$_3$, where the larger mass increases the
action. Conversely, chemical reactions involving heavy atoms rarely tunnel at all.

**Coherence and its fragility.** The oscillation $P_R(t) = \sin^2(\Delta Et/2\hbar)$ is a coherent superposition
effect. Any bias larger than $\Delta E$, or any interaction with the environment that "measures" left versus right,
suppresses it. This links to localization (7.2) and decoherence (ADV-07).

**Connection to bands.** A periodic chain of wells, each coupled to its neighbours by a splitting like $\Delta E$,
forms a band of width $\sim2\Delta E$. This is the tight-binding limit of QM-08.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: the ammonia clock

**Problem.** In NH$_3$ the nitrogen atom tunnels through the plane of the three hydrogens. The splitting of the vibrational ground state is $0.793$ cm$^{-1}$ (23.8 GHz), the transition of the first maser (Gordon, Zeiger and Townes, 1955) and of the first
atomic clock (Lyons, 1949). In ND$_3$ it is only $0.053$ cm$^{-1}$. Can a simple one-dimensional double well explain both numbers?

**Model.** The coordinate is the height $x$ of N above the H plane, with effective mass $\mu=3m_Hm_N/(3m_H+m_N)$. We use the quartic double well $V=V_b[(x/x_0)^2-1]^2$ with the barrier height $V_b=2023$ cm$^{-1}$ and the equilibrium height
$x_0=0.383$ Å from the molecular geometry (Townes and Schawlow, 1955). There are no fitted parameters. We solve it with finite differences in physical units.
""")

code(r'''
from scipy import constants as C
import scipy.linalg as sla_nh3

cm_J = 100 * C.h * C.c
m_N, m_H, m_D = 14.00307401, 1.00782503, 2.01410178

def inversion_splitting(m_X, Vb=2023.0, x0=0.383e-10, N=4000):
    """Ground-state splitting (cm^-1) of a quartic double well for NX3."""
    mu = 3 * m_X * m_N / (3 * m_X + m_N) * C.atomic_mass
    x = np.linspace(-2.2 * x0, 2.2 * x0, N); h = x[1] - x[0]
    s = C.hbar**2 / (mu * h**2) / cm_J
    E = sla_nh3.eigh_tridiagonal(s + Vb * ((x / x0) ** 2 - 1) ** 2, np.full(N - 1, -0.5 * s),
                                 eigvals_only=True, select="i", select_range=(0, 1))
    return E[1] - E[0], mu / C.atomic_mass

dH, muH = inversion_splitting(m_H)
dD, muD = inversion_splitting(m_D)
dH_fine, _ = inversion_splitting(m_H, N=8000)
print(f"effective masses: NH3 {muH:.3f} u, ND3 {muD:.3f} u")
print(f"{'':8s}{'model (cm^-1)':>15s}{'model (GHz)':>13s}{'measured (cm^-1)':>18s}")
for name_x, d_x, meas in (("NH3", dH, 0.793), ("ND3", dD, 0.053)):
    print(f"{name_x:8s}{d_x:15.3f}{d_x * C.c * 100 / 1e9:13.2f}{meas:18.3f}")
print(f"isotope ratio: model {dH / dD:.1f}, measured {0.793 / 0.053:.1f}")
print(f"grid convergence: change of the NH3 splitting on halving h: {abs(dH_fine - dH) / dH:.1e}")
# how sensitive is the answer to the barrier height?
for Vb in (1800, 2023, 2300):
    print(f"  V_b = {Vb} cm^-1: NH3 splitting {inversion_splitting(m_H, Vb=Vb)[0]:.3f} cm^-1")
''')

md(r"""
**Conclusion.** Without any fit the model gives 1.3 cm$^{-1}$ for NH$_3$: the right order of magnitude, 1.6 times too large. It gets the isotope effect right: deuteration suppresses tunnelling by a factor of 16 (measured 15). The splitting depends exponentially on the action,
so small errors in the potential's shape or height translate into large relative errors, as the barrier scan shows. The *ratio* is much more robust, because the same potential enters both numbers. Spectroscopists therefore use the splitting to *measure* the barrier.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Explain why the doublet structure disappears for levels above the barrier.
2. For $V_0 = 12$, how many doublets lie below the barrier? Compare with the estimate $V_0/\hbar\omega$.
3. The Gaussian start shows small fast wiggles on top of the slow tunneling oscillation. Which energy differences set their frequency?

### B. Guided mathematical exercises
4. Derive Herring's formula $\Delta E = \frac{2\hbar^2}{m}\phi_L(0)\phi_L'(0)$ following the outline in §4.3.
5. Show that in the two-state model with bias, the ground-state probability in the left well is $\cos^2(\theta/2)$ with $\tan\theta = \Delta E/(2\epsilon a)$.
6. Show that the splitting of the ammonia inversion line (24 GHz) corresponds to a tunneling time of about 20 ps.

### C. Programming exercises
7. Implement a two-centre basis: oscillator ground states $\phi_{L,R}$ centred at $\pm a$ with frequency $\omega$. Compute the overlap $s$, $\varepsilon$ and $t$ analytically or by quadrature, solve the $2\times2$ generalized eigenproblem, and compare $2t$ with the exact $\Delta E$ for $V_0 = 2\dots20$.
8. Compute the splittings of the first three doublets for $V_0 = 20$ and plot $\ln\Delta E_k$ against the action $S(E_k)$ at each doublet energy.

### D. Numerical investigation
9. Determine the smallest splitting your FD code can resolve reliably. Increase $V_0$ until $\Delta E$ is dominated by round-off, and compare with the estimate $\epsilon_\text{mach}\hbar^2/(mh^2)$. How could the splitting be computed for even deeper wells? (*Hint:* compute it directly from Herring's formula with a high-accuracy $\phi_L$.)
10. Use the matrix Numerov method (QM-02) to improve the accuracy of $\Delta E$ at fixed $N$.

### E. Independent problem
11. **Triple well.** Construct a symmetric triple well and show that the lowest level splits into a triplet. Explain the ratio of the two spacings using a $3\times3$ tight-binding model.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the plot of §5.4.1 and extend it to $V_0 = 60$, using the grid resolution needed to stay above the round-off
floor. Show that the slope converges to $-1$.

### Level 2 — Independent investigation: the semiclassical prefactor
The instanton (or careful WKB) analysis gives $\Delta E = C\,\hbar\omega\sqrt{S_0/\hbar}\,e^{-S_0/\hbar}$ with
$S_0 = S(0)$ and a constant $C$ for the quartic double well. Determine $C$ numerically by fitting your exact splittings
for large $V_0$, and compare with the literature (e.g. the discussion in Garg, *Am. J. Phys.* **68**, 430 (2000)).
Explain why the Landau–Lifshitz formula $\Delta E\approx\frac{\hbar\omega}{\pi}e^{-S(\bar E)/\hbar}$ has the right
exponent but an inaccurate prefactor.

### Level 3 — Research question: dissipation-induced localization
Couple the two-state model to an environment that dephases left and right with rate $\gamma$ (Lindblad operator
$\propto\sigma_z$, see ADV-07).

*Hypothesis:* "For $\gamma\gg\Delta E/\hbar$, coherent oscillations are replaced by incoherent hopping with rate
$\Gamma\approx(\Delta E/\hbar)^2/\gamma$, so stronger dephasing *slows* tunneling (quantum Zeno effect)."

Test the hypothesis by integrating the master equation for the $2\times2$ density matrix, and discuss its
relevance to proton transfer and to flux qubits.
""")

md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), ch. 9 (WKB; double-well problems).
2. L. D. Landau and E. M. Lifshitz, *Quantum Mechanics (Non-relativistic Theory)*, 3rd ed., Pergamon (1977), §50 (tunnel splitting in a symmetric double well).
3. R. P. Feynman, R. B. Leighton and M. Sands, *The Feynman Lectures on Physics*, Vol. III, Addison-Wesley (1965), ch. 8–9 (the ammonia molecule as a two-state system).

### Further reading (optional)
4. C. Herring, "Critique of the Heitler–London method of calculating spin couplings at large distances", *Rev. Mod. Phys.* **34**, 631 (1962) — origin of the surface-integral formula for splittings.
5. A. Garg, "Tunnel splittings for one-dimensional potential wells revisited", *Am. J. Phys.* **68**, 430 (2000).
6. S. Coleman, *Aspects of Symmetry*, Cambridge University Press (1985), ch. 7 ("The uses of instantons").
""")

self_test_cell(B, r'''
checks["real problem: NH3/ND3 inversion splitting (order of magnitude; isotope ratio 13-19)"] = 0.3 < dH < 3 and 13 < dH / dD < 19 and abs(dH_fine - dH) / dH < 1e-2  # added: real-world
checks["FD second order for E_0 and Delta E"] = bool(np.allclose(p_E0[1:], 2.0, atol=0.1) and np.allclose(p_dE[1:], 2.0, atol=0.1))
checks["Herring formula within 5 %"] = abs(abs(herring) / dE - 1) < 0.05
checks["two-level dynamics with leakage (exact)"] = bool(np.max(np.abs(P_R_L - P_R_two)) < 1e-10)
checks["Gaussian tunnels as predicted"] = bool(np.sum(c**2) > 0.999 and w_doublet > 0.9 and np.max(np.abs(P_R - P_R_model)) < 0.15)
checks["ln(dE/prefactor) vs S0/hbar slope ~ -1"] = abs(slope + 1) < 0.05
checks["splitting decays with separation"] = bool(slope_a < 0)
checks["bias localization = two-state model"] = bool(np.max(np.abs(PL_ground - PL_model)[2 * tilts * A / dE0 < 30]) < 0.03)
checks["above round-off floor"] = bool(dE_scan.min() > 100 * floor)
''')

OUTPUT = B.save("notebooks/01_foundations/QM-05_double_well.ipynb")
