"""Builder for QM-08: Periodic Potential."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("QM-08", "Periodic Potential: Bloch Bands", module=1, week=4)
md, code = B.md, B.code

header(B, [
    ("Physical problem", r"A particle in a 1D periodic potential $V(x+a)=V(x)$: the cosine (Mathieu) lattice and the Kronig–Penney model"),
    ("Analytical methods", "Bloch theorem; free-electron folding; degenerate perturbation theory for band gaps (to all orders for the cosine); tight-binding limit; Kronig–Penney transfer-matrix condition"),
    ("Numerical methods", "Plane-wave (central-equation) diagonalization · finite differences on one cell with Bloch boundary conditions · exact references (Mathieu characteristic values, Kronig–Penney roots)"),
    ("Prerequisites", "QM-01 (FD), QM-02 (discontinuous potentials), QM-03/QM-04 (basis methods, quartic perturbation theory)"),
    ("Packages", "`numpy`, `scipy` (incl. `scipy.special.mathieu_a/b`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 300 MB RAM, runs in well under a minute"),
], ["Plane-wave basis (central equation)", "Bloch finite differences", "Exact references: Mathieu, Kronig–Penney",
    "Perturbative and tight-binding limits"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **State and use** Bloch's theorem: reduce the infinite crystal to one unit cell and a crystal momentum $k$ in the first Brillouin zone.
2. **Compute** band structures with a plane-wave basis (central equation) and with finite differences on one cell with twisted (Bloch) boundary conditions.
3. **Derive** band gaps by degenerate perturbation theory: $\Delta_1 = 2|V_G|$, and for the cosine lattice the $r$-th gap $\propto V_0^r$.
4. **Explain** how the convergence of a plane-wave expansion depends on the smoothness of the potential (exponential vs. algebraic).
5. **Describe** the crossover from nearly free electrons to tight binding, and test asymptotic formulas for bandwidth and band position.
6. **Verify** numerical bands against exact references: Mathieu characteristic values and the Kronig–Penney transcendental equation.
""")

md(r"""
## 2. Physical background

Electrons in crystals, cold atoms in optical lattices, electrons in semiconductor superlattices and light in photonic
crystals all move in **periodic potentials**. Periodicity has a dramatic consequence: the spectrum splits into
**allowed bands** separated by **forbidden gaps**. This is the origin of the distinction between metals, semiconductors
and insulators, and of Bragg reflection of waves.

Two limits frame the physics:

* **Nearly free particles** (weak potential): the free parabola $E=\hbar^2k^2/2m$ is only perturbed, except near the
  Bragg condition $k = \pm G/2$, where waves are strongly reflected and gaps open.
* **Tight binding** (deep potential): the particle is bound in individual wells, and tunnelling between neighbours
  broadens each level into a narrow band (compare the double-well splitting of QM-05).

**Questions investigated**

1. How do gaps open and grow with the potential strength?
2. How do bands evolve from free-particle parabolas to narrow tight-binding bands?
3. Which numerical method is best for smooth and for discontinuous periodic potentials?
""")

md(r"""
## 3. Mathematical formulation

$$
\hat H = -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + V(x),\qquad V(x+a) = V(x).
$$

### 3.1 Bloch's theorem

$\hat H$ commutes with the translation $\hat T_a\psi(x) = \psi(x+a)$, so eigenstates can be chosen with
$\hat T_a\psi = e^{ika}\psi$:

$$
\psi_{nk}(x+a) = e^{ika}\psi_{nk}(x)\quad\Longleftrightarrow\quad \psi_{nk}(x) = e^{ikx}u_{nk}(x),\ \ u_{nk}(x+a) = u_{nk}(x).
$$

$k$ is defined modulo $G = 2\pi/a$, so we restrict it to the **first Brillouin zone** $-\pi/a < k\le\pi/a$. For each $k$, the problem on
one cell with the **twisted boundary condition** $\psi(x+a)=e^{ika}\psi(x)$ has a discrete spectrum $E_n(k)$, $n=1,2,\dots$ (the bands).
Time reversal gives $E_n(-k) = E_n(k)$.

### 3.2 Models

* **Cosine lattice:** $V(x) = V_0\cos(2\pi x/a)$. Its only Fourier components are $V_{\pm G} = V_0/2$. With $v=\pi x/a$ the TISE becomes **Mathieu's
  equation** $y'' + (\alpha - 2q\cos2v)y=0$ with $\alpha = E/E_r$ and $q = V_0/2E_r$.
* **Kronig–Penney:** barriers of height $U$ and width $d$, separated by wells of width $w=a-d$.

The natural energy is the **recoil energy** $E_r = \hbar^2\pi^2/2ma^2$, the free kinetic energy at the zone boundary $k=\pi/a$.

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$, $m$, $a$ | Planck constant, mass, lattice constant | 1 |
| $G$ | reciprocal lattice vector $2\pi/a$ | $2\pi$ |
| $E_r$ | recoil energy $\hbar^2\pi^2/2ma^2$ | $\pi^2/2\approx4.93$ |
| $V_0$ | cosine amplitude | in units of $E_r$ |
| $U$, $d$ | KP barrier height and width | `U = 20`, `d = 0.2` |
""")

code(STANDARD_IMPORTS + r'''
from scipy.special import mathieu_a, mathieu_b
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from math import factorial

HBAR = MASS = 1.0
A_LAT = 1.0
G = 2 * np.pi / A_LAT
ER = HBAR**2 * np.pi**2 / (2 * MASS * A_LAT**2)        # recoil energy
print(f"numpy {np.__version__} | scipy {scipy.__version__}")
print(f"G = {G:.6f}, recoil energy E_r = {ER:.6f}")
''')

md(r"""
### 3.3 SI example: an optical lattice

Counter-propagating laser beams of wavelength $\lambda_L$ create a standing wave and, for atoms, a potential $\propto\cos(2k_Lx)$
with lattice constant $a=\lambda_L/2$. For $^{87}$Rb in a $1064$ nm lattice:
""")

code(r'''
m_rb = 86.909180 * constants.atomic_mass
lam_L = 1064e-9
a_si = lam_L / 2
Er_si = constants.hbar**2 * np.pi**2 / (2 * m_rb * a_si**2)
print(f"a = {a_si * 1e9:.0f} nm,  E_r / h = {Er_si / constants.h:.1f} Hz,  E_r / k_B = {Er_si / constants.k * 1e9:.1f} nK")
''')

md(r"""
Optical-lattice depths are routinely quoted in units of $E_r$, which corresponds to kHz frequencies and nanokelvin
temperatures. The dimensionless results below carry over directly.

## 4. Analytical derivation

### 4.1 Free particles in the reduced zone

For $V=0$ the plane waves $e^{i(k+mG)x}$ ($m\in\mathbb Z$) all satisfy the Bloch condition with the same $k$. In the reduced
zone the free parabola is therefore **folded**: $E_m^{(0)}(k) = \frac{\hbar^2}{2m}(k+mG)^2$. Folded branches cross at
$k=0$ and $k=\pm\pi/a$.

### 4.2 Central equation and the first gap

Expanding $\psi_k = \sum_m c_m e^{i(k+mG)x}$ and $V = \sum_m V_{mG}e^{imGx}$ turns the TISE into the **central equation**

$$
\Big[\frac{\hbar^2}{2m}(k+mG)^2 - E\Big]c_m + \sum_{m'} V_{(m-m')G}\,c_{m'} = 0 .
$$

At $k=\pi/a$ the states $m=0$ and $m=-1$ are degenerate, with energy $E_r$. Degenerate perturbation theory in this $2\times2$
block gives

$$
E_\pm = E_r + V_0^{\text{(avg)}} \pm |V_G|\quad\Longrightarrow\quad \Delta_1 = 2|V_G| ,
$$

with eigenstates $\cos(\pi x/a)$ and $\sin(\pi x/a)$, standing waves concentrated either on the potential minima
(lower edge) or on the maxima (upper edge). This is Bragg reflection in the language of energy levels.

### 4.3 Higher gaps of the cosine lattice

The cosine couples only neighbouring plane waves ($m\leftrightarrow m\pm1$). The $r$-th gap, between $\pm rG/2$, opens only in
**$r$-th order**, along the chain of $r-1$ intermediate plane waves. In Mathieu units (energies $p^2$, coupling $-q$ between
$p$ and $p\pm2$) the effective coupling is $q^r/\prod_{j=1}^{r-1}4j(r-j)$, so

$$
\Delta_r \approx E_r\,\frac{2q^r}{4^{r-1}\,[(r-1)!]^2},\qquad q = \frac{V_0}{2E_r}:\qquad
\Delta_1 \approx V_0,\quad \Delta_2\approx\frac{V_0^2}{8E_r},\quad\Delta_3\approx\frac{V_0^3}{256E_r^2}.
$$

### 4.4 Tight-binding limit

For $V_0\gg E_r$ each minimum of the cosine is a deep, nearly harmonic well:
$V\approx -V_0 + \frac12 V_0G^2y^2 - \frac1{24}V_0G^4y^4$. This gives $\hbar\omega = \hbar G\sqrt{V_0/m}$, and with the quartic
correction (as in QM-06) the lowest band is centred at

$$
\bar E_1 \approx -V_0 + \tfrac12\hbar\omega - \frac{\hbar^2G^2}{32m}.
$$

Tunnelling with amplitude $J$ between neighbouring wells gives $E_1(k) = \bar E_1 - 2J\cos ka$, a band of width $4J$. For the
standard lattice $V = sE_r\sin^2(\pi x/a)$, which is our cosine with $s = 2V_0/E_r$ up to a shift, the asymptotic result is
(Zwerger, 2003)

$$
\frac{J}{E_r}\approx\frac{4}{\sqrt\pi}\,s^{3/4}\,e^{-2\sqrt s}.
$$

### 4.5 Kronig–Penney condition

In the well the solution is $e^{\pm i\alpha x}$ with $\hbar\alpha=\sqrt{2mE}$; in the barrier it is $e^{\pm i\beta x}$ with $\hbar\beta=\sqrt{2m(E-U)}$, which is
imaginary for $E<U$. Matching $\psi$ and $\psi'$ at the two interfaces gives a transfer matrix $\mathsf M(E)$ over one cell with $\det\mathsf M=1$.
The Bloch condition requires the eigenvalue $e^{ika}$ of $\mathsf M$, that is, $\cos ka = \frac12\operatorname{tr}\mathsf M$:

$$
\cos ka = \cos\alpha w\,\cos\beta d - \frac{\alpha^2+\beta^2}{2\alpha\beta}\,\sin\alpha w\,\sin\beta d .
$$

Energies where the right-hand side lies in $[-1,1]$ are allowed and form the bands. All other energies are gaps.
""")

code(r'''
# SymPy: the 2x2 degenerate block at k = pi/a and the second-order effective coupling for the cosine
E_, V0s, Ers = smp.symbols("E V_0 E_r", positive=True)
block = smp.Matrix([[Ers, V0s / 2], [V0s / 2, Ers]])
print("degenerate block eigenvalues at k = pi/a:", list(block.eigenvals().keys()))
q_ = V0s / (2 * Ers)
# second gap: chain p = -2 -> 0 -> 2 in Mathieu units (energies p^2): coupling q^2 / (4 - 0)
gap2 = smp.simplify(Ers * 2 * q_**2 / (2**2 - 0**2))
gap3 = smp.simplify(Ers * 2 * q_**3 / ((3**2 - 1**2) * (3**2 - 1**2)))
print("Delta_2 =", gap2, "   Delta_3 =", gap3)
assert smp.simplify(gap2 - V0s**2 / (8 * Ers)) == 0 and smp.simplify(gap3 - V0s**3 / (256 * Ers**2)) == 0
''')

md(r"""
## 5. Numerical methods

### 5.1 Plane-wave basis (central equation)

**Discretization.** Truncate to $|m|\le M$ (that is, $2M+1$ plane waves). The Hamiltonian matrix is
$H_{mm'} = \frac{\hbar^2}{2m}(k+mG)^2\delta_{mm'} + V_{(m-m')G}$. For the cosine it is **tridiagonal**. For a general potential it is a dense
Toeplitz-plus-diagonal matrix.

**Convergence.** The truncation error is governed by how fast $V_{mG}$ decays.

* *Cosine* (entire function): only $V_{\pm G}\ne0$. Components with large $|m|$ enter through ever longer chains, so the error falls
  **faster than exponentially**, and $M\approx 15$ reaches machine precision for the low bands.
* *Kronig–Penney* (discontinuous): $V_{mG} = \frac{U}{\pi m}\sin(\pi md/a)\sim 1/m$. The missing second-order contributions
  $\sum_{|m|>M}|V_{mG}|^2/(\hbar^2m^2G^2/2m)\sim\sum m^{-4}$ give an **algebraic** error $\propto M^{-3}$.

**Algorithm.** For each $k$: build the matrix and compute its lowest eigenvalues (`eigh_tridiagonal` for the cosine, `eigvalsh` otherwise).
""")

code(r'''
def pw_cosine(k, V0, M=20, nb=6):
    """Lowest nb bands at crystal momentum k for V = V0 cos(G x), 2M+1 plane waves."""
    nb = min(nb, 2 * M + 1)
    m = np.arange(-M, M + 1)
    diag = HBAR**2 / (2 * MASS) * (k + m * G)**2
    return eigh_tridiagonal(diag, np.full(2 * M, V0 / 2), select="i", select_range=(0, nb - 1), eigvals_only=True)


def mathieu_edges(V0, n_edges=7):
    """Exact band edges of the cosine lattice from Mathieu characteristic values (sorted for q > 0)."""
    q = V0 / (2 * ER)
    seq = [mathieu_a(0, q)]
    r = 1
    while len(seq) < n_edges:
        seq += [mathieu_b(r, q), mathieu_a(r, q)]
        r += 1
    return np.array(seq[:n_edges]) * ER


# Exact edges: band n spans [edge_{2n-2}, edge_{2n-1}]; k = 0 for a_{even}, b_{even}; k = pi/a for a_{odd}, b_{odd}
pw_vs_mathieu = 0.0
for V0 in [0.2 * ER, 2 * ER, 10 * ER]:
    pw_edges = np.sort(np.concatenate([pw_cosine(0.0, V0, nb=4), pw_cosine(np.pi / A_LAT, V0, nb=4)]))[:7]
    dev = np.max(np.abs(pw_edges - mathieu_edges(V0)))
    pw_vs_mathieu = max(pw_vs_mathieu, dev)
    print(f"V0 = {V0 / ER:5.1f} E_r: max |plane waves - Mathieu| over 7 band edges = {dev:.1e}")

# convergence in M for a strong potential
V0_test = 10 * ER
ref = pw_cosine(np.pi / 3, V0_test, M=60, nb=4)
print("cosine, V0 = 10 E_r, k = pi/3: error vs M")
pw_conv_cos = []
for M in [2, 4, 6, 8, 10, 12, 14]:
    e = np.max(np.abs(pw_cosine(np.pi / 3, V0_test, M=M, nb=4) - ref))
    pw_conv_cos.append(e)
    print(f"   M = {M:>2} ({2 * M + 1:>2} plane waves): {e:.2e}")
gain = np.log10(np.array(pw_conv_cos[:-1]) / np.array(pw_conv_cos[1:]))     # digits gained per step
print("digits gained per step (M -> M+2):", np.round(gain[:3], 1))
assert pw_vs_mathieu < 1e-9 and pw_conv_cos[3] < 1e-10 and gain[1] > gain[0]
''')

md(r"""
The plane-wave and Mathieu results agree to about $10^{-11}$, so either can serve as the exact reference for the cosine.
The error falls faster than exponentially with $M$: the number of digits gained per step grows. Already 17 plane waves reach the
round-off floor (a few $10^{-12}$ for energies of order $V_0$) even for $V_0=10E_r$.

**Kronig–Penney with plane waves.** For a barrier of height $U$ on $|x|<d/2$, $V_{mG} = U\,\frac{\sin(\pi m d/a)}{\pi m}$ ($V_0 = Ud/a$).
""")

code(r'''
U_KP, D_KP = 20.0, 0.2
W_KP = A_LAT - D_KP


def kp_fourier(n):
    n = np.asarray(n, dtype=float)
    out = np.full(n.shape, U_KP * D_KP / A_LAT)
    nz = n != 0
    out[nz] = U_KP * np.sin(np.pi * n[nz] * D_KP / A_LAT) / (np.pi * n[nz])
    return out


def pw_general(k, M, fourier, nb=4):
    m = np.arange(-M, M + 1)
    H = np.diag(HBAR**2 / (2 * MASS) * (k + m * G)**2) + fourier(m[:, None] - m[None, :])
    return sla.eigvalsh(H, subset_by_index=[0, nb - 1])


def kp_rhs(E, U=U_KP, d=D_KP, w=W_KP):
    """Right-hand side of the Kronig-Penney condition; complex sqrt covers E < U and E > U."""
    al = np.sqrt(2 * MASS * (E + 0j)) / HBAR
    be = np.sqrt(2 * MASS * (E - U + 0j)) / HBAR
    val = np.cos(al * w) * np.cos(be * d) - (al**2 + be**2) / (2 * al * be) * np.sin(al * w) * np.sin(be * d)
    return val.real


def kp_levels(k, nb=4, E_max=200.0):
    Es = np.linspace(1e-6, E_max, 20001)
    f = kp_rhs(Es) - np.cos(k * A_LAT)
    idx = np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0][:nb]
    return np.array([brentq(lambda E: kp_rhs(E) - np.cos(k * A_LAT), Es[i], Es[i + 1], xtol=1e-14) for i in idx])


k_test = np.pi / 3
E_kp = kp_levels(k_test)
M_list = np.array([10, 20, 40, 80, 160, 320])
err_pw_kp = np.array([np.max(np.abs(pw_general(k_test, M, kp_fourier) - E_kp)) for M in M_list])
p_pw_kp = np.log2(err_pw_kp[:-1] / err_pw_kp[1:])
print("KP exact levels at k = pi/3:", np.round(E_kp, 8))
for M, e in zip(M_list, err_pw_kp):
    print(f"   M = {M:>3}: max error {e:.2e}")
print("observed algebraic orders in M:", np.round(p_pw_kp, 3), "  (expected 3)")
assert np.allclose(p_pw_kp[1:], 3.0, atol=0.1)
''')

md(r"""
Exactly as predicted, each doubling of $M$ gains only a factor $2^3=8$: the jump discontinuities of the Kronig–Penney
potential make plane waves inefficient. A potential with a kink would give $V_{mG}\sim m^{-2}$, and so on. **The smoother the potential, the
better plane waves work.** This is the reason why pseudopotentials are used in solid-state electronic-structure codes.

### 5.2 Finite differences with Bloch boundary conditions

**Discretization.** Cover one cell with $N$ points $x_j = x_0 + (j+\frac12)h$, $h=a/N$. The second difference at $j=0$ needs $\psi_{-1}$, and the
Bloch condition gives $\psi_{-1} = e^{-ika}\psi_{N-1}$. Likewise $\psi_N = e^{ika}\psi_0$. The FD matrix is the periodic tridiagonal matrix
with **twisted corners**:

$$
H_{0,N-1} = -t\,e^{-ika},\qquad H_{N-1,0} = -t\,e^{+ika},\qquad t=\frac{\hbar^2}{2mh^2}.
$$

It is Hermitian (complex for $0<k<\pi/a$) and has order $O(h^2)$. It is sparse (tridiagonal plus two corners), so we use shift-invert `eigsh`. For Kronig–Penney we place the barrier edges on cell
boundaries and use cell-averaged potential values (QM-02). This keeps second-order convergence.

**Algorithm.** For each $k$: build the sparse matrix and compute the lowest eigenvalues by shift-invert Lanczos with a shift below the spectrum.
""")

code(r'''
def bloch_fd(k, Vfun, N, nb=4, vectors=False):
    """Lowest nb Bloch-FD eigenvalues at crystal momentum k (twisted periodic boundary conditions)."""
    h = A_LAT / N
    x = -A_LAT / 2 + h * (np.arange(N) + 0.5)
    t = HBAR**2 / (2 * MASS * h**2)
    V = Vfun(x, h)
    H = sp.diags([-t * np.ones(N - 1), 2 * t + V, -t * np.ones(N - 1)], [-1, 0, 1], format="lil", dtype=complex)
    H[0, N - 1] = -t * np.exp(-1j * k * A_LAT)
    H[N - 1, 0] = -t * np.exp(1j * k * A_LAT)
    H = H.tocsc()
    if vectors:                                  # dense solver when eigenvectors are needed (small N)
        Hd = H.toarray()
        E, U = sla.eigh(Hd, subset_by_index=[0, nb - 1])
        return E, U, x, Hd
    E = spla.eigsh(H, k=nb, sigma=V.min() - 1.0, which="LM", return_eigenvectors=False)   # shift-invert below the spectrum
    return np.sort(E.real)


def V_cos(V0):
    return lambda x, h: V0 * np.cos(G * x)


def V_kp(x, h):                                # cell-averaged barrier on |x| < d/2
    lo, hi = x - h / 2, x + h / 2
    overlap = np.clip(np.minimum(hi, D_KP / 2) - np.maximum(lo, -D_KP / 2), 0, None)
    return U_KP * overlap / h


V0_c = 2 * ER
_, _, _, H_test = bloch_fd(0.7, V_cos(V0_c), 100, vectors=True)
herm = np.max(np.abs(H_test - H_test.conj().T))

N_fd = np.array([50, 100, 200, 400, 800])
ref_cos = pw_cosine(k_test, V0_c)[:4]
fd_cos = np.array([bloch_fd(k_test, V_cos(V0_c), N) for N in N_fd])
err_fd_cos = np.max(np.abs(fd_cos - ref_cos), axis=1)
p_fd_cos = np.log2(err_fd_cos[:-1] / err_fd_cos[1:])
rich_cos = np.max(np.abs((4 * fd_cos[-1] - fd_cos[-2]) / 3 - ref_cos))

fd_kp = np.array([bloch_fd(k_test, V_kp, N) for N in N_fd])
err_fd_kp = np.max(np.abs(fd_kp - E_kp), axis=1)
p_fd_kp = np.log2(err_fd_kp[:-1] / err_fd_kp[1:])
rich_kp = np.max(np.abs((4 * fd_kp[-1] - fd_kp[-2]) / 3 - E_kp))

print(f"Hermiticity: max |H - H^dagger| = {herm:.1e}")
print(f"{'N':>5} {'cosine (V0 = 2 E_r)':>20} {'Kronig-Penney':>15}")
for N, e1, e2 in zip(N_fd, err_fd_cos, err_fd_kp):
    print(f"{N:>5} {e1:>20.3e} {e2:>15.3e}")
print("orders cosine:", np.round(p_fd_cos, 3), "  orders KP:", np.round(p_fd_kp, 3))
print(f"Richardson (400, 800): cosine error {rich_cos:.1e},  KP error {rich_kp:.1e}")
assert herm == 0 and np.allclose(p_fd_cos, 2, atol=0.02) and np.allclose(p_fd_kp, 2, atol=0.02)
assert rich_cos < 1e-6 and rich_kp < 1e-4
''')

md(r"""
FD converges with order 2 for both potentials and with almost the same error. Because the barrier edges sit on cell boundaries, the
discontinuity does not spoil the order. FD hardly cares about the smoothness of the potential, whereas plane waves are extremely sensitive to it.

### 5.3 Symmetry checks: $E(k) = E(-k) = E(k+G)$
""")

code(r'''
ks = np.array([0.3, 1.1, 2.5])
sym_err = 0.0
for kk in ks:
    e0 = bloch_fd(kk, V_cos(V0_c), 200)
    sym_err = max(sym_err, np.max(np.abs(bloch_fd(-kk, V_cos(V0_c), 200) - e0)),
                  np.max(np.abs(bloch_fd(kk + G, V_cos(V0_c), 200) - e0)))
    sym_err = max(sym_err, np.max(np.abs(pw_cosine(-kk, V0_c) - pw_cosine(kk, V0_c))),
                  np.max(np.abs(pw_cosine(kk + G, V0_c, M=30)[:4] - pw_cosine(kk, V0_c, M=30)[:4])))
print(f"max deviation from E(k) = E(-k) = E(k+G): {sym_err:.1e}")
free_err = np.max(np.abs(pw_cosine(0.9, 0.0, nb=5) - np.sort(0.5 * (0.9 + G * np.arange(-3, 4))**2)[:5]))
print(f"free-particle limit (V0 = 0): max deviation from folded parabolas = {free_err:.1e}")
assert sym_err < 1e-9 and free_err < 1e-12
''')

md(r"""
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


k_grid = np.linspace(-np.pi, np.pi, 101)
cases = [("cosine: plane waves, M = 15", lambda: np.array([pw_cosine(k, V0_c, M=15)[:4] for k in k_grid]), "cos"),
         ("cosine: Bloch FD, N = 400", lambda: np.array([bloch_fd(k, V_cos(V0_c), 400) for k in k_grid]), "cos"),
         ("KP: plane waves, M = 160", lambda: np.array([pw_general(k, 160, kp_fourier) for k in k_grid]), "kp"),
         ("KP: Bloch FD, N = 400", lambda: np.array([bloch_fd(k, V_kp, 400) for k in k_grid]), "kp"),
         ("KP: transcendental roots (reference)", lambda: np.array([kp_levels(k) for k in k_grid]), "kp")]
ref_c = np.array([pw_cosine(k, V0_c, M=40)[:4] for k in k_grid])
ref_k = np.array([kp_levels(k) for k in k_grid])
rows = []
for name, fn, kind in cases:
    t, Eb = timed(fn, repeats=1)
    ref = ref_c if kind == "cos" else ref_k
    rows.append((name, np.max(np.abs(Eb - ref)), t))
print(f"{'method (4 bands, 101 k-points)':<40} {'max error':>11} {'time [s]':>9}")
for r in rows:
    print(f"{r[0]:<40} {r[1]:>11.2e} {r[2]:>9.3f}")
assert rows[0][1] < 1e-10 and rows[2][1] < rows[3][1]
''')

md(r"""
| Criterion | Plane waves | Bloch FD | Exact references |
|---|---|---|---|
| Convergence | super-exponential (cosine), $M^{-3}$ (step potential) | $h^2$ for both (with aligned interfaces) | exact |
| Matrix | $(2M+1)^2$, tridiagonal for the cosine | $N\times N$ Hermitian, tridiagonal + 2 corners | none |
| Generality | any periodic $V$ with known Fourier coefficients | any $V(x)$ on a grid | cosine (Mathieu), piecewise constant (transfer matrix) |
| Bloch functions | as Fourier coefficients | on the grid | from Ai/sin/cos pieces |
| Weakness | discontinuous potentials | slow (second order) | special cases only |

**Lessons.** (1) For smooth potentials plane waves are spectacularly efficient: 31 basis functions reach round-off
accuracy. (2) Even for the discontinuous Kronig–Penney potential, plane waves beat second-order FD at a comparable matrix size, because
$M^{-3}$ beats $N^{-2}$. However, each doubling of $M$ gains only a factor 8, and the dense matrix costs $O(M^3)$ per $k$. FD with Richardson
extrapolation (§5.2) reaches similar accuracy. (3) Whenever an exact characteristic equation exists, root finding on it is the
gold standard for verification.

## 7. Visualization

### 7.1 Band structure: from free particles to bands
""")

code(r'''
k_plot = np.linspace(-np.pi, np.pi, 301)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
for ax, V0 in zip(axs, [0.0, 1.0 * ER, 4.0 * ER]):
    bands = np.array([pw_cosine(k, V0, nb=5) for k in k_plot]) / ER
    for n in range(5):
        ax.plot(k_plot / np.pi, bands[:, n], lw=2)
    if V0 > 0:
        free = np.sort(np.array([0.5 * (k_plot + G * m)**2 for m in range(-3, 4)]), axis=0)[:5] / ER
        for n in range(5):
            ax.plot(k_plot / np.pi, free[n], "k:", lw=0.8)
        edges = mathieu_edges(V0, 8) / ER
        for j in range(1, 8, 2):
            ax.axhspan(edges[j], edges[j + 1] if j + 1 < len(edges) else edges[j], color="gray", alpha=0.15)
    ax.set_title(f"$V_0 = {V0 / ER:.0f}\\,E_r$" + (" (free, folded)" if V0 == 0 else " (gaps shaded)"))
    ax.set_xlabel(r"$ka/\pi$")
    ax.set_ylim(-4.2, 20)
axs[0].set_ylabel(r"$E/E_r$")
plt.tight_layout()
plt.show()
''')

md(r"""
For $V_0=0$ the folded parabolas cross at $k=0$ and $k=\pm\pi/a$. A potential lifts these degeneracies, and the first
gap at the zone boundary is close to $V_0$. Higher gaps are much smaller, since they open in higher order. Away from the crossings the
bands remain close to the free parabolas (dotted).

### 7.2 Gap sizes versus potential strength
""")

code(r'''
V0_scan = np.logspace(-2, np.log10(8), 30) * ER
gaps = np.zeros((len(V0_scan), 3))
for i, V0 in enumerate(V0_scan):
    e = mathieu_edges(V0, 7)
    gaps[i] = [e[2] - e[1], e[4] - e[3], e[6] - e[5]]
pred = np.array([[ER * 2 * (V0 / (2 * ER))**r / (4**(r - 1) * factorial(r - 1)**2) for r in (1, 2, 3)] for V0 in V0_scan])
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for r in range(3):
    ax.loglog(V0_scan / ER, gaps[:, r] / ER, "o", ms=4, color=f"C{r}", label=f"gap {r + 1} (Mathieu, exact)")
    ax.loglog(V0_scan / ER, pred[:, r] / ER, "-", color=f"C{r}", lw=1, label=f"order-{r + 1} perturbation theory")
ax.set_xlabel(r"$V_0/E_r$")
ax.set_ylabel(r"$\Delta_r/E_r$")
ax.set_ylim(1e-9, 20)
ax.set_title(r"Band gaps of the cosine lattice: $\Delta_r\propto V_0^{\,r}$")
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.show()
weak = V0_scan < 0.1 * ER
gap_formula_err = np.max(np.abs(gaps[weak] / pred[weak] - 1))
slopes = [np.polyfit(np.log(V0_scan[weak]), np.log(gaps[weak, r]), 1)[0] for r in range(3)]
print(f"weak potential (V0 < 0.1 E_r): max relative deviation from PT = {gap_formula_err:.1e}; log-log slopes {np.round(slopes, 3)}")
assert gap_formula_err < 1e-3 and np.allclose(slopes, [1, 2, 3], atol=0.01)
''')

md(r"""
### 7.3 Bloch functions at the first gap
""")

code(r'''
V0_b = 2 * ER
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
Eb, Ub, xb, _ = bloch_fd(np.pi / A_LAT, V_cos(V0_b), 400, nb=2, vectors=True)
for n, ls in zip(range(2), ["-", "--"]):
    psi = Ub[:, n]
    # continue over three cells with the Bloch phase
    xs = np.concatenate([xb + j * A_LAT for j in range(-1, 2)])
    ps = np.concatenate([psi * np.exp(1j * np.pi * j) for j in range(-1, 2)])
    dens = np.abs(ps)**2 / (A_LAT / 400)
    axs[0].plot(xs, dens, ls, lw=2, label=f"band {n + 1}, $k=\\pi/a$, $E = {Eb[n] / ER:.3f}E_r$")
axs[0].plot(xs, 1 + 0.5 * np.cos(G * xs), "k", lw=0.8, alpha=0.6, label="potential (scaled)")
axs[0].set_xlabel("$x/a$")
axs[0].set_ylabel(r"$|\psi|^2$ (per cell)")
axs[0].set_title("Standing waves at the zone boundary")
axs[0].legend(fontsize=8)

Ek, Uk, xk, _ = bloch_fd(0.5 * np.pi / A_LAT, V_cos(V0_b), 400, nb=1, vectors=True)
psi = Uk[:, 0] * np.exp(-1j * np.angle(Uk[200, 0]))
u = psi * np.exp(-1j * 0.5 * np.pi * xk / A_LAT)
axs[1].plot(xk, psi.real / np.max(np.abs(psi)), label=r"Re $\psi_k$")
axs[1].plot(xk, psi.imag / np.max(np.abs(psi)), label=r"Im $\psi_k$")
axs[1].plot(xk, np.abs(u) / np.max(np.abs(u)), "k", lw=2, label=r"$|u_k| = |\psi_k|$ (periodic)")
axs[1].set_xlabel("$x/a$")
axs[1].set_title(r"Band 1 at $k = \pi/2a$: travelling Bloch wave")
axs[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# lower edge concentrates on the minima (x = +-a/2), upper edge on the maximum (x = 0)
w_min = [np.sum(np.abs(Ub[np.abs(xb) > A_LAT / 4, n])**2) for n in range(2)]
print(f"probability in the half cell around the potential minima: band 1 top {w_min[0]:.3f}, band 2 bottom {w_min[1]:.3f}")
assert w_min[0] > 0.5 > w_min[1]
''')

md(r"""
At $k=\pi/a$ both edge states are standing waves. The lower one piles up in the potential minima and the upper one on the
maxima. Their energy difference is the gap, which is the real-space picture of §4.2. Inside the zone the Bloch function is a
travelling wave whose modulus is lattice-periodic.

### 7.4 Crossover to tight binding
""")

code(r'''
s_scan = np.array([2, 4, 6, 8, 12, 16, 20, 24, 32, 40], dtype=float)   # s = 2 V0 / E_r
width, center = [], []
for s in s_scan:
    V0 = s * ER / 2
    e0 = pw_cosine(0.0, V0, M=30, nb=1)[0]
    ep = pw_cosine(np.pi / A_LAT, V0, M=30, nb=1)[0]
    width.append(ep - e0)
    center.append((ep + e0) / 2)
width, center = np.array(width), np.array(center)
J_formula = ER * 4 / np.sqrt(np.pi) * s_scan**0.75 * np.exp(-2 * np.sqrt(s_scan))
V0s_ = s_scan * ER / 2
harm = -V0s_ + 0.5 * HBAR * G * np.sqrt(V0s_ / MASS)
harm_q = harm - HBAR**2 * G**2 / (32 * MASS)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
axs[0].semilogy(s_scan, width / ER, "o-", label="exact bandwidth (band 1)")
axs[0].semilogy(s_scan, 4 * J_formula / ER, "k--", label=r"$4J$, $J = \frac{4}{\sqrt{\pi}}s^{3/4}e^{-2\sqrt{s}}E_r$")
axs[0].set_xlabel(r"lattice depth $s = 2V_0/E_r$")
axs[0].set_ylabel(r"$W/E_r$")
axs[0].legend(fontsize=8)
axs[0].set_title("Bandwidth: exponential suppression")
axs[1].plot(s_scan, (center - harm) / ER, "o-", label="harmonic only")
axs[1].plot(s_scan, (center - harm_q) / ER, "s-", label="harmonic + quartic PT")
axs[1].axhline(0, color="k", lw=0.5)
axs[1].set_xlabel(r"$s = 2V_0/E_r$")
axs[1].set_ylabel(r"$(\bar E_1 - \mathrm{approx})/E_r$")
axs[1].legend(fontsize=8)
axs[1].set_title("Band centre versus harmonic-well estimates")
plt.tight_layout()
plt.show()
ratio_tb = width / (4 * J_formula)
print("W / 4J:", np.round(ratio_tb, 3))
print("centre - (harmonic + quartic) [E_r]:", np.round((center - harm_q) / ER, 4))
assert np.all(np.diff(ratio_tb) > 0) and ratio_tb[-1] > 0.9
res = np.abs(center - harm_q)
slope_res = np.polyfit(np.log(s_scan[4:]), np.log(res[4:]), 1)[0]
print(f"log-log slope of the residual for s >= 12: {slope_res:.2f}")
assert np.all(np.diff(res[2:]) < 0) and res[-1] < 0.02 * ER and -1 < slope_res < -0.4
''')

md(r"""
The bandwidth falls exponentially with $\sqrt s$. The exact width stays below the asymptotic value $4J$:
$W/4J$ rises monotonically towards 1, from about 0.66 at $s=2$ to above 0.9 at $s=40$. The band centre converges to the
harmonic-plus-quartic estimate. Beyond $s\approx6$ the residual decreases steadily, with a log-log slope of about $-0.6$ for $s\ge12$.
This is close to the $s^{-1/2}$ expected for the next order in $\hbar\omega/V_0$.

### 7.5 Kronig–Penney: allowed energies from the transfer matrix
""")

code(r'''
E_line = np.linspace(0.01, 120, 6000)
rhs = kp_rhs(E_line)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
axs[0].plot(E_line, rhs, lw=1.5)
axs[0].axhspan(-1, 1, color="green", alpha=0.12)
axs[0].axvline(U_KP, color="r", ls=":", label="barrier height $U$")
axs[0].set_ylim(-4, 4)
axs[0].set_xlabel("$E$")
axs[0].set_ylabel(r"$\frac{1}{2}\mathrm{tr}\,\mathsf{M}(E)$")
axs[0].set_title(r"Allowed bands where $|\frac{1}{2}\mathrm{tr}\,\mathsf{M}|\leq 1$")
axs[0].legend(fontsize=8)
k_line = np.linspace(0, np.pi, 61)
E_lines = np.array([kp_levels(k, nb=5) for k in k_line])
for n in range(5):
    axs[1].plot(k_line / np.pi, E_lines[:, n], color="C0", lw=2)
    axs[1].plot(-k_line / np.pi, E_lines[:, n], color="C0", lw=2)
axs[1].plot([], [], color="C0", lw=2, label="exact (transcendental roots)")
Ek_fd = np.array([bloch_fd(k, V_kp, 400) for k in np.linspace(0, np.pi, 9)])
for n in range(4):
    axs[1].plot(np.linspace(0, 1, 9), Ek_fd[:, n], "kx", ms=5)
axs[1].plot([], [], "kx", label="Bloch FD, N = 400")
axs[1].set_xlabel(r"$ka/\pi$")
axs[1].set_ylabel("$E$")
axs[1].set_ylim(0, 120)
axs[1].set_title(f"Kronig–Penney bands ($U={U_KP:.0f}$, $d={D_KP}a$)")
axs[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
''')

md(r"""
The lowest band lies below the barrier top and is narrow (tunnelling). Bands above $U$ are wide, and the gaps between them shrink
with energy, because the barrier becomes a weak perturbation for fast particles.

### 7.6 Interactive exploration (optional)
""")

code(r'''
def explore(V0_over_Er=2.0, nb=5):
    V0 = V0_over_Er * ER
    bands = np.array([pw_cosine(k, V0, nb=nb) for k in k_plot]) / ER
    fig, ax = plt.subplots(figsize=(6, 4))
    for n in range(nb):
        ax.plot(k_plot / np.pi, bands[:, n])
    ax.set_xlabel(r"$ka/\pi$")
    ax.set_ylabel(r"$E/E_r$")
    ax.set_title(f"cosine lattice, V0 = {V0_over_Er:.1f} E_r")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, V0_over_Er=widgets.FloatSlider(value=2, min=0, max=20, step=0.2), nb=widgets.IntSlider(value=5, min=1, max=8))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.7 Interactive parameter laboratory: band structure of an adjustable lattice

Bands of a cosine lattice $V=V_0\cos(2\pi x/a)$ or a rectangular (Kronig–Penney) lattice in the plane-wave basis. Energies are in units of $E_0=\hbar^2(\pi/a)^2/2m$, the free-electron energy at the zone boundary. Parameters: the potential strength, the shape, the barrier fraction
of the Kronig–Penney lattice and the number of bands.

**Experiments:** (1) For the cosine lattice, compare the first gap with $V_0$ and the second gap with $V_0^2$. (2) For Kronig–Penney, find a barrier fraction at which the *second* gap closes. Why does that happen? (3) How narrow does the lowest band become for deep lattices?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def bands_pw(V0, shape="cosine", w=0.5, nb=4, nk=61, M=20):
    """Bands in units of hbar^2 (pi/a)^2/2m for q in [-1, 1] (units of pi/a)."""
    m = np.arange(-M, M + 1)
    if shape == "cosine":
        Vg = {0: 0.0, 1: V0 / 2, -1: V0 / 2}
    else:                                                       # rectangular barriers of height V0 and width fraction w
        Vg = {G: V0 * (w if G == 0 else np.sin(np.pi * G * w) / (np.pi * G)) for G in range(-2 * M, 2 * M + 1)}
    H0 = np.array([[Vg.get(i - j, 0.0) for j in m] for i in m], dtype=float)
    qs = np.linspace(-1, 1, nk)
    return qs, np.array([np.linalg.eigvalsh(H0 + np.diag((q + 2.0 * m) ** 2))[:nb] for q in qs])

def lab_bands(V0=2.0, shape="cosine", w=0.5, nb=4):
    qs, E = bands_pw(V0, shape, w, nb)
    free = bands_pw(0.0, shape, w, nb)[1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    for i in range(nb):
        ax[0].plot(qs, E[:, i], color=f"C{i}")
        ax[0].plot(qs, free[:, i], color="gray", lw=0.8, ls=":")
    ax[0].set(xlabel="$q$ ($\\pi/a$)", ylabel="$E/E_0$", title=f"{shape} lattice, $V_0={V0:g}E_0$ (dotted: free electron)")
    gaps = [E[:, i + 1].min() - E[:, i].max() for i in range(nb - 1)]
    widths = [E[:, i].max() - E[:, i].min() for i in range(nb)]
    ax[1].bar(range(1, nb + 1), widths, width=0.35, label="band width"); ax[1].bar(np.arange(1, nb) + 0.5, gaps, width=0.35, color="C3", label="gap")
    ax[1].set(xlabel="band index", title="widths and gaps"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    print("gaps (E0):", np.round(gaps, 4), "  lowest band width:", f"{widths[0]:.4f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_bands, V0=widgets.FloatSlider(value=2, min=0, max=30, step=0.1, continuous_update=False), shape=["cosine", "Kronig-Penney"],
                     w=widgets.FloatSlider(value=0.5, min=0.05, max=0.95, step=0.05, continuous_update=False), nb=widgets.IntSlider(value=4, min=2, max=6))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_bands()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Bands and gaps from interference.** Gaps open where Bragg reflection couples $k$ and $k-G$. The two standing-wave
combinations sample the potential differently (minima versus maxima), and the energy difference between them is the gap. In a weak
potential the $r$-th gap is an $r$-th order process, so higher gaps are tiny for smooth potentials. A step potential has Fourier
components at every $G$, so all of its gaps open already in first order.

**Two limits, one spectrum.** As the potential deepens, the lowest bands flatten exponentially (tunnelling) and their centres move to
the harmonic levels of single wells. These are the tight-binding bands used in optical-lattice and solid-state models (ADV-01, ADV-02).
The crossover is smooth, but the asymptotic tight-binding formula is accurate to 10 % only for depths $s\gtrsim 25$.

**Numerics mirror physics.** The super-exponential convergence of plane waves for the cosine and the $M^{-3}$ law for Kronig–Penney are
two faces of the same fact: the Fourier spectrum of the potential controls both the gap structure and the basis-set error.

**Crystal momentum.** $\hbar k$ is conserved by the lattice, but it is not the particle's momentum: $\psi_k$ contains all components $k+mG$.
The group velocity $v = \hbar^{-1}dE/dk$ vanishes at the zone boundary, where the standing waves form. This is why an applied
force produces Bloch oscillations instead of unlimited acceleration (a TD extension).
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: tunnelling of rubidium atoms in an optical lattice

**Problem.** Two counter-propagating laser beams with $\lambda=1064$ nm trap $^{87}$Rb atoms in a sinusoidal "crystal of light" with period $\lambda/2$. The lattice depth $V_0=s\,E_R$ is set by the laser power, where $E_R=\hbar^2k_L^2/2m$ is the recoil energy. The hopping energy $J$ between neighbouring
sites controls the superfluid-to-Mott-insulator transition (Greiner et al., 2002). How fast do atoms hop at $s=5,10,20$, and how good is the standard deep-lattice formula
$J\simeq\frac4{\sqrt\pi}E_Rs^{3/4}e^{-2\sqrt s}$ (Zwerger, 2003)?

**Method.** Plane-wave band structure (§5) of $V=\frac{s}{2}E_R(1-\cos2k_Lx)$. For a cosine band the lowest band width is $4J$.
""")

code(r'''
from scipy import constants as C

m_Rb = 86.909180527 * C.atomic_mass
k_L = 2 * np.pi / 1064e-9
E_R = C.hbar**2 * k_L**2 / (2 * m_Rb)
print(f"recoil energy E_R/h = {E_R / C.h / 1e3:.3f} kHz")

def lattice_bands(s_lat, nk=81, M=20):
    """Bands (units E_R) of V = s_lat E_R sin^2(k_L x), q in units of k_L."""
    m = np.arange(-M, M + 1)
    H0 = np.eye(2 * M + 1) * s_lat / 2 - s_lat / 4 * (np.eye(2 * M + 1, k=1) + np.eye(2 * M + 1, k=-1))
    return np.array([np.linalg.eigvalsh(H0 + np.diag((q + 2 * m) ** 2))[:3] for q in np.linspace(-1, 1, nk)])

rw_J = {}
print("  s     J/E_R (bands)   J/E_R (formula)   J/h (Hz)   hopping time h/J (ms)   first gap (E_R)")
for s_lat in (5, 10, 20, 30):
    E = lattice_bands(s_lat)
    J = (E[:, 0].max() - E[:, 0].min()) / 4
    J_f = 4 / np.sqrt(np.pi) * s_lat**0.75 * np.exp(-2 * np.sqrt(s_lat))
    rw_J[s_lat] = (J, J_f)
    print(f"{s_lat:4d}   {J:12.5f}   {J_f:14.5f}   {J * E_R / C.h:9.2f}   {1e3 / (J * E_R / C.h):16.1f}   {E[:, 1].min() - E[:, 0].max():14.2f}")
''')

md(r"""
**Conclusion.** At $s=10$ atoms hop about 39 times per second. At $s=20$ hopping drops to 5 Hz, and the interactions between atoms win: the superfluid becomes a Mott insulator. The deep-lattice formula overestimates $J$ by 30 % at $s=5$ and by 12 % at $s=20$; it converges to the exact band
structure as the lattice deepens. Experimentalists therefore calculate $J$ from the band structure, exactly as we did here. The exponential dependence $e^{-2\sqrt s}$ makes laser intensity a very precise tuning knob for $J$.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is $k$ only defined modulo $G$? Show that $\psi_k$ and $\psi_{k+G}$ satisfy the same Bloch condition.
2. Explain why the lower gap-edge state at $k=\pi/a$ concentrates in the potential minima.
3. Why does the tight-binding bandwidth depend exponentially on $\sqrt{V_0}$? Relate it to the WKB tunnelling exponent (QM-05).

### B. Guided mathematical exercises
4. Derive the Kronig–Penney condition from the transfer matrix of one cell, and show that $\det\mathsf M=1$.
5. Take the limit $U\to\infty$, $d\to0$ with $Ud$ fixed (a Dirac comb) and derive $\cos ka = \cos\alpha a + \frac{mUd}{\hbar^2\alpha}\sin\alpha a$.
6. Derive the $r$-th gap formula of §4.3 from $r$-th order degenerate perturbation theory along the chain of plane waves.

### C. Programming exercises
7. Implement the Dirac-comb limit numerically (plane waves with constant $V_{mG}$, and FD) and compare with the formula of Exercise 5. How do the plane waves converge now?
8. Compute the density of states $g(E)$ for the cosine lattice from a fine $k$-grid and identify the van Hove singularities at the band edges.

### D. Numerical investigation
9. Place the KP barrier edges *off* the grid cell boundaries and compare naive sampling with cell averaging (cf. QM-02). What happens to the convergence order?
10. Compute the effective mass $m^*/m = \hbar^2/(m\,\partial_k^2E)$ at the bottom of band 1 and at the top and bottom of the first gap, as a function of $V_0$. Compare with the two-band result $m/m^* = 1\pm 4E_r/\Delta_1$.

### E. Independent problem
11. **Superlattice with two wells per cell.** Use a cell with two different wells ($V$ piecewise constant with three levels). Show that the bands come in pairs, and relate the gap at $k=0$ to the double-well splitting of QM-05.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the band structures of §7.1 and the gap plot of §7.2 with the Bloch-FD method only, using Richardson
extrapolation. Verify agreement with `mathieu_a`/`mathieu_b` to $10^{-6}$ for the first six band edges.

### Level 2 — Independent investigation: effective masses
Compute the effective mass at all band edges of the first three bands of the cosine lattice for $0.1\le V_0/E_r\le20$.
Derive the two-band ($k\cdot p$) formula near a weak gap and the tight-binding result $m^*= \hbar^2/(2Ja^2)$ near a narrow band.
Determine where each approximation is accurate to 5 %.

### Level 3 — Research question: nearly free versus tight binding
*Hypothesis:* "For the cosine lattice there is a lattice depth $s^*$ below which the lowest band is better described by the
nearly-free-electron (two-band) model and above which the nearest-neighbour tight-binding form $E = \bar E-2J\cos ka$ is
better. At $s^*$ both describe the band dispersion to within 10 %."

Define an objective measure of the quality of each description (for instance, the maximum deviation of the dispersion
normalized by the bandwidth). Determine $s^*$, test the hypothesis, and quantify the importance of next-nearest-neighbour
hopping $J_2$ (from the Fourier series of $E_1(k)$). Relate your findings to the parameters used in optical-lattice experiments
(Bloch, Dalibard and Zwerger, 2008).
""")

md(r"""
## 11. References

### Foundational
1. R. de L. Kronig and W. G. Penney, "Quantum mechanics of electrons in crystal lattices", *Proc. R. Soc. Lond. A* **130**, 499 (1931).
2. N. W. Ashcroft and N. D. Mermin, *Solid State Physics*, Saunders (1976), ch. 8–9 (Bloch theorem; electrons in a weak periodic potential).
3. C. Kittel, *Introduction to Solid State Physics*, 8th ed., Wiley (2005), ch. 7 (energy bands, central equation).
4. F. W. J. Olver et al. (eds.), *NIST Digital Library of Mathematical Functions*, https://dlmf.nist.gov, ch. 28 (Mathieu functions and characteristic values).

### Further reading (optional)
5. W. Zwerger, "Mott–Hubbard transition of cold atoms in optical lattices", *J. Opt. B: Quantum Semiclass. Opt.* **5**, S9 (2003) — asymptotic tunnelling amplitude.
6. I. Bloch, J. Dalibard and W. Zwerger, "Many-body physics with ultracold gases", *Rev. Mod. Phys.* **80**, 885 (2008).
7. J. M. Thijssen, *Computational Physics*, 2nd ed., Cambridge University Press (2007), ch. 6 (band structure methods).
""")

self_test_cell(B, r'''
checks["real problem: Rb optical lattice (E_R/h = 2.03 kHz, deep-lattice formula converges)"] = abs(E_R / C.h - 2027.8) < 2 and all(rw_J[s][1] / rw_J[s][0] > 1 for s in rw_J) and rw_J[30][1] / rw_J[30][0] < rw_J[5][1] / rw_J[5][0] < 1.4 and abs(rw_J[10][0] - 0.0192) < 2e-4  # added: real-world
checks["plane waves = Mathieu characteristic values"] = pw_vs_mathieu < 1e-9
checks["plane waves: super-exponential convergence (cosine)"] = pw_conv_cos[3] < 1e-10 and gain[1] > gain[0]
checks["plane waves: M^-3 convergence (Kronig-Penney)"] = bool(np.allclose(p_pw_kp[1:], 3.0, atol=0.1))
checks["Bloch FD Hermitian"] = herm == 0
checks["Bloch FD order 2 (cosine and KP)"] = bool(np.allclose(p_fd_cos, 2, atol=0.02) and np.allclose(p_fd_kp, 2, atol=0.02))
checks["Bloch FD (Richardson) = references"] = rich_cos < 1e-6 and rich_kp < 1e-4
checks["E(k) = E(-k) = E(k+G)"] = sym_err < 1e-9
checks["free-particle limit"] = free_err < 1e-12
checks["gap formulas Delta_r ~ V0^r"] = gap_formula_err < 1e-3 and bool(np.allclose(slopes, [1, 2, 3], atol=0.01))
checks["gap-edge standing waves"] = w_min[0] > 0.5 > w_min[1]
checks["tight-binding limit approached"] = bool(np.all(np.diff(ratio_tb) > 0) and ratio_tb[-1] > 0.9)
''')

OUTPUT = B.save("notebooks/01_foundations/QM-08_periodic_potential.ipynb")
