"""Builder for QM-07: Linear Potential (quantum bouncer)."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("QM-07", "Linear Potential: the Quantum Bouncer", module=1, week=3)
md, code = B.md, B.code

header(B, [
    ("Physical problem", r"A particle in a uniform force field above a hard floor: $V(x)=Fx$ for $x>0$, $V=\infty$ for $x\le0$"),
    ("Analytical methods", "Airy-function solution; normalization and moment identities (hypervirial theorem); WKB quantization and the asymptotics of Airy zeros"),
    ("Numerical methods", "Finite differences with an analytic error formula · matrix Numerov · inward Numerov shooting · exact finite-box reference with Ai and Bi · eigenstate expansion for dynamics"),
    ("Prerequisites", "QM-01 (FD, Richardson), QM-02 (Numerov, shooting, domain truncation), QM-06 (verification strategies)"),
    ("Packages", "`numpy`, `scipy` (incl. `scipy.special.airy`, `ai_zeros`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, runs in well under a minute"),
], ["Finite differences (with error prediction)", "Matrix Numerov", "Inward Numerov shooting",
    "Exact finite-domain reference", "WKB quantization"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Solve** the TISE for a linear potential with a hard wall in terms of Airy functions, and obtain $E_n = -a_n\,(\hbar^2F^2/2m)^{1/3}$ from the zeros $a_n$ of $\mathrm{Ai}$.
2. **Use** `scipy.special.airy` and `scipy.special.ai_zeros` as high-precision references, and check special-function identities (normalization, moments) numerically.
3. **Predict** the leading discretization error of the finite-difference method analytically, and confirm it numerically, including its coefficient.
4. **Separate** discretization error from domain-truncation error by comparing with the exact solution in a *finite* box.
5. **Derive** the WKB quantization rule for one hard and one soft turning point and quantify its accuracy as a function of $n$.
6. **Connect** the stationary spectrum to dynamics: classical bouncing, wave-packet collapse and quantum revivals.
""")

md(r"""
## 2. Physical background

A uniform force $F$ combined with an impenetrable floor is the quantum version of a ball bouncing on the ground,
the **quantum bouncer**. The same Hamiltonian describes several real systems:

* **Ultracold neutrons above a mirror.** Gravity provides $F=m_ng$, and a neutron mirror provides the floor. The quantized
  vertical states have energies of order $10^{-12}$ eV and heights of tens of micrometres; they have been observed
  experimentally (Nesvizhevsky et al., 2002).
* **Electrons in a triangular quantum well.** At a semiconductor heterojunction or in a MOSFET inversion layer, a nearly
  uniform electric field pushes electrons against a barrier and creates two-dimensional subbands (Ando, Fowler and Stern, 1982).
* **Atoms bouncing on evanescent-wave or magnetic mirrors**, where collapse and revival of wave packets can be observed.

Mathematically, the linear potential is the *local model of every smooth turning point*. Its solutions, the Airy
functions, are therefore the building blocks of the WKB connection formulas (AP-03). This makes the bouncer the ideal
system on which to test WKB.

**Questions investigated**

1. How are the levels spaced, and how high does the particle "fly" in each state?
2. How accurate are grid methods, and can their error be predicted in advance?
3. How fast does the WKB approximation become accurate as $n$ grows?
4. What does a wave packet dropped onto the floor do over long times?
""")

md(r"""
## 3. Mathematical formulation

$$
-\frac{\hbar^2}{2m}\psi''(x) + Fx\,\psi(x) = E\,\psi(x),\qquad x>0,\qquad \psi(0)=0,\qquad \psi(x)\to0\ (x\to\infty).
$$

### 3.1 Natural scales

The only length and energy that can be built from $\hbar$, $m$, $F$ are

$$
\ell = \Big(\frac{\hbar^2}{2mF}\Big)^{1/3},\qquad \mathcal E = F\ell = \Big(\frac{\hbar^2F^2}{2m}\Big)^{1/3}.
$$

With $z = x/\ell$ and $\varepsilon = E/\mathcal E$ the equation becomes parameter-free:

$$
-\psi''(z) + z\,\psi(z) = \varepsilon\,\psi(z).
$$

Every bouncer therefore has the *same* dimensionless spectrum $\varepsilon_n$. Neutrons and electrons differ only in $\ell$ and $\mathcal E$.

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$, $m$ | Planck constant, mass | 1 |
| $F$ | force (slope of $V$) | `F = 1` |
| $\ell$, $\mathcal E$ | natural length and energy | $2^{-1/3}\approx0.794$ for both |
| $L$ | position of the far wall of the computational domain | chosen from the turning point |
| $n$ | quantum number | $n = 1, 2, \dots$ (as for the Airy zeros $a_n$) |
""")

code(STANDARD_IMPORTS + r'''
from scipy.special import airy, ai_zeros
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.integrate import quad

HBAR = MASS = 1.0
F = 1.0
ELL = (HBAR**2 / (2 * MASS * F))**(1 / 3)      # natural length
ESC = F * ELL                                   # natural energy


def potential(x, F=F):
    return F * x


K = 10                                          # number of states studied in detail
a_n, ap_n, _, aip_n = ai_zeros(K)               # zeros a_n of Ai and Ai'(a_n)
E_exact = -a_n * ESC
print(f"numpy {np.__version__} | scipy {scipy.__version__}")
print(f"natural length ell = {ELL:.6f}, natural energy = {ESC:.6f}")
print("exact E_n (n = 1..10):", np.round(E_exact, 8))
''')

md(r"""
### 3.2 SI example: an electron in a triangular quantum well

For an electron with the GaAs effective mass $m^*=0.067\,m_e$ in a field of $5\ \mathrm{MV/m}$ ($F=eE_\text{field}$),
the scales are:
""")

code(r'''
m_eff = 0.067 * constants.m_e
F_si = constants.e * 5e6                                      # N
ell_si = (constants.hbar**2 / (2 * m_eff * F_si))**(1 / 3)
E_si = F_si * ell_si
print(f"ell = {ell_si * 1e9:.2f} nm,   energy scale = {E_si / constants.e * 1e3:.2f} meV")
print("lowest subbands [meV]:", np.round(-a_n[:4] * E_si / constants.e * 1e3, 2))
print("classical heights z_n = E_n/F [nm]:", np.round(-a_n[:4] * ell_si * 1e9, 1))
''')

md(r"""
These are the familiar scales of 2D electron gases: subband spacings of tens of meV and well widths of tens of nm.
The neutron case is left for the Level-2 challenge.

## 4. Analytical derivation

### 4.1 Airy-function solution

The equation $-\psi''+(z-\varepsilon)\psi=0$ is the Airy equation $w''(s) = s\,w(s)$ in the shifted variable $s = z-\varepsilon$.
Its two solutions are $\mathrm{Ai}(s)$, which decays as $s\to\infty$, and $\mathrm{Bi}(s)$, which grows. Normalizability selects

$$
\psi(z) = C\,\mathrm{Ai}(z-\varepsilon),
$$

and the floor condition $\psi(0)=\mathrm{Ai}(-\varepsilon)=0$ quantizes the energy:

$$
\boxed{\;\varepsilon_n = -a_n,\qquad E_n = -a_n\Big(\frac{\hbar^2F^2}{2m}\Big)^{1/3},\qquad n=1,2,\dots\;}
$$

where $a_1=-2.33811$, $a_2=-4.08795$, ... are the (negative) zeros of $\mathrm{Ai}$. The eigenfunction is the
*same* function for every $n$, shifted so that its $n$-th zero sits on the floor. Hence $\psi_n$ has $n-1$ nodes in $x>0$.

### 4.2 Normalization and moments

Differentiating and using $\mathrm{Ai}''(s) = s\,\mathrm{Ai}(s)$ shows

$$
\frac{d}{ds}\Big[\mathrm{Ai}'(s)^2 - s\,\mathrm{Ai}(s)^2\Big] = -\mathrm{Ai}(s)^2
\quad\Longrightarrow\quad \int_{a_n}^\infty\mathrm{Ai}(s)^2\,ds = \mathrm{Ai}'(a_n)^2,
$$

so the normalized eigenfunctions are $\psi_n(x) = \mathrm{Ai}(x/\ell + a_n)\big/\big(\sqrt{\ell}\,|\mathrm{Ai}'(a_n)|\big)$.

The **hypervirial theorem**, $\langle[\hat H, x^k\hat p]\rangle=0$, gives for $V=Fx$ (boundary terms vanish for $k\ge1$ because $\psi(0)=0$; Exercise 5)

$$
2kE\langle x^{k-1}\rangle = (2k+1)F\langle x^k\rangle - \frac{\hbar^2}{4m}k(k-1)(k-2)\langle x^{k-3}\rangle ,
$$

so $\langle x\rangle = \dfrac{2E}{3F}$ (the virial theorem $\langle V\rangle = \tfrac23E$, $\langle T\rangle=\tfrac13E$) and $\langle x^2\rangle = \dfrac{8E^2}{15F^2}$.
For $k=0$ a boundary term survives and gives the **wall-force identity**

$$
\frac{\hbar^2}{2m}\,|\psi_n'(0)|^2 = F\qquad\text{for every } n,
$$

stating that the average force on the floor equals the applied force. Equivalently, $|\psi_n'(0)|^2 = 1/\ell^3$.
""")

code(r'''
s, eps = smp.symbols("s varepsilon", real=True)
Ai = smp.airyai(s)
# Ai(z - eps) solves -psi'' + (z - eps) psi = 0 (in the shifted variable s = z - eps)
print("Airy equation residual :", smp.simplify(-smp.diff(Ai, s, 2) + s * Ai))
print("d/ds[Ai'^2 - s Ai^2] + Ai^2 =", smp.simplify(smp.diff(smp.diff(Ai, s)**2 - s * Ai**2, s) + Ai**2))

# Numerical check of normalization and moments with quad
rows = []
for n in [0, 4, 9]:
    w = lambda z, n=n: airy(z + a_n[n])[0]**2
    norm = quad(w, 0, np.inf, limit=400)[0]
    m1 = quad(lambda z: z * w(z), 0, np.inf, limit=400)[0] / norm
    m2 = quad(lambda z: z**2 * w(z), 0, np.inf, limit=400)[0] / norm
    rows.append((n + 1, norm / aip_n[n]**2 - 1, m1 / (-2 * a_n[n] / 3) - 1, m2 / (8 * a_n[n]**2 / 15) - 1))
print(f"{'n':>3} {'norm/Ai(a_n)^2-1':>18} {'<z>/(2e/3)-1':>14} {'<z^2>/(8e^2/15)-1':>19}")
for r in rows:
    print(f"{r[0]:>3} {r[1]:>18.1e} {r[2]:>14.1e} {r[3]:>19.1e}")
moment_err = np.max(np.abs(np.array(rows)[:, 1:]))
assert moment_err < 1e-9
''')

md(r"""
### 4.3 WKB quantization

With $p(x) = \sqrt{2m(E-Fx)}$ and a classical turning point $x_t = E/F$, the WKB rule for **one hard wall** (phase loss $\pi$)
and **one soft turning point** (phase loss $\pi/2$) is

$$
\frac1\hbar\int_0^{x_t}p(x)\,dx = \Big(n-\tfrac14\Big)\pi,\qquad n = 1,2,\dots
$$

The integral is $\frac{2}{3}\sqrt{2m}\,E^{3/2}/F$, so

$$
E_n^\text{WKB} = \mathcal E\,\Big[\tfrac{3\pi}{2}\Big(n-\tfrac14\Big)\Big]^{2/3} = \mathcal E\,t_n^{2/3},\qquad t_n = \tfrac{3\pi}{8}(4n-1).
$$

This is exactly the leading term of the known asymptotic expansion of the Airy zeros (DLMF §9.9),

$$
-a_n = t_n^{2/3}\Big(1 + \frac{5}{48}t_n^{-2} - \frac{5}{36}t_n^{-4} + \dots\Big),
$$

so the **relative WKB error falls like $\frac{5}{48}t_n^{-2}\propto n^{-2}$**. Even for $n=1$ it is below 1 %. §6 and §7.2 test this.

### 4.4 Classical limit and revivals

Differentiating $E_n^\text{WKB}$ gives the level spacing $dE/dn = 2\pi\hbar/T_\text{cl}$, where
$T_\text{cl} = 2\sqrt{2mx_t/F}$ is the period of a classical bounce from height $x_t$. Because $E_n$ is not linear in $n$,
a wave packet built from levels near $\bar n$ dephases (**collapse**). The quadratic term then rephases it near the
**revival time**

$$
T_\text{rev} = \frac{4\pi\hbar}{|d^2E/dn^2|}.
$$
""")

md(r"""
## 5. Numerical methods

All grids cover $[0, L]$ with Dirichlet conditions at both ends, $x_j = jh$, $h = L/(N+1)$. The far wall at $x=L$
is an artefact. It is harmless as long as $L$ lies well beyond the turning point $x_t=E/F$ of every state of
interest (§5.4 quantifies this). With $L=20$ the ten lowest states ($x_t\le10.2$) are unaffected to machine precision.

### 5.1 Finite differences, with a predicted error

**Discretization.** The second difference has the expansion $\delta^2\psi = \psi'' + \frac{h^2}{12}\psi'''' + O(h^4)$, so the FD
Hamiltonian is $\hat H_h = \hat H - \frac{\hbar^2h^2}{24m}\frac{d^4}{dx^4} + O(h^4)$.

**Error prediction.** First-order perturbation theory in the extra term gives
$\delta E = -\frac{\hbar^2h^2}{24m}\langle\psi|\psi''''\rangle$. With $\psi(0)=\psi''(0)=0$ there are no boundary terms, so
$\langle\psi|\psi''''\rangle = \int|\psi''|^2dx = \frac{4m^2}{\hbar^4}\langle(V-E)^2\rangle$. The moments of §4.2 give
$\langle(Fx-E)^2\rangle = \big(\frac{8}{15} - \frac43 + 1\big)E^2 = \frac{E^2}{5}$, hence

$$
\boxed{\;E_n^{(h)} - E_n = -\frac{m\,h^2}{30\,\hbar^2}\,E_n^2 + O(h^4).\;}
$$

FD energies lie **below** the exact ones, and the error grows like $E_n^2\propto n^{4/3}$.

**Algorithm.** The matrix is symmetric tridiagonal, so `scipy.linalg.eigh_tridiagonal` with `select='i'` returns the lowest $K$
eigenvalues in $O(NK)$ operations.
""")

code(r'''
L_dom = 20.0


def grid(N, L=L_dom):
    h = L / (N + 1)
    return h * np.arange(1, N + 1), h


def fd_levels(N, k=K, L=L_dom, F=F, vectors=False):
    x, h = grid(N, L)
    t = HBAR**2 / (2 * MASS * h**2)
    out = eigh_tridiagonal(2 * t + potential(x, F), -t * np.ones(N - 1), select="i",
                           select_range=(0, k - 1), eigvals_only=not vectors)
    return out


N_list = 2**np.arange(8, 14) - 1
fd_E = np.array([fd_levels(N) for N in N_list])
h_list = L_dom / (N_list + 1)
err_fd = fd_E - E_exact
p_fd = np.log2(np.max(np.abs(err_fd[:-1]), axis=1) / np.max(np.abs(err_fd[1:]), axis=1))
coef = err_fd / h_list[:, None]**2 / (-MASS * E_exact**2 / (30 * HBAR**2))   # should -> 1
print(f"{'N':>6} {'max|E_FD - E|':>14} {'measured/predicted error, n = 1, 5, 10':>40}")
for N, e, c in zip(N_list, np.max(np.abs(err_fd), axis=1), coef):
    print(f"{N:>6} {e:>14.3e}   {c[0]:>10.6f} {c[4]:>10.6f} {c[9]:>10.6f}")
print("observed orders:", np.round(p_fd, 3))
assert np.all(err_fd < 0)                                   # FD lies below
assert np.allclose(p_fd, 2.0, atol=0.02)
assert np.max(np.abs(coef[-2] - 1)) < 1e-3                  # prediction holds including the coefficient
''')

md(r"""
The measured error matches the prediction $-mh^2E_n^2/30\hbar^2$ to better than $10^{-3}$, *including the coefficient*. The
remaining deviation is the $O(h^4)$ term, which is larger for higher states. A predicted error can be subtracted. Doing so is
equivalent to Richardson extrapolation, but needs only one grid.

**Wall-force identity, numerically.** The eigenvectors give $\psi'(0)$ through the one-sided second-order formula
$\psi'(0)\approx(4\psi_1-\psi_2)/(2h)$ (using $\psi_0=0$).
""")

code(r'''
N_w = 8191
Ew, Vw = fd_levels(N_w, k=5, vectors=True)
x_w, h_w = grid(N_w)
Vw = Vw / np.sqrt(h_w * np.sum(Vw**2, axis=0))             # grid normalization
dpsi0 = (4 * Vw[0] - Vw[1]) / (2 * h_w)
wall_force = HBAR**2 / (2 * MASS) * dpsi0**2
print("hbar^2/2m |psi'(0)|^2 for n = 1..5:", np.round(wall_force, 6), f"   (F = {F})")
wall_err = np.max(np.abs(wall_force / F - 1))
assert wall_err < 1e-3
''')

md(r"""
### 5.2 Matrix Numerov

As in QM-02, $\big[-\frac{\hbar^2}{2m}\mathsf A + \mathsf B\mathsf V\big]\boldsymbol\psi = E\,\mathsf B\boldsymbol\psi$, with $\mathsf A = h^{-2}\mathrm{tridiag}(1,-2,1)$ and
$\mathsf B=\frac1{12}\mathrm{tridiag}(1,10,1)$. The Numerov recursion is exact for the linear potential up to the $O(h^6)$ local error,
which gives a global $O(h^4)$ eigenvalue error. We use the sparse shift-invert solver `eigs` with the shift $\sigma=0$ below the spectrum.
""")

code(r'''
def numerov_levels(N, k=K, L=L_dom, F=F):
    x, h = grid(N, L)
    e = np.ones(N)
    A = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1]) / h**2
    Bm = sp.diags([e[:-1], 10 * e, e[:-1]], [-1, 0, 1]) / 12.0
    H = (-HBAR**2 / (2 * MASS) * A + Bm @ sp.diags(potential(x, F))).tocsc()
    E = spla.eigs(H, k=k, M=Bm.tocsc(), sigma=0.0, which="LM", return_eigenvectors=False)
    return np.sort(E.real)


nu_E = np.array([numerov_levels(N) for N in N_list[:5]])
err_nu = np.max(np.abs(nu_E - E_exact), axis=1)
p_nu = np.log2(err_nu[:-1] / err_nu[1:])
E_nu_rich = nu_E[-1] + (nu_E[-1] - nu_E[-2]) / 15
rich_err = np.max(np.abs(E_nu_rich - E_exact))
for N, e in zip(N_list[:5], err_nu):
    print(f"N = {N:>5}: max |E_Numerov - E_exact| = {e:.3e}")
print("observed orders:", np.round(p_nu, 3))
print(f"Richardson (N = {N_list[3]}, {N_list[4]}): max error vs ai_zeros = {rich_err:.1e}")
assert np.allclose(p_nu, 4.0, atol=0.1) and rich_err < 1e-8
''')

md(r"""
### 5.3 Inward Numerov shooting

**Idea.** Start at the far wall with $\psi(L)=0$ and a tiny $\psi(L-h)$, and integrate *inward* with the Numerov recursion. In the
forbidden region this direction follows the growing (that is, physically decaying) solution and is stable. The
eigenvalue condition is that the solution reaches the floor with $\psi(0;E)=0$.

**Algorithm.** (1) Scan $\psi(0;E)/\max|\psi|$ on a coarse energy grid. (2) Refine each sign change with Brent's method.
(3) Rescale during the sweep to avoid overflow. Because the recursion and both boundary conditions are identical to
those of matrix Numerov on the same grid, the two methods must agree to machine precision. The difference from the
exact Airy energies is then purely the $O(h^4)$ discretization error.

**Advantages and limitations.** $O(N)$ memory and no matrix. Each state costs one root search, so many states are
slower than one sparse eigen-solve. The coarse scan must resolve the level spacing, which shrinks like $n^{-1/3}$.
""")

code(r'''
def numerov_sweep(f, h, y0, y1):
    """Numerov recursion for y'' = f y, starting from y[0], y[1]; rescales to avoid overflow."""
    y = np.empty(len(f))
    y[0], y[1] = y0, y1
    c = h**2 / 12.0
    for i in range(1, len(f) - 1):
        y[i + 1] = (2 * (1 + 5 * c * f[i]) * y[i] - (1 - c * f[i - 1]) * y[i - 1]) / (1 - c * f[i + 1])
        if abs(y[i + 1]) > 1e150:
            y[: i + 2] *= 1e-150
    return y


def psi_at_floor(E, N, L=L_dom, F=F):
    x_full = np.linspace(0.0, L, N + 2)
    h = x_full[1] - x_full[0]
    f = 2 * MASS / HBAR**2 * (potential(x_full, F) - E)
    y = numerov_sweep(f[::-1], h, 0.0, 1e-12)[::-1]
    return y[0] / np.max(np.abs(y)), x_full, y


def shooting_levels(N, E_max, L=L_dom, n_scan=200):
    g = lambda E: psi_at_floor(E, N, L)[0]
    Eg = np.linspace(0.3 * ESC, E_max, n_scan)
    v = np.array([g(E) for E in Eg])
    idx = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    return np.array([brentq(g, Eg[i], Eg[i + 1], xtol=1e-14, rtol=1e-15) for i in idx])


N_s = 1023
E_shoot = shooting_levels(N_s, E_exact[-1] + 0.4)
E_mat = numerov_levels(N_s)
shoot_vs_matrix = np.max(np.abs(E_shoot - E_mat))
print(f"{'n':>3} {'shooting':>18} {'matrix Numerov':>18} {'difference':>11} {'error vs Airy':>14}")
for n in range(K):
    print(f"{n + 1:>3} {E_shoot[n]:>18.12f} {E_mat[n]:>18.12f} {abs(E_shoot[n] - E_mat[n]):>11.1e} {E_shoot[n] - E_exact[n]:>14.2e}")
assert len(E_shoot) == K and shoot_vs_matrix < 1e-10
''')

md(r"""
### 5.4 Domain truncation, separated exactly

On the finite interval $[0,L]$ the exact solution is still known. It is the combination of $\mathrm{Ai}$ and $\mathrm{Bi}$ that vanishes at
$x = L$, and the energies solve

$$
\mathrm{Ai}(-\varepsilon)\,\mathrm{Bi}(\Lambda-\varepsilon) - \mathrm{Bi}(-\varepsilon)\,\mathrm{Ai}(\Lambda-\varepsilon) = 0,\qquad \Lambda = L/\ell .
$$

This gives the truncation error $\delta_n(L) = E_n(L) - E_n(\infty) > 0$ *without any discretization*. Beyond the turning
point $\mathrm{Ai}(\zeta)\sim e^{-\frac23\zeta^{3/2}}$, and the energy shift is quadratic in the wavefunction at the wall, so we expect

$$
\delta_n(L) \approx C_n\,e^{-\frac43\zeta^{3/2}},\qquad \zeta = (L - x_{t,n})/\ell ,
$$

with a slowly varying prefactor $C_n$. Compare this with the $e^{-2\kappa X}$ law of QM-02: in a linear potential the decay
constant itself grows with distance, so the domain needed beyond the turning point grows only like $\ell\,(\ln 1/\text{tol})^{2/3}$.
""")

code(r'''
def box_level(n, L, F=F):
    """Exact n-th level (n = 1, 2, ...) in [0, L] from the Ai/Bi determinant."""
    ell = (HBAR**2 / (2 * MASS * F))**(1 / 3)
    Lam = L / ell
    eps_inf = -ai_zeros(n)[0][-1]

    def det(e):
        A0, _, B0, _ = airy(-e)
        A1, _, B1, _ = airy(Lam - e)
        return A0 * B1 - B0 * A1

    lo, hi = eps_inf - 1e-12, eps_inf + 0.5
    while det(lo) * det(hi) > 0:
        hi = eps_inf + (hi - eps_inf) / 2
    return brentq(det, lo, hi, xtol=1e-15) * F * ell


L_scan = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
delta = np.array([box_level(1, L) - E_exact[0] for L in L_scan])
zeta = (L_scan - E_exact[0] / F) / ELL
logC = np.log(delta) + 4 / 3 * zeta**1.5
print(f"{'L':>5} {'zeta':>7} {'delta_1(L)':>12} {'ln delta + (4/3) zeta^1.5':>27}")
for L, z, d, c in zip(L_scan, zeta, delta, logC):
    print(f"{L:>5.1f} {z:>7.3f} {d:>12.3e} {c:>27.4f}")
print(f"at L = {L_dom}: n = 10 has zeta = {(L_dom - E_exact[-1] / F) / ELL:.1f}, "
      f"so its truncation shift is of order e^-{4 / 3 * ((L_dom - E_exact[-1] / F) / ELL)**1.5:.0f}")

# With the truncation known exactly, the Numerov order is clean even for a small box
L_small = 5.0
E_box = box_level(1, L_small)
e_small = [abs(numerov_levels(N, k=1, L=L_small)[0] - E_box) for N in [63, 127, 255]]
p_small = np.log2(np.array(e_small[:-1]) / np.array(e_small[1:]))
print(f"L = {L_small}: Numerov vs exact finite-box level, orders {np.round(p_small, 3)} "
      f"(the infinite-domain error would be dominated by delta = {box_level(1, L_small) - E_exact[0]:.1e})")
assert np.all(delta > 0) and np.ptp(logC[2:]) < 0.05 and np.allclose(p_small, 4, atol=0.05)
''')

md(r"""
The combination $\ln\delta + \frac43\zeta^{3/2}$ is almost constant over 30 orders of magnitude of $\delta$, which
confirms the $e^{-\frac43\zeta^{3/2}}$ law. Comparing with the exact *finite-box* solution isolates the discretization error.
This trick is useful whenever the truncated problem is itself solvable.

### 5.5 WKB energies
""")

code(r'''
def wkb_levels(nmax):
    n = np.arange(1, nmax + 1)
    t = 3 * np.pi / 8 * (4 * n - 1)
    return ESC * t**(2 / 3), t


K_big = 40
a_big = ai_zeros(K_big)[0]
E_big = -a_big * ESC
E_wkb, t_n = wkb_levels(K_big)
rel_wkb = E_big / E_wkb - 1
c2 = rel_wkb * t_n**2                                   # -> 5/48
c4 = (rel_wkb - 5 / (48 * t_n**2)) * t_n**4             # -> -5/36
print(f"{'n':>3} {'E exact':>12} {'E WKB':>12} {'rel. error':>11} {'err*t^2':>9} {'(err-5/48t^2)*t^4':>18}")
for n in [1, 2, 3, 5, 10, 20, 40]:
    i = n - 1
    print(f"{n:>3} {E_big[i]:>12.6f} {E_wkb[i]:>12.6f} {rel_wkb[i]:>11.2e} {c2[i]:>9.5f} {c4[i]:>18.5f}")
print(f"5/48 = {5 / 48:.5f},  -5/36 = {-5 / 36:.5f}")
assert rel_wkb[0] < 0.01 and np.all(rel_wkb[7:] < 1e-4) and rel_wkb[6] > 1e-4
assert np.all(rel_wkb > 0) and abs(c2[-1] / (5 / 48) - 1) < 1e-3 and abs(c4[-1] / (-5 / 36) - 1) < 1e-2
''')

md(r"""
WKB underestimates every level (the relative error is positive). The error times $t_n^2$ converges to $5/48$, and the next
coefficient to $-5/36$, as the asymptotic expansion predicts. **WKB is already better than 1 % for $n=1$ and better than
$10^{-4}$ for $n\ge 8$.** No grid and no matrix are needed.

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


def fd_richardson():
    return (4 * fd_levels(4095) - fd_levels(2047)) / 3


def fd_corrected():                                           # subtract the predicted h^2 error
    E = fd_levels(2047)
    h = L_dom / 2048
    return E + MASS * h**2 * E**2 / (30 * HBAR**2)


methods = [("FD, N = 1023", lambda: fd_levels(1023)),
           ("FD, N = 8191", lambda: fd_levels(8191)),
           ("FD + predicted-error correction, N = 2047", fd_corrected),
           ("FD + Richardson (2047, 4095)", fd_richardson),
           ("matrix Numerov, N = 1023", lambda: numerov_levels(1023)),
           ("matrix Numerov, N = 4095", lambda: numerov_levels(4095)),
           ("inward shooting, N = 1023", lambda: shooting_levels(1023, E_exact[-1] + 0.4)),
           ("WKB (no grid)", lambda: wkb_levels(K)[0])]
rows = []
for name, fn in methods:
    t, E = timed(fn, repeats=1 if "shooting" in name else 3)
    rows.append((name, np.max(np.abs(E - E_exact)), np.abs(E - E_exact)[0], t))
print(f"{'method':<42} {'max error n<=10':>16} {'error n=1':>10} {'time [s]':>9}")
for r in rows:
    print(f"{r[0]:<42} {r[1]:>16.2e} {r[2]:>10.2e} {r[3]:>9.4f}")
table = {r[0]: r[1] for r in rows}
assert table["matrix Numerov, N = 1023"] < table["FD, N = 8191"]
assert table["FD + predicted-error correction, N = 2047"] < 1e-2 * table["FD, N = 8191"]
''')

md(r"""
| Criterion | FD | Matrix Numerov | Inward shooting | WKB |
|---|---|---|---|---|
| Order / accuracy | $h^2$, coefficient known ($-mh^2E^2/30\hbar^2$) | $h^4$ | $h^4$ (same discrete problem as matrix Numerov) | relative error $\approx\frac{5}{48}t_n^{-2}\propto n^{-2}$ |
| Best for | robustness, eigenvectors | many accurate levels | single (high) levels, $O(N)$ memory | high $n$, insight, initial guesses |
| Cost | $O(NK)$ tridiagonal | sparse shift-invert | one root search per level | analytic |
| Limitation | slow convergence for high $n$ ($\propto n^{4/3}$) | non-symmetric generalized problem | needs a scan that resolves the spacing | poor for low $n$ (still < 1 %) |

**Lessons.** (1) An analytic error model can make a low-order method competitive: the corrected FD result beats FD with
four times as many points by orders of magnitude. (2) Numerov with $N=1023$ is more accurate than FD with $N=8191$.
(3) For highly excited states the asymptotic (WKB) formula eventually beats every grid of fixed size (§7.2).

## 7. Visualization

### 7.1 Eigenfunctions: Numerov versus Airy
""")

code(r'''
x_plot = np.linspace(0, 16, 1200)
fig, ax = plt.subplots(figsize=(8.5, 5.2))
ax.plot(x_plot, potential(x_plot), "k", lw=2)
ax.axvline(0, color="k", lw=4)
max_dev = 0.0
for n in [0, 1, 2, 3, 9]:
    _, xf, yf = psi_at_floor(E_shoot[n], 2047)
    yf = yf / np.sqrt(np.trapezoid(yf**2, xf))
    exact = airy(xf / ELL + a_n[n])[0] / (np.sqrt(ELL) * abs(aip_n[n]))
    yf *= np.sign(yf[1]) * np.sign(exact[1])
    max_dev = max(max_dev, np.max(np.abs(yf - exact)))
    sc = 1.2
    ax.axhline(E_exact[n], color="gray", lw=0.5, ls="--")
    ax.plot(xf, E_exact[n] + sc * yf, lw=2, color=f"C{n % 10}", label=f"$n={n + 1}$ (Numerov)")
    ax.plot(xf[::40], E_exact[n] + sc * exact[::40], "o", ms=3, color="k")
    ax.plot(E_exact[n] / F, E_exact[n], "|", color="k", ms=12)
ax.plot([], [], "ko", ms=3, label="Airy (exact)")
ax.set_xlim(-0.3, 16)
ax.set_ylim(0, 12)
ax.set_xlabel("$x$ (units with $\\hbar = m = F = 1$)")
ax.set_ylabel("energy")
ax.set_title("Quantum bouncer: eigenfunctions offset by $E_n$; ticks mark classical turning points")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.show()
print(f"max |psi_Numerov - psi_Airy| over the plotted states: {max_dev:.1e}")
assert max_dev < 1e-5
''')

md(r"""
The particle penetrates a little beyond the classical turning point (vertical ticks). The probability is largest just
below it, where a classical ball is slowest. Each eigenfunction is the same Airy function, shifted.

### 7.2 Relative error versus $n$
""")

code(r'''
L_big = 1.15 * E_big[-1] / F + 10 * ELL                    # covers the turning point of n = 40 with margin
if True:
    E_fd_n = fd_levels(N, k=K_big, L=L_big)
    E_nu_n = numerov_levels(N, k=K_big, L=L_big)
n_axis = np.arange(1, K_big + 1)
rel_fd = np.abs(E_fd_n / E_big - 1)
rel_nu = np.abs(E_nu_n / E_big - 1)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.loglog(n_axis, rel_fd, "o-", ms=3, label=f"FD, N = 2047 (L = {L_big:.0f})")
ax.loglog(n_axis, rel_nu, "s-", ms=3, label="matrix Numerov, N = 2047")
ax.loglog(n_axis, rel_wkb, "^-", ms=3, label="WKB")
ax.loglog(n_axis, 5 / 48 / t_n**2, "k:", label=r"$\frac{5}{48}t_n^{-2}$")
ax.set_xlabel("$n$")
ax.set_ylabel("relative error")
ax.set_title("Accuracy versus quantum number")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
cross_fd = n_axis[np.argmax(rel_wkb < rel_fd)]
slope_wkb = np.polyfit(np.log(n_axis[9:]), np.log(rel_wkb[9:]), 1)[0]
slope_fd = np.polyfit(np.log(n_axis[9:]), np.log(rel_fd[9:]), 1)[0]
print(f"WKB beats FD (N = 2047) from n = {cross_fd} on")
print(f"log-log slopes for n >= 10: WKB {slope_wkb:.3f} (expected -2), FD {slope_fd:.3f} (expected +2/3: error ~ E^2, relative ~ E ~ n^(2/3))")
assert abs(slope_wkb + 2) < 0.05 and abs(slope_fd - 2 / 3) < 0.05
''')

md(r"""
The grid methods lose relative accuracy as $n$ grows: the wavelength shrinks and the FD relative error grows like $E_n\propto n^{2/3}$.
The WKB error falls like $n^{-2}$, so the curves cross. For highly excited states the semiclassical formula is the method of choice.

### 7.3 Dynamics: a dropped wave packet

A Gaussian packet released at rest from height $x_0$ is expanded in the exact eigenstates,
$\Psi(x,t) = \sum_n c_n\psi_n(x)e^{-iE_nt/\hbar}$. We follow $\langle x\rangle(t)$, compare it with the classical bouncing ball
$x(t) = x_0 - Ft^2/2m$ (periodically continued), and compute the autocorrelation $A(t) = |\langle\Psi(0)|\Psi(t)\rangle|^2 = \big|\sum_n|c_n|^2e^{-iE_nt/\hbar}\big|^2$.
""")

code(r'''
M_dyn = 160
a_dyn, _, _, aip_dyn = ai_zeros(M_dyn)
E_dyn = -a_dyn * ESC
x0, s0 = 30.0, 0.5
xg = np.linspace(0, 2 * x0 + 20, 16001)
phi = np.array([airy(xg / ELL + a_dyn[n])[0] / (np.sqrt(ELL) * abs(aip_dyn[n])) for n in range(M_dyn)])
psi0 = np.exp(-(xg - x0)**2 / (4 * s0**2))
psi0 /= np.sqrt(np.trapezoid(psi0**2, xg))
c_n = np.trapezoid(phi * psi0, xg, axis=1)
captured = np.sum(c_n**2)
nbar = np.sum(np.arange(1, M_dyn + 1) * c_n**2)
i0 = int(round(nbar)) - 1
dE = (E_dyn[i0 + 1] - E_dyn[i0 - 1]) / 2
d2E = E_dyn[i0 + 1] - 2 * E_dyn[i0] + E_dyn[i0 - 1]
T_cl = 2 * np.sqrt(2 * MASS * x0 / F)
T_levels = 2 * np.pi * HBAR / dE
T_rev = 4 * np.pi * HBAR / abs(d2E)
print(f"weight captured by {M_dyn} states: {captured:.12f};  mean n = {nbar:.2f}")
print(f"classical period {T_cl:.3f};  2 pi hbar / (dE/dn) = {T_levels:.3f};  revival time T_rev = {T_rev:.1f} = {T_rev / T_cl:.0f} T_cl")

keep = np.abs(c_n) > 1e-12                                     # only states that matter
t1 = np.linspace(0, 4 * T_cl, 1200)
coef_t = np.exp(-1j * np.outer(t1, E_dyn[keep]) / HBAR) * c_n[keep]
x_mat = (phi[keep] * xg) @ phi[keep].T * (xg[1] - xg[0])      # <m|x|n> on the grid
x_mean = np.real(np.einsum("tm,mn,tn->t", coef_t.conj(), x_mat, coef_t))
x_cl = x0 - F / (2 * MASS) * (np.mod(t1 + T_cl / 2, T_cl) - T_cl / 2)**2
t2 = np.linspace(0, 1.1 * T_rev, 40000)
A = np.abs(np.exp(-1j * np.outer(t2, E_dyn[keep]) / HBAR) @ c_n[keep]**2)**2
n_per = int(t2[-1] / T_cl)
env = np.array([A[(t2 >= j * T_cl) & (t2 < (j + 1) * T_cl)].max() for j in range(n_per)])   # max per period
t_env = (np.arange(n_per) + 0.5) * T_cl

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
axs[0].plot(t1 / T_cl, x_cl, "k--", lw=1, label="classical point particle")
axs[0].plot(t1 / T_cl, x_mean, lw=2, label=r"quantum $\langle x\rangle$")
axs[0].set_xlabel(r"$t/T_\mathrm{cl}$")
axs[0].set_ylabel("height")
axs[0].set_title("First bounces")
axs[0].legend(fontsize=8)
axs[1].plot(t2 / T_rev, A, lw=0.2, color="C0", alpha=0.6)
axs[1].plot(t_env / T_rev, env, "r-", lw=1.2, label="maximum per classical period")
for frac, lab in [(0.25, r"$T_\mathrm{rev}/4$"), (0.5, r"$T_\mathrm{rev}/2$"), (1.0, r"$T_\mathrm{rev}$")]:
    axs[1].axvline(frac, color="k", ls=":", lw=0.8)
    axs[1].text(frac, 1.02, lab, ha="center", fontsize=8)
axs[1].set_xlabel(r"$t/T_\mathrm{rev}$")
axs[1].set_ylabel(r"$A(t)$")
axs[1].set_ylim(0, 1.32)
axs[1].set_title("Autocorrelation: collapse, fractional and full revival", pad=14)
axs[1].legend(fontsize=8, loc="upper center")
plt.tight_layout()
plt.show()

early = t1 < 0.2 * T_cl          # before the (quickly spreading) packet's tail reaches the floor
first_bounce = np.max(np.abs(x_mean[early] - x_cl[early]))
env_at = lambda lo, hi: env[(t_env > lo * T_rev) & (t_env < hi * T_rev)].max()
A_collapse = max(env_at(0.08, 0.18), env_at(0.6, 0.7))
A_half, A_full = env_at(0.45, 0.55), env_at(0.9, 1.1)
print(f"max |<x> - x_cl| before the packet reaches the floor: {first_bounce:.1e}")
print(f"envelope during collapse (0.08-0.18 and 0.6-0.7 T_rev): <= {A_collapse:.2f}")
print(f"envelope near T_rev/2: {A_half:.2f};  near T_rev: {A_full:.2f}")
assert captured > 1 - 1e-8 and abs(T_levels / T_cl - 1) < 0.02
assert first_bounce < 1e-9 and A_collapse < 0.4 and A_half > 0.7 and A_full > 0.7
''')

md(r"""
Before the packet reaches the floor, $\langle x\rangle$ follows the classical parabola exactly. By Ehrenfest's theorem
$\frac{d^2}{dt^2}\langle x\rangle = -F/m$ holds exactly for a linear force as long as the wall is not touched. Here that means $t\lesssim0.2\,T_\text{cl}$, because
the narrow packet spreads quickly; the agreement is then at round-off level. Later the wall pushes on the tail of the packet. At each bounce
the finite width of the packet rounds off the classical cusp. The quantum bounces slowly fall behind the classical ones:
the period $2\pi\hbar/(dE/dn)$ is about 1 % longer than $T_\text{cl}$ at this $\bar n$. Over many periods dephasing washes the bounces out. The envelope
of $A(t)$ drops to about 0.3 (**collapse**). It then rises to a **fractional revival** near $T_\text{rev}/4$ and to strong
revivals near $T_\text{rev}/2$, where the packet reforms shifted by half a classical period, and near $T_\text{rev}$. The
revivals are not perfect because $E_n$ is not exactly quadratic in $n$ over the width of the packet (Exercise 10).

### 7.4 Interactive exploration (optional)
""")

code(r'''
def explore(n=1, F_w=1.0):
    ell = (HBAR**2 / (2 * MASS * F_w))**(1 / 3)
    a = ai_zeros(n)[0][-1]
    aip = ai_zeros(n)[3][-1]
    E = -a * F_w * ell
    xx = np.linspace(0, max(1.6 * E / F_w, 4 * ell), 800)
    psi = airy(xx / ell + a)[0] / (np.sqrt(ell) * abs(aip))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.fill_between(xx, psi**2, alpha=0.4)
    ax.axvline(E / F_w, color="r", ls="--", label="classical turning point")
    ax.set_title(f"n = {n}, F = {F_w:.2f}: E = {E:.4f}, WKB = {F_w * ell * (3 * np.pi / 8 * (4 * n - 1))**(2 / 3):.4f}")
    ax.set_xlabel("x")
    ax.legend()
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, n=widgets.IntSlider(value=1, min=1, max=30),
                     F_w=widgets.FloatSlider(value=1.0, min=0.2, max=5.0, step=0.1))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore(5)
''')

# >>> added: interactive laboratory
md(r"""
### 7.5 Interactive parameter laboratory: a quantum bouncing ball

A particle of mass $m$ in a gravitational field $g$ above a mirror. The parameters are the mass (in neutron masses), $g$ and the state $n$. The plot shows $|\psi_n|^2$ against height, with the classical turning point $z_n=E_n/mg$ marked.

**Experiments:** (1) On the Moon ($g=1.62$ m/s²) how much larger are the states? (2) Try a hydrogen atom and an electron. Why has this experiment been done with neutrons? (3) Compare the quantum density with the classical density $\propto1/\sqrt{z_n-z}$ for large $n$.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
from scipy import constants as C
from scipy.special import airy, ai_zeros

def lab_bouncer(mass_mn=1.0, g=9.81, n=1):
    m = mass_mn * C.m_n
    l0 = (C.hbar**2 / (2 * m**2 * g)) ** (1 / 3)                # length scale
    e0 = m * g * l0
    an = -ai_zeros(max(n, 1))[0][n - 1]
    zn = an * l0
    z = np.linspace(0, zn + 6 * l0, 1500)
    psi = airy(z / l0 - an)[0]
    psi /= np.sqrt(np.sum(psi**2) * (z[1] - z[0]))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(z * 1e6, psi**2 / 1e6, label=f"$|\\psi_{{{n}}}|^2$")
    inside = z < zn * 0.999
    ax.plot(z[inside] * 1e6, 1 / (2 * np.sqrt(zn * (zn - z[inside]))) / 1e6, "k--", lw=0.9, label="classical")
    ax.axvline(zn * 1e6, color="r", ls=":", label=f"$z_n={zn * 1e6:.1f}$ um")
    ax.set(xlabel="height $z$ (um)", ylabel="density (1/um)", title=f"$n={n}$, $E_n={an * e0 / C.e * 1e12:.3g}$ peV", ylim=(0, 1.3 * (psi**2).max() / 1e6)); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
    print(f"length scale {l0 * 1e6:.2f} um, energy scale {e0 / C.e * 1e12:.3g} peV")

try:
    import ipywidgets as widgets
    widgets.interact(lab_bouncer, mass_mn=widgets.FloatLogSlider(value=1.0, base=10, min=-3.3, max=1, step=0.05, continuous_update=False),
                     g=widgets.FloatSlider(value=9.81, min=0.5, max=25, step=0.01, continuous_update=False),
                     n=widgets.IntSlider(value=1, min=1, max=25, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_bouncer()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Spectrum.** Levels grow like $n^{2/3}$ and get *closer* with increasing $n$. A ball thrown higher stays longer in the air,
and the spacing $2\pi\hbar/T_\text{cl}$ follows the classical period. Compare the box ($n^2$, period shrinking with energy)
and the oscillator ($n$, period constant).

**Universality.** All bouncers share one dimensionless spectrum. Only $\ell = (\hbar^2/2mF)^{1/3}$ and $\mathcal E = F\ell$ differ:
micrometres and pico-electronvolts for neutrons in gravity, nanometres and milli-electronvolts for electrons in a heterojunction.

**Exact sum rules.** The wall-force identity $\frac{\hbar^2}{2m}|\psi'(0)|^2=F$ is a quantum statement of mechanical equilibrium.
The moments $\langle x\rangle = 2E/3F$ and $\langle x^2\rangle = 8E^2/15F^2$ make the FD error *predictable*. Identities like these are
valuable as code checks.

**Semiclassics.** The linear potential is where WKB is "almost exact": the error is only $\frac{5}{48}t_n^{-2}$. This works
because the Airy function *is* the uniform solution near a turning point. The residual error comes from the hard wall,
where WKB's phase $\pi$ is exact, combined with a finite distance between the wall and the turning point.

**Quantum dynamics.** The nonlinearity of $E_n$ in $n$ causes wave-packet spreading and collapse. It also guarantees
revivals, because the quadratic part of the phases rephases periodically. This is a purely quantum interference effect
with no classical counterpart.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: neutrons bouncing in the Earth's gravity

**Problem.** At the Institut Laue–Langevin in Grenoble, ultracold neutrons bounce on a polished glass mirror and occupy the quantum states of the Earth's gravitational field (Nesvizhevsky et al., 2002). The qBounce experiment then drove transitions between these
states by shaking the mirror (Jenke et al., 2011). Predict (a) the lowest four energies and classical heights, and (b) the mirror frequencies that drive $1\to3$ and $1\to4$.

**Model.** $V=mgz$ for $z>0$ and a hard mirror at $z=0$. This is the linear potential of §4, whose levels are Airy zeros: $E_n=(\hbar^2mg^2/2)^{1/3}|a_n|$. As an independent check, we solve the same problem numerically with finite differences in dimensionless units.
""")

code(r'''
import scipy.linalg as sla_n
from scipy.special import ai_zeros

g_loc = 9.80665
E_scale = (C.hbar**2 * C.m_n * g_loc**2 / 2) ** (1 / 3)
l_scale = (C.hbar**2 / (2 * C.m_n**2 * g_loc)) ** (1 / 3)
E_n = E_scale * -ai_zeros(4)[0]
z_n = E_n / (C.m_n * g_loc)
print(f"length scale {l_scale * 1e6:.3f} um, energy scale {E_scale / C.e * 1e12:.4f} peV")
print(" n    E_n (peV)   z_n (um)")
for i_n in range(4):
    print(f"{i_n + 1:2d}   {E_n[i_n] / C.e * 1e12:8.4f}   {z_n[i_n] * 1e6:7.2f}")
f13, f14 = (E_n[2] - E_n[0]) / C.h, (E_n[3] - E_n[0]) / C.h
print(f"mirror frequencies: 1->3 at {f13:.1f} Hz, 1->4 at {f14:.1f} Hz")
# numerical check: -psi'' + xi psi = eps psi on xi > 0, psi(0) = 0
N_fd, X = 4000, 20.0
h = X / (N_fd + 1); xi = h * np.arange(1, N_fd + 1)
eps_fd = sla_n.eigh_tridiagonal(2 / h**2 + xi, np.full(N_fd - 1, -1 / h**2), eigvals_only=True, select="i", select_range=(0, 3))
fd_dev = np.abs(eps_fd * E_scale - E_n).max() / E_n[0]
print(f"finite differences vs Airy zeros: max relative deviation {fd_dev:.1e}")
''')

md(r"""
**Conclusion.** The lowest state is only 1.41 peV above the mirror, a trillionth of an electronvolt, and yet it reaches 13.7 µm: roughly a fifth of the width of a human hair. The mirror frequencies of a few hundred hertz are audible, so the qBounce experiment drives the transitions with a
precisely vibrated mirror. Because these are gravity's quantum levels, a tiny deviation from Newton's law at micrometre distances would shift them. That makes the experiment a search for new short-range forces and dark-energy candidates.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Explain without calculation why the levels of the bouncer get closer with increasing $n$, while those of the infinite well spread out.
2. Why must the eigenfunctions of the bouncer be shifted copies of one function? Which property of $V$ makes this possible?
3. Using the virial theorem, find the fraction of the energy that is kinetic. Compare with the box and the oscillator.

### B. Guided mathematical exercises
4. Derive the WKB quantization rule $\int_0^{x_t}p\,dx = (n-\tfrac14)\pi\hbar$ from the phase losses at a hard wall ($\pi$) and at a linear turning point ($\pi/2$).
5. Derive the hypervirial relation of §4.2 from $\langle[\hat H, x^k\hat p]\rangle = 0$, including the boundary term at $x=0$ for $k=0$, which gives the wall-force identity.
6. Show that the FD error formula $-mh^2E^2/30\hbar^2$ follows from first-order perturbation theory, and derive the analogous formula for the harmonic oscillator. Check it against QM-03.

### C. Programming exercises
7. Use the predicted error to construct an "improved" FD energy from a single grid. Show numerically that it converges as $O(h^4)$.
8. Implement the bouncer with a **soft floor** $V = Fx$ for $x>0$ and $V = -Gx$ ($G\gg F$) for $x<0$ on a two-sided grid. How do the levels approach the hard-wall limit as $G\to\infty$?

### D. Numerical investigation
9. Compute $\langle x\rangle(t)$ and the width $\Delta x(t)$ of the dropped packet for 30 classical periods with different initial widths $s_0$. How does the collapse time depend on $s_0$? Explain with the energy spread $\Delta E\approx F s_0$.
10. Expand $E_n$ to third order around $\bar n$ and estimate the "super-revival" time $T_\text{sr}=12\pi\hbar/|E'''(\bar n)|$. Explain why the revivals in §7.3 are imperfect, and how their quality changes with the initial width $s_0$.

### E. Independent problem
11. **Bouncer in a tilted box.** Add a ceiling at height $L$ comparable to $x_t$. Use the Ai/Bi determinant of §5.4 to follow the crossover from Airy-like to box-like levels as $L$ decreases, and verify with Numerov.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce the table of §5.2 and the error-versus-$n$ figure of §7.2 with your own code, using the inward-shooting
method instead of matrix Numerov. Verify agreement with `ai_zeros` to $10^{-8}$ for the first 10 levels.

### Level 2 — Independent investigation: neutrons in Earth's gravity
Compute $\ell$, $\mathcal E$, the energies (in peV) and the classical heights $x_{t,n}$ (in μm) of the first five states of a neutron
above a horizontal mirror, using `scipy.constants`. Estimate the vertical extent of the wavefunctions and how
precisely a slit (an absorber at height $H$ above the mirror) would have to be positioned to transmit only the ground state.
Model the absorber as a second hard wall at height $H$ (§5.4) and compute the transmitted-state energies as a function of $H$.
Compare your estimates with the experimental literature (Nesvizhevsky et al., 2002).

### Level 3 — Research question: how accurate is WKB, really?
*Hypothesis:* "For the quantum bouncer the WKB energies are accurate to better than $10^{-3}$ relative error for all $n\ge 3$.
For the *symmetric* linear potential $V = F|x|$ (no wall) WKB is less accurate at the same $n$."

Test both parts. For $V=F|x|$ the even states satisfy $\mathrm{Ai}'(-\varepsilon) = 0$ and the odd states $\mathrm{Ai}(-\varepsilon)=0$. Derive the
corresponding WKB rules (phase losses $\pi/2$ at both turning points) and compare the error constants with the asymptotics of the zeros
of $\mathrm{Ai}'$ (DLMF §9.9). Explain the difference in terms of the hard wall versus the soft turning point.
""")

md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), ch. 9 (WKB approximation, Airy functions and connection formulas).
2. F. W. J. Olver et al. (eds.), *NIST Digital Library of Mathematical Functions*, https://dlmf.nist.gov, ch. 9 (Airy functions; §9.9 zeros and their asymptotic expansions).
3. J. M. Thijssen, *Computational Physics*, 2nd ed., Cambridge University Press (2007), ch. 2–3 (Numerov method).

### Further reading (optional)
4. O. Vallée and M. Soares, *Airy Functions and Applications to Physics*, Imperial College Press (2004).
5. J. Gea-Banacloche, "A quantum bouncing ball", *Am. J. Phys.* **67**, 776 (1999) — wave-packet dynamics of the bouncer.
6. R. W. Robinett, "Quantum wave packet revivals", *Phys. Rep.* **392**, 1 (2004).
7. V. V. Nesvizhevsky et al., "Quantum states of neutrons in the Earth's gravitational field", *Nature* **415**, 297 (2002) — for the Level-2 challenge.
8. T. Ando, A. B. Fowler and F. Stern, "Electronic properties of two-dimensional systems", *Rev. Mod. Phys.* **54**, 437 (1982) — triangular wells in semiconductors.
""")

self_test_cell(B, r'''
checks["real problem: neutron gravity states (E1 = 1.41 peV, z1 = 13.7 um, FD = Airy)"] = abs(E_n[0] / C.e * 1e12 - 1.407) < 0.005 and abs(z_n[0] * 1e6 - 13.72) < 0.05 and fd_dev < 1e-4  # added: real-world
checks["Airy normalization and moments"] = moment_err < 1e-9
checks["wall-force identity"] = wall_err < 1e-3
checks["FD below exact, order 2"] = bool(np.all(err_fd < 0) and np.allclose(p_fd, 2.0, atol=0.02))
checks["FD error coefficient -m h^2 E^2/30"] = np.max(np.abs(coef[-2] - 1)) < 1e-3
checks["Numerov order 4"] = bool(np.allclose(p_nu, 4.0, atol=0.1))
checks["Numerov (Richardson) = ai_zeros to 1e-8"] = rich_err < 1e-8
checks["shooting = matrix Numerov"] = shoot_vs_matrix < 1e-10
checks["truncation law exp(-4/3 zeta^1.5)"] = bool(np.ptp(logC[2:]) < 0.05)
checks["WKB error constants 5/48, -5/36"] = abs(c2[-1] / (5 / 48) - 1) < 1e-3 and abs(c4[-1] / (-5 / 36) - 1) < 1e-2
checks["eigenfunctions match Airy"] = max_dev < 1e-5
checks["classical period from level spacing"] = abs(T_levels / T_cl - 1) < 0.02
checks["collapse and revival"] = A_collapse < 0.4 and A_half > 0.7 and A_full > 0.7
checks["Ehrenfest before the bounce"] = first_bounce < 1e-9
''')

OUTPUT = B.save("notebooks/01_foundations/QM-07_linear_potential.ipynb")
