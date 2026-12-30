"""Builder for ADV-04: Chern Insulator (Qi-Wu-Zhang model)."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("ADV-04", "Chern Insulators: Berry Curvature, Chern Numbers and Chiral Edge States", module=7, week=14)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Two-band Chern insulator on the square lattice (Qi–Wu–Zhang model), a minimal model of the quantum anomalous Hall effect"),
    ("Analytical methods", "Bloch Hamiltonian $\\mathbf d(\\mathbf k)\\cdot\\boldsymbol\\sigma$, Berry curvature as the solid-angle density of $\\hat{\\mathbf d}$, degree of the map $T^2\\to S^2$, gap closings at Dirac points"),
    ("Numerical methods", "Fukui–Hatsugai–Suzuki lattice Chern number, direct curvature integration, ribbon (strip) Hamiltonian, edge-state classification by position and velocity"),
    ("Prerequisites", "ADV-02 (SSH, winding number), ADV-03 (Berry phase, plaquettes)"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 15 s"),
], ["Lattice gauge theory (link variables)", "Vectorized 2x2 eigenproblems", "Block-tridiagonal Hamiltonians"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Compute** the Berry curvature of a two-band model, and recognize it as the solid-angle density swept by $\hat{\mathbf d}(\mathbf k)$.
2. **Implement** the Fukui–Hatsugai–Suzuki (FHS) method, and show that it yields exactly integer Chern numbers even on very coarse Brillouin-zone grids, independent of gauge.
3. **Map** the phase diagram $C(u)$, and show that the Chern number changes only where the bulk gap closes, by $\pm1$ per Dirac point.
4. **Demonstrate** the bulk–boundary correspondence: a ribbon has $|C|$ chiral edge modes per edge, with opposite velocities on opposite edges.
""")

md(r"""
## 2. Physical background

The integer quantum Hall effect (von Klitzing, 1980) showed that the Hall conductance of a 2D electron gas is quantized as $\sigma_{xy}=Ce^2/h$ to parts per billion. Thouless, Kohmoto, Nightingale and den Nijs (TKNN, 1982) identified $C$ as a
topological invariant of the occupied bands: the Chern number, the total Berry flux through the Brillouin zone in units of $2\pi$. Haldane (1988) showed that a magnetic field is not needed, only broken time-reversal symmetry. The resulting
**Chern insulators** (quantum anomalous Hall insulators) were realized in magnetically doped topological-insulator films (Chang et al., 2013) and with cold atoms (Jotzu et al., 2014).

The Qi–Wu–Zhang (QWZ) model is the simplest lattice model of a Chern insulator: two orbitals per site on a square lattice. It is the 2D analogue of the SSH chain, and half of the Bernevig–Hughes–Zhang model of HgTe quantum wells.

**Questions investigated**

1. How is a quantized integer extracted reliably from numerically computed Bloch states?
2. Where does the Chern number change, and by how much?
3. How does a bulk integer force the existence of conducting edge channels?
""")

md(r"""
## 3. Mathematical formulation

$$
h(\mathbf k)=\mathbf d(\mathbf k)\cdot\boldsymbol\sigma,\qquad \mathbf d=\big(\sin k_x,\ \sin k_y,\ u+\cos k_x+\cos k_y\big),\qquad E_\pm=\pm|\mathbf d(\mathbf k)|.
$$

Chern number of the lower band, with Berry curvature $\mathcal F_{xy}=i\big(\langle\partial_xu|\partial_yu\rangle-\langle\partial_yu|\partial_xu\rangle\big)$:

$$
C=\frac{1}{2\pi}\int_\text{BZ}\mathcal F_{xy}\,d^2k.
$$

Real-space form: each site carries orbitals $(1,2)$, with on-site term $u\sigma_z$ and hoppings $T_x=\frac12(\sigma_z-i\sigma_x)$ and $T_y=\frac12(\sigma_z-i\sigma_y)$ (and their Hermitian conjugates). Since
$T_\mu e^{ik_\mu}+T_\mu^\dagger e^{-ik_\mu}=\cos k_\mu\,\sigma_z+\sin k_\mu\,\sigma_\mu$, this reproduces $h(\mathbf k)$.
""")

code(STANDARD_IMPORTS + r'''
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex)
rng = np.random.default_rng(1982)
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Curvature as a solid angle

For the lower band of $\mathbf d\cdot\boldsymbol\sigma$ (spin anti-aligned with $\hat{\mathbf d}$), ADV-03 gives a curvature of $+\frac12$ per unit solid angle on the sphere. Pulled back to the Brillouin zone,

$$
\mathcal F_{xy}=\frac12\,\hat{\mathbf d}\cdot\big(\partial_{k_x}\hat{\mathbf d}\times\partial_{k_y}\hat{\mathbf d}\big),\qquad C=\frac1{4\pi}\int_\text{BZ}\hat{\mathbf d}\cdot(\partial_x\hat{\mathbf d}\times\partial_y\hat{\mathbf d})\,d^2k=\deg\hat{\mathbf d}.
$$

$C$ counts how many times $\hat{\mathbf d}$ wraps the sphere, with sign.

### 4.2 Counting the degree

The degree equals the number of preimages of the north pole ($d_x=d_y=0$, $d_z>0$), each weighted by the sign of the Jacobian $\det\partial(d_x,d_y)/\partial(k_x,k_y)=\cos k_x\cos k_y$. Preimages lie only at the four time-reversal-invariant momenta:

| $\mathbf k$ | $d_z$ | Jacobian sign |
|---|---|---|
| $(0,0)$ | $u+2$ | $+1$ |
| $(0,\pi)$, $(\pi,0)$ | $u$ | $-1$ each |
| $(\pi,\pi)$ | $u-2$ | $+1$ |

Hence $C=0$ for $|u|>2$, $C=+1$ for $-2<u<0$, and $C=-1$ for $0<u<2$. The gap $2\min|\mathbf d|$ closes at $u=-2,0,2$ (at one, two and one Dirac points), and $C$ jumps by the number of Dirac points with a sign.

### 4.3 Bulk–boundary correspondence

On a ribbon (periodic in $x$, open in $y$) each edge hosts $|C|$ chiral modes crossing the gap. Modes at the two edges move in opposite directions, and the sign of $C$ fixes which edge carries right-movers. These modes carry the quantized Hall current: $\sigma_{xy}=Ce^2/h$.
""")

code(r'''
kx, ky, u = smp.symbols("k_x k_y u", real=True)
d = smp.Matrix([smp.sin(kx), smp.sin(ky), u + smp.cos(kx) + smp.cos(ky)])
h = d[0] * smp.Matrix(sx) + d[1] * smp.Matrix(sy) + d[2] * smp.Matrix(sz)
print("h(k)^2 - |d|^2 I =", smp.simplify(h * h - (d.dot(d)) * smp.eye(2)).T)
J = smp.simplify(smp.Matrix([[smp.diff(d[0], kx), smp.diff(d[0], ky)], [smp.diff(d[1], kx), smp.diff(d[1], ky)]]).det())
print("Jacobian of (d_x, d_y):", J)
TRIM = [(0, 0), (0, smp.pi), (smp.pi, 0), (smp.pi, smp.pi)]


def degree(uval):
    return sum(int(smp.sign(J.subs({kx: a, ky: b}))) for a, b in TRIM if (d[2].subs({kx: a, ky: b, u: uval})) > 0)


deg_table = {uv: degree(uv) for uv in [-3, -1, smp.Rational(1, 2), 1, 3]}
print("degree of d-hat (= C of lower band) at u = -3, -1, 1/2, 1, 3:", deg_table)
# real-space hopping reproduces h(k)
Tx = (smp.Matrix(sz) - smp.I * smp.Matrix(sx)) / 2
Ty = (smp.Matrix(sz) - smp.I * smp.Matrix(sy)) / 2
hk_rs = u * smp.Matrix(sz) + Tx * smp.exp(smp.I * kx) + Tx.H * smp.exp(-smp.I * kx) + Ty * smp.exp(smp.I * ky) + Ty.H * smp.exp(-smp.I * ky)
diff_rs = (hk_rs - h).applyfunc(lambda e: smp.simplify(smp.expand(e.rewrite(smp.cos), complex=True)))
print("real-space hoppings reproduce h(k): h_rs(k) - h(k) =", diff_rs.T)
sym_ok = deg_table == {-3: 0, -1: 1, smp.Rational(1, 2): -1, 1: -1, 3: 0} and diff_rs == smp.zeros(2)
assert sym_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 Fukui–Hatsugai–Suzuki Chern number

**Algorithm.**
1. Grid $k_{x,i}=2\pi i/N$, $k_{y,j}=2\pi j/N$. Compute the lower-band eigenvector $|u_{ij}\rangle$ at every point, with arbitrary phases from `eigh` (vectorized over all $N^2$ points).
2. Form the link variables $U_x(i,j)=\langle u_{ij}|u_{i+1,j}\rangle/|\cdot|$ and $U_y(i,j)=\langle u_{ij}|u_{i,j+1}\rangle/|\cdot|$, with periodic indices.
3. The plaquette field strength is $F_{ij}=-\arg\big[U_x(i,j)U_y(i+1,j)U_x(i,j+1)^*U_y(i,j)^*\big]\in(-\pi,\pi]$.
4. Then $C=\frac1{2\pi}\sum_{ij}F_{ij}$.

Every vector appears as both bra and ket, so $C$ is gauge invariant. Because the total is $\sum F=2\pi\times$ integer for *any* $N$ (FHS, 2005), the result is exactly integer whenever each plaquette flux is below $\pi$.
""")

code(r'''
def d_vec(KX, KY, u):
    return np.sin(KX), np.sin(KY), u + np.cos(KX) + np.cos(KY)


def lower_band_states(N, u, random_gauge=True):
    k = 2 * np.pi * np.arange(N) / N
    KX, KY = np.meshgrid(k, k, indexing="ij")
    dx, dy, dz = d_vec(KX, KY, u)
    H = dx[..., None, None] * sx + dy[..., None, None] * sy + dz[..., None, None] * sz
    _, U = np.linalg.eigh(H)
    v = U[..., :, 0]
    if random_gauge:
        v = v * np.exp(2j * np.pi * rng.random(v.shape[:2]))[..., None]
    return v


def fhs_chern(N, u, return_F=False):
    v = lower_band_states(N, u)
    link = lambda a, b: np.einsum("ijk,ijk->ij", a.conj(), b)
    vx = np.roll(v, -1, axis=0); vy = np.roll(v, -1, axis=1); vxy = np.roll(vx, -1, axis=1)
    Ux, Uy = link(v, vx), link(v, vy)
    Uy_x, Ux_y = link(vx, vxy), link(vy, vxy)
    F = -np.angle(Ux * Uy_x * np.conj(Ux_y) * np.conj(Uy))
    C = F.sum() / (2 * np.pi)
    return (C, F) if return_F else C


t0 = time.perf_counter()
grid_test = {N: [fhs_chern(N, uu) for uu in (-3.0, -1.0, 1.0, 3.0)] for N in (3, 4, 6, 10, 40)}
print(f"FHS Chern numbers ({time.perf_counter() - t0:.2f} s), columns u = -3, -1, 1, 3:")
for N, Cs in grid_test.items():
    print(f"  N = {N:>3}: {np.round(Cs, 12)}")
gauge_runs = [fhs_chern(10, 1.0) for _ in range(5)]
print(f"five random gauges at N = 10, u = 1: {gauge_runs}")
fhs_ok = all(np.allclose(Cs, [0, 1, -1, 0], atol=1e-10) for N, Cs in grid_test.items() if N >= 4) and np.ptp(gauge_runs) < 1e-12
assert fhs_ok
''')

md(r"""
On grids as coarse as $4\times4$ the FHS sum is an exact integer, and it agrees with the degree count of §4.2. Even $3\times3$ is already correct deep inside each phase.

### 5.2 Direct integration of the curvature

**Algorithm.** Evaluate $\mathcal F_{xy}=\frac12\hat{\mathbf d}\cdot(\partial_x\hat{\mathbf d}\times\partial_y\hat{\mathbf d})$ analytically (derivatives of $\mathbf d$ in closed form) on an $N\times N$ midpoint grid, and sum. Unlike FHS, this is an ordinary quadrature: it converges to an integer but is not
an integer at finite $N$. Its error is spectrally small for this smooth periodic integrand.
""")

code(r'''
def curvature_direct(N, u):
    k = 2 * np.pi * (np.arange(N) + 0.5) / N
    KX, KY = np.meshgrid(k, k, indexing="ij")
    d = np.stack(d_vec(KX, KY, u))
    dX = np.stack([np.cos(KX), 0 * KX, -np.sin(KX)])
    dY = np.stack([0 * KY, np.cos(KY), -np.sin(KY)])
    nd = np.linalg.norm(d, axis=0)
    F = 0.5 * np.einsum("i...,i...->...", d, np.cross(dX, dY, axis=0)) / nd**3     # d.(dX x dY)/|d|^3 = dhat.(dX dhat x dY dhat)
    return F, (2 * np.pi / N)**2


direct = {}
for N in (8, 16, 32, 64):
    F_d, dA = curvature_direct(N, 1.0)
    direct[N] = F_d.sum() * dA / (2 * np.pi)
print("direct quadrature of the curvature (u = 1):", {N: f"{c:.12f}" for N, c in direct.items()})
C40, F40 = fhs_chern(40, 1.0, return_F=True)
F_mid, dA40 = curvature_direct(40, 1.0)
curv_dev = np.max(np.abs(F40 / dA40 - F_mid)) / np.max(np.abs(F_mid))
print(f"FHS plaquette flux / area vs analytic curvature at plaquette centres (N = 40): max relative deviation {curv_dev:.1e}")
direct_ok = abs(direct[64] + 1) < 1e-8 and curv_dev < 0.02
assert direct_ok
''')

md(r"""
### 5.3 Phase diagram and gap closings

**Algorithm.** For $u\in[-3.5,3.5]$, compute $C(u)$ with FHS on a $24\times24$ grid, and the bulk gap $2\min_{\mathbf k}|\mathbf d|$ on a $200\times200$ grid that contains the time-reversal-invariant momenta.
""")

code(r'''
u_scan = np.linspace(-3.5, 3.5, 141)
C_scan = np.array([fhs_chern(24, uu) for uu in u_scan])
kf = 2 * np.pi * np.arange(200) / 200
KXf, KYf = np.meshgrid(kf, kf, indexing="ij")
gap_scan = np.array([2 * np.min(np.sqrt(sum(c**2 for c in d_vec(KXf, KYf, uu)))) for uu in u_scan])
jumps = u_scan[1:][np.abs(np.diff(np.round(C_scan))) > 0.5]
print(f"Chern number changes between grid points near u = {np.round(jumps, 3)};  gap minima (< 0.01) at u = {np.round(u_scan[gap_scan < 0.01], 3)}")
away = np.min(np.abs(u_scan[:, None] - np.array([-2, 0, 2])[None, :]), axis=1) > 0.1
pd_ok = np.allclose(C_scan[away], np.where(np.abs(u_scan[away]) > 2, 0, np.where(u_scan[away] < 0, 1, -1)), atol=1e-10) and len(jumps) == 3
assert pd_ok
''')

md(r"""
### 5.4 Ribbon: chiral edge states

**Algorithm.**
1. Take $N_y=40$ sites in $y$ (open), periodic in $x$. For each $k_x$ the Hamiltonian is block tridiagonal in $y$, with blocks $h_0(k_x)=\sin k_x\sigma_x+(u+\cos k_x)\sigma_z$ on the diagonal and $T_y$ off the diagonal.
2. Diagonalize for 301 values of $k_x\in[-\pi/2,3\pi/2]$, a full period with both $k_x=0$ and $k_x=\pi$ in the interior.
3. Classify each in-gap state by its weight in the top and bottom five rows, and by its group velocity $dE/dk_x$ (finite differences of sorted bands).
4. Count the zero-energy crossings of the edge branches on each edge, with velocity signs.
""")

code(r'''
def ribbon_H(kxv, u, Ny):
    h0 = np.sin(kxv) * sx + (u + np.cos(kxv)) * sz
    Ty = 0.5 * (sz - 1j * sy)
    H = np.kron(np.eye(Ny), h0) + np.kron(np.eye(Ny, k=1), Ty.conj().T) + np.kron(np.eye(Ny, k=-1), Ty)
    return H


Ny = 40
kx_r = np.linspace(-np.pi / 2, 3 * np.pi / 2, 301)      # contains k_x = 0 and pi in the interior (edge crossings sit there)
rib = {}
for uu in (1.0, -1.0, 3.0):
    Es, tops = [], []
    for kv in kx_r:
        E, V = np.linalg.eigh(ribbon_H(kv, uu, Ny))
        w = np.abs(V)**2
        top = w[-10:, :].sum(axis=0); bot = w[:10, :].sum(axis=0)
        Es.append(E); tops.append(top - bot)
    rib[uu] = (np.array(Es), np.array(tops))


def edge_crossings(uu, window=0.8):
    """follow the in-gap branch on each edge: at every k_x take the edge-polarized state closest to E = 0,
    then record the sign changes of E(k_x) (zero crossings) and the sign of the slope dE/dk_x there"""
    Es, pol = rib[uu]
    out = {}
    for side, sgn in (("top", 1), ("bottom", -1)):
        branch = np.full(len(kx_r), np.nan)
        for i in range(len(kx_r)):
            cand = np.nonzero((sgn * pol[i] > 0.5) & (np.abs(Es[i]) < window))[0]
            if len(cand):
                branch[i] = Es[i, cand[np.argmin(np.abs(Es[i, cand]))]]
        ok = ~np.isnan(branch[:-1]) & ~np.isnan(branch[1:])
        idx = np.nonzero(ok & (np.sign(branch[:-1]) != np.sign(branch[1:])))[0]
        out[side] = [int(np.sign(branch[i + 1] - branch[i])) for i in idx]
    return out


for uu in (1.0, -1.0, 3.0):
    cr = edge_crossings(uu)
    print(f"u = {uu:+.0f} (C = {round(fhs_chern(24, uu)):+d}): E = 0 crossings, top edge velocity signs {cr['top']}, bottom edge {cr['bottom']};  "
          f"in-gap states |E| < 0.5: {np.sum(np.abs(rib[uu][0]) < 0.5)}")
cr1, crm1, cr3 = edge_crossings(1.0), edge_crossings(-1.0), edge_crossings(3.0)
edge_ok = (len(cr1["top"]) == 1 and len(cr1["bottom"]) == 1 and cr1["top"][0] == -cr1["bottom"][0]
           and crm1["top"][0] == -cr1["top"][0] and len(cr3["top"]) + len(cr3["bottom"]) == 0)
assert edge_ok
''')

md(r"""
For $|C|=1$ each edge carries exactly one mode crossing $E=0$. Its velocity is opposite on the two edges, and reverses when $C$ changes sign. The trivial phase ($u=3$) has no in-gap states. **The edge modes are chiral:** on a given
edge, electrons near $E=0$ can only move one way, so they cannot backscatter. This is why the Hall conductance is quantized.

## 6. Comparison of numerical methods

| Method | Output | Integer at finite $N$? | Cost |
|---|---|---|---|
| degree counting (analytics) | $C(u)$ | exact | — |
| FHS link variables | $C$ | **yes**, already at $N=4$ | $N^2$ small eigenproblems |
| direct curvature quadrature | $C$ | converges ($10^{-8}$ at $N=64$) | needs smooth $\mathbf d$, analytic derivatives |
| ribbon spectrum | edge modes | count of crossings | $N_k$ diagonalizations of $2N_y\times2N_y$ |
""")

code(r'''
print(f"FHS N=4: {grid_test[4]} | direct N=64: {direct[64]:.10f} | curvature match {curv_dev:.1e} | edge crossings u=1: {cr1}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
ax.plot(u_scan, np.round(C_scan, 6), "o-", ms=3, label="Chern number C (FHS, 24x24)")
ax.plot(u_scan, gap_scan, "C3", label=r"bulk gap $2\min|\mathbf{d}|$")
for x0 in (-2, 0, 2):
    ax.axvline(x0, color="gray", ls=":")
ax.set_xlabel("u"); ax.legend(fontsize=8); ax.set_title("Phase diagram: C changes where the gap closes")

ax = axs[0, 1]
F_plot, _ = curvature_direct(120, 1.0)
im = ax.imshow(F_plot.T, origin="lower", extent=[0, 2 * np.pi, 0, 2 * np.pi], cmap="RdBu_r", vmin=-np.abs(F_plot).max(), vmax=np.abs(F_plot).max())
plt.colorbar(im, ax=ax, label=r"$\mathcal{F}_{xy}$")
ax.set_xlabel(r"$k_x$"); ax.set_ylabel(r"$k_y$"); ax.set_title(r"Berry curvature of the lower band (u = 1, C = -1)")

for ax, uu in [(axs[1, 0], 1.0), (axs[1, 1], 3.0)]:
    Es, pol = rib[uu]
    for b in range(2 * Ny):
        ax.scatter(kx_r, Es[:, b], c=pol[:, b], cmap="coolwarm", vmin=-1, vmax=1, s=1.5)
    ax.set_xlabel(r"$k_x$"); ax.set_ylabel("E"); ax.set_ylim(-3.5, 3.5)
    ax.set_title(f"Ribbon spectrum, u = {uu} (C = {round(fhs_chern(24, uu)):+d})")
    ax.text(0.02, 0.03, "red: top edge, blue: bottom edge", transform=ax.transAxes, fontsize=8)
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(u_val=1.0, N=8):
    C = fhs_chern(N, u_val)
    print(f"u = {u_val:+.2f}, N = {N}: FHS Chern number {C:+.10f}, bulk gap {2 * np.min(np.sqrt(sum(c**2 for c in d_vec(KXf, KYf, u_val)))):.4f}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, u_val=widgets.FloatSlider(value=1.0, min=-3.5, max=3.5, step=0.05), N=widgets.IntSlider(value=8, min=3, max=60))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: a topological ribbon

A ribbon of the Qi–Wu–Zhang model $\mathbf d=(A\sin k_x,A\sin k_y,u+\cos k_x+\cos k_y)$, periodic in $x$ and with $N_y$ rows. States are coloured by their position (red: lower edge, blue: upper edge). Parameters: $u$, the velocity $A$, the width, and a potential $V_e$ applied to the lower edge row.

**Experiments:** (1) Cross $u=0$ and $u=\pm2$: what happens to the edge states and the Chern number? (2) Make the ribbon narrow until the edge states open a gap. (3) Apply a strong edge potential. The edge band changes its shape, but can you *remove* it from the gap? (4) Reduce $A$: does the topology change?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_ribbon(u=-1.0, velocity=1.0, rows=20, edge_potential=0.0):
    sx, sy, sz = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])
    ks = np.linspace(-np.pi, np.pi, 61); hop = sz / 2 + velocity * sy / 2j; s_up = np.diag(np.ones(rows - 1), 1)
    y = np.repeat(np.arange(rows), 2) / (rows - 1) * 2 - 1; pot = np.zeros(2 * rows); pot[:2] = edge_potential
    base = np.kron(s_up, hop); base = base + base.conj().T + np.diag(pot)
    h = base + np.array([np.kron(np.eye(rows), velocity * np.sin(k) * sx + (u + np.cos(k)) * sz) for k in ks])
    w, v = np.linalg.eigh(h); pos = np.einsum("kai,a->ki", np.abs(v) ** 2, y)
    q = 2 * np.pi * np.arange(40) / 40; kx, ky = np.meshgrid(q, q, indexing="ij")
    d = np.stack([velocity * np.sin(kx), velocity * np.sin(ky), u + np.cos(kx) + np.cos(ky)])
    _, vec = np.linalg.eigh(np.einsum("iab,ixy->xyab", np.array([sx, sy, sz]), d)); g = vec[..., 0]
    link = lambda ax: np.sum(g.conj() * np.roll(g, -1, ax), -1); ux, uy = link(0), link(1)
    flux = np.angle(ux * np.roll(uy, -1, 0) * np.conj(np.roll(ux, -1, 1)) * np.conj(uy)); gap = 2 * np.sqrt((d**2).sum(0)).min()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))
    sc = ax[0].scatter(np.repeat(ks, 2 * rows), w.ravel(), c=pos.ravel(), cmap="coolwarm_r", s=3, vmin=-1, vmax=1); fig.colorbar(sc, ax=ax[0], label="mean position (−1 lower, +1 upper edge)")
    ax[0].set(xlabel="$k_x$", ylabel="$E$", title="ribbon bands"); im = ax[1].pcolormesh(np.fft.fftshift(flux), cmap="RdBu", vmin=-np.abs(flux).max(), vmax=np.abs(flux).max())
    fig.colorbar(im, ax=ax[1]); ax[1].set(title="Berry flux per plaquette (centre: $k=0$)", xlabel="$k_y$ index", ylabel="$k_x$ index"); plt.tight_layout(); plt.show()
    print(f"Chern number of the lower band: {flux.sum() / 2 / np.pi:+.0f}" + ("  (gap nearly closed: not reliable)" if gap < 0.05 else "") + f"; smallest bulk gap on the grid {gap:.3f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_ribbon, u=widgets.FloatSlider(value=-1.0, min=-3.0, max=3.0, step=0.1, continuous_update=False),
                     velocity=widgets.FloatSlider(value=1.0, min=0.2, max=2.0, step=0.1, continuous_update=False),
                     rows=widgets.IntSlider(value=20, min=4, max=24, step=1, continuous_update=False),
                     edge_potential=widgets.FloatSlider(value=0.0, min=-3.0, max=3.0, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_ribbon()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**A quantized response from geometry.** The Hall conductance of a filled band is the Berry flux through the Brillouin zone (TKNN). Because the zone is a closed torus, the flux is quantized. Disorder, interactions and sample details
cannot change an integer continuously, which is why the quantum Hall effect is a metrological standard.

**Phase transitions without symmetry breaking.** $C$ changes only when the gap closes, which requires fine tuning ($u=0,\pm2$). At each transition, massive Dirac fermions change the sign of their mass, and each Dirac point changes $C$ by $\pm1$. No local order parameter
distinguishes the phases. The difference is global, as for the SSH winding number.

**Edges must conduct.** Where a $C=-1$ region meets vacuum ($C=0$), the invariant must change. This forces $|C|$ chiral modes to the boundary. In the ribbon they appear as branches connecting the bands across the gap, localized
on opposite edges with opposite velocities. These one-way channels are immune to backscattering and carry the quantized Hall current.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: a resistance standard without a magnet

**Problem.** The quantum Hall effect defines the ohm in practice, but it needs a field of several tesla. A Chern insulator would give the resistance $h/e^2$ *without* a magnet. In thin films of magnetically doped (Bi,Sb)$_2$Te$_3$ this was observed in 2013, at 30 mK (Chang et al., *Science* **340**, 167). How cold must such a device be for an accuracy of one part per million, and why is the required temperature so low?

**Model.** We use the lattice model of §3 with realistic scales, $\mathbf d=(A\sin k_x,\,A\sin k_y,\,-m_0+2B(2-\cos k_x-\cos k_y))$ with $A=300$ meV, $B=150$ meV (lattice step 1 nm) and gap $2m_0$. At temperature $T$, with the Fermi level in the middle of the gap,
$$\sigma_{xy}=\frac{e^2}{h}\,\frac{1}{2\pi}\int d^2k\,\mathcal F_-(\mathbf k)\,[f(-|d|)-f(|d|)].$$
For a small gap, the curvature is concentrated in $|k|\lesssim m_0/A$. We therefore integrate with the substitution $k=\kappa\sinh y$, which places most points near $k=0$.
""")

code(r'''
from scipy import constants as SI
from scipy.optimize import brentq as brentq_hall
from scipy.special import expit

A_ti, B_ti = 300.0, 150.0                                                   # meV
R_K = SI.h / SI.e**2
gl_x, gl_w = np.polynomial.legendre.leggauss(160)

def hall_deviation(m0, T_K):
    """1 - |sigma_xy|/(e^2/h) for mass m0 (meV); returns also the zero-temperature value."""
    kap = m0 / A_ti; y_max = np.arcsinh(np.pi / kap)
    k = kap * np.sinh(y_max * gl_x); wk = gl_w * y_max * kap * np.cosh(y_max * gl_x)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    d1, d2, d3 = A_ti * np.sin(KX), A_ti * np.sin(KY), -m0 + 4 * B_ti * (np.sin(KX / 2) ** 2 + np.sin(KY / 2) ** 2)
    norm_d = np.sqrt(d1**2 + d2**2 + d3**2)
    # d . (dd/dkx x dd/dky) for this model
    trip_d = A_ti**2 * np.cos(KX) * np.cos(KY) * d3 - A_ti * np.cos(KY) * 2 * B_ti * np.sin(KX) * d1 - A_ti * np.cos(KX) * 2 * B_ti * np.sin(KY) * d2
    curv = trip_d / (2 * norm_d**3) * np.outer(wk, wk) / (2 * np.pi)
    lost = 2 * expit(-norm_d / (SI.k * T_K / SI.e * 1e3)) if T_K > 0 else np.zeros_like(norm_d)
    return np.abs(np.sum(curv * lost)), np.abs(np.sum(curv))

print(f"h/e^2 = {R_K:.3f} Ohm")
c_num = {m0: hall_deviation(m0, 0)[1] for m0 in (0.05, 0.5, 5.0, 25.0)}
print("integrated Chern number:", {2 * m0: round(float(c), 8) for m0, c in c_num.items()}, "(key: gap in meV)")
print("gap (meV)   T for 1 ppm (K)   T for 1 % (K)   gap/(k_B T) at 1 ppm")
T_ppm = {}
for m0 in c_num:
    kT0 = 2 * m0 / (SI.k / SI.e * 1e3)
    T_ppm[m0] = brentq_hall(lambda T: np.log(hall_deviation(m0, T)[0] / 1e-6), kT0 / 80, kT0 / 5)
    T_pc = brentq_hall(lambda T: np.log(hall_deviation(m0, T)[0] / 1e-2), kT0 / 80, kT0 / 2)
    print(f"{2 * m0:8.1f}   {T_ppm[m0]:15.4f}   {T_pc:13.4f}   {kT0 / T_ppm[m0]:15.1f}")
''')

md(r"""
**Conclusion.** The integrated curvature is exactly 1 at zero temperature whatever the gap, and so the resistance is $h/e^2=25\,812.807$ Ω, independent of material parameters. At finite temperature, thermally excited carriers reduce $\sigma_{xy}$. An accuracy of 1 ppm needs $k_BT\lesssim E_\text{gap}/22$. An ideal magnetic gap of 10 meV would allow 5 K, but an *effective* gap of 0.1 meV requires about 50 mK. The very low temperatures needed in the first experiments
therefore point to an effective transport gap far below the ideal one, which is usually attributed to disorder in the doped films. The most useful improvement is a cleaner material with a larger gap, not a better refrigerator. The estimate leaves out the longitudinal conductance, which grows with the same activated law and is what experimenters monitor.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why must time-reversal symmetry be broken for $C\neq0$? (Hint: how does $\mathcal F(\mathbf k)$ transform?)
2. Why is the FHS sum an exact integer at any grid size?
3. Why do the two edges of a ribbon carry modes of opposite velocity?

### B. Guided mathematical exercises
4. Expand $h(\mathbf k)$ near $\mathbf k=(0,0)$ for $u\approx-2$, and show that a massive Dirac Hamiltonian changes $C$ by $\frac12\Delta\,\mathrm{sign}(m)=\pm1$ when its mass changes sign.
5. Prove that $\mathcal F=\frac12\hat{\mathbf d}\cdot(\partial_x\hat{\mathbf d}\times\partial_y\hat{\mathbf d})$ for the lower band.
6. Show that $C(u)=-C(-u)$ using the symmetry of $\mathbf d$ under $\mathbf k\to\mathbf k+(\pi,\pi)$.

### C. Programming exercises
7. Implement the Haldane model on the honeycomb lattice, and compute its phase diagram in the $(M/t_2,\phi)$ plane.
8. Compute the Hall conductance from the Kubo formula (sum over band pairs with velocity matrix elements), and compare with $C$.

### D. Numerical investigation
9. Add on-site disorder to a finite $L\times L$ QWZ flake, and compute the real-space Chern marker (Bianco–Resta). How strong must the disorder be to destroy the quantization?
10. Find the smallest FHS grid that gives the correct $C$ as a function of distance $|u-u_c|$ from a transition. Explain the result through the largest plaquette flux.

### E. Independent problem
11. **Corbino pumping.** Thread a flux $\Phi$ through a cylinder (twisted boundary condition $k_x\to k_x+2\pi\Phi/\Phi_0L$). Show that one flux quantum transfers $C$ electrons from one edge to the other (Laughlin's argument).
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1–5.4 for the QWZ model with an additional term $\epsilon\sin k_x\sin k_y\,\sigma_z$. Does the phase diagram change for small $\epsilon$?

### Level 2 — Independent investigation: higher Chern numbers
Construct a two-band model with $\mathbf d=(\mathrm{Re}\,f,\mathrm{Im}\,f,u+\cos k_x+\cos k_y)$ and $f=(\sin k_x+i\sin k_y)^2$. Compute its Chern numbers (expect $|C|=2$ phases), and verify two edge modes per edge.

### Level 3 — Research question: robustness of edge transport
*Hypothesis:* "In a QWZ strip with on-site disorder of strength $W$ smaller than the bulk gap, the two-terminal conductance at $E=0$ stays quantized at $|C|e^2/h$ for any length. Disorder beyond the gap first destroys the bulk gap and then the quantization."

Compute the conductance by recursive Green's functions or transfer matrices (SC-02) for strips of increasing length and disorder. Locate the breakdown of quantization, and compare it with the closing of the disorder-averaged mobility gap.
""")

md(r"""
## 11. References

### Foundational
1. K. von Klitzing, G. Dorda and M. Pepper, "New method for high-accuracy determination of the fine-structure constant based on quantized Hall resistance", *Phys. Rev. Lett.* **45**, 494 (1980).
2. D. J. Thouless, M. Kohmoto, M. P. Nightingale and M. den Nijs, "Quantized Hall conductance in a two-dimensional periodic potential", *Phys. Rev. Lett.* **49**, 405 (1982).
3. F. D. M. Haldane, "Model for a quantum Hall effect without Landau levels", *Phys. Rev. Lett.* **61**, 2015 (1988).
4. X.-L. Qi, Y.-S. Wu and S.-C. Zhang, "Topological quantization of the spin Hall effect in two-dimensional paramagnetic semiconductors", *Phys. Rev. B* **74**, 085308 (2006).
5. T. Fukui, Y. Hatsugai and H. Suzuki, "Chern numbers in discretized Brillouin zone", *J. Phys. Soc. Jpn.* **74**, 1674 (2005).
6. C.-Z. Chang et al., "Experimental observation of the quantum anomalous Hall effect in a magnetic topological insulator", *Science* **340**, 167 (2013).

### Further reading (optional)
7. J. K. Asbóth, L. Oroszlány and A. Pályi, *A Short Course on Topological Insulators*, Springer (2016), ch. 6.
8. G. Jotzu et al., "Experimental realization of the topological Haldane model with ultracold fermions", *Nature* **515**, 237 (2014).
""")

self_test_cell(B, r'''
checks["real problem: Hall resistance h/e^2 = 25812.807 Ohm, Chern integral = 1, 1 ppm temperature scales with the gap"] = abs(R_K - 25812.807) < 0.001 and all(abs(c - 1) < 1e-5 for c in c_num.values()) and abs(T_ppm[5.0] / T_ppm[0.5] / 10 - 1) < 0.05  # added: real-world
checks["SymPy: degree count C = 0, +1, -1, real-space hoppings"] = sym_ok
checks["FHS: integer, gauge invariant, correct on N >= 4 grids"] = fhs_ok
checks["direct curvature integral converges; matches plaquette flux"] = direct_ok
checks["phase diagram: jumps only at gap closings u = -2, 0, 2"] = pd_ok
checks["ribbon: one chiral mode per edge, opposite velocities; none in trivial phase"] = edge_ok
''')

OUTPUT = B.save("notebooks/07_advanced_quantum_models/ADV-04_chern_insulator.ipynb")
