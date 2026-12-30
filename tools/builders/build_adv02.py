"""Builder for ADV-02: Su-Schrieffer-Heeger model."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("ADV-02", "The Su–Schrieffer–Heeger Model: Winding Number and Topological Edge States", module=7, week=13)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Dimerized 1D chain (polyacetylene, photonic and cold-atom lattices) with alternating hoppings $v$, $w$"),
    ("Analytical methods", "Bloch Hamiltonian $\\mathbf d(k)\\cdot\\boldsymbol\\sigma$, chiral symmetry, winding number via the argument principle, exact zero-mode solution"),
    ("Numerical methods", "Bloch diagonalization, real-space diagonalization of periodic and open chains, discrete gauge-invariant winding number, finite-size analysis of edge-state splitting"),
    ("Prerequisites", "QM-08 (tight binding, Bloch theorem), SP-01 (Pauli matrices), ADV-01"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 10 s"),
], ["Dense Hermitian diagonalization", "Discrete phase winding", "Finite-size scaling"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** the Bloch Hamiltonian $h(k)=\mathbf d(k)\cdot\boldsymbol\sigma$ of the SSH chain and its bands $E=\pm|v+we^{ik}|$, and identify chiral (sublattice) symmetry.
2. **Compute** the winding number $\nu$ of $\mathbf d(k)$ around the origin, analytically (argument principle) and numerically (discrete, gauge-invariant), and show that it changes only when the gap closes at $v=w$.
3. **Demonstrate** the bulk–boundary correspondence: an open chain hosts $2\nu$ zero-energy edge states. Compare their profile and their exponentially small splitting with the exact solution.
4. **Explain** why the edge states are robust against perturbations that preserve chiral symmetry.
""")

md(r"""
## 2. Physical background

The SSH model was introduced to describe solitons in polyacetylene (Su, Schrieffer and Heeger, 1979). In this conjugated polymer, alternating single and double bonds give alternating hopping amplitudes. It is now the textbook example of a
**topological insulator** in one dimension. Two insulating phases with identical bulk spectra differ in a quantized integer, the winding number. At an interface between them there must be a state at zero energy, pinned there by symmetry.

SSH physics has been realized with cold atoms in optical superlattices (Atala et al., 2013, who measured the Zak phase), photonic waveguide arrays, mechanical metamaterials and electrical circuits. Its edge states are the 1D
ancestors of the chiral edge modes of Chern insulators (ADV-04).

**Questions investigated**

1. What distinguishes the phases $v<w$ and $v>w$ if their bulk band structures are identical?
2. How many zero modes does an open chain have, and how are they localized?
3. Which perturbations can, and which cannot, remove the edge states?
""")

md(r"""
## 3. Mathematical formulation

Unit cell $n$ contains sites $A_n$ and $B_n$:

$$
H=\sum_{n=1}^N\big(v\,|B_n\rangle\langle A_n|+\text{h.c.}\big)+\sum_{n=1}^{N-1}\big(w\,|A_{n+1}\rangle\langle B_n|+\text{h.c.}\big).
$$

With periodic boundaries the Bloch Hamiltonian in the basis $(A,B)$ is

$$
h(k)=\begin{pmatrix}0&v+we^{-ik}\\v+we^{ik}&0\end{pmatrix}=d_x\sigma_x+d_y\sigma_y,\qquad d_x=v+w\cos k,\ \ d_y=w\sin k.
$$

| Symbol | Meaning |
|---|---|
| $v$, $w$ | intra-cell and inter-cell hopping (real, $\geq0$) |
| $N$ | number of unit cells ($2N$ sites) |
| $\Gamma=\sigma_z$ | chiral (sublattice) operator, $\Gamma h\Gamma=-h$ |
""")

code(STANDARD_IMPORTS + r'''
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Bands and chiral symmetry

$h(k)^2=|\mathbf d|^2\mathbb 1$, so $E_\pm(k)=\pm|v+we^{ik}|=\pm\sqrt{v^2+w^2+2vw\cos k}$. The gap $2|v-w|$ at $k=\pi$ closes only at $v=w$. Since $h$ contains no $\sigma_z$, $\sigma_zh\sigma_z=-h$: the spectrum is symmetric about
$E=0$, and every zero-energy state can be chosen to live on one sublattice only.

### 4.2 Winding number

Chiral symmetry confines $\mathbf d(k)$ to the $d_xd_y$ plane. As $k$ runs over the Brillouin zone, $q(k)=d_x+id_y=v+we^{ik}$ traces a circle of radius $w$ centred at $v$. The winding number around the origin is

$$
\nu=\frac{1}{2\pi i}\oint\frac{dq}{q}=\frac{1}{2\pi i}\oint_{|z|=1}\frac{w\,dz}{v+wz}=\begin{cases}1,&w>v\\0,&w<v\end{cases}
$$

by the argument principle: count the zeros of $v+wz$ inside the unit circle. $\nu$ cannot change without $q$ passing through 0, i.e. without closing the gap.

### 4.3 Exact zero modes of the semi-infinite chain

For a zero-energy state on sublattice A, $H\psi=0$ requires $v\psi_{A,n}+w\psi_{A,n+1}=0$ on every B site. Hence

$$
\psi_{A,n}=\Big(-\frac vw\Big)^{n-1}\psi_{A,1},
$$

which is normalizable iff $v<w$. Its localization length is $\xi=1/\ln(w/v)$. A mirror-image state lives on sublattice B at the right end. In a finite chain the two hybridize and split by an amount $\propto(v/w)^N$.
""")

code(r'''
v, w, k = smp.symbols("v w k", positive=True)
z = smp.symbols("z")
h = smp.Matrix([[0, v + w * smp.exp(-smp.I * k)], [v + w * smp.exp(smp.I * k), 0]])
evals = [smp.simplify(e) for e in h.eigenvals()]
E2 = smp.simplify(smp.expand(smp.expand_complex((v + w * smp.exp(smp.I * k)) * (v + w * smp.exp(-smp.I * k)))))
sz = smp.Matrix([[1, 0], [0, -1]])
chiral = smp.simplify(sz * h * sz + h)
print("E(k)^2 =", E2, "  chiral symmetry sigma_z h sigma_z + h =", chiral.T)
# argument principle: zeros of v + w z inside |z| = 1
zero = smp.solve(v + w * z, z)[0]
print("zero of q(z) = v + w z at z =", zero, "-> inside the unit circle iff v < w")
# residue of w/(v + w z) at its pole: 1
res = smp.residue(w / (v + w * z), z, -v / w)
print("residue of q'/q at the zero:", res)
sym_ok = smp.simplify(E2 - (v**2 + w**2 + 2 * v * w * smp.cos(k))) == 0 and chiral == smp.zeros(2) and res == 1
assert sym_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 Real-space Hamiltonian and Bloch bands

**Algorithm.** Build the $2N\times2N$ matrix in the site order $A_1,B_1,A_2,B_2,\dots$: the off-diagonal entries alternate $v,w,v,w,\dots$. Periodic boundaries add $w$ between $B_N$ and $A_1$. The periodic chain's spectrum must equal
$\pm|v+we^{ik}|$ at $k=2\pi m/N$. Diagonalization is dense (`numpy.linalg.eigh`), as $2N\leq400$ here.
""")

code(r'''
def ssh_matrix(N, v, w, periodic=False, dv=None, dw=None):
    hop = np.empty(2 * N - 1)
    hop[0::2] = v if dv is None else v + dv
    hop[1::2] = w if dw is None else w + dw[: N - 1]
    H = np.diag(hop, 1) + np.diag(hop, -1)
    if periodic:
        H[0, -1] = H[-1, 0] = w
    return H


bloch_E = lambda k, v, w: np.abs(v + w * np.exp(1j * k))
bulk_dev = 0.0
for (vv, ww) in [(0.5, 1.0), (1.0, 1.0), (1.4, 0.6)]:
    N = 60
    E_pbc = np.linalg.eigvalsh(ssh_matrix(N, vv, ww, periodic=True))
    km = 2 * np.pi * np.arange(N) / N
    E_bl = np.sort(np.concatenate([bloch_E(km, vv, ww), -bloch_E(km, vv, ww)]))
    bulk_dev = max(bulk_dev, np.max(np.abs(E_pbc - E_bl)))
    sym = np.max(np.abs(E_pbc + E_pbc[::-1]))
    print(f"v = {vv}, w = {ww}: periodic chain vs Bloch bands max |dE| = {np.max(np.abs(E_pbc - E_bl)):.1e};  spectrum symmetry |E + E_mirror| = {sym:.1e};  "
          f"gap = {2 * np.min(np.abs(E_pbc)):.4f} (2|v-w| = {2 * abs(vv - ww):.4f})")
Gamma = np.diag(np.tile([1.0, -1.0], 30))
chiral_dev = np.max(np.abs(Gamma @ ssh_matrix(30, 0.5, 1.0) @ Gamma + ssh_matrix(30, 0.5, 1.0)))
print(f"chiral symmetry Gamma H Gamma = -H in real space: {chiral_dev:.1e}")
assert bulk_dev < 1e-12 and chiral_dev == 0
''')

md(r"""
### 5.2 Winding number: discrete and gauge invariant

**Algorithm.** On a grid $k_j=2\pi j/M$, compute $q_j=v+we^{ik_j}$ and sum the principal values of the phase increments: $\nu=\frac1{2\pi}\sum_j\arg(q_{j+1}/q_j)$. Each term is invariant under $q\to e^{i\chi}q$, and the
sum is an exact integer once each increment is below $\pi$. A Wilson-loop-type formula therefore gives integers even on coarse grids. The cross-check is the eigenvector form, the phase of $\langle A|u_-(k)\rangle^*\langle B|u_-(k)\rangle$, which is likewise
gauge-invariant.
""")

code(r'''
def winding_q(v, w, M):
    q = v + w * np.exp(2j * np.pi * np.arange(M + 1) / M)
    return np.sum(np.angle(q[1:] / q[:-1])) / (2 * np.pi)


def winding_vectors(v, w, M):
    """from the lower-band eigenvectors of the numerically diagonalized h(k)"""
    phases = []
    for kk in 2 * np.pi * np.arange(M + 1) / M:
        hk = np.array([[0, v + w * np.exp(-1j * kk)], [v + w * np.exp(1j * kk), 0]])
        _, U = np.linalg.eigh(hk)
        u = U[:, 0]
        phases.append(np.conj(u[0]) * u[1])           # gauge invariant: phase of q up to sign
    phases = np.array(phases)
    return np.sum(np.angle(phases[1:] / phases[:-1])) / (2 * np.pi)


ratios = np.linspace(0.1, 2.5, 25)
nu_q = np.array([winding_q(r, 1.0, 400) for r in ratios])
nu_v = np.array([winding_vectors(r, 1.0, 64) for r in ratios])
nu_coarse = np.array([winding_q(r, 1.0, 8) for r in ratios if abs(r - 1) > 0.15])
print("v/w :", np.round(ratios, 2))
print("nu  :", np.round(nu_q, 12))
print(f"eigenvector formula (M = 64) agrees: {np.allclose(nu_q, nu_v, atol=1e-10)};  coarse grid M = 8 (away from v = w) integers: {np.allclose(nu_coarse, np.round(nu_coarse), atol=1e-12)}")
wind_ok = np.allclose(nu_q[ratios < 0.99], 1, atol=1e-12) and np.allclose(nu_q[ratios > 1.01], 0, atol=1e-12) and np.allclose(nu_q, nu_v, atol=1e-10)
assert wind_ok
''')

md(r"""
### 5.3 Open chains: zero modes and bulk–boundary correspondence

**Algorithm.**
1. Diagonalize open chains with $N=60$ cells for $v/w\in[0,2]$.
2. Count states with $|E|<10^{-6}$ (zero modes), and compare the count with $2\nu$.
3. For $v/w=0.5$, compare the numerical edge state with the exact profile $(-v/w)^{n-1}$ on sublattice A.
4. Measure the splitting $\Delta E(N)$ of the two near-zero modes for $N=4,\dots,30$, and fit $\ln\Delta E$ against $N$.
""")

code(r'''
N_open = 60
rv = np.linspace(0.0, 2.0, 161)
spec_open = np.array([np.linalg.eigvalsh(ssh_matrix(N_open, r, 1.0)) for r in rv])
n_zero = np.sum(np.abs(spec_open) < 1e-6, axis=1)
nu_rv = np.array([winding_q(r, 1.0, 400) if abs(r - 1) > 1e-9 else np.nan for r in rv])
mask = np.abs(rv - 1) > 0.25                       # deep in either phase (finite-size splitting negligible)
bbc_ok = np.all(n_zero[mask] == 2 * np.round(nu_rv[mask]).astype(int))
print(f"zero modes (|E| < 1e-6) for N = {N_open}: v/w < 0.75 -> {set(n_zero[rv < 0.75])},  v/w > 1.25 -> {set(n_zero[rv > 1.25])};  2 nu matches: {bbc_ok}")

vr = 0.5
E_e, V_e = np.linalg.eigh(ssh_matrix(N_open, vr, 1.0))
i0 = np.argsort(np.abs(E_e))[:2]
left = (V_e[:, i0[0]] + V_e[:, i0[1]]) / np.sqrt(2)
right = (V_e[:, i0[0]] - V_e[:, i0[1]]) / np.sqrt(2)
if np.abs(left[0]) < np.abs(right[0]):
    left, right = right, left
psiA = left[0::2]
psiA = psiA * np.sign(psiA[0])
exact_A = (-vr)**np.arange(N_open)
exact_A /= np.linalg.norm(exact_A)
edge_dev = np.max(np.abs(psiA - exact_A))
weight_B_left = np.sum(left[1::2]**2)
print(f"v/w = {vr}: left edge state vs exact (-v/w)^(n-1) on A: max deviation {edge_dev:.1e};  weight on B sublattice {weight_B_left:.1e}")

Ns = np.arange(4, 31, 2)
splits = np.array([np.sort(np.abs(np.linalg.eigvalsh(ssh_matrix(N, vr, 1.0))))[1] * 2 for N in Ns])
slope = np.polyfit(Ns, np.log(splits), 1)[0]
print(f"splitting Delta E(N) for N = 4..30: {splits[[0, 4, 8, 13]]} ...;  d ln(Delta E)/dN = {slope:.6f} vs ln(v/w) = {np.log(vr):.6f}")
assert bbc_ok and edge_dev < 1e-10 and abs(slope - np.log(vr)) < 1e-3
''')

md(r"""
The open chain has exactly $2\nu$ zero modes: two in the topological phase ($v<w$), none in the trivial phase. The edge state agrees with the exact sublattice-polarized solution to machine precision. Its weight on
sublattice B is zero, as chiral symmetry demands. The hybridization splitting decays exactly as $(v/w)^N$, the overlap of two exponential tails across the chain.

### 5.4 Robustness: chiral-symmetric versus symmetry-breaking perturbations

**Algorithm.** For $N=60$ and $v/w=0.5$:
1. Add random hopping disorder ($\delta v_n,\delta w_n$ uniform in $[-0.3,0.3]$). This preserves chiral symmetry.
2. Separately, add a random on-site potential of the same strength, which breaks chiral symmetry.
3. Track the energies of the two edge modes over 200 realizations.
""")

code(r'''
rng = np.random.default_rng(1979)
Eh, Eo = [], []
for _ in range(200):
    dv = 0.3 * (2 * rng.random(N_open) - 1); dw = 0.3 * (2 * rng.random(N_open) - 1)
    Hh = ssh_matrix(N_open, vr, 1.0, dv=dv, dw=dw)
    Eh.append(np.sort(np.abs(np.linalg.eigvalsh(Hh)))[:2].max())
    Ho = ssh_matrix(N_open, vr, 1.0) + np.diag(0.3 * (2 * rng.random(2 * N_open) - 1))
    Eo.append(np.sort(np.abs(np.linalg.eigvalsh(Ho)))[:2].max())
Eh, Eo = np.array(Eh), np.array(Eo)
print(f"hopping disorder (chiral): max |E_edge| over 200 samples = {Eh.max():.1e}")
print(f"on-site disorder (breaks chiral): median |E_edge| = {np.median(Eo):.2e}, max = {Eo.max():.2e}")
robust_ok = Eh.max() < 1e-8 and np.median(Eo) > 1e-3
assert robust_ok
''')

md(r"""
Hopping disorder leaves the edge modes at zero energy (up to the exponentially small $(v/w)^N$ splitting), because chiral symmetry still pins them. An on-site potential shifts them by an amount comparable to the
local potential. They remain in the gap and localized, but are no longer protected at $E=0$. **The protection is symmetry-based:** the winding number is defined only for chiral-symmetric Hamiltonians.

## 6. Comparison of numerical methods

| Approach | Quantity | Result | Comment |
|---|---|---|---|
| Bloch analytics | $E_\pm(k)$, gap $2|v-w|$ | exact | bulk only |
| periodic chain (real space) | spectrum | equals Bloch to $10^{-14}$ | check of the lattice construction |
| discrete winding (q phase) | $\nu$ | integer even for $M=8$ | gauge invariant |
| eigenvector winding | $\nu$ | identical | works for numerically obtained states |
| open chain | edge modes | $2\nu$, profile exact, splitting $\propto(v/w)^N$ | bulk–boundary correspondence |
""")

code(r'''
print(f"bulk {bulk_dev:.1e} | winding integers: {wind_ok} | edge profile {edge_dev:.1e} | splitting slope {slope:.5f} vs {np.log(vr):.5f}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
kk = np.linspace(-np.pi, np.pi, 400)
ax = axs[0, 0]
for (vv, ww, c) in [(0.5, 1.0, "C0"), (1.0, 1.0, "k"), (1.5, 1.0, "C3")]:
    ax.plot(kk, bloch_E(kk, vv, ww), color=c, label=f"v/w = {vv}")
    ax.plot(kk, -bloch_E(kk, vv, ww), color=c)
ax.set_xlabel("k"); ax.set_ylabel("E / w"); ax.legend(fontsize=8); ax.set_title("Bulk bands: identical for v/w and w/v")

ax = axs[0, 1]
th = np.linspace(0, 2 * np.pi, 300)
for (vv, c) in [(0.5, "C0"), (1.0, "k"), (1.5, "C3")]:
    q = vv + np.exp(1j * th)
    ax.plot(q.real, q.imag, color=c, label=fr"v/w = {vv}: $\nu$ = {round(abs(winding_q(vv, 1.0, 400))) if vv != 1.0 else 'undefined'}")
ax.plot(0, 0, "k*", ms=12)
ax.set_aspect("equal"); ax.set_xlabel(r"$d_x$"); ax.set_ylabel(r"$d_y$"); ax.legend(fontsize=8, loc="lower left")
ax.set_title(r"$\mathbf{d}(k)$ loops: winding around the origin")

ax = axs[1, 0]
for j in range(spec_open.shape[1]):
    ax.plot(rv, spec_open[:, j], color="gray", lw=0.5)
zm = np.abs(spec_open) < 1e-3
ax.plot(np.repeat(rv[:, None], spec_open.shape[1], 1)[zm], spec_open[zm], "r.", ms=3, label="|E| < 1e-3 (edge modes)")
ax.axvline(1, color="k", ls=":")
ax.set_xlabel("v / w"); ax.set_ylabel("E / w"); ax.legend(fontsize=8); ax.set_title(f"Open chain (N = {N_open} cells): zero modes for v < w")

ax = axs[1, 1]
cells = np.arange(1, N_open + 1)
ax.semilogy(cells, left[0::2]**2 + 1e-34, "C0o", ms=4, label="left edge state, sublattice A")
ax.semilogy(cells, exact_A**2, "k-", lw=1, label=r"exact $(v/w)^{2(n-1)}$")
ax.semilogy(cells, right[1::2]**2 + 1e-34, "C3s", ms=4, label="right edge state, sublattice B")
ax.set_ylim(1e-26, 2); ax.set_xlabel("unit cell n"); ax.set_ylabel(r"$|\psi|^2$"); ax.legend(fontsize=8)
ax.set_title(f"Edge states for v/w = {vr} (localization length {1 / np.log(1 / vr):.2f} cells)")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(v_over_w=0.5, N=30, onsite=0.0):
    H = ssh_matrix(N, v_over_w, 1.0) + np.diag(onsite * np.tile([1.0, -1.0], N))
    E = np.linalg.eigvalsh(H)
    print(f"v/w = {v_over_w}, N = {N}, staggered on-site {onsite}: winding nu = {winding_q(v_over_w, 1.0, 400):.0f}, "
          f"two smallest |E| = {np.sort(np.abs(E))[:2]}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, v_over_w=widgets.FloatSlider(value=0.5, min=0.0, max=2.0, step=0.05), N=widgets.IntSlider(value=30, min=4, max=100),
                     onsite=widgets.FloatSlider(value=0.0, min=0.0, max=0.5, step=0.05))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: edge states under your control

An open SSH chain with intracell hopping $v$, intercell hopping $w$, random bond disorder and a staggered on-site energy $\pm m$. The two states closest to zero energy are drawn. Parameters: $v$, $w$, number of cells, bond disorder and $m$.

**Experiments:** (1) Move $v$ through $w$: when do the zero modes appear? (2) In the topological phase, shorten the chain. How does the splitting depend on the length? (3) Add bond disorder, then the staggered energy. Which one moves the edge states away from zero, and which symmetry explains this?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_ssh(v=0.5, w=1.0, cells=20, bond_disorder=0.0, stagger=0.0):
    from scipy.linalg import eigh_tridiagonal
    noise = np.random.default_rng(1).uniform(-0.5, 0.5, 2 * cells - 1)
    def chain(vv):
        hop = np.where(np.arange(2 * cells - 1) % 2 == 0, vv, w) + bond_disorder * noise
        return eigh_tridiagonal(stagger * (-1.0) ** np.arange(2 * cells), hop)
    vs = np.linspace(0, 2, 60); spec = np.array([chain(x)[0] for x in vs]); e, u = chain(v)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(vs, spec, color="C0", lw=0.6); ax[0].axvline(v, color="r", lw=0.8); ax[0].axvline(w, color="k", ls=":")
    ax[0].set(xlabel="$v$ (dotted: $v=w$)", ylabel="$E$", title="spectrum of the open chain")
    for i, c in zip(np.argsort(np.abs(e))[:2], ("C1", "C2")):
        ax[1].plot(u[:, i] ** 2, "o-", ms=3, lw=0.8, color=c, label=f"$E={e[i]:.2e}$")
    ax[1].set(xlabel="site", ylabel="$|\\psi|^2$", title="the two states nearest to $E=0$"); ax[1].legend(); plt.tight_layout(); plt.show()
    near = np.argsort(np.abs(e))[:2]; edge = np.sum(u[:4, near] ** 2) + np.sum(u[-4:, near] ** 2)
    print(f"bulk gap 2|v-w| = {2 * abs(v - w):.3f}; smallest |E| = {np.abs(e).min():.2e}; weight of the two states on the outer four sites at each end: {edge / 2:.3f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_ssh, v=widgets.FloatSlider(value=0.5, min=0.0, max=2.0, step=0.05, continuous_update=False),
                     w=widgets.FloatSlider(value=1.0, min=0.1, max=2.0, step=0.05, continuous_update=False),
                     cells=widgets.IntSlider(value=20, min=4, max=60, step=1, continuous_update=False),
                     bond_disorder=widgets.FloatSlider(value=0.0, min=0.0, max=1.5, step=0.05, continuous_update=False),
                     stagger=widgets.FloatSlider(value=0.0, min=0.0, max=1.0, step=0.05, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_ssh()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Topology is invisible in the bulk spectrum.** The phases $v<w$ and $v>w$ have identical bands; only the *eigenvectors* differ. The loop $\mathbf d(k)$ encircles the origin in one phase and not in the other. Which phase is
"topological" depends on how the chain is cut into unit cells: only the boundary breaks the tie, which is why edges matter.

**Bulk–boundary correspondence.** Where a $\nu=1$ region meets a $\nu=0$ region (or vacuum), the winding must change. A change of $\nu$ requires a gap closing, so a zero-energy state is bound at the interface. In polyacetylene this
is the domain-wall soliton, carrying charge $\pm e$ with spin 0 or charge 0 with spin 1/2, a famous example of charge fractionalization.

**Symmetry protection.** Zero modes survive any perturbation that respects chiral symmetry and keeps the bulk gap open: hopping disorder, bond-length fluctuations, smooth deformations. A sublattice-dependent potential
breaks the symmetry, and with it the quantization. This is the logic of the periodic table of topological insulators (Altland–Zirnbauer classes).
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: solitons in polyacetylene

**Problem.** The SSH model was invented for a plastic: *trans*-polyacetylene, (CH)$_x$. Undoped, it is a semiconductor with an optical gap of about 1.4–1.8 eV. Light doping creates a new absorption band in the *middle* of the gap. Explain it, and compute the energy needed to create the defect.

**Model (Su, Schrieffer and Heeger, 1979).** The atom positions $u_n$ change the hopping: $t_{n,n+1}=t_0-\alpha(u_{n+1}-u_n)$, at the elastic cost $\tfrac K2\sum(u_{n+1}-u_n)^2$. The parameters are $t_0=2.5$ eV, $\alpha=4.1$ eV/Å and $K=21$ eV/Å$^2$.
1. Minimize the total energy of a perfectly dimerized ring, $u_n=(-1)^nu_0$. This gives $u_0$ and the gap.
2. A ring with an *odd* number of atoms must contain a domain wall, $u_n=(-1)^nu_0\tanh[(n-n_0)/\xi]$. Minimize over $\xi$.
3. The creation energy is the difference from a perfect chain of the same length (interpolated between even rings). The continuum theory predicts $2\Delta/\pi$, with $2\Delta$ the gap.
""")

code(r'''
from scipy.optimize import minimize_scalar

t0_pa, al_pa, K_pa = 2.5, 4.1, 21.0                                         # eV, eV/A, eV/A^2

def ring_energy(u_disp, full=False):
    """Total energy (eV) of a (CH) ring with displacements u_disp (A), one pi electron per atom."""
    nat = len(u_disp); du_ = np.roll(u_disp, -1) - u_disp; hop = t0_pa - al_pa * du_
    Hring = np.zeros((nat, nat)); idx = np.arange(nat)
    Hring[idx, (idx + 1) % nat] = -hop; Hring[(idx + 1) % nat, idx] = -hop
    occ = np.zeros(nat); occ[: nat // 2] = 2
    if nat % 2:
        occ[nat // 2] = 1                                                   # the unpaired electron of an odd ring
    if full:
        ev_, vec_ = np.linalg.eigh(Hring)
        return occ @ ev_ + K_pa / 2 * np.sum(du_**2), ev_, vec_
    return occ @ np.linalg.eigvalsh(Hring) + K_pa / 2 * np.sum(du_**2)

nat_e = 202                                                                 # N = 4n + 2: closed shell
dimer = lambda nat, u0: u0 * (-1.0) ** np.arange(nat)
opt_u = minimize_scalar(lambda q: ring_energy(dimer(nat_e, q)), bounds=(0.005, 0.1), method="bounded", options=dict(xatol=1e-7))
u0_pa = opt_u.x
ev_dim = ring_energy(dimer(nat_e, u0_pa), full=True)[1]
gap_pa = ev_dim[nat_e // 2] - ev_dim[nat_e // 2 - 1]
print(f"dimerization u0 = {u0_pa:.4f} A, gap = {gap_pa:.3f} eV (8 alpha u0 = {8 * al_pa * u0_pa:.3f} eV)")
print(f"energy gained by dimerization: {(ring_energy(np.zeros(nat_e)) - opt_u.fun) / nat_e * 1e3:.2f} meV per atom")

nat_o = nat_e - 1
wall = lambda xi: u0_pa * (-1.0) ** np.arange(nat_o) * np.tanh((np.arange(nat_o) - nat_o // 2) / xi)
opt_xi = minimize_scalar(lambda q: ring_energy(wall(q)), bounds=(1.0, 20.0), method="bounded", options=dict(xatol=1e-4))
xi_pa = opt_xi.x
e_perfect = opt_u.fun * nat_o / nat_e
E_soliton = opt_xi.fun - e_perfect
_, ev_sol, vec_sol = ring_energy(wall(xi_pa), full=True)
mid_pa = nat_o // 2; dens_pa = vec_sol[:, mid_pa] ** 2
odd_share = min(dens_pa[::2].sum(), dens_pa[1::2].sum())
print(f"soliton: half-width xi = {xi_pa:.2f} atoms, creation energy {E_soliton:.3f} eV (continuum theory 2 Delta/pi = {gap_pa / np.pi:.3f} eV)")
print(f"mid-gap level at {ev_sol[mid_pa]:+.4f} eV; neighbours at {ev_sol[mid_pa - 1]:+.3f} and {ev_sol[mid_pa + 1]:+.3f} eV; weight on the minority sublattice {odd_share:.1e}")
fig_pa, ax_pa = plt.subplots(1, 2, figsize=(11, 3.6)); site_pa = np.arange(nat_o) - mid_pa
ax_pa[0].plot(site_pa, (-1.0) ** np.arange(nat_o) * wall(xi_pa), label="$(-1)^nu_n$ (A)"); ax_pa[0].plot(site_pa, dens_pa, label="mid-gap state $|\\psi_n|^2$"); ax_pa[0].set(xlabel="atom", xlim=(-40, 40)); ax_pa[0].legend()
xi_scan = np.linspace(2, 16, 25); ax_pa[1].plot(xi_scan, [ring_energy(wall(q)) - e_perfect for q in xi_scan]); ax_pa[1].plot(xi_pa, E_soliton, "ro")
ax_pa[1].set(xlabel="wall half-width $\\xi$ (atoms)", ylabel="creation energy (eV)"); plt.tight_layout(); plt.show()
''')

md(r"""
**Conclusion.** The dimerization ($u_0=0.04$ Å) opens a gap of 1.31 eV, at the lower end of the measured range. A domain wall between the two dimerization patterns costs only 0.41 eV, less than half of the gap: it is cheaper to create a soliton than to put an extra electron into the conduction band. Dopant electrons or holes therefore enter solitons, whose level lies exactly in the middle of the gap, and this produces the mid-gap absorption.
The state is spread over about 15 atoms and lives on one sublattice only, like the edge states of §5.3; it is the same topological zero mode, bound to a wall instead of an end. A neutral soliton has spin ½ but no charge, and a charged one has charge $\pm e$ but no spin. The model neglects electron–electron repulsion and the coupling between chains, which change the numbers but not this counting.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why must the zero-energy states of a chiral-symmetric Hamiltonian live on one sublattice?
2. Why does the winding number of the trivial phase become 1 if one redefines the unit cell as $(B_n,A_{n+1})$?
3. Why do the edge states split by $(v/w)^N$ rather than, say, $1/N$?

### B. Guided mathematical exercises
4. Derive $\psi_{A,n}\propto(-v/w)^{n-1}$ and its normalization for a semi-infinite chain.
5. Show that the polarization (Zak phase, ADV-03) equals $\pi\nu$ modulo $2\pi$.
6. Find the exact energies of the two edge modes of a finite chain from the characteristic polynomial for $N=2,3$.

### C. Programming exercises
7. Build a chain with a domain wall ($v<w$ on the left, $v>w$ on the right) and locate the bound zero mode.
8. Add next-nearest-neighbour hopping $t_2$ (which breaks chiral symmetry). Plot the edge-mode energies against $t_2$.

### D. Numerical investigation
9. Compute the winding number of the disordered chain using the real-space formula $\nu=\frac1N\mathrm{Tr}(\Gamma Q[X,Q])$, with $Q$ the flat-band projector. Map it against disorder strength.
10. Study the transmission through an SSH chain (SC-02 transfer matrices) at $E=0$ in both phases. Relate the decay with $N$ to the edge-state localization length.

### E. Independent problem
11. **Polyacetylene solitons.** Use a smooth domain wall $v_n,w_n=t_0\mp\delta\tanh(n/\ell)$. Compute the bound-state energy and the charge density around the soliton, and verify the charge $\pm e/2$ per spin species.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.3 for $v/w=0.8$ and $0.95$. How large must $N$ be for the edge modes to be at $|E|<10^{-6}$?

### Level 2 — Independent investigation: extended SSH
Add a third-neighbour hopping $w_2$ between $B_n$ and $A_{n+2}$. Compute the phase diagram in $(v,w,w_2)$ with winding numbers 0, 1, 2, and verify that open chains host $2|\nu|$ zero modes.

### Level 3 — Research question: disorder robustness of edge states
*Hypothesis:* "For chiral-symmetric hopping disorder, the zero modes persist until the disorder closes the mobility gap, and the transition coincides with a divergence of the zero-energy localization length, where
the disorder-averaged winding number changes from 1 to 0 (topological Anderson transition)."

Compute the real-space winding number and the zero-energy Lyapunov exponent (ADV-01 transfer matrices) as functions of disorder strength. Test whether they jump at the same point, and compare with Mondragon-Shem et al. (2014).
""")

md(r"""
## 11. References

### Foundational
1. W. P. Su, J. R. Schrieffer and A. J. Heeger, "Solitons in polyacetylene", *Phys. Rev. Lett.* **42**, 1698 (1979).
2. J. K. Asbóth, L. Oroszlány and A. Pályi, *A Short Course on Topological Insulators*, Lecture Notes in Physics **919**, Springer (2016), ch. 1.
3. A. Altland and M. R. Zirnbauer, "Nonstandard symmetry classes in mesoscopic normal-superconducting hybrid structures", *Phys. Rev. B* **55**, 1142 (1997).
4. M. Atala et al., "Direct measurement of the Zak phase in topological Bloch bands", *Nat. Phys.* **9**, 795 (2013).

### Further reading (optional)
5. I. Mondragon-Shem, T. L. Hughes, J. Song and E. Prodan, "Topological criticality in the chiral-symmetric AIII class at strong disorder", *Phys. Rev. Lett.* **113**, 046802 (2014).
6. B. A. Bernevig and T. L. Hughes, *Topological Insulators and Topological Superconductors*, Princeton University Press (2013).
""")

self_test_cell(B, r'''
checks["real problem: polyacetylene soliton (mid-gap level, one sublattice, energy near 2 Delta/pi)"] = abs(ev_sol[mid_pa]) < 0.01 and odd_share < 1e-3 and abs(E_soliton / (gap_pa / np.pi) - 1) < 0.1 and 5 < xi_pa < 10  # added: real-world
checks["SymPy: bands, chiral symmetry, argument principle"] = sym_ok
checks["periodic chain equals Bloch bands"] = bulk_dev < 1e-12
checks["chiral symmetry in real space"] = chiral_dev == 0
checks["winding number 1 (v<w) / 0 (v>w), two methods"] = wind_ok
checks["bulk-boundary correspondence: 2 nu zero modes"] = bbc_ok
checks["edge state equals exact (-v/w)^(n-1)"] = edge_dev < 1e-10
checks["edge splitting ~ (v/w)^N"] = abs(slope - np.log(vr)) < 1e-3
checks["robust to chiral disorder, not to on-site disorder"] = robust_ok
''')

OUTPUT = B.save("notebooks/07_advanced_quantum_models/ADV-02_ssh_model.ipynb")
