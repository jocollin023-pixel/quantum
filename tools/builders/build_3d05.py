"""Builder for 3D-05: Zeeman Effect."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("3D-05", "The Zeeman Effect: from Anomalous Zeeman to Paschen–Back in Hydrogen n = 2", module=3, week=9)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Hydrogen $n=2$ manifold with fine structure in a static magnetic field"),
    ("Analytical methods", "Fine structure (Dirac formula to order $\\alpha^2$), Landé $g_J$, weak-field and strong-field perturbation theory, closed-form $2\\times2$ blocks, Wigner–Eckart line strengths"),
    ("Numerical methods", "Exact diagonalization of $H_\\text{FS}+H_Z$ in the 8-dimensional $n=2$ space built with Kronecker products, symmetry-block decomposition"),
    ("Prerequisites", "3D-03 (hydrogen), SP-02 (angular-momentum addition)"),
    ("Packages", "`numpy`, `scipy` (`linalg`, `constants`), `matplotlib`, `sympy` (`physics.quantum.cg`); optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 10 s"),
], ["Kronecker products", "Exact diagonalization", "Degenerate perturbation theory", "Line strengths"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Distinguish** the normal (orbital) and anomalous (spin) Zeeman effects, and explain the role of $g_s\approx2$.
2. **Build** the fine-structure and Zeeman Hamiltonians in the 8-dimensional $n=2$ space, and diagonalize them exactly for any field.
3. **Derive and verify** the Landé factors $g_J$ (weak field) and the Paschen–Back slopes $m_\ell+g_sm_s$ (strong field).
4. **Follow** the crossover between the regimes with closed-form $2\times2$ blocks, and identify the conserved quantum numbers.
5. **Predict** the Zeeman pattern of the Lyman-$\alpha$ line, with relative intensities from Clebsch–Gordan coefficients.
""")

md(r"""
## 2. Physical background

Zeeman's discovery (1896) that spectral lines split in a magnetic field, and Lorentz's classical explanation of the "normal" triplet, earned the 1902 Nobel Prize. Most atoms, however,
show the **anomalous** Zeeman effect, with more lines and unequal spacings. It remained a puzzle until the electron spin with $g_s\approx2$ was introduced (Uhlenbeck and Goudsmit, 1925). In
strong fields, the pattern simplifies again into a normal-like triplet (Paschen and Back, 1912). Spin and orbit then decouple and precess independently about $\mathbf B$.

These regimes illustrate a general principle: **the good quantum numbers are set by the dominant interaction**. In weak fields, $j$ and $m_j$ are good. In strong fields, $m_\ell$ and $m_s$ are good. In between,
only $m_j$ (and here $\ell$) survive. The Zeeman effect underlies stellar magnetometry, atomic-clock field calibration, and magneto-optical trapping.

**Questions investigated**

1. How do the $n=2$ levels move with the field, from weak to strong?
2. What are the slopes in each regime, and how are the crossovers described?
3. What does the Lyman-$\alpha$ line look like in a weak field?
""")

md(r"""
## 3. Mathematical formulation

$$
H=H_\text{FS}+H_Z,\qquad H_Z=\mu_BB\,(L_z+g_sS_z),
$$

with $H_\text{FS}$ the fine-structure Hamiltonian (relativistic kinetic energy, spin–orbit and Darwin terms). To order $\alpha^2$ it depends only on $n$ and $j$ (Dirac):

$$
E_{nj}=-\frac{1}{2n^2}\Big[1+\frac{\alpha^2}{n^2}\Big(\frac{n}{j+\frac12}-\frac34\Big)\Big]\ \text{Ha},\qquad
\Delta\equiv E_{2,3/2}-E_{2,1/2}=\frac{\alpha^2}{32}\ \text{Ha}.
$$

Basis: $|\ell\,m_\ell\,m_s\rangle$ with $\ell=0$ (2 states) and $\ell=1$ (6 states). We measure energies from $E_{2,1/2}$ in units of $\Delta$ and fields in the dimensionless form $b=\mu_BB/\Delta$.
The Lamb shift (which lifts $2s_{1/2}$ above $2p_{1/2}$ by 1.06 GHz) and hyperfine structure are neglected.

| Symbol | Meaning | Value |
|---|---|---|
| $\Delta$ | $2p$ fine-structure splitting | $\alpha^2/32$ Ha $=10.9$ GHz $=45.3\ \mu$eV |
| $g_s$ | electron spin $g$-factor | 2.00231930436 (CODATA) |
| $b=\mu_BB/\Delta$ | reduced field | $b=1$ at $B\approx0.78$ T |
""")

code(STANDARD_IMPORTS + r'''
from fractions import Fraction
from scipy.linalg import block_diag
from sympy.physics.quantum.cg import CG

ALPHA = constants.fine_structure
GS = -constants.physical_constants["electron g factor"][0]
HARTREE_EV = constants.physical_constants["Hartree energy in eV"][0]
MU_B_EV = constants.physical_constants["Bohr magneton in eV/T"][0]
DELTA_HA = ALPHA**2 / 32
DELTA_EV = DELTA_HA * HARTREE_EV
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
print(f"alpha = {ALPHA:.10f}, g_s = {GS:.11f}")
print(f"Delta = alpha^2/32 = {DELTA_HA:.6e} Ha = {DELTA_EV * 1e6:.3f} micro-eV = {DELTA_EV * constants.e / constants.h / 1e9:.4f} GHz;  b = 1 at B = {DELTA_EV / MU_B_EV:.4f} T")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Fine structure as an operator in the $n=2$ space

For $\ell=1$, $\mathbf L\cdot\mathbf S=\tfrac12$ ($j=\tfrac32$) or $-1$ ($j=\tfrac12$), so an operator with eigenvalues $E_{1/2}=0$ and $E_{3/2}=\Delta$ is $H_\text{FS}^{(p)}=\frac{\Delta}{3/2}(\mathbf L\cdot\mathbf S+1)$. For $\ell=0$, $j=\frac12$ and $H_\text{FS}^{(s)}=0$, which is the Dirac degeneracy of $2s_{1/2}$ and $2p_{1/2}$.

### 4.2 Weak field: Landé factor

For $\mu_BB\ll\Delta$, first-order perturbation theory within each $|j\,m_j\rangle$ multiplet gives $E=E_j+g_J\mu_BBm_j$. By the projection theorem,

$$
g_J=\frac{j(j+1)-s(s+1)+\ell(\ell+1)}{2j(j+1)}+g_s\,\frac{j(j+1)+s(s+1)-\ell(\ell+1)}{2j(j+1)}.
$$

With $g_s=2$: $g(2s_{1/2})=2$, $g(2p_{1/2})=\frac23$, $g(2p_{3/2})=\frac43$.

### 4.3 Strong field: Paschen–Back

For $\mu_BB\gg\Delta$, $H_Z$ is diagonal in $|\ell m_\ell m_s\rangle$, and $E\approx\mu_BB(m_\ell+g_sm_s)+\langle\ell m_\ell m_s|H_\text{FS}|\ell m_\ell m_s\rangle$, with $\langle\mathbf L\cdot\mathbf S\rangle=m_\ell m_s$. With $g_s=2$, the slopes are $0,\pm1,\pm2$.

### 4.4 Crossover

$H$ commutes with $\mathbf L^2$ and $J_z=L_z+S_z$. The 8 states decompose into blocks by $(\ell,m_j)$:

* $\ell=0$, $m_j=\pm\frac12$: $E=\pm\frac{g_s}{2}\mu_BB$.
* $\ell=1$, $m_j=\pm\frac32$ (stretched states $|1,\pm1,\pm\frac12\rangle$): $E=\Delta\pm\mu_BB(1+\frac{g_s}{2})$, exactly linear.
* $\ell=1$, $m_j=\pm\frac12$: two $2\times2$ blocks, whose eigenvalues are the roots of a quadratic. These Breit–Rabi-type formulas interpolate between the regimes.
""")

code(r'''
b_s, gs_s = smp.symbols("b g_s", real=True)
half = smp.Rational(1, 2)
# l = 1 block with m_j = +1/2 in the basis |m_l=1, m_s=-1/2>, |m_l=0, m_s=+1/2>; L.S matrix elements from ladder operators
LS_block = smp.Matrix([[-half, smp.sqrt(2) / 2], [smp.sqrt(2) / 2, 0]])
Hblk = smp.Rational(2, 3) * (LS_block + smp.eye(2)) + b_s * smp.diag(1 - gs_s / 2, gs_s / 2)
eig_sym = [smp.simplify(e) for e in Hblk.eigenvals().keys()]
print("closed-form eigenvalues of the (l=1, m_j=+1/2) block:")
for e in eig_sym:
    print("   ", e)
weak = [smp.simplify(smp.diff(e, b_s).subs(b_s, 0).subs(gs_s, 2)) for e in eig_sym]
print("weak-field slopes (g_s = 2):", weak, "-> expected g_J m_J = 1/3 (p1/2) and 2/3 (p3/2)")


def g_lande(j, l, s=0.5, gs=GS):
    return (j * (j + 1) - s * (s + 1) + l * (l + 1)) / (2 * j * (j + 1)) + gs * (j * (j + 1) + s * (s + 1) - l * (l + 1)) / (2 * j * (j + 1))


print(f"Lande factors (g_s = 2): s1/2 {g_lande(0.5, 0, gs=2):.4f}, p1/2 {g_lande(0.5, 1, gs=2):.4f}, p3/2 {g_lande(1.5, 1, gs=2):.4f}")
assert sorted(weak) == [smp.Rational(1, 3), smp.Rational(2, 3)]
''')

md(r"""
## 5. Numerical methods

### 5.1 The Hamiltonian in the 8-dimensional space

**Algorithm.** Build $\mathbf L$ ($\ell=1$) and $\mathbf S$ ($s=\frac12$) matrices from ladder operators (SP-02). On the $p$ block, $\mathbf L\cdot\mathbf S=\sum_iL_i\otimes S_i$, $L_z\to L_z\otimes\mathbb 1$ and $S_z\to\mathbb 1\otimes S_z$. Assemble
$H(b)=H_\text{FS}+b(L_z+g_sS_z)$ as a block-diagonal matrix ($s$ block ⊕ $p$ block), and diagonalize it with `eigh` for each field.
""")

code(r'''
def jmats(j):
    m = np.arange(j, -j - 1, -1)
    jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1).astype(complex)
    return (jp + jp.T) / 2, (jp - jp.T) / 2j, np.diag(m).astype(complex)


Lx, Ly, Lz = jmats(1)
Sx, Sy, Sz = jmats(0.5)
I2, I3 = np.eye(2), np.eye(3)
LS_p = np.kron(Lx, Sx) + np.kron(Ly, Sy) + np.kron(Lz, Sz)
H_FS = block_diag(np.zeros((2, 2)), (LS_p + np.eye(6)) / 1.5)
LZ = block_diag(np.zeros((2, 2)), np.kron(Lz, I2))
SZ = block_diag(Sz, np.kron(I3, Sz))
JZ = LZ + SZ
basis = [(0, 0, 0.5), (0, 0, -0.5)] + [(1, ml, ms) for ml in (1, 0, -1) for ms in (0.5, -0.5)]


def H_total(b, gs=GS):
    return H_FS + b * (LZ + gs * SZ)


herm = max(np.abs(H_total(b) - H_total(b).conj().T).max() for b in (0, 0.7, 5))
comm_jz = max(np.abs(H_total(b) @ JZ - JZ @ H_total(b)).max() for b in (0.3, 2.0))
ev0, counts0 = np.unique(np.round(np.linalg.eigvalsh(H_total(0.0)), 12), return_counts=True)
traces = [np.trace(H_total(b)).real for b in (0, 0.5, 3, 50)]
print(f"Hermitian: {herm:.0e};  [H, J_z] = {comm_jz:.1e};  zero-field levels {ev0} with degeneracies {counts0}")
print(f"trace of H for b = 0, 0.5, 3, 50: {np.round(traces, 12)} (constant: H_Z is traceless)")
assert herm == 0 and comm_jz < 1e-14 and list(counts0) == [4, 4] and np.ptp(traces) < 1e-12
''')

md(r"""
At zero field there are two 4-fold levels: $2s_{1/2}+2p_{1/2}$ at $0$ and $2p_{3/2}$ at $\Delta$. The trace is field independent because $L_z$ and $S_z$ are traceless, and $J_z$ commutes with $H$ for all fields.

### 5.2 Weak-field slopes
""")

code(r'''
def degenerate_pt_slopes():
    """Eigenvalues of P (Lz + g_s Sz) P within each (l, j) multiplet at b = 0."""
    out = []
    E0, V0 = np.linalg.eigh(H_FS)
    L2 = block_diag(np.zeros((2, 2)), 2 * np.eye(6))
    for E in (0.0, 1.0):
        P = V0[:, np.isclose(E0, E)]
        for lval in (0, 2):
            Pl = P @ P.conj().T @ np.diag(np.isclose(np.diag(L2), lval).astype(float))
            U, sv, _ = np.linalg.svd(Pl)
            Q = U[:, sv > 0.5]
            if Q.shape[1]:
                out += list(np.linalg.eigvalsh(Q.conj().T @ (LZ + GS * SZ) @ Q))
    return np.sort(out)


pred_weak = np.sort([g_lande(0.5, 0) * m for m in (0.5, -0.5)] + [g_lande(0.5, 1) * m for m in (0.5, -0.5)]
                    + [g_lande(1.5, 1) * m for m in (1.5, 0.5, -0.5, -1.5)])
slopes_pt = degenerate_pt_slopes()
b_small = 1e-5
E_small = np.linalg.eigvalsh(H_total(b_small))
E_pred = np.sort(np.concatenate([np.zeros(4) + b_small * np.array([g_lande(0.5, 0) * 0.5, -g_lande(0.5, 0) * 0.5, g_lande(0.5, 1) * 0.5, -g_lande(0.5, 1) * 0.5]),
                                 1.0 + b_small * g_lande(1.5, 1) * np.array([1.5, 0.5, -0.5, -1.5])]))
weak_dev = np.abs(np.sort(E_small) - E_pred).max() / b_small
print("predicted weak-field slopes g_J m_J:", np.round(pred_weak, 6))
print("numerical degenerate-PT slopes     :", np.round(slopes_pt, 6))
print(f"exact diagonalization at b = 1e-5 vs E_j + b g_J m_J: max deviation / b = {weak_dev:.1e}")
assert np.abs(slopes_pt - pred_weak).max() < 1e-12 and weak_dev < 1e-4
''')

md(r"""
### 5.3 Strong field: Paschen–Back
""")

code(r'''
def paschen_back(b, gs=GS):
    vals = []
    for (l, ml, ms) in basis:
        fs = 0.0 if l == 0 else (ml * ms + 1) / 1.5
        vals.append(b * (ml + gs * ms) + fs)
    return np.sort(vals)


pb_dev = {}
for b in (10.0, 100.0, 1000.0):
    pb_dev[b] = np.abs(np.linalg.eigvalsh(H_total(b)) - paschen_back(b)).max()
    print(f"b = {b:7.1f}: max |exact - Paschen-Back (first order)| = {pb_dev[b]:.2e}")
pb_order = np.log10(pb_dev[100.0] / pb_dev[1000.0])
slopes_strong = np.sort(np.round([ml + GS * ms for (l, ml, ms) in basis], 6))
print(f"deviation decreases as 1/b (exponent {pb_order:.2f}); strong-field slopes m_l + g_s m_s: {slopes_strong}")
assert abs(pb_order - 1) < 0.05
''')

md(r"""
The first-order Paschen–Back energies become exact as $1/b$. The residual comes from second-order mixing by the off-diagonal spin–orbit terms.

### 5.4 Crossover: exact blocks and the stretched states
""")

code(r'''
f_blk = [smp.lambdify((b_s, gs_s), e, "numpy") for e in eig_sym]
bg = np.linspace(0, 6, 61)
blk_dev, stretch_dev = 0.0, 0.0
for b in bg:
    Hb = H_total(b)
    mask = np.isclose(np.diag(JZ).real, 0.5) & np.array([l == 1 for (l, ml, ms) in basis])
    sub = np.linalg.eigvalsh(Hb[np.ix_(mask, mask)])
    blk_dev = max(blk_dev, np.abs(np.sort(sub) - np.sort([f(b, GS) for f in f_blk])).max())
    mask32 = np.isclose(np.diag(JZ).real, 1.5)
    stretch_dev = max(stretch_dev, abs(np.linalg.eigvalsh(Hb[np.ix_(mask32, mask32)])[0] - (1 + b * (1 + GS / 2))))
print(f"(l=1, m_j=+1/2) block vs closed form over 0 <= b <= 6: {blk_dev:.1e};  stretched state m_j = 3/2 linear: {stretch_dev:.1e}")
assert blk_dev < 1e-13 and stretch_dev < 1e-13
''')

md(r"""
### 5.5 Zeeman pattern of Lyman-$\alpha$ in a weak field

**Algorithm.** For electric-dipole transitions $2p_j\to1s_{1/2}$, the line position shifts by $\mu_BB(g_um_u-g_lm_l)$ and the strength is $\propto|\langle j_lm_l\,1\,q|j_um_u\rangle|^2$ (Wigner–Eckart), with $q=m_u-m_l\in\{0,\pm1\}$.
The fine-structure components are weighted by the reduced matrix elements, so that the multiplet strengths are $\propto2j_u+1$.
""")

code(r'''
lines = []
for ju, (Eu, gu) in {0.5: (0.0, g_lande(0.5, 1)), 1.5: (1.0, g_lande(1.5, 1))}.items():
    for mu in np.arange(ju, -ju - 1, -1):
        for ml in (0.5, -0.5):
            q = mu - ml
            if abs(q) > 1:
                continue
            S_ = float(CG(smp.Rational(1, 2), smp.Rational(Fraction(ml).limit_denominator()), 1, int(q), smp.Rational(Fraction(ju).limit_denominator()),
                          smp.Rational(Fraction(mu).limit_denominator())).doit())**2
            lines.append((ju, mu, ml, q, Eu, gu * mu - g_lande(0.5, 0) * ml, S_))
n_lines = len(lines)
strength = {ju: sum(l_[6] for l_ in lines if l_[0] == ju) for ju in (0.5, 1.5)}
print(f"{n_lines} Zeeman components: {sum(1 for l_ in lines if l_[0] == 0.5)} from 2p1/2, {sum(1 for l_ in lines if l_[0] == 1.5)} from 2p3/2")
print(f"summed CG strength per upper multiplet: 2p1/2 {strength[0.5]:.4f}, 2p3/2 {strength[1.5]:.4f}  (sum over m_l for each m_u = 1 -> ratio (2j+1): 2 : 4)")
for l_ in sorted(lines, key=lambda x: (x[0], x[5])):
    print(f"   2p{Fraction(l_[0]).limit_denominator()} m_u={str(Fraction(l_[1]).limit_denominator()):>4} -> 1s m_l={str(Fraction(l_[2]).limit_denominator()):>4}  "
          f"q={int(l_[3]):+d}  shift/(mu_B B) = {l_[5]:+.4f}  relative strength {l_[6]:.4f}")
assert n_lines == 10 and abs(strength[0.5] - 2) < 1e-12 and abs(strength[1.5] - 4) < 1e-12
''')

md(r"""
The anomalous pattern has **10 components** (4 + 6), compared with 3 for the normal Zeeman effect. Their positions are irregular because $g_u\neq g_l$. The strengths follow from the CG coefficients alone. This is the
Wigner–Eckart theorem: all components of a multiplet share one reduced matrix element.

## 6. Comparison of numerical methods and regimes

| Regime | Good quantum numbers | Slopes ($\mu_B$ units) | Method |
|---|---|---|---|
| Weak field $\mu_BB\ll\Delta$ | $\ell,j,m_j$ | $g_Jm_j$: $\pm1$ ($s_{1/2}$), $\pm\frac13$ ($p_{1/2}$), $\pm\frac23,\pm2$ ($p_{3/2}$) | degenerate PT in the coupled basis |
| Strong field $\mu_BB\gg\Delta$ | $\ell,m_\ell,m_s$ | $m_\ell+2m_s\in\{0,\pm1,\pm2\}$ | PT in the uncoupled basis |
| Any field | $\ell,m_j$ | — | exact diagonalization; closed-form $2\times2$ blocks |
""")

code(r'''
print(f"weak-field slopes: {np.abs(slopes_pt - pred_weak).max():.1e};  Paschen-Back at b = 1000: {pb_dev[1000.0]:.1e};  crossover blocks: {blk_dev:.1e}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
bb = np.linspace(0, 4, 400)
E_all = np.array([np.linalg.eigvalsh(H_total(b)) for b in bb])
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for (l, mj), c in [((0, 0.5), "C0"), ((0, -0.5), "C0"), ((1, 1.5), "C3"), ((1, -1.5), "C3"), ((1, 0.5), "C2"), ((1, -0.5), "C1")]:
    mask = np.isclose(np.diag(JZ).real, mj) & np.array([lb == l for (lb, ml, ms) in basis])
    Es = np.array([np.linalg.eigvalsh(H_total(b)[np.ix_(mask, mask)]) for b in bb])
    axs[0].plot(bb, Es, color=c, lw=1.5)
axs[0].set_xlabel(r"$b=\mu_BB/\Delta$"); axs[0].set_ylabel(r"$E/\Delta$")
from matplotlib.lines import Line2D
axs[0].legend([Line2D([], [], color=c) for c in ("C0", "C3", "C2", "C1")],
              [r"$2s$, $m_j=\pm\frac{1}{2}$", r"$2p$, $m_j=\pm\frac{3}{2}$", r"$2p$, $m_j=+\frac{1}{2}$", r"$2p$, $m_j=-\frac{1}{2}$"], fontsize=8)
axs[0].set_title(r"$n=2$ levels from weak to strong field")
axs[1].plot(bb[:60], E_all[:60], "k", lw=1)
for gm, E0_ in [(g_lande(0.5, 0) * m, 0) for m in (0.5, -0.5)] + [(g_lande(0.5, 1) * m, 0) for m in (0.5, -0.5)] + [(g_lande(1.5, 1) * m, 1) for m in (1.5, 0.5, -0.5, -1.5)]:
    axs[1].plot(bb[:60], E0_ + gm * bb[:60], "r--", lw=0.8)
axs[1].set_xlabel("$b$"); axs[1].set_ylabel(r"$E/\Delta$"); axs[1].set_title(r"Weak field: $E_j+g_Jm_jb$ (red dashed)")
bl = np.linspace(0, 40, 200)
El = np.array([np.linalg.eigvalsh(H_total(b)) for b in bl])
axs[2].plot(bl, El / np.maximum(bl, 1e-9)[:, None], "k", lw=1)
for sl in np.unique(slopes_strong):
    axs[2].axhline(sl, color="r", ls="--", lw=0.8)
axs[2].set_ylim(-2.5, 2.5); axs[2].set_xlabel("$b$"); axs[2].set_ylabel(r"$E/(\Delta b)=E/\mu_BB$")
axs[2].set_title(r"Strong field: $E/\mu_BB\to m_\ell+g_sm_s$")
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(8, 3.4))
for (ju, mu, ml, q, Eu, sh, S_) in lines:
    x = Eu * 0 + sh + (0 if ju == 0.5 else 6.0)
    ax.vlines(x, 0, S_, color={0: "C0", 1: "C3", -1: "C2"}[int(q)], lw=2)
ax.set_xlabel(r"shift in units of $\mu_BB$ (2p$_{1/2}$ group left, 2p$_{3/2}$ group right, offset for display)")
ax.set_ylabel("relative strength"); ax.set_title(r"Anomalous Zeeman pattern of Lyman-$\alpha$ ($q=m_u-m_l$: 0 blue, +1 red, $-1$ green)")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(B_tesla=0.5):
    b = B_tesla * MU_B_EV / DELTA_EV
    E = np.linalg.eigvalsh(H_total(b)) * DELTA_EV * constants.e / constants.h / 1e9
    print(f"B = {B_tesla} T (b = {b:.3f}): level energies relative to 2p1/2 (GHz): {np.round(E, 3)}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, B_tesla=widgets.FloatSlider(value=0.5, min=0, max=5, step=0.05))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: Zeeman patterns of real spectral lines

Weak-field Zeeman pattern of five lines, computed from Landé factors and Clebsch–Gordan coefficients. Parameters: the line, the field, the line width (Gaussian, FWHM) and the angle between the field and the line of sight.

**Experiments:** (1) Which lines show the "normal" triplet? Relate the answer to the total spin. (2) Look along the field ($0^\circ$): which components vanish? (3) At fixed line width, find the smallest field at which you can recognize the splitting for each line. Which is the best magnetometer? The weak-field treatment fails once the splitting is comparable with the fine structure.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_zeeman(line="Fe I 630.25 nm", b_tesla=0.3, width_pm=4.0, angle=60):
    from math import factorial as f
    # name: (wavelength nm, (S, L, J) upper, (S, L, J) lower)
    lines = {"Fe I 630.25 nm": (630.25, (2, 1, 1), (2, 2, 0)), "Na D1 589.59 nm": (589.59, (0.5, 1, 0.5), (0.5, 0, 0.5)),
             "Na D2 589.00 nm": (589.00, (0.5, 1, 1.5), (0.5, 0, 0.5)), "Cd I 643.85 nm": (643.85, (0, 2, 2), (0, 1, 1)),
             "Hg I 546.07 nm": (546.07, (1, 0, 1), (1, 1, 2))}
    lam, up, lo = lines[line]
    def lande(s, l, j):
        return 0.0 if j == 0 else 1.5 + (s * (s + 1) - l * (l + 1)) / (2 * j * (j + 1))
    def cg(j1, m1, j2, m2, j, m):
        """Clebsch-Gordan coefficient (Racah formula)."""
        if abs(m1 + m2 - m) > 1e-9 or abs(m) > j or abs(m1) > j1:
            return 0.0
        F = lambda a: f(int(round(a)))
        pre = (2 * j + 1) * F(j1 + j2 - j) * F(j1 - j2 + j) * F(-j1 + j2 + j) / F(j1 + j2 + j + 1)
        pre *= F(j1 + m1) * F(j1 - m1) * F(j2 + m2) * F(j2 - m2) * F(j + m) * F(j - m); tot = 0.0
        for k in range(20):
            den = [k, j1 + j2 - j - k, j1 - m1 - k, j2 + m2 - k, j - j2 + m1 + k, j - j1 - m2 + k]
            if min(den) > -1e-9:
                tot += (-1) ** k / np.prod([float(F(a)) for a in den])
        return np.sqrt(pre) * tot
    g_u, g_l = lande(*up), lande(*lo); j_u, j_l = up[2], lo[2]
    lorentz = (lam * 1e-9) ** 2 * 1.602176634e-19 * b_tesla / (4 * np.pi * 9.1093837e-31 * 2.99792458e8) * 1e12   # pm
    th = np.deg2rad(angle); comp = []
    for m_l in np.arange(-j_l, j_l + 1):
        for q in (-1, 0, 1):
            m_u = m_l + q
            if abs(m_u) <= j_u:
                pol = np.sin(th) ** 2 if q == 0 else (1 + np.cos(th) ** 2) / 2
                comp.append((-(g_u * m_u - g_l * m_l) * lorentz, cg(j_l, m_l, 1, q, j_u, m_u) ** 2 * pol, q))
    span = max(4 * lorentz, 3 * width_pm); d = np.linspace(-span, span, 1500); s = width_pm / 2.3548
    prof = sum(a * np.exp(-(d - p) ** 2 / (2 * s**2)) for p, a, _ in comp); peak = max(prof.max(), 1e-12)
    fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(d, prof / peak, "k")
    for p, a, q in comp:
        ax.vlines(p, 0, a / max(c[1] for c in comp), color={0: "C2", 1: "C0", -1: "C3"}[q], lw=2)
    ax.set(xlabel="wavelength shift (pm)", ylabel="intensity", title=f"{line}, B = {b_tesla:g} T, angle {angle}° (green: $\\pi$, blue/red: $\\sigma^\\pm$)")
    plt.tight_layout(); plt.show()
    print(f"g_upper = {g_u:.3f}, g_lower = {g_l:.3f}; {len({round(c[0], 6) for c in comp if c[1] > 1e-9})} distinct components; normal Lorentz shift {lorentz:.2f} pm")

try:
    import ipywidgets as widgets
    widgets.interact(lab_zeeman, line=widgets.Dropdown(options=['Fe I 630.25 nm', 'Na D1 589.59 nm', 'Na D2 589.00 nm', 'Cd I 643.85 nm', 'Hg I 546.07 nm'], value='Fe I 630.25 nm'),
                     b_tesla=widgets.FloatSlider(value=0.3, min=0.01, max=2.0, step=0.01, continuous_update=False),
                     width_pm=widgets.FloatSlider(value=4.0, min=0.5, max=20.0, step=0.5, continuous_update=False),
                     angle=widgets.IntSlider(value=60, min=0, max=90, step=5, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_zeeman()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Why "anomalous"?** If the spin had $g_s=1$, every $g_J$ would be 1 and all lines would split into a normal triplet. Because $g_s\approx2$, the magnetic moment is not parallel to $\mathbf J$. In the vector model it precesses
with $\mathbf J$, and only its projection, $g_J$, counts. The anomalous Zeeman effect was the first evidence of $g_s=2$, later explained by Dirac's equation. The small deviation $g_s-2$ was one of the great tests of QED.

**Decoupling.** When $\mu_BB$ exceeds the spin–orbit energy, $\mathbf L$ and $\mathbf S$ precess independently about $\mathbf B$ (Paschen–Back). For hydrogen $n=2$ this happens around 1 T. For heavy alkalis with large fine structure,
fields of hundreds of tesla are needed. Similar hyperfine Paschen–Back physics occurs at much lower fields (Level 3).

**Conserved quantities in crossovers.** Exactly linear levels (the stretched states $m_j=\pm\frac32$) are those that belong to one-dimensional blocks. All others bend, and states with equal $m_j$ never cross (avoided crossings
between levels of the same symmetry), whereas different $m_j$ cross freely.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: the magnetic field of a sunspot

**Problem.** In 1908 Hale showed that sunspots are magnetic, because spectral lines from a spot are split. Solar observatories still use the Fe I line at 630.25 nm ($^5P_1$–$^5D_0$). Given a noisy line profile from a spot, what is the field strength and how certain is it?

**Method.** The lower level has $J=0$, so the pattern is a simple triplet with shift
$$\Delta\lambda=\frac{e\,g\,\lambda^2B}{4\pi m_ec},\qquad g(^5P_1)=\tfrac52 .$$
We *simulate* an absorption profile (true field 0.28 T, Gaussian components with 4.5 pm standard deviation, 1 % noise, 1.5 pm pixels) and fit $B$, the width and the two depths. The true value is used only to judge the result. This is a deliberately simple model: real inversions solve the radiative-transfer equation for polarized light.
""")

code(r'''
from scipy import constants as SI
from scipy.optimize import curve_fit

S_up, L_up, J_up = 2, 1, 1
g_Fe = 1.5 + (S_up * (S_up + 1) - L_up * (L_up + 1)) / (2 * J_up * (J_up + 1))
lam_Fe = 630.25e-9
pm_per_T = SI.e * g_Fe * lam_Fe**2 / (4 * np.pi * SI.m_e * SI.c) * 1e12

def spot_profile(d_pm, B, width, depth_sigma, depth_pi):
    """Continuum-normalized intensity at the wavelength offset d_pm (pm)."""
    gauss = lambda c: np.exp(-(d_pm - c) ** 2 / (2 * width**2))
    return 1 - depth_sigma * (gauss(-pm_per_T * B) + gauss(pm_per_T * B)) - depth_pi * gauss(0)

B_true = 0.28
rng_spot = np.random.default_rng(1908)
d_pix = np.arange(-40, 40.1, 1.5)
data_spot = spot_profile(d_pix, B_true, 4.5, 0.35, 0.25) + 0.01 * rng_spot.standard_normal(d_pix.size)
par_spot, cov_spot = curve_fit(spot_profile, d_pix, data_spot, p0=(0.2, 5, 0.3, 0.3), sigma=np.full(d_pix.size, 0.01), absolute_sigma=True)
err_B = np.sqrt(cov_spot[0, 0])
print(f"Lande factor {g_Fe}, splitting {pm_per_T:.1f} pm per tesla")
print(f"fitted field {par_spot[0]:.4f} +- {err_B:.4f} T = {par_spot[0] * 1e4:.0f} +- {err_B * 1e4:.0f} G (true value {B_true} T)")
d_fine = np.linspace(-40, 40, 500)
plt.figure(figsize=(8, 3.5)); plt.plot(d_pix, data_spot, "k.", label="simulated data"); plt.plot(d_fine, spot_profile(d_fine, *par_spot), label="fit")
plt.xlabel("wavelength offset (pm)"); plt.ylabel("intensity / continuum"); plt.legend(); plt.tight_layout(); plt.show()
B_blend = 2 * par_spot[1] / pm_per_T / 2
print(f"field at which the shift equals the line width (one standard deviation): {B_blend:.3f} T")
''')

md(r"""
**Conclusion.** With 1 % noise the fit recovers a field of 0.28 T (2.8 kG) with a statistical error well below 1 %; typical spot umbrae have 0.2–0.4 T. The line is a good magnetometer because $g=5/2$ is large and the pattern is a pure triplet. Below roughly 0.1 T the shift is smaller than the line width and the components blend. Then the *circular polarization* of the two $\sigma$ components, which have opposite signs, is
measured instead. The quoted error is only statistical; in real data the model (field gradients, scattered light) dominates the uncertainty.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why do the stretched states $|1,\pm1,\pm\frac12\rangle$ have exactly linear Zeeman shifts?
2. At which field (in tesla) is the Zeeman shift of $2p_{3/2},m_j=\frac32$ equal to the fine-structure splitting?
3. Explain why the normal Zeeman effect gives three lines.

### B. Guided mathematical exercises
4. Derive the Landé formula from the projection theorem.
5. Derive the closed-form eigenvalues of the $(\ell=1,m_j=\pm\frac12)$ blocks, and show that they reduce to $g_Jm_j$ and $m_\ell+g_sm_s$ in the two limits.
6. Show that $\langle\ell m_\ell m_s|\mathbf L\cdot\mathbf S|\ell m_\ell m_s\rangle=m_\ell m_s$.

### C. Programming exercises
7. Include the Lamb shift ($2s_{1/2}$ raised by $1.058$ GHz) and recompute the level diagram. Where do $2s$ and $2p$ levels cross?
8. Extend the code to $n=3$ (18 states, $j=\frac12,\frac32,\frac52$) and verify the Landé factors.

### D. Numerical investigation
9. For each eigenstate as a function of $b$, compute $\langle\mathbf J^2\rangle$ and $\langle L_z\rangle$ to visualize how the quantum numbers $j$ and $m_\ell$ become good or bad.
10. Compute the Zeeman pattern of Balmer-$\alpha$ ($n=3\to2$) in a weak field. How many components appear?

### E. Independent problem
11. **Sodium D lines.** Use $\Delta(3p)=515.5$ GHz and compute the Zeeman patterns of the D$_1$ and D$_2$ lines at 0.1 T. Compare with the hydrogen Lyman-$\alpha$ pattern.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.2–§5.4 with $g_s=2$ exactly and with the CODATA value. Quantify the difference in the weak-field slopes.

### Level 2 — Independent investigation: Breit–Rabi-type crossover
Characterize the crossover region of the $(\ell=1,m_j=\pm\frac12)$ blocks. Define a "decoupling field" from the curvature maximum of the levels or from the purity of $j$, and compare it with $\Delta/\mu_B$. Derive
the analogous Breit–Rabi formula for a nucleus with spin $I$ coupled to $J=\frac12$.

### Level 3 — Research question: hyperfine Zeeman effect of hydrogen 1s
*Hypothesis:* "The 1s hyperfine levels $F=0,1$ (splitting 1420.4 MHz) follow the Breit–Rabi formula, with a 'magic' field near which the $F=1,m_F=0\leftrightarrow F=0$ clock transition is
first-order insensitive to field fluctuations only at $B=0$, while the $m_F=-1\leftrightarrow m_F=1$ transition has a field-insensitive point at finite $B$ when the nuclear Zeeman term is included."

Build the 4-dimensional $\mathbf I\otimes\mathbf S$ space, include the electron and proton Zeeman terms, verify the Breit–Rabi formula numerically, and test the hypothesis.
""")

md(r"""
## 11. References

### Foundational
1. P. Zeeman, "The effect of magnetisation on the nature of light emitted by a substance", *Nature* **55**, 347 (1897).
2. F. Paschen and E. Back, "Normale und anomale Zeemaneffekte", *Ann. Phys.* **344**, 897 (1912).
3. H. A. Bethe and E. E. Salpeter, *Quantum Mechanics of One- and Two-Electron Atoms*, Springer (1957), §§45–47.
4. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §7.4.

### Further reading (optional)
5. G. Breit and I. I. Rabi, "Measurement of nuclear spin", *Phys. Rev.* **38**, 2082 (1931).
6. E. Tiesinga et al., "CODATA recommended values of the fundamental physical constants: 2018", *Rev. Mod. Phys.* **93**, 025010 (2021).
""")

self_test_cell(B, r'''
checks["real problem: sunspot field recovered within 4 sigma, Lande g = 5/2"] = g_Fe == 2.5 and abs(par_spot[0] - B_true) < 4 * err_B and err_B < 0.01  # added: real-world
checks["Hamiltonian Hermitian, [H, J_z] = 0"] = herm == 0 and comm_jz < 1e-14
checks["zero field: two 4-fold levels"] = list(counts0) == [4, 4]
checks["trace independent of field"] = np.ptp(traces) < 1e-12
checks["SymPy: weak-field slopes of the m_j = 1/2 block"] = sorted(weak) == [smp.Rational(1, 3), smp.Rational(2, 3)]
checks["weak field: degenerate PT = g_J m_J"] = np.abs(slopes_pt - pred_weak).max() < 1e-12
checks["weak field: exact diagonalization"] = weak_dev < 1e-4
checks["strong field: Paschen-Back, 1/b convergence"] = abs(pb_order - 1) < 0.05
checks["crossover blocks = closed form"] = blk_dev < 1e-13
checks["stretched states exactly linear"] = stretch_dev < 1e-13
checks["Lyman-alpha: 10 components, strengths 2 : 4"] = n_lines == 10 and abs(strength[0.5] - 2) < 1e-12 and abs(strength[1.5] - 4) < 1e-12
''')

OUTPUT = B.save("notebooks/03_three_dimensional_qm/3D-05_zeeman_effect.ipynb")
