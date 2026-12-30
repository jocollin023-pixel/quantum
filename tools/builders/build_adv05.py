"""Builder for ADV-05: Transverse-Field Ising Model."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("ADV-05", "The Transverse-Field Ising Chain: Exact Diagonalization vs Free Fermions", module=7, week=14)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Quantum phase transition of the 1D Ising chain in a transverse field (paradigm of quantum criticality; CoNb$_2$O$_6$, Rydberg and trapped-ion simulators)"),
    ("Analytical methods", "$\\mathbb Z_2$ parity, Jordan–Wigner transformation, Bogoliubov quasiparticles, Neveu–Schwarz/Ramond sectors, conformal finite-size gap"),
    ("Numerical methods", "Sparse many-body Hamiltonians (Kronecker products and bit operations), symmetry-sector projection, Lanczos (`eigsh`), fidelity susceptibility, Binder cumulant, finite-size scaling"),
    ("Prerequisites", "SP-02 (tensor products), ADV-03 (Berry phase/overlaps), QM-08 (Bloch momenta)"),
    ("Packages", "`numpy`, `scipy.sparse`, `scipy.sparse.linalg`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 500 MB RAM (N = 16: dimension 65 536), about 40 s"),
], ["Sparse matrices", "Lanczos", "Symmetry reduction", "Finite-size scaling"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Build** many-body spin Hamiltonians as sparse matrices, both from Kronecker products and directly from bit operations, and project them onto symmetry sectors.
2. **Diagonalize** chains of up to 16 spins with Lanczos, and verify the results against the exact free-fermion solution to $10^{-10}$, in the correct parity sector.
3. **Characterize** the quantum phase transition at $h=J$ with the gap, magnetization, Binder cumulant and fidelity susceptibility.
4. **Apply** finite-size scaling: show that the critical gap closes as $\Delta=\pi J/2N$ and that the fidelity susceptibility grows as $N^2$.
""")

md(r"""
## 2. Physical background

A quantum phase transition happens at zero temperature as a parameter of the Hamiltonian is tuned. It is driven by quantum fluctuations rather than thermal ones (Sachdev, 2011). The transverse-field Ising chain is the
simplest example: the exchange $J$ favours a ferromagnet ordered along $z$, while the field $h$ favours a paramagnet polarized along $x$. At $h=J$ the gap closes and the system becomes critical. It is described by the
Ising conformal field theory with central charge $c=\frac12$, the same universality class as the 2D classical Ising model.

The model is realized in the quasi-1D magnet CoNb$_2$O$_6$, where Coldea et al. (2010) observed the predicted $E_8$ mass spectrum. It is also realized in chains of Rydberg atoms and trapped ions, and it is a standard benchmark for quantum
annealers. Its exact solution by mapping to free fermions (Pfeuty, 1970) makes it the ideal testbed for numerical many-body methods.

**Questions investigated**

1. How large a chain can be diagonalized exactly, and how do symmetries help?
2. How do finite-size signatures (gap, Binder cumulant, fidelity) locate a transition that is sharp only for $N\to\infty$?
3. Does exact diagonalization reproduce the free-fermion solution to machine precision?
""")

md(r"""
## 3. Mathematical formulation

$$
H=-J\sum_{i=1}^N\sigma^z_i\sigma^z_{i+1}-h\sum_{i=1}^N\sigma^x_i,\qquad \sigma^z_{N+1}\equiv\sigma^z_1\ \ \text{(periodic)},\qquad J=1.
$$

The parity $P=\prod_i\sigma^x_i$ (global spin flip) commutes with $H$, which therefore splits into even ($P=+1$) and odd ($P=-1$) sectors of dimension $2^{N-1}$ each.

| Quantity | Definition |
|---|---|
| gap $\Delta$ | $E_0^\text{odd}-E_0^\text{even}$ |
| transverse magnetization | $m_x=\frac1N\sum_i\langle\sigma^x_i\rangle=-\frac1N\partial_hE_0$ |
| Binder cumulant | $U=1-\frac{\langle M_z^4\rangle}{3\langle M_z^2\rangle^2}$, with $M_z=\sum_i\sigma^z_i$ |
| fidelity susceptibility | $|\langle\psi_0(h)|\psi_0(h+\delta)\rangle|=1-\frac12\chi_F\delta^2+O(\delta^3)$ |
""")

code(STANDARD_IMPORTS + r'''
J = 1.0
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Jordan–Wigner fermions

Rotate the spins ($\sigma^z\to\sigma^x$, $\sigma^x\to-\sigma^z$), then map them to fermions with $\sigma^z_i=1-2c_i^\dagger c_i$ and a string operator. $H$ becomes quadratic in fermions. Because of the string, the periodic spin chain corresponds to
**antiperiodic** fermions in the even sector (Neveu–Schwarz momenta $k=\frac{(2n+1)\pi}N$), and to **periodic** fermions in the odd sector (Ramond momenta $k=\frac{2\pi n}N$). A Bogoliubov transformation then gives

$$
H=\sum_k\varepsilon_k\big(\eta_k^\dagger\eta_k-\tfrac12\big),\qquad \varepsilon_k=2\sqrt{J^2+h^2-2Jh\cos k}.
$$

### 4.2 Sector ground states

$$
E_0^\text{even}=-\sum_{k\in\text{NS}}\sqrt{J^2+h^2-2Jh\cos k},\qquad
E_0^\text{odd}=-\sum_{k\in\text{R}}\sqrt{J^2+h^2-2Jh\cos k}+|J-h|-(J-h).
$$

The last terms come from the unpaired $k=0$ mode of the Ramond sector, whose occupation is fixed by parity. For $h<J$ the two sectors become degenerate exponentially fast in $N$ (the two ferromagnetic states). For $h>J$
the gap tends to $\varepsilon_0=2(h-J)$.

### 4.3 Criticality

At $h=J$, $\varepsilon_k=4J|\sin\frac k2|\approx2J|k|$: a gapless linear dispersion with velocity $v=2J$. Conformal field theory predicts the finite-size gap $\Delta=\frac{2\pi v}{N}x_\sigma$, with the scaling dimension $x_\sigma=\frac18$ of the
spin field. This gives $\Delta=\frac{\pi J}{2N}$.

### 4.4 Fidelity susceptibility

Each pair $(k,-k)$ is a two-level problem with Bogoliubov angle $\tan\theta_k=\frac{J\sin k}{h-J\cos k}$. Ground-state overlaps factorize as $\prod_{k>0}\cos\frac{\theta_k-\theta_k'}2$, so

$$
\chi_F=\frac14\sum_{k\in\text{NS},\,k>0}\Big(\frac{\partial\theta_k}{\partial h}\Big)^2=\frac14\sum_{k\in\text{NS},\,k>0}\frac{J^2\sin^2k}{(J^2+h^2-2Jh\cos k)^2}.
$$
""")

code(r'''
k_, h_, J_ = smp.symbols("k h J", positive=True)
theta = smp.atan2(J_ * smp.sin(k_), h_ - J_ * smp.cos(k_))
dtheta = smp.simplify(smp.diff(smp.atan(J_ * smp.sin(k_) / (h_ - J_ * smp.cos(k_))), h_))
print("d theta_k / dh =", dtheta)
eps_crit = smp.simplify(2 * smp.sqrt(2 * J_**2 - 2 * J_**2 * smp.cos(k_)))
print("epsilon_k at h = J:", eps_crit, " -> slope at k = 0:", smp.limit(eps_crit / k_, k_, 0))
gap_cft = 2 * smp.pi * smp.limit(eps_crit / k_, k_, 0) * smp.Rational(1, 8)
print("CFT gap prediction N * Delta = 2 pi v x_sigma =", smp.simplify(gap_cft))
sym_ok = smp.simplify(dtheta + J_ * smp.sin(k_) / (J_**2 + h_**2 - 2 * J_ * h_ * smp.cos(k_))) == 0 and smp.simplify(gap_cft - smp.pi * J_ / 2) == 0
assert sym_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 Two ways to build the Hamiltonian

**Algorithm A (Kronecker products).** $\sigma^a_i=\mathbb 1^{\otimes(i-1)}\otimes\sigma^a\otimes\mathbb 1^{\otimes(N-i)}$ with `scipy.sparse.kron`. This is transparent and general, but builds many intermediate matrices.

**Algorithm B (bit operations).** Label basis states by integers $s\in[0,2^N)$, with bit $i$ the spin at site $i$. $\sigma^z_i\sigma^z_{i+1}$ is diagonal, with value $(1-2b_i)(1-2b_{i+1})$. $\sigma^x_i$ maps $s\to s\oplus2^i$ (XOR). The whole matrix is assembled in one
`coo` call. Both must give the same matrix.

**Symmetry projection.** The parity $P$ maps $s\to\bar s=s\oplus(2^N-1)$. For each pair $\{s,\bar s\}$ with $s<\bar s$, the sector basis is $(|s\rangle\pm|\bar s\rangle)/\sqrt2$. The isometry $\Pi_\pm$ gives the sector Hamiltonian $H_\pm=\Pi_\pm^TH\Pi_\pm$.
""")

code(r'''
sx_ = sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]]); sz_ = sp.csr_matrix([[1.0, 0.0], [0.0, -1.0]])


def site_op(op, i, N):
    out = sp.identity(1, format="csr")
    for j in range(N):
        out = sp.kron(out, op if j == i else sp.identity(2, format="csr"), format="csr")
    return out


def H_kron(N, h):
    H = sp.csr_matrix((2**N, 2**N))
    for i in range(N):
        H = H - J * site_op(sz_, i, N) @ site_op(sz_, (i + 1) % N, N) - h * site_op(sx_, i, N)
    return H


def H_bits(N, h):
    dim = 2**N
    idx = np.arange(dim)
    s = 1 - 2 * ((idx[:, None] >> np.arange(N)[::-1]) & 1)      # site 0 = most significant bit (matches kron order)
    diag = -J * np.sum(s * np.roll(s, -1, axis=1), axis=1).astype(float)
    rows = np.concatenate([idx] + [idx] * N)
    cols = np.concatenate([idx] + [idx ^ (1 << (N - 1 - i)) for i in range(N)])
    vals = np.concatenate([diag] + [-h * np.ones(dim)] * N)
    return sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim)), s


def parity_isometry(N, p):
    dim = 2**N
    idx = np.arange(dim)
    rep = idx[idx < (idx ^ (dim - 1))]
    rows = np.concatenate([rep, rep ^ (dim - 1)])
    cols = np.concatenate([np.arange(len(rep))] * 2)
    vals = np.concatenate([np.ones(len(rep)), p * np.ones(len(rep))]) / np.sqrt(2)
    return sp.csr_matrix((vals, (rows, cols)), shape=(dim, len(rep)))


t0 = time.perf_counter(); Hk = H_kron(10, 0.7); tk = time.perf_counter() - t0
t0 = time.perf_counter(); Hb, _ = H_bits(10, 0.7); tb = time.perf_counter() - t0
build_dev = abs(Hk - Hb).max()
print(f"N = 10: Kronecker build {tk:.3f} s, bit build {tb:.3f} s, max |H_kron - H_bits| = {build_dev:.1e}, nnz = {Hb.nnz}")
P8 = site_op(sx_, 0, 8)
for i in range(1, 8):
    P8 = P8 @ site_op(sx_, i, 8)
comm = abs(P8 @ H_kron(8, 0.7) - H_kron(8, 0.7) @ P8).max()
print(f"[H, P] = 0 for N = 8: max |[H, P]| = {comm:.1e}")
assert build_dev < 1e-12 and comm < 1e-12
''')

md(r"""
### 5.2 Exact diagonalization vs free fermions

**Algorithm.** For $N=8,\dots,16$ and $h\in\{0.5,1,1.5\}$, compute the lowest eigenvalue in each parity sector with `eigsh(which="SA")` (implicitly restarted Lanczos). Compare with the free-fermion formulas of §4.2.
""")

code(r'''
def ff_energies(N, h):
    e = lambda k: np.sqrt(J**2 + h**2 - 2 * J * h * np.cos(k))
    kNS = np.pi * (2 * np.arange(N) + 1) / N
    kR = 2 * np.pi * np.arange(N) / N
    return -np.sum(e(kNS)), -np.sum(e(kR)) + abs(J - h) - (J - h)


def ed_sectors(N, h, vectors=False):
    H, s = H_bits(N, h)
    out = []
    for p in (+1, -1):
        Pi = parity_isometry(N, p)
        w, v = spla.eigsh((Pi.T @ H @ Pi).tocsr(), k=1, which="SA", tol=1e-13)
        out.append((w[0], Pi @ v[:, 0] if vectors else None))
    return out, s


t0 = time.perf_counter()
ed_rows, ed_dev = [], 0.0
for N in (8, 10, 12, 14, 16):
    for h in (0.5, 1.0, 1.5):
        (ee, _), (eo, _) = ed_sectors(N, h)[0]
        fe, fo = ff_energies(N, h)
        ed_dev = max(ed_dev, abs(ee - fe), abs(eo - fo))
        ed_rows.append((N, h, ee, fe, eo, fo))
t_ed = time.perf_counter() - t0
print(f"ED of both sectors for 15 (N, h) pairs up to N = 16 (sector dimension {2**15}): {t_ed:.1f} s")
print(f"{'N':>3} {'h':>4} {'E0 even (ED)':>16} {'free fermions':>16} {'E0 odd (ED)':>16} {'free fermions':>16}")
for N, h, ee, fe, eo, fo in ed_rows[-6:]:
    print(f"{N:>3} {h:>4} {ee:>16.10f} {fe:>16.10f} {eo:>16.10f} {fo:>16.10f}")
print(f"max |ED - free fermion| over all cases: {ed_dev:.1e}")
assert ed_dev < 1e-10
''')

md(r"""
Exact diagonalization agrees with the Jordan–Wigner solution to $\sim10^{-13}$ in both parity sectors. This tests the many-body code (basis, boundary terms, symmetry projection) and the subtle sector-dependent boundary conditions of the fermions. Using the wrong
momenta, for example Ramond momenta in the even sector, would produce errors of order $1/N$.

### 5.3 Gap and critical finite-size scaling

**Algorithm.** Compute $\Delta(N,h)=E_0^\text{odd}-E_0^\text{even}$ from ED ($N\leq16$) and from free fermions (any $N$). Plot $N\Delta$ against $h$: at the critical point the curves for different $N$ cross, and $N\Delta\to\pi J/2$.
""")

code(r'''
h_grid = np.linspace(0.6, 1.4, 41)
gapN_ed = {}
for N in (8, 12, 16):
    gaps = []
    for h in h_grid[::4]:
        (ee, _), (eo, _) = ed_sectors(N, h)[0]
        gaps.append(eo - ee)
    gapN_ed[N] = np.array(gaps) * N
gapN_ff = {N: np.array([N * (ff_energies(N, h)[1] - ff_energies(N, h)[0]) for h in h_grid]) for N in (8, 12, 16, 64, 256)}
ed_vs_ff_gap = max(np.max(np.abs(gapN_ed[N] - gapN_ff[N][::4])) for N in (8, 12, 16))
crit = {N: N * (ff_energies(N, 1.0)[1] - ff_energies(N, 1.0)[0]) for N in (16, 100, 1000, 10000)}
print(f"ED vs free-fermion N*Delta (21 points, N = 8, 12, 16): max deviation {ed_vs_ff_gap:.1e}")
print("N * Delta at h = J:", {N: f"{v:.8f}" for N, v in crit.items()}, f"  CFT: pi/2 = {np.pi / 2:.8f}")
print(f"h = 0.7, N = 16: Delta = {gapN_ff[16][np.argmin(np.abs(h_grid - 0.7))] / 16:.2e} (ferromagnet: exponentially small);  "
      f"h = 1.4, N = 256: Delta = {gapN_ff[256][-1] / 256:.6f} vs 2(h - J) = {2 * 0.4:.6f}")
gap_ok = ed_vs_ff_gap < 1e-9 and abs(crit[10000] - np.pi / 2) < 1e-6 and abs(gapN_ff[256][-1] / 256 - 0.8) < 1e-6
assert gap_ok
''')

md(r"""
### 5.4 Order parameter and Binder cumulant

**Algorithm.** For $N=8,\dots,14$, take the even-sector ground state (the ground state for all $h>0$ at finite $N$). Compute from it:
* $m_x=\frac1N\langle\sum\sigma^x_i\rangle$, checked against the free-fermion derivative $-\frac1N\partial_hE_0$;
* $\langle M_z^2\rangle$ and $\langle M_z^4\rangle$ from the probabilities $|\psi(s)|^2$, which give the Binder cumulant.

Since $\langle M_z\rangle=0$ by symmetry in any finite chain, order is detected by $\langle M_z^2\rangle/N^2$ and by $U$. $U\to\frac23$ in the ordered phase and $U\to0$ in the disordered phase, and the curves for different $N$ cross near $h_c$.
""")

code(r'''
h_b = np.linspace(0.7, 1.3, 25)
binder, mz2, mx_dev = {}, {}, 0.0
t0 = time.perf_counter()
for N in (8, 10, 12, 14):
    U_, m2_ = [], []
    for h in h_b:
        (res, s) = ed_sectors(N, h, vectors=True)
        psi = res[0][1]
        prob = np.abs(psi)**2
        M = s.sum(axis=1)
        M2, M4 = np.sum(prob * M**2), np.sum(prob * M**4)
        U_.append(1 - M4 / (3 * M2**2)); m2_.append(M2 / N**2)
        if N == 12 and abs(h - 1.0) < 1e-9:
            Hx, _ = H_bits(N, 0.0)
            Hfull, _ = H_bits(N, 1.0)
            mx_ed = -(psi @ ((Hfull - Hx) @ psi)) / (1.0 * N)          # <sum sigma^x>/N from the field term
            dh = 1e-5
            mx_ff = -(ff_energies(N, 1.0 + dh)[0] - ff_energies(N, 1.0 - dh)[0]) / (2 * dh * N)
            mx_dev = abs(mx_ed - mx_ff)
    binder[N], mz2[N] = np.array(U_), np.array(m2_)
print(f"Binder cumulants for N = 8..14 at 25 fields: {time.perf_counter() - t0:.1f} s")


def crossing(U1, U2):
    d = U1 - U2
    i = np.nonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0][0]
    return h_b[i] - d[i] * (h_b[i + 1] - h_b[i]) / (d[i + 1] - d[i])


cross = {(a, b): crossing(binder[a], binder[b]) for a, b in [(8, 10), (10, 12), (12, 14)]}
print("Binder crossings:", {f"{a}/{b}": f"{c:.4f}" for (a, b), c in cross.items()})
print(f"m_x at h = J, N = 12: ED {mx_ed:.10f}, free fermions {mx_ff:.10f}, |diff| = {mx_dev:.1e};  thermodynamic limit 2/pi = {2 / np.pi:.6f}")
print(f"N = 14: U(h = 0.7) = {binder[14][0]:.4f} (ordered limit 2/3), U(h = 1.3) = {binder[14][-1]:.4f} (disordered limit 0)")
cv = list(cross.values())
binder_ok = all(abs(c - 1) < 0.05 for c in cv) and np.all(np.diff(cv) > 0) and mx_dev < 1e-8 and binder[14][0] > 2 * binder[14][-1]
assert binder_ok
''')

md(r"""
The Binder curves cross at $h=0.957$, $0.971$ and $0.979$ for the pairs $(8,10)$, $(10,12)$ and $(12,14)$. The crossings drift toward $h_c=J$ from below: this is a correction to scaling that shrinks as $N$ grows. The order parameter approaches Pfeuty's $(1-h^2)^{1/4}$ only slowly near $h_c$.

### 5.5 Fidelity susceptibility

**Algorithm.** From ED: $\chi_F=2\big(1-|\langle\psi_0(h-\delta)|\psi_0(h+\delta)\rangle|\big)/(2\delta)^2$ with $\delta=10^{-4}$, in the even sector. From free fermions: the closed form of §4.4, valid for any $N$. Fidelity needs no order parameter, which makes it a general
detector of phase transitions. At a critical point it grows faster than $N$.
""")

code(r'''
def chiF_ff(N, h):
    k = np.pi * (2 * np.arange(N) + 1) / N
    k = k[k < np.pi]
    return 0.25 * np.sum(J**2 * np.sin(k)**2 / (J**2 + h**2 - 2 * J * h * np.cos(k))**2)


def chiF_ed(N, h, dl=1e-4):
    Pi = parity_isometry(N, +1)
    vs = []
    for hh in (h - dl, h + dl):
        H, _ = H_bits(N, hh)
        vs.append(spla.eigsh((Pi.T @ H @ Pi).tocsr(), k=1, which="SA", tol=1e-14)[1][:, 0])
    return 2 * (1 - abs(vs[0] @ vs[1])) / (2 * dl)**2


chi_rows, chi_dev = [], 0.0
for N in (8, 12):
    for h in (0.8, 1.0, 1.2):
        ce, cf = chiF_ed(N, h), chiF_ff(N, h)
        chi_dev = max(chi_dev, abs(ce / cf - 1))
        chi_rows.append((N, h, ce, cf))
for row in chi_rows:
    print(f"N = {row[0]:>2}, h = {row[1]}: chi_F ED = {row[2]:.6f}, free fermions = {row[3]:.6f}")
print(f"max relative deviation {chi_dev:.1e}")
scal = {N: chiF_ff(N, 1.0) for N in (10, 100, 1000)}
print("chi_F(h = J) / N^2:", {N: f"{v / N**2:.8f}" for N, v in scal.items()}, " -> 1/32;  exact finite-N values equal N(N-1)/32:",
      all(abs(v - N * (N - 1) / 32) < 1e-8 * N**2 for N, v in scal.items()))
chi_ok = chi_dev < 1e-4 and all(abs(v - N * (N - 1) / 32) < 1e-8 * N**2 for N, v in scal.items())
assert chi_ok
''')

md(r"""
ED and the free-fermion formula agree to the accuracy of the finite-difference overlap. At $h=J$ we find numerically that the free-fermion sum equals $N(N-1)/32$ exactly. So $\chi_F/N\propto N$ diverges, the signature of a critical
point with $\nu=1$ ($\chi_F\sim N^{2/\nu}$). Away from $h=J$, $\chi_F$ is extensive.

## 6. Comparison of numerical methods

| Method | Reach | Accuracy | Gives |
|---|---|---|---|
| Kronecker-product ED | $N\lesssim12$ (build cost) | exact | transparent construction |
| bit-operation ED + parity sectors | $N=16$ here (sector $2^{15}$), $\sim20$ feasible | $10^{-13}$ | any observable, any model |
| free fermions (Jordan–Wigner) | $N=10^4$ and beyond | exact | energies, gaps, $m_x$, $\chi_F$ (integrable models only) |
| finite-size scaling | — | extrapolates $N\to\infty$ | $h_c$, $\nu$, $z$, CFT data |
""")

code(r'''
print(f"ED vs FF energies {ed_dev:.1e} | gaps {ed_vs_ff_gap:.1e} | N*Delta(N=1e4) - pi/2 = {crit[10000] - np.pi / 2:.1e} | Binder crossings {list(np.round(list(cross.values()), 4))} | chi_F {chi_dev:.1e}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
for N, c in zip((8, 12, 16, 64, 256), ("C0", "C1", "C2", "C3", "k")):
    ax.plot(h_grid, gapN_ff[N], color=c, lw=1.2, label=f"N = {N} (free fermions)")
    if N in gapN_ed:
        ax.plot(h_grid[::4], gapN_ed[N], "o", color=c, ms=5, mfc="none")
ax.axhline(np.pi / 2, color="gray", ls=":", label=r"$\pi J/2$ (CFT)")
ax.axvline(1, color="gray", lw=0.8)
ax.set_xlabel("h / J"); ax.set_ylabel(r"$N\Delta$"); ax.set_ylim(0, 6); ax.legend(fontsize=7)
ax.set_title("Scaled gap: curves cross at the critical point (circles: ED)")

ax = axs[0, 1]
for N, c in zip((8, 10, 12, 14), ("C0", "C1", "C2", "C3")):
    ax.plot(h_b, binder[N], "o-", color=c, ms=3, label=f"N = {N}")
ax.axvline(1, color="gray", lw=0.8); ax.axhline(2 / 3, color="gray", ls=":", lw=0.8)
ax.set_xlabel("h / J"); ax.set_ylabel("Binder cumulant U"); ax.legend(fontsize=8)
ax.set_title("Binder cumulant of $M_z$ (ED)")

ax = axs[1, 0]
hf = np.linspace(0.5, 1.5, 201)
for N, c in zip((8, 12, 16, 32, 64), ("C0", "C1", "C2", "C3", "k")):
    ax.plot(hf, [chiF_ff(N, h) / N for h in hf], color=c, lw=1.2, label=f"N = {N}")
for N, h, ce, cf in chi_rows:
    ax.plot(h, ce / N, "ks", ms=5, mfc="none")
ax.set_xlabel("h / J"); ax.set_ylabel(r"$\chi_F/N$"); ax.legend(fontsize=8)
ax.set_title("Fidelity susceptibility per site (squares: ED)")

ax = axs[1, 1]
for N, c in zip((8, 10, 12, 14), ("C0", "C1", "C2", "C3")):
    ax.plot(h_b, mz2[N], "o-", color=c, ms=3, label=f"N = {N}")
hh = np.linspace(0.5, 0.999, 100)
ax.plot(hh, (1 - hh**2)**(1 / 4), "k--", lw=1, label=r"$m_z^2=(1-h^2)^{1/4}$ (Pfeuty, $N\to\infty$)")
ax.set_xlabel("h / J"); ax.set_ylabel(r"$\langle M_z^2\rangle/N^2$"); ax.legend(fontsize=8)
ax.set_title("Order parameter (squared) and its thermodynamic limit")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(h=1.0, N=12):
    (ee, _), (eo, _) = ed_sectors(N, h)[0]
    fe, fo = ff_energies(N, h)
    print(f"N = {N}, h = {h:.2f}: E0 even = {ee:.10f} (FF {fe:.10f}), gap = {eo - ee:.3e}, N*gap = {N * (eo - ee):.4f}, chi_F/N = {chiF_ff(N, h) / N:.4f}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, h=widgets.FloatSlider(value=1.0, min=0.2, max=2.0, step=0.05), N=widgets.IntSlider(value=12, min=4, max=16, step=2))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: sudden quenches of the Ising chain

Start in the ground state of $H=-\sum\sigma^z_j\sigma^z_{j+1}-h_i\sum\sigma^x_j$ and switch the field suddenly to $h_f$. The free-fermion solution (§4.1) turns every pair $(k,-k)$ into a precessing two-level system. Parameters: $h_i$, $h_f$, chain length and observation time.

**Experiments:** (1) Quench within one phase and then across $h=1$. How do the excitation probabilities $p_k$ differ near $k=0$? (2) Observe long times in a short chain: when do revivals start? Compare the time with $N/2$ divided by the largest group velocity. (3) Which modes carry most of the energy after a quench from $h_i=3$ to $h_f=0.5$?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_quench(h_start=2.0, h_end=0.5, length=60, t_max=20.0):
    length = 2 * (length // 2); k = np.pi * (2 * np.arange(length // 2) + 1) / length; t = np.linspace(0, t_max, 600)
    vec = lambda h: np.array([np.sin(k), h - np.cos(k)]) / np.hypot(np.sin(k), h - np.cos(k))
    a, b = vec(h_start), vec(h_end); eps = 2 * np.hypot(np.sin(k), h_end - np.cos(k)); cosd = (a * b).sum(0)
    def mag(ks_sel):                                                        # transverse magnetization: a precesses about b with frequency 2 eps
        return 2 / length * np.sum(cosd[:, None] * b[1][:, None] + (a[1] - cosd * b[1])[:, None] * np.cos(2 * eps[:, None] * ks_sel[None, :]), 0)
    p = (1 - cosd) / 2; fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(t, mag(t)); ax[0].axhline(2 / length * np.sum(cosd * b[1]), color="k", ls="--", lw=0.8, label="time average")
    ax[0].axhline(2 / length * np.sum(b[1]), color="C2", ls=":", label="ground state at $h_f$"); ax[0].set(xlabel="time ($\\hbar/J$)", ylabel="$\\langle\\sigma^x\\rangle$"); ax[0].legend(fontsize=8)
    ax[1].plot(k, p, "o-", ms=3, label="excitation probability $p_k$"); ax[1].plot(k, eps / eps.max(), "k--", lw=0.8, label="$\\varepsilon_k$ (scaled)"); ax[1].set(xlabel="$k$", ylim=(-0.02, 1.02)); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    v_max = 2 * min(h_end, 1.0)
    print(f"energy added per site: {2 / length * np.sum(eps * p):.4f}; quasiparticles per site {2 * p.sum() / length:.4f}; first revival expected near t = N/(2 v_max) = {length / (2 * v_max) if v_max > 0 else np.inf:.1f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_quench, h_start=widgets.FloatSlider(value=2.0, min=0.0, max=4.0, step=0.05, continuous_update=False),
                     h_end=widgets.FloatSlider(value=0.5, min=0.0, max=4.0, step=0.05, continuous_update=False),
                     length=widgets.IntSlider(value=60, min=8, max=400, step=2, continuous_update=False),
                     t_max=widgets.FloatSlider(value=20.0, min=1.0, max=100.0, step=1.0, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_quench()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Two phases, one symmetry.** For $h<J$ the $\mathbb Z_2$ spin-flip symmetry is spontaneously broken in the thermodynamic limit. In a finite chain this shows up as two nearly degenerate states (even and odd superpositions of "all up" and "all down"),
split by tunneling $\sim(h/J)^N$. For $h>J$ there is a unique paramagnetic ground state with a gap $2(h-J)$: a domain-wall (fermion) excitation costs a finite energy.

**Criticality is scale invariance.** At $h=J$ the only energy scale left in a finite chain is $v/N$. The gap, multiplied by $N$, becomes a universal number fixed by the scaling dimension $1/8$ of the spin operator. The order parameter
vanishes as $(1-h^2)^{1/8}$, the same exponent $\beta=1/8$ as in the 2D classical Ising model (quantum–classical correspondence).

**Symmetries make ED possible.** The Hilbert space doubles with every spin, so each symmetry sector saved is a factor gained. Parity halves it; translation and reflection would reduce it by another factor of $\sim2N$. Combined with Lanczos, which
needs only matrix–vector products, this pushes ED to $N\approx30$–40 for spin-1/2 chains on large computers.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: how fast can a quantum annealer run?

**Problem.** A quantum annealer solves optimization problems by slowly turning off a transverse field. The slowest point is a quantum phase transition, where the gap closes. For a chain of 2 000 superconducting qubits with a coupling $J/h=1$ GHz, how long must the ramp last so that less than one error (domain wall) is expected? Compare with a coherence time of tens of nanoseconds. Such an experiment was reported by King et al. (*Nature Physics* **18**, 1324, 2022).

**Method.** Ramp $h(t)/J=-t/\tau_Q$ from 5 to 0. Each pair $(k,-k)$ is a Landau–Zener problem (§4.1):
$$i\hbar\dot\psi_k=2J\left[(h/J-\cos k)\,\sigma^z+\sin k\,\sigma^x\right]\psi_k .$$
We integrate all modes with an exactly unitary midpoint propagator and count the domain walls at the end, $n=\frac1N\sum_kp_k$. The Kibble–Zurek law, with the exact prefactor of Dziarmaga (2005), is
$$n=\frac{1}{2\pi}\sqrt{\frac{\hbar}{2J\tau_Q}} .$$
The model has no noise and no disorder.
""")

code(r'''
from scipy import constants as SI

def ramp_defects(tau, N_q=1000, h_start_r=5.0, dt_r=0.02):
    """Domain walls per site after the ramp h = h_start -> 0 at the rate 1/tau (time unit hbar/J)."""
    k = np.pi * (2 * np.arange(N_q // 2) + 1) / N_q; sk, ck = 2 * np.sin(k), np.cos(k)
    n_st = int(np.ceil(h_start_r * tau / dt_r)); dt = h_start_r * tau / n_st
    z0 = 2 * (h_start_r - ck); ang = np.arctan2(sk, z0)
    a, b = -np.sin(ang / 2) + 0j, np.cos(ang / 2) + 0j                      # ground state of z sigma_z + s sigma_x
    for j in range(n_st):
        z = 2 * (h_start_r * (1 - (j + 0.5) / n_st) - ck); w = np.hypot(z, sk); c, s = np.cos(w * dt), np.sin(w * dt) / w
        a, b = (c - 1j * s * z) * a - 1j * s * sk * b, -1j * s * sk * a + (c + 1j * s * z) * b
    ang = np.arctan2(sk, -2 * ck)
    return 2 / N_q * np.sum(np.abs(np.cos(ang / 2) * a + np.sin(ang / 2) * b) ** 2)      # overlap with the excited state at h = 0

tau_list = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
n_def = np.array([ramp_defects(tq) for tq in tau_list]); n_KZ = 1 / (2 * np.pi * np.sqrt(2 * tau_list))
slope_KZ = np.polyfit(np.log(tau_list[3:]), np.log(n_def[3:]), 1)[0]
dt_err = abs(ramp_defects(16.0, dt_r=0.01) / ramp_defects(16.0) - 1)
print("tau_Q (hbar/J)   defects per site   Kibble-Zurek law")
for tq, nd, nk in zip(tau_list, n_def, n_KZ):
    print(f"{tq:10.0f}   {nd:16.5f}   {nk:16.5f}")
print(f"fitted exponent {slope_KZ:.3f} (theory -0.5); relative time-step error {dt_err:.1e}")
J_ann = SI.h * 1e9                                                          # J
t_unit = SI.hbar / J_ann
tau_need = t_unit * 0.5 * (2000 / (2 * np.pi)) ** 2
tau_coh = 20e-9
n_coh = 1 / (2 * np.pi * np.sqrt(2 * tau_coh / t_unit))
print(f"time unit hbar/J = {t_unit * 1e9:.3f} ns; ramp time for one error in 2000 qubits: tau_Q = {tau_need * 1e6:.1f} us")
print(f"a ramp with tau_Q = 20 ns leaves about {2000 * n_coh:.0f} errors, one per {1 / n_coh:.0f} qubits")
plt.figure(figsize=(6.5, 3.8)); plt.loglog(tau_list, n_def, "o", label="simulation"); plt.loglog(tau_list, n_KZ, "k--", label="Kibble–Zurek"); plt.xlabel("$\\tau_Q\\;(\\hbar/J)$"); plt.ylabel("domain walls per site"); plt.legend(); plt.tight_layout(); plt.show()
''')

md(r"""
**Conclusion.** The simulation confirms the exponent $-\tfrac12$ and the prefactor of the Kibble–Zurek law to better than 1 % for slow ramps. An error-free ramp of 2 000 qubits needs $\tau_Q\approx8$ µs, several hundred times longer than the assumed coherence time. A ramp with $\tau_Q=20$ ns stays coherent, but it leaves about 20 domain walls, one per 100 qubits. The scaling is unfavourable: since $n\propto\tau_Q^{-1/2}$, the ramp time grows with the *square* of the chain length.
Annealers thus work as approximate optimizers, or run longer than the coherence time and rely on relaxation. The good news is that the defect density is a quantitative test of quantum dynamics: coherent chains follow this law, and noise produces deviations at long times. The uniform chain is a benchmark, not a hard problem; in disordered problems the smallest gap can be much smaller.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is $\langle\sigma^z_i\rangle=0$ in every finite-chain eigenstate, even in the ferromagnetic phase?
2. Why does the periodic spin chain map to antiperiodic fermions in the even sector?
3. What sets the splitting of the two lowest states for $h<J$?

### B. Guided mathematical exercises
4. Carry out the Jordan–Wigner transformation explicitly for $N=3$, and verify the fermionic boundary term.
5. Derive the Bogoliubov angle $\tan\theta_k=J\sin k/(h-J\cos k)$ and the energy $\varepsilon_k$.
6. Show that $m_x=\frac1\pi\int_0^\pi\frac{h-J\cos k}{\sqrt{J^2+h^2-2Jh\cos k}}dk$, and evaluate it at $h=J$ (result $2/\pi$).

### C. Programming exercises
7. Add translation symmetry (momentum sectors) to the ED code, and reach $N=20$.
8. Compute the spectrum of the open chain (free fermions with a real-space Bogoliubov–de Gennes matrix), and compare it with ED for open boundaries.

### D. Numerical investigation
9. Compute the two-point correlator $\langle\sigma^z_0\sigma^z_r\rangle$ at $h=J$ for $N=16$. Is the power law $r^{-1/4}$ visible?
10. Add a longitudinal field $h_z\sum\sigma^z_i$ (non-integrable), and track the gap and fidelity susceptibility. How does the transition change?

### E. Independent problem
11. **Kibble–Zurek.** Ramp $h(t)$ linearly through $h_c$ over time $\tau$ using free fermions (each $k$ is a Landau–Zener problem). Show that the density of defects scales as $\tau^{-1/2}$.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.3–5.5 for open boundary conditions, using ED only. Which finite-size signatures move, and which stay at $h=J$?

### Level 2 — Independent investigation: entanglement at criticality
Compute the half-chain entanglement entropy (ADV-08) of the ground state for $N\leq16$, and estimate the central charge from $S(N)=\frac c3\ln N+\text{const}$ (periodic chain).

### Level 3 — Research question: data collapse with critical exponents
*Hypothesis:* "Near $h_c$ the Binder cumulant and the scaled gap are universal functions of $(h-h_c)N^{1/\nu}$ with $\nu=1$. Free-fermion data for $N=8$–$512$ (gap) and ED data for $N=8$–16 (Binder cumulant) collapse onto single curves
only for $\nu=1$ and $h_c=J$."

Implement a least-squares collapse quality measure, scan $(h_c,\nu)$, and estimate both with error bars. Compare corrections to scaling between ED and free-fermion data.
""")

md(r"""
## 11. References

### Foundational
1. E. Lieb, T. Schultz and D. Mattis, "Two soluble models of an antiferromagnetic chain", *Ann. Phys.* **16**, 407 (1961).
2. P. Pfeuty, "The one-dimensional Ising model with a transverse field", *Ann. Phys.* **57**, 79 (1970).
3. S. Sachdev, *Quantum Phase Transitions*, 2nd ed., Cambridge University Press (2011), ch. 5 and 10.
4. P. Zanardi and N. Paunković, "Ground state overlap and quantum phase transitions", *Phys. Rev. E* **74**, 031123 (2006).
5. R. Coldea et al., "Quantum criticality in an Ising chain: experimental evidence for emergent E8 symmetry", *Science* **327**, 177 (2010).

### Further reading (optional)
6. A. W. Sandvik, "Computational studies of quantum spin systems", *AIP Conf. Proc.* **1297**, 135 (2010).
7. K. Binder, "Finite size scaling analysis of Ising model block distribution functions", *Z. Phys. B* **43**, 119 (1981).
""")

self_test_cell(B, r'''
checks["real problem: Kibble-Zurek defects (exponent -1/2, prefactor within 5%)"] = abs(slope_KZ + 0.5) < 0.02 and np.all(np.abs(n_def[3:] / n_KZ[3:] - 1) < 0.05) and dt_err < 1e-3  # added: real-world
checks["SymPy: Bogoliubov angle derivative, CFT gap pi J/2"] = sym_ok
checks["Kronecker and bit constructions identical; [H, P] = 0"] = build_dev < 1e-12 and comm < 1e-12
checks["ED = free fermions to 1e-10 in both parity sectors (N <= 16)"] = ed_dev < 1e-10
checks["gap: ED = FF, N*Delta -> pi/2, Delta -> 2(h-J)"] = gap_ok
checks["Binder crossings drift toward h = J; m_x ED = FF"] = binder_ok
checks["fidelity susceptibility ED = FF; chi_F(J) = N(N-1)/32"] = chi_ok
''')

OUTPUT = B.save("notebooks/07_advanced_quantum_models/ADV-05_transverse_field_ising.ipynb")
