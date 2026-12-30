"""Builder for ADV-06: Heisenberg spin chain."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("ADV-06", "The Heisenberg Spin Chain: Symmetry Blocks, Lanczos and the Bethe-Ansatz Limit", module=7, week=14)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Ground state, excitations and correlations of the spin-1/2 Heisenberg antiferromagnetic chain (KCuF$_3$, Sr$_2$CuO$_3$, cold-atom and ion-trap simulators)"),
    ("Analytical methods", "SU(2) symmetry and multiplets, one-magnon Bethe states, Marshall sign rule, Lieb–Mattis ordering, Bethe-ansatz energy $\\frac14-\\ln2$, conformal finite-size corrections"),
    ("Numerical methods", "Sparse Hamiltonians in $S^z_\\text{tot}$ blocks (bit manipulation, `searchsorted`), Lanczos (hand-written and `eigsh`), finite-size extrapolation, correlation functions"),
    ("Prerequisites", "ADV-05 (many-body ED), SP-02 (spin and tensor products), QM-01 (sparse eigensolvers)"),
    ("Packages", "`numpy`, `scipy.sparse`, `scipy.sparse.linalg`, `matplotlib`, `sympy`"),
    ("Resources", "1 CPU core, < 600 MB RAM (N = 20 block: dimension 184 756), about 30 s"),
], ["Symmetry blocks", "Lanczos", "Finite-size extrapolation", "Correlations"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Exploit** the conservation of $S^z_\text{tot}$ to split a $2^N$-dimensional Hilbert space into blocks, and build each block as a sparse matrix using bit operations.
2. **Implement** the Lanczos algorithm, explain why it converges so quickly for extremal eigenvalues, and compare it with ARPACK's `eigsh`.
3. **Verify** SU(2) structure numerically: block vs full spectra, multiplet degeneracies, a singlet ground state, the Marshall sign rule and the Lieb–Mattis ordering of energies.
4. **Extrapolate** finite-chain energies and correlations to $N\to\infty$, and compare them with exact Bethe-ansatz results ($e_\infty=\frac14-\ln2$ and Takahashi's next-nearest-neighbour correlation).
""")

md(r"""
## 2. Physical background

The Heisenberg model $H=J\sum_i\mathbf S_i\cdot\mathbf S_{i+1}$ is the effective low-energy model of Mott insulators. For $J>0$ (antiferromagnet) the spins want to be antiparallel, but in one dimension quantum fluctuations are so strong that there is no Néel order, even at $T=0$.
Instead the ground state is a critical spin liquid with power-law correlations. Its elementary excitations are not magnons but **spinons**: spin-1/2 domain walls that are always created in pairs (Faddeev and Takhtajan, 1981). The two-spinon continuum has been observed in neutron
scattering on KCuF$_3$ (Lake et al., 2005).

Bethe (1931) solved the model exactly with the ansatz now named after him. Hulthén (1938) found the ground-state energy per site $e_\infty=J(\frac14-\ln2)\approx-0.4431J$. This is substantially lower than the classical Néel value $-J/4$,
which measures how much the quantum fluctuations lower the energy. The model is therefore the standard benchmark for many-body numerics: exact diagonalization, DMRG and quantum Monte Carlo are all checked against it.

**Questions investigated**

1. How far can exact diagonalization go with $S^z$ symmetry and Lanczos, and how accurate is it?
2. How quickly do finite-chain energies approach the Bethe-ansatz limit, and why?
3. Which exact theorems (SU(2), Marshall, Lieb–Mattis) does the finite-size ground state satisfy?
""")

md(r"""
## 3. Mathematical formulation

$$
H=J\sum_{i=0}^{N-1}\mathbf S_i\cdot\mathbf S_{i+1}=J\sum_{i}\Big[S^z_iS^z_{i+1}+\tfrac12\big(S^+_iS^-_{i+1}+S^-_iS^+_{i+1}\big)\Big],\qquad \mathbf S_N\equiv\mathbf S_0,\qquad J=1.
$$

* **Basis.** An integer $s\in[0,2^N)$ labels a product state: bit $i$ equal to 1 means spin $i$ is down. $S^z_i=\frac12-b_i$.
* **Diagonal part.** $S^z_iS^z_{i+1}=\pm\frac14$ for parallel/antiparallel spins.
* **Off-diagonal part.** $\frac12(S^+_iS^-_{i+1}+\text{h.c.})$ flips an antiparallel pair with amplitude $\frac12$: $s\to s\oplus(2^i+2^{i+1})$.
* **Symmetry.** $[H,S^z_\text{tot}]=0$ and $[H,\mathbf S^2_\text{tot}]=0$. The block with $n_\uparrow$ up spins has dimension $\binom N{n_\uparrow}$; the largest ($S^z=0$) has $\binom{20}{10}=184\,756$ for $N=20$, compared with $2^{20}\approx10^6$.

| Quantity | Definition |
|---|---|
| energy per site | $e_N=E_0(N)/N$ |
| singlet–triplet gap | $\Delta_N=E_0(S^z{=}1)-E_0(S^z{=}0)$ |
| correlation | $C(r)=\langle S^z_0S^z_r\rangle$; by SU(2) $\langle\mathbf S_0\cdot\mathbf S_r\rangle=3C(r)$ in a singlet |
""")

code(STANDARD_IMPORTS + r'''
from math import comb
from scipy.special import zeta

J = 1.0
E_BETHE = 0.25 - np.log(2)
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
print(f"Bethe-ansatz energy per site: 1/4 - ln 2 = {E_BETHE:.10f}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Small systems and SU(2)

For two spins, $\mathbf S_1\cdot\mathbf S_2=\frac12[S(S+1)-\frac32]$, giving $-\frac34$ for the singlet and $+\frac14$ for the triplet. For a ring of $N=4$, $H=\frac J2[\mathbf S_\text{tot}^2-(\mathbf S_A)^2-(\mathbf S_B)^2]$ with $\mathbf S_A=\mathbf S_0+\mathbf S_2$ and $\mathbf S_B=\mathbf S_1+\mathbf S_3$. The ground state is $S=0$, $S_A=S_B=1$, with $E_0=-2J$.

### 4.2 Ferromagnet and one magnon

The fully polarized state has $E_\text{FM}=NJ/4$. A single flipped spin hops with amplitude $J/2$ and costs $J$ in diagonal energy, so plane waves with $k=2\pi m/N$ are exact eigenstates:

$$
E(k)=E_\text{FM}+J(\cos k-1).
$$

This is Bethe's starting point; multi-magnon states require the full Bethe ansatz.

### 4.3 Exact theorems for the antiferromagnet

* **Marshall sign rule** (Marshall, 1955). On a bipartite lattice, $U=\exp(i\pi\sum_{i\in A}S^z_i)$ makes all off-diagonal elements of $H$ non-positive. By Perron–Frobenius, the ground state in each $S^z$ block then has amplitudes $\psi(s)=(-1)^{n_\uparrow^A(s)}|\psi(s)|$.
* **Lieb–Mattis** (1962). For even $N$ the ground state is a unique singlet, and $E_0(S)$, the lowest energy with total spin $S$, increases monotonically with $S$.
* **Hulthén's energy** (Bethe ansatz). $e_\infty=J(\frac14-\ln2)$. Takahashi (1977) found the next-nearest-neighbour correlation $\langle S^z_0S^z_2\rangle=\frac1{12}-\frac43\ln2+\frac34\zeta(3)\approx0.06068$.

### 4.4 Finite-size corrections

The low-energy theory is a $c=1$ conformal field theory with spinon velocity $v=\frac\pi2J$ (des Cloizeaux and Pearson, 1962). Conformal invariance gives (Blöte, Cardy and Nightingale, 1986; Affleck, 1986)

$$
e_N=e_\infty-\frac{\pi c\,v}{6N^2}+\dots=e_\infty-\frac{\pi^2J}{12N^2}+\dots,\qquad \Delta_N=\frac{2\pi v}{N}x=\frac{\pi^2J}{2N}+\dots\quad(x=\tfrac12).
$$

A marginally irrelevant operator adds logarithmic corrections (Affleck, Gepner, Schulz and Ziman, 1989). These are weak for $e_N$ (of order $1/(N^2\ln^3N)$), but $N\Delta_N$ approaches $\pi^2/2$ only like $1/\ln N$.
""")

code(r'''
# SymPy: 2-site and 4-site rings, and the one-magnon dispersion for N = 4
sx = smp.Matrix([[0, 1], [1, 0]]) / 2
sy = smp.Matrix([[0, -smp.I], [smp.I, 0]]) / 2
sz = smp.Matrix([[1, 0], [0, -1]]) / 2
def site_op(op, i, N):
    mats = [op if j == i else smp.eye(2) for j in range(N)]
    out = mats[0]
    for m in mats[1:]:
        out = smp.kronecker_product(out, m)
    return out
def heis_sym(N, bonds):
    return sum((site_op(s, i, N) * site_op(s, j, N) for (i, j) in bonds for s in (sx, sy, sz)), smp.zeros(2**N))

H2 = heis_sym(2, [(0, 1)])
ev2 = H2.eigenvals()
H4 = heis_sym(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
ev4 = H4.eigenvals()
print("N=2 eigenvalues:", ev2)
print("N=4 eigenvalues (value: multiplicity):", ev4)
# one magnon on N=4: E_FM + cos k - 1 for k = 0, pi/2, pi, 3pi/2
E_FM4 = smp.Rational(4, 4)
magnon = sorted([E_FM4 + smp.cos(2 * smp.pi * m / 4) - 1 for m in range(4)])
print("one-magnon energies N=4:", magnon)
sym_ok = (ev2 == {smp.Rational(-3, 4): 1, smp.Rational(1, 4): 3}
          and min(ev4) == -2 and ev4[-2] == 1
          and all(e in ev4 for e in magnon))
print("SymPy checks:", sym_ok)
''')

md(r"""
## 5. Numerical methods

### 5.1 Building $S^z$ blocks with bit operations

Within a block we list the allowed integers $s$ in increasing order (all $s$ with `bitwise_count(s)` $=N-n_\uparrow$). Each spin flip produces a new integer, whose row index is found by binary search (`np.searchsorted`). This avoids a dictionary and keeps the construction vectorized.
As in ADV-05, we first check the block construction against a full $2^N$ Hamiltonian.
""")

code(r'''
def basis(N, n_up):
    """Sorted integers with exactly N - n_up set bits (bit = 1 means spin down)."""
    s = np.arange(2**N, dtype=np.int64)
    return s[np.bitwise_count(s) == N - n_up]

def heisenberg_block(N, n_up, J=1.0, states=None):
    """Sparse periodic Heisenberg Hamiltonian in the block with n_up up spins (states=None) or on an arbitrary state list."""
    st = basis(N, n_up) if states is None else states
    D = len(st)
    bits = (st[:, None] >> np.arange(N)) & 1
    sgn = 1 - 2 * bits                                   # 2 S^z_i
    rows, cols, vals = [np.arange(D)], [np.arange(D)], [0.25 * J * np.sum(sgn * np.roll(sgn, -1, axis=1), axis=1)]
    for i in range(N):
        j = (i + 1) % N
        flip = bits[:, i] != bits[:, j]
        new = st[flip] ^ ((1 << i) | (1 << j))
        rows.append(np.nonzero(flip)[0])
        cols.append(np.searchsorted(st, new))
        vals.append(np.full(flip.sum(), 0.5 * J))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(D, D))
    return H, st

def heisenberg_full(N, J=1.0):
    return heisenberg_block(N, None, J, states=np.arange(2**N, dtype=np.int64))[0]

N = 10
Hfull = heisenberg_full(N)
ev_full = np.linalg.eigvalsh(Hfull.toarray())
blocks = {n: heisenberg_block(N, n)[0] for n in range(N + 1)}
ev_blocks = {n: np.linalg.eigvalsh(blocks[n].toarray()) for n in blocks}
ev_union = np.sort(np.concatenate(list(ev_blocks.values())))
block_dev = np.abs(ev_full - ev_union).max()
herm_dev = abs(Hfull - Hfull.T).max()
dims = [blocks[n].shape[0] for n in range(N + 1)]
print(f"N = {N}: block dimensions {dims} (sum {sum(dims)} = 2^N)")
print(f"max |full - union of blocks| = {block_dev:.2e};  Hermiticity |H - H^T| = {herm_dev:.1e}")

# SU(2): every level of block S^z = m+1 also appears in block S^z = m (lowering operator)
def contained(small, big, tol=1e-9):
    big = big.copy()
    for e in small:
        i = np.argmin(np.abs(big - e))
        if abs(big[i] - e) > tol:
            return False
        big = np.delete(big, i)
    return True
ladder_ok = all(contained(ev_blocks[N // 2 + m + 1], ev_blocks[N // 2 + m]) for m in range(N // 2))
# number of multiplets with total spin S = dim(S^z=S) - dim(S^z=S+1)
n_mult = {S: comb(N, N // 2 + S) - (comb(N, N // 2 + S + 1) if S < N // 2 else 0) for S in range(N // 2 + 1)}
check_dim = sum((2 * S + 1) * n for S, n in n_mult.items())
print(f"SU(2) ladder (block m+1 contained in block m): {ladder_ok};  multiplets per S: {n_mult}, sum (2S+1) n_S = {check_dim}")
''')

md(r"""
### 5.2 The Lanczos algorithm

Starting from a random vector $q_1$, Lanczos builds an orthonormal basis of the Krylov space $\{q_1,Hq_1,\dots,H^{m-1}q_1\}$ through the three-term recursion

$$
\beta_{j+1}q_{j+1}=Hq_j-\alpha_jq_j-\beta_jq_{j-1},\qquad \alpha_j=q_j^\dagger Hq_j .
$$

In this basis $H$ is tridiagonal, $T_m=\text{tridiag}(\beta,\alpha,\beta)$. The lowest eigenvalue of $T_m$ converges to $E_0$ exponentially fast in $m$, at a rate set by the relative gap $(E_1-E_0)/(E_\text{max}-E_0)$ (Kaniel–Paige theory).
In finite precision the $q_j$ lose orthogonality once a Ritz value has converged. We therefore re-orthogonalize fully, which is affordable because $m\lesssim150$. Without it, the converged eigenvalue reappears as spurious duplicate ("ghost") Ritz values once the iteration continues well past convergence (Paige, 1976).
""")

code(r'''
def lanczos(H, m, rng, full_reorth=True):
    """Return the lowest Ritz value after each step 1..m, and the final Ritz vector."""
    D = H.shape[0]
    Q = np.zeros((m, D))
    q = rng.standard_normal(D); q /= np.linalg.norm(q)
    alpha, beta, ritz = [], [], []
    q_prev, b = np.zeros(D), 0.0
    for j in range(m):
        Q[j] = q
        w = H @ q
        a = q @ w
        w = w - a * q - b * q_prev
        if full_reorth:
            w -= Q[: j + 1].T @ (Q[: j + 1] @ w)
        alpha.append(a)
        b = np.linalg.norm(w)
        ritz.append(sla.eigvalsh_tridiagonal(np.array(alpha), np.array(beta))[0] if j > 0 else a)
        beta.append(b)
        q_prev, q = q, w / b
    theta, s = sla.eigh_tridiagonal(np.array(alpha), np.array(beta[:-1]))
    return np.array(ritz), Q.T @ s[:, 0], theta

rng = np.random.default_rng(6)
N = 16
H16, st16 = heisenberg_block(N, N // 2)
t0 = time.perf_counter()
E_ref, v_ref = spla.eigsh(H16, k=2, which="SA")
t_eigsh = time.perf_counter() - t0
t0 = time.perf_counter()
ritz, v_lan, theta_ro = lanczos(H16, 150, rng)
t_lan = time.perf_counter() - t0
lan_err = np.abs(ritz - E_ref[0])
it_conv = int(np.argmax(lan_err < 1e-10)) + 1
overlap = abs(v_lan @ v_ref[:, 0])
print(f"N = 16, D = {H16.shape[0]}: eigsh E0 = {E_ref[0]:.12f} ({t_eigsh:.2f} s), E1 = {E_ref[1]:.6f}")
print(f"hand Lanczos: |E - E0| < 1e-10 after {it_conv} steps; final error {lan_err[-1]:.1e}; |<v_lan|v_eigsh>| = {overlap:.12f} ({t_lan:.2f} s)")
ritz_noro, _, theta_noro = lanczos(H16, 150, np.random.default_rng(6), full_reorth=False)
ghosts = lambda th: int(np.sum(np.abs(th - E_ref[0]) < 1e-8))
print(f"without re-orthogonalization the lowest Ritz value still converges (error {abs(ritz_noro[-1] - E_ref[0]):.1e}),")
print(f"but after 150 steps T_m has {ghosts(theta_noro)} eigenvalues within 1e-8 of E0 (spurious 'ghost' copies) vs {ghosts(theta_ro)} with re-orthogonalization")
''')

md(r"""
### 5.3 Properties of the ground state

* **Singlet.** In the $S^z=0$ block $\mathbf S^2_\text{tot}=S^-S^++S^z(S^z+1)=S^-S^+$, so $\langle\mathbf S^2\rangle=\|S^+\psi_0\|^2$. A singlet means $S^+\psi_0=0$.
* **Marshall sign.** Every amplitude multiplied by $(-1)^{n^A_\uparrow}$ (sublattice $A$ = even sites) must have the same sign.
* **Lieb–Mattis.** The lowest energy of block $S^z=m$ equals $E_0(S{=}m)$ and must increase with $m$.
* **One magnon.** The block with a single down spin must reproduce $E_\text{FM}+J(\cos k-1)$ exactly.
""")

code(r'''
def s_plus(N, n_up):
    """Sparse S^+_tot mapping block n_up -> n_up + 1."""
    a, b = basis(N, n_up), basis(N, n_up + 1)
    r, c = [], []
    for i in range(N):
        down = ((a >> i) & 1) == 1
        r.append(np.searchsorted(b, a[down] ^ (1 << i))); c.append(np.nonzero(down)[0])
    r, c = np.concatenate(r), np.concatenate(c)
    return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(b), len(a)))

maskA = lambda N: sum(1 << i for i in range(0, N, 2))
gs_rows = []
for N in (8, 12, 16, 20):
    H, st = heisenberg_block(N, N // 2)
    e, v = spla.eigsh(H, k=1, which="SA")
    psi = v[:, 0]
    S2 = np.linalg.norm(s_plus(N, N // 2) @ psi) ** 2
    n_up_A = N // 2 - np.bitwise_count(st & maskA(N))        # up spins on even sites
    signed = psi * (-1.0) ** n_up_A
    marshall = bool(np.all(signed > -1e-12) or np.all(signed < 1e-12))
    gs_rows.append((N, e[0], S2, marshall))
    print(f"N = {N:2d}: E0 = {e[0]:.10f}, <S^2> = {S2:.1e}, Marshall sign rule satisfied: {marshall}")
singlet_ok = all(r[2] < 1e-20 for r in gs_rows) and all(r[3] for r in gs_rows)

# Lieb-Mattis ordering, N = 12
N = 12
Emin = [spla.eigsh(heisenberg_block(N, N // 2 + m)[0], k=1, which="SA")[0][0] if comb(N, N // 2 + m) > 20
        else np.linalg.eigvalsh(heisenberg_block(N, N // 2 + m)[0].toarray())[0] for m in range(N // 2 + 1)]
lm_ok = bool(np.all(np.diff(Emin) > 0))
print("N = 12, lowest energy for S = 0..6:", np.round(Emin, 6), " monotone:", lm_ok)

# one magnon, N = 12
Hm, _ = heisenberg_block(N, N - 1)
k = 2 * np.pi * np.arange(N) / N
magnon_dev = np.abs(np.sort(np.linalg.eigvalsh(Hm.toarray())) - np.sort(N / 4 + J * (np.cos(k) - 1))).max()
print(f"one-magnon spectrum vs E_FM + J(cos k - 1): max deviation {magnon_dev:.1e}")
''')

md(r"""
### 5.4 Energy per site and the gap, up to $N=20$

For each even $N$ we compute the lowest state of the $S^z=0$ block (the singlet ground state) and of the $S^z=1$ block (the lowest triplet) with `eigsh`. The energies are then extrapolated with $e_N=e_\infty+a/N^2+b/N^4$.
""")

code(r'''
Ns = np.arange(8, 21, 2)
eN, gapN, corr = [], [], {}
t0 = time.perf_counter()
for N in Ns:
    H0, st = heisenberg_block(N, N // 2)
    e0, v0 = spla.eigsh(H0, k=1, which="SA", tol=1e-12)
    e1 = spla.eigsh(heisenberg_block(N, N // 2 + 1)[0], k=1, which="SA", tol=1e-12)[0]
    eN.append(e0[0] / N); gapN.append(e1[0] - e0[0])
    szs = 0.5 - ((st[:, None] >> np.arange(N)) & 1)
    p2 = v0[:, 0] ** 2
    corr[N] = np.array([p2 @ (szs[:, 0] * szs[:, r]) for r in range(N)])
eN, gapN = np.array(eN), np.array(gapN)
print(f"ED for N = 8..20 in {time.perf_counter() - t0:.1f} s")
print(" N     dim(S^z=0)   E0/N             N*gap")
for N, e, g in zip(Ns, eN, gapN):
    print(f"{N:3d} {comb(N, N // 2):10d}   {e:.10f}   {N * g:.6f}")

A = np.vstack([np.ones(4), Ns[-4:] ** -2.0, Ns[-4:] ** -4.0]).T
coef = np.linalg.lstsq(A, eN[-4:], rcond=None)[0]
A1 = np.vstack([np.ones(3), Ns[-3:] ** -2.0]).T
coef1 = np.linalg.lstsq(A1, eN[-3:], rcond=None)[0]
print(f"\nextrapolation a + b/N^2         (N = 16..20): e_inf = {coef1[0]:.8f}, error {coef1[0] - E_BETHE:+.2e}")
print(f"extrapolation a + b/N^2 + c/N^4 (N = 14..20): e_inf = {coef[0]:.8f}, error {coef[0] - E_BETHE:+.2e}")
print(f"raw N = 20 error: {eN[-1] - E_BETHE:+.2e};  fitted 1/N^2 coefficient {coef[1]:.4f} vs CFT -pi^2/12 = {-np.pi**2 / 12:.4f}")
print(f"N*gap increases monotonically toward pi^2/2 = {np.pi**2 / 2:.4f}: {bool(np.all(np.diff(Ns * gapN) > 0) and (Ns * gapN).max() < np.pi**2 / 2)}")
extrap_ok = abs(coef[0] - E_BETHE) < 1e-5 and abs(coef1[0] - E_BETHE) < 1e-4 and np.all(np.diff(eN) > 0)
gap_ok = bool(np.all(np.diff(Ns * gapN) > 0) and (Ns * gapN).max() < np.pi**2 / 2)
''')

md(r"""
### 5.5 Spin–spin correlations

Two exact sum rules hold in a finite singlet: $C(0)=\frac14$ and $\sum_rC(r)=\langle S^z_0S^z_\text{tot}\rangle=0$. SU(2) invariance also implies $E_0/N=3JC(1)$. The nearest- and next-nearest-neighbour correlations are extrapolated in $1/N^2$
and compared with the Bethe-ansatz values $\frac13(\frac14-\ln2)$ and Takahashi's $\frac1{12}-\frac43\ln2+\frac34\zeta(3)$.
""")

code(r'''
C1_exact = E_BETHE / 3
C2_exact = 1 / 12 - 4 / 3 * np.log(2) + 0.75 * zeta(3)
sum_dev = max(abs(corr[N].sum()) for N in Ns)
c0_dev = max(abs(corr[N][0] - 0.25) for N in Ns)
su2_dev = max(abs(3 * corr[N][1] - e) for N, e in zip(Ns, eN))
refl_dev = max(np.abs(corr[N][1:] - corr[N][1:][::-1]).max() for N in Ns)
print(f"sum rules: max|C(0) - 1/4| = {c0_dev:.1e}, max|sum_r C(r)| = {sum_dev:.1e}, max|3C(1) - E0/N| = {su2_dev:.1e}, max|C(r) - C(N-r)| = {refl_dev:.1e}")

C1 = np.array([corr[N][1] for N in Ns]); C2 = np.array([corr[N][2] for N in Ns])
A1 = np.vstack([np.ones(3), Ns[-3:] ** -2.0]).T
C1_inf = np.linalg.lstsq(A1, C1[-3:], rcond=None)[0][0]
C2_inf = np.linalg.lstsq(A1, C2[-3:], rcond=None)[0][0]
print(f"<S^z_0 S^z_1>: N=20 {C1[-1]:.6f}, extrapolated {C1_inf:.6f}, exact {C1_exact:.6f}")
print(f"<S^z_0 S^z_2>: N=20 {C2[-1]:.6f}, extrapolated {C2_inf:.6f}, Takahashi {C2_exact:.6f}")
C20 = corr[20]
print("N = 20, C(r) for r = 0..10:", np.round(C20[:11], 5))
alt_ok = bool(np.all(np.sign(C20[1:11]) == (-1.0) ** np.arange(1, 11)))
corr_ok = (sum_dev < 1e-10 and c0_dev < 1e-12 and su2_dev < 1e-9 and refl_dev < 1e-10 and alt_ok
           and abs(C1_inf - C1_exact) < 2e-4 and abs(C2_inf - C2_exact) < 2e-4)
print("correlation checks:", corr_ok)
''')

md(r"""
## 6. Comparison of numerical methods and analytical results
""")

code(r'''
print(f"{'quantity':48s} {'numerical':>14s} {'exact':>14s} {'deviation':>10s}")
rows = [
    ("full vs block spectrum (N = 10)", block_dev, 0.0),
    ("<S^2> of ground state (N = 20)", gs_rows[-1][2], 0.0),
    ("one-magnon dispersion (N = 12)", magnon_dev, 0.0),
    ("e_inf, 3-term extrapolation", coef[0], E_BETHE),
    ("<S^z_0 S^z_1>, extrapolated", C1_inf, C1_exact),
    ("<S^z_0 S^z_2>, extrapolated", C2_inf, C2_exact),
    ("N*gap at N = 20 (-> pi^2/2, log corrections)", 20 * gapN[-1], np.pi**2 / 2),
]
for name, num, ex in rows:
    print(f"{name:48s} {num:14.8f} {ex:14.8f} {abs(num - ex):10.1e}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
x = Ns ** -2.0
xx = np.linspace(0, x.max() * 1.05, 100)
ax[0, 0].plot(x, eN, "o", label="ED, $S^z=0$ block")
ax[0, 0].plot(xx, coef[0] + coef[1] * xx + coef[2] * xx**2, "-", lw=1, label="fit $e_\\infty+a/N^2+b/N^4$")
ax[0, 0].plot(xx, E_BETHE - np.pi**2 / 12 * xx, "--", lw=1, label="CFT slope $-\\pi^2/12$")
ax[0, 0].axhline(E_BETHE, color="k", lw=0.8, ls=":")
ax[0, 0].text(0.0004, E_BETHE + 0.0003, "$\\frac{1}{4}-\\ln 2$")
ax[0, 0].set(xlabel="$1/N^2$", ylabel="$E_0/NJ$", title="Energy per site $\\to$ Bethe ansatz")
ax[0, 0].legend(fontsize=8)

ax[0, 1].plot(Ns, Ns * gapN, "s-", label="ED $N\\Delta_N$")
ax[0, 1].axhline(np.pi**2 / 2, color="k", ls=":", label="$\\pi^2/2$ (CFT, $N\\to\\infty$)")
ax[0, 1].set(xlabel="$N$", ylabel="$N\\Delta_N/J$", title="Singlet–triplet gap closes as $1/N$", ylim=(4, 5.1))
ax[0, 1].legend(fontsize=8)

r = np.arange(1, 11)
d = 20 / np.pi * np.sin(np.pi * r / 20)                 # conformal chord distance on the ring
for par, mk in ((1, "o"), (0, "s")):
    sel = r % 2 == par
    ax[1, 0].loglog(d[sel], np.abs(C20[1:11][sel]), mk, label=f"$|C(r)|$, $N=20$, {'odd' if par else 'even'} $r$")
ax[1, 0].loglog(d, 0.15 / d, "--", lw=1, label="$\\propto 1/d$")
ax[1, 0].set(xlabel="chord distance $d=\\frac{N}{\\pi}\\sin\\frac{\\pi r}{N}$", ylabel="$|\\langle S^z_0S^z_r\\rangle|$", title="Staggered power-law correlations")
ax[1, 0].legend(fontsize=8)

ax[1, 1].semilogy(np.arange(1, len(lan_err) + 1), lan_err + 1e-16, label="full re-orthogonalization")
ax[1, 1].semilogy(np.arange(1, len(ritz_noro) + 1), np.abs(ritz_noro - E_ref[0]) + 1e-16, "--", label="plain three-term recursion")
ax[1, 1].set(xlabel="Lanczos step $m$", ylabel="$|\\theta_1^{(m)}-E_0|$", title="Lanczos convergence, $N=16$ ($D=12\\,870$)")
ax[1, 1].legend(fontsize=8)
fig.tight_layout()
plt.show()
''')

# >>> added: interactive laboratory
md(r"""
### 7.1 Interactive parameter laboratory: magnetization and susceptibility of a spin ring

Full diagonalization of the ring $H=\sum_j[1+(-1)^j\delta]\left(S^x_jS^x_{j+1}+S^y_jS^y_{j+1}+\Delta S^z_jS^z_{j+1}\right)-hS^z$ with $J=1$. Parameters: length, anisotropy $\Delta$, bond alternation $\delta$ and temperature.

**Experiments:** (1) At low temperature, count the magnetization steps and find the saturation field for $\Delta=1$. Does it depend on $N$? (2) Turn on the alternation: a plateau at $M=0$ appears. What does its width measure? (3) Set $\Delta=-1$ or below. What is the ground state now? (4) Raise the temperature until the steps disappear. Which energy scale controls this?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_spin_ring(sites=8, anisotropy=1.0, alternation=0.0, temperature=0.1):
    states = np.arange(2**sites); up = np.array([bin(s).count("1") for s in states]); ev, mz = [], []
    for n_up in range(sites // 2 + 1):                                      # blocks with Sz <= 0; the others follow by symmetry
        st = states[up == n_up]; pos = {s: i for i, s in enumerate(st)}; h = np.zeros((len(st), len(st)))
        for j in range(sites):
            jj = (j + 1) % sites; c = 1 + (-1) ** j * alternation
            for i, s in enumerate(st):
                if (s >> j & 1) == (s >> jj & 1):
                    h[i, i] += c * anisotropy / 4
                else:
                    h[i, i] -= c * anisotropy / 4; h[pos[s ^ (1 << j) ^ (1 << jj)], i] += c / 2
        w = np.linalg.eigvalsh(h); m = n_up - sites / 2
        for sign in ((1,) if m == 0 else (1, -1)):
            ev.append(w); mz.append(np.full(len(w), sign * m))
    ev, mz = np.concatenate(ev), np.concatenate(mz)
    def thermal(field, temp):
        x = -(ev - field * mz) / temp; p = np.exp(x - x.max()); p /= p.sum(); m1 = p @ mz
        return m1 / sites, (p @ mz**2 - m1**2) / temp / sites
    hs = np.linspace(0, 4, 300); ts = np.linspace(0.05, 3, 150); fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(hs, [thermal(f, temperature)[0] for f in hs]); ax[0].set(xlabel="field $h/J$", ylabel="magnetization per site", ylim=(-0.01, 0.52), title=f"$k_BT/J={temperature:g}$")
    chi = [thermal(0, t_)[1] for t_ in ts]; ax[1].plot(ts, chi); ax[1].plot(ts, 0.25 / ts, "k:", label="Curie law"); ax[1].set(xlabel="$k_BT/J$", ylabel="susceptibility per site", ylim=(0, 1.3 * max(max(chi[20:]), 0.05))); ax[1].legend()
    plt.tight_layout(); plt.show()
    e0 = ev.min(); print(f"ground-state energy per site {e0 / sites:.5f}; its |Sz| = {np.abs(mz[ev < e0 + 1e-9]).max():g}; susceptibility maximum at k_B T/J = {ts[int(np.argmax(chi))]:.2f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_spin_ring, sites=widgets.Dropdown(options=[8, 4, 6, 10], value=8),
                     anisotropy=widgets.FloatSlider(value=1.0, min=-2.0, max=3.0, step=0.1, continuous_update=False),
                     alternation=widgets.FloatSlider(value=0.0, min=0.0, max=0.9, step=0.05, continuous_update=False),
                     temperature=widgets.FloatSlider(value=0.1, min=0.02, max=2.0, step=0.02, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_spin_ring()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Quantum fluctuations are large.** The exact energy per bond, $\frac14-\ln2\approx-0.443J$, lies 77 % below the classical Néel value $-0.25J$. This is close to the energy $-0.375J$ per bond of isolated singlet dimers. The ground state is neither a Néel state nor a dimer crystal:
it resonates between singlet coverings, and correlations decay as a power law, $C(r)\sim(-1)^r\sqrt{\ln r}/r$, instead of saturating.

**Finite-size scaling is controlled by conformal invariance.** The leading $1/N^2$ correction to $e_N$ is fixed by $c$ and $v$, which is why extrapolations from $N\leq20$ reach $10^{-6}$. The gap $\Delta_N\propto1/N$ shows that the infinite chain is gapless. In the plot, $N\Delta_N$ creeps towards $\pi^2/2$ because of the marginal
operator's logarithm, a warning that naive polynomial extrapolation can fail for critical systems.

**Symmetry is both a tool and a test.** $S^z$ blocks cut the matrix dimension by a factor of 6 at $N=20$. The SU(2) multiplet structure, the singlet ground state, the Marshall signs and the Lieb–Mattis ordering are exact statements, so they make sharp tests of the code. They also have physical consequences: the Marshall sign makes the ground state
free of the sign problem in quantum Monte Carlo.

**Integer vs half-integer spin.** Haldane (1983) predicted that integer-spin chains are gapped. The spin-1 chain has $\Delta_H\approx0.41J$ (White and Huse, 1993), while half-integer chains such as this one are gapless (Lieb–Schultz–Mattis theorem). Research challenge L3 tests this numerically.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: a copper salt that is a Heisenberg chain

**Problem.** In copper pyrazine dinitrate, Cu(C$_4$H$_4$N$_2$)(NO$_3$)$_2$, the Cu$^{2+}$ ions form nearly ideal spin-½ chains. Neutron scattering gives $J=0.90$ meV, and $g=2.13$ along the relevant direction (Hammar et al., *Phys. Rev. B* **59**, 1008, 1999). You plan an experiment: which magnet is needed to polarize the crystal completely, and at which temperature does the susceptibility have its maximum?

**Theory.** Above the saturation field all spins are parallel. One flipped spin (magnon, §4.2) costs $g\mu_BB-J(1-\cos k)$, which vanishes first at $k=\pi$, so $g\mu_BB_s=2J$ *exactly*, for any even ring. For the susceptibility we diagonalize rings with 6–12 spins at zero field. Even and odd effects are small at $k_BT\gtrsim0.5J$, so the maximum converges quickly to the Bonner–Fisher value of the infinite chain, $k_BT_\text{max}=0.641J$.
""")

code(r'''
from scipy import constants as SI

def ring_blocks(n_s):
    """Eigenvalues (units of J) and Sz of the Heisenberg ring, block by block (vectorized over the basis)."""
    st_all = np.arange(2**n_s); n_up_all = sum((st_all >> j) & 1 for j in range(n_s)); ev_all, sz_all = [], []
    for nu in range(n_s // 2 + 1):
        st = st_all[n_up_all == nu]; Hb = np.zeros((len(st), len(st))); col = np.arange(len(st))
        for j in range(n_s):
            jn = (j + 1) % n_s; differ = ((st >> j) & 1) != ((st >> jn) & 1)
            Hb[col, col] += np.where(differ, -0.25, 0.25)
            Hb[np.searchsorted(st, st[differ] ^ ((1 << j) | (1 << jn))), col[differ]] += 0.5
        w_b = np.linalg.eigvalsh(Hb); m_b = nu - n_s / 2
        for sg in ((1,) if m_b == 0 else (1, -1)):
            ev_all.append(w_b); sz_all.append(np.full(len(w_b), sg * m_b))
    return np.concatenate(ev_all), np.concatenate(sz_all)

def ring_thermo(levels_r, field, temp):
    """Magnetization and susceptibility per site (units J, g mu_B = 1)."""
    e_r, m_r = levels_r; x = -(e_r - field * m_r) / temp; p = np.exp(x - x.max()); p /= p.sum(); m1 = p @ m_r
    return m1, (p @ m_r**2 - m1**2) / temp

J_cu, g_cu = 0.90e-3 * SI.e, 2.13
muB_cu = SI.physical_constants["Bohr magneton"][0]
T_grid = np.linspace(0.4, 1.0, 601); T_peak, h_sat = {}, {}
for n_s in (6, 8, 10, 12):
    lev_r = ring_blocks(n_s)
    T_peak[n_s] = T_grid[np.argmax([ring_thermo(lev_r, 0, t_)[1] for t_ in T_grid])]
    e_low = {m_: lev_r[0][lev_r[1] == m_].min() for m_ in (n_s / 2, n_s / 2 - 1)}
    h_sat[n_s] = e_low[n_s / 2] - e_low[n_s / 2 - 1]                        # field where the polarized state becomes the ground state
    print(f"N = {n_s:2d}: k_B T_max/J = {T_peak[n_s]:.3f}, saturation field g mu_B B_s/J = {h_sat[n_s]:.10f}")
B_sat = 2 * J_cu / (g_cu * muB_cu); T_max_cu = T_peak[12] * J_cu / SI.k
print(f"\nJ/k_B = {J_cu / SI.k:.1f} K -> saturation field {B_sat:.1f} T, susceptibility maximum at {T_max_cu:.1f} K")
b_plot = np.linspace(0, 20, 200)
plt.figure(figsize=(7, 3.7))
for T_K in (0.5, 2.0, 5.0):
    plt.plot(b_plot, [2 * ring_thermo(lev_r, g_cu * muB_cu * b / J_cu, SI.k * T_K / J_cu)[0] / 12 for b in b_plot], label=f"{T_K} K")
plt.axvline(B_sat, color="k", ls=":"); plt.xlabel("magnetic field (T)"); plt.ylabel("magnetization / saturation"); plt.legend(title="ring with 12 spins"); plt.tight_layout(); plt.show()
m_5K = 2 * ring_thermo(lev_r, 2.0, SI.k * 5.0 / J_cu)[0] / 12
print(f"at the saturation field and 5 K the magnetization is only {m_5K:.0%} of its maximum")
''')

md(r"""
**Conclusion.** A field of 14.6 T saturates the magnetization, so a standard superconducting laboratory magnet is sufficient. This is unusual, and it explains why the compound is a popular model system: typical copper oxides have $J/k_B$ of more than 1 000 K and would need fields of more than a thousand tesla. The susceptibility maximum should appear at 6.7 K, and measuring it gives an independent value of $J$.
The temperature matters as much as the field. At 5 K the magnetization at $B_s$ is only 69 % of its maximum, so the experiment should run well below 1 K to see the sharp approach to saturation. The steps in the coldest curve are a finite-size effect of the ring with 12 spins; an infinite chain has a smooth curve with infinite slope at $B_s$ for $T\to0$.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does conservation of $S^z_\text{tot}$ (but not of $\mathbf S^2$) make the Hamiltonian block diagonal in the product basis?
2. Explain why the lowest state of block $S^z=m$ has total spin exactly $S=m$ (use Lieb–Mattis).
3. Why does loss of orthogonality not spoil the converged lowest Ritz value, but produce duplicate ("ghost") copies of it later?

### B. Guided mathematical exercises
4. Derive the $N=4$ spectrum from $H=\frac J2[\mathbf S_\text{tot}^2-\mathbf S_A^2-\mathbf S_B^2]$, including all multiplicities, and compare with the SymPy output.
5. Show that the unitary $U=\exp(i\pi\sum_{i\in A}S^z_i)$ flips the sign of the $S^+S^-$ terms on a bipartite lattice.
6. Two-magnon problem: write the Bethe ansatz for $N$ spins with two flipped spins and derive the bound-state condition (ferromagnetic case).

### C. Programming exercises
7. Add translation symmetry (momentum blocks) and reach $N=24$; identify the momentum of the ground state for $N=4n$ and $N=4n+2$.
8. Implement the open chain and show that the $1/N$ boundary energy spoils the $1/N^2$ extrapolation.

### D. Numerical investigation
9. Add a next-nearest-neighbour coupling $J_2$ and find the Majumdar–Ghosh point $J_2=J/2$, where the dimer states are exact ground states with $E_0/N=-\frac38J$.
10. Compute the dynamical structure factor $S(\pi,\omega)$ with the Lanczos continued fraction for $N=20$, and compare with the two-spinon lower boundary $\omega_L(q)=\frac\pi2J|\sin q|$.

### E. Independent problem
11. **Anisotropy.** For the XXZ chain $J[S^xS^x+S^yS^y+\Delta S^zS^z]$, track the gap and $e_N$ as $\Delta$ crosses 1. Where does the Néel phase begin, and how is the gap opening visible for $N\leq20$?
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.4 for the XX chain ($\Delta=0$). It maps to free fermions, with $e_\infty=-1/\pi$. Compare the extrapolation accuracy with the isotropic case.

### Level 2 — Independent investigation: logarithmic corrections
Fit $N\Delta_N=\frac{\pi^2}2\big(1-\frac{a}{\ln N+b}\big)$ to the data of §5.4. Is the result consistent with the renormalization-group prediction (Affleck et al., 1989)? How do the fitted parameters change if you drop the smallest chains?

### Level 3 — Research question: the Haldane gap
*Hypothesis:* "For the spin-1 Heisenberg chain, the gap between the singlet ground state and the lowest triplet converges exponentially in $N$ to a finite value $\Delta_H\approx0.41J$, whereas for spin-1/2 $N\Delta_N$ stays finite (gapless)."

Generalize the block construction to spin 1 (three states per site, $S^+|m\rangle=\sqrt{2-m(m+1)}|m+1\rangle$) and reach $N=14$–16 with `eigsh`. Fit $\Delta_N=\Delta_H+c\,e^{-N/\xi}$, and compare with White and Huse (1993): $\Delta_H=0.41048J$, $\xi\approx6$. Explain the role of the edge spins in open chains (AKLT picture).
""")

md(r"""
## 11. References

### Foundational
1. H. Bethe, "Zur Theorie der Metalle. I. Eigenwerte und Eigenfunktionen der linearen Atomkette", *Z. Phys.* **71**, 205 (1931).
2. L. Hulthén, "Über das Austauschproblem eines Kristalles", *Ark. Mat. Astron. Fys.* **26A**, No. 11 (1938).
3. W. Marshall, "Antiferromagnetism", *Proc. R. Soc. A* **232**, 48 (1955).
4. E. Lieb and D. Mattis, "Ordering energy levels of interacting spin systems", *J. Math. Phys.* **3**, 749 (1962).
5. J. des Cloizeaux and J. J. Pearson, "Spin-wave spectrum of the antiferromagnetic linear chain", *Phys. Rev.* **128**, 2131 (1962).
6. M. Takahashi, "Half-filled Hubbard model at low temperature", *J. Phys. C* **10**, 1289 (1977).
7. C. Lanczos, "An iteration method for the solution of the eigenvalue problem of linear differential and integral operators", *J. Res. Natl. Bur. Stand.* **45**, 255 (1950).
8. F. D. M. Haldane, "Nonlinear field theory of large-spin Heisenberg antiferromagnets", *Phys. Rev. Lett.* **50**, 1153 (1983).

### Further reading (optional)
9. C. C. Paige, "Error analysis of the Lanczos algorithm for tridiagonalizing a symmetric matrix", *IMA J. Appl. Math.* **18**, 341 (1976).
10. H. W. J. Blöte, J. L. Cardy and M. P. Nightingale, *Phys. Rev. Lett.* **56**, 742 (1986); I. Affleck, *Phys. Rev. Lett.* **56**, 746 (1986).
11. I. Affleck, D. Gepner, H. J. Schulz and T. Ziman, "Critical behaviour of spin-s Heisenberg antiferromagnetic chains", *J. Phys. A* **22**, 511 (1989).
12. S. R. White and D. A. Huse, "Numerical renormalization-group study of low-lying eigenstates of the antiferromagnetic S = 1 Heisenberg chain", *Phys. Rev. B* **48**, 3844 (1993).
13. L. D. Faddeev and L. A. Takhtajan, "What is the spin of a spin wave?", *Phys. Lett. A* **85**, 375 (1981).
14. B. Lake, D. A. Tennant, C. D. Frost and S. E. Nagler, "Quantum criticality and universal scaling of a quantum antiferromagnet", *Nature Mater.* **4**, 329 (2005).
15. A. W. Sandvik, "Computational studies of quantum spin systems", *AIP Conf. Proc.* **1297**, 135 (2010).
""")

self_test_cell(B, r'''
checks["real problem: Heisenberg chain compound (B_s = 2J/g mu_B exactly, T_max near 0.641 J)"] = all(abs(v - 2) < 1e-10 for v in h_sat.values()) and abs(T_peak[12] - 0.641) < 0.02 and abs(B_sat - 14.6) < 0.1  # added: real-world
checks["SymPy: N=2 and N=4 spectra, one-magnon energies"] = sym_ok
checks["full ED = union of S^z blocks; SU(2) ladder; Hermitian"] = block_dev < 1e-12 and ladder_ok and herm_dev == 0 and check_dim == 2**10
checks["hand Lanczos = eigsh (energy 1e-10, vector overlap); no ghosts with re-orthogonalization"] = lan_err[-1] < 1e-10 and overlap > 1 - 1e-8 and ghosts(theta_ro) == 1 and ghosts(theta_noro) >= 2
checks["singlet ground state and Marshall sign (N = 8..20)"] = singlet_ok
checks["Lieb-Mattis ordering; exact one-magnon dispersion"] = lm_ok and magnon_dev < 1e-12
checks["E0/N extrapolates to 1/4 - ln 2 (< 1e-5); N*gap rises below pi^2/2"] = extrap_ok and gap_ok
checks["correlation sum rules, SU(2), Takahashi C(2)"] = corr_ok
''')

OUTPUT = B.save("notebooks/07_advanced_quantum_models/ADV-06_heisenberg_chain.ipynb")
