"""Builder for 3D-01: Particle in a Three-Dimensional Box."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("3D-01", "Particle in a Three-Dimensional Box", module=3, week=7)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Free particle confined to a rectangular box with impenetrable walls"),
    ("Analytical methods", "Separation of variables; degeneracy counting (symmetry and accidental); Weyl's law"),
    ("Numerical methods", "Sparse Kronecker-sum FD Hamiltonian, Lanczos (`eigsh`), reuse of separable 1D solutions, cost comparison"),
    ("Prerequisites", "QM-01 (1D box, FD Hamiltonian), QM-00 (sparse matrices)"),
    ("Packages", "`numpy`, `scipy.sparse`, `scipy.linalg`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 400 MB RAM, about 30 s"),
], ["Kronecker sums", "Sparse Lanczos", "Separable solutions", "Degeneracy analysis"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Solve** the 3D box by separation of variables and **count degeneracies**, distinguishing symmetry degeneracies from accidental ones.
2. **Construct** the 3D finite-difference Hamiltonian as a Kronecker sum $H=H_x\oplus H_y\oplus H_z$ in sparse format, and diagonalize it with Lanczos.
3. **Prove and verify numerically** that the eigenvalues of a Kronecker sum are sums of 1D eigenvalues, and use this to replace a 3D computation with three 1D computations.
4. **Explain** which degeneracies survive discretization: cubic symmetry is kept exactly, while accidental degeneracies split as $O(h^2)$.
5. **Compare** the counting function $N(E)$ with Weyl's law, and look at level statistics of a generic (integrable) box.
""")

md(r"""
## 2. Physical background

The 3D box is the simplest model of confinement in three dimensions. It describes the free electron gas in a metal (Sommerfeld model), the density of states of
photons in a cavity (Planck's law), and the quantized levels of semiconductor quantum dots. Its spectrum shows how **symmetry produces degeneracy**: in a cube,
permuting the axes leaves the box invariant, so the states $(n_x,n_y,n_z)$ and their permutations have equal energy. Some degeneracies are **accidental**. They arise
from number theory, for example $1^2+1^2+5^2=3^2+3^2+3^2$, and not from any geometric symmetry.

Computationally, the 3D box is the first problem in this course where the matrix size grows as $N^3$. Exploiting **structure** (separability, sparsity) turns an
impossible dense problem into a trivial one.

**Questions investigated**

1. What is the degeneracy pattern of a cube, and which degeneracies are accidental?
2. How do sparse 3D and separable 1D computations compare in accuracy and cost?
3. How many states lie below energy $E$, and how are the levels of a generic box distributed?
""")

md(r"""
## 3. Mathematical formulation

$$
-\frac{\hbar^2}{2m}\nabla^2\psi=E\psi\quad\text{in }(0,L_x)\times(0,L_y)\times(0,L_z),\qquad \psi=0\text{ on the walls}.
$$

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$, $m$ | units | 1 |
| $L_x,L_y,L_z$ | box edges | cube: $1,1,1$; square prism: $1,1,2^{1/3}$; generic: $1,2^{1/3},3^{1/3}$ |
| $N$ | interior grid points per direction | 10 … 30 (3D), up to $10^3$ (separable) |
| $h_i=L_i/(N+1)$ | grid spacing | — |
""")

code(STANDARD_IMPORTS + r'''
from collections import Counter
from scipy.linalg import eigh_tridiagonal

HBAR = MASS = 1.0
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Separation of variables

The ansatz $\psi=X(x)Y(y)Z(z)$ splits the equation into three 1D box problems:

$$
\psi_{n_xn_yn_z}=\sqrt{\frac{8}{L_xL_yL_z}}\sin\frac{n_x\pi x}{L_x}\sin\frac{n_y\pi y}{L_y}\sin\frac{n_z\pi z}{L_z},\qquad
E=\frac{\pi^2\hbar^2}{2m}\Big(\frac{n_x^2}{L_x^2}+\frac{n_y^2}{L_y^2}+\frac{n_z^2}{L_z^2}\Big),\quad n_i\geq1.
$$

### 4.2 Degeneracies of the cube

For $L_x=L_y=L_z=L$, $E=E_0(n_x^2+n_y^2+n_z^2)$ with $E_0=\pi^2\hbar^2/2mL^2$. **Symmetry degeneracy** comes from permutations of $(n_x,n_y,n_z)$. It is 1 if all three are equal, 3 if two are equal,
and 6 if all differ. These are the sizes of the orbits of $(n_x,n_y,n_z)$ under permutations of the axes. (Fine print: the irreducible representations of the cube group $O_h$ have
dimension at most 3. A sixfold level therefore combines two irreducible representations, and its full degeneracy reflects the separability of the box as well as its geometric symmetry.)
**Accidental degeneracy** arises when different unordered triples have the same sum of squares, for example $\{1,1,5\}$ and $\{3,3,3\}$, both 27.

### 4.3 Kronecker sums

On a grid, $\psi_{ijk}$ is stored as a vector of length $N_xN_yN_z$ and the Laplacian becomes

$$
H=H_x\otimes I\otimes I+I\otimes H_y\otimes I+I\otimes I\otimes H_z\equiv H_x\oplus H_y\oplus H_z.
$$

If $H_xu_a=\lambda_au_a$ (and similarly for $y$, $z$), then $H(u_a\otimes v_b\otimes w_c)=(\lambda_a+\mu_b+\nu_c)(u_a\otimes v_b\otimes w_c)$. **The 3D FD spectrum is exactly the set of sums of 1D FD
eigenvalues.** Since the 1D FD eigenvalues are $\lambda_n=\frac{2\hbar^2}{mh^2}\sin^2\frac{n\pi h}{2L}=E_n\big(1-\frac{n^2\pi^2h^2}{12L^2}+\dots\big)$, the 3D levels shift by
$-\frac{\pi^4\hbar^2h^2}{24mL^4}\sum_in_i^4$.

* Permuted triples have the same $\sum n_i^4$, so **symmetry degeneracies are exact on the grid**.
* $\{1,1,5\}$ and $\{3,3,3\}$ have $\sum n_i^4=627$ and $243$, so the accidental degeneracy at 27 **splits** by $\frac{\pi^4h^2}{24}(627-243)=16\pi^4h^2$ (for $L=1$).
""")

code(r'''
x, y, z = smp.symbols("x y z", positive=True)
nx, ny, nz = smp.symbols("n_x n_y n_z", positive=True, integer=True)
Lx, Ly, Lz = smp.symbols("L_x L_y L_z", positive=True)
psi = smp.sin(nx * smp.pi * x / Lx) * smp.sin(ny * smp.pi * y / Ly) * smp.sin(nz * smp.pi * z / Lz)
E_sym = smp.pi**2 / 2 * (nx**2 / Lx**2 + ny**2 / Ly**2 + nz**2 / Lz**2)
resid = smp.simplify(-(smp.diff(psi, x, 2) + smp.diff(psi, y, 2) + smp.diff(psi, z, 2)) / 2 - E_sym * psi)
norm = smp.simplify(smp.integrate(psi.subs({nx: 2, ny: 1, nz: 3})**2, (x, 0, Lx), (y, 0, Ly), (z, 0, Lz)))
print("residual of the Schroedinger equation:", resid, "| integral of psi^2 for (2,1,3):", norm)
assert resid == 0 and smp.simplify(norm - Lx * Ly * Lz / 8) == 0


def box_levels(L, nmax=40):
    n = np.arange(1, nmax + 1)
    E = (np.pi**2 * HBAR**2 / (2 * MASS)) * (n[:, None, None]**2 / L[0]**2 + n[None, :, None]**2 / L[1]**2 + n[None, None, :]**2 / L[2]**2)
    return E


# cube degeneracy table from integer sums of squares
trip = Counter()
groups = {}
for a in range(1, 12):
    for b in range(1, 12):
        for c in range(1, 12):
            s = a * a + b * b + c * c
            trip[s] += 1
            groups.setdefault(s, set()).add(tuple(sorted((a, b, c))))
levels_cube = sorted(trip)[:14]
print(f"{'n^2 sum':>8} {'g':>3}  unordered triples")
for s in levels_cube:
    acc = "  <- accidental" if len(groups[s]) > 1 else ""
    print(f"{s:>8} {trip[s]:>3}  {sorted(groups[s])}{acc}")
assert trip[27] == 4 and groups[27] == {(1, 1, 5), (3, 3, 3)}
''')

md(r"""
## 5. Numerical methods

### 5.1 Sparse Kronecker-sum Hamiltonian and Lanczos

**Algorithm.** Build the 1D FD matrices, form the Kronecker sum with `scipy.sparse.kron`, and compute the lowest eigenpairs with `eigsh(which="SA")` (implicitly restarted Lanczos).
**Complexity.** The matrix has $N^3$ rows and $7N^3$ nonzeros, so each Lanczos step costs $O(N^3)$. Shift-invert would need a sparse LU factorization, which suffers from heavy
fill-in in 3D (cost roughly $O(N^6)$), so plain Lanczos is preferable here. A dense matrix would need $8N^6$ bytes, 3 GB already for $N=30$.
""")

code(r'''
def H_1d(N, Lb):
    h = Lb / (N + 1)
    t = HBAR**2 / (2 * MASS * h * h)
    return sp.diags([-t * np.ones(N - 1), 2 * t * np.ones(N), -t * np.ones(N - 1)], [-1, 0, 1], format="csr")


def H_3d(N, L):
    Hx, Hy, Hz = (H_1d(N, l) for l in L)
    I = sp.identity(N, format="csr")
    return (sp.kron(sp.kron(Hx, I), I) + sp.kron(sp.kron(I, Hy), I) + sp.kron(sp.kron(I, I), Hz)).tocsr()


def fd_1d_eigs(N, Lb):
    h = Lb / (N + 1)
    t = HBAR**2 / (2 * MASS * h * h)
    return eigh_tridiagonal(2 * t * np.ones(N), -t * np.ones(N - 1), eigvals_only=True)


def separable_levels(N, L, k):
    lx, ly, lz = (fd_1d_eigs(N, l) for l in L)
    return np.sort((lx[:, None, None] + ly[None, :, None] + lz[None, None, :]).ravel())[:k]


CUBE = (1.0, 1.0, 1.0)
N3 = 30
H = H_3d(N3, CUBE)
sym_dev = abs(H - H.T).max()
t0 = time.perf_counter()
ev3, vec3 = spla.eigsh(H, k=30, which="SA", tol=1e-12)
t_lanczos = time.perf_counter() - t0
order = np.argsort(ev3)
ev3, vec3 = ev3[order], vec3[:, order]
sep = separable_levels(N3, CUBE, 30)
E_exact = np.sort(box_levels(CUBE).ravel())[:30]
kron_dev = np.max(np.abs(ev3 - sep))
print(f"N = {N3}: matrix {H.shape[0]} x {H.shape[0]}, nnz = {H.nnz}, |H - H^T| = {sym_dev:.1e}, Lanczos time {t_lanczos:.1f} s")
print(f"max |3D Lanczos - sum of 1D FD eigenvalues| = {kron_dev:.1e}")
print(f"{'level':>5} {'Lanczos':>12} {'exact':>12} {'rel. error':>11}")
for i in range(0, 30, 3):
    print(f"{i:>5} {ev3[i]:>12.6f} {E_exact[i]:>12.6f} {(ev3[i] - E_exact[i]) / E_exact[i]:>11.2e}")
assert sym_dev == 0 and kron_dev < 1e-9
''')

md(r"""
The 3D Lanczos eigenvalues equal the sums of 1D FD eigenvalues to about $10^{-10}$ (the Lanczos tolerance). The relative discretization error grows from $10^{-3}$ for the ground state to about $10^{-2}$ for the 30th
level at $N=30$, as the $\sum n_i^4$ term predicts.

### 5.2 Degeneracies on the grid
""")

code(r'''
E0 = np.pi**2 / 2


def cluster(vals, tol):
    groups_, cur = [], [vals[0]]
    for v in vals[1:]:
        if v - cur[-1] < tol:
            cur.append(v)
        else:
            groups_.append(cur)
            cur = [v]
    groups_.append(cur)
    return groups_


g_num = [len(g) for g in cluster(ev3, 1e-8)][:-1]          # the last multiplet may be cut off at k = 30
g_exact = [trip[s] for s in levels_cube]
print("degeneracies from 3D Lanczos (complete multiplets among 30 states):", g_num)
print("degeneracies from n^2 sums               :", g_exact[:len(g_num)])
symm_spread = max(np.ptp(g) for g in cluster(ev3, 1e-8))
print(f"max spread within a symmetry multiplet: {symm_spread:.1e}")

# accidental level 27: split on the grid, predicted 16 pi^4 h^2 to leading order
print(f"{'N':>5} {'h':>9} {'split (1,1,5)-(3,3,3)':>22} {'16 pi^4 h^2':>12} {'ratio':>7}")
acc = []
for N in [50, 100, 200, 400, 800]:
    h = 1.0 / (N + 1)
    lam = fd_1d_eigs(N, 1.0)
    split = 3 * lam[2] - (2 * lam[0] + lam[4])
    acc.append((h, split))
    print(f"{N:>5} {h:>9.2e} {split:>22.6e} {16 * np.pi**4 * h**2:>12.6e} {split / (16 * np.pi**4 * h**2):>7.4f}")
acc_ratio = acc[-1][1] / (16 * np.pi**4 * acc[-1][0]**2)
assert g_num == g_exact[:len(g_num)] and symm_spread < 1e-8 and abs(acc_ratio - 1) < 1e-3
''')

md(r"""
Symmetry degeneracies (1, 3, 3, 3, 1, 6, …) are reproduced to the solver tolerance, because the grid respects the permutation symmetry of the cube. The accidental pair at
$27E_0$ is **split** by exactly the predicted $16\pi^4h^2$. It is not protected by any symmetry of the discrete problem. This is a general diagnostic: a degeneracy that is broken by
discretization (or by any generic perturbation) was not a symmetry degeneracy.

### 5.3 Convergence and Richardson extrapolation
""")

code(r'''
print(f"{'N':>6} {'E_111':>16} {'error':>11} {'Richardson':>16} {'error':>10}")
prev = None
conv = []
for N in [25, 50, 100, 200, 400, 800]:
    lam = fd_1d_eigs(N, 1.0)
    E111 = 3 * lam[0]
    h = 1.0 / (N + 1)
    rich = None
    if prev is not None:
        hp, Ep = prev
        rich = (hp**2 * E111 - h**2 * Ep) / (hp**2 - h**2)
    conv.append((h, E111 - 3 * E0))
    rstr = f"{rich:>16.12f} {rich - 3 * E0:>10.1e}" if rich is not None else ""
    print(f"{N:>6} {E111:>16.12f} {E111 - 3 * E0:>11.3e} {rstr}")
    prev = (h, E111)
hs, errs = np.array(conv).T
order_obs = np.polyfit(np.log(hs), np.log(np.abs(errs)), 1)[0]
print(f"observed order of convergence: {order_obs:.3f}")
assert abs(order_obs - 2) < 0.02
''')

md(r"""
### 5.4 Cost: 3D sparse versus separable 1D

For a separable problem, the 3D eigenproblem never needs to be formed: three $N\times N$ tridiagonal eigenproblems and a sort of $N^3$ sums give **every** 3D eigenvalue.
""")

code(r'''
print(f"{'N':>5} {'unknowns':>10} {'separable [s]':>14} {'Lanczos k=30 [s]':>17} {'shift-invert k=30 [s]':>22}")
cost = {}
for N in [10, 20, 30]:
    t0 = time.perf_counter(); s30 = separable_levels(N, CUBE, 30); ts = time.perf_counter() - t0
    Hn = H_3d(N, CUBE)
    t0 = time.perf_counter(); l30 = np.sort(spla.eigsh(Hn, k=30, which="SA", tol=1e-12, return_eigenvectors=False)); tl = time.perf_counter() - t0
    if N <= 20:
        t0 = time.perf_counter(); spla.eigsh(Hn.tocsc(), k=30, sigma=0.0, which="LM", return_eigenvectors=False); tsi = f"{time.perf_counter() - t0:22.2f}"
    else:
        tsi = f"{'(skipped: LU fill-in)':>22}"
    cost[N] = (ts, tl, np.max(np.abs(s30 - l30)))
    print(f"{N:>5} {N**3:>10} {ts:>14.4f} {tl:>17.2f} {tsi}")
for N in [100, 300]:
    t0 = time.perf_counter(); separable_levels(N, CUBE, 30); ts = time.perf_counter() - t0
    print(f"{N:>5} {N**3:>10} {ts:>14.4f} {'(impossible)':>17}")
assert all(c[2] < 1e-9 for c in cost.values())
''')

md(r"""
The separable route costs milliseconds even for $3\times10^7$ unknowns. The 3D sparse solver is general, because it works for non-separable potentials (3D-02 onwards, ADV),
but it scales much worse. **Always exploit separability when it exists, and use the separable case to validate general 3D codes.**

### 5.5 Rectangular boxes: lowering the symmetry
""")

code(r'''
def degeneracy_profile(L, n_levels=60, tol=1e-9):
    E = np.sort(box_levels(L).ravel())[:n_levels]
    return [len(g) for g in cluster(E / E[0], tol)]


prism = (1.0, 1.0, 2 ** (1 / 3))
generic = (1.0, 2 ** (1 / 3), 3 ** (1 / 3))
print("cube          :", degeneracy_profile(CUBE)[:16])
print("square prism  :", degeneracy_profile(prism)[:16])
print("generic box   :", degeneracy_profile(generic)[:16])
Eg = np.sort(box_levels(generic, 120).ravel())[:3000]
min_gap = np.min(np.diff(Eg)) / np.mean(np.diff(Eg))
print(f"generic box: smallest gap among 3000 levels / mean spacing = {min_gap:.2e}")
assert set(degeneracy_profile(prism)[:16]) <= {1, 2} and max(degeneracy_profile(generic)) == 1
''')

md(r"""
A square prism with incommensurate height ($L_z^2/L_x^2$ irrational) keeps only the $x\leftrightarrow y$ symmetry, so degeneracies are at most 2. A *commensurate* prism such as $1:1:2$ also has accidental degeneracies (Exercise 2). The generic box (squared edge ratios that are irrational and independent) has no
degeneracies, although its levels can come arbitrarily close to each other. That is the hallmark of an **integrable** system with Poisson level statistics (§7.3).

## 6. Comparison of numerical methods

| Method | What it computes | Cost | Scope |
|---|---|---|---|
| Analytical formula | all levels and states exactly | trivial | separable boxes only |
| Separable 1D FD | all $N^3$ FD levels | $O(N^2)$ + sort of $N^3$ | separable potentials $V=V_x+V_y+V_z$ |
| Sparse 3D Lanczos | lowest $k$ levels | $O(kN^3)$ per restart cycle | any potential |
| Shift-invert Lanczos | $k$ levels near a target | sparse LU, $\sim O(N^6)$ in 3D | interior eigenvalues, small $N$ |
| Dense diagonalization | everything | $O(N^9)$ time, $O(N^6)$ memory | hopeless beyond $N\approx12$ |
""")

code(r'''
print(f"Kronecker check: max |Lanczos - separable| = {kron_dev:.1e}")
print(f"ground-state FD error at N = 30: {(ev3[0] - 3 * E0) / (3 * E0):.2e} (relative)")
print(f"accidental splitting / prediction at N = 800: {acc_ratio:.5f}")
print(f"Lanczos time N = 30: {cost[30][1]:.2f} s;  separable N = 30: {cost[30][0] * 1e3:.2f} ms")
''')

md(r"""
## 7. Visualization

### 7.1 Level diagrams
""")

code(r'''
fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
for ax, (name, L) in zip(axs, [("cube 1:1:1", CUBE), (r"square prism $1:1:2^{1/3}$", prism), ("generic", generic)]):
    E = np.sort(box_levels(L).ravel())
    E = E[E < 30.5 * E0] if L == CUBE else E[:30]
    for gr in cluster(E / E0, 1e-9):
        ax.hlines(gr[0], 0, 1, lw=2)
        if len(gr) > 1:
            ax.text(1.05, gr[0], f"g={len(gr)}", va="center", fontsize=7)
    ax.set_xlim(0, 1.5); ax.set_xticks([]); ax.set_title(name)
axs[0].set_ylabel(r"$E/E_0$, $E_0=\pi^2\hbar^2/2mL_x^2$")
axs[0].annotate("accidental: (1,1,5), (3,3,3)", (0.5, 27), (0.05, 24.2), fontsize=7, arrowprops=dict(arrowstyle="->"))
plt.suptitle("Degeneracy decreases as symmetry is lowered", y=1.0)
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 Eigenfunctions: slices and an isosurface proxy

Degenerate eigenvectors returned by Lanczos are arbitrary orthonormal combinations within each multiplet. The **total density of the multiplet** is basis independent, so we show it.
""")

code(r'''
def as_cube(v, N=N3):
    return v.reshape(N, N, N)


xs = np.linspace(0, 1, N3 + 2)[1:-1]
mid = N3 // 2
fig = plt.figure(figsize=(15, 4.2))
panels = [("ground state (1,1,1)", [0]), ("triplet (1,1,2) — total density", [1, 2, 3]), ("triplet (1,2,2) — total density", [4, 5, 6])]
for i, (title, idx) in enumerate(panels):
    dens = sum(as_cube(vec3[:, j])**2 for j in idx)
    ax = fig.add_subplot(1, 4, i + 1)
    ax.imshow(dens[:, :, mid].T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    ax.set_title(title + "\n(slice z = 1/2)", fontsize=9); ax.set_xlabel("x"); ax.set_ylabel("y")
ax3 = fig.add_subplot(1, 4, 4, projection="3d")
X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
p213 = np.sin(2 * np.pi * X) * np.sin(np.pi * Y) * np.sin(3 * np.pi * Z)
sel = np.abs(p213) > 0.75
ax3.scatter(X[sel], Y[sel], Z[sel], c=np.sign(p213[sel]), cmap="coolwarm", s=4)
ax3.set_title(r"$\psi_{213}$: regions with $|\psi|>0.75\,\max$" + "\n(colour = sign)", fontsize=9)
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Counting function and level statistics

**Weyl's law** gives the leading behaviour of the number of states below $E$: $N(E)\approx\frac{V}{6\pi^2}k^3$ with $k=\sqrt{2mE}/\hbar$. For integrable systems the unfolded nearest-neighbour
spacings follow the **Poisson** distribution $P(s)=e^{-s}$ (Berry and Tabor, 1977). In chaotic systems levels repel instead.
""")

code(r'''
Vg = np.prod(generic)
kg = np.sqrt(2 * MASS * Eg) / HBAR
Ncount = np.arange(1, len(Eg) + 1)
weyl0 = Vg * kg**3 / (6 * np.pi**2)
Sg = 2 * (generic[0] * generic[1] + generic[1] * generic[2] + generic[0] * generic[2])
Lg = 4 * sum(generic)
weyl3 = weyl0 - Sg * kg**2 / (16 * np.pi) + Lg * kg / (16 * np.pi) - 1 / 8
s = np.diff(weyl3)                      # spacings after unfolding with the smooth counting function
s = s[200:] / np.mean(s[200:])
frac_small = np.mean(s < 0.1)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
axs[0].step(kg, Ncount, where="post", lw=1, label="exact staircase")
axs[0].plot(kg, weyl0, "k--", lw=1, label=r"Weyl: $Vk^3/6\pi^2$")
axs[0].set_xlabel("$k$"); axs[0].set_ylabel("$N(E)$"); axs[0].legend(fontsize=8)
axs[0].set_title("Counting function of the generic box")
axs[1].hist(s, bins=40, range=(0, 4), density=True, alpha=0.6, label="unfolded spacings")
sg = np.linspace(0, 4, 200)
axs[1].plot(sg, np.exp(-sg), "k", label=r"Poisson $e^{-s}$")
axs[1].plot(sg, np.pi * sg / 2 * np.exp(-np.pi * sg**2 / 4), "r--", label="Wigner surmise (chaotic)")
axs[1].set_xlabel("$s$"); axs[1].legend(fontsize=8); axs[1].set_title(f"Level statistics: P(s<0.1) = {frac_small:.3f} (Poisson 0.095)")
plt.tight_layout()
plt.show()
weyl_rel = abs(Ncount[-1] - weyl0[-1]) / Ncount[-1]
print(f"N = {Ncount[-1]} states vs leading Weyl term {weyl0[-1]:.0f} (relative difference {weyl_rel:.3f}; surface term explains it)")
assert 0.06 < frac_small < 0.13
''')

md(r"""
The leading Weyl term overestimates $N(E)$. The Dirichlet walls remove states, and the next correction is proportional to the surface area (Level 2 challenge). The spacing histogram is close to
$e^{-s}$ (finite-sample deviations of a few percent near $s=0$), with many near-degeneracies and no level repulsion, as expected for an integrable system.

### 7.4 Interactive exploration (optional)
""")

code(r'''
def explore(Ly=1.0, Lz=1.0):
    E = np.sort(box_levels((1.0, Ly, Lz)).ravel())[:25] / E0
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.eventplot(E, orientation="horizontal", colors="C0")
    ax.set_xlabel("E / E0"); ax.set_yticks([])
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, Ly=widgets.FloatSlider(value=1.0, min=0.8, max=1.5, step=0.01),
                     Lz=widgets.FloatSlider(value=1.0, min=0.8, max=1.5, step=0.01))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore(1.0, 1.0)
''')

# >>> added: interactive laboratory
md(r"""
### 7.5 Interactive parameter laboratory: box shape, filling and the Fermi level

Fill the levels of a box ($\hbar=m=1$, $L_x=1$) with spin-½ fermions, two per spatial state. Parameters: the two side ratios, the number of fermions and the energy window.

**Experiments:** (1) Start with the cube and change $L_y$ by 5 %. Which degeneracies split, and which survive? (2) Find fillings with a large gap above the last occupied level ("closed shells"). Are they the same for a cube and a flat box? (3) Make $L_z\ll1$. When does the staircase follow the two-dimensional law instead of the three-dimensional one?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_box_filling(ly=1.0, lz=1.0, n_fermions=20, e_window=150):
    n_max = int(np.sqrt(2 * e_window) * max(1, ly, lz) / np.pi) + 2
    n = np.arange(1, n_max + 1)
    lev = 0.5 * np.pi**2 * (n[:, None, None]**2 + n[None, :, None]**2 / ly**2 + n[None, None, :]**2 / lz**2)
    lev = np.sort(lev.ravel()); inside = lev[lev <= e_window]
    n_occ = (n_fermions + 1) // 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    distinct, deg = np.unique(np.round(inside, 6), return_counts=True)
    for e, g in zip(distinct, deg):
        full = n_occ <= len(inside) and e <= inside[n_occ - 1] + 1e-5
        ax[0].hlines(e, 0, g, color="C3" if full else "C0", lw=1.5)
    ax[0].set(xlabel="degeneracy (spatial)", ylabel="$E$", title="levels (red: occupied)", xlim=(0, None), ylim=(0, e_window))
    e = np.linspace(0.01, e_window, 400); k = np.sqrt(2 * e)
    vol, area = ly * lz, 2 * (ly + lz + ly * lz)
    ax[1].step(np.r_[0, inside], np.arange(len(inside) + 1), where="post", label="exact count")
    ax[1].plot(e, vol * k**3 / (6 * np.pi**2), "k:", label="volume term")
    ax[1].plot(e, np.maximum(vol * k**3 / (6 * np.pi**2) - area * k**2 / (16 * np.pi), 0), "k--", label="volume + surface")
    ax[1].axhline(n_occ, color="C3", lw=0.8)
    ax[1].set(xlabel="$E$", ylabel="states below $E$", title="staircase"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    if n_occ < len(inside):
        print(f"Fermi level {inside[n_occ - 1]:.2f}, gap to the next level {inside[n_occ] - inside[n_occ - 1]:.2f}")
    else:
        print("The last fermions lie above the energy window: enlarge it.")

try:
    import ipywidgets as widgets
    widgets.interact(lab_box_filling, ly=widgets.FloatSlider(value=1.0, min=0.2, max=2.0, step=0.05, continuous_update=False),
                     lz=widgets.FloatSlider(value=1.0, min=0.1, max=2.0, step=0.05, continuous_update=False),
                     n_fermions=widgets.IntSlider(value=20, min=1, max=120, step=1, continuous_update=False),
                     e_window=widgets.IntSlider(value=150, min=20, max=400, step=10, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_box_filling()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Symmetry and degeneracy.** A degeneracy reflects a symmetry, either geometric (permutations of the axes in a cube) or hidden. The accidental degeneracy at $27E_0$ has no geometric
origin. Its fragility under discretization shows that it is not protected. In hydrogen (3D-03), by contrast, the "accidental" $\ell$-degeneracy comes from a hidden $SO(4)$ symmetry
and is robust against perturbations that respect it.

**Density of states.** Weyl's law $N(E)\propto VE^{3/2}$ gives the density of states $g(E)\propto VE^{1/2}$ of a free 3D particle. This underlies the Fermi energy of metals and Planck's
radiation law. Surface corrections matter for small systems such as nanoparticles and quantum dots.

**Computation.** Kronecker sums turn the structure of the physics (separability) into the structure of the linear algebra. The separable case is the perfect benchmark
for general 3D solvers.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: the Fermi energy of sodium, from a cluster to a crystal

**Problem.** Sodium has one conduction electron per atom, in a bcc lattice with $a=4.225$ Å (low temperature). What is the Fermi energy of the metal? How large must a sodium grain be before the bulk value is a good approximation?

**Model.** The electrons are independent particles in a cube with hard walls. We *count* states exactly for $10^2$ to $10^6$ electrons at fixed density $n=2/a^3$, and compare with the bulk formula $E_F=\hbar^2(3\pi^2n)^{2/3}/2m_e$. The leading correction comes from the surface: counting both spins,
$$N\simeq\frac{Vk_F^3}{3\pi^2}-\frac{Sk_F^2}{8\pi},$$
because standing waves with $n_i=0$ do not exist.
""")

code(r'''
from scipy import constants as SI
from scipy.optimize import brentq as brentq_na

a_Na = 4.225e-10
n_Na = 2 / a_Na**3
EF_bulk = SI.hbar**2 * (3 * np.pi**2 * n_Na) ** (2 / 3) / (2 * SI.m_e * SI.e)
sq = np.arange(1, 116) ** 2
n2_sorted = np.sort((sq[:, None, None] + sq[None, :, None] + sq[None, None, :]).ravel())
Ne_list = np.array([100, 1000, 10**4, 10**5, 10**6])
print(f"bulk: E_F = {EF_bulk:.3f} eV, T_F = {EF_bulk * SI.e / SI.k:.0f} K, v_F = {np.sqrt(2 * EF_bulk * SI.e / SI.m_e):.3g} m/s")
print("electrons   side (nm)   counted (eV)   volume+surface (eV)   excess over bulk")
EF_box, EF_surf = [], []
for Ne in Ne_list:
    side = (Ne / n_Na) ** (1 / 3)
    EF_box.append(n2_sorted[Ne // 2 - 1] * (SI.hbar * np.pi / side) ** 2 / (2 * SI.m_e * SI.e))
    kF = brentq_na(lambda k: side**3 * k**3 / (3 * np.pi**2) - 6 * side**2 * k**2 / (8 * np.pi) - Ne, 3 / side, 1e11)
    EF_surf.append((SI.hbar * kF) ** 2 / (2 * SI.m_e * SI.e))
    print(f"{Ne:9d}   {side * 1e9:9.2f}   {EF_box[-1]:12.3f}   {EF_surf[-1]:19.3f}   {EF_box[-1] / EF_bulk - 1:15.1%}")
EF_box, EF_surf = np.array(EF_box), np.array(EF_surf)
''')

md(r"""
**Conclusion.** The bulk free-electron value is 3.24 eV, corresponding to a Fermi temperature near 38 000 K, so the electron gas in sodium is strongly degenerate at room temperature. The finite-size excess falls only as $1/L$: it is still about 1.5 % for a million atoms (a 34 nm grain). The surface term explains
almost all of it. Two limits of the model matter. Real electrons spill out beyond the surface, which reduces the excess. Photoemission finds an occupied band of only about 2.5–2.7 eV in sodium (Jensen and Plummer, *Phys. Rev. Lett.* **55**, 1912, 1985). That difference comes from electron–electron interactions, which this model leaves out, and not from the box.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. What is the degeneracy of the level $E=14E_0$ of a cube, and why?
2. Show that a square prism $1:1:2$ has threefold degeneracies, for example at $E=6E_0$ ($E_0=\pi^2\hbar^2/2mL_x^2$), although its symmetry only allows twofold ones. Why does $1:1:2^{1/3}$ have none?
3. Estimate the memory needed for the dense 3D Hamiltonian at $N=50$.

### B. Guided mathematical exercises
4. Prove that the eigenvectors of a Kronecker sum are tensor products of the 1D eigenvectors.
5. Derive the leading discretization error $-\frac{\pi^4h^2}{24}\sum n_i^4$ from the 1D FD eigenvalues.
6. Find all accidental degeneracies of the cube up to $n_x^2+n_y^2+n_z^2=50$.

### C. Programming exercises
7. Build the 3D Hamiltonian with a fourth-order stencil (QM-00) and repeat §5.3.
8. Add a separable potential $V=\tfrac12\omega^2(x^2+y^2+z^2)$ and compare the Lanczos and separable results.

### D. Numerical investigation
9. Measure the Lanczos time for $N=10\ldots40$ and fit the scaling exponent. Compare `which="SA"` with shift-invert.
10. Unfold the cube spectrum. Why is the spacing distribution not Poissonian?

### E. Independent problem
11. **Electrons in a nanocube.** Fill the levels of a GaAs cube ($m^*=0.067m_e$, $L=10$ nm) with $N_e$ electrons (2 per orbital) and plot the Fermi energy against $N_e$. Compare with the
free-electron-gas estimate $E_F=\frac{\hbar^2}{2m^*}(3\pi^2n)^{2/3}$.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1–§5.2 for a $1:1:2$ prism. Predict which degeneracies survive discretization and verify.

### Level 2 — Independent investigation: Weyl's law
Derive and test the refined Weyl law for a Dirichlet box, $N(E)\approx\frac{V}{6\pi^2}k^3-\frac{S}{16\pi}k^2+\frac{\mathcal L}{16\pi}k-\frac18$ ($S$ the surface area, $\mathcal L$ the total edge length).
Study the fluctuations $N(E)-N_\text{Weyl}(E)$ and their growth with $E$.

### Level 3 — Research question: breaking degeneracy by deformation
*Hypothesis:* "Under a small deformation $L_x\to L(1+\epsilon)$ of a cube, symmetry multiplets split linearly in $\epsilon$. Under a deformation that is not separable (for example
a slightly tilted wall), the level statistics change continuously from Poisson towards Wigner as the system becomes non-integrable."

Implement the deformation on a grid (sparse Lanczos with a masked domain), measure the splittings and the spacing statistics, and discuss the role of integrability.
""")

md(r"""
## 11. References

### Foundational
1. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §4.1 and problems on the cubical box.
2. H. Weyl, "Das asymptotische Verteilungsgesetz der Eigenwerte linearer partieller Differentialgleichungen", *Math. Ann.* **71**, 441 (1912).
3. M. V. Berry and M. Tabor, "Level clustering in the regular spectrum", *Proc. R. Soc. Lond. A* **356**, 375 (1977).

### Further reading (optional)
4. R. B. Lehoucq, D. C. Sorensen and C. Yang, *ARPACK Users' Guide*, SIAM (1998) — the Lanczos/Arnoldi library behind `eigsh`.
5. H.-J. Stöckmann, *Quantum Chaos: An Introduction*, Cambridge University Press (1999), ch. 3 (level statistics).
""")

self_test_cell(B, r'''
checks["real problem: sodium E_F (bulk 3.24 eV, finite-size excess explained by the surface term)"] = abs(EF_bulk - 3.24) < 0.01 and np.all(np.abs(EF_box[1:] / EF_surf[1:] - 1) < 0.02) and EF_box[-1] / EF_bulk - 1 < 0.02  # added: real-world
checks["SymPy: separable solution satisfies the equation"] = resid == 0
checks["accidental degeneracy (1,1,5)/(3,3,3) identified"] = trip[27] == 4
checks["Hamiltonian symmetric"] = sym_dev == 0
checks["Lanczos = sum of 1D FD eigenvalues"] = kron_dev < 1e-9
checks["cube degeneracies reproduced"] = g_num == g_exact[:len(g_num)]
checks["symmetry multiplets exact on the grid"] = symm_spread < 1e-8
checks["accidental splitting = 16 pi^4 h^2"] = abs(acc_ratio - 1) < 1e-3
checks["O(h^2) convergence"] = abs(order_obs - 2) < 0.02
checks["separable and 3D agree in cost study"] = all(c[2] < 1e-9 for c in cost.values())
checks["prism: degeneracy <= 2; generic: none"] = set(degeneracy_profile(prism)[:16]) <= {1, 2} and max(degeneracy_profile(generic)) == 1
checks["Poisson statistics of generic box"] = 0.06 < frac_small < 0.13
''')

OUTPUT = B.save("notebooks/03_three_dimensional_qm/3D-01_particle_in_3d_box.ipynb")
