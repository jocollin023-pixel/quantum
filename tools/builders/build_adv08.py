"""Builder for ADV-08: Quantum entanglement."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("ADV-08", "Quantum Entanglement: Partial Traces, Schmidt Decomposition, Separability and Many-Body Entanglement", module=8, week=15)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Quantifying entanglement in two-qubit states and in ground states of quantum spin chains (quantum information, Bell tests, many-body physics)"),
    ("Analytical methods", "Density matrices, Schmidt decomposition, Peres–Horodecki (PPT) criterion, Wootters concurrence, Page's formula, Calabrese–Cardy entanglement scaling"),
    ("Numerical methods", "Partial trace with `reshape`/`einsum`, singular value decomposition, Haar-random states, sparse exact diagonalization of spin chains, least-squares fits of the central charge"),
    ("Prerequisites", "SP-02 (tensor products, spin), ADV-05 (transverse-field Ising chain), ADV-06 (Heisenberg chain)"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`"),
    ("Resources", "1 CPU core, < 300 MB RAM, about 30 s"),
], ["Partial trace", "SVD", "Separability tests", "Entanglement scaling"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Compute** reduced density matrices with a general partial trace (`reshape`, `einsum` and an explicit loop), and verify their trace, Hermiticity and positivity.
2. **Obtain** the Schmidt decomposition and entanglement entropy of a pure state from an SVD, and show that it agrees exactly with the partial-trace route.
3. **Decide** separability of two-qubit states with the PPT criterion and the Wootters concurrence, including the Werner-state threshold $p=\frac13$.
4. **Measure** entanglement in many-body ground states: the nearest-neighbour concurrence of the Heisenberg chain and the central charge from entanglement scaling at criticality.
""")

md(r"""
## 2. Physical background

Entanglement is the quantum correlation that cannot be created by local operations and classical communication (Horodecki et al., 2009). It is the resource behind quantum teleportation, device-independent cryptography and quantum speed-ups.
It was observed first in Bell tests (Aspect, Dalibard and Roger, 1982), and loophole-free violations followed in 2015 (Hensen et al., 2015).

In many-body physics entanglement became a diagnostic tool. Ground states of local gapped Hamiltonians obey an **area law**, which is why matrix-product states and DMRG work so well. At a quantum critical point in 1D the entanglement of a block grows logarithmically, with a prefactor fixed by the central charge $c$ of the conformal field theory (Holzhey, Larsen and Wilczek, 1994; Calabrese and Cardy, 2004). Entanglement entropies have been measured directly in cold-atom systems (Islam et al., 2015).

**Questions investigated**

1. How do we compute reduced states and entanglement measures reliably, and how do we test the code?
2. When is a mixed two-qubit state entangled, and do different criteria agree?
3. What does entanglement reveal about the ground states of the Ising and Heisenberg chains?
""")

md(r"""
## 3. Mathematical formulation

* **Density matrix.** $\rho\succeq0$, $\operatorname{Tr}\rho=1$. A state is pure iff $\operatorname{Tr}\rho^2=1$.
* **Partial trace.** For $\mathcal H_A\otimes\mathcal H_B$ with dimensions $d_A,d_B$: $(\rho_A)_{ij}=\sum_k\rho_{(ik),(jk)}$.
* **Von Neumann entropy.** $S(\rho)=-\operatorname{Tr}\rho\ln\rho=-\sum_\lambda\lambda\ln\lambda$ (natural logarithm, so the Bell-state value is $\ln2$).
* **Schmidt decomposition.** $|\psi\rangle=\sum_{ij}M_{ij}|i\rangle|j\rangle=\sum_k s_k|u_k\rangle|v_k\rangle$, where $M=U\,\Sigma\,V^\dagger$ is the SVD. Then $\rho_A=MM^\dagger$ has eigenvalues $s_k^2$, and $S_A=S_B=-\sum_ks_k^2\ln s_k^2$.
* **PPT criterion** (Peres, 1996; Horodecki, Horodecki and Horodecki, 1996). If $\rho$ is separable, the partial transpose $\rho^{T_B}$ is positive. For $2\times2$ and $2\times3$ systems the converse also holds. The **negativity** is $\mathcal N=\frac12(\|\rho^{T_B}\|_1-1)$.
* **Concurrence** (Wootters, 1998). $C=\max(0,\lambda_1-\lambda_2-\lambda_3-\lambda_4)$, where $\lambda_i$ are the decreasing square roots of the eigenvalues of $\rho\tilde\rho$, with $\tilde\rho=(\sigma_y\otimes\sigma_y)\rho^*(\sigma_y\otimes\sigma_y)$. A two-qubit state is entangled iff $C>0$.

**Qubit convention.** Multi-qubit states are stored in Kronecker order, so subsystem 0 is the most significant index. For spin chains we use bit $i$ for site $i$, so site $k$ is axis $N-1-k$ of the reshaped tensor.
""")

code(STANDARD_IMPORTS + r'''
rng = np.random.default_rng(2026)
LN2 = np.log(2)

def entropy(lams, tol=1e-15):
    lams = np.asarray(lams).real
    lams = lams[lams > tol]
    return float(-np.sum(lams * np.log(lams)))

def ket(bits):
    v = np.zeros(2 ** len(bits)); v[int(bits, 2)] = 1.0
    return v

def dm(psi):
    return np.outer(psi, psi.conj())
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Werner states

$$
\rho_W(p)=p\,|\Psi^-\rangle\langle\Psi^-|+(1-p)\frac{\mathbb 1}{4},\qquad |\Psi^-\rangle=\tfrac1{\sqrt2}(|01\rangle-|10\rangle).
$$

The partial transpose has eigenvalues $\frac{1+p}4$ (three times) and $\frac{1-3p}4$, so $\rho_W$ is entangled iff $p>\frac13$. Because $\rho_W$ is diagonal in the magic (Bell) basis, the Wootters eigenvalues are its own eigenvalues: $\frac{1+3p}4$ and $\frac{1-p}4$ (three times). Hence $C=\max(0,\frac{3p-1}2)$ and $\mathcal N=\max(0,\frac{3p-1}4)$.

### 4.2 Pure states and entanglement of formation

For $|\psi\rangle=a|00\rangle+b|01\rangle+c|10\rangle+d|11\rangle$, $C=2|ad-bc|$. The entanglement entropy is $E=h\big(\frac{1+\sqrt{1-C^2}}2\big)$ with $h(x)=-x\ln x-(1-x)\ln(1-x)$. Wootters showed that the same function of $C$ gives the entanglement of formation of mixed states.

### 4.3 SU(2)-invariant two-spin states

Any rotationally invariant two-qubit state is a Werner state. With $c=\langle\sigma^z_i\sigma^z_j\rangle=4\langle S^z_iS^z_j\rangle$ we have $\rho_{ij}=\frac14(\mathbb 1+c\,\boldsymbol\sigma_i\cdot\boldsymbol\sigma_j)$ and $p=-c$. This gives

$$
C_{ij}=\max\Big(0,\ \frac{-12\langle S^z_iS^z_j\rangle-1}{2}\Big).
$$

For nearest neighbours of the infinite Heisenberg chain, $\langle S^z_iS^z_{i+1}\rangle=\frac13(\frac14-\ln2)$ (ADV-06), so $C_\text{nn}=2\ln2-1\approx0.386$ (O'Connor and Wootters, 2001). For next-nearest neighbours $\langle S^z_iS^z_{i+2}\rangle>0$, so $C=0$.

### 4.4 Random states and critical chains

* **Page's formula** (Page, 1993; proved by Foong and Kanno, 1994; Sen, 1996). For a Haar-random pure state with $m\le n$: $\langle S_A\rangle=\sum_{k=n+1}^{mn}\frac1k-\frac{m-1}{2n}\approx\ln m-\frac m{2n}$, nearly maximal.
* **Calabrese–Cardy.** For a block of $\ell$ sites in a periodic critical chain of length $N$:

$$
S(\ell)=\frac c3\ln\Big[\frac N\pi\sin\frac{\pi\ell}N\Big]+c_1',
$$

with $c=\frac12$ for the transverse-field Ising chain at $h=J$ and $c=1$ for the Heisenberg chain.
""")

code(r'''
p = smp.symbols("p", nonnegative=True)
psi_m = smp.Matrix([0, 1, -1, 0]) / smp.sqrt(2)
rhoW = p * psi_m * psi_m.T + (1 - p) * smp.eye(4) / 4
def pt_sym(r):
    out = smp.zeros(4)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    out[2 * i + l, 2 * k + j] = r[2 * i + j, 2 * k + l]
    return out
ev_pt = pt_sym(rhoW).eigenvals()
SY = smp.Matrix([[0, -smp.I], [smp.I, 0]])
YY = smp.kronecker_product(SY, SY)
R = smp.simplify(rhoW * YY * rhoW.conjugate() * YY)
ev_R = R.eigenvals()
print("eigenvalues of rho_W^{T_B}:", ev_pt)
print("eigenvalues of rho rho~   :", {smp.factor(k): v for k, v in ev_R.items()})
lam1, lam2 = (1 + 3 * p) / 4, (1 - p) / 4
C_sym = smp.simplify(lam1 - 3 * lam2)
print("concurrence for p > 1/3:", C_sym)
x = smp.symbols("x")
charpoly = lambda Mx: (x * smp.eye(4) - Mx).det()
sym_ok = (smp.expand(charpoly(pt_sym(rhoW)) - (x - (1 + p) / 4) ** 3 * (x - (1 - 3 * p) / 4)) == 0
          and smp.expand(charpoly(R) - (x - lam1**2) * (x - lam2**2) ** 3) == 0
          and smp.simplify(C_sym - (3 * p - 1) / 2) == 0)
print("SymPy checks:", sym_ok)
''')

md(r"""
## 5. Numerical methods

### 5.1 The partial trace, three ways

1. **Reshape.** View $\rho$ as a tensor $\rho_{i_1\dots i_n,\,j_1\dots j_n}$ and trace over the paired indices of the discarded subsystems.
2. **`einsum`.** Give paired indices of traced subsystems the same label; this works for any set of kept subsystems.
3. **Explicit loop.** $(\rho_A)_{ij}=\sum_k\rho_{(ik),(jk)}$ for a bipartition, used as a slow reference.
""")

code(r'''
def ptrace(rho, dims, keep):
    """Partial trace of rho on subsystems with dimensions dims (Kronecker order), keeping the list keep."""
    n = len(dims)
    keep = sorted(keep)
    t = rho.reshape(list(dims) + list(dims))
    row = list(range(n))
    col = [i if i not in keep else n + i for i in range(n)]       # traced: same label as row
    out = keep + [n + i for i in keep]
    dk = int(np.prod([dims[i] for i in keep]))
    return np.einsum(t, row + col, out).reshape(dk, dk)

def ptrace_reshape(rho, dA, dB, keep="A"):
    t = rho.reshape(dA, dB, dA, dB)
    return np.trace(t, axis1=1, axis2=3) if keep == "A" else np.trace(t, axis1=0, axis2=2)

def ptrace_loop(rho, dA, dB):
    out = np.zeros((dA, dA), dtype=rho.dtype)
    for i in range(dA):
        for j in range(dA):
            out[i, j] = sum(rho[i * dB + k, j * dB + k] for k in range(dB))
    return out

def random_mixed(d, rank=None):
    G = rng.standard_normal((d, rank or d)) + 1j * rng.standard_normal((d, rank or d))
    r = G @ G.conj().T
    return r / np.trace(r).real

# random 3-qubit-like system with dims (2, 3, 4)
dims = [2, 3, 4]
rho = random_mixed(24)
rA = ptrace(rho, dims, [0]); rBC = ptrace(rho, dims, [1, 2]); rAC = ptrace(rho, dims, [0, 2])
pt_dev = max(np.abs(rA - ptrace_reshape(rho, 2, 12)).max(), np.abs(rA - ptrace_loop(rho, 2, 12)).max(),
             np.abs(rBC - ptrace_reshape(rho, 2, 12, keep="B")).max())
props = [(np.trace(r).real, np.abs(r - r.conj().T).max(), np.linalg.eigvalsh(r).min()) for r in (rA, rBC, rAC)]
# product state: Tr_B (rho_A x rho_B) = rho_A
r1, r2 = random_mixed(3), random_mixed(5)
prod_dev = np.abs(ptrace(np.kron(r1, r2), [3, 5], [0]) - r1).max() + np.abs(ptrace(np.kron(r1, r2), [3, 5], [1]) - r2).max()
# nested traces commute
nest_dev = np.abs(ptrace(rAC, [2, 4], [0]) - rA).max()
print(f"einsum vs reshape vs loop: {pt_dev:.1e};  product-state recovery {prod_dev:.1e};  nested traces {nest_dev:.1e}")
for name, (tr, h, mn) in zip(["rho_A", "rho_BC", "rho_AC"], props):
    print(f"{name:7s}: trace {tr:.15f}, |rho - rho^dag| = {h:.1e}, min eigenvalue {mn:.3e}")
ptrace_ok = (pt_dev < 1e-14 and prod_dev < 1e-14 and nest_dev < 1e-14
             and all(abs(tr - 1) < 1e-13 and h < 1e-15 and mn > 0 for tr, h, mn in props))
''')

md(r"""
### 5.2 Entropies of standard states

* Bell state: $S_A=\ln2$.
* GHZ state $\frac1{\sqrt2}(|000\rangle+|111\rangle)$: every single qubit has $S=\ln2$, but $\rho_{AB}$ is separable.
* W state $\frac1{\sqrt3}(|001\rangle+|010\rangle+|100\rangle)$: $S_1=h(\frac13)$, and every pair has $C=\frac23$.
""")

code(r'''
sy = np.array([[0, -1j], [1j, 0]]); YY = np.kron(sy, sy)
def concurrence(r):
    R = r @ YY @ r.conj() @ YY
    lam = np.sqrt(np.abs(np.sort(np.linalg.eigvals(R).real)[::-1]))
    return max(0.0, lam[0] - lam[1] - lam[2] - lam[3])

def partial_transpose(r, dA=2, dB=2):
    return r.reshape(dA, dB, dA, dB).transpose(0, 3, 2, 1).reshape(dA * dB, dA * dB)

def negativity(r, dA=2, dB=2):
    return 0.5 * (np.abs(np.linalg.eigvalsh(partial_transpose(r, dA, dB))).sum() - 1)

bell = (ket("00") + ket("11")) / np.sqrt(2)
ghz = (ket("000") + ket("111")) / np.sqrt(2)
w = (ket("001") + ket("010") + ket("100")) / np.sqrt(3)
prod = np.kron(np.array([np.cos(0.3), np.sin(0.3)]), np.array([np.cos(1.1), 1j * np.sin(1.1)]))
hbin = lambda x: -x * np.log(x) - (1 - x) * np.log(1 - x)
rows = [
    ("Bell, S_A", entropy(np.linalg.eigvalsh(ptrace(dm(bell), [2, 2], [0]))), LN2),
    ("product, S_A", entropy(np.linalg.eigvalsh(ptrace(dm(prod), [2, 2], [0]))), 0.0),
    ("GHZ, S_1", entropy(np.linalg.eigvalsh(ptrace(dm(ghz), [2, 2, 2], [0]))), LN2),
    ("GHZ, C(rho_12)", concurrence(ptrace(dm(ghz), [2, 2, 2], [0, 1])), 0.0),
    ("W, S_1", entropy(np.linalg.eigvalsh(ptrace(dm(w), [2, 2, 2], [0]))), hbin(1 / 3)),
    ("W, C(rho_12)", concurrence(ptrace(dm(w), [2, 2, 2], [0, 1])), 2 / 3),
    ("Bell, C", concurrence(dm(bell)), 1.0),
]
for name, num, ex in rows:
    print(f"{name:16s} numerical {num:.12f}   exact {ex:.12f}")
std_ok = all(abs(num - ex) < 1e-12 for _, num, ex in rows)

# pure two-qubit states: C = 2|ad - bc| and E = h((1 + sqrt(1 - C^2))/2)
dev_pure = 0.0
for _ in range(200):
    v = rng.standard_normal(4) + 1j * rng.standard_normal(4); v /= np.linalg.norm(v)
    C = concurrence(dm(v)); C2 = 2 * abs(v[0] * v[3] - v[1] * v[2])
    E = entropy(np.linalg.eigvalsh(ptrace(dm(v), [2, 2], [0])))
    x = (1 + np.sqrt(max(0.0, 1 - C2**2))) / 2
    dev_pure = max(dev_pure, abs(C - C2), abs(E - (hbin(x) if x < 1 else 0.0)))
print(f"200 random pure states: max deviation of C from 2|ad-bc| and of E from h((1+sqrt(1-C^2))/2): {dev_pure:.1e}")
std_ok = std_ok and dev_pure < 1e-7
''')

md(r"""
### 5.3 Schmidt decomposition by SVD, and Page's formula

For a pure state on $d_A\times d_B$, reshape the vector into the $d_A\times d_B$ matrix $M$. The singular values are the Schmidt coefficients. This costs $O(d_Ad_B\min(d_A,d_B))$ and never forms the $d_Ad_B\times d_Ad_B$ density matrix.
""")

code(r'''
dA, dB = 5, 7
psi = rng.standard_normal(dA * dB) + 1j * rng.standard_normal(dA * dB); psi /= np.linalg.norm(psi)
M = psi.reshape(dA, dB)
U, s, Vh = np.linalg.svd(M, full_matrices=False)
rhoA = ptrace(dm(psi), [dA, dB], [0]); rhoB = ptrace(dm(psi), [dA, dB], [1])
eA = np.sort(np.linalg.eigvalsh(rhoA))[::-1]
eB = np.sort(np.linalg.eigvalsh(rhoB))[::-1][:dA]
recon = np.einsum("k,ik,kj->ij", s, U, Vh).ravel()
S_svd, S_A, S_B = entropy(s**2), entropy(eA), entropy(eB)
svd_dev = max(np.abs(s**2 - eA).max(), np.abs(eA - eB).max(), abs(S_svd - S_A), abs(S_A - S_B), np.abs(recon - psi).max())
print(f"Schmidt coefficients^2: {np.round(s**2, 5)}")
print(f"S(SVD) = {S_svd:.14f}, S(rho_A) = {S_A:.14f}, S(rho_B) = {S_B:.14f}; max deviation (spectra, entropies, reconstruction) {svd_dev:.1e}")

# Page: m = 4 (2 qubits) in a 6-qubit state, n = 16
m, n, samples = 4, 16, 4000
S_rand = np.empty(samples)
for t in range(samples):
    v = rng.standard_normal(m * n) + 1j * rng.standard_normal(m * n)
    sv = np.linalg.svd(v.reshape(m, n) / np.linalg.norm(v), compute_uv=False)
    S_rand[t] = entropy(sv**2)
page = sum(1 / k for k in range(n + 1, m * n + 1)) - (m - 1) / (2 * n)
sem = S_rand.std(ddof=1) / np.sqrt(samples)
print(f"Haar-random states (m={m}, n={n}): <S_A> = {S_rand.mean():.5f} +- {sem:.5f};  Page {page:.5f}  ({abs(S_rand.mean() - page) / sem:.1f} sigma);  ln m = {np.log(m):.5f}")
page_ok = abs(S_rand.mean() - page) < 3.5 * sem
svd_ok = svd_dev < 1e-13
''')

md(r"""
### 5.4 Separability of mixed two-qubit states

We scan the Werner family and compare three diagnostics: the smallest eigenvalue of $\rho^{T_B}$, the negativity and the concurrence. For $2\times2$ systems PPT is necessary and sufficient, so on random mixed states the PPT test and $C>0$ must agree **exactly**.
""")

code(r'''
psi_minus = (ket("01") - ket("10")) / np.sqrt(2)
werner = lambda q: q * dm(psi_minus) + (1 - q) * np.eye(4) / 4
ps = np.linspace(0, 1, 201)
minPT = np.array([np.linalg.eigvalsh(partial_transpose(werner(q))).min() for q in ps])
negs = np.array([negativity(werner(q)) for q in ps])
concs = np.array([concurrence(werner(q)) for q in ps])
werner_dev = max(np.abs(minPT - np.minimum((1 + ps) / 4, (1 - 3 * ps) / 4)).max(),
                 np.abs(concs - np.maximum(0, (3 * ps - 1) / 2)).max(),
                 np.abs(negs - np.maximum(0, (3 * ps - 1) / 4)).max())
p_star = ps[np.argmax(minPT < -1e-12)]
print(f"Werner family: max deviation from analytic PT eigenvalue, C and N: {werner_dev:.1e}")
print(f"first p on the grid with a negative partial transpose: {p_star:.3f} (threshold 1/3 = {1/3:.3f}); "
      f"PPT for all p <= 1/3: {bool(np.all(minPT[ps <= 1/3] > -1e-12))}")

n_rand, agree, n_ent = 5000, 0, 0
for _ in range(n_rand):
    r = random_mixed(4)
    ent_ppt = np.linalg.eigvalsh(partial_transpose(r)).min() < -1e-12
    agree += (concurrence(r) > 1e-10) == ent_ppt
    n_ent += ent_ppt
print(f"random full-rank two-qubit states (Hilbert-Schmidt measure): PPT and concurrence agree on {agree}/{n_rand}; "
      f"entangled fraction {n_ent / n_rand:.3f}")
werner_ok = werner_dev < 1e-12 and abs(p_star - 1 / 3) < 0.01 and bool(np.all(minPT[ps <= 1/3] > -1e-12)) and agree == n_rand
''')

md(r"""
### 5.5 Entanglement in spin-chain ground states

**Transverse-field Ising chain** (periodic, $J=1$): $H=-\sum\sigma^z_i\sigma^z_{i+1}-h\sum\sigma^x_i$, built in the full $2^N$ space as in ADV-05. **Heisenberg chain**: the $S^z=0$ block of ADV-06, with the ground state embedded back into the full space.
For a block of sites $0,\dots,\ell-1$ (the lowest bits) the state reshapes to a $2^{N-\ell}\times2^\ell$ matrix, so one SVD gives $S(\ell)$.
""")

code(r'''
def tfim(N, h):
    st = np.arange(2**N, dtype=np.int64)
    s = 1 - 2 * ((st[:, None] >> np.arange(N)) & 1)
    rows, cols, vals = [st], [st], [-np.sum(s * np.roll(s, -1, axis=1), axis=1).astype(float)]
    for i in range(N):
        rows.append(st); cols.append(st ^ (1 << i)); vals.append(np.full(2**N, -h))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2**N, 2**N))

def heisenberg_gs(N):
    allst = np.arange(2**N, dtype=np.int64)
    st = allst[np.bitwise_count(allst) == N // 2]
    bits = (st[:, None] >> np.arange(N)) & 1
    sg = 1 - 2 * bits
    rows, cols, vals = [np.arange(len(st))], [np.arange(len(st))], [0.25 * np.sum(sg * np.roll(sg, -1, axis=1), axis=1)]
    for i in range(N):
        j = (i + 1) % N
        f = bits[:, i] != bits[:, j]
        rows.append(np.nonzero(f)[0]); cols.append(np.searchsorted(st, st[f] ^ ((1 << i) | (1 << j)))); vals.append(np.full(f.sum(), 0.5))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(st),) * 2)
    e, v = spla.eigsh(H, k=1, which="SA", tol=1e-12)
    psi = np.zeros(2**N); psi[st] = v[:, 0]
    szz = lambda r: float(v[:, 0] ** 2 @ ((0.5 - bits[:, 0]) * (0.5 - bits[:, r])))
    return psi, e[0], szz

def block_entropy(psi, N, l):
    sv = np.linalg.svd(psi.reshape(2 ** (N - l), 2**l), compute_uv=False)
    return entropy(sv**2)

def rho_sites(psi, N, sites):
    """Reduced density matrix of the given sites (site k = bit k), in Kronecker order of the listed sites."""
    t = np.moveaxis(psi.reshape([2] * N), [N - 1 - k for k in sites], range(len(sites))).reshape(2 ** len(sites), -1)
    return t @ t.conj().T

# (a) half-chain entropy across the Ising transition
t0 = time.perf_counter()
hs = np.linspace(0.4, 1.8, 29)
S_half = {}
for N in (8, 10, 12, 14):
    S_half[N] = np.array([block_entropy(spla.eigsh(tfim(N, h), k=1, which="SA", tol=1e-10)[1][:, 0], N, N // 2) for h in hs])
h_max_slope = {N: hs[np.argmin(np.gradient(S_half[N], hs))] for N in S_half}
print(f"TFIM scan in {time.perf_counter() - t0:.1f} s; steepest decrease of S(N/2) at h = {h_max_slope}")
print(f"  S(N/2) at h = 0.4: {[round(S_half[N][0], 4) for N in S_half]} (ln 2 = {LN2:.4f}: GHZ-like cat state);  at h = 1.8: {[round(S_half[N][-1], 4) for N in S_half]}")

# (b) Calabrese-Cardy at h = J, N = 16
N_I = 16
psi_I = spla.eigsh(tfim(N_I, 1.0), k=1, which="SA", tol=1e-12)[1][:, 0]
l_I = np.arange(1, N_I); S_I = np.array([block_entropy(psi_I, N_I, l) for l in l_I])
x_I = np.log(N_I / np.pi * np.sin(np.pi * l_I / N_I))
fit_I = np.polyfit(x_I[2:-2], S_I[2:-2], 1); c_I = 3 * fit_I[0]
# (c) Heisenberg N = 20: Calabrese-Cardy and concurrences
conc_rows = []
for N in (12, 16, 20):
    psi_H, E_H, szz = heisenberg_gs(N)
    r01, r02 = rho_sites(psi_H, N, [0, 1]), rho_sites(psi_H, N, [0, 2])
    C01, C02 = concurrence(r01), concurrence(r02)
    C01_su2 = max(0.0, (-12 * szz(1) - 1) / 2)
    conc_rows.append((N, C01, C01_su2, C02, szz(2)))
N_H = 20
l_H = np.arange(1, N_H); S_H = np.array([block_entropy(psi_H, N_H, l) for l in l_H])
x_H = np.log(N_H / np.pi * np.sin(np.pi * l_H / N_H))
fit_H = np.polyfit(x_H[2:-2], S_H[2:-2], 1); c_H = 3 * fit_H[0]
print(f"central charge from S(l), l = 3..N-3: TFIM (N = 16, h = J) c = {c_I:.4f} (exact 1/2);  Heisenberg (N = 20) c = {c_H:.4f} (exact 1)")
print("Heisenberg concurrences:")
for N, C01, Cs, C02, z2 in conc_rows:
    print(f"  N = {N:2d}: C_nn = {C01:.6f} (SU(2) formula {Cs:.6f}),  C_nnn = {C02:.1e} (<S^z_0 S^z_2> = {z2:+.4f} > 0)")
Ns_c = np.array([r[0] for r in conc_rows], float); C_nn = np.array([r[1] for r in conc_rows])
C_inf = np.polyfit(Ns_c ** -2.0, C_nn, 1)[1]
print(f"  extrapolated C_nn(N -> inf) = {C_inf:.5f};  2 ln 2 - 1 = {2 * LN2 - 1:.5f}")
mb_ok = (all(abs(h_max_slope[N] - 1) < 0.5 for N in S_half) and h_max_slope[14] <= h_max_slope[8]
         and abs(c_I - 0.5) < 0.02 and abs(c_H - 1) < 0.05
         and all(abs(r[1] - r[2]) < 1e-10 and r[3] == 0 for r in conc_rows) and abs(C_inf - (2 * LN2 - 1)) < 2e-3)
print(f"many-body checks: {mb_ok}  (total {time.perf_counter() - t0:.1f} s)")
''')

md(r"""
## 6. Comparison of numerical methods and analytical results
""")

code(r'''
print(f"{'quantity':44s} {'numerical':>12s} {'exact':>12s} {'deviation':>10s}")
for name, num, ex in [
    ("Bell-state entropy", rows[0][1], LN2),
    ("W state: pair concurrence", rows[5][1], 2 / 3),
    ("S(SVD) - S(partial trace)", S_svd - S_A, 0.0),
    ("Page average <S_A>, m=4, n=16", S_rand.mean(), page),
    ("Werner separability threshold (grid 0.005)", p_star, 1 / 3),
    ("Heisenberg C_nn, extrapolated", C_inf, 2 * LN2 - 1),
    ("central charge, TFIM N = 16", c_I, 0.5),
    ("central charge, Heisenberg N = 20", c_H, 1.0),
]:
    print(f"{name:44s} {num:12.6f} {ex:12.6f} {abs(num - ex):10.1e}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
ax[0, 0].plot(ps, concs, label="concurrence $C$")
ax[0, 0].plot(ps, negs, label="negativity $\\mathcal{N}$")
ax[0, 0].plot(ps, minPT, label="min eig $\\rho^{T_B}$")
ax[0, 0].axvline(1 / 3, color="k", ls=":", lw=1)
ax[0, 0].axhline(0, color="gray", lw=0.6)
ax[0, 0].text(0.35, 0.8, "$p=1/3$")
ax[0, 0].set(xlabel="Werner mixing $p$", title="Werner states: separable for $p\\leq 1/3$")
ax[0, 0].legend(fontsize=8)

ax[0, 1].hist(S_rand, bins=50, density=True, alpha=0.7, label=f"{samples} Haar-random states")
ax[0, 1].axvline(page, color="C3", lw=2, label="Page formula")
ax[0, 1].axvline(np.log(m), color="k", ls=":", label="$\\ln m$ (maximal)")
ax[0, 1].set(xlabel="$S_A$ (2 of 6 qubits)", ylabel="density", title="Typical states are nearly maximally entangled")
ax[0, 1].legend(fontsize=8)

for N in S_half:
    ax[1, 0].plot(hs, S_half[N], label=f"$N={N}$")
ax[1, 0].axvline(1, color="k", ls=":", lw=1)
ax[1, 0].axhline(LN2, color="gray", ls="--", lw=0.8)
ax[1, 0].set(xlabel="$h/J$", ylabel="$S(N/2)$", title="Ising chain: half-chain entanglement")
ax[1, 0].legend(fontsize=8)

xx = np.linspace(min(x_I.min(), x_H.min()), max(x_I.max(), x_H.max()), 50)
ax[1, 1].plot(x_I, S_I, "o", label=f"TFIM $h=J$, $N={N_I}$")
ax[1, 1].plot(xx, np.polyval(fit_I, xx), "-", lw=1, label=f"fit $c={c_I:.3f}$")
ax[1, 1].plot(x_H, S_H, "s", label=f"Heisenberg, $N={N_H}$")
ax[1, 1].plot(xx, np.polyval(fit_H, xx), "-", lw=1, label=f"fit $c={c_H:.3f}$")
ax[1, 1].set(xlabel="$\\ln[(N/\\pi)\\sin(\\pi\\ell/N)]$", ylabel="$S(\\ell)$", title="Calabrese–Cardy scaling, slope $c/3$")
ax[1, 1].legend(fontsize=8)
fig.tight_layout()
plt.show()
''')

# >>> added: interactive laboratory
md(r"""
### 7.1 Interactive parameter laboratory: four measures of a noisy entangled pair

Start with $\cos\alpha|00\rangle+\sin\alpha|11\rangle$ and add noise: white noise (fraction $1-p$), dephasing of one qubit, and amplitude damping of one qubit. Shown: concurrence, negativity, the largest CHSH value (Horodecki formula; classical limit 2) and the entropy of the pair. Parameters: $\alpha$, $p$ and both noise strengths.

**Experiments:** (1) With $\alpha=45^\circ$ and white noise only, find the $p$ below which CHSH is not violated and the $p$ below which entanglement vanishes. Why are they different? (2) Does a weakly entangled *pure* state violate CHSH? (3) Compare dephasing and white noise. Which one never destroys entanglement completely for strength below 1?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_noisy_pair(alpha_deg=45, p_signal=0.9, dephasing=0.0, damping=0.0):
    paulis = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0 + 0j, -1])]
    def state(p):
        al = np.deg2rad(alpha_deg); psi = np.array([np.cos(al), 0, 0, np.sin(al)], complex)
        rho = p * np.outer(psi, psi) + (1 - p) * np.eye(4) / 4; e = np.eye(2)
        rho = (1 - dephasing / 2) * rho + dephasing / 2 * np.kron(e, paulis[2]) @ rho @ np.kron(e, paulis[2])
        ks = [np.kron(e, np.diag([1, np.sqrt(1 - damping)])), np.kron(e, np.array([[0, np.sqrt(damping)], [0, 0]]))]
        return sum(k @ rho @ k.T for k in ks)
    def measures(rho):
        yy = np.kron(paulis[1], paulis[1]); lam = np.sqrt(np.maximum(np.sort(np.linalg.eigvals(rho @ yy @ rho.conj() @ yy).real)[::-1], 0))
        pt = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4); neg = -np.minimum(np.linalg.eigvalsh(pt), 0).sum()
        t = np.array([[np.trace(rho @ np.kron(a, b)).real for b in paulis] for a in paulis]); m = np.sort(np.linalg.eigvalsh(t.T @ t))
        w = np.linalg.eigvalsh(rho); w = w[w > 1e-14]
        return max(0, lam[0] - lam[1:].sum()), neg, 2 * np.sqrt(max(m[1] + m[2], 0)), -(w * np.log2(w)).sum()
    ps = np.linspace(0, 1, 80); curve = np.array([measures(state(q)) for q in ps]); now = measures(state(p_signal))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(ps, curve[:, 0], label="concurrence"); ax[0].plot(ps, 2 * curve[:, 1], "--", label="2 × negativity"); ax[0].plot(ps, curve[:, 2] / 2, label="CHSH / 2")
    ax[0].axhline(1, color="k", ls=":", lw=0.8); ax[0].axvline(p_signal, color="r", lw=0.8); ax[0].set(xlabel="signal fraction $p$", ylim=(0, 1.5)); ax[0].legend(fontsize=8)
    im = ax[1].imshow(state(p_signal).real, cmap="RdBu", vmin=-0.6, vmax=0.6); fig.colorbar(im, ax=ax[1]); lab = ["00", "01", "10", "11"]
    ax[1].set_xticks(range(4), lab); ax[1].set_yticks(range(4), lab); ax[1].grid(False); ax[1].set_title("density matrix (real part)"); plt.tight_layout(); plt.show()
    print(f"concurrence {now[0]:.4f}, negativity {now[1]:.4f}, CHSH {now[2]:.4f} ({'violates' if now[2] > 2 + 1e-9 else 'satisfies'} the classical bound 2), entropy {now[3]:.3f} bits")

try:
    import ipywidgets as widgets
    widgets.interact(lab_noisy_pair, alpha_deg=widgets.IntSlider(value=45, min=0, max=90, step=1, continuous_update=False),
                     p_signal=widgets.FloatSlider(value=0.9, min=0.0, max=1.0, step=0.01, continuous_update=False),
                     dephasing=widgets.FloatSlider(value=0.0, min=0.0, max=1.0, step=0.02, continuous_update=False),
                     damping=widgets.FloatSlider(value=0.0, min=0.0, max=1.0, step=0.02, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_noisy_pair()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Local mixedness signals global entanglement.** A pure global state with a mixed reduced state must be entangled. The Schmidt coefficients carry all the information: the SVD gives them directly, and the entanglement entropy is the Shannon entropy of their squares. Entanglement and mixedness are two sides of the same coin.

**Separability is subtle for mixed states.** Classical noise destroys entanglement before it destroys all correlations: a Werner state with $p<\frac13$ is still correlated but separable. For two qubits, PPT and concurrence decide this question exactly (agreement in all 5000 random trials). In higher dimensions PPT entangled ("bound entangled") states exist, and deciding separability is NP-hard in general (Gurvits, 2003).

**Typical states vs physical states.** A random state is almost maximally entangled (Page): the volume law. Ground states of local Hamiltonians are very special. Away from criticality the half-chain entropy of the Ising chain is independent of $N$ (area law): close to $\ln2$ in the ferromagnet (a cat state built from the symmetry-broken doublet), and a small value set by short-range fluctuations in the paramagnet ($S\approx0.216$ at $h=1.8$ for all $N$ shown). The steepest drop sits slightly above $h=J$ ($h\approx1.1$ on our grid) and moves towards it as $N$ grows. Just below $h=J$ the entropy has a maximum that grows with $N$: this is the finite-size precursor of the logarithmic divergence at the critical point.
At criticality, $S(\ell)$ grows logarithmically with a universal prefactor $c/3$. A chain of only 16–20 sites already gives $c$ to about 1–2 %.

**Monogamy.** In the Heisenberg chain each spin is entangled only with its nearest neighbours ($C_\text{nn}\approx0.39$, $C_\text{nnn}=0$), even though correlations decay only as a power law. Entanglement is shared: the Coffman–Kundu–Wootters inequality $C_{12}^2+C_{13}^2\leq C_{1(23)}^2$ limits how much one spin can be entangled with several others.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: how far can entanglement travel in an optical fibre?

**Problem.** A source in the middle of a telecom fibre sends one photon of each entangled pair to Alice and the other to Bob. The fibre loses 0.2 dB/km. At which distance is the entanglement no longer *detectable*, no longer *nonlocal* (CHSH), or no longer useful for a secret key?

**Model.** A lost photon does not spoil the state: only coincidences are kept. The enemy is the *accidental* coincidence, for example between a real photon and a dark count. With pair rate $\mu$, transmission and detector efficiency $\eta$ on each side, dark-count rate $d$ and coincidence window $\tau_w$,
$$C=\mu\eta^2,\qquad A=(\mu\eta+d)^2\tau_w .$$
Accidentals are uncorrelated, so the state in the coincidence basis is a Werner state (§4.1) with $p=V_0\,C/(C+A)$, where $V_0$ is the intrinsic visibility of the source. For this state: entangled if $p>\tfrac13$, CHSH violated if $p>1/\sqrt2$, and a secret key (one-way BB84-type protocol) if $1-2h_2\!\left(\tfrac{1-p}2\right)>0$, with the binary entropy $h_2$. The numbers used, $\mu=10^7$/s, detector efficiency 0.8, $d=100$/s, $\tau_w=1$ ns, $V_0=0.98$, are typical assumptions, not data of a specific experiment.
""")

code(r'''
from scipy.optimize import brentq as brentq_link

mu_src, eff_det, dark_det, win_c, V_src, loss_db = 1e7, 0.8, 100.0, 1e-9, 0.98, 0.2

def link(L_km, dark=dark_det, mu=mu_src):
    """Signal fraction p and coincidence rate (1/s) for Alice and Bob separated by L_km (source in the middle)."""
    eta = eff_det * 10 ** (-loss_db * L_km / 2 / 10)
    good, acc_c = mu * eta**2, (mu * eta + dark) ** 2 * win_c
    return V_src * good / (good + acc_c), good + acc_c

pauli_l = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)
bell_l = np.array([0, 1, -1, 0]) / np.sqrt(2)

def werner_measures(p):
    """Concurrence and maximal CHSH value from the density matrix itself."""
    rho_w = p * np.outer(bell_l, bell_l) + (1 - p) * np.eye(4) / 4; yy_l = np.kron(pauli_l[1], pauli_l[1])
    lam_w = np.sqrt(np.maximum(np.sort(np.linalg.eigvals(rho_w @ yy_l @ rho_w.conj() @ yy_l).real)[::-1], 0))
    corr_w = np.array([[np.trace(rho_w @ np.kron(a_, b_)).real for b_ in pauli_l] for a_ in pauli_l])
    top2 = np.sort(np.linalg.eigvalsh(corr_w.T @ corr_w))[1:]
    return max(0.0, lam_w[0] - lam_w[1:].sum()), 2 * np.sqrt(top2.sum())

def key_fraction(p):
    q_err = (1 - p) / 2
    return 1 + 2 * (q_err * np.log2(q_err) + (1 - q_err) * np.log2(1 - q_err))

print("distance (km)   coincidences (1/s)   signal fraction p   concurrence   CHSH    key rate (bit/s)")
for L_km in (0, 100, 200, 300, 400, 500):
    p_l, rate_l = link(L_km); c_l, s_l = werner_measures(p_l)
    print(f"{L_km:10d}   {rate_l:18.3g}   {p_l:17.3f}   {c_l:11.3f}   {s_l:5.3f}   {max(0, key_fraction(p_l)) * rate_l / 2:14.3g}")
limits_l = {"secret key": brentq_link(lambda x: key_fraction(link(x)[0]), 50, 800), "CHSH violation": brentq_link(lambda x: werner_measures(link(x)[0])[1] - 2, 50, 800),
            "entanglement": brentq_link(lambda x: link(x)[0] - 1 / 3, 50, 900)}
for name_l, lim in limits_l.items():
    print(f"limit for {name_l:15s}: {lim:5.0f} km, coincidence rate there {link(lim)[1]:.2g} per second")
better = brentq_link(lambda x: key_fraction(link(x, dark=1.0)[0]), 50, 1200)
print(f"with 1 dark count per second (superconducting detectors) the key limit moves to {better:.0f} km")
sat_l = [link(100, mu=m_)[0] for m_ in (1e7, 1e8, 1e9)]
print("brighter source at 100 km, p for 1e7, 1e8, 1e9 pairs/s:", np.round(sat_l, 3))
''')

md(r"""
**Conclusion.** Loss alone does not reduce the *quality* of the entanglement: up to 300 km the signal fraction stays at 0.97. The quality collapses only when the signal sinks to the level of the dark counts, and then the three limits follow within about 50 km of each other: first the key (551 km), then the CHSH violation (562 km), and finally the entanglement itself (601 km). The *rate* is the more serious limit. At 300 km there are only 6 coincidences per second, and at 500 km fewer than three
per hour. Better detectors extend the reach, but the exponential loss remains. A brighter source does not help beyond a point, because uncorrelated photons from different pairs then coincide by accident ($p=0.49$ at $10^9$ pairs/s). This is why satellites, whose loss is not exponential in distance, and quantum repeaters are being developed. The key formula applies to ideal, infinitely long protocols; real rates are lower.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does $S_A=S_B$ hold for any pure state but fail for mixed states?
2. Show that the GHZ state has separable two-qubit marginals although each qubit is maximally mixed.
3. Why does the partial transpose of a separable state remain positive?

### B. Guided mathematical exercises
4. Derive the eigenvalues of $\rho_W^{T_B}$ by hand.
5. Prove that every SU(2)-invariant two-qubit density matrix is a Werner state, and derive $C_{ij}=\max(0,(-12\langle S^z_iS^z_j\rangle-1)/2)$.
6. Show that $\langle\operatorname{Tr}\rho_A^2\rangle=\frac{m+n}{mn+1}$ for Haar-random states (Lubkin's formula).

### C. Programming exercises
7. Generalize `negativity` to $d_A\times d_B$ systems and find a $2\times4$ bound-entangled state from the literature (e.g. Horodecki 1997). Verify that it is PPT.
8. Implement the Rényi entropies $S_\alpha=\frac1{1-\alpha}\ln\operatorname{Tr}\rho^\alpha$ and check $S_\alpha\to S$ as $\alpha\to1$.

### D. Numerical investigation
9. Compute the mutual information $I(A{:}B)=S_A+S_B-S_{AB}$ between two distant spins in the critical Ising chain as a function of their distance.
10. Compute $C_\text{nn}$ in the transverse-field Ising chain as a function of $h$ (Osterloh et al., 2002). Show that the derivative $dC_\text{nn}/dh$ develops a logarithmic singularity near $h=J$.

### E. Independent problem
11. **Entanglement spectrum.** Plot $-\ln s_k^2$ for the half-chain of the Ising and Heisenberg chains, and compare the level structure with the CFT prediction (Li and Haldane, 2008).
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Repeat §5.5(b) for $N=10$, 12, 14 and plot the fitted $c$ against $1/N$. Does it converge to $\frac12$?

### Level 2 — Independent investigation: off-critical saturation
For the Ising chain at $h=1.2$ and $h=0.8$, show that $S(\ell)$ saturates for $\ell\gg\xi$, and relate the saturation value to $\frac c6\ln\xi$ (Calabrese and Cardy, 2004), with $\xi=1/|\ln h|$.

### Level 3 — Research question: Calabrese–Cardy scaling and its corrections
*Hypothesis:* "For the critical Ising chain, $S(\ell)$ obeys the Calabrese–Cardy formula with $c=\frac12$, and the deviations are dominated by oscillating corrections $\propto\cos(2k_F\ell)\,(\frac N\pi\sin\frac{\pi\ell}N)^{-2K}$ that vanish only for $c=1$ chains with $K=\frac12$..."

Test this claim critically. Compute $S(\ell)$ for the critical Ising chain with free fermions (Peschel's correlation-matrix method; $N$ up to several hundred), and for the Heisenberg chain with ED up to $N=24$ (momentum blocks). Fit $c$ with and without correction terms, and compare with Calabrese, Campostrini, Essler and Nienhuis (2010) on the actual form of the corrections. Which part of the hypothesis survives?
""")

md(r"""
## 11. References

### Foundational
1. A. Peres, "Separability criterion for density matrices", *Phys. Rev. Lett.* **77**, 1413 (1996).
2. M. Horodecki, P. Horodecki and R. Horodecki, "Separability of mixed states: necessary and sufficient conditions", *Phys. Lett. A* **223**, 1 (1996).
3. W. K. Wootters, "Entanglement of formation of an arbitrary state of two qubits", *Phys. Rev. Lett.* **80**, 2245 (1998).
4. D. N. Page, "Average entropy of a subsystem", *Phys. Rev. Lett.* **71**, 1291 (1993).
5. P. Calabrese and J. Cardy, "Entanglement entropy and quantum field theory", *J. Stat. Mech.* P06002 (2004).
6. R. Horodecki, P. Horodecki, M. Horodecki and K. Horodecki, "Quantum entanglement", *Rev. Mod. Phys.* **81**, 865 (2009).
7. M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press (2000), ch. 2 and 11.

### Further reading (optional)
8. R. F. Werner, "Quantum states with Einstein-Podolsky-Rosen correlations admitting a hidden-variable model", *Phys. Rev. A* **40**, 4277 (1989).
9. K. M. O'Connor and W. K. Wootters, "Entangled rings", *Phys. Rev. A* **63**, 052302 (2001).
10. A. Osterloh, L. Amico, G. Falci and R. Fazio, "Scaling of entanglement close to a quantum phase transition", *Nature* **416**, 608 (2002).
11. C. Holzhey, F. Larsen and F. Wilczek, "Geometric and renormalized entropy in conformal field theory", *Nucl. Phys. B* **424**, 443 (1994).
12. I. Peschel, "Calculation of reduced density matrices from correlation functions", *J. Phys. A* **36**, L205 (2003).
13. P. Calabrese, M. Campostrini, F. Essler and B. Nienhuis, "Parity effects in the scaling of block entanglement in gapless spin chains", *Phys. Rev. Lett.* **104**, 095701 (2010).
14. R. Islam et al., "Measuring entanglement entropy in a quantum many-body system", *Nature* **528**, 77 (2015).
""")

self_test_cell(B, r'''
checks["real problem: entanglement distribution (key < CHSH < entanglement distance, S = 2 sqrt(2) p)"] = limits_l["secret key"] < limits_l["CHSH violation"] < limits_l["entanglement"] and abs(werner_measures(0.8)[1] - 2 * np.sqrt(2) * 0.8) < 1e-12 and abs(werner_measures(0.8)[0] - 0.7) < 1e-9  # added: real-world
checks["SymPy: Werner PT eigenvalues and concurrence (3p-1)/2"] = sym_ok
checks["partial trace: einsum = reshape = loop; trace 1, Hermitian, positive"] = ptrace_ok
checks["Bell ln 2, GHZ, W, product; pure-state C and E formulas"] = std_ok
checks["SVD = partial-trace entropies; Page average within 3.5 sigma"] = svd_ok and page_ok
checks["Werner separable iff p <= 1/3; PPT <=> C > 0 on 5000 random states"] = werner_ok
checks["spin chains: S(N/2) across h = J, c(TFIM) = 1/2, c(Heis.) = 1, C_nn -> 2 ln 2 - 1"] = mb_ok
''')

OUTPUT = B.save("notebooks/08_open_systems_research/ADV-08_entanglement.ipynb")
