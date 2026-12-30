"""Builder for SP-02: Addition of Angular Momentum."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("SP-02", "Addition of Angular Momentum and Clebsch–Gordan Coefficients", module=4, week=9)
md, code = B.md, B.code

header(B, [
    ("Physical problem", r"Coupling two angular momenta $\mathbf J=\mathbf J_1+\mathbf J_2$: spin–spin, spin–orbit"),
    ("Analytical methods", "Angular-momentum algebra, ladder operators, Clebsch–Gordan series, Condon–Shortley phase convention"),
    ("Numerical methods", "Spin matrices for arbitrary $j$, Kronecker products, simultaneous diagonalization, null spaces and ladder construction of coupled states"),
    ("Prerequisites", "SP-01 (spin-1/2); 3D-02/3D-03 (orbital angular momentum)"),
    ("Packages", "`numpy`, `scipy.linalg` (`null_space`, `eigh`), `matplotlib`, `sympy` (`physics.quantum.cg`); optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 15 s"),
], ["Kronecker products", "Simultaneous diagonalization", "Null spaces", "Phase conventions"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Construct** angular-momentum matrices $J_x,J_y,J_z$ for any $j$ from the ladder operators, and verify $[J_i,J_j]=i\epsilon_{ijk}J_k$ and $J^2=j(j+1)$.
2. **Build** the total angular momentum $\mathbf J=\mathbf J_1\otimes\mathbb 1+\mathbb 1\otimes\mathbf J_2$ with `np.kron`, and find the multiplets $J=|j_1-j_2|,\dots,j_1+j_2$ numerically.
3. **Explain** why a plain eigensolver does not give Clebsch–Gordan coefficients (degeneracy and arbitrary phases), and fix the **Condon–Shortley** convention by a ladder construction.
4. **Verify** the numerical Clebsch–Gordan coefficients against `sympy.physics.quantum.cg` to $10^{-12}$, together with orthogonality and symmetry relations.
5. **Apply** the coupled basis to exchange coupling $\mathbf S_1\cdot\mathbf S_2$ and spin–orbit coupling $\mathbf L\cdot\mathbf S$.
""")

md(r"""
## 2. Physical background

Whenever two sources of angular momentum interact, such as the orbital motion and spin of an electron, the spins of two electrons, or the nuclear and electronic spins, the eigenstates of the
interaction are states of definite **total** angular momentum. The change of basis from the product states $|j_1m_1\rangle|j_2m_2\rangle$ to the coupled states $|JM\rangle$ is given by the
**Clebsch–Gordan (CG) coefficients**. They appear in fine and hyperfine structure (3D-05), selection rules for radiative transitions, the Wigner–Eckart theorem, nuclear and particle physics,
and the singlet–triplet physics of two-electron systems (helium, chemical bonds, quantum dots).

CG coefficients are standard tabulated quantities. Computing them numerically teaches an important general lesson: **eigenvectors of degenerate operators are not unique**. Physics conventions
(phases) must be imposed explicitly before numerical results can be compared with tables.

**Questions investigated**

1. Which total $J$ appear, and how many states does each have?
2. How do we obtain CG coefficients with the standard phases numerically?
3. How do exchange and spin–orbit couplings split the product states?
""")

md(r"""
## 3. Mathematical formulation

For a single angular momentum $j$, in the basis $|j,m\rangle$, $m=j,j-1,\dots,-j$ ($\hbar=1$):

$$
J_z|jm\rangle=m|jm\rangle,\qquad J_\pm|jm\rangle=\sqrt{j(j+1)-m(m\pm1)}\,|j,m\pm1\rangle,\qquad J_x=\tfrac12(J_++J_-),\ J_y=\tfrac1{2i}(J_+-J_-).
$$

For two angular momenta, $|JM\rangle=\sum_{m_1+m_2=M}\langle j_1m_1j_2m_2|JM\rangle\,|j_1m_1\rangle|j_2m_2\rangle$.

| Symbol | Meaning | Values used |
|---|---|---|
| $j_1,j_2$ | angular momenta to couple | $\tfrac12\otimes\tfrac12$, $1\otimes\tfrac12$, $1\otimes1$, $\tfrac32\otimes1$, $2\otimes\tfrac32$, $\tfrac52\otimes2$ |
| $J,M$ | total angular momentum and projection | $|j_1-j_2|\leq J\leq j_1+j_2$ |
""")

code(STANDARD_IMPORTS + r'''
from fractions import Fraction
from scipy.linalg import null_space
from sympy.physics.quantum.cg import CG

print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 The Clebsch–Gordan series

The product space has dimension $(2j_1+1)(2j_2+1)$. $M=m_1+m_2$ is conserved by $J_z$. The number of product states with given $M$ grows by one per unit step down from $M=j_1+j_2$ until $M=|j_1-j_2|$.
Each new state at the top of a step starts a new multiplet, so

$$
j_1\otimes j_2=\bigoplus_{J=|j_1-j_2|}^{j_1+j_2}J,\qquad \sum_{J}(2J+1)=(2j_1+1)(2j_2+1).
$$

### 4.2 Construction and phase convention

* The highest state $|j_1+j_2,j_1+j_2\rangle=|j_1j_1\rangle|j_2j_2\rangle$ is unique. Applying $J_-=J_{1-}+J_{2-}$ generates the multiplet.
* For each lower $J$, $|JJ\rangle$ is the (one-dimensional) **null space of $J_+$** within the $M=J$ subspace, which is fixed up to a phase.
* **Condon–Shortley convention:** all CG coefficients are real, and $\langle j_1\,j_1\,j_2\,(J-j_1)|JJ\rangle>0$. The rest of the multiplet follows from $J_-$, with positive normalization factors.

With this convention, the CG coefficients form a real orthogonal matrix and obey symmetry relations such as $\langle j_1m_1j_2m_2|JM\rangle=(-1)^{j_1+j_2-J}\langle j_2m_2j_1m_1|JM\rangle$.

### 4.3 Coupling Hamiltonians

Since $\mathbf J^2=\mathbf J_1^2+\mathbf J_2^2+2\mathbf J_1\cdot\mathbf J_2$,

$$
\mathbf J_1\cdot\mathbf J_2=\tfrac12\big[J(J+1)-j_1(j_1+1)-j_2(j_2+1)\big]
$$

is diagonal in the coupled basis. For two spins-1/2 this gives $+\frac14$ (triplet, $J=1$) and $-\frac34$ (singlet, $J=0$). For $\mathbf L\cdot\mathbf S$ with $\ell=1$ it gives $+\frac12$ ($j=\frac32$) and $-1$ ($j=\frac12$).
""")

code(r'''
def jmats(j):
    """J_x, J_y, J_z, J_+ for angular momentum j (float or Fraction) in the basis m = j, ..., -j."""
    j = float(j)
    m = np.arange(j, -j - 1, -1)
    jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1).astype(complex)
    jz = np.diag(m).astype(complex)
    return (jp + jp.T) / 2, (jp - jp.T) / 2j, jz, jp


alg_dev = 0.0
for j in [Fraction(1, 2), 1, Fraction(3, 2), 2, Fraction(7, 2), 5]:
    jx, jy, jz, _ = jmats(j)
    J2 = jx @ jx + jy @ jy + jz @ jz
    alg_dev = max(alg_dev, np.abs(jx @ jy - jy @ jx - 1j * jz).max(), np.abs(jy @ jz - jz @ jy - 1j * jx).max(),
                  np.abs(J2 - float(j) * (float(j) + 1) * np.eye(len(J2))).max())
print(f"commutators and J^2 = j(j+1) for j = 1/2 ... 5: max deviation {alg_dev:.1e}")

# symbolic check of the CG series dimension count
dim_ok = all(sum(2 * J + 1 for J in np.arange(abs(j1 - j2), j1 + j2 + 1)) == (2 * j1 + 1) * (2 * j2 + 1)
             for j1 in np.arange(0, 6, 0.5) for j2 in np.arange(0, 6, 0.5))
print("dimension count sum(2J+1) = (2j1+1)(2j2+1) for all j1, j2 <= 5.5:", dim_ok)
assert alg_dev < 1e-13 and dim_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 Total angular momentum by Kronecker products and the multiplet structure

**Algorithm.** $J_i=J_{1i}\otimes\mathbb 1+\mathbb 1\otimes J_{2i}$ with `np.kron`. Diagonalize $J^2$ and read off $J(J+1)$ and the degeneracies. The product-basis index is $(m_1,m_2)\mapsto i_1(2j_2+1)+i_2$.
""")

code(r'''
def total_J(j1, j2):
    A, Bm = jmats(j1), jmats(j2)
    I1, I2_ = np.eye(len(A[0])), np.eye(len(Bm[0]))
    return [np.kron(a, I2_) + np.kron(I1, b) for a, b in zip(A, Bm)]


def multiplets(j1, j2):
    Jx, Jy, Jz, Jp = total_J(j1, j2)
    J2 = Jx @ Jx + Jy @ Jy + Jz @ Jz
    ev = np.linalg.eigvalsh(J2)
    Jvals = np.round((-1 + np.sqrt(1 + 4 * ev)) / 2 * 2) / 2
    vals, counts = np.unique(Jvals, return_counts=True)
    return dict(zip(vals, counts)), np.abs(Jx @ Jy - Jy @ Jx - 1j * Jz).max()


mult_ok = True
for j1, j2 in [(0.5, 0.5), (1, 0.5), (1, 1), (1.5, 1), (2, 1.5), (2.5, 2)]:
    m, cdev = multiplets(j1, j2)
    expected = {J: int(2 * J + 1) for J in np.arange(abs(j1 - j2), j1 + j2 + 1)}
    mult_ok &= (m == expected) and cdev < 1e-12
    print(f"{Fraction(j1).limit_denominator()} x {Fraction(j2).limit_denominator()}: " +
          ", ".join(f"J={Fraction(J).limit_denominator()} (x{c})" for J, c in m.items()) + f";  |[Jx,Jy]-iJz| = {cdev:.0e}")
assert mult_ok
''')

md(r"""
### 5.2 Why `eigh` alone does not give CG coefficients
""")

code(r'''
Jx, Jy, Jz, Jp = total_J(1, 1)
J2 = Jx @ Jx + Jy @ Jy + Jz @ Jz
ev, V = np.linalg.eigh(J2 + 1e-3 * Jz.real)          # lift the M degeneracy slightly
k = np.argmin(np.abs(ev - (2 + 1e-3 * 0)))           # a J = 1, M = 0 state
vec = V[:, k]
print("eigenvector for J = 1, M = 0 from eigh (components on |m1 m2>):")
labels11 = [(m1, m2) for m1 in (1, 0, -1) for m2 in (1, 0, -1)]
print({lab: round(float(c.real), 6) for lab, c in zip(labels11, vec) if abs(c) > 1e-9})
ev2, V2 = np.linalg.eigh(J2 + 1e-3 * Jz.real + 1e-9 * np.diag(np.arange(9)))
print("same state after a tiny change of the matrix:", {lab: round(float(c.real), 6) for lab, c in zip(labels11, V2[:, np.argmin(np.abs(ev2 - 2))]) if abs(c) > 1e-9})
''')

md(r"""
The numerical eigenvector is correct up to an **arbitrary sign** (in general, a phase), and for degenerate eigenvalues it can be an arbitrary combination within the degenerate subspace. A
general-purpose eigensolver knows nothing about the Condon–Shortley convention. Hence the ladder construction below.

### 5.3 Clebsch–Gordan coefficients by null spaces and lowering operators

**Algorithm.**

1. For each $J$ from $j_1+j_2$ down to $|j_1-j_2|$: restrict $J_+$ to the columns of the $M=J$ subspace, compute its null space (`scipy.linalg.null_space`), and project out the previously constructed
higher multiplets. What remains is $|JJ\rangle$.
2. Fix the sign so that the coefficient of $|j_1,j_1\rangle|j_2,J-j_1\rangle$ is positive (Condon–Shortley).
3. Generate $|J,M-1\rangle=J_-|JM\rangle/\sqrt{J(J+1)-M(M-1)}$.
""")

code(r'''
def cg_numeric(j1, j2):
    """Return dict {(m1, m2, J, M): <j1 m1 j2 m2 | J M>} with Condon-Shortley phases."""
    Jx, Jy, Jz, Jp = total_J(j1, j2)
    Jm = Jp.conj().T
    m1s = np.arange(j1, -j1 - 1, -1)
    m2s = np.arange(j2, -j2 - 1, -1)
    Mdiag = np.real(np.diag(Jz))
    states = {}
    for J in np.arange(j1 + j2, abs(j1 - j2) - 1e-9, -1):
        cols = np.where(np.isclose(Mdiag, J))[0]
        ns = null_space(Jp[:, cols])
        top = np.zeros(len(Mdiag), complex)
        top[cols] = ns[:, 0]
        for (Jh, Mh), v in states.items():                    # orthogonalize against higher multiplets (safety)
            if np.isclose(Mh, J):
                top -= np.vdot(v, top) * v
        top /= np.linalg.norm(top)
        i_ref = list(m1s).index(j1) * len(m2s) + list(m2s).index(J - j1)
        top *= np.conj(top[i_ref]) / abs(top[i_ref])          # makes the reference coefficient real and positive
        v = top
        for M in np.arange(J, -J - 1e-9, -1):
            states[(J, M)] = v
            if M > -J:
                v = Jm @ v / np.sqrt(J * (J + 1) - M * (M - 1))
    out = {}
    for (J, M), v in states.items():
        for i1, m1 in enumerate(m1s):
            for i2, m2 in enumerate(m2s):
                c = v[i1 * len(m2s) + i2]
                if abs(c) > 1e-14:
                    out[(m1, m2, J, M)] = c
    return out, states


def to_sym(x):
    return smp.Rational(Fraction(x).limit_denominator(4))


cg_dev, orth_dev, sym_dev, imag_max = 0.0, 0.0, 0.0, 0.0
t0 = time.perf_counter()
n_compared = 0
for j1, j2 in [(0.5, 0.5), (1, 0.5), (1, 1), (1.5, 1), (2, 1.5), (2.5, 2)]:
    num, states = cg_numeric(j1, j2)
    imag_max = max(imag_max, max(abs(c.imag) for c in num.values()))
    for m1 in np.arange(j1, -j1 - 1, -1):
        for m2 in np.arange(j2, -j2 - 1, -1):
            for J in np.arange(abs(j1 - j2), j1 + j2 + 1):
                M = m1 + m2
                if abs(M) > J:
                    continue
                exact = float(CG(to_sym(j1), to_sym(m1), to_sym(j2), to_sym(m2), to_sym(J), to_sym(M)).doit())
                cg_dev = max(cg_dev, abs(num.get((m1, m2, J, M), 0.0).real - exact))
                n_compared += 1
    C = np.array([states[k] for k in sorted(states)]).T
    orth_dev = max(orth_dev, np.abs(C.conj().T @ C - np.eye(len(C))).max(), np.abs(C @ C.conj().T - np.eye(len(C))).max())
    num_sw, _ = cg_numeric(j2, j1)
    for (m1, m2, J, M), c in num.items():
        sym_dev = max(sym_dev, abs(c.real - (-1)**round(j1 + j2 - J) * num_sw.get((m2, m1, J, M), 0.0).real))
print(f"{n_compared} coefficients compared with sympy.physics.quantum.cg: max deviation {cg_dev:.1e}  ({time.perf_counter() - t0:.1f} s)")
print(f"orthogonality of the CG matrix: {orth_dev:.1e};  symmetry (j1 <-> j2) relation: {sym_dev:.1e};  max imaginary part: {imag_max:.1e}")
assert cg_dev < 1e-12 and orth_dev < 1e-12 and sym_dev < 1e-12 and imag_max < 1e-14
''')

md(r"""
The numerically constructed coefficients agree with SymPy's exact values to machine precision. They form an orthogonal matrix and satisfy the exchange symmetry. **The decisive step is the
phase convention**: without it, about half of the coefficients would have the wrong sign.

### 5.4 Coupling Hamiltonians: exchange and spin–orbit
""")

code(r'''
def dot_coupling(j1, j2):
    A, Bm = jmats(j1), jmats(j2)
    return sum(np.kron(a, b) for a, b in zip(A[:3], Bm[:3]))


def coupling_spectrum(j1, j2):
    ev = np.linalg.eigvalsh(dot_coupling(j1, j2))
    vals, counts = np.unique(np.round(ev, 10), return_counts=True)
    return {float(v): int(c) for v, c in zip(vals, counts)}


ex = coupling_spectrum(0.5, 0.5)
ls = coupling_spectrum(1, 0.5)
ld = coupling_spectrum(2, 0.5)
print("S1.S2 for two spins 1/2:", ex, " (theory: -3/4 x1 singlet, +1/4 x3 triplet)")
print("L.S for l = 1, s = 1/2: ", ls, " (theory: -1 x2 [j=1/2], +1/2 x4 [j=3/2])")
print("L.S for l = 2, s = 1/2: ", ld, " (theory: -3/2 x4 [j=3/2], +1 x6 [j=5/2])")
num, states = cg_numeric(1, 0.5)
H_ls = dot_coupling(1, 0.5)
diag_dev = max(abs(np.vdot(v, H_ls @ v).real - 0.5 * (J * (J + 1) - 2 - 0.75)) for (J, M), v in states.items())
print(f"coupled states diagonalize L.S: max deviation of <JM|L.S|JM> from formula {diag_dev:.1e}")
assert ex == {-0.75: 1, 0.25: 3} and ls == {-1.0: 2, 0.5: 4} and ld == {-1.5: 4, 1.0: 6} and diag_dev < 1e-13
''')

md(r"""
### 5.5 Three spins 1/2

The same tools handle more particles. $\tfrac12\otimes\tfrac12\otimes\tfrac12=\tfrac32\oplus\tfrac12\oplus\tfrac12$: the total-spin-1/2 multiplet appears **twice**. Its two copies differ in how the spins are coupled, for example
$(\mathbf S_1+\mathbf S_2)$ first coupled to $S_{12}=0$ or $S_{12}=1$. The transformation between such coupling schemes involves $6j$ symbols (Level 3 challenge).
""")

code(r'''
sx, sy, sz, sp_ = jmats(0.5)
I = np.eye(2)
ops = [np.kron(np.kron(s, I), I) + np.kron(np.kron(I, s), I) + np.kron(np.kron(I, I), s) for s in (sx, sy, sz)]
S2_3 = sum(o @ o for o in ops)
vals, counts = np.unique(np.round(np.linalg.eigvalsh(S2_3), 10), return_counts=True)
three = {float(v): int(c) for v, c in zip(vals, counts)}
print("eigenvalues of S_tot^2 for three spins 1/2:", three, " -> S = 1/2 (x4 = two doublets), S = 3/2 (x4)")
assert three == {0.75: 4, 3.75: 4}
''')

md(r"""
## 6. Comparison of numerical methods

| Method | Result | Remarks |
|---|---|---|
| Tables / SymPy `CG(...).doit()` | exact rationals and square roots | reference values; symbolic cost grows with $j$ |
| Plain `eigh` of $J^2$ (+ small $J_z$) | correct multiplets; eigenvectors with arbitrary phases and mixing | not usable as CG coefficients |
| Null space + ladder construction | CG coefficients with Condon–Shortley phases | general, fast; the phase rule must be imposed by hand |
| Racah's closed formula | exact | sums of factorials; cancellation errors for large $j$ in floating point |
""")

code(r'''
t0 = time.perf_counter(); cg_numeric(5, 4.5); t_num = time.perf_counter() - t0
t0 = time.perf_counter()
_ = [float(CG(5, m1, smp.Rational(9, 2), smp.Rational(2 * M - 2 * m1, 2), 5, M).doit())
     for M in [smp.Rational(1, 2)] for m1 in range(-4, 6)]
t_sym = (time.perf_counter() - t0) / 10
print(f"numerical construction of all CG coefficients for 5 x 9/2 (110 states): {t_num:.3f} s;  SymPy: {t_sym * 1e3:.1f} ms per coefficient")
''')

md(r"""
## 7. Visualization

### 7.1 The CG matrix and coupling spectra
""")

code(r'''
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, (j1, j2) in zip(axs[:2], [(1, 0.5), (2, 1)]):
    num, states = cg_numeric(j1, j2)
    keys = sorted(states, key=lambda k: (-k[1], -k[0]))
    C = np.array([states[k].real for k in keys]).T
    rows = [(m1, m2) for m1 in np.arange(j1, -j1 - 1, -1) for m2 in np.arange(j2, -j2 - 1, -1)]
    order = sorted(range(len(rows)), key=lambda i: -(rows[i][0] + rows[i][1]))
    im = ax.imshow(C[order], cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([f"{Fraction(J).limit_denominator()},{Fraction(M).limit_denominator()}" for J, M in keys], rotation=90, fontsize=6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{Fraction(rows[i][0]).limit_denominator()},{Fraction(rows[i][1]).limit_denominator()}" for i in order], fontsize=6)
    ax.set_xlabel("(J, M)"); ax.set_ylabel("(m1, m2)")
    ax.set_title(f"CG matrix {Fraction(j1).limit_denominator()} x {Fraction(j2).limit_denominator()}: block diagonal in M")
plt.colorbar(im, ax=axs[1], fraction=0.046)
for x0, (name, spec) in enumerate([("S1.S2 (1/2 x 1/2)", ex), ("L.S (l=1)", ls), ("L.S (l=2)", ld)]):
    for E, g in spec.items():
        axs[2].hlines(E, x0 - 0.3, x0 + 0.3, lw=2)
        axs[2].text(x0 + 0.33, E, f"x{g}", va="center", fontsize=8)
axs[2].set_xticks(range(3)); axs[2].set_xticklabels(["S1.S2\n(1/2 x 1/2)", "L.S\n(l = 1)", "L.S\n(l = 2)"])
axs[2].set_ylabel(r"eigenvalue ($\hbar^2$)"); axs[2].set_title("Coupling splits product states into J multiplets")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 The vector model: distribution of $m_1$ in a coupled state

$|\langle j_1m_1j_2m_2|JM\rangle|^2$ is the probability of finding $m_1$ in the state $|JM\rangle$. For large $j$ it approaches the classical distribution of a vector $\mathbf J_1$ precessing about $\mathbf J$.
""")

code(r'''
fig, ax = plt.subplots(figsize=(7, 3.8))
j1, j2 = 6, 4
num, states = cg_numeric(j1, j2)
for J, c in [(10, "C0"), (6, "C1"), (2, "C2")]:
    m1s = np.arange(j1, -j1 - 1, -1)
    p = [abs(num.get((m1, 0 - m1, J, 0), 0))**2 for m1 in m1s]
    ax.bar(m1s + {10: -0.25, 6: 0, 2: 0.25}[J], p, width=0.25, color=c, label=f"J = {J}, M = 0")
ax.set_xlabel("$m_1$"); ax.set_ylabel(r"$|\langle j_1m_1j_2m_2|JM\rangle|^2$"); ax.legend(fontsize=8)
ax.set_title(r"$j_1=6$, $j_2=4$: probabilities of $m_1$ in coupled states")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Interactive exploration (optional)
""")

code(r'''
def explore(j1=1.5, j2=1.0):
    m, _ = multiplets(j1, j2)
    print(f"{j1} x {j2} = " + " + ".join(f"{Fraction(J).limit_denominator()}" for J in m))


try:
    import ipywidgets as widgets
    widgets.interact(explore, j1=widgets.FloatSlider(value=1.5, min=0.5, max=4, step=0.5), j2=widgets.FloatSlider(value=1.0, min=0.5, max=4, step=0.5))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.4 Interactive parameter laboratory: two coupled angular momenta in a magnetic field

Levels of $H=A\,\mathbf J_1\cdot\mathbf J_2+B(g_1J_{1z}+g_2J_{2z})$ against $B$. Parameters: $j_1$, $j_2$, the coupling $A$ and the ratio $g_2/g_1$ (with $g_1=1$). The right panel shows $\langle J^2\rangle$ at the marked field for each state.

**Experiments:** (1) At $B=0$, check the multiplets $J=|j_1-j_2|,\dots,j_1+j_2$ and their order for both signs of $A$. (2) Set $g_2/g_1=1$: why are all lines straight, and why does $\langle J^2\rangle$ stay constant? (3) Set $g_2\approx0$ (electron plus nucleus). At which field does $J$ stop being a good quantum number?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_coupled_spins(j1=0.5, j2=1.5, coupling=1.0, g_ratio=0.0, b_mark=1.0):
    def ops(j):
        m = np.arange(j, -j - 1, -1); up = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
        return (up + up.T) / 2, (up - up.T) / 2j, np.diag(m)
    a, b = ops(j1), ops(j2); ia, ib = np.eye(len(a[0])), np.eye(len(b[0]))
    a = [np.kron(o, ib) for o in a]; b = [np.kron(ia, o) for o in b]
    dot = sum(p @ q for p, q in zip(a, b)); j_sq = sum((p + q) @ (p + q) for p, q in zip(a, b))
    m_tot = np.real(np.diag(a[2] + b[2])); zee = a[2] + g_ratio * b[2]
    fields = np.linspace(0, 5, 120)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m in np.unique(m_tot):                                              # M is conserved: treat each block separately
        s = np.ix_(m_tot == m, m_tot == m); col = plt.cm.viridis((m - m_tot.min()) / np.ptp(m_tot))
        ax[0].plot(fields, [np.linalg.eigvalsh((coupling * dot + f * zee)[s]) for f in fields], color=col, lw=1.3)
        w, v = np.linalg.eigh((coupling * dot + b_mark * zee)[s])
        ax[1].scatter(w, np.real(np.einsum("ia,ij,ja->a", v.conj(), j_sq[s], v)), color=col, s=30)
    for j in np.arange(abs(j1 - j2), j1 + j2 + 1):
        ax[1].axhline(j * (j + 1), color="0.6", lw=0.8, ls=":")
    ax[0].axvline(b_mark, color="r", lw=0.8); ax[0].set(xlabel="$B$", ylabel="$E$", title="levels (colour: $M$)")
    ax[1].set(xlabel="$E$ at the red line", ylabel="$\\langle J^2\\rangle$", title="dotted: $J(J+1)$"); plt.tight_layout(); plt.show()
    print("zero-field multiplets:", ", ".join(f"J={j:g}: E={coupling / 2 * (j * (j + 1) - j1 * (j1 + 1) - j2 * (j2 + 1)):.3f}" for j in np.arange(abs(j1 - j2), j1 + j2 + 1)))

try:
    import ipywidgets as widgets
    widgets.interact(lab_coupled_spins, j1=widgets.Dropdown(options=[0.5, 1.0, 1.5, 2.0], value=0.5),
                     j2=widgets.Dropdown(options=[0.5, 1.0, 1.5, 2.0, 2.5, 3.5], value=1.5),
                     coupling=widgets.FloatSlider(value=1.0, min=-2.0, max=2.0, step=0.1, continuous_update=False),
                     g_ratio=widgets.FloatSlider(value=0.0, min=-1.0, max=2.0, step=0.05, continuous_update=False),
                     b_mark=widgets.FloatSlider(value=1.0, min=0.0, max=5.0, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_coupled_spins()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Singlet and triplet.** Two spins-1/2 combine into a symmetric triplet ($S=1$) and an antisymmetric singlet ($S=0$). Combined with the Pauli principle, the symmetry of the spin state fixes the
symmetry of the spatial wave function. This is the origin of exchange energy, Hund's rules and covalent bonding: the "exchange interaction" $J\,\mathbf S_1\cdot\mathbf S_2$ is electrostatic in origin.

**Spin–orbit coupling.** $\mathbf L\cdot\mathbf S$ splits a $p$ level into $j=\frac32$ (four states) and $j=\frac12$ (two states), with the interval rule $\Delta E\propto j_\text{upper}$. This is the fine structure of alkali
D lines and of hydrogen (3D-05).

**Conventions are physics bookkeeping.** CG phases are not observable by themselves, but consistency is essential: mixing conventions between tables, codes and derivations produces sign errors
in matrix elements, which then appear as wrong interference terms. Numerical work must state its conventions.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: the 21-cm line of hydrogen

**Problem.** Neutral hydrogen in the Galaxy is mapped with the radio line between the $F=1$ and $F=0$ levels of the ground state. (a) Predict its frequency. (b) A cloud is observed at 1420.026 MHz: how fast does it move? (c) A hydrogen maser uses the same transition as a clock. How well must its magnetic field be controlled for a relative stability of $10^{-13}$?

**Theory.** The coupling is $H=hA\,\mathbf S\cdot\mathbf I$ with the Fermi contact constant. The singlet–triplet splitting is
$$\nu_0=\frac{4}{3}\,g_e g_p\,\frac{m_e}{m_p}\,\alpha^2\,cR_\infty\left(1+\frac{m_e}{m_p}\right)^{-3}.$$
In a field, $H$ gains $\mu_B g_eB S_z-g_p\mu_NBI_z$. We diagonalize the $4\times4$ matrix. The "clock" transition $M_F=0\to0$ should shift only quadratically, $\nu_0\sqrt{1+x^2}$ with $x=(g_e\mu_B+g_p\mu_N)B/h\nu_0$ (Breit–Rabi formula).
""")

code(r'''
from scipy import constants as SI

g_el = abs(SI.physical_constants["electron g factor"][0]); g_pr = SI.physical_constants["proton g factor"][0]
muB_Hz = SI.physical_constants["Bohr magneton in Hz/T"][0]; muN_Hz = SI.physical_constants["nuclear magneton in MHz/T"][0] * 1e6
nu_meas = 1420.405751768e6                                                  # Hz, measured (hydrogen maser)
nu_pred = 4 / 3 * g_el * g_pr * SI.m_e / SI.m_p * SI.alpha**2 * SI.c * SI.Rydberg / (1 + SI.m_e / SI.m_p) ** 3
print(f"predicted {nu_pred / 1e6:.3f} MHz, measured {nu_meas / 1e6:.3f} MHz, relative difference {nu_pred / nu_meas - 1:.1e}, wavelength {SI.c / nu_meas * 100:.2f} cm")

nu_cloud = 1420.026e6
v_cloud = SI.c * (nu_meas - nu_cloud) / nu_meas
print(f"cloud velocity {v_cloud / 1e3:.1f} km/s (positive: receding)")

s_half = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([0.5, -0.5])]

def hyperfine_levels(B_T):
    """Energies/h in Hz of the hydrogen ground state in a field B (tesla)."""
    H_hf = nu_meas * sum(np.kron(s, s) for s in s_half)
    return np.linalg.eigvalsh(H_hf + B_T * (g_el * muB_Hz * np.kron(s_half[2], np.eye(2)) - g_pr * muN_Hz * np.kron(np.eye(2), s_half[2])))

B_clk = 1e-3                                                                # T: large enough to avoid rounding errors
lev_clk = hyperfine_levels(B_clk)                                           # order: F=0 | 1,-1 | 1,0 | 1,+1
x_clk = (g_el * muB_Hz + g_pr * muN_Hz) * B_clk / nu_meas
clock_num, clock_BR = lev_clk[2] - lev_clk[0] - nu_meas, nu_meas * (np.sqrt(1 + x_clk**2) - 1)
quad_coeff = clock_num / B_clk**2
print(f"clock shift at 1 mT: diagonalization {clock_num:.1f} Hz, Breit-Rabi {clock_BR:.1f} Hz -> {quad_coeff * 1e-12:.4f} Hz per (uT)^2")
print(f"field-sensitive transition F=0 -> F=1, M=1: {(lev_clk[3] - lev_clk[0] - nu_meas) / B_clk * 1e-6:.0f} Hz per uT")
B_work = 0.1e-6
dB_max = 1e-13 * nu_meas / (2 * quad_coeff * B_work)
print(f"at a working field of 0.1 uT the field must be constant within {dB_max * 1e9:.2f} nT")
''')

md(r"""
**Conclusion.** The theory gives 1420.49 MHz, which agrees with the measurement to 6 parts in $10^5$. The remaining difference is real physics: relativistic and radiative corrections and the structure of the proton. The cloud recedes at 80 km/s, a typical velocity in the rotating Galaxy (the correction for the motion of the Earth is omitted here).
In the maser, the $M_F=0\to0$ line shifts by only 0.28 Hz per µT$^2$, while the field-sensitive line shifts by 14 kHz per µT. Even so, at a working field of 0.1 µT the field has to be constant within about 2.6 nT, that is, about 1/20 000 of the Earth's field. This explains the several layers of magnetic shielding around such clocks.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. List the possible $J$ for $j_1=\frac32$, $j_2=2$, and check the dimension count.
2. Write the singlet and the three triplet states of two spins-1/2 in the product basis.
3. Why must all CG coefficients with $m_1+m_2\neq M$ vanish?

### B. Guided mathematical exercises
4. Construct $|\tfrac12,\tfrac12\rangle$ for $\ell=1$, $s=\frac12$ by hand, using the null space of $J_+$.
5. Prove $\mathbf J_1\cdot\mathbf J_2=\frac12[J^2-J_1^2-J_2^2]$ and use it for $\mathbf L\cdot\mathbf S$.
6. Derive the symmetry relation $\langle j_1m_1j_2m_2|JM\rangle=(-1)^{j_1+j_2-J}\langle j_2m_2j_1m_1|JM\rangle$ from the construction.

### C. Programming exercises
7. Implement Racah's closed formula and compare its floating-point accuracy with the ladder construction for $j_1=j_2=40$.
8. Compute the Wigner 3j symbols from your CG coefficients and verify their orthogonality relations.

### D. Numerical investigation
9. Compare the distribution in §7.2 with the classical probability density of $m_1$ for a vector of length $\sqrt{j_1(j_1+1)}$ precessing about $\mathbf J$. How does the agreement improve with $j$?
10. Diagonalize the Heisenberg Hamiltonian $J\sum_i\mathbf S_i\cdot\mathbf S_{i+1}$ for a ring of 4 spins-1/2, and classify the states by total $S$.

### E. Independent problem
11. **Hyperfine structure.** For the hydrogen ground state, couple the electron and proton spins ($\mathbf F=\mathbf S+\mathbf I$) and derive the 21-cm splitting structure $F=0,1$ from $A\,\mathbf I\cdot\mathbf S$.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.3 for $j_1=3$, $j_2=\frac52$ and confirm agreement with SymPy for a random sample of 50 coefficients.

### Level 2 — Independent investigation: semiclassical CG coefficients
For large $j$, compare $|\langle j_1m_1j_2m_2|JM\rangle|^2$ with the Ponzano–Regge / Wigner semiclassical approximation, an Airy-type function near the classical turning points. Quantify the agreement as a function of $j$.

### Level 3 — Research question: three spins and recoupling
*Hypothesis:* "The overlap between the coupling schemes $((j_1j_2)j_{12},j_3)J$ and $(j_1,(j_2j_3)j_{23})J$ is given by $6j$ symbols,
$\langle(j_{12}j_3)J|(j_1j_{23})J\rangle=(-1)^{j_1+j_2+j_3+J}\sqrt{(2j_{12}+1)(2j_{23}+1)}\begin{Bmatrix}j_1&j_2&j_{12}\\j_3&J&j_{23}\end{Bmatrix}$."

Construct both coupled bases numerically with the tools of this notebook, compute the overlap matrices, and compare with `sympy.physics.wigner.wigner_6j`. Then apply the result to the two
$S=\frac12$ doublets of three spins.
""")

md(r"""
## 11. References

### Foundational
1. E. U. Condon and G. H. Shortley, *The Theory of Atomic Spectra*, Cambridge University Press (1935).
2. G. Racah, "Theory of complex spectra. II", *Phys. Rev.* **62**, 438 (1942).
3. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 3rd ed., Cambridge University Press (2020), §3.8.
4. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §4.4.3.

### Further reading (optional)
5. A. R. Edmonds, *Angular Momentum in Quantum Mechanics*, Princeton University Press (1957).
6. D. A. Varshalovich, A. N. Moskalev and V. K. Khersonskii, *Quantum Theory of Angular Momentum*, World Scientific (1988).
""")

self_test_cell(B, r'''
checks["real problem: 21-cm line within 1e-4 of the measurement, clock shift = Breit-Rabi"] = abs(nu_pred / nu_meas - 1) < 1e-4 and abs(clock_num / clock_BR - 1) < 1e-6  # added: real-world
checks["commutators and J^2 for j up to 5"] = alg_dev < 1e-13
checks["dimension count of CG series"] = dim_ok
checks["multiplets J = |j1-j2| ... j1+j2"] = mult_ok
checks["CG = SymPy (1e-12)"] = cg_dev < 1e-12
checks["CG orthogonality"] = orth_dev < 1e-12
checks["CG symmetry under j1 <-> j2"] = sym_dev < 1e-12
checks["CG real (Condon-Shortley)"] = imag_max < 1e-14
checks["S1.S2 and L.S spectra"] = ex == {-0.75: 1, 0.25: 3} and ls == {-1.0: 2, 0.5: 4} and ld == {-1.5: 4, 1.0: 6}
checks["coupled basis diagonalizes L.S"] = diag_dev < 1e-13
checks["three spins: 3/2 + 1/2 + 1/2"] = three == {0.75: 4, 3.75: 4}
''')

OUTPUT = B.save("notebooks/04_spin_angular_momentum/SP-02_addition_of_angular_momentum.ipynb")
