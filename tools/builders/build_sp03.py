"""Builder for SP-03: Spin-1 Quantum System."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("SP-03", "Spin-1 Systems: Anisotropy, Quadrupole Moments and the NV Centre", module=4, week=9)
md, code = B.md, B.code

header(B, [
    ("Physical problem", r"A spin-1 with single-ion anisotropy $DS_z^2$ in a magnetic field (e.g. the nitrogen-vacancy centre in diamond)"),
    ("Analytical methods", "Ladder operators, spin-1 rotation matrices, perturbation theory for level shifts, dipole and quadrupole moments"),
    ("Numerical methods", "Matrix construction from ladder operators, `expm` vs closed-form rotations, level diagrams by diagonalization, time evolution"),
    ("Prerequisites", "SP-01 (spin-1/2), SP-02 (angular-momentum matrices)"),
    ("Packages", "`numpy`, `scipy` (`linalg.expm`, `constants`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 10 s"),
], ["Ladder operators", "Exact diagonalization", "Matrix exponentials", "Quadrupole tensor"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Construct** spin-1 matrices from ladder operators and verify $[S_i,S_j]=i\epsilon_{ijk}S_k$, $S^2=2\hbar^2$ and the spin-1 identity $S_i^3=S_i$.
2. **Compute** spin-1 rotations in closed form and compare them with `expm`.
3. **Analyse** the level structure of $H=DS_z^2+\gamma\mathbf B\cdot\mathbf S$: zero-field splitting, level crossings and anticrossings (NV centre).
4. **Explain** why a spin-1 state is not described by $\langle\mathbf S\rangle$ alone: pure states can have $\langle\mathbf S\rangle=0$, and the **quadrupole tensor** is needed.
5. **Simulate** one-axis twisting under $DS_z^2$, a dynamics that has no counterpart for spin-1/2.
""")

md(r"""
## 2. Physical background

Spin-1 systems include the deuteron, the $^{14}$N nucleus, spinor Bose–Einstein condensates ($^{87}$Rb, $^{23}$Na in the $F=1$ manifold), triplet excitons and, most prominently today, the
**nitrogen-vacancy (NV) centre** in diamond. Its electronic ground state is a spin triplet. The crystal field splits $m_s=0$ from $m_s=\pm1$ by $D\approx2.87$ GHz even without a magnetic field (zero-field splitting).
Optical pumping and spin-dependent fluorescence make the NV centre a room-temperature qubit and a nanoscale magnetometer (Doherty et al., 2013).

Spin-1 is richer than spin-1/2. Its state space is 3-dimensional, a pure state has 4 real parameters instead of 2, and there is no Bloch sphere. Rank-2 tensors such as $S_z^2$ are no
longer trivial ($S_z^2=\frac14$ for spin-1/2), so they can enter the Hamiltonian and generate new dynamics.

**Questions investigated**

1. How does the zero-field splitting shape the response to magnetic fields?
2. Which observables are needed to characterize a spin-1 state?
3. What dynamics does $DS_z^2$ generate?
""")

md(r"""
## 3. Mathematical formulation

Basis $|m\rangle$, $m=+1,0,-1$ ($\hbar=1$):

$$
S_z=\begin{pmatrix}1&0&0\\0&0&0\\0&0&-1\end{pmatrix},\quad S_+=\sqrt2\begin{pmatrix}0&1&0\\0&0&1\\0&0&0\end{pmatrix},\quad S_x=\tfrac12(S_++S_-),\ S_y=\tfrac1{2i}(S_+-S_-),
$$

$$
H=DS_z^2+E(S_x^2-S_y^2)+\gamma\,\mathbf B\cdot\mathbf S .
$$

| Symbol | Meaning | Value in code |
|---|---|---|
| $D$ | axial zero-field splitting | NV: 2.870 GHz (frequency units, $h=1$) |
| $E$ | transverse (rhombic) anisotropy | 0 (and 5 MHz in one example) |
| $\gamma$ | electron gyromagnetic ratio $g\mu_B/h$ | 28.0 GHz/T ($g\approx2.003$ for NV, here 2.0028) |
""")

code(STANDARD_IMPORTS + r'''
from scipy.linalg import expm

SQ2 = np.sqrt(2)
Sp = SQ2 * np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=complex)
Sm = Sp.conj().T
Sx, Sy, Sz = (Sp + Sm) / 2, (Sp - Sm) / 2j, np.diag([1.0, 0.0, -1.0]).astype(complex)
S = np.array([Sx, Sy, Sz])
I3 = np.eye(3, dtype=complex)
rng = np.random.default_rng(7)
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Algebra

Besides the commutation relations, spin 1 obeys $S_i(S_i-1)(S_i+1)=0$ (eigenvalues $0,\pm1$), that is $S_i^3=S_i$. Therefore $e^{-i\theta S_i}=\mathbb 1-i\sin\theta\,S_i-(1-\cos\theta)\,S_i^2$, the spin-1 analogue of
the Pauli formula. For $S_y$ this gives the Wigner matrix $d^{(1)}(\theta)$.

### 4.2 Levels of the NV Hamiltonian

* **Axial field** $\mathbf B=B\hat z$: $H$ is diagonal with $E_0=0$ and $E_{\pm1}=D\pm\gamma B$. The levels $m=0$ and $m=-1$ cross at $B_c=D/\gamma\approx102.4$ mT, the ground-state level (anti)crossing (GSLAC).
* **Transverse field** $\mathbf B=B\hat x$, $\gamma B\ll D$: second-order perturbation theory gives $E_0\approx-2\cdot\frac{(\gamma B/\sqrt2)^2}{D}=-\frac{(\gamma B)^2}{D}$ (two couplings $\langle\pm1|S_x|0\rangle=1/\sqrt2$), while $m=\pm1$ split into
$\frac{1}{\sqrt2}(|{+1}\rangle\pm|{-1}\rangle)$ at $D$ and $D+\frac{(\gamma B)^2}{D}$.
* A small misalignment couples $m=0$ and $m=-1$ near $B_c$, and the crossing becomes an **anticrossing**.

### 4.3 Dipole and quadrupole moments

A spin-1 density matrix has $3^2-1=8$ real parameters: 3 in $\langle\mathbf S\rangle$ and 5 in the traceless symmetric **quadrupole tensor** $Q_{ij}=\langle\tfrac12\{S_i,S_j\}\rangle-\tfrac23\delta_{ij}$. Example: the pure state
$|m=0\rangle$ has $\langle\mathbf S\rangle=0$ but $Q=\mathrm{diag}(\tfrac13,\tfrac13,-\tfrac23)$. It is "aligned" but not "oriented". For spin-1/2, $\langle\sigma_i\sigma_j+\sigma_j\sigma_i\rangle/2=\delta_{ij}$ carries no information.

### 4.4 One-axis twisting

Under $H=DS_z^2$, a spin-coherent state along $x$, $|\theta=\frac\pi2,\phi=0\rangle=\big(\tfrac12,\tfrac1{\sqrt2},\tfrac12\big)$, evolves with phases $e^{-iDm^2t}$. One finds $\langle S_x\rangle(t)=\cos Dt$ and $\langle S_y\rangle=\langle S_z\rangle=0$, while the Heisenberg equation $\frac{d}{dt}S_x=-D\{S_y,S_z\}$ transfers the signal into the quadrupole component $\langle\{S_y,S_z\}\rangle=2Q_{yz}=\sin Dt$: the length of
$\langle\mathbf S\rangle$ oscillates between 1 and 0, while the state stays pure. At $Dt=\pi/2$ the dipole moment vanishes completely, and all information sits in the quadrupole tensor.
""")

code(r'''
sp_s = smp.sqrt(2) * smp.Matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
sm_s = sp_s.T
sx_s, sy_s, sz_s = (sp_s + sm_s) / 2, (sp_s - sm_s) / (2 * smp.I), smp.diag(1, 0, -1)
comm_ok = all(smp.simplify(a * b - b * a - smp.I * c) == smp.zeros(3) for a, b, c in [(sx_s, sy_s, sz_s), (sy_s, sz_s, sx_s), (sz_s, sx_s, sy_s)])
S2_s = smp.simplify(sx_s**2 + sy_s**2 + sz_s**2)
cube_ok = all(smp.simplify(a**3 - a) == smp.zeros(3) for a in (sx_s, sy_s, sz_s))
th = smp.symbols("theta", real=True)
d1 = smp.simplify(smp.eye(3) - smp.I * smp.sin(th) * sy_s - (1 - smp.cos(th)) * sy_s**2)
d1_ref = smp.Matrix([[(1 + smp.cos(th)) / 2, -smp.sin(th) / smp.sqrt(2), (1 - smp.cos(th)) / 2],
                     [smp.sin(th) / smp.sqrt(2), smp.cos(th), -smp.sin(th) / smp.sqrt(2)],
                     [(1 - smp.cos(th)) / 2, smp.sin(th) / smp.sqrt(2), (1 + smp.cos(th)) / 2]])
d1_ok = smp.simplify(d1 - d1_ref) == smp.zeros(3)
t_s, D_s = smp.symbols("t D", positive=True)
coh = smp.Matrix([smp.Rational(1, 2), 1 / smp.sqrt(2), smp.Rational(1, 2)])
psi_t = smp.diag(smp.exp(-smp.I * D_s * t_s), 1, smp.exp(-smp.I * D_s * t_s)) * coh
Sx_t = smp.simplify((psi_t.H * sx_s * psi_t)[0].rewrite(smp.cos))
print("commutators:", comm_ok, "| S^2 =", S2_s.tolist(), "| S_i^3 = S_i:", cube_ok, "| d^1(theta) closed form:", d1_ok)
print("one-axis twisting: <S_x>(t) =", Sx_t)
assert comm_ok and S2_s == 2 * smp.eye(3) and cube_ok and d1_ok and smp.simplify(Sx_t - smp.cos(D_s * t_s)) == 0
''')

md(r"""
## 5. Numerical methods

### 5.1 Rotations: closed form versus `expm`
""")

code(r'''
def R_closed(theta, n):
    n = np.asarray(n, float) / np.linalg.norm(n)
    Sn = np.tensordot(n, S, axes=1)
    return I3 - 1j * np.sin(theta) * Sn - (1 - np.cos(theta)) * Sn @ Sn


rot_dev, unit_dev = 0.0, 0.0
for _ in range(200):
    n, theta = rng.normal(size=3), rng.uniform(0, 30)
    Rc = R_closed(theta, n)
    rot_dev = max(rot_dev, np.abs(Rc - expm(-1j * theta * np.tensordot(n / np.linalg.norm(n), S, axes=1))).max())
    unit_dev = max(unit_dev, np.abs(Rc.conj().T @ Rc - I3).max())
R2pi = R_closed(2 * np.pi, rng.normal(size=3))
print(f"closed-form spin-1 rotations vs expm: {rot_dev:.1e};  unitarity: {unit_dev:.1e};  R(2 pi) = 1: {np.allclose(R2pi, I3)}")
alg_num = max(np.abs(Sx @ Sy - Sy @ Sx - 1j * Sz).max(), np.abs(sum(s @ s for s in S) - 2 * I3).max())
assert rot_dev < 1e-13 and unit_dev < 1e-14 and np.allclose(R2pi, I3) and alg_num < 1e-15
''')

md(r"""
Unlike spin-1/2, a $2\pi$ rotation of an integer spin is the identity. Integer spins are representations of SO(3) itself.

### 5.2 The NV centre: level diagrams
""")

code(r'''
D_NV = 2.870          # GHz
GAM = 28.0249514 * 2.0028 / 2.00231930436   # GHz/T for g = 2.0028 (electron value rescaled)


def H_nv(B, theta=0.0, D=D_NV, E=0.0):
    Bv = B * np.array([np.sin(theta), 0, np.cos(theta)])
    return D * Sz @ Sz + E * (Sx @ Sx - Sy @ Sy) + GAM * np.tensordot(Bv, S, axes=1)


# axial field: exact linear levels
Bs = np.linspace(0, 0.15, 301)
lev_ax = np.array([np.linalg.eigvalsh(H_nv(B)) for B in Bs])
exact_ax = np.sort(np.array([np.zeros_like(Bs), D_NV + GAM * Bs, D_NV - GAM * Bs]).T, axis=1)
ax_dev = np.abs(lev_ax - exact_ax).max()
B_c = D_NV / GAM
print(f"axial field: max |numerical - (0, D +- gamma B)| = {ax_dev:.1e};  level crossing at B_c = D/gamma = {B_c * 1e3:.2f} mT")

# misaligned field: anticrossing gap near B_c
gaps = {}
for th_deg in (0.5, 1.0, 2.0):
    Bgrid = np.linspace(B_c - 0.004, B_c + 0.004, 4001)
    g = [np.diff(np.linalg.eigvalsh(H_nv(B, np.radians(th_deg))))[0] for B in Bgrid]
    gaps[th_deg] = min(g)
    print(f"misalignment {th_deg:3.1f} deg: minimum gap between the two lowest levels near B_c = {min(g) * 1e3:.2f} MHz")
lin = np.polyfit(np.radians(list(gaps)), list(gaps.values()), 1)
print(f"gap is linear in the misalignment angle: slope {lin[0]:.3f} GHz/rad, intercept {lin[1] * 1e3:.3f} MHz")

# transverse field: second-order perturbation theory
pt_dev = 0.0
for B in (0.002, 0.004, 0.008):
    ev = np.linalg.eigvalsh(H_nv(B, np.pi / 2))
    b2 = (GAM * B)**2 / D_NV
    pt_dev = max(pt_dev, abs(ev[0] + b2) / b2, abs(ev[1] - D_NV) / b2, abs(ev[2] - D_NV - b2) / b2)
print(f"transverse field: relative deviation from E = -(gB)^2/D, D, D + (gB)^2/D (second order): {pt_dev:.2e}")
assert ax_dev < 1e-12 and lin[1] < 2e-3 and pt_dev < 0.01
''')

md(r"""
In an axial field the levels are exactly linear, and $m_s=0$ and $m_s=-1$ cross at $B_c=102.4$ mT. A misalignment of only $1^\circ$ opens a gap of tens of MHz, and the gap grows linearly with the angle.
Experiments use this anticrossing to transfer polarization to nuclear spins. In a transverse field the levels shift quadratically. The second-order formulas hold to within the stated percent level for
$\gamma B\ll D$.

### 5.3 Dipole versus quadrupole description of states
""")

code(r'''
def moments(psi):
    rho = np.outer(psi, psi.conj())
    s = np.real([np.trace(rho @ Si) for Si in S])
    Q = np.real([[np.trace(rho @ (S[i] @ S[j] + S[j] @ S[i]) / 2) for j in range(3)] for i in range(3)]) - 2 / 3 * np.eye(3)
    return s, Q


m0 = np.array([0, 1, 0], complex)
s0, Q0 = moments(m0)
print(f"|m=0>: <S> = {np.round(s0, 12)}, Q = diag{np.round(np.diag(Q0), 6)}  (pure state with zero dipole moment)")
lens = []
for _ in range(20000):
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v /= np.linalg.norm(v)
    lens.append(np.linalg.norm(moments(v)[0]))
lens = np.array(lens)
coh = np.array([0.5, 1 / SQ2, 0.5], complex)
print(f"random pure spin-1 states: |<S>| ranges over [{lens.min():.3f}, {lens.max():.3f}];  coherent state |<S>| = {np.linalg.norm(moments(coh)[0]):.12f}")
print("for comparison, every pure spin-1/2 state has |<sigma>| = 1 exactly (SP-01)")
assert np.allclose(s0, 0) and np.allclose(np.diag(Q0), [1 / 3, 1 / 3, -2 / 3]) and lens.max() <= 1 + 1e-12 and lens.min() < 0.05
''')

md(r"""
### 5.4 One-axis twisting
""")

code(r'''
D1 = 1.0
ts = np.linspace(0, 2 * np.pi, 401)
traj = []
for t in ts:
    psi = expm(-1j * D1 * Sz @ Sz * t) @ coh
    s, Q = moments(psi)
    traj.append((*s, np.linalg.norm(s), 2 * Q[1, 2], abs(np.vdot(psi, psi))))      # 2 Q_yz = <{S_y, S_z}>
traj = np.array(traj)
twist_dev = np.abs(traj[:, 0] - np.cos(D1 * ts)).max()
quad_dev = np.abs(traj[:, 4] - np.sin(D1 * ts)).max()          # Heisenberg: d<S_x>/dt = -D <{S_y,S_z}>
purity_dev = np.abs(traj[:, 5] - 1).max()
i_half = np.argmin(np.abs(ts - np.pi / 2))
print(f"<{{S_y,S_z}}>(t) vs sin(Dt): max deviation {quad_dev:.1e}")
print(f"<S_x>(t) vs cos(Dt): max deviation {twist_dev:.1e};  |<S>| at Dt = pi/2: {traj[i_half, 3]:.1e};  norm conserved to {purity_dev:.1e}")
print(f"revival: |<S>| at Dt = pi: {traj[np.argmin(np.abs(ts - np.pi)), 3]:.12f} (points along -x), at Dt = 2pi: {traj[-1, 3]:.12f}")
half_spin = 0.5 * np.array([[1, 0], [0, -1]])
print("spin-1/2 check: (sigma_z/2)^2 =", np.round(half_spin @ half_spin, 3).tolist(), "-> D S_z^2 is a constant, no dynamics")
assert twist_dev < 1e-12 and quad_dev < 1e-12 and traj[i_half, 3] < 1e-2 and purity_dev < 1e-12
''')

md(r"""
The twisting Hamiltonian $DS_z^2$ periodically converts dipole order into quadrupole order. At $Dt=\pi/2$ the spin points "nowhere" ($\langle\mathbf S\rangle=0$) but is still in a pure state. For many spins, the same
Hamiltonian generates spin squeezing (Kitagawa and Ueda, 1993).

## 6. Comparison of numerical methods: spin-1/2 versus spin-1

| Property | Spin-1/2 | Spin-1 |
|---|---|---|
| Real parameters of a pure state | 2 (Bloch sphere) | 4 ($\mathbb{CP}^2$) |
| Parameters of a mixed state | 3 ($\langle\boldsymbol\sigma\rangle$) | 8 ($\langle\mathbf S\rangle$ + 5 quadrupole) |
| $\lvert\langle\mathbf S\rangle\rvert$ for pure states | always maximal | between 0 and 1 |
| Non-trivial rank-2 terms ($S_z^2$) | no (constant) | yes (zero-field splitting, twisting) |
| $2\pi$ rotation | $-\mathbb 1$ | $+\mathbb 1$ |
| Exponential of $\hat n\cdot\mathbf S$ | $\cos\frac\theta2-i\sin\frac\theta2\,\hat n\cdot\boldsymbol\sigma$ | $\mathbb 1-i\sin\theta\,S_n-(1-\cos\theta)S_n^2$ |
""")

code(r'''
print(f"closed-form rotation error {rot_dev:.1e};  NV axial levels {ax_dev:.1e};  twisting {twist_dev:.1e}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
axs[0].plot(Bs * 1e3, lev_ax, "C0")
for th_deg, c in [(2.0, "C3")]:
    lev_mis = np.array([np.linalg.eigvalsh(H_nv(B, np.radians(th_deg))) for B in Bs])
    axs[0].plot(Bs * 1e3, lev_mis, "--", color=c, lw=1)
axs[0].axvline(B_c * 1e3, color="gray", ls=":")
axs[0].set_xlabel("B (mT)"); axs[0].set_ylabel("E / h (GHz)"); axs[0].set_title(r"NV ground state: axial (solid) and $2^\circ$ misaligned (dashed)")
Bz = np.linspace(B_c - 0.003, B_c + 0.003, 400)
for th_deg, c in [(0.0, "C0"), (0.5, "C1"), (1.0, "C2"), (2.0, "C3")]:
    lv = np.array([np.linalg.eigvalsh(H_nv(B, np.radians(th_deg)))[:2] for B in Bz])
    axs[1].plot((Bz - B_c) * 1e3, lv[:, 0] * 1e3, color=c, lw=1, label=f"{th_deg} deg")
    axs[1].plot((Bz - B_c) * 1e3, lv[:, 1] * 1e3, color=c, lw=1)
axs[1].set_xlabel(r"$B-B_c$ (mT)"); axs[1].set_ylabel("E / h (MHz)"); axs[1].legend(fontsize=8)
axs[1].set_title("Level anticrossing near 102 mT")
axs[2].plot(ts, traj[:, 0], label=r"$\langle S_x\rangle$")
axs[2].plot(ts, traj[:, 3], "k--", label=r"$|\langle\mathbf{S}\rangle|$")
axs[2].plot(ts, traj[:, 4], label=r"$2Q_{yz}=\langle\{S_y,S_z\}\rangle$")
axs[2].set_xlabel("$Dt$"); axs[2].legend(fontsize=8); axs[2].set_title("One-axis twisting: dipole <-> quadrupole")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(theta_deg=0.0, E_MHz=0.0):
    lv = np.array([np.linalg.eigvalsh(H_nv(B, np.radians(theta_deg), E=E_MHz * 1e-3)) for B in Bs])
    fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(Bs * 1e3, lv); ax.set_xlabel("B (mT)"); ax.set_ylabel("E/h (GHz)")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, theta_deg=widgets.FloatSlider(value=0, min=0, max=90, step=1), E_MHz=widgets.FloatSlider(value=0, min=0, max=50, step=1))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore(0.0, 5.0)
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: the magnetic-resonance spectrum of an NV centre

Simulated spectrum (fluorescence against microwave frequency) of $H=D(S_z^2-\tfrac23)+E(S_x^2-S_y^2)+\gamma\mathbf B\cdot\mathbf S$ with $D=2.87$ GHz and $\gamma=28.03$ GHz/T. Parameters: field strength, its angle to the N–V axis, the strain splitting $E$ and the line width.

**Experiments:** (1) At $\theta=0$, read the splitting $2\gamma B$. (2) Rotate the field to $90^\circ$. Why do both lines move up? (3) With $E=5$ MHz, find the smallest field that changes the spectrum visibly. Why does strain make the sensor insensitive to weak fields?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_nv(b_mT=3.0, theta_deg=20.0, strain=2.0, width=4.0):
    d0, gam = 2870.0, 28.03                                                 # MHz, MHz/mT
    sx = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / np.sqrt(2); sz = np.diag([1.0, 0, -1])
    sy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2)
    def levels(b, th):
        return np.linalg.eigh(d0 * (sz @ sz - 2 / 3 * np.eye(3)) + strain * (sx @ sx - sy @ sy) + gam * b * (np.cos(th) * sz + np.sin(th) * sx))
    th = np.deg2rad(theta_deg); w, v = levels(b_mT, th); f = np.linspace(2870 - 420, 2870 + 420, 3000)
    amp = [sum(abs(v[:, 0].conj() @ s @ v[:, k]) ** 2 for s in (sx, sy)) for k in (1, 2)]
    sig = 1 - 0.03 * sum(a * (width / 2) ** 2 / ((f - (w[k] - w[0])) ** 2 + (width / 2) ** 2) for a, k in zip(amp, (1, 2)))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); ax[0].plot(f, sig)
    ax[0].set(xlabel="microwave frequency (MHz)", ylabel="fluorescence (relative)", title="simulated ODMR spectrum")
    bs = np.linspace(0, 12, 80); tr = np.array([(lambda e: (e[1] - e[0], e[2] - e[0]))(levels(b, th)[0]) for b in bs])
    ax[1].plot(bs, tr); ax[1].axvline(b_mT, color="r", lw=0.8); ax[1].set(xlabel="field (mT)", ylabel="transition frequency (MHz)", title=f"angle {theta_deg:g}°")
    plt.tight_layout(); plt.show()
    print(f"dips at {w[1] - w[0]:.2f} and {w[2] - w[0]:.2f} MHz; splitting {w[2] - w[1]:.2f} MHz (2 gamma B cos theta = {2 * gam * b_mT * np.cos(th):.2f})")

try:
    import ipywidgets as widgets
    widgets.interact(lab_nv, b_mT=widgets.FloatSlider(value=3.0, min=0.0, max=12.0, step=0.1, continuous_update=False),
                     theta_deg=widgets.FloatSlider(value=20.0, min=0.0, max=90.0, step=1.0, continuous_update=False),
                     strain=widgets.FloatSlider(value=2.0, min=0.0, max=15.0, step=0.5, continuous_update=False),
                     width=widgets.FloatSlider(value=4.0, min=0.5, max=20.0, step=0.5, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_nv()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Zero-field splitting.** For spin-1 the crystal field acts through $S_z^2$, a quadrupolar term. It singles out the symmetry axis and splits $m=0$ from $m=\pm1$ without any magnetic field. Magnetic resonance of
the NV centre at 2.87 GHz therefore needs no external field. A field then shifts the $m=\pm1$ levels, and the splitting measures $B$ with nanoscale resolution.

**Beyond the dipole picture.** For spin-1/2, every state is a dipole pointing somewhere. A spin-1 can be "aligned without being oriented", a property used in optical pumping (alignment vs orientation), in spin-nematic phases of magnets and in spinor
condensates. Characterizing it requires the full quadrupole tensor.

**Anticrossings.** Exact level crossings are protected by symmetry (here the axial symmetry, which conserves $m$). Misalignment breaks the symmetry, mixes the levels and opens a gap linear in the
coupling. The same principle governs the avoided crossings in TD-06 and in molecular spectra.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: measuring a magnetic field with a diamond defect

**Problem.** A diamond with a single NV centre is placed near a magnetic sample. The measured spectrum shows two dips. What are the strength of the field and its angle to the N–V axis?

**Method.** Let $f_1,f_2$ be the two transition frequencies and $b=\gamma B$. Two invariants of the matrix $H$ (without strain) contain all the information. From $\operatorname{tr}H=0$, $\operatorname{tr}H^2$ and $\det H$ one finds
$$b^2=\frac{f_1^2+f_2^2-f_1f_2-D^2}{3},\qquad \cos^2\theta=\frac13+\frac{\det H+2D^3/27}{D\,b^2},\qquad \det H=e_1e_2e_3,$$
with $e_1=-(f_1+f_2)/3$, $e_{2}=e_1+f_1$ and $e_3=e_1+f_2$. We *simulate* a noisy spectrum (true field 5 mT at $40^\circ$, 6 MHz line width), fit the two dips, invert the formulas and propagate the fit errors by random sampling.
""")

code(r'''
from scipy.optimize import curve_fit

D_sen, gam_sen = 2870.0, 28.03                                              # MHz and MHz/mT
Sx1 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / np.sqrt(2); Sz1 = np.diag([1.0, 0, -1])

def nv_lines(B_mT, th):
    e = np.linalg.eigvalsh(D_sen * (Sz1 @ Sz1 - 2 / 3 * np.eye(3)) + gam_sen * B_mT * (np.cos(th) * Sz1 + np.sin(th) * Sx1))
    return e[1] - e[0], e[2] - e[0]

def invert_nv(f1, f2):
    """Field (mT) and angle (degrees) from the two transition frequencies (MHz)."""
    b2 = (f1**2 + f2**2 - f1 * f2 - D_sen**2) / 3
    e1 = -(f1 + f2) / 3
    c2 = 1 / 3 + (e1 * (e1 + f1) * (e1 + f2) + 2 * D_sen**3 / 27) / (D_sen * b2)
    return np.sqrt(b2) / gam_sen, np.degrees(np.arccos(np.sqrt(np.clip(c2, 0, 1))))

two_dips = lambda f, f1, f2, c1, c2, w: 1 - c1 / (1 + ((f - f1) / (w / 2)) ** 2) - c2 / (1 + ((f - f2) / (w / 2)) ** 2)
B_nv, th_nv = 5.0, 40.0
f_true = nv_lines(B_nv, np.deg2rad(th_nv))
inv_test = invert_nv(*f_true)
rng_nv = np.random.default_rng(37)
f_mw = np.arange(2650, 3110, 1.0)
odmr = two_dips(f_mw, *f_true, 0.02, 0.02, 6.0) + 0.001 * rng_nv.standard_normal(f_mw.size)
fit_nv, cov_nv = curve_fit(two_dips, f_mw, odmr, p0=(f_mw[np.argmin(np.where(f_mw < 2870, odmr, 2))], f_mw[np.argmin(np.where(f_mw > 2870, odmr, 2))], 0.02, 0.02, 5),
                           sigma=np.full(f_mw.size, 0.001), absolute_sigma=True)
draws = rng_nv.multivariate_normal(fit_nv[:2], cov_nv[:2, :2], 4000)
B_mc, th_mc = invert_nv(draws[:, 0], draws[:, 1])
print(f"exact lines {f_true[0]:.2f}, {f_true[1]:.2f} MHz -> inversion gives {inv_test[0]:.6f} mT, {inv_test[1]:.5f} deg")
print(f"fitted lines {fit_nv[0]:.2f} +- {np.sqrt(cov_nv[0, 0]):.2f} and {fit_nv[1]:.2f} +- {np.sqrt(cov_nv[1, 1]):.2f} MHz")
print(f"field {B_mc.mean():.4f} +- {B_mc.std():.4f} mT, angle {th_mc.mean():.2f} +- {th_mc.std():.2f} deg   (true: {B_nv} mT, {th_nv} deg)")
plt.figure(figsize=(8, 3.3)); plt.plot(f_mw, odmr, ".", ms=3, label="simulated data"); plt.plot(f_mw, two_dips(f_mw, *fit_nv), label="fit")
plt.xlabel("microwave frequency (MHz)"); plt.ylabel("fluorescence"); plt.legend(); plt.tight_layout(); plt.show()
''')

md(r"""
**Conclusion.** The two line positions determine both the strength and the direction of the field relative to the N–V axis. With 0.1 % noise per point the fit locates the lines within 0.1 MHz, which gives the field within about 0.02 mT and the angle within about 0.2°, in agreement with the values used in the simulation. The azimuth around the axis remains unknown; real vector magnetometers combine the four
possible N–V orientations in the crystal. Two limits matter in practice. Strain adds a splitting that mimics a weak field. A strong transverse field mixes the spin states and reduces the fluorescence contrast. The simulation includes neither.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is $S_z^2$ trivial for spin-1/2 but not for spin-1?
2. What is the zero-field transition frequency of the NV centre, and how does it split in an axial field of 1 mT?
3. Give a pure spin-1 state with $\langle\mathbf S\rangle=0$ other than $|m=0\rangle$.

### B. Guided mathematical exercises
4. Prove $S_i^3=S_i$ for spin-1 and derive the closed-form rotation.
5. Derive the second-order shifts of the NV levels in a transverse field.
6. Compute $\langle S_x\rangle(t)$ for one-axis twisting of a coherent state with polar angle $\theta$.

### C. Programming exercises
7. Add the rhombic term $E(S_x^2-S_y^2)$ and show that at $B=0$ it splits $m=\pm1$ into $(|{+1}\rangle\pm|{-1}\rangle)/\sqrt2$ separated by $2E$.
8. Simulate a Rabi experiment between $m_s=0$ and $m_s=+1$ with a microwave drive, and show that the $m_s=-1$ level can be neglected when $\gamma B_\text{axial}\gg\Omega$.

### D. Numerical investigation
9. Map the distribution of $|\langle\mathbf S\rangle|$ for Haar-random pure spin-1 states, and compare with spin-1/2 and spin-3/2.
10. For an ensemble of NV centres with random orientations (powder), compute the ODMR spectrum as a function of $B$.

### E. Independent problem
11. **Deuteron quadrupole.** The deuteron ($I=1$) in an electric field gradient has $H=\frac{eQV_{zz}}{4}[3I_z^2-I^2]$. Compute the NQR frequencies and relate them to the spin-1 algebra of this notebook.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.2 for a field in the $xz$ plane at $30^\circ$ and $60^\circ$ to the NV axis. Determine the transition frequencies $m_s=0\to\pm1$ as functions of $B$.

### Level 2 — Independent investigation: NV magnetometry
Compute the sensitivity of the ODMR transition frequencies to field magnitude and direction. Which field orientations make the NV centre most and least sensitive? Include the four NV orientations in a diamond crystal.

### Level 3 — Research question: spin-1 as two symmetrized spins-1/2
*Hypothesis:* "The spin-1 representation is equivalent to the symmetric (triplet) subspace of two spins-1/2. Every spin-1 pure state corresponds to an unordered pair of points on the Bloch
sphere (Majorana representation, 1932), and $\langle\mathbf S\rangle=0$ states correspond to antipodal pairs."

Build the triplet subspace with `np.kron` (SP-02), map spin-1 states to symmetric two-qubit states, compute their Majorana points, and test the hypothesis, including the one-axis-twisting trajectory of §5.4.
""")

md(r"""
## 11. References

### Foundational
1. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 3rd ed., Cambridge University Press (2020), §3.5.
2. E. Majorana, "Atomi orientati in campo magnetico variabile", *Nuovo Cimento* **9**, 43 (1932).
3. M. W. Doherty et al., "The nitrogen-vacancy colour centre in diamond", *Phys. Rep.* **528**, 1 (2013).

### Further reading (optional)
4. M. Kitagawa and M. Ueda, "Squeezed spin states", *Phys. Rev. A* **47**, 5138 (1993).
5. Y. Kawaguchi and M. Ueda, "Spinor Bose–Einstein condensates", *Phys. Rep.* **520**, 253 (2012).
""")

self_test_cell(B, r'''
checks["real problem: NV magnetometer inversion exact, simulated data within 4 sigma"] = abs(inv_test[0] - B_nv) < 1e-6 and abs(inv_test[1] - th_nv) < 1e-4 and abs(B_mc.mean() - B_nv) < 4 * B_mc.std() and abs(th_mc.mean() - th_nv) < 4 * th_mc.std()  # added: real-world
checks["SymPy: commutators"] = comm_ok
checks["SymPy: S^2 = 2"] = S2_s == 2 * smp.eye(3)
checks["SymPy: S_i^3 = S_i and closed-form d^1"] = cube_ok and d1_ok
checks["closed-form rotation = expm"] = rot_dev < 1e-13
checks["R(2 pi) = +1 for integer spin"] = np.allclose(R2pi, I3)
checks["NV axial levels 0, D +- gamma B"] = ax_dev < 1e-12
checks["anticrossing gap linear in misalignment"] = lin[1] < 2e-3
checks["transverse-field second-order shifts"] = pt_dev < 0.01
checks["|m=0>: zero dipole, nonzero quadrupole"] = np.allclose(s0, 0) and np.allclose(np.diag(Q0), [1 / 3, 1 / 3, -2 / 3])
checks["one-axis twisting <S_x> = cos(Dt), <{Sy,Sz}> = sin(Dt)"] = twist_dev < 1e-12 and quad_dev < 1e-12
''')

OUTPUT = B.save("notebooks/04_spin_angular_momentum/SP-03_spin_one_system.ipynb")
