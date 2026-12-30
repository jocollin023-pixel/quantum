"""Builder for SP-01: Spin-1/2 in a Magnetic Field."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("SP-01", "Spin-1/2 in a Magnetic Field: Pauli Algebra, Larmor Precession and Magnetic Resonance", module=4, week=9)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "A spin-1/2 magnetic moment in static and rotating magnetic fields"),
    ("Analytical methods", "Pauli algebra, closed-form SU(2) propagators, Bloch-vector equations, rotating-frame transformation (exact Rabi solution)"),
    ("Numerical methods", "Matrix exponentials (`expm` vs closed form), piecewise propagation of time-dependent Hamiltonians, frequency fits, simulated projective measurements"),
    ("Prerequisites", "TD-01 (unitary time evolution); linear algebra of 2×2 Hermitian matrices"),
    ("Packages", "`numpy`, `scipy` (`linalg.expm`, `constants`), `matplotlib`, `sympy` (`physics.matrices`); optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 10 s"),
], ["Pauli algebra", "Matrix exponentials", "Bloch sphere", "Rotating frame"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Verify** the Pauli algebra $\sigma_i\sigma_j=\delta_{ij}+i\epsilon_{ijk}\sigma_k$ symbolically, and use it to derive $e^{-i\theta\,\hat n\cdot\boldsymbol\sigma/2}=\cos\frac\theta2-i\sin\frac\theta2\,\hat n\cdot\boldsymbol\sigma$.
2. **Compute** spin propagators in closed form and with `scipy.linalg.expm`, and check unitarity.
3. **Describe** spin states as points on the Bloch sphere, and show that a static field causes precession at the Larmor frequency $\omega_L=\gamma B$.
4. **Solve** magnetic resonance in a rotating field exactly in the rotating frame, and verify it with a numerical propagator.
5. **Connect** Bloch vectors to measurement statistics through simulated Stern–Gerlach experiments.
""")

md(r"""
## 2. Physical background

The electron's spin, discovered through the Stern–Gerlach experiment (1922) and the anomalous Zeeman effect, is the simplest quantum degree of freedom: a two-level system with an
associated magnetic moment $\boldsymbol\mu=\gamma\mathbf S$. In a magnetic field, the energy $-\boldsymbol\mu\cdot\mathbf B$ makes the spin **precess**, just as a classical gyroscope does under torque.
Bloch (1946) and Purcell, Torrey and Pound (1946) used this precession to detect nuclear magnetism. Their **magnetic resonance** became NMR spectroscopy, MRI and ESR, and today it is the basic control
operation on qubits.

The mathematics of spin-1/2 is that of the group SU(2). Every pure state is a point on a sphere (Bloch sphere), and every unitary evolution is a rotation of that sphere. This
correspondence makes spin-1/2 the most intuitive quantum system.

**Questions investigated**

1. How can propagators be computed exactly and efficiently?
2. What is the motion of the Bloch vector in static and time-dependent fields?
3. How do measurement statistics reveal the Bloch vector?
""")

md(r"""
## 3. Mathematical formulation

$$
H=-\boldsymbol\mu\cdot\mathbf B=-\gamma\,\mathbf S\cdot\mathbf B=-\frac{\gamma\hbar}{2}\,\mathbf B\cdot\boldsymbol\sigma,\qquad
\boldsymbol\sigma=(\sigma_x,\sigma_y,\sigma_z),\qquad \mathbf r=\langle\boldsymbol\sigma\rangle=\mathrm{Tr}(\rho\boldsymbol\sigma).
$$

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$ | unit | 1 |
| $\gamma$ | gyromagnetic ratio (sign included) | 1 (dimensionless examples); SI values from CODATA |
| $\mathbf B$ | magnetic field | static $B_0\hat z$, or rotating $B_1$ in the $xy$ plane |
| $\omega_0=-\gamma B_0$ | level splitting (with $H=\tfrac{\hbar\omega_0}{2}\sigma_z$) | 1 |
""")

code(STANDARD_IMPORTS + r'''
from scipy.linalg import expm
from sympy.physics.matrices import msigma

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
SIG = np.array([SX, SY, SZ])
I2 = np.eye(2, dtype=complex)
rng = np.random.default_rng(20261225)
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Pauli algebra

$\sigma_i\sigma_j=\delta_{ij}\mathbb 1+i\epsilon_{ijk}\sigma_k$, so $[\sigma_i,\sigma_j]=2i\epsilon_{ijk}\sigma_k$ and $\{\sigma_i,\sigma_j\}=2\delta_{ij}$. For a unit vector $\hat n$, $(\hat n\cdot\boldsymbol\sigma)^2=\mathbb 1$. Splitting the exponential
series into even and odd powers gives

$$
U(\theta,\hat n)=e^{-i\theta\,\hat n\cdot\boldsymbol\sigma/2}=\cos\tfrac\theta2\,\mathbb 1-i\sin\tfrac\theta2\,\hat n\cdot\boldsymbol\sigma,
$$

a rotation by angle $\theta$ about $\hat n$. Note that $U(2\pi)=-\mathbb 1$: spinors change sign under a full rotation, which has been observed in neutron interferometry (Rauch et al., 1975).

### 4.2 Precession

For a static field $\mathbf B=B\hat b$, $H=-\frac{\gamma\hbar B}{2}\hat b\cdot\boldsymbol\sigma$, so $U(t)=e^{+i\gamma Bt\,\hat b\cdot\boldsymbol\sigma/2}$ is a rotation by $-\gamma Bt$ about $\hat b$. The Heisenberg equation gives

$$
\frac{d\mathbf r}{dt}=\gamma\,\mathbf r\times\mathbf B,
$$

which is precession with angular frequency $\omega_L=\gamma B$. The component along $\mathbf B$ and the length $|\mathbf r|$ are conserved.

### 4.3 Magnetic resonance in a rotating field

Take $H(t)=\frac{\hbar\omega_0}{2}\sigma_z+\frac{\hbar\omega_1}{2}(\cos\omega t\,\sigma_x+\sin\omega t\,\sigma_y)$. Substituting $|\psi\rangle=e^{-i\omega t\sigma_z/2}|\phi\rangle$ removes the time dependence **exactly** (no RWA is needed, unlike TD-06):

$$
H_\text{rot}=\frac{\hbar(\omega_0-\omega)}{2}\sigma_z+\frac{\hbar\omega_1}{2}\sigma_x,\qquad U(t)=e^{-i\omega t\sigma_z/2}\,e^{-iH_\text{rot}t/\hbar},
$$

$$
P_{\uparrow\to\downarrow}(t)=\frac{\omega_1^2}{\omega_1^2+\Delta^2}\sin^2\Big(\frac{\sqrt{\omega_1^2+\Delta^2}}{2}t\Big),\qquad\Delta=\omega-\omega_0.
$$
""")

code(r'''
sx, sy, sz = msigma(1), msigma(2), msigma(3)
S = [sx, sy, sz]
eps = lambda i, j, k: smp.LeviCivita(i, j, k)
alg_ok = all(smp.simplify(S[i] * S[j] - (smp.eye(2) * (1 if i == j else 0) + smp.I * sum((eps(i, j, k) * S[k] for k in range(3)), smp.zeros(2)))) == smp.zeros(2)
             for i in range(3) for j in range(3))
th, nx, ny, nz = smp.symbols("theta n_x n_y n_z", real=True)
nsig = nx * sx + ny * sy + nz * sz
unitvec = lambda M: smp.Matrix(M).applyfunc(lambda e: smp.simplify(smp.expand(e).subs(nz**2, 1 - nx**2 - ny**2)))
sq = unitvec(nsig * nsig)
U_closed = smp.cos(th / 2) * smp.eye(2) - smp.I * smp.sin(th / 2) * nsig
U_exp = smp.simplify((-smp.I * th / 2 * sz).exp())                     # explicit check along z
U_z_ok = smp.simplify(U_exp - U_closed.subs({nx: 0, ny: 0, nz: 1})) == smp.zeros(2)
unit_ok = unitvec(U_closed.H * U_closed) == smp.eye(2)
print("Pauli product rule sigma_i sigma_j = delta_ij + i eps_ijk sigma_k:", alg_ok)
print("(n.sigma)^2 =", sq.tolist(), "| exp(-i theta sigma_z/2) = closed form:", U_z_ok, "| closed form unitary:", unit_ok)
print("U(2 pi) =", U_closed.subs(th, 2 * smp.pi).tolist())
assert alg_ok and sq == smp.eye(2) and U_z_ok and unit_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 Closed form versus `expm`

**Algorithm.** For random fields, compare $\cos\frac\theta2-i\sin\frac\theta2\,\hat n\cdot\boldsymbol\sigma$ with `scipy.linalg.expm` (scaling and squaring with Padé approximants). Check unitarity and the timing.
""")

code(r'''
def U_closed_np(theta, n):
    n = np.asarray(n, float) / np.linalg.norm(n)
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * np.tensordot(n, SIG, axes=1)


devs, unit_devs = [], []
for _ in range(200):
    n = rng.normal(size=3)
    theta = rng.uniform(0, 40)
    Uc = U_closed_np(theta, n)
    Ue = expm(-1j * theta / 2 * np.tensordot(n / np.linalg.norm(n), SIG, axes=1))
    devs.append(np.max(np.abs(Uc - Ue)))
    unit_devs.append(np.max(np.abs(Uc.conj().T @ Uc - I2)))
t0 = time.perf_counter(); [U_closed_np(1.3, (1, 2, 3)) for _ in range(2000)]; tc = (time.perf_counter() - t0) / 2000
t0 = time.perf_counter(); [expm(-0.65j * np.tensordot(np.array([1, 2, 3]) / np.sqrt(14), SIG, axes=1)) for _ in range(2000)]; te = (time.perf_counter() - t0) / 2000
print(f"200 random rotations: max |closed - expm| = {max(devs):.1e}, max |U^dag U - 1| = {max(unit_devs):.1e}")
print(f"time per call: closed form {tc * 1e6:.1f} us, expm {te * 1e6:.1f} us")
print("U(2 pi) along random axis:", np.round(U_closed_np(2 * np.pi, rng.normal(size=3)), 12).tolist())
assert max(devs) < 1e-13 and max(unit_devs) < 1e-14
''')

md(r"""
### 5.2 Larmor precession on the Bloch sphere

**Algorithm.** Propagate a spin in a static tilted field with the exact $U(t)$ and record $\mathbf r(t)=\langle\psi|\boldsymbol\sigma|\psi\rangle$. Check that $|\mathbf r|=1$ and that $\mathbf r\cdot\hat b$ is constant. Measure the precession frequency from the
phase of the transverse component, and compare with $\omega_L=\gamma B$ and with the analytic solution of $\dot{\mathbf r}=\gamma\mathbf r\times\mathbf B$ (Rodrigues' rotation formula).
""")

code(r'''
GAMMA = 1.0
Bvec = np.array([0.3, -0.2, 1.0]) * 1.7
Bmag = np.linalg.norm(Bvec)
bhat = Bvec / Bmag
H_static = -GAMMA / 2 * np.tensordot(Bvec, SIG, axes=1)


def bloch(psi):
    return np.real(np.array([np.vdot(psi, s @ psi) for s in SIG]))


psi0 = np.array([np.cos(0.4), np.exp(0.7j) * np.sin(0.4)])
ts = np.linspace(0, 20, 2001)
R = np.array([bloch(U_closed_np(-GAMMA * Bmag * t, bhat) @ psi0) for t in ts])
r0 = R[0]


def rodrigues(r, axis, ang):
    return r * np.cos(ang) + np.cross(axis, r) * np.sin(ang) + axis * np.dot(axis, r) * (1 - np.cos(ang))


R_classical = np.array([rodrigues(r0, bhat, GAMMA * Bmag * t * -1) for t in ts])
len_dev = np.max(np.abs(np.linalg.norm(R, axis=1) - 1))
par_dev = np.ptp(R @ bhat)
cls_dev = np.max(np.abs(R - R_classical))
e1 = np.cross(bhat, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(bhat, e1)
phase = np.unwrap(np.arctan2(R @ e2, R @ e1))
omega_fit = np.polyfit(ts, phase, 1)[0]
print(f"|r| - 1: {len_dev:.1e};  spread of r.b: {par_dev:.1e};  max |r_quantum - r_classical| = {cls_dev:.1e}")
print(f"precession frequency from fit: {omega_fit:.12f};  gamma B = {GAMMA * Bmag:.12f}  (sense: {'clockwise' if omega_fit < 0 else 'counter-clockwise'} about B for gamma > 0)")
assert len_dev < 1e-13 and par_dev < 1e-13 and cls_dev < 1e-12 and abs(abs(omega_fit) - GAMMA * Bmag) < 1e-10
''')

md(r"""
The quantum expectation values follow the classical gyroscope equation **exactly**. For spin-1/2 in a uniform field, Ehrenfest's theorem is closed, because the torque is linear in $\boldsymbol\sigma$. For $\gamma>0$ the
moment precesses clockwise about $\mathbf B$ (a left-handed rotation), $\dot{\mathbf r}=\gamma\mathbf r\times\mathbf B$.

### 5.3 Magnetic resonance: exact rotating-frame solution versus numerical propagation

**Algorithm.** Integrate $i\dot\psi=H(t)\psi$ for the rotating field with the exponential midpoint rule ($U_{k+1}=e^{-iH(t_k+\tau/2)\tau}U_k$, order 2; see TD-06), and compare with the exact
$U(t)=e^{-i\omega t\sigma_z/2}e^{-iH_\text{rot}t}$ for several detunings.
""")

code(r'''
W0, W1 = 1.0, 0.1


def H_rotating(t, w):
    return 0.5 * W0 * SZ + 0.5 * W1 * (np.cos(w * t) * SX + np.sin(w * t) * SY)


def U_exact_rot(t, w):
    Hr = 0.5 * (W0 - w) * SZ + 0.5 * W1 * SX
    return expm(-0.5j * w * t * SZ) @ expm(-1j * Hr * t)


def U_midpoint(t_end, w, n):
    tau = t_end / n
    U = I2.copy()
    for k in range(n):
        U = expm(-1j * H_rotating((k + 0.5) * tau, w) * tau) @ U
    return U


T_end = 2 * np.pi / W1
errs = {}
for n in (1000, 2000, 4000):
    errs[n] = np.max(np.abs(U_midpoint(T_end, W0, n) - U_exact_rot(T_end, W0)))
order_mid = np.log2(errs[2000] / errs[4000])
print("midpoint propagator vs exact rotating-frame solution (one Rabi period, on resonance):",
      ", ".join(f"n={n}: {e:.2e}" for n, e in errs.items()), f"; order {order_mid:.2f}")

up = np.array([1, 0], complex)
rabi_dev = 0.0
for Delta in (0.0, 0.05, 0.1, 0.2):
    w = W0 + Delta
    for t in np.linspace(0, 2 * T_end, 9):
        P = abs((U_exact_rot(t, w) @ up)[1])**2
        Pr = W1**2 / (W1**2 + Delta**2) * np.sin(np.sqrt(W1**2 + Delta**2) * t / 2)**2
        rabi_dev = max(rabi_dev, abs(P - Pr))
print(f"exact rotating-frame solution vs Rabi formula (4 detunings, 9 times): max deviation {rabi_dev:.1e}")
assert errs[4000] < 1e-4 and abs(order_mid - 2) < 0.1 and rabi_dev < 1e-13
''')

md(r"""
For a *rotating* field, the Rabi formula is **exact**, which is why Rabi's molecular-beam experiments and NMR (which uses circularly polarized fields or rotating-frame thinking) interpret so
cleanly. A *linearly* polarized field contains a counter-rotating part, which produces the Bloch–Siegert corrections of TD-06.

### 5.4 Measurement statistics and state tomography

A projective measurement of $\hat n\cdot\boldsymbol\sigma$ gives $\pm1$ with probabilities $P_\pm=\frac12(1\pm\mathbf r\cdot\hat n)$. Measuring many identically prepared spins along $x$, $y$ and $z$ estimates $\mathbf r$, with statistical
error $\sqrt{(1-r_i^2)/N}$ per component.
""")

code(r'''
psi_t = U_closed_np(-GAMMA * Bmag * 3.7, bhat) @ psi0
r_true = bloch(psi_t)
print(f"{'shots':>8} {'r_est':>32} {'|r_est - r_true|':>17} {'max z-score':>12}")
tomo = {}
for N in (100, 10_000, 1_000_000):
    r_est = np.empty(3)
    for i in range(3):
        p_plus = 0.5 * (1 + r_true[i])
        r_est[i] = 2 * rng.binomial(N, p_plus) / N - 1
    sigma_i = np.sqrt((1 - r_true**2) / N)
    zmax = np.max(np.abs(r_est - r_true) / sigma_i)
    tomo[N] = (np.linalg.norm(r_est - r_true), zmax)
    print(f"{N:>8} {np.array2string(r_est, precision=5):>32} {tomo[N][0]:>17.2e} {zmax:>12.2f}")
print("true r:", np.round(r_true, 5))
assert tomo[1_000_000][0] < 5e-3 and all(v[1] < 5 for v in tomo.values())
''')

md(r"""
The estimation error decreases as $1/\sqrt N$ (shot noise), which is the standard quantum limit of a single-qubit measurement.

### 5.5 Physical scales
""")

code(r'''
g_e = constants.physical_constants["electron gyromag. ratio"][0]
g_p = constants.physical_constants["proton gyromag. ratio"][0]
for name, g in [("electron", g_e), ("proton", g_p)]:
    print(f"{name:>8}: |gamma| = {abs(g):.6e} s^-1 T^-1 -> Larmor frequency at 1 T: {abs(g) / (2 * np.pi) / 1e6:12.4f} MHz;  at 3 T (MRI): {3 * abs(g) / (2 * np.pi) / 1e6:12.4f} MHz")
''')

md(r"""
Electron spin resonance operates at GHz frequencies (28 GHz/T) and nuclear magnetic resonance at MHz frequencies (42.58 MHz/T for protons; 127.7 MHz in a 3 T MRI scanner).

## 6. Comparison of numerical methods

| Method | Accuracy | Cost | Applicability |
|---|---|---|---|
| Closed-form SU(2) formula | machine precision | few µs | any 2×2 Hermitian $H$ (constant over a step) |
| `scipy.linalg.expm` | machine precision | tens of µs | any matrix; the general-purpose choice |
| Exponential midpoint | $O(\tau^2)$, exactly unitary | one exponential per step | time-dependent $H(t)$ |
| Rotating-frame solution | exact | trivial | only for rotating fields |
| Bloch equations $\dot{\mathbf r}=\gamma\mathbf r\times\mathbf B$ | exact for spin-1/2 | ODE in 3D | extendable with relaxation (Bloch equations with $T_1$, $T_2$; ADV-07) |
""")

code(r'''
print(f"closed form vs expm: {max(devs):.1e};  midpoint (n = 4000) error {errs[4000]:.1e};  Larmor frequency error {abs(abs(omega_fit) - Bmag):.1e}")
''')

md(r"""
## 7. Visualization

### 7.1 Bloch-sphere trajectories
""")

code(r'''
def sphere(ax):
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="gray", lw=0.3, alpha=0.4)
    ax.set_box_aspect((1, 1, 1)); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")


fig = plt.figure(figsize=(15, 4.8))
ax = fig.add_subplot(1, 3, 1, projection="3d"); sphere(ax)
ax.plot(*R.T, lw=1.5); ax.quiver(0, 0, 0, *bhat, color="r", lw=2); ax.set_title("Larmor precession about B (red)")
ax = fig.add_subplot(1, 3, 2, projection="3d"); sphere(ax)
tt = np.linspace(0, T_end / 2, 600)
lab = np.array([bloch(U_exact_rot(t, W0) @ up) for t in tt])
ax.plot(*lab.T, lw=1); ax.set_title(r"Resonance, lab frame: nutation ($\pi$ pulse)")
ax = fig.add_subplot(1, 3, 3)
tt2 = np.linspace(0, 2 * T_end, 400)
for Delta in (0.0, 0.05, 0.1, 0.2):
    ax.plot(tt2 * W1 / (2 * np.pi), [abs((U_exact_rot(t, W0 + Delta) @ up)[1])**2 for t in tt2], label=rf"$\Delta/\omega_1={Delta / W1:.1f}$")
ax.set_xlabel(r"$t\,\omega_1/2\pi$"); ax.set_ylabel(r"$P_{\uparrow\to\downarrow}$"); ax.legend(fontsize=8)
ax.set_title("Rabi oscillations in a rotating field")
plt.tight_layout()
plt.show()
''')

md(r"""
In the lab frame, the resonant spin spirals from the north to the south pole (*nutation*): fast precession at $\omega_0$ combined with a slow rotation at $\omega_1$. In the rotating frame, the same motion is a
simple rotation about $x$.

### 7.2 Interactive exploration (optional)
""")

code(r'''
def explore(theta=0.6, phi=0.0, Bx=0.3, Bz=1.0):
    p = np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
    Bv = np.array([Bx, 0, Bz]); b = Bv / np.linalg.norm(Bv)
    tr = np.array([bloch(U_closed_np(-np.linalg.norm(Bv) * t, b) @ p) for t in np.linspace(0, 2 * np.pi / np.linalg.norm(Bv), 200)])
    fig = plt.figure(figsize=(4.5, 4.5)); a = fig.add_subplot(projection="3d"); sphere(a)
    a.plot(*tr.T); a.quiver(0, 0, 0, *b, color="r")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, theta=(0, np.pi, 0.05), phi=(0, 2 * np.pi, 0.05), Bx=(-1.0, 1.0, 0.05), Bz=(-1.0, 1.0, 0.05))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.3 Interactive parameter laboratory: pulses, detuning and inhomogeneous samples

A resonant field rotates a spin about the axis $(\Omega,0,\delta)$ of the rotating frame. Parameters: Rabi frequency $\Omega$, detuning $\delta$, pulse duration, and the spread of detunings in the sample (standard deviation of a Gaussian ensemble).

**Experiments:** (1) Find the duration of a $\pi$ pulse for $\Omega=2$ and $\delta=0$. (2) Set $\delta=\Omega$: what is the largest possible flip probability? (3) Turn on the spread. Why do the oscillations of the *average* decay although each spin evolves unitarily? (4) Which $\Omega$ makes the pulse insensitive to a given spread?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_pulse(rabi=2.0, detuning=0.0, duration=1.57, spread=0.0):
    t = np.linspace(0, 20, 600)
    d = detuning + spread * np.linspace(-3.5, 3.5, 141); w = np.exp(-np.linspace(-3.5, 3.5, 141) ** 2 / 2); w /= w.sum()
    if spread == 0:
        d, w = np.array([detuning]), np.array([1.0])
    def flip(delta, time):
        om = np.sqrt(rabi**2 + delta**2) + 1e-300
        return rabi**2 / om**2 * np.sin(om * time / 2) ** 2
    mean = (w[:, None] * flip(d[:, None], t[None, :])).sum(0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(t, flip(detuning, t), color="0.7", lw=1, label="single spin"); ax[0].plot(t, mean, label="ensemble average")
    p_now = (w * flip(d, duration)).sum(); ax[0].plot(duration, p_now, "ro")
    ax[0].set(xlabel="$t$", ylabel="flip probability", ylim=(0, 1.02)); ax[0].legend(fontsize=8)
    dd = np.linspace(-12, 12, 800); ax[1].plot(dd, flip(dd, duration)); ax[1].axvline(detuning, color="r", lw=0.8)
    if spread > 0:
        ax[1].axvspan(detuning - spread, detuning + spread, alpha=0.15)
    ax[1].set(xlabel="detuning", ylabel="flip probability after the pulse", title="excitation profile"); plt.tight_layout(); plt.show()
    print(f"flip angle on resonance {rabi * duration / np.pi:.3f} pi; average flip probability {p_now:.4f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_pulse, rabi=widgets.FloatSlider(value=2.0, min=0.1, max=6.0, step=0.1, continuous_update=False),
                     detuning=widgets.FloatSlider(value=0.0, min=-6.0, max=6.0, step=0.1, continuous_update=False),
                     duration=widgets.FloatSlider(value=1.57, min=0.0, max=15.0, step=0.01, continuous_update=False),
                     spread=widgets.FloatSlider(value=0.0, min=0.0, max=3.0, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_pulse()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Spin as a quantum gyroscope.** For spin-1/2, the Bloch vector obeys the classical precession equation exactly. The quantum nature shows only in measurements: individual outcomes are $\pm1$, with
probabilities set by $\mathbf r$, and the sign change of the spinor under $2\pi$ rotations (an SU(2) versus SO(3) effect) is observable only through interference.

**Resonance.** A weak rotating field $\omega_1\ll\omega_0$ can flip the spin completely, but only within a frequency window $|\Delta|\lesssim\omega_1$. This selectivity underlies chemical-shift resolution in NMR and the frequency
addressing of qubits. A $\pi$ pulse ($\omega_1t=\pi$) is a NOT gate, and a $\pi/2$ pulse creates an equal superposition.

**Beyond the ideal.** Real spins dephase through field inhomogeneities ($T_2^*$), interact with their environment ($T_1$, $T_2$), and feel counter-rotating terms. The spin echo (Level 2) undoes
inhomogeneous dephasing, and open-system dynamics are treated in ADV-07.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: selecting a slice in an MRI scanner

**Problem.** A 3 T MRI scanner must excite the protons in one 5 mm slice of the body and leave the neighbouring tissue untouched. Which carrier frequency, pulse length and peak radio-frequency field $B_1$ are required?

**Method.** A field gradient $G=10$ mT/m makes the Larmor frequency depend on position: $\delta(z)=\gamma Gz$. The slice then corresponds to a frequency band $\Delta f=\gamma G\Delta z/2\pi$. A pulse excites approximately the Fourier transform of its envelope, so a rectangular band needs a sinc-shaped pulse. We use a Hann-windowed sinc of duration $4/\Delta f$, scaled to a flip angle of $90^\circ$ at $z=0$.
The spin response is *not* linear, so we compute it exactly, as a product of SU(2) rotations (§4.1) at every $z$. A rectangular pulse of the same duration serves as a comparison. Relaxation is neglected, since the pulse is much shorter than $T_1$ and $T_2$.
""")

code(r'''
from scipy import constants as SI

gam_p = SI.physical_constants["proton gyromag. ratio"][0]
B0_mri, G_mri, slice_mri = 3.0, 10e-3, 5e-3
band_Hz = gam_p * G_mri * slice_mri / (2 * np.pi)
T_rf = 4 / band_Hz

def slice_profile(envelope, z, T, n=400):
    """Transverse magnetization |M_xy| after a 90-degree pulse (exact SU(2) products, vectorized in z). Returns profile, peak B1."""
    tm = (np.arange(n) + 0.5) * T / n; dt = T / n
    env = envelope(tm - T / 2); omega1 = env * (np.pi / 2) / (env.sum() * dt)          # rad/s, total flip angle pi/2
    delta = gam_p * G_mri * z
    a, b = np.ones(z.size, complex), np.zeros(z.size, complex)
    for w1 in omega1:
        om = np.sqrt(w1**2 + delta**2) + 1e-30
        c, s = np.cos(om * dt / 2), np.sin(om * dt / 2)
        u00, u01 = c - 1j * delta / om * s, -1j * w1 / om * s
        a, b = u00 * a + u01 * b, u01 * a + np.conj(u00) * b
    assert np.allclose(abs(a) ** 2 + abs(b) ** 2, 1)
    return 2 * np.abs(a * b), omega1.max() / gam_p

z_mri = np.linspace(-15e-3, 15e-3, 1201)
mxy_sinc, B1_sinc = slice_profile(lambda t: np.sinc(band_Hz * t) * np.cos(np.pi * t / T_rf) ** 2, z_mri, T_rf)
mxy_rect, B1_rect = slice_profile(lambda t: np.ones_like(t), z_mri, T_rf)
fwhm_mm = {}; outside = {}
for name_rf, prof_rf in (("sinc", mxy_sinc), ("rectangular", mxy_rect)):
    fwhm_mm[name_rf] = np.ptp(z_mri[prof_rf > 0.5]) * 1e3
    outside[name_rf] = prof_rf[np.abs(z_mri) > slice_mri].max()
print(f"carrier frequency {gam_p * B0_mri / 2 / np.pi / 1e6:.2f} MHz; slice bandwidth {band_Hz:.0f} Hz; pulse length {T_rf * 1e3:.2f} ms")
for name_rf, b1 in (("sinc", B1_sinc), ("rectangular", B1_rect)):
    print(f"{name_rf:12s}: peak B1 = {b1 * 1e6:5.2f} uT, slice width (FWHM) {fwhm_mm[name_rf]:.2f} mm, largest signal beyond |z| > 5 mm: {outside[name_rf]:.3f}")
plt.figure(figsize=(8, 3.5)); plt.plot(z_mri * 1e3, mxy_sinc, label="windowed sinc"); plt.plot(z_mri * 1e3, mxy_rect, label="rectangular", lw=1)
plt.axvspan(-2.5, 2.5, alpha=0.12); plt.xlabel("position z (mm)"); plt.ylabel("$|M_{xy}|$"); plt.legend(); plt.tight_layout(); plt.show()
''')

md(r"""
**Conclusion.** The scanner needs a carrier at 127.7 MHz, a pulse of about 1.9 ms and a peak field of about 12 µT. The windowed sinc excites a slice of 5.5 mm with almost no signal outside (2 %); the 10 % excess width is caused by the short, windowed pulse and can be corrected with a slightly stronger gradient. A rectangular pulse of the same length needs only a quarter of the peak field,
but its selected slice is too thin and its sidelobes reach 11 % in the neighbouring tissue. The price of a clean slice is therefore radio-frequency power: the peak power scales as $B_1^2$, here a factor of about 16, and heating of the patient limits it. The Fourier picture is only approximate at $90^\circ$, which is why the exact SU(2) calculation is needed.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Show that $\mathrm{Tr}(\sigma_i\sigma_j)=2\delta_{ij}$, and use it to obtain $\mathbf r$ from $\rho$.
2. What is the Bloch vector of $\frac1{\sqrt2}(|\uparrow\rangle+i|\downarrow\rangle)$? Of the maximally mixed state?
3. Why does the precession not change $|\mathbf r|$?

### B. Guided mathematical exercises
4. Derive $\dot{\mathbf r}=\gamma\mathbf r\times\mathbf B$ from the Heisenberg equation and the commutation relations.
5. Show that $U(\theta,\hat n)\,(\mathbf a\cdot\boldsymbol\sigma)\,U^\dagger=(R_{\hat n}(\theta)\mathbf a)\cdot\boldsymbol\sigma$, the SU(2)→SO(3) homomorphism.
6. Derive the rotating-frame Hamiltonian $H_\text{rot}$.

### C. Programming exercises
7. Implement the fourth-order Magnus integrator (TD-06) for the rotating-field problem and compare its accuracy with the midpoint rule.
8. Simulate a $\pi/2$–$\pi/2$ Ramsey sequence and plot the fringes against detuning.

### D. Numerical investigation
9. Add a Gaussian distribution of $\omega_0$ (inhomogeneous broadening) and compute the ensemble-averaged $|\mathbf r_\perp(t)|$ (free-induction decay).
10. Replace the rotating field by a linearly polarized one, and measure the deviation from the Rabi formula as a function of $\omega_1/\omega_0$.

### E. Independent problem
11. **Neutron spin rotation.** A neutron beam ($\gamma_n=-1.832\times10^8$ s$^{-1}$T$^{-1}$, velocity 2000 m/s) passes a 1 cm long field region. Which field produces a $2\pi$ rotation, and how would
you detect the sign change of the spinor?
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.2–§5.3 for a spin with $\gamma<0$ (electron). Determine the sense of precession and the resonance condition for a field rotating in the opposite direction.

### Level 2 — Independent investigation: spin echo
Model an ensemble of spins with a distribution of Larmor frequencies. Apply a $\pi/2$ pulse, free evolution for time $\tau$, a $\pi$ pulse, and free evolution for $\tau$. Show that the magnetization refocuses at $2\tau$ (Hahn, 1950), and
study how pulse errors and a time-dependent field noise affect the echo amplitude.

### Level 3 — Research question: adiabatic following
*Hypothesis:* "If the field direction rotates slowly from $+z$ to $-z$ with angular velocity $\dot\vartheta\ll\gamma B$, a spin initially aligned with the field stays aligned (adiabatic inversion), with an error
probability that decreases exponentially in $\gamma B/\dot\vartheta$."

Simulate adiabatic rapid passage (field sweep through resonance in the rotating frame), test the hypothesis, compare with the Landau–Zener formula, and identify the Berry phase acquired
for a closed loop of the field direction (Berry, 1984).
""")

md(r"""
## 11. References

### Foundational
1. W. Pauli, "Zur Quantenmechanik des magnetischen Elektrons", *Z. Phys.* **43**, 601 (1927).
2. I. I. Rabi, "Space quantization in a gyrating magnetic field", *Phys. Rev.* **51**, 652 (1937).
3. F. Bloch, "Nuclear induction", *Phys. Rev.* **70**, 460 (1946).
4. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 3rd ed., Cambridge University Press (2020), ch. 1 and §3.2.
5. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), §4.4.

### Further reading (optional)
6. E. L. Hahn, "Spin echoes", *Phys. Rev.* **80**, 580 (1950).
7. H. Rauch et al., "Verification of coherent spinor rotation of fermions", *Phys. Lett. A* **54**, 425 (1975).
8. M. V. Berry, "Quantal phase factors accompanying adiabatic changes", *Proc. R. Soc. Lond. A* **392**, 45 (1984).
9. M. H. Levitt, *Spin Dynamics: Basics of Nuclear Magnetic Resonance*, 2nd ed., Wiley (2008).
""")

self_test_cell(B, r'''
checks["real problem: MRI slice near 5 mm with a clean outside for the sinc pulse"] = abs(fwhm_mm["sinc"] - 5) < 0.6 and outside["sinc"] < 0.03 < outside["rectangular"]  # added: real-world
checks["SymPy: Pauli product rule"] = alg_ok
checks["SymPy: (n.sigma)^2 = 1, closed-form exponential, unitary"] = sq == smp.eye(2) and U_z_ok and unit_ok
checks["closed form = expm (1e-13)"] = max(devs) < 1e-13
checks["unitarity (1e-14)"] = max(unit_devs) < 1e-14
checks["|r| = 1 for pure states"] = len_dev < 1e-13
checks["precession frequency = gamma B (1e-10)"] = abs(abs(omega_fit) - GAMMA * Bmag) < 1e-10
checks["quantum r(t) = classical gyroscope"] = cls_dev < 1e-12
checks["midpoint propagator converges at order 2"] = abs(order_mid - 2) < 0.1
checks["rotating field: exact solution = Rabi formula"] = rabi_dev < 1e-13
checks["tomography consistent with shot noise"] = all(v[1] < 5 for v in tomo.values())
''')

OUTPUT = B.save("notebooks/04_spin_angular_momentum/SP-01_spin_half_magnetic_field.ipynb")
