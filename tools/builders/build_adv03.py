"""Builder for ADV-03: Berry Phase."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("ADV-03", "Geometric Phases: Berry Connection, Wilson Loops and the Zak Phase", module=7, week=13)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Spin-1/2 and spin-1 in a slowly rotating magnetic field; Bloch electrons in the SSH chain"),
    ("Analytical methods", "Adiabatic theorem, Berry connection and curvature, gauge transformations, solid-angle formula $\\gamma=-m\\Omega$"),
    ("Numerical methods", "Gauge-invariant discrete Berry phase (Wilson loop), plaquette Berry curvature, adiabatic time evolution with exact SU(2) steps, convergence analysis"),
    ("Prerequisites", "SP-01 (spin-1/2), SP-03 (spin-1), TD-06 (time-dependent two-level systems), ADV-02 (SSH model)"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 10 s"),
], ["Wilson loops", "Gauge fixing vs gauge invariance", "Time propagation", "Convergence analysis"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** the Berry phase of an adiabatically transported eigenstate. Show that the connection $\mathcal A=i\langle u|\nabla u\rangle$ is gauge dependent, but its loop integral is gauge invariant modulo $2\pi$.
2. **Implement** the discrete Berry phase $\gamma=-\arg\prod_j\langle u_j|u_{j+1}\rangle$. Show that it is exactly gauge invariant for arbitrary numerical phases, and converges as $M^{-2}$.
3. **Verify** $\gamma=-m\Omega$ (half the solid angle for spin-1/2), both from eigenvectors and from the actual time evolution of a spin in a rotating field.
4. **Compute** the Zak phase of the SSH chain, relate it to the winding number, and preview the Chern number as the total Berry flux through a closed surface.
""")

md(r"""
## 2. Physical background

When a Hamiltonian is changed slowly around a closed loop in parameter space, an eigenstate returns to itself up to a phase. Besides the expected dynamical phase $-\frac1\hbar\int E\,dt$, it picks up a **geometric** phase
that depends only on the path (Berry, 1984). Earlier glimpses of the same idea appear in Pancharatnam's polarization optics (1956) and in the Aharonov–Bohm effect (1959).

Geometric phases are now central to physics. They govern the anomalous velocity and the quantum Hall effect, polarization and orbital magnetization of crystals (the "modern theory of polarization"), the topology of bands
(ADV-02, ADV-04), molecular conical intersections, and geometric quantum gates. They are measured routinely: in neutron spin rotation, NMR, superconducting qubits and the Zak phase of cold atoms.

**Questions investigated**

1. Why is the Berry phase gauge invariant even though the connection is not?
2. How can one compute it reliably from numerically obtained eigenvectors with arbitrary phases?
3. Does the actual time evolution of a spin show the predicted geometric phase?
""")

md(r"""
## 3. Mathematical formulation

$$
H(\mathbf R)|n(\mathbf R)\rangle=E_n(\mathbf R)|n(\mathbf R)\rangle,\qquad \mathcal A_n=i\langle n|\nabla_{\mathbf R}n\rangle,\qquad \gamma_n[C]=\oint_C\mathcal A_n\cdot d\mathbf R=\iint_S\mathcal F_n\,dS.
$$

Spin in a field: $H=\frac{\omega_0}{2}\,\hat{\mathbf n}(\theta,\phi)\cdot\boldsymbol\sigma$ (spin-1/2), or $\omega_0\,\hat{\mathbf n}\cdot\mathbf S$ (spin-1). Loop: $\phi:0\to2\pi$ at fixed $\theta$, enclosing the solid angle
$\Omega=2\pi(1-\cos\theta)$.

SSH chain: $h(k)=\mathbf d(k)\cdot\boldsymbol\sigma$ (ADV-02), with the loop $k:0\to2\pi$ across the Brillouin zone. The Berry phase of the occupied band is the **Zak phase**.

Units: $\hbar=1$.
""")

code(STANDARD_IMPORTS + r'''
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Adiabatic phase

Insert $|\psi(t)\rangle=c(t)e^{-i\int_0^tE_n\,dt'}|n(\mathbf R(t))\rangle$ into the Schrödinger equation and project on $\langle n|$, neglecting transitions (adiabatic theorem). This gives $\dot c=-\langle n|\dot n\rangle c$, so
$c=e^{i\gamma}$ with $\gamma=i\int\langle n|\nabla n\rangle\cdot d\mathbf R$. Normalization makes $\langle n|\nabla n\rangle$ imaginary, so $\gamma$ is real.

### 4.2 Gauge transformations

Under $|n\rangle\to e^{i\chi(\mathbf R)}|n\rangle$ the connection shifts, $\mathcal A\to\mathcal A-\nabla\chi$. Around a closed loop, single-valuedness of the state requires $\chi$ to change by $2\pi\times$ an integer. Hence $\gamma$ is invariant modulo
$2\pi$. The curvature $\mathcal F=\nabla\times\mathcal A$ is fully gauge invariant.

### 4.3 Spin in a field

For $|{+}\hat{\mathbf n}\rangle=(\cos\frac\theta2,\ e^{i\phi}\sin\frac\theta2)^T$, $\mathcal A_\phi=i\langle+|\partial_\phi+\rangle=-\sin^2\frac\theta2$, so

$$
\gamma_+=\int_0^{2\pi}\mathcal A_\phi\,d\phi=-2\pi\sin^2\tfrac\theta2=-\tfrac12\Omega.
$$

More generally, the state with spin projection $m$ along $\hat{\mathbf n}$ acquires $\gamma_m=-m\Omega$. The field acts as a magnetic monopole of strength $-m$ at the origin of parameter space, and the total flux through
any sphere around it is $-2\pi\cdot2m$, an integer multiple of $2\pi$. This integer is the Chern number (ADV-04).

### 4.4 Zak phase of the SSH chain

For $h(k)=\begin{pmatrix}0&q^*\\q&0\end{pmatrix}$ with $q=v+we^{ik}$, the lower band is $|u_-\rangle=\frac1{\sqrt2}(1,-e^{i\arg q})^T$. Then $\mathcal A=\frac12\partial_k\arg q$ and $\gamma_\text{Zak}=\pi\nu$, with $\nu$ the winding number of ADV-02: $\pi$ for $w>v$, $0$ for $w<v$ (mod $2\pi$).
""")

code(r'''
th, ph, k_ = smp.symbols("theta phi k", real=True)
u_plus = smp.Matrix([smp.cos(th / 2), smp.exp(smp.I * ph) * smp.sin(th / 2)])
A_phi = smp.simplify(smp.I * (u_plus.H * smp.diff(u_plus, ph))[0])
gamma_plus = smp.simplify(smp.integrate(A_phi, (ph, 0, 2 * smp.pi)))
Omega = 2 * smp.pi * (1 - smp.cos(th))
print("A_phi =", A_phi, "   gamma_+ =", gamma_plus, "   gamma_+ + Omega/2 =", smp.simplify(gamma_plus + Omega / 2))
# gauge transformation u -> e^{i phi} u changes A_phi by -1 but gamma by -2 pi
u_g = smp.exp(smp.I * ph) * u_plus
A_g = smp.simplify(smp.I * (u_g.H * smp.diff(u_g, ph))[0])
print("after gauge e^{i phi}: A_phi =", A_g, " -> gamma changes by", smp.simplify(smp.integrate(A_g - A_phi, (ph, 0, 2 * smp.pi))))
# curvature F_theta_phi and total flux (spin-1/2, upper state)
u_th = smp.diff(u_plus, th); u_ph = smp.diff(u_plus, ph)
F = smp.simplify(smp.I * ((u_th.H * u_ph)[0] - (u_ph.H * u_th)[0]))
flux = smp.integrate(smp.integrate(F, (th, 0, smp.pi)), (ph, 0, 2 * smp.pi))
print("Berry curvature F_theta,phi =", F, "   total flux over the sphere =", flux, " -> Chern number", flux / (2 * smp.pi))
sym_ok = smp.simplify(gamma_plus + Omega / 2) == 0 and smp.simplify(flux + 2 * smp.pi) == 0
assert sym_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 The discrete, gauge-invariant Berry phase

**Algorithm.** Discretize the loop into $M$ points, $\mathbf R_0,\dots,\mathbf R_{M-1}$, $\mathbf R_M=\mathbf R_0$. Obtain $|u_j\rangle$ numerically (here with `numpy.linalg.eigh`, whose phases are arbitrary), and compute

$$
\gamma=-\arg\prod_{j=0}^{M-1}\langle u_j|u_{j+1}\rangle,\qquad |u_M\rangle\equiv|u_0\rangle\ \text{(the same vector)}.
$$

Each $|u_j\rangle$ appears once as a ket and once as a bra, so arbitrary phases $e^{i\chi_j}$ cancel exactly. This is the Wilson-loop (Pancharatnam) formula. The naive alternative, finite differences of $\mathcal A$ followed by a sum, fails
unless the phases are smoothed first.
""")

code(r'''
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex)
S1x = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], complex) / np.sqrt(2)
S1y = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2)
S1z = np.diag([1.0, 0.0, -1.0]).astype(complex)
rng = np.random.default_rng(1984)


def nvec(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def state(theta, phi, spin="1/2", m_index=-1, random_gauge=True):
    n = nvec(theta, phi)
    H = n[0] * sx + n[1] * sy + n[2] * sz if spin == "1/2" else n[0] * S1x + n[1] * S1y + n[2] * S1z
    _, U = np.linalg.eigh(H)
    u = U[:, m_index]                       # eigh sorts ascending: last = largest m along n
    return u * np.exp(2j * np.pi * rng.random()) if random_gauge else u


def berry_loop(states):
    prod = np.prod([np.vdot(states[j], states[(j + 1) % len(states)]) for j in range(len(states))])
    return -np.angle(prod)


wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
theta0 = 1.1
Omega0 = 2 * np.pi * (1 - np.cos(theta0))
M = 400
loop_states = [state(theta0, 2 * np.pi * j / M) for j in range(M)]
g_wilson = berry_loop(loop_states)
# naive: A_j ~ i <u_j|(u_{j+1}-u_j)>/dphi summed (fails with random gauge)
g_naive = np.real(np.sum([1j * np.vdot(loop_states[j], loop_states[(j + 1) % M] - loop_states[j]) for j in range(M)]))
print(f"theta = {theta0}: Wilson loop gamma = {g_wilson:.8f},  -Omega/2 (wrapped) = {wrap(-Omega0 / 2):.8f};  naive finite-difference sum = {g_naive:.3f} (meaningless)")
gauge_runs = [berry_loop([state(theta0, 2 * np.pi * j / M) for j in range(M)]) for _ in range(5)]
print(f"5 independent random gauges: spread of gamma = {np.ptp(gauge_runs):.1e}")

Ms = np.array([8, 16, 32, 64, 128, 256])
errs = np.array([abs(wrap(berry_loop([state(theta0, 2 * np.pi * j / m) for j in range(m)]) + Omega0 / 2)) for m in Ms])
order = -np.polyfit(np.log(Ms), np.log(errs), 1)[0]
print(f"convergence: errors {np.array2string(errs, precision=2)} -> order {order:.2f}")
wilson_ok = abs(wrap(g_wilson + Omega0 / 2)) < 1e-4 and np.ptp(gauge_runs) < 1e-12 and abs(order - 2) < 0.1
assert wilson_ok
''')

md(r"""
The Wilson-loop phase is identical, to round-off, for five different random gauges, and converges to $-\Omega/2$ with error $\propto M^{-2}$. Each link phase $\arg\langle u_j|u_{j+1}\rangle$ approximates $\int\mathcal A$ over the link with
a midpoint-like error. The naive sum of finite-difference connections gives nonsense, because every random phase jump contributes a spurious term.

### 5.2 The solid-angle law for spin-1/2 and spin-1

**Algorithm.** For $\theta\in(0,\pi)$ compute the Wilson-loop phase for every eigenstate: $m=\pm\frac12$ for spin-1/2, and $m=1,0,-1$ for spin-1. Compare with $-m\Omega$ modulo $2\pi$.
""")

code(r'''
thetas = np.linspace(0.05, np.pi - 0.05, 30)
M2 = 300
dev_sa = 0.0
gam = {}
for spin, ms in [("1/2", [(-1, 0.5), (0, -0.5)]), ("1", [(-1, 1.0), (1, 0.0), (0, -1.0)])]:
    for idx, m in ms:
        g = np.array([berry_loop([state(t, 2 * np.pi * j / M2, spin, idx) for j in range(M2)]) for t in thetas])
        exact = wrap(-m * 2 * np.pi * (1 - np.cos(thetas)))
        dev_sa = max(dev_sa, np.max(np.abs(wrap(g - exact))))
        gam[(spin, m)] = g
print(f"solid-angle law gamma = -m Omega for spin-1/2 (m = +-1/2) and spin-1 (m = 1, 0, -1), 30 loops each: max deviation {dev_sa:.1e}")
assert dev_sa < 1e-3
''')

md(r"""
### 5.3 Berry phase in real time evolution

**Algorithm.**
1. Rotate the field slowly, $\phi(t)=2\pi t/T$ at fixed $\theta$, with $H(t)=\frac{\omega_0}2\hat{\mathbf n}(t)\cdot\boldsymbol\sigma$ and $\omega_0=1$.
2. Start in $|{+}\hat{\mathbf n}(0)\rangle$ and propagate with exact SU(2) exponentials of the midpoint Hamiltonian, $e^{-i\frac{\omega_0\Delta t}2\hat{\mathbf n}\cdot\boldsymbol\sigma}=\cos\frac{\omega_0\Delta t}2-i\sin\frac{\omega_0\Delta t}2\,\hat{\mathbf n}\cdot\boldsymbol\sigma$ (TD-06), with $\omega_0\Delta t=0.05$.
3. Extract the geometric phase as $\gamma(T)=\arg\langle\psi(0)|\psi(T)\rangle+\frac{\omega_0T}2$, i.e. subtract the dynamical phase.
4. As $T\to\infty$, $\gamma(T)\to-\Omega/2$, with non-adiabatic corrections $\propto1/(\omega_0T)$.
""")

code(r'''
def evolve_loop(theta, T, dt_target=0.05):
    nsteps = int(np.ceil(T / dt_target))
    dt = T / nsteps
    psi0 = np.array([np.cos(theta / 2), np.sin(theta / 2)], complex)
    psi = psi0.copy()
    c, s = np.cos(dt / 2), np.sin(dt / 2)
    for i in range(nsteps):
        n = nvec(theta, 2 * np.pi * (i + 0.5) * dt / T)
        U = c * np.eye(2) - 1j * s * (n[0] * sx + n[1] * sy + n[2] * sz)
        psi = U @ psi
    ov = np.vdot(psi0, psi)
    return wrap(np.angle(ov) + T / 2), abs(ov)


t0 = time.perf_counter()
T_list = np.array([25, 50, 100, 200, 400, 800, 1600])
dyn = np.array([evolve_loop(theta0, T) for T in T_list])
print(f"adiabatic evolutions: {time.perf_counter() - t0:.1f} s")
for T, (g, a) in zip(T_list, dyn):
    print(f"  T = {T:>5}: gamma(T) = {g:+.6f}  (|<psi0|psi_T>| = {a:.6f})  deviation from -Omega/2: {wrap(g + Omega0 / 2):+.2e}")
dev_T = np.abs(wrap(dyn[:, 0] + Omega0 / 2))
slope_T = np.polyfit(np.log(T_list[2:]), np.log(dev_T[2:]), 1)[0]
print(f"non-adiabatic correction scales as T^{slope_T:.2f}")
adiabatic_ok = dev_T[-1] < 5e-3 and abs(slope_T + 1) < 0.15
assert adiabatic_ok
''')

md(r"""
The real-time evolution reproduces the geometric phase. Its deviation from $-\Omega/2$ falls as $1/T$, the leading non-adiabatic correction: the spin lags slightly behind the field and actually traces a slightly
different cone. This is the Aharonov–Anandan phase of the true cyclic state. The overlap $|\langle\psi(0)|\psi(T)\rangle|\to1$ confirms adiabatic following.

### 5.4 Zak phase of the SSH chain, and the Chern number on the sphere

**Algorithm.**
1. For the SSH lower band, apply the Wilson loop over $k_j=2\pi j/M$ with eigenvectors from `eigh`. Because $h(k+2\pi)=h(k)$ in this basis, the loop closes on the same vector.
2. For the spin-1/2 sphere, divide $(\theta,\phi)$ into plaquettes. Each plaquette's Berry flux is $-\arg(U_{12}U_{23}U_{34}U_{41})$, with link variables $U_{ij}=\langle u_i|u_j\rangle$ (Fukui–Hatsugai–Suzuki, ADV-04).
3. The total flux divided by $2\pi$ must be an integer, here $-1$, even on a coarse grid.
""")

code(r'''
def ssh_state(k, v, w):
    hk = np.array([[0, v + w * np.exp(-1j * k)], [v + w * np.exp(1j * k), 0]])
    _, U = np.linalg.eigh(hk)
    return U[:, 0] * np.exp(2j * np.pi * rng.random())


ratios = np.linspace(0.1, 2.0, 20)
ratios = ratios[np.abs(ratios - 1) > 1e-6]      # the gap closes at v = w: Zak phase undefined
zak = np.array([berry_loop([ssh_state(2 * np.pi * j / 200, r, 1.0) for j in range(200)]) for r in ratios])
zak_mod = np.mod(zak + 1e-9, 2 * np.pi)
print("v/w     :", np.round(ratios, 2))
print("Zak / pi:", np.round(zak_mod / np.pi, 6))
zak_ok = np.allclose(zak_mod[ratios < 1] / np.pi, 1, atol=1e-6) and np.allclose(np.minimum(zak_mod[ratios > 1], 2 * np.pi - zak_mod[ratios > 1]), 0, atol=1e-6)


def sphere_flux(n_th, n_ph):
    ths = np.linspace(0, np.pi, n_th + 1)
    phs = np.linspace(0, 2 * np.pi, n_ph + 1)[:-1]
    U = np.array([[state(t, p, "1/2", -1) for p in phs] for t in ths])
    total = 0.0
    for i in range(n_th):
        for j in range(n_ph):
            jp = (j + 1) % n_ph
            loop = np.vdot(U[i, j], U[i + 1, j]) * np.vdot(U[i + 1, j], U[i + 1, jp]) * np.vdot(U[i + 1, jp], U[i, jp]) * np.vdot(U[i, jp], U[i, j])
            total += -np.angle(loop)
    return total / (2 * np.pi)


chern = {g: sphere_flux(*g) for g in [(4, 4), (8, 8), (30, 40)]}
print("total Berry flux / 2 pi over the sphere (spin-1/2, m = +1/2):", {f"{a}x{b}": round(c, 12) for (a, b), c in chern.items()})
chern_ok = all(abs(c + 1) < 1e-10 for c in chern.values())
assert zak_ok and chern_ok
''')

md(r"""
The Zak phase is $\pi$ in the topological phase and $0$ in the trivial phase. It is quantized by chiral (and inversion) symmetry, and equals $\pi\nu$. The total Berry flux through the sphere is exactly $-2\pi$ on every grid,
including $4\times4$. The plaquette phases are individually inaccurate but sum to an exact integer: **a topological invariant is robust to discretization**. ADV-04 exploits this on the Brillouin-zone torus.

## 6. Comparison of numerical methods

| Method | Gauge invariant? | Error | Use |
|---|---|---|---|
| analytic $\mathcal A$ (SymPy) | loop integral only | exact | smooth gauge known |
| naive finite-difference sum of $\mathcal A$ | no | meaningless with numerical phases | avoid |
| Wilson loop $-\arg\prod\langle u_j|u_{j+1}\rangle$ | exactly | $O(M^{-2})$ | standard for numerics |
| plaquette (FHS) curvature | exactly | flux sum exactly integer | Chern numbers |
| real-time evolution | physical | $O(1/T)$ non-adiabatic | experiment-like check |
""")

code(r'''
print(f"Wilson loop error at M=400: {abs(wrap(g_wilson + Omega0 / 2)):.1e} | solid-angle law {dev_sa:.1e} | adiabatic T=1600: {dev_T[-1]:.1e} | Chern numbers {list(chern.values())}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
tf = np.linspace(0, np.pi, 300)
for (spin, m), c in zip([("1/2", 0.5), ("1/2", -0.5), ("1", 1.0), ("1", 0.0), ("1", -1.0)], ["C0", "C1", "C2", "C7", "C3"]):
    ax.plot(thetas, np.mod(gam[(spin, m)] + np.pi, 2 * np.pi) - np.pi, "o", color=c, ms=4, label=f"spin {spin}, m = {m:+g}")
    ax.plot(tf, wrap(-m * 2 * np.pi * (1 - np.cos(tf))), color=c, lw=1)
ax.set_xlabel(r"cone angle $\theta$"); ax.set_ylabel(r"$\gamma$ (mod $2\pi$)"); ax.legend(fontsize=7, ncol=2)
ax.set_title(r"Solid-angle law $\gamma_m=-m\Omega$ (lines: exact)")

ax = axs[0, 1]
ax.loglog(Ms, errs, "o-", label="Wilson loop error")
ax.loglog(Ms, errs[0] * (Ms / Ms[0])**-2.0, "k--", lw=1, label=r"$\propto M^{-2}$")
ax.set_xlabel("number of points M on the loop"); ax.set_ylabel(r"$|\gamma_M+\Omega/2|$"); ax.legend(fontsize=8)
ax.set_title("Convergence of the discrete Berry phase")

ax = axs[1, 0]
ax.loglog(T_list, dev_T, "s-", label=r"$|\gamma(T)+\Omega/2|$ from time evolution")
ax.loglog(T_list, dev_T[-1] * (T_list / T_list[-1])**-1.0, "k--", lw=1, label=r"$\propto 1/T$")
ax.set_xlabel(r"loop period $\omega_0T$"); ax.set_ylabel("deviation from Berry phase"); ax.legend(fontsize=8)
ax.set_title(r"Adiabatic limit of the real-time phase ($\theta$ = 1.1)")

ax = axs[1, 1]
ax.step(ratios, zak_mod / np.pi, "o-", where="mid", color="C3")
ax.axvline(1, color="k", ls=":")
ax.set_xlabel("v / w"); ax.set_ylabel(r"Zak phase / $\pi$ (mod 2)"); ax.set_ylim(-0.2, 1.3)
ax.set_title(r"SSH chain: Zak phase $=\pi\nu$")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(theta=1.0, M=100, T=400.0):
    g = berry_loop([state(theta, 2 * np.pi * j / M) for j in range(M)])
    gt, a = evolve_loop(theta, T)
    print(f"theta = {theta:.2f}: -Omega/2 = {wrap(-np.pi * (1 - np.cos(theta))):+.6f}, Wilson loop (M = {M}) = {g:+.6f}, time evolution (T = {T:.0f}) = {gt:+.6f}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, theta=widgets.FloatSlider(value=1.0, min=0.05, max=3.1, step=0.05), M=widgets.IntSlider(value=100, min=4, max=500),
                     T=widgets.FloatSlider(value=400.0, min=20.0, max=2000.0, step=20.0))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: a spin on a loop: dynamical and geometric phase

A spin-½ follows a field of strength $B$ whose direction goes once around a cone with opening angle $\theta$ in the time $T$; the cone can be deformed to an ellipse-like loop, $\theta(\varphi)=\theta+\epsilon\cos2\varphi$. The Schrödinger equation is solved numerically. Parameters: $\theta$, $\epsilon$, $B$ and $T$.

**Experiments:** (1) Make the loop slow: which part of the total phase grows with $T$, and which part does not? (2) At fixed $T$, lower $B$ until the spin no longer returns to its initial state. Which product controls this? (3) Deform the loop. Is the geometric phase still half of the solid angle?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_spin_loop(theta=1.0, deform=0.0, field=5.0, duration=60.0):
    n = int(max(1500, 12 * field * duration)); phi = 2 * np.pi * (np.arange(n) + 0.5) / n; th = theta + deform * np.cos(2 * phi); dt = duration / n
    def ground(t, p):                                                       # lowest state of (B/2) n.sigma, smooth gauge around the loop
        return np.array([-np.sin(t / 2), np.exp(1j * p) * np.cos(t / 2)])
    c, s = np.cos(field * dt / 2), np.sin(field * dt / 2); a, b = ground(theta + deform, 0.0) + 0j; ov = np.empty(n)
    nz, nm = np.cos(th), np.sin(th) * np.exp(-1j * phi); g = ground(th, phi)
    for j in range(n):
        a, b = (c - 1j * s * nz[j]) * a - 1j * s * nm[j] * b, -1j * s * np.conj(nm[j]) * a + (c + 1j * s * nz[j]) * b
        ov[j] = abs(np.conj(g[0, j]) * a + np.conj(g[1, j]) * b) ** 2
    amp = np.vdot(ground(theta + deform, 0.0), [a, b]); dyn = field * duration / 2
    geo = np.angle(amp * np.exp(-1j * dyn)); omega = np.sum(1 - np.cos(th)) * 2 * np.pi / n
    expect = np.angle(np.exp(1j * omega / 2))                              # sign: ground state is antiparallel to the field
    expect = min((expect, -expect), key=lambda q: abs(np.angle(np.exp(1j * (q - geo)))))
    fig = plt.figure(figsize=(11, 4)); ax = fig.add_subplot(121, projection="3d")
    ax.plot(np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.cos(th), "C3"); ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), title="path of the field direction"); ax.set_box_aspect((1, 1, 1))
    ax2 = fig.add_subplot(122); ax2.plot((np.arange(n) + 1) * dt, ov); ax2.set(xlabel="time", ylabel="population of the instantaneous ground state", ylim=(min(0.9, ov.min()), 1.005)); plt.tight_layout(); plt.show()
    print(f"dynamical phase {dyn:.2f} rad; geometric phase {geo:+.4f}, half solid angle (mod 2 pi) {expect:+.4f}; return probability {abs(amp)**2:.5f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_spin_loop, theta=widgets.FloatSlider(value=1.0, min=0.1, max=2.8, step=0.05, continuous_update=False),
                     deform=widgets.FloatSlider(value=0.0, min=0.0, max=0.3, step=0.02, continuous_update=False),
                     field=widgets.FloatSlider(value=5.0, min=0.5, max=10.0, step=0.25, continuous_update=False),
                     duration=widgets.FloatSlider(value=60.0, min=5.0, max=150.0, step=5.0, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_spin_loop()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Geometry, not dynamics.** The geometric phase depends on the loop's solid angle, not on how fast it is traversed (as long as the traversal is adiabatic) or on the energy. A slowly rotated spin "remembers" the area its field enclosed.
In Berry's words, it is the quantum version of parallel transport: a vector carried around a sphere returns rotated by the enclosed solid angle.

**Gauge invariance is the key to computing it.** Numerical eigensolvers fix phases arbitrarily. Physical quantities must therefore be built from closed products of overlaps: Wilson loops and plaquettes. This principle underlies all numerical
calculations of polarization, Chern numbers and $\mathbb Z_2$ invariants in band-structure codes.

**From phases to topology.** On a closed surface the Berry flux is quantized: here a monopole of charge $-2m$ sits at the degeneracy $\mathbf B=0$. In a crystal, the Brillouin zone is the closed surface, and the integer is the Chern number,
which fixes the Hall conductance (ADV-04). In 1D, the Zak phase determines the bulk polarization and, via the bulk–boundary correspondence, the boundary charge.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: a quantum gate made of geometry

**Problem.** The control field of a qubit drifts slowly by about 1 % during a day. A phase gate based on the *dynamical* phase then makes errors. Can a gate based on the *geometric* phase avoid them, and how fast can such a gate be? Leek et al. (*Science* **318**, 1889, 2007) did this experiment with a superconducting qubit.

**Method.** The effective field has the strength $\Omega/2\pi=50$ MHz and is tilted by $\theta=\arccos\tfrac34=41.4^\circ$. Its direction is moved once around the cone in a time $T$. A spin echo removes the dynamical phase: loop forwards, exchange the two states (ideal $\pi$ pulse), loop backwards. The dynamical phases cancel, and the geometric phases, which depend on the *direction* of the loop, add up. The adiabatic prediction for the relative phase is
$$\Phi=2\,\Omega_s=4\pi(1-\cos\theta)=\pi ,$$
that is, a $Z$ gate.
A uniformly rotating field can be solved exactly in the co-rotating frame, so there is no time-step error.
""")

code(r'''
sig_g = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)

def su2_g(vec):
    """exp(-i vec.sigma/2) for a real 3-vector."""
    ang = np.linalg.norm(vec) + 1e-300
    return np.cos(ang / 2) * np.eye(2) - 1j * np.sin(ang / 2) * np.einsum("i,ijk->jk", vec / ang, sig_g)

def loop_U(Om_r, th, T, sense):
    """Exact propagator for one turn of the field around z (sense = +1/-1) in the time T."""
    w_turn = sense * 2 * np.pi / T
    return su2_g(np.array([0, 0, w_turn * T])) @ su2_g(np.array([Om_r * np.sin(th), 0, Om_r * np.cos(th) - w_turn]) * T)

def gate_phase(Om_r, th, T, echo=True):
    """Relative phase between the two eigenstates and the population error."""
    up = np.array([np.cos(th / 2), np.sin(th / 2)]); dn = np.array([-np.sin(th / 2), np.cos(th / 2)])
    basis_g = np.column_stack([up, dn]).astype(complex)
    U_tot = loop_U(Om_r, th, T, +1)
    if echo:
        swap = basis_g @ np.array([[0, 1], [1, 0]]) @ basis_g.conj().T
        U_tot = swap @ loop_U(Om_r, th, T, -1) @ swap @ U_tot
    M_g = basis_g.conj().T @ U_tot @ basis_g
    return np.angle(M_g[0, 0] * np.conj(M_g[1, 1])), abs(M_g[1, 0]) ** 2

wrap_g = lambda q: np.angle(np.exp(1j * q))
Om_gate, th_gate = 2 * np.pi * 50e6, np.arccos(0.75)
phi_ad = 4 * np.pi * (1 - np.cos(th_gate))
sgn_g = 1 if abs(wrap_g(gate_phase(Om_gate, th_gate, 1e-5)[0] - phi_ad)) <= abs(wrap_g(gate_phase(Om_gate, th_gate, 1e-5)[0] + phi_ad)) else -1
print("loop time (ns)   Omega T/2pi   phase error of the echo gate (rad)   population error")
err_T = {}
for T_ns in (50, 100, 200, 500, 1000, 2000):
    ph_g, leak = gate_phase(Om_gate, th_gate, T_ns * 1e-9); err_T[T_ns] = abs(wrap_g(ph_g - sgn_g * phi_ad))
    print(f"{T_ns:12d}   {Om_gate * T_ns * 1e-9 / 2 / np.pi:11.1f}   {err_T[T_ns]:34.4f}   {leak:16.1e}")
T_gate = 500e-9
drift_echo = abs(wrap_g(gate_phase(1.01 * Om_gate, th_gate, T_gate)[0] - gate_phase(Om_gate, th_gate, T_gate)[0]))
drift_dyn = 0.01 * Om_gate * T_gate
print(f"\n1 % drift of the field strength, T = 500 ns: dynamical phase changes by {drift_dyn:.3f} rad, geometric echo gate by {drift_echo:.1e} rad ({drift_dyn / drift_echo:.0f} times less)")
th_drift = abs(wrap_g(gate_phase(Om_gate, th_gate + np.deg2rad(0.5), T_gate)[0] - gate_phase(Om_gate, th_gate, T_gate)[0]))
print(f"tilt angle wrong by 0.5 degrees: phase changes by {th_drift:.3f} rad (theory 4 pi sin(theta) dtheta = {4 * np.pi * np.sin(th_gate) * np.deg2rad(0.5):.3f})")
''')

md(r"""
**Conclusion.** The echo gate reaches the geometric value $\Phi=\pi$ with an error that falls as $1/T^2$: 0.08 rad for loops of 100 ns and 0.003 rad for 500 ns. A 1 % drift of the field strength changes the dynamical phase by 1.6 rad, which would ruin a dynamical gate of this length, but the geometric gate by less than $10^{-4}$ rad. The immunity has a price and a limit. The gate must be slow compared with $2\pi/\Omega=20$ ns, and the qubit
must stay coherent during both loops. Moreover, only errors of the field *strength* cancel: an error of 0.5° in the tilt angle changes the solid angle and shifts the phase by 0.07 rad. A geometric gate is robust against noise that preserves the enclosed area, not against every kind of noise.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does the dynamical phase not depend on the path's geometry, while the Berry phase does?
2. Why is $\gamma$ only defined modulo $2\pi$, while the flux through a closed surface is meaningful as a real number (an integer times $2\pi$)?
3. What happens to the Berry phase if the loop passes through the degeneracy $\mathbf B=0$?

### B. Guided mathematical exercises
4. Derive $\gamma_m=-m\Omega$ for spin $s$ using the rotation operator $e^{-i\phi S_z}e^{-i\theta S_y}$.
5. Show that $\mathcal F=\frac{\sin\theta}{2}$ for $|{+}\hat{\mathbf n}\rangle$, and interpret it as the field of a monopole.
6. Derive the Zak phase $\pi\nu$ of the SSH lower band analytically.

### C. Programming exercises
7. Compute the Berry phase for a loop that is not a circle of latitude, e.g. a figure-eight on the sphere. Verify that it equals minus half the *signed* enclosed solid angle.
8. Implement the non-Abelian Wilson loop for a doubly degenerate band, and compute its eigenphases for a time-reversal-symmetric four-band model.

### D. Numerical investigation
9. In the real-time evolution, plot $\gamma(T)+\Omega/2$ against $1/T$, and compare with the Aharonov–Anandan phase computed from the exact cyclic state in the rotating frame.
10. Show that the Zak phase depends on the choice of unit-cell origin when the basis includes position phases $e^{ikx_\alpha}$, and relate this to polarization.

### E. Independent problem
11. **Conical intersection.** For $H=\begin{pmatrix}x&y\\y&-x\end{pmatrix}$ (real symmetric), show that the Berry phase around the origin is $\pi$ (sign change of the real eigenvector). Discuss its consequences for molecular vibrational spectra.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1–5.3 for $\theta=2.5$, beyond the equator. What does the result $-\Omega/2$ mod $2\pi$ look like there?

### Level 2 — Independent investigation: Thouless pumping
For the Rice–Mele model ($h=d_x\sigma_x+d_y\sigma_y+\Delta\sigma_z$ with $v,w,\Delta$ varying periodically in time), compute the change of the Zak phase over one pumping cycle. Show that it equals $2\pi C$, with $C$ the Chern number of the $(k,t)$ torus.

### Level 3 — Research question: geometric phase in a qubit experiment
*Hypothesis:* "For a qubit driven by a rotating field of finite amplitude, the measured phase (spin echo removing the dynamical part) equals $-\Omega_\text{eff}/2$. Here $\Omega_\text{eff}$ is the solid angle of the effective field in the rotating
frame, which reproduces the non-adiabatic corrections exactly (Aharonov–Anandan), as observed by Leek et al. (2007)."

Simulate a spin-echo protocol, extract the phase for a range of $T$ and $\theta$, and compare with $-\Omega/2$ and $-\Omega_\text{eff}/2$.
""")

md(r"""
## 11. References

### Foundational
1. M. V. Berry, "Quantal phase factors accompanying adiabatic changes", *Proc. R. Soc. Lond. A* **392**, 45 (1984).
2. S. Pancharatnam, "Generalized theory of interference, and its applications", *Proc. Indian Acad. Sci. A* **44**, 247 (1956).
3. Y. Aharonov and J. Anandan, "Phase change during a cyclic quantum evolution", *Phys. Rev. Lett.* **58**, 1593 (1987).
4. J. Zak, "Berry's phase for energy bands in solids", *Phys. Rev. Lett.* **62**, 2747 (1989).
5. T. Fukui, Y. Hatsugai and H. Suzuki, "Chern numbers in discretized Brillouin zone", *J. Phys. Soc. Jpn.* **74**, 1674 (2005).
6. D. Xiao, M.-C. Chang and Q. Niu, "Berry phase effects on electronic properties", *Rev. Mod. Phys.* **82**, 1959 (2010).

### Further reading (optional)
7. P. J. Leek et al., "Observation of Berry's phase in a solid-state qubit", *Science* **318**, 1889 (2007).
8. D. Vanderbilt, *Berry Phases in Electronic Structure Theory*, Cambridge University Press (2018).
""")

self_test_cell(B, r'''
checks["real problem: geometric gate reaches 4 pi (1 - cos theta) and ignores a drift of the field strength"] = err_T[2000] < 0.05 and err_T[2000] < err_T[200] and drift_echo < drift_dyn / 20  # added: real-world
checks["SymPy: gamma = -Omega/2, gauge shift 2 pi, flux -2 pi"] = sym_ok
checks["Wilson loop: gauge invariant, converges as M^-2"] = wilson_ok
checks["solid-angle law for spin-1/2 and spin-1"] = dev_sa < 1e-3
checks["real-time evolution -> Berry phase, 1/T corrections"] = adiabatic_ok
checks["Zak phase pi (v<w) / 0 (v>w)"] = zak_ok
checks["Berry flux through sphere: Chern number -1 on all grids"] = chern_ok
''')

OUTPUT = B.save("notebooks/07_advanced_quantum_models/ADV-03_berry_phase.ipynb")
