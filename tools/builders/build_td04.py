"""Builder for TD-04: Double-Barrier Tunneling."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("TD-04", "Double-Barrier Tunneling and Resonances", module=2, week=6)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Resonant transmission through two rectangular barriers; quasi-bound states and their lifetimes"),
    ("Analytical methods", "Transfer matrices for piecewise-constant potentials (from continuity of ψ and ψ′); resonance condition; complex (Siegert) poles; semiclassical attempt-frequency estimate of the width"),
    ("Numerical methods", "Layered transfer matrix · complex pole search · Crank–Nicolson propagation with a complex absorbing potential · decay of the probability in the well"),
    ("Prerequisites", "TD-03 (packets vs. stationary scattering, Crank–Nicolson), QM-02 (finite well)"),
    ("Packages", "`numpy`, `scipy` (incl. `solve_banded`, sparse `eigsh`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 300 MB RAM, about 30 s"),
], ["Transfer matrix", "Complex poles", "Crank–Nicolson with absorbing boundaries", "Three-way width verification"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** and implement the transfer-matrix method for any piecewise-constant potential, and verify flux conservation $|r|^2+|t|^2=1$.
2. **Explain** resonant tunnelling: two barriers that are individually opaque transmit perfectly at the energies of quasi-bound states of the well between them.
3. **Characterize** a resonance by its position $E_r$ and width $\Gamma$, obtained from the transmission peak, from the complex pole $E_r-i\Gamma/2$, and from the decay of a trapped state.
4. **Implement** Crank–Nicolson propagation with a complex absorbing potential, and show that the decay rate of the trapped probability equals $\Gamma/\hbar$.
5. **Estimate** resonance widths semiclassically (attempt frequency × barrier transmission) and judge the accuracy of the estimate.
""")

md(r"""
## 2. Physical background

A double barrier is a quantum Fabry–Pérot interferometer. Waves bouncing between the barriers interfere constructively at
particular energies. There the transmission rises to 1 even though each barrier alone transmits only a few percent. Between
the resonances the structure is nearly opaque.

The **resonant-tunnelling diode** (Tsu and Esaki, 1973; Chang, Esaki and Tsu, 1974) uses exactly this effect in
semiconductor heterostructures, such as GaAs wells between AlGaAs barriers. Its current–voltage curve has a peak and a region of
negative differential resistance, which is useful for very-high-frequency oscillators. The same physics governs
alpha decay (a particle trapped behind a Coulomb barrier), molecular predissociation and quasi-bound states in optical cavities.

A resonance has two faces. In the **energy domain** it is a peak of width $\Gamma$ in $T(E)$. In the **time domain** it is a
state that leaks out of the well with lifetime $\tau=\hbar/\Gamma$. Showing that these agree is the central verification of this notebook.

**Questions investigated**

1. Where are the resonances, and how sharp are they?
2. How long does a particle stay trapped between the barriers?
3. What happens to a wave packet that hits the structure on resonance?
""")

md(r"""
## 3. Mathematical formulation

$$
V(x)=\begin{cases}V_0, & \tfrac w2<|x|<\tfrac w2+b\\ 0, &\text{otherwise}\end{cases}
\qquad\text{(barriers of height } V_0\text{ and width } b\text{, well of width } w).
$$

In a region of constant potential $V_j$, $\psi = A_je^{ik_jx}+B_je^{-ik_jx}$ with $\hbar k_j = \sqrt{2m(E-V_j)}$, which is imaginary in classically forbidden regions.

| Symbol | Meaning | Value in code |
|---|---|---|
| $\hbar$, $m$ | units | 1 |
| $V_0$ | barrier height | 5 |
| $b$ | barrier width | 0.5 |
| $w$ | well width | 2 |
| $E_r$, $\Gamma$ | resonance energy and width | computed |
""")

code(STANDARD_IMPORTS + r'''
from scipy.linalg import solve_banded
from scipy.optimize import brentq, minimize_scalar

HBAR = MASS = 1.0
V0, B_W, W_W = 5.0, 0.5, 2.0
EDGES = np.array([-W_W / 2 - B_W, -W_W / 2, W_W / 2, W_W / 2 + B_W])
POTS = np.array([0.0, V0, 0.0, V0, 0.0])
print(f"numpy {np.__version__} | scipy {scipy.__version__}")
print(f"infinite-well estimate of the lowest quasi-bound level: pi^2 hbar^2 / (2 m w^2) = {np.pi**2 / (2 * W_W**2):.3f}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Transfer matrices

At an interface $x_j$ between regions $j$ and $j+1$, continuity of $\psi$ and $\psi'$ reads $\mathsf W_{j+1}(x_j)\binom{A_{j+1}}{B_{j+1}} = \mathsf W_j(x_j)\binom{A_j}{B_j}$ with

$$
\mathsf W_j(x) = \begin{pmatrix}e^{ik_jx} & e^{-ik_jx}\\ ik_je^{ik_jx} & -ik_je^{-ik_jx}\end{pmatrix}.
$$

So $\binom{A_{j+1}}{B_{j+1}} = \mathsf W_{j+1}^{-1}(x_j)\mathsf W_j(x_j)\binom{A_j}{B_j}$, and the product over all interfaces gives the total transfer matrix $\mathsf M$:
$\binom{A_N}{B_N} = \mathsf M\binom{A_0}{B_0}$. For a wave incident from the left, $A_0=1$, $B_0 = r$, $A_N=t$, $B_N=0$, hence

$$
r = -\frac{M_{21}}{M_{22}},\qquad t = \frac{\det\mathsf M}{M_{22}},\qquad T=|t|^2\ \text{(equal leads)}.
$$

Flux conservation gives $|r|^2+|t|^2=1$, which is a strong check of the implementation.

### 4.2 Resonances as poles

$T$ is large where $|M_{22}|$ is small. Continuing $E$ into the complex plane, $M_{22}(E)=0$ at complex energies $E_\text{p} = E_r - i\Gamma/2$. There a solution with
**purely outgoing** waves exists (a Siegert or Gamow state). Near a pole, $t(E)\propto1/(E-E_\text{p})$, so

$$
T(E)\approx\frac{\Gamma^2/4}{(E-E_r)^2+\Gamma^2/4}\qquad\text{(Breit–Wigner)},
$$

and a state prepared in the well decays as $|e^{-iE_\text{p}t/\hbar}|^2 = e^{-\Gamma t/\hbar}$. For a symmetric structure the peak value is exactly 1.

### 4.3 Semiclassical width

A particle with velocity $v$ in the well hits each barrier $v/2w_\text{eff}$ times per unit time and escapes with probability $T_1$ (single-barrier transmission). Both
barriers together give

$$
\frac{\Gamma}{\hbar}\approx\frac{v}{w_\text{eff}}\,T_1(E_r),\qquad w_\text{eff} = w + \frac{2}{\kappa},
$$

where $w_\text{eff}$ includes the penetration depth $1/\kappa$ into each barrier. This is the same "attempt frequency" picture as Gamow's theory of alpha decay.
""")

code(r'''
def transfer_matrix(E, edges=EDGES, pots=POTS):
    E = complex(E)
    k = np.sqrt(2 * MASS * (E - pots) + 0j) / HBAR
    Mt = np.eye(2, dtype=complex)
    for j, xj in enumerate(edges):
        W1 = np.array([[np.exp(1j * k[j] * xj), np.exp(-1j * k[j] * xj)],
                       [1j * k[j] * np.exp(1j * k[j] * xj), -1j * k[j] * np.exp(-1j * k[j] * xj)]])
        W2 = np.array([[np.exp(1j * k[j + 1] * xj), np.exp(-1j * k[j + 1] * xj)],
                       [1j * k[j + 1] * np.exp(1j * k[j + 1] * xj), -1j * k[j + 1] * np.exp(-1j * k[j + 1] * xj)]])
        Mt = np.linalg.solve(W2, W1) @ Mt
    return Mt


def rt(E, edges=EDGES, pots=POTS):
    Mt = transfer_matrix(E, edges, pots)
    r = -Mt[1, 0] / Mt[1, 1]
    t = np.linalg.det(Mt) / Mt[1, 1]
    return r, t


def T_of(E, edges=EDGES, pots=POTS):
    return abs(rt(E, edges, pots)[1])**2


# checks: flux conservation, and the single-barrier limit against the closed formula of TD-03
E_chk = np.array([0.3, 0.68, 1.5, 2.7, 4.0, 6.0])
flux_dev = max(abs(abs(rt(E)[0])**2 + abs(rt(E)[1])**2 - 1) for E in E_chk)
single_edges, single_pots = np.array([-B_W / 2, B_W / 2]), np.array([0.0, V0, 0.0])


def T1_formula(E):
    if E < V0:
        ka = np.sqrt(2 * MASS * (V0 - E)) * B_W / HBAR
        return 1 / (1 + V0**2 * np.sinh(ka)**2 / (4 * E * (V0 - E)))
    qa = np.sqrt(2 * MASS * (E - V0)) * B_W / HBAR
    return 1 / (1 + V0**2 * np.sin(qa)**2 / (4 * E * (E - V0)))


single_dev = max(abs(T_of(E, single_edges, single_pots) - T1_formula(E)) for E in E_chk)
print(f"double barrier: max |R + T - 1| = {flux_dev:.1e};  single barrier vs closed formula: {single_dev:.1e}")
assert flux_dev < 1e-12 and single_dev < 1e-12
''')

md(r"""
## 5. Numerical methods

### 5.1 Transmission spectrum and resonance widths from $T(E)$

**Algorithm.** Scan $T(E)$ on a fine grid, locate the maxima, refine each peak with a bounded scalar optimizer, and find the half-maximum points with Brent's method.
The full width at half maximum (FWHM) estimates $\Gamma$. It equals $\Gamma$ exactly only for an ideal Breit–Wigner peak.
""")

code(r'''
E_scan = np.linspace(0.02, 4.9, 20000)
T_scan = np.array([T_of(E) for E in E_scan])
peaks = [i for i in range(1, len(T_scan) - 1) if T_scan[i] > T_scan[i - 1] and T_scan[i] > T_scan[i + 1] and T_scan[i] > 0.5]
res = []
for i in peaks:
    Er = minimize_scalar(lambda e: -T_of(e), bracket=(E_scan[i - 1], E_scan[i], E_scan[i + 1]), tol=1e-12).x
    lo = brentq(lambda e: T_of(e) - 0.5, max(0.01, Er - 0.6), Er)
    hi = brentq(lambda e: T_of(e) - 0.5, Er, Er + 0.6)
    res.append({"E_peak": Er, "T_peak": T_of(Er), "fwhm": hi - lo})
for n, r_ in enumerate(res):
    print(f"resonance {n + 1}: E_peak = {r_['E_peak']:.8f}, T_peak = {r_['T_peak']:.12f}, FWHM = {r_['fwhm']:.6f}")
assert len(res) == 2 and all(abs(r_["T_peak"] - 1) < 1e-8 for r_ in res)
''')

md(r"""
Both peaks reach $T=1$ to about $10^{-12}$, as expected for a symmetric structure, although a single barrier transmits only about 10 % at $E_1$.

### 5.2 Complex poles

**Algorithm.** Solve $M_{22}(E)=0$ for complex $E$ with the secant method, starting from $E_\text{peak}-i\,\text{FWHM}/2$. The complex square root $k=\sqrt{2m(E-V)}/\hbar$ with the principal
branch gives $\operatorname{Im}k<0$ in the leads: the Gamow state grows exponentially at large $|x|$. This is the well-known signature of a decaying state and not an error.
""")

code(r'''
def find_pole(z0, tol=1e-14, maxit=80):
    f = lambda z: transfer_matrix(z)[1, 1]
    z1 = z0 * (1 + 1e-3)
    for _ in range(maxit):
        f0, f1 = f(z0), f(z1)
        z0, z1 = z1, z1 - f1 * (z1 - z0) / (f1 - f0)
        if abs(z1 - z0) < tol:
            break
    return z1


for r_ in res:
    zp = find_pole(complex(r_["E_peak"], -r_["fwhm"] / 2))
    r_["E_r"], r_["Gamma"] = zp.real, -2 * zp.imag
    r_["pole_res"] = abs(transfer_matrix(zp)[1, 1]) / abs(transfer_matrix(r_["E_peak"])[1, 1])
    print(f"pole: E_r = {r_['E_r']:.8f}, Gamma = {r_['Gamma']:.8f}   (FWHM / Gamma = {r_['fwhm'] / r_['Gamma']:.4f}, "
          f"|M22(pole)|/|M22(peak)| = {r_['pole_res']:.1e})")
fwhm_ratio = res[0]["fwhm"] / res[0]["Gamma"]
assert abs(fwhm_ratio - 1) < 0.01 and res[0]["pole_res"] < 1e-10
''')

md(r"""
For the narrow first resonance, FWHM and pole width agree to 0.5 %. For the broad second resonance ($\Gamma/E_r\approx15\,\%$) the peak is visibly non-Lorentzian
because the background varies across it, and the two differ by about 5 %. **The pole is the fundamental quantity.** The FWHM is a good estimate only for narrow resonances.

**Semiclassical estimate.**
""")

code(r'''
for r_ in res:
    Er = r_["E_r"]
    v = np.sqrt(2 * Er / MASS)
    kap = np.sqrt(2 * MASS * (V0 - Er)) / HBAR
    w_eff = W_W + 2 / kap
    r_["Gamma_sc"] = HBAR * v / w_eff * T1_formula(Er)
    print(f"E_r = {Er:.4f}: T_1 = {T1_formula(Er):.4f}, w_eff = {w_eff:.3f}, Gamma_semiclassical = {r_['Gamma_sc']:.5f}, "
          f"exact {r_['Gamma']:.5f}, ratio {r_['Gamma_sc'] / r_['Gamma']:.3f}")
sc_ratio = res[0]["Gamma_sc"] / res[0]["Gamma"]
assert abs(sc_ratio - 1) < 0.1
''')

md(r"""
The attempt-frequency picture captures the narrow resonance to within about 5 %, which is remarkable for such a simple argument. It is much worse for the broad
resonance, where $T_1$ is not small and the picture of many bounces breaks down.

### 5.3 Time domain: decay of a trapped state with Crank–Nicolson

**Setup.** As initial state we take the ground state of the isolated well (barriers extended to infinity). It is concentrated on the first quasi-bound level. We propagate it
in the double-barrier potential with Crank–Nicolson (TD-03) and monitor the probability $P_\text{in}(t)$ inside $|x|<w/2+b$.

**Absorbing boundaries.** Outgoing waves must leave the box without reflection. We add a **complex absorbing potential** (CAP) $-iW(x)$ with $W = W_0\big(\frac{|x|-x_c}{L/2-x_c}\big)^2$ for $|x|>x_c$.
CN remains stable (the propagator is then contractive instead of unitary). The result must not depend on the CAP parameters, which we check with two choices.

**Grid.** $h=0.02$, with cell-averaged barriers (QM-02), and $\Delta t = 0.02$.
""")

code(r'''
L_CAP, H_CAP = 120.0, 0.02
N_CAP = int(round(L_CAP / H_CAP)) - 1
x_c = -L_CAP / 2 + H_CAP * np.arange(1, N_CAP + 1)


def cell_avg(xg, h, lo_edge, hi_edge, value):
    lo, hi = xg - h / 2, xg + h / 2
    return value * np.clip(np.minimum(hi, hi_edge) - np.maximum(lo, lo_edge), 0, None) / h


V_db = cell_avg(x_c, H_CAP, -W_W / 2 - B_W, -W_W / 2, V0) + cell_avg(x_c, H_CAP, W_W / 2, W_W / 2 + B_W, V0)
V_iso = V0 - cell_avg(x_c, H_CAP, -W_W / 2, W_W / 2, V0)
tk = HBAR**2 / (2 * MASS * H_CAP**2)
H_iso = sp.diags([-tk * np.ones(N_CAP - 1), 2 * tk + V_iso, -tk * np.ones(N_CAP - 1)], [-1, 0, 1], format="csc")
E_iso, v_iso = spla.eigsh(H_iso, k=1, sigma=0.0, which="LM")
psi_trap = v_iso[:, 0].astype(complex) / np.sqrt(np.sum(np.abs(v_iso[:, 0])**2) * H_CAP)
print(f"isolated-well ground state: E = {E_iso[0]:.5f} (first resonance E_r = {res[0]['E_r']:.5f})")


def cn_decay(psi, Vg, xg, h, dt, t_end, W0, xcap, inside, every=50):
    N = len(xg)
    W = np.where(np.abs(xg) > xcap, W0 * ((np.abs(xg) - xcap) / (xg[-1] - xcap))**2, 0.0)
    Vc = Vg - 1j * W
    t_ = HBAR**2 / (2 * MASS * h**2)
    a = 0.5j * dt / HBAR
    ab = np.zeros((3, N), complex)
    ab[0, 1:] = -a * t_
    ab[1] = 1 + a * (2 * t_ + Vc)
    ab[2, :-1] = -a * t_
    dr = 1 - a * (2 * t_ + Vc)
    ts, Ps, total = [], [], []
    for i in range(1, int(round(t_end / dt)) + 1):
        r = dr * psi
        r[1:] += a * t_ * psi[:-1]
        r[:-1] += a * t_ * psi[1:]
        psi = solve_banded((1, 1), ab, r)
        if i % every == 0:
            ts.append(i * dt)
            Ps.append(np.sum(np.abs(psi[inside])**2) * h)
            total.append(np.sum(np.abs(psi)**2) * h)
    return np.array(ts), np.array(Ps), np.array(total)


inside = np.abs(x_c) < W_W / 2 + B_W
decay = {}
for W0, xcap in [(1.0, 40.0), (2.0, 35.0)]:
    ts, Ps, tot = cn_decay(psi_trap.copy(), V_db, x_c, H_CAP, 0.02, 150.0, W0, xcap, inside)
    fit = (ts > 20) & (ts < 120)
    G = -np.polyfit(ts[fit], np.log(Ps[fit]), 1)[0] * HBAR
    decay[(W0, xcap)] = (ts, Ps, tot, G)
    print(f"CAP W0 = {W0}, x_c = {xcap}: decay rate Gamma = {G:.6f}   (pole: {res[0]['Gamma']:.6f}, ratio {G / res[0]['Gamma']:.5f})")
G_vals = [v[3] for v in decay.values()]
cap_spread = abs(G_vals[0] - G_vals[1]) / res[0]["Gamma"]
decay_ratio = G_vals[0] / res[0]["Gamma"]
P_initial = decay[(1.0, 40.0)][1][0]
assert abs(decay_ratio - 1) < 0.01 and cap_spread < 0.01
''')

md(r"""
The decay rate of the trapped probability agrees with the pole width to about 0.1 %, and it changes by only $\sim10^{-3}$ between the two absorbing potentials. The
small remaining difference comes from the $O(h^2)$ FD discretization of the well.

### 5.4 A packet hitting the structure on resonance

A Gaussian packet with mean energy $E_r$ and momentum spread comparable to the resonance width ($\sigma_k\approx\Gamma/\hbar v$) is partially transmitted. The transmitted part
leaves with a delay of order $\hbar/\Gamma$ and a long exponential tail. As in TD-03, CN transmission does not depend on $\Delta t$ and must equal the momentum-averaged $T(E)$.
""")

code(r'''
L_P, H_P = 700.0, 0.05
N_P = int(round(L_P / H_P)) - 1
x_p = -L_P / 2 + H_P * np.arange(1, N_P + 1)
k_r = np.sqrt(2 * MASS * res[0]["E_r"]) / HBAR
sig_k = res[0]["Gamma"] / (HBAR * HBAR * k_r / MASS)
sig_x = 1 / (2 * sig_k)
psi_in = (2 * np.pi * sig_x**2)**-0.25 * np.exp(-(x_p + 120)**2 / (4 * sig_x**2) + 1j * k_r * x_p)
V_p = cell_avg(x_p, H_P, -W_W / 2 - B_W, -W_W / 2, V0) + cell_avg(x_p, H_P, W_W / 2, W_W / 2 + B_W, V0)
inside_p = np.abs(x_p) < W_W / 2 + B_W
t0 = time.perf_counter()
ts_p, Pw_p, _ = cn_decay(psi_in.copy(), V_p, x_p, H_P, 0.1, 330.0, 0.0, L_P, inside_p, every=10)
# rerun storing the final state (cheap enough) for the transmitted probability
N = len(x_p); t_ = HBAR**2 / (2 * MASS * H_P**2); a = 0.05j / HBAR
ab = np.zeros((3, N), complex); ab[0, 1:] = -a * t_; ab[1] = 1 + a * (2 * t_ + V_p); ab[2, :-1] = -a * t_
dr = 1 - a * (2 * t_ + V_p); psi = psi_in.copy(); snaps = {}
for i in range(1, 3301):
    r = dr * psi; r[1:] += a * t_ * psi[:-1]; r[:-1] += a * t_ * psi[1:]
    psi = solve_banded((1, 1), ab, r)
    if i % 300 == 0:
        snaps[i * 0.1] = np.abs(psi)**2
T_packet = np.sum(np.abs(psi[x_p > W_W / 2 + B_W])**2) * H_P
kk = 2 * np.pi * np.fft.fftfreq(N_P, H_P)
wk = np.abs(np.fft.fft(psi_in))**2
wk /= wk.sum()
T_avg = np.sum(wk[kk > 0] * np.array([T_of(HBAR**2 * q**2 / (2 * MASS)) for q in kk[kk > 0]]))
print(f"packet: sigma_x = {sig_x:.1f}, sigma_k = {sig_k:.4f};  run time {time.perf_counter() - t0:.1f} s")
print(f"T_packet = {T_packet:.5f},  momentum-averaged T(E) = {T_avg:.5f},  difference {T_packet - T_avg:.1e}")
late = (ts_p > 150) & (ts_p < 260) & (Pw_p > 0)
G_packet = -np.polyfit(ts_p[late], np.log(Pw_p[late]), 1)[0] * HBAR
print(f"decay rate of the well population after the packet has passed: {G_packet:.5f} (pole {res[0]['Gamma']:.5f})")
assert abs(T_packet - T_avg) < 1e-2 and abs(G_packet / res[0]["Gamma"] - 1) < 0.05
''')

md(r"""
The packet transmission agrees with the momentum-averaged stationary $T(E)$ to within the $O(h^2)$ discretization error. After the incident packet has passed, the
probability in the well decays with the resonance width, the same $\Gamma$ again, now observed in a scattering experiment.

## 6. Comparison of numerical methods

| Quantity | Transfer matrix (stationary) | Complex pole | Time domain (CN + CAP) |
|---|---|---|---|
| What it gives | $T(E)$, $R(E)$, peak positions, FWHM | $E_r$, $\Gamma$ exactly | decay law, delays, transients |
| Cost | $O(\text{layers})$ per energy, $\mu$s | a few transfer matrices | $10^3$–$10^4$ tridiagonal solves |
| Accuracy here | machine precision | machine precision | $O(h^2)$, CAP reflections $\lesssim10^{-3}$ |
| Limitations | piecewise-constant $V$ (or many thin slices) | requires analytic continuation | absorbing layer must be tuned; finite time window |

**Lessons.** For piecewise-constant structures, transfer matrices are unbeatable for stationary properties. The pole gives the intrinsic width. The
time-domain simulation is the only one that shows what a particle actually does, including non-exponential transients, and it is an independent check of all
stationary results.
""")

code(r'''
rows = [("FWHM of T(E) (transfer matrix)", res[0]["fwhm"]), ("complex pole", res[0]["Gamma"]),
        ("decay of trapped state (CN + CAP)", G_vals[0]), ("decay after packet passage (CN)", G_packet),
        ("semiclassical attempt frequency", res[0]["Gamma_sc"])]
print(f"{'estimate of Gamma_1':<36} {'value':>10} {'/ pole':>8}")
for name, val in rows:
    print(f"{name:<36} {val:>10.6f} {val / res[0]['Gamma']:>8.4f}")
''')

md(r"""
## 7. Visualization

### 7.1 Transmission spectrum
""")

code(r'''
E_fine = np.linspace(0.02, 4.9, 3000)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
axs[0].semilogy(E_fine, [T_of(E) for E in E_fine], lw=2, label="double barrier")
axs[0].semilogy(E_fine, [T_of(E, single_edges, single_pots) for E in E_fine], "--", lw=1.5, label="single barrier")
for r_ in res:
    axs[0].axvline(r_["E_r"], color="gray", ls=":", lw=1)
axs[0].set_xlabel("$E$"); axs[0].set_ylabel("$T(E)$"); axs[0].set_ylim(1e-4, 2)
axs[0].legend(fontsize=8); axs[0].set_title("Resonant tunnelling: T = 1 at quasi-bound energies")
r1 = res[0]
Ez = np.linspace(r1["E_r"] - 4 * r1["Gamma"], r1["E_r"] + 4 * r1["Gamma"], 400)
axs[1].plot(Ez, [T_of(E) for E in Ez], lw=2, label="transfer matrix")
axs[1].plot(Ez, (r1["Gamma"] / 2)**2 / ((Ez - r1["E_r"])**2 + (r1["Gamma"] / 2)**2), "k--", lw=1, label="Breit-Wigner from the pole")
axs[1].set_xlabel("$E$"); axs[1].set_ylabel("$T$"); axs[1].legend(fontsize=8)
axs[1].set_title(f"First resonance: E_r = {r1['E_r']:.4f}, Gamma = {r1['Gamma']:.4f}")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.2 Decay of the trapped state and the resonant packet
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
ts, Ps, tot, G = decay[(1.0, 40.0)]
axs[0].semilogy(ts, Ps, lw=2, label=r"$P_\mathrm{in}(t)$, CN + CAP")
axs[0].semilogy(ts, Ps[np.argmin(np.abs(ts - 20))] * np.exp(-res[0]["Gamma"] * (ts - 20) / HBAR), "k--", lw=1, label=r"$e^{-\Gamma t/\hbar}$ (pole)")
axs[0].semilogy(ts, tot, ":", label="total probability in box")
axs[0].set_xlabel("$t$"); axs[0].set_ylabel("probability"); axs[0].legend(fontsize=8)
axs[0].set_title(r"Exponential decay with lifetime $\hbar/\Gamma$" + f" = {HBAR / res[0]['Gamma']:.1f}")
for t, c in zip(sorted(snaps)[::3], ["C0", "C1", "C2", "C3"]):
    axs[1].plot(x_p, snaps[t], color=c, lw=1.2, label=f"t = {t:.0f}")
axs[1].plot(x_p, 0.004 * (V_p > 0), "k", lw=1)
axs[1].set_xlim(-250, 250)
axs[1].set_xlabel("$x$"); axs[1].legend(fontsize=8)
axs[1].set_title(f"Resonant packet: T = {T_packet:.3f}; note the trapped part and the long tail")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.3 Interactive exploration (optional)
""")

code(r'''
def explore(V0_w=5.0, b_w=0.5, w_w=2.0):
    edges = np.array([-w_w / 2 - b_w, -w_w / 2, w_w / 2, w_w / 2 + b_w])
    pots = np.array([0.0, V0_w, 0.0, V0_w, 0.0])
    Ev = np.linspace(0.02, 1.2 * V0_w, 2000)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.semilogy(Ev, [T_of(E, edges, pots) for E in Ev])
    ax.set_ylim(1e-6, 2); ax.set_xlabel("E"); ax.set_ylabel("T")
    plt.show()


try:
    import ipywidgets as widgets
    widgets.interact(explore, V0_w=widgets.FloatSlider(value=5, min=1, max=10), b_w=widgets.FloatSlider(value=0.5, min=0.1, max=1.5, step=0.05),
                     w_w=widgets.FloatSlider(value=2, min=0.5, max=5, step=0.1))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

md(r"""
### 7.4 SI example: a GaAs/AlGaAs resonant-tunnelling diode

With $m^*=0.067m_e$, barriers of $0.3$ eV height and $5$ nm width, and a $5$ nm well (using one effective mass throughout, a common simplification),
the same code gives:
""")

code(r'''
ell = 1e-9
E_unit = constants.hbar**2 / (0.067 * constants.m_e * ell**2)            # energy unit for hbar = m* = 1, length 1 nm
V_si, b_si, w_si = 0.3 * constants.e / E_unit, 5.0, 5.0
edges_si = np.array([-w_si / 2 - b_si, -w_si / 2, w_si / 2, w_si / 2 + b_si])
pots_si = np.array([0.0, V_si, 0.0, V_si, 0.0])
Es = np.linspace(1e-4, V_si * 0.99, 20000)
Ts = np.array([T_of(E, edges_si, pots_si) for E in Es])
pk = [i for i in range(1, len(Ts) - 1) if Ts[i] > Ts[i - 1] and Ts[i] > Ts[i + 1] and Ts[i] > 0.5]
for i in pk:
    f_si = lambda z: transfer_matrix(z, edges_si, pots_si)[1, 1]
    z0, z1 = complex(Es[i], -1e-4), complex(Es[i] * 1.001, -1.1e-4)
    for _ in range(80):
        f0, f1 = f_si(z0), f_si(z1)
        z0, z1 = z1, z1 - f1 * (z1 - z0) / (f1 - f0)
        if abs(z1 - z0) < 1e-15:
            break
    Er_eV, G_eV = z1.real * E_unit / constants.e, -2 * z1.imag * E_unit / constants.e
    print(f"resonance at {Er_eV * 1e3:.1f} meV, width {G_eV * 1e3:.3f} meV, lifetime hbar/Gamma = {constants.hbar / (G_eV * constants.e) * 1e12:.3f} ps")
''')

md(r"""
This structure has a single resonance below the barrier top, about 90 meV above the band edge. Its width is a fraction of a meV, which corresponds to a lifetime
of about 1.6 ps. Energy scales of tens of meV and picosecond lifetimes set the operating range of resonant-tunnelling devices. (A realistic calculation
would use different effective masses in well and barrier, which changes the matching condition for $\psi'$.)
""")

# >>> added: interactive laboratory
md(r"""
### 7.5 Interactive parameter laboratory: tuning a resonance

A double barrier in GaAs-like units (meV, nm, effective mass). Parameters: barrier height, barrier thickness, well width and effective mass. The plot shows $T(E)$ on a logarithmic scale and marks the lowest resonance with its width and lifetime.

**Experiments:** (1) Add 1 nm to both barriers: how does the lifetime change? Compare with $e^{2\kappa b}$. (2) Which parameter moves the resonance without changing its width much? (3) Find a design with two resonances below the barrier top.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
from scipy import constants as SI
from scipy.optimize import brentq, minimize_scalar

def T_double(E_meV, V0=300.0, b=2.5, w=5.0, m_eff=0.067):
    """Exact transmission of a symmetric double barrier; E may be an array (meV); lengths in nm."""
    c2 = 2 * m_eff * SI.m_e * SI.e * 1e-3 / SI.hbar**2 * 1e-18
    E = np.atleast_1d(np.asarray(E_meV, dtype=float))
    k = np.sqrt(c2 * E + 0j); q = np.sqrt(c2 * (E - V0) + 0j) + 1e-12
    def layer(kk, L):                                                      # propagates (psi, psi') through a layer
        return np.array([[np.cos(kk * L), np.sin(kk * L) / kk], [-kk * np.sin(kk * L), np.cos(kk * L)]])
    mul = lambda A, B: np.einsum("ijn,jkn->ikn", A, B)
    P = mul(layer(q, b), mul(layer(k, w), layer(q, b)))
    t = 2j * k / (1j * k * (P[0, 0] + P[1, 1]) + k**2 * P[0, 1] - P[1, 0])
    return np.abs(t) ** 2

def lowest_resonance(V0=300.0, b=2.5, w=5.0, m_eff=0.067):
    """Energy and FWHM (meV) of the lowest resonance below the barrier top, or None."""
    Es = np.linspace(0.5, 0.999 * V0, 6000)
    lt = np.log(T_double(Es, V0, b, w, m_eff))
    pk = np.nonzero((lt[1:-1] > lt[:-2]) & (lt[1:-1] > lt[2:]))[0]
    if len(pk) == 0:
        return None
    lo, hi = Es[pk[0]], Es[pk[0] + 2]
    E0 = minimize_scalar(lambda e: -np.log(T_double(e, V0, b, w, m_eff)[0]), bounds=(lo, hi), method="bounded", options={"xatol": 1e-11}).x
    f = lambda e: T_double(e, V0, b, w, m_eff)[0] - 0.5 * T_double(E0, V0, b, w, m_eff)[0]
    half = []
    for sign, limit in ((1, V0), (-1, 1e-3)):
        step = 1e-9
        while f(E0 + sign * step) > 0:
            step *= 2
            if sign * (E0 + sign * step - limit) > 0:                      # no half maximum: too broad to be a resonance
                return None
        half.append(brentq(f, *sorted((E0, E0 + sign * step)), xtol=1e-13))
    return E0, half[0] - half[1]

def lab_double_barrier(V0=300.0, b=2.5, w=5.0, m_eff=0.067):
    Es = np.linspace(0.5, 1.5 * V0, 3000)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 2]})
    edge = np.array([-4, 0, 0, b, b, b + w, b + w, 2 * b + w, 2 * b + w, 2 * b + w + 4]); lev = V0 * np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0])
    ax[0].plot(edge, lev, "k"); ax[0].set(xlabel="$z$ (nm)", ylabel="$E$ (meV)", title="structure", ylim=(-0.05 * V0, 1.5 * V0))
    ax[1].semilogy(Es, np.maximum(T_double(Es, V0, b, w, m_eff), 1e-30)); ax[1].axvline(V0, color="gray", ls=":")
    ax[1].set(xlabel="$E$ (meV)", ylabel="$T(E)$", ylim=(1e-10, 3))
    res = lowest_resonance(V0, b, w, m_eff)
    if res:
        ax[0].axhline(res[0], color="r", lw=1); ax[1].set_title(f"$E_r={res[0]:.1f}$ meV, $\\Gamma={res[1]:.2g}$ meV, lifetime {SI.hbar / (res[1] * 1e-3 * SI.e) * 1e12:.2g} ps")
    else:
        ax[1].set_title("no well-defined resonance below the barrier top")
    plt.tight_layout(); plt.show()

try:
    import ipywidgets as widgets
    widgets.interact(lab_double_barrier, V0=widgets.FloatSlider(value=300, min=50, max=1000, step=10, continuous_update=False),
                     b=widgets.FloatSlider(value=2.5, min=0.5, max=6, step=0.1, continuous_update=False),
                     w=widgets.FloatSlider(value=5, min=1, max=15, step=0.1, continuous_update=False),
                     m_eff=widgets.FloatSlider(value=0.067, min=0.02, max=0.3, step=0.001, readout_format=".3f", continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_double_barrier()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Interference makes opaque barriers transparent.** At resonance, the wave reflected from the second barrier and the wave reflected from the first interfere
destructively on the incoming side. All the flux then passes, even though each barrier alone transmits about 10 %. The price is selectivity: the transmission window has width $\Gamma$.

**Energy width and lifetime are one property.** The pole $E_r-i\Gamma/2$ controls both the Breit–Wigner peak and the exponential decay $e^{-\Gamma t/\hbar}$. Measuring one
predicts the other ($\Gamma\tau=\hbar$). This is the energy–time uncertainty relation in its most concrete form. All three numerical determinations confirm it.

**Semiclassics.** The attempt-frequency estimate $\Gamma\approx\hbar vT_1/w_\text{eff}$ links resonance widths to single-barrier tunnelling. Its success for narrow resonances
underlies Gamow's theory of alpha decay and the WKB treatment of quasi-bound states (AP-03).
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: how fast can a resonant-tunnelling oscillator be?

**Problem.** Resonant-tunnelling diodes are among the fastest electronic oscillators. An electron must enter and leave the well during each cycle, so the lifetime $\tau=\hbar/\Gamma$ of the resonant state sets an intrinsic frequency limit $f\sim1/2\pi\tau$. A GaAs well ($w=5$ nm, $m^*=0.067m_e$) sits between AlGaAs barriers of 0.3 eV.
How thin must the barriers be for an intrinsic limit above 1 THz?

**Method.** Find the resonance and its width from the exact $T(E)$ for barrier thicknesses of 1.5–5 nm. Check the exponential law $\Gamma\propto e^{-2\kappa b}$, and verify one lifetime independently: a quasi-bound state must decay as $e^{-\Gamma t/\hbar}$, so $\Gamma$ must equal $-2\,\text{Im}E$ of the pole of $t(E)$. We find the pole with Newton's method
in the complex plane.
""")

code(r'''
from scipy.optimize import newton

def t_denominator(E_c, V0, b, w, m_eff=0.067):
    """Denominator of t(E) for complex E (meV); its zero is the resonance pole."""
    c2 = 2 * m_eff * SI.m_e * SI.e * 1e-3 / SI.hbar**2 * 1e-18
    k, q = np.sqrt(c2 * E_c + 0j), np.sqrt(c2 * (E_c - V0) + 0j)
    lay = lambda kk, L: np.array([[np.cos(kk * L), np.sin(kk * L) / kk], [-kk * np.sin(kk * L), np.cos(kk * L)]])
    P = lay(q, b) @ lay(k, w) @ lay(q, b)
    return 1j * k * (P[0, 0] + P[1, 1]) + k**2 * P[0, 1] - P[1, 0]

b_list = np.array([1.5, 2.0, 3.0, 4.0, 5.0])
rtd = np.array([lowest_resonance(300.0, bb, 5.0) for bb in b_list])
tau_ps = SI.hbar / (rtd[:, 1] * 1e-3 * SI.e) * 1e12
f_THz = 1 / (2 * np.pi * tau_ps)
print(" b (nm)   E_r (meV)   Gamma (meV)   lifetime (ps)   1/(2 pi tau) (THz)")
for bb, (E_r, Gr), tt, ff in zip(b_list, rtd, tau_ps, f_THz):
    print(f"{bb:6.1f}   {E_r:8.2f}   {Gr:10.4f}   {tt:12.3f}   {ff:12.3f}")
kap_b = np.sqrt(2 * 0.067 * SI.m_e * (300 - rtd[-1, 0]) * 1e-3 * SI.e) / SI.hbar * 1e-9
slope_b = np.log(rtd[-1, 1] / rtd[-2, 1]) / (b_list[-1] - b_list[-2])
pole = newton(lambda z: t_denominator(z, 300.0, 4.0, 5.0), rtd[3, 0] - 0.5j * rtd[3, 1])
print(f"slope d ln Gamma/db = {slope_b:.3f} 1/nm, expected -2 kappa = {-2 * kap_b:.3f} 1/nm")
print(f"pole for b = 4 nm: Gamma = {-2 * pole.imag:.5f} meV vs FWHM {rtd[3, 1]:.5f} meV")
b_1THz = brentq(lambda bb: 1e-12 * lowest_resonance(300.0, bb, 5.0)[1] * 1e-3 * SI.e / SI.h - 1, 1.2, 4.0)
print(f"1 THz intrinsic limit reached for barriers thinner than {b_1THz:.2f} nm")
''')

md(r"""
**Conclusion.** Each extra nanometre of barrier slows the device by a factor of about 3.4 ($e^{2\kappa\cdot1\,\text{nm}}$). An intrinsic limit above 1 THz needs barriers thinner than about 3.1 nm, or eleven atomic layers of 0.28 nm, in this material. Real terahertz diodes therefore use very thin AlAs barriers. The resonance lifetime is only the *intrinsic* limit: capacitance and series resistance
usually reduce the speed further. The FWHM and the complex pole agree, so either can be used to design the device.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is the peak transmission exactly 1 for a symmetric double barrier? What happens if one barrier is made thicker?
2. Why does the Gamow state grow exponentially at large $|x|$? Is this unphysical?
3. Estimate how the width of the first resonance changes if both barriers become twice as wide.

### B. Guided mathematical exercises
4. Derive the interface matrix $\mathsf W_{j+1}^{-1}\mathsf W_j$ explicitly, and show that $\det\mathsf M = k_0/k_N$.
5. Show that near a pole $t(E)\approx\frac{i\Gamma/2}{E-E_r+i\Gamma/2}$ (up to a phase) for a symmetric structure, which gives the Breit–Wigner form.
6. Derive the semiclassical width formula from the decay of the probability $|A|^2$ bouncing between the barriers.

### C. Programming exercises
7. Generalize `transfer_matrix` to $N$ barriers (a finite superlattice) and show how the resonances group into minibands as $N$ grows (link to QM-08).
8. Add a linear potential drop $-eUx/(w+2b)$ across the structure, approximated by many thin slices, and compute $T(E)$ for a few bias voltages.

### D. Numerical investigation
9. Run the decay simulation up to very long times and look for deviations from exponential decay (power-law tails). How do they depend on the CAP and on the box size?
10. Measure the delay of the transmitted packet relative to free propagation as a function of $\sigma_k/(\Gamma/\hbar v)$, and compare with the Wigner time $\hbar\,d\arg t/dE$ at $E_r$.

### E. Independent problem
11. **Asymmetric double barrier.** Use barriers of different widths. Show that $T_\text{max} = 4T_LT_R/(T_L+T_R)^2$, and that the decay of the trapped state is dominated by the thinner barrier.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1–§5.3 for $V_0=8$, $b=0.4$, $w=3$. Determine all resonances below $V_0$, and verify the three-way agreement of $\Gamma$ for the narrowest one.

### Level 2 — Independent investigation: narrow versus broad packets
Send packets with $\sigma_k$ from $0.1\,\Gamma/\hbar v$ to $10\,\Gamma/\hbar v$ onto the first resonance. Measure the transmitted probability, the delay and the shape of the
transmitted pulse. Explain the crossover from "filtering" (broad packets) to "complete transmission with delay" (narrow packets).

### Level 3 — Research question: the resonant-tunnelling diode
*Hypothesis:* "In a simple model, where electrons from a 3D Fermi sea at temperature $T$ tunnel through a double barrier under bias $U$, the current $I(U)$ shows a
peak followed by negative differential resistance when the resonance falls below the conduction-band edge of the emitter, as described qualitatively
by Tsu and Esaki (1973)."

Model the bias by a linear potential drop, compute $T(E,U)$ with sliced transfer matrices, and evaluate the Tsu–Esaki current integral. Test the hypothesis,
and discuss which ingredients (charge accumulation, scattering, temperature) a realistic model would need.
""")

md(r"""
## 11. References

### Foundational
1. R. Tsu and L. Esaki, "Tunneling in a finite superlattice", *Appl. Phys. Lett.* **22**, 562 (1973).
2. L. L. Chang, L. Esaki and R. Tsu, "Resonant tunneling in semiconductor double barriers", *Appl. Phys. Lett.* **24**, 593 (1974).
3. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), problems on transfer matrices (ch. 2).

### Further reading (optional)
4. J. H. Davies, *The Physics of Low-Dimensional Semiconductors*, Cambridge University Press (1998), ch. 5 (tunnelling transport, resonant tunnelling).
5. N. Moiseyev, *Non-Hermitian Quantum Mechanics*, Cambridge University Press (2011) — resonances, complex poles and complex absorbing potentials.
6. G. Gamow, "Zur Quantentheorie des Atomkernes", *Z. Phys.* **51**, 204 (1928).
""")

self_test_cell(B, r'''
checks["real problem: RTD lifetime (FWHM = pole, d ln Gamma/db = -2 kappa within 5%)"] = abs(-2 * pole.imag / rtd[3, 1] - 1) < 0.01 and abs(slope_b / (-2 * kap_b) - 1) < 0.05 and 3 < b_1THz < 4 and f_THz[2] > 1 > f_THz[3]  # added: real-world
checks["flux conservation |r|^2 + |t|^2 = 1"] = flux_dev < 1e-12
checks["single-barrier limit = closed formula"] = single_dev < 1e-12
checks["two resonances with T_peak = 1"] = len(res) == 2 and all(abs(r_["T_peak"] - 1) < 1e-8 for r_ in res)
checks["pole found (M22 = 0)"] = res[0]["pole_res"] < 1e-10
checks["FWHM = pole width (narrow resonance, 1%)"] = abs(fwhm_ratio - 1) < 0.01
checks["decay rate = pole width (1%)"] = abs(decay_ratio - 1) < 0.01
checks["decay rate independent of CAP"] = cap_spread < 0.01
checks["packet T = momentum-averaged T"] = abs(T_packet - T_avg) < 1e-2
checks["well population after packet decays with Gamma"] = abs(G_packet / res[0]["Gamma"] - 1) < 0.05
checks["semiclassical width within 10%"] = abs(sc_ratio - 1) < 0.1
''')

OUTPUT = B.save("notebooks/02_time_dependent_qm/TD-04_double_barrier_tunneling.ipynb")
