"""Builder for SC-02: Resonant Tunneling and the S-matrix."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("SC-02", "Resonant Tunneling: S-matrix, Breit–Wigner Resonances and Quasi-bound States", module=6, week=12)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Symmetric and asymmetric double barriers; a biased resonant-tunneling diode"),
    ("Analytical methods", "S-matrix and its unitarity, Breit–Wigner formula, partial widths, Wigner–Smith time delay, Friedel sum rule"),
    ("Numerical methods", "Energy-vectorized transfer matrices, complex pole search, nonlinear least-squares Breit–Wigner fits, Crank–Nicolson decay of a trapped state, Tsu–Esaki current integral"),
    ("Prerequisites", "TD-04 (double barrier, time domain), SC-01 (stationary scattering)"),
    ("Packages", "`numpy`, `scipy` (`optimize.curve_fit`, `linalg.solve_banded`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, about 20 s"),
], ["Vectorized transfer matrices", "Complex root finding", "Curve fitting", "Crank–Nicolson"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Construct** the $2\times2$ scattering matrix from transfer matrices, and verify its unitarity $S^\dagger S=\mathbb 1$ for any structure.
2. **Characterize** a resonance by its pole $E_r-i\Gamma/2$, by a Breit–Wigner fit of $T(E)$, by the Wigner–Smith time delay and by the jump of the scattering phase (Friedel sum rule).
3. **Explain** the peak transmission $T_\text{max}=4\Gamma_L\Gamma_R/(\Gamma_L+\Gamma_R)^2$ of asymmetric structures in terms of partial widths.
4. **Verify** that the width from the energy domain equals the decay rate of a trapped state in the time domain (recomputed here as in TD-04). Apply the theory to the $I$–$V$ curve of a resonant-tunneling diode.
""")

md(r"""
## 2. Physical background

A double barrier is the simplest system with a **quasi-bound state**: a level that would be bound if the barriers were infinitely thick, but which leaks out at a rate $\Gamma/\hbar$. In scattering,
it appears as a sharp peak of the transmission. In the complex energy plane it is a pole of the S-matrix just below the real axis. In the time domain it is an exponential decay.

Resonances are everywhere in physics: compound-nucleus resonances (Breit and Wigner, 1936), unstable particles (the $Z$ boson's width), Fano resonances in atoms, and Feshbach resonances in cold gases.
The semiconductor double barrier, the **resonant-tunneling diode** (Chang, Esaki and Tsu, 1974), turns this physics into a device: its current *drops* as the voltage rises past the resonance. This negative differential
resistance is used in THz oscillators.

**Questions investigated**

1. How do the different measures of a resonance (pole, Breit–Wigner width, time delay, phase jump, decay rate) relate quantitatively?
2. Why is perfect transmission achieved only by symmetric structures?
3. How does a single resonance produce an $I$–$V$ curve with negative differential resistance?
""")

md(r"""
## 3. Mathematical formulation

Leads $V_L$ (left) and $V_R$ (right). With flux-normalized amplitudes, incoming waves $(a_L,a_R)$ and outgoing waves $(b_L,b_R)$ are related by

$$
\begin{pmatrix}b_L\\b_R\end{pmatrix}=S\begin{pmatrix}a_L\\a_R\end{pmatrix},\qquad S=\begin{pmatrix}r&\sqrt{k_L/k_R}\,t'\\\sqrt{k_R/k_L}\,t&r'\end{pmatrix}.
$$

In terms of the transfer matrix $\mathsf M$, which maps $(A_L,B_L)\mapsto(A_R,B_R)$: $r=-M_{21}/M_{22}$, $t=\det\mathsf M/M_{22}$, $t'=1/M_{22}$ and $r'=M_{12}/M_{22}$.

| Parameter | Value (units $\hbar=m=1$) |
|---|---|
| barrier height $V_0$ | 5 |
| barrier widths $b_L,b_R$ | 0.5 (symmetric); 0.5 / 0.7 (asymmetric) |
| well width $w$ | 2 (same structure as TD-04) |
| Fermi energy (diode) | 0.4 |
""")

code(STANDARD_IMPORTS + r'''
from scipy.optimize import curve_fit
from scipy.linalg import solve_banded

V0, W_W = 5.0, 2.0
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Unitarity and symmetry of $S$

Current conservation, $|b_L|^2+|b_R|^2=|a_L|^2+|a_R|^2$ for all inputs, is equivalent to $S^\dagger S=\mathbb 1$. Time-reversal symmetry (real $V$) makes $S$ symmetric, $S=S^T$. This is the reciprocity of SC-01: $|S_{12}|=|S_{21}|$.
Unitarity forces $|r|=|r'|$ and $r^*t+t'^*r'=0$ (the reflection phases are constrained, but not equal).

### 4.2 Breit–Wigner resonance

Near an isolated pole $E_p=E_r-i\Gamma/2$, $t(E)\approx\frac{i\sqrt{\Gamma_L\Gamma_R}\,e^{i\phi}}{E-E_r+i\Gamma/2}$. Here $\Gamma=\Gamma_L+\Gamma_R$, and $\Gamma_{L,R}$ are the **partial widths** for decay through each barrier. Hence

$$
T(E)=\frac{\Gamma_L\Gamma_R}{(E-E_r)^2+\Gamma^2/4},\qquad T_\text{max}=\frac{4\Gamma_L\Gamma_R}{(\Gamma_L+\Gamma_R)^2}\leq1.
$$

Equality holds only for $\Gamma_L=\Gamma_R$. A symmetric structure transmits perfectly at resonance, however opaque each barrier is. An asymmetric one is limited by its more opaque barrier.

### 4.3 Time delay and state counting

The Wigner–Smith matrix $Q=-i\hbar S^\dagger\frac{dS}{dE}$ has trace $\hbar\frac{d}{dE}\arg\det S$. For a Breit–Wigner pole, $\arg\det S$ rises by $2\pi$ across the resonance, so

$$
\mathrm{tr}\,Q=\frac{\hbar\,\Gamma}{(E-E_r)^2+\Gamma^2/4}\quad\Rightarrow\quad \mathrm{tr}\,Q(E_r)=\frac{4\hbar}{\Gamma}.
$$

By the Friedel sum rule, $\Delta N(E)=\frac1{2\pi}\arg\det S$ counts the states added by the scatterer. **Each resonance adds exactly one state.** The quasi-bound level is a genuine level, smeared out over a width $\Gamma$.

### 4.4 Decay in time

A state prepared in the well evolves as $e^{-iE_pt/\hbar}$, so $|\psi|^2\propto e^{-\Gamma t/\hbar}$. The lifetime is $\tau=\hbar/\Gamma$. SymPy confirms the Lorentzian identities.
""")

code(r'''
Es, Er, G, GL, GR = smp.symbols("E E_r Gamma Gamma_L Gamma_R", positive=True)
lor = G / ((Es - Er)**2 + G**2 / 4)
phase_total = smp.integrate(lor, (Es, -smp.oo, smp.oo))
T_bw = GL * GR / ((Es - Er)**2 + (GL + GR)**2 / 4)
Tmax = smp.simplify(T_bw.subs(Es, Er))
print("integral of tr Q / hbar over the resonance:", phase_total, " -> one state (2 pi / 2 pi)")
print("T_max =", Tmax, ";  equals 1 iff Gamma_L = Gamma_R:", smp.simplify(Tmax.subs(GR, GL)) == 1)
print("FWHM of T(E):", smp.solve(smp.Eq(T_bw, Tmax / 2), Es))
sym_ok = smp.simplify(phase_total - 2 * smp.pi) == 0 and smp.simplify(Tmax - 4 * GL * GR / (GL + GR)**2) == 0
assert sym_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 Energy-vectorized transfer matrices and the S-matrix

**Algorithm.** For a piecewise-constant potential with interfaces $x_1<\dots<x_n$:
1. Compute $k_j(E)$ for all energies at once, as an array of shape $(n_E,n_\text{regions})$.
2. Accumulate $\mathsf M$ as an $(n_E,2,2)$ array: interface matrices $\frac12\begin{pmatrix}1+q&1-q\\1-q&1+q\end{pmatrix}$ with $q=k_j/k_{j+1}$, and propagation phases between interfaces.
3. Read off $r,t,r',t'$ and assemble $S$.

One Python loop runs over interfaces and none over energies, so $2\times10^4$ energies take milliseconds. A smooth potential (or a bias) is sliced into many thin layers (SC-01).
""")

code(r'''
def transfer(E, edges, vals, VL, VR):
    E = np.atleast_1d(np.asarray(E, dtype=complex))
    V = np.concatenate([[VL], vals, [VR]])
    k = np.sqrt(2 * (E[:, None] - V[None, :]) + 0j)
    M = np.tile(np.eye(2, dtype=complex), (len(E), 1, 1))
    for j, xj in enumerate(edges):
        if j > 0:
            ph = np.exp(1j * k[:, j] * (xj - edges[j - 1]))
            M[:, 0, :] *= ph[:, None]
            M[:, 1, :] /= ph[:, None]
        q = k[:, j] / k[:, j + 1]
        M = (0.5 * np.array([[1 + q, 1 - q], [1 - q, 1 + q]]).transpose(2, 0, 1)) @ M
    return M, k[:, 0], k[:, -1]


def s_matrix(E, edges, vals, VL=0.0, VR=0.0):
    M, kL, kR = transfer(E, edges, vals, VL, VR)
    M11, M12, M21, M22 = M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1]
    S = np.empty((len(kL), 2, 2), complex)
    S[:, 0, 0] = -M21 / M22
    S[:, 0, 1] = np.sqrt(kL / kR) / M22
    S[:, 1, 0] = np.sqrt(kR / kL) * (M11 * M22 - M12 * M21) / M22
    S[:, 1, 1] = M12 / M22
    return S


def double_barrier(bL, bR, w=W_W, V0=V0):
    return np.array([-w / 2 - bL, -w / 2, w / 2, w / 2 + bR]), np.array([V0, 0.0, V0])


t0 = time.perf_counter()
Eg = np.linspace(0.005, 4.95, 20000)
ed_s, va_s = double_barrier(0.5, 0.5)
S_s = s_matrix(Eg, ed_s, va_s)
unit_dev = np.max(np.abs(np.einsum("eji,ejk->eik", S_s.conj(), S_s) - np.eye(2)))
sym_dev = np.max(np.abs(S_s[:, 0, 1] - S_s[:, 1, 0]))
T_s = np.abs(S_s[:, 1, 0])**2
print(f"S-matrix for {len(Eg)} energies in {time.perf_counter() - t0:.2f} s;  max |S^dag S - 1| = {unit_dev:.1e};  max |S12 - S21| = {sym_dev:.1e}")

ed_a, va_a = double_barrier(0.5, 0.7)
S_a = s_matrix(Eg, ed_a, va_a)
unit_dev_a = np.max(np.abs(np.einsum("eji,ejk->eik", S_a.conj(), S_a) - np.eye(2)))
print(f"asymmetric structure: max |S^dag S - 1| = {unit_dev_a:.1e};  |r| = |r'| to {np.max(np.abs(np.abs(S_a[:, 0, 0]) - np.abs(S_a[:, 1, 1]))):.1e}, "
      f"arg r - arg r' up to {np.max(np.abs(np.angle(S_a[:, 0, 0] / S_a[:, 1, 1]))):.2f} rad")

# biased structure (different leads): flux normalization matters
U_test = 0.8
ed_b = np.linspace(-1.5, 1.5, 121); mid_b = (ed_b[:-1] + ed_b[1:]) / 2
va_b = np.where(np.abs(mid_b) > 1.0, V0, 0.0) - U_test * (mid_b + 1.5) / 3.0
S_b = s_matrix(Eg[:4000], ed_b, va_b, 0.0, -U_test)
unit_dev_b = np.max(np.abs(np.einsum("eji,ejk->eik", S_b.conj(), S_b) - np.eye(2)))
print(f"biased structure (V_R = -{U_test}): max |S^dag S - 1| = {unit_dev_b:.1e}")
assert unit_dev < 1e-11 and unit_dev_a < 1e-11 and unit_dev_b < 1e-11 and sym_dev < 1e-11
''')

md(r"""
### 5.2 Poles, Breit–Wigner fits, time delay and phase jump

**Algorithm.**
1. Find the transmission peaks on the real axis.
2. Locate the poles by solving $M_{22}(E)=0$ in the complex plane with the secant method, starting from the peak. The principal branch of $k$ gives the decaying Gamow solution (TD-04).
3. Fit $T(E)=T_\text{max}\frac{(\Gamma/2)^2}{(E-E_r)^2+(\Gamma/2)^2}$ with `curve_fit` within $\pm3\Gamma$.
4. Compute $\mathrm{tr}\,Q=\frac{d}{dE}\arg\det S$ by finite differences of the unwrapped phase, and the phase jump across the resonance.
""")

code(r'''
def find_pole(edges, vals, z0, tol=1e-14, maxit=100):
    f = lambda z: transfer(z, edges, vals, 0.0, 0.0)[0][0, 1, 1]
    z1 = z0 * (1 + 1e-4)
    for _ in range(maxit):
        f0, f1 = f(z0), f(z1)
        z0, z1 = z1, z1 - f1 * (z1 - z0) / (f1 - f0)
        if abs(z1 - z0) < tol:
            break
    return z1


bw_model = lambda E, Er, G, Tm: Tm * (G / 2)**2 / ((E - Er)**2 + (G / 2)**2)


def analyse_resonance(edges, vals, E_lo, E_hi):
    sel = (Eg > E_lo) & (Eg < E_hi)
    S = s_matrix(Eg[sel], edges, vals)
    T = np.abs(S[:, 1, 0])**2
    ipk = np.argmax(T)
    zp = find_pole(edges, vals, complex(Eg[sel][ipk], -0.01))
    Er_p, G_p = zp.real, -2 * zp.imag
    win = np.abs(Eg[sel] - Er_p) < 3 * G_p
    popt, _ = curve_fit(bw_model, Eg[sel][win], T[win], p0=[Er_p, G_p, T[ipk]])
    phase = np.unwrap(np.angle(np.linalg.det(S)))
    trQ = np.gradient(phase, Eg[1] - Eg[0])
    jwin = np.abs(Eg[sel] - Er_p) < 10 * G_p
    jump = (phase[jwin][-1] - phase[jwin][0]) / (2 * np.pi)
    return dict(E_r=Er_p, Gamma=G_p, fit=popt, Tpk=T[ipk], trQ_max=trQ.max(), jump=jump, E=Eg[sel], T=T, trQ=trQ, phase=phase)


res_s = analyse_resonance(ed_s, va_s, 0.4, 1.0)
res_s2 = analyse_resonance(ed_s, va_s, 2.2, 3.4)
for name, r_ in [("1st resonance", res_s), ("2nd resonance", res_s2)]:
    print(f"{name}: pole E_r = {r_['E_r']:.6f}, Gamma = {r_['Gamma']:.6f} | BW fit E_r = {r_['fit'][0]:.6f}, Gamma = {r_['fit'][1]:.6f}, T_max = {r_['fit'][2]:.4f} | "
          f"max tr Q = {r_['trQ_max']:.2f} vs 4/Gamma = {4 / r_['Gamma']:.2f} | phase jump over +-10 Gamma: {r_['jump']:.3f} x 2 pi")
fit_ok = abs(res_s["fit"][1] / res_s["Gamma"] - 1) < 0.01 and abs(res_s["trQ_max"] * res_s["Gamma"] / 4 - 1) < 0.03
assert fit_ok
''')

md(r"""
For the narrow resonance the widths from the pole, the Breit–Wigner fit and the time delay agree to within 1.5 %. The phase jump over $\pm10\Gamma$ is close to $2\pi$, which counts one state. The Lorentzian
contributes $(2/\pi)\arctan20=0.968\times2\pi$ in this window, and the slowly rising background phase adds about $0.1\times2\pi$. The broad second resonance shows larger deviations because its background varies across the width.

### 5.3 Asymmetric barriers and partial widths

**Algorithm.** The partial width of a barrier can be measured independently: in a *symmetric* structure made of two copies of it, $\Gamma=2\Gamma_\text{barrier}$. So $\Gamma_L=\frac12\Gamma(b_L,b_L)$ and $\Gamma_R=\frac12\Gamma(b_R,b_R)$.
From these, predict $\Gamma$ and $T_\text{max}$ of the asymmetric $(b_L,b_R)$ structure, and compare with its pole and its peak transmission.
""")

code(r'''
res_LL = analyse_resonance(*double_barrier(0.5, 0.5), 0.4, 1.0)
res_RR = analyse_resonance(*double_barrier(0.7, 0.7), 0.4, 1.0)
res_LR = analyse_resonance(ed_a, va_a, 0.4, 1.0)
G_L, G_R = res_LL["Gamma"] / 2, res_RR["Gamma"] / 2
Tmax_pred = 4 * G_L * G_R / (G_L + G_R)**2
print(f"partial widths: Gamma_L = {G_L:.5f} (b = 0.5), Gamma_R = {G_R:.5f} (b = 0.7)")
print(f"asymmetric structure: Gamma (pole) = {res_LR['Gamma']:.5f} vs Gamma_L + Gamma_R = {G_L + G_R:.5f};  "
      f"T_peak = {res_LR['Tpk']:.4f} vs 4 G_L G_R / G^2 = {Tmax_pred:.4f}")

bs = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
G_b = np.array([analyse_resonance(*double_barrier(b, b), 0.4, 1.0)["Gamma"] for b in bs])
Er_b = np.array([analyse_resonance(*double_barrier(b, b), 0.4, 1.0)["E_r"] for b in bs])
slope_b = np.polyfit(bs, np.log(G_b), 1)[0]
kappa_r = np.sqrt(2 * (V0 - Er_b.mean()))
print(f"Gamma vs barrier width b = {bs}: d ln Gamma / db = {slope_b:.3f};  -2 kappa(E_r) = {-2 * kappa_r:.3f}")
asym_ok = abs(res_LR["Gamma"] / (G_L + G_R) - 1) < 0.03 and abs(res_LR["Tpk"] / Tmax_pred - 1) < 0.05 and abs(slope_b / (-2 * kappa_r) - 1) < 0.05
assert asym_ok
''')

md(r"""
The partial-width picture predicts both the total width and the reduced peak transmission of the asymmetric structure to within a few per cent, using only data from symmetric structures. Widths fall as $e^{-2\kappa b}$:
each barrier contributes its own WKB tunneling factor (AP-03).

### 5.4 Time domain: decay of a trapped state (recomputed)

**Algorithm (as in TD-04).**
1. Prepare the ground state of the isolated well (barriers extended to infinity).
2. Propagate it in the symmetric double barrier with Crank–Nicolson, with cell-averaged barriers, $h=0.02$, $\Delta t=0.02$, and a quadratic complex absorbing potential (CAP) at the box edges.
3. Fit the exponential decay of the probability inside the structure for $20<t<120$.
""")

code(r'''
t0 = time.perf_counter()
Lbox, hx = 100.0, 0.02
Nx = int(round(Lbox / hx)) - 1
xg = -Lbox / 2 + hx * np.arange(1, Nx + 1)


def cell_avg(lo_e, hi_e, value):
    lo, hi = xg - hx / 2, xg + hx / 2
    return value * np.clip(np.minimum(hi, hi_e) - np.maximum(lo, lo_e), 0, None) / hx


V_db = cell_avg(-W_W / 2 - 0.5, -W_W / 2, V0) + cell_avg(W_W / 2, W_W / 2 + 0.5, V0)
V_iso = V0 - cell_avg(-W_W / 2, W_W / 2, V0)
tk = 1 / (2 * hx**2)
E_iso, v_iso = sla.eigh_tridiagonal(2 * tk + V_iso, -tk * np.ones(Nx - 1), select="i", select_range=(0, 0))
psi = v_iso[:, 0].astype(complex) / np.sqrt(hx)
W = np.where(np.abs(xg) > 30, 1.5 * ((np.abs(xg) - 30) / (Lbox / 2 - 30))**2, 0.0)
dt = 0.02
a = 0.5j * dt
ab = np.zeros((3, Nx), complex)
ab[0, 1:] = -a * tk; ab[1] = 1 + a * (2 * tk + V_db - 1j * W); ab[2, :-1] = -a * tk
dr = 1 - a * (2 * tk + V_db - 1j * W)
inside = np.abs(xg) < W_W / 2 + 0.5
ts, Pin = [], []
for i in range(1, 6001):
    rhs = dr * psi
    rhs[1:] += a * tk * psi[:-1]
    rhs[:-1] += a * tk * psi[1:]
    psi = solve_banded((1, 1), ab, rhs)
    if i % 25 == 0:
        ts.append(i * dt); Pin.append(np.sum(np.abs(psi[inside])**2) * hx)
ts, Pin = np.array(ts), np.array(Pin)
fit = (ts > 20) & (ts < 120)
G_decay = -np.polyfit(ts[fit], np.log(Pin[fit]), 1)[0]
print(f"CN propagation: {time.perf_counter() - t0:.1f} s;  isolated-well level {E_iso[0]:.5f}")
print(f"decay rate Gamma = {G_decay:.6f}  |  pole {res_s['Gamma']:.6f}  |  Breit-Wigner fit {res_s['fit'][1]:.6f}  |  ratio decay/pole {G_decay / res_s['Gamma']:.4f}")
decay_ok = abs(G_decay / res_s["Gamma"] - 1) < 0.01
assert decay_ok
''')

md(r"""
### 5.5 Application: the resonant-tunneling diode

**Algorithm.**
1. A bias $U$ drops linearly across the structure ($x\in[-1.5,1.5]$, sliced into 240 layers). The right lead is lowered to $-U$.
2. For each $U$, compute $T(E,U)$ with the flux factor $k_R/k_L$ for $0<E<E_F$.
3. At zero temperature with a 3D Fermi sea in the emitter, the Tsu–Esaki current density is $J(U)\propto\int_0^{E_F}T(E,U)\,(E_F-E)\,dE$. The factor $(E_F-E)$ counts the transverse states (Tsu and Esaki, 1973).

Current flows when the resonance, which moves down by about $U/2$ (the well sits mid-way), lies inside the occupied band $0<E<E_F$: approximately $2(E_r-E_F)<U<2E_r$.
""")

code(r'''
t0 = time.perf_counter()
EF = 0.4
E_occ = np.linspace(1e-4, EF, 600)
xa, xb, nsl = -1.5, 1.5, 240
ed_d = np.linspace(xa, xb, nsl + 1); mid_d = (ed_d[:-1] + ed_d[1:]) / 2
struct = np.where(np.abs(mid_d) > W_W / 2, V0, 0.0)
U_list = np.linspace(0, 3.0, 61)
J = []
for U in U_list:
    M, kL, kR = transfer(E_occ, ed_d, struct - U * (mid_d - xa) / (xb - xa), 0.0, -U)
    t_ = np.linalg.det(M) / M[:, 1, 1]
    J.append(np.trapezoid((kR.real / kL.real) * np.abs(t_)**2 * (EF - E_occ), E_occ))
J = np.array(J)
U_peak = U_list[np.argmax(J)]
i_valley = np.argmax(U_list > U_peak) + np.argmin(J[U_list > U_peak][:20])
PVR = J.max() / J[i_valley]
ndr = np.any(np.diff(J[U_list > U_peak][:8]) < 0)
print(f"I-V curve ({len(U_list)} biases x {len(E_occ)} energies x {nsl} slices): {time.perf_counter() - t0:.1f} s")
print(f"window estimate 2(E_r - E_F) = {2 * (res_s['E_r'] - EF):.2f} < U < 2 E_r = {2 * res_s['E_r']:.2f};  "
      f"current peak at U = {U_peak:.2f}, valley at U = {U_list[i_valley]:.2f}, peak-to-valley ratio {PVR:.1f}")
J_half = U_list[np.argmax(J > 0.5 * J.max())]
print(f"current reaches half maximum at U = {J_half:.2f}")
rtd_ok = ndr and PVR > 5 and 2 * (res_s["E_r"] - EF) < U_peak < 2 * res_s["E_r"]
assert rtd_ok
''')

md(r"""
## 6. Comparison of numerical methods

| Measure of the resonance | Value (1st resonance) | Requires |
|---|---|---|
| pole $E_r-i\Gamma/2$ | see §5.2 | analytic continuation of $\mathsf M$ |
| Breit–Wigner fit of $T(E)$ | agrees to < 1 % | real energies only; isolated, narrow resonance |
| Wigner–Smith delay $4\hbar/\Gamma$ | agrees to 1.5 % | phase information |
| phase jump / Friedel sum | $\approx2\pi$ (one state) | full $S$ |
| decay rate of a trapped state | agrees to < 1 % | time propagation (~1000× more expensive) |
""")

code(r'''
rows = [("pole", res_s["Gamma"]), ("Breit-Wigner fit", res_s["fit"][1]), ("time delay 4/max tr Q", 4 / res_s["trQ_max"]), ("CN decay", G_decay)]
for name, val in rows:
    print(f"{name:<24} Gamma = {val:.6f}   ratio to pole {val / res_s['Gamma']:.4f}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
ax.semilogy(Eg, T_s, "C0", label="symmetric (0.5 / 0.5)")
ax.semilogy(Eg, np.abs(S_a[:, 1, 0])**2, "C3", lw=1, label="asymmetric (0.5 / 0.7)")
ax.axvline(V0, color="gray", ls=":")
ax.set_ylim(1e-5, 2); ax.set_xlabel("E"); ax.set_ylabel(r"$T=|S_{21}|^2$"); ax.legend(fontsize=8)
ax.set_title("Double-barrier transmission")

ax = axs[0, 1]
Ez = res_s["E"]; m = np.abs(Ez - res_s["E_r"]) < 6 * res_s["Gamma"]
ax.plot(Ez[m], res_s["T"][m], "C0", lw=2, label="T(E) symmetric")
ax.plot(Ez[m], bw_model(Ez[m], *res_s["fit"]), "k--", lw=1, label="Breit-Wigner fit")
Ea = res_LR["E"]; ma = np.abs(Ea - res_LR["E_r"]) < 6 * res_s["Gamma"]
ax.plot(Ea[ma], res_LR["T"][ma], "C3", lw=2, label=f"T(E) asymmetric (peak {res_LR['Tpk']:.2f})")
ax.axhline(Tmax_pred, color="C3", ls=":", lw=1, label=r"$4\Gamma_L\Gamma_R/\Gamma^2$")
ax2 = ax.twinx()
ax2.plot(Ez[m], res_s["trQ"][m], "C2", lw=1, label=r"tr $Q$ (symmetric)")
ax2.axhline(4 / res_s["Gamma"], color="C2", ls=":", lw=1)
ax2.set_ylabel(r"Wigner-Smith delay tr $Q$", color="C2")
ax.set_xlabel("E"); ax.set_ylabel("T"); ax.legend(fontsize=7, loc="upper left"); ax.set_title("First resonance: Breit-Wigner and time delay")

ax = axs[1, 0]
ax.semilogy(ts, Pin, "C0", label=r"$P_\mathrm{in}(t)$ (Crank-Nicolson)")
ax.semilogy(ts, Pin[fit][0] * np.exp(-res_s["Gamma"] * (ts - ts[fit][0])), "k--", lw=1, label=r"$e^{-\Gamma t}$ with pole $\Gamma$")
ax.set_xlabel("t"); ax.set_ylabel("probability inside the structure"); ax.legend(fontsize=8)
ax.set_title("Time domain: decay of the quasi-bound state")

ax = axs[1, 1]
ax.plot(U_list, J / J.max(), "o-", ms=3)
ax.axvspan(2 * (res_s["E_r"] - EF), 2 * res_s["E_r"], color="C1", alpha=0.15, label=r"$2(E_r-E_F)<U<2E_r$")
ax.set_xlabel("bias U"); ax.set_ylabel("current density J (normalized)"); ax.legend(fontsize=8)
ax.set_title(f"Resonant-tunneling diode: NDR, peak-to-valley {PVR:.0f}")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(bL=0.5, bR=0.5, w=2.0):
    ed, va = double_barrier(bL, bR, w)
    r_ = analyse_resonance(ed, va, 0.05, min(np.pi**2 / (2 * w**2) * 1.2, 4.0))
    print(f"b_L = {bL}, b_R = {bR}, w = {w}: E_r = {r_['E_r']:.5f}, Gamma = {r_['Gamma']:.3e}, T_peak = {r_['Tpk']:.4f}, lifetime 1/Gamma = {1 / r_['Gamma']:.1f}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, bL=widgets.FloatSlider(value=0.5, min=0.3, max=1.0, step=0.05), bR=widgets.FloatSlider(value=0.5, min=0.3, max=1.0, step=0.05),
                     w=widgets.FloatSlider(value=2.0, min=1.5, max=3.0, step=0.1))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: a biased double barrier in real units

Transmission through a GaAs/AlGaAs double barrier with an applied voltage (linear potential drop). Parameters: the two barrier thicknesses, the well width, the barrier height and the voltage.

**Experiments:** (1) Without voltage, make the barriers unequal. How does the peak transmission change? (2) Apply a voltage to *symmetric* barriers: the resonance shifts down, but why does its peak fall below 1? (3) Restore the peak by changing one barrier. Which one, and by how much? This is the design rule for a real diode.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
def lab_biased_diode(left_nm=3.0, right_nm=3.0, well_nm=5.0, height_meV=300, volt=0.1):
    c2 = 2 * 0.067 * 9.1093837e-31 * 1.602176634e-22 / 1.054571817e-34**2 * 1e-18       # 2m*/hbar^2 in 1/(meV nm^2)
    total = left_nm + well_nm + right_nm; n = 260; h = total / n; mid = (np.arange(n) + 0.5) * h; bias = 1000 * volt
    v = np.where((mid < left_nm) | (mid > left_nm + well_nm), height_meV, 0.0) - bias * mid / total
    def trans(e):
        a, b, c, d = np.ones_like(e, complex), np.zeros_like(e, complex), np.zeros_like(e, complex), np.ones_like(e, complex)
        for vj in v:
            q = np.sqrt(c2 * (e - vj) + 0j) + 1e-12; co, si = np.cos(q * h), np.sin(q * h)
            a, b, c, d = co * a + si / q * c, co * b + si / q * d, -q * si * a + co * c, -q * si * b + co * d
        k1, k2 = np.sqrt(c2 * e), np.sqrt(c2 * (e + bias))
        return 4 * k1 * k2 / np.abs(1j * k2 * a + 1j * k1 * d + k1 * k2 * b - c) ** 2
    e = np.linspace(0.5, 1.2 * height_meV, 900); t = trans(e); inner = np.where((t[1:-1] > t[:-2]) & (t[1:-1] > t[2:]))[0] + 1
    if len(inner):                                                          # refine the lowest peak
        lo, hi = e[inner[0] - 1], e[inner[0] + 1]
        for _ in range(8):
            g = np.linspace(lo, hi, 41); j = int(np.clip(np.argmax(trans(g)), 1, 39)); lo, hi = g[j - 1], g[j + 1]
        e_pk = (lo + hi) / 2; t_pk = trans(np.array([e_pk]))[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(np.r_[-4, 0, mid, total, total + 4], np.r_[0, 0, v, -bias, -bias], "k"); ax[0].set(xlabel="$z$ (nm)", ylabel="$E$ (meV)", title="band edge")
    ax[1].semilogy(e, t); ax[1].set(xlabel="energy above the emitter band edge (meV)", ylabel="$T$", ylim=(1e-8, 2))
    if len(inner):
        ax[0].axhline(e_pk, color="C3", lw=0.8); ax[1].plot(e_pk, t_pk, "ro")
        print(f"lowest resonance at {e_pk:.2f} meV with peak transmission {t_pk:.3f}")
    else:
        print("no resonance above the emitter band edge")
    plt.tight_layout(); plt.show()

try:
    import ipywidgets as widgets
    widgets.interact(lab_biased_diode, left_nm=widgets.FloatSlider(value=3.0, min=1.0, max=6.0, step=0.1, continuous_update=False),
                     right_nm=widgets.FloatSlider(value=3.0, min=1.0, max=6.0, step=0.1, continuous_update=False),
                     well_nm=widgets.FloatSlider(value=5.0, min=2.0, max=12.0, step=0.25, continuous_update=False),
                     height_meV=widgets.IntSlider(value=300, min=100, max=1000, step=10, continuous_update=False),
                     volt=widgets.FloatSlider(value=0.1, min=0.0, max=0.5, step=0.01, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_biased_diode()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**One object, many faces.** The pole of $S$ fixes the transmission line shape, the time delay, the extra density of states and the decay law. Measuring any one of them predicts the others.
This is why particle physicists can quote a lifetime from a line width, and why spectroscopists infer a state's decay from its line.

**Symmetric structures transmit perfectly.** At resonance, waves reflected from the two barriers interfere destructively. This cancellation is complete only when the two leakage rates match, $\Gamma_L=\Gamma_R$.
Opaque barriers make the resonance narrower, not lower. The asymmetric case shows the limit: the slower barrier is the bottleneck.

**From resonance to device.** In the diode the bias drags the resonance through the occupied band of emitter electrons. Current flows only while the resonance is inside the band, and collapses once it
falls below the conduction-band edge. The resulting negative differential resistance needs no inelastic process: it is pure coherent tunneling. Real devices add scattering, charge build-up in the well
and temperature, which reduce the peak-to-valley ratio from the ideal value found here.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: the current of a resonant-tunnelling diode, in amperes

**Problem.** A circuit designer needs numbers: at which voltage does an Al$_{0.3}$Ga$_{0.7}$As/GaAs diode (barriers 3 nm, well 5 nm) reach its peak current, how large is the current density, and does the negative differential resistance survive at room temperature?

**Method.** §5.5 used dimensionless units at $T=0$. Here we use SI units and a finite temperature (Tsu–Esaki formula):
$$J(U)=\frac{e\,m^*k_BT}{2\pi^2\hbar^3}\int_0^\infty T(E,U)\,\ln\!\frac{1+e^{(E_F-E)/k_BT}}{1+e^{(E_F-E-eU)/k_BT}}\,dE ,$$
with $m^*=0.067\,m_e$, barrier height 0.25 eV and $E_F=50$ meV in the contacts (kept fixed for both temperatures). The voltage drops linearly across the structure. The model is fully coherent: it contains no phonons, no space charge and no resistance of the contacts.
""")

code(r'''
from scipy import constants as SI

m_dev, V_dev, EF_dev = 0.067 * SI.m_e, 0.25, 0.050                          # kg, eV, eV
c2_dev = 2 * m_dev * SI.e / SI.hbar**2 * 1e-18                              # 1/(eV nm^2)
b_dev, w_dev, n_dev = 3.0, 5.0, 220
h_dev = (2 * b_dev + w_dev) / n_dev; z_dev = (np.arange(n_dev) + 0.5) * h_dev
E_dev = np.linspace(1e-4, 0.45, 2400)                                       # eV; the resonance is a few meV wide

def T_biased(U):
    v = np.where((z_dev < b_dev) | (z_dev > b_dev + w_dev), V_dev, 0.0) - U * z_dev / (2 * b_dev + w_dev)
    a, b, c, d = (np.ones_like(E_dev, complex), np.zeros_like(E_dev, complex), np.zeros_like(E_dev, complex), np.ones_like(E_dev, complex))
    for vj in v:
        q = np.sqrt(c2_dev * (E_dev - vj) + 0j) + 1e-12; co, si = np.cos(q * h_dev), np.sin(q * h_dev)
        a, b, c, d = co * a + si / q * c, co * b + si / q * d, -q * si * a + co * c, -q * si * b + co * d
    k1, k2 = np.sqrt(c2_dev * E_dev), np.sqrt(c2_dev * (E_dev + U))
    return 4 * k1 * k2 / np.abs(1j * k2 * a + 1j * k1 * d + k1 * k2 * b - c) ** 2

def tsu_esaki(TE, U, temp):
    kT = SI.k * temp / SI.e                                                 # eV
    supply = np.logaddexp(0, (EF_dev - E_dev) / kT) - np.logaddexp(0, (EF_dev - E_dev - U) / kT)
    return SI.e * m_dev * (kT * SI.e) / (2 * np.pi**2 * SI.hbar**3) * np.trapezoid(TE * supply, E_dev * SI.e) * 1e-4      # A/cm^2

U_dev = np.linspace(0, 0.36, 61)
TE_all = [T_biased(U) for U in U_dev]
E_res0 = E_dev[np.argmax(np.where(E_dev < 0.15, TE_all[0], 0))]
print(f"resonance without voltage: {E_res0 * 1e3:.1f} meV; simple estimate of the peak voltage 2 E_r/e = {2 * E_res0:.3f} V")
rtd_out = {}
plt.figure(figsize=(7.5, 3.8))
for temp in (77, 300):
    J_dev = np.array([tsu_esaki(TE, U, temp) for TE, U in zip(TE_all, U_dev)])
    i_pk = next(i for i in range(1, len(J_dev) - 1) if J_dev[i] > J_dev[i - 1] and J_dev[i] > J_dev[i + 1]); i_val = i_pk + np.argmin(J_dev[i_pk:])
    rtd_out[temp] = (U_dev[i_pk], J_dev[i_pk], J_dev[i_pk] / J_dev[i_val])
    plt.plot(U_dev, J_dev / 1e3, label=f"{temp} K")
    print(f"{temp:3d} K: peak at {U_dev[i_pk]:.3f} V, J = {J_dev[i_pk] / 1e3:.1f} kA/cm^2, peak-to-valley ratio {rtd_out[temp][2]:.1f}; a 1 um^2 device carries {J_dev[i_pk] * 1e-8 * 1e3:.2f} mA")
plt.xlabel("voltage across the structure (V)"); plt.ylabel("current density (kA/cm$^2$)"); plt.legend(); plt.tight_layout(); plt.show()
''')

md(r"""
**Conclusion.** The coherent model predicts a peak near 0.12 V with a current density of order $2\times10^5$ A/cm$^2$, that is, about 2 mA for a 1 µm$^2$ device. The peak lies below the estimate $2E_r/e=0.164$ V because the current is already largest when the resonance passes through the occupied states, before it reaches the band edge. Negative differential resistance survives at 300 K, but the peak-to-valley ratio falls from 11 to 4.4, since
hot electrons flow above the resonance. Treat the peak voltage as a *minimum*: in a real diode, part of the voltage drops across the contacts and depletion layers. The valley current is also underestimated, because scattering by phonons and rough interfaces opens additional paths. Measured ratios are therefore usually lower than the coherent prediction.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why must $S$ be unitary? What would a non-unitary $S$ mean physically?
2. Why does a symmetric double barrier transmit perfectly at resonance, however thick the barriers?
3. What does the phase jump of $2\pi$ across a resonance count?

### B. Guided mathematical exercises
4. Show that unitarity implies $|r|=|r'|$ and $|t|^2\frac{k_R}{k_L}=|t'|^2\frac{k_L}{k_R}$ when the leads differ.
5. Derive $T_\text{max}=4\Gamma_L\Gamma_R/\Gamma^2$ from a Fabry–Pérot sum over multiple reflections inside the well.
6. Show that $\mathrm{tr}\,Q(E_r)=4\hbar/\Gamma$ for a Breit–Wigner resonance.

### C. Programming exercises
7. Extend `analyse_resonance` to fit a Fano profile $T\propto\frac{(q\Gamma/2+E-E_r)^2}{(E-E_r)^2+\Gamma^2/4}$, and apply it to the broad second resonance.
8. Add a temperature to the diode via Fermi functions, and plot the peak-to-valley ratio against $k_BT$.

### D. Numerical investigation
9. Map the poles in the complex plane for $w\in[1,4]$. When do new resonances appear?
10. Determine how the width of the first resonance changes with bias $U$ in the diode. Why does it grow?

### E. Independent problem
11. **GaAs/AlGaAs diode.** Use $m^*=0.067m_e$, a barrier height of 0.3 eV, 2 nm barriers and a 5 nm well. Compute the resonance energy and width in meV and the lifetime in ps, and estimate the peak bias of the diode.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.2–5.4 for $w=3$ (two resonances below $V_0/2$). Check that each resonance gives an independent decay rate.

### Level 2 — Independent investigation: asymmetric widths in the time domain
Propagate a trapped state in the asymmetric structure, and measure separately the probability current leaving to the left and to the right. Verify that the branching ratio equals $\Gamma_L/\Gamma_R$.

### Level 3 — Research question: superlattices and miniband formation
*Hypothesis:* "In a chain of $N$ identical wells separated by identical barriers, the single resonance splits into $N$ transmission peaks that fill a miniband. As $N\to\infty$ its edges converge to the band edges of the Kronig–Penney model (QM-08),
and the minimal resonance width scales as $N^{-3}$ near the band edges."

Use the vectorized transfer matrices to compute $T(E)$ and the S-matrix poles for $N=2,\dots,30$. Compare with the Kronig–Penney dispersion $\cos(kd)=\frac12\mathrm{tr}\,\mathsf M_\text{cell}$, and test the scaling of the widths.
""")

md(r"""
## 11. References

### Foundational
1. G. Breit and E. Wigner, "Capture of slow neutrons", *Phys. Rev.* **49**, 519 (1936).
2. E. P. Wigner, "Lower limit for the energy derivative of the scattering phase shift", *Phys. Rev.* **98**, 145 (1955).
3. F. T. Smith, "Lifetime matrix in collision theory", *Phys. Rev.* **118**, 349 (1960).
4. R. Tsu and L. Esaki, "Tunneling in a finite superlattice", *Appl. Phys. Lett.* **22**, 562 (1973).
5. L. L. Chang, L. Esaki and R. Tsu, "Resonant tunneling in semiconductor double barriers", *Appl. Phys. Lett.* **24**, 593 (1974).
6. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 3rd ed., Cambridge University Press (2020), ch. 6.

### Further reading (optional)
7. S. Datta, *Electronic Transport in Mesoscopic Systems*, Cambridge University Press (1995), ch. 3 and 6.
8. J. R. Taylor, *Scattering Theory*, Dover (2006), ch. 13 (resonances, time delay).
""")

self_test_cell(B, r'''
checks["real problem: RTD in SI units (peak below 2E_r/e, NDR at 77 K and 300 K, weaker at 300 K)"] = 0.7 * 2 * E_res0 < rtd_out[77][0] <= 2 * E_res0 * 1.1 and rtd_out[77][2] > rtd_out[300][2] > 1  # added: real-world
checks["SymPy: Lorentzian phase integral 2 pi, T_max formula"] = sym_ok
checks["S unitary (symmetric, asymmetric, biased)"] = unit_dev < 1e-11 and unit_dev_a < 1e-11 and unit_dev_b < 1e-11
checks["S symmetric (reciprocity)"] = sym_dev < 1e-11
checks["Breit-Wigner fit and time delay agree with pole"] = fit_ok
checks["one state per resonance (phase jump ~ 2 pi)"] = 0.95 < res_s["jump"] < 1.2
checks["partial widths predict asymmetric Gamma and T_max; Gamma ~ exp(-2 kappa b)"] = asym_ok
checks["CN decay rate equals pole width (TD-04 recomputed)"] = decay_ok
checks["resonant-tunneling diode shows NDR in predicted window"] = rtd_ok
''')

OUTPUT = B.save("notebooks/06_quantum_scattering/SC-02_resonant_tunneling.ipynb")
