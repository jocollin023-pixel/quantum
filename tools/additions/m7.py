"""Additions for Module 7 (ADV-01 ... ADV-06)."""
from common import WIDGET_NOTE, widget_block
ADDS = {}

ADDS["adv01"] = dict(
    lab_title="transmission of many disordered samples",
    lab_md=r"""
An ensemble of disordered chains (hopping $t=1$, site energies uniform in $[-W/2,W/2]$) between perfect leads. The transmission is calculated exactly for every sample. Parameters: $W$, chain length, energy and number of samples.

**Experiments:** (1) For $W=1$, find the length at which the *typical* transmission $e^{\langle\ln T\rangle}$ drops below $1/e$. (2) Compare the mean and the typical transmission of long chains. Why do they differ so much? (3) Move the energy towards the band edge $|E|=2$: what happens to the localization length? (4) Watch the histogram of $\ln T$ change from a peak at 0 to a broad Gaussian.
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_disordered_samples(disorder=1.0, length=100, energy=0.5, samples=400):
    rng = np.random.default_rng(0); k = np.arccos(-energy / 2)       # E = -2 cos k
    ph = np.exp(1j * k); p1, p2 = np.ones(samples, complex), np.full(samples, ph)                 # psi_n and psi_{n+1} of the outgoing wave
    log_scale = np.zeros(samples); lengths, typical, mean = [], [], []
    for j in range(1, length + 1):
        p1, p2 = (disorder * (rng.random(samples) - 0.5) - energy) * p1 - p2, p1                  # psi_{n-1} from psi_n and psi_{n+1}
        if j % max(length // 40, 1) == 0 or j == length:
            ln_t = -2 * np.log(np.abs((p2 - p1 / ph) / (ph - 1 / ph))) - 2 * log_scale            # amplitude of the incoming wave
            lengths.append(j); typical.append(np.exp(ln_t.mean())); mean.append(np.exp(ln_t).mean())
        s = np.abs(p1) + np.abs(p2); p1, p2 = p1 / s, p2 / s; log_scale += np.log(s)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].semilogy(lengths, mean, label="mean $\\langle T\\rangle$"); ax[0].semilogy(lengths, typical, label="typical $e^{\\langle\\ln T\\rangle}$")
    ax[0].set(xlabel="length", ylabel="transmission"); ax[0].legend()
    ax[1].hist(ln_t, bins=40, color="C1"); ax[1].set(xlabel="$\\ln T$", ylabel="samples", title=f"length {length}"); plt.tight_layout(); plt.show()
    born = disorder**2 / (12 * (4 - energy**2))
    print(f"-<ln T>/L = {-ln_t.mean() / length:.5f}, weak-disorder theory {born:.5f}; mean/typical = {mean[-1] / typical[-1]:.3g}")
''' + widget_block("lab_disordered_samples", disorder=(1.0, 0.1, 6.0, 0.1), length=(100, 10, 600, 10), energy=(0.5, -1.9, 1.9, 0.05), samples=(400, 50, 2000, 50)),
    rw_title="does Ohm's law hold in a nanowire?",
    rw_md=r"""
**Problem.** An InAs nanowire ($m^*=0.023\,m_e$) with a single occupied subband has a Fermi energy of 20 meV and a mobility of 10 000 cm$^2$/Vs. A classical engineer predicts a resistance proportional to the length. What does quantum mechanics predict for a wire of 0.1–1 µm at a temperature low enough for coherent transport?

**Model.** Discretize the wire with step $a=5$ nm, so $t=\hbar^2/2m^*a^2$. The mobility fixes the scattering time $\tau=\mu m^*/e$. In one dimension only backscattering relaxes the current, and the backscattering length is $\ell_b=2v_F\tau$. In the Born approximation, site disorder of width $W$ gives
$$\frac{a}{\ell_b}=\frac{W^2}{48\,t^2\sin^2ka},$$
which determines $W$. The Landauer formula with two spin directions gives $R=\dfrac{h}{2e^2}\dfrac1T$. If the scatterers act *incoherently*, probabilities add up to Ohm's law plus a contact resistance, $R=\dfrac{h}{2e^2}(1+L/\ell_b)$.
""",
    rw_code=r'''
from scipy import constants as SI

m_wire, EF_wire, mob, a_wire = 0.023 * SI.m_e, 0.020 * SI.e, 1.0, 5e-9     # kg, J, m^2/Vs, m
t_wire = SI.hbar**2 / (2 * m_wire * a_wire**2)
tau_wire = mob * m_wire / SI.e
ka_wire = np.arccos(1 - EF_wire / (2 * t_wire))                             # E_F measured from the band bottom
v_wire = 2 * t_wire * a_wire * np.sin(ka_wire) / SI.hbar
ell_b = 2 * v_wire * tau_wire
W_wire = np.sqrt(48 * a_wire / ell_b) * np.sin(ka_wire)                     # in units of t
R_q = SI.h / (2 * SI.e**2)
print(f"t = {t_wire / SI.e * 1e3:.1f} meV, tau = {tau_wire * 1e12:.3f} ps, v_F = {v_wire:.3g} m/s, backscattering length {ell_b * 1e9:.0f} nm, W = {W_wire * t_wire / SI.e * 1e3:.1f} meV")

def wire_lnT(W, ka, n_sites, n_samples, seed, record):
    """ln T for an ensemble of wires; returns an array (len(record), n_samples)."""
    rng = np.random.default_rng(seed); ph = np.exp(1j * ka); E_t = -2 * np.cos(ka)
    p1, p2 = np.ones(n_samples, complex), np.full(n_samples, ph)            # psi_n and psi_{n+1} of the outgoing wave
    logs, out = np.zeros(n_samples), []
    for j in range(1, n_sites + 1):
        p1, p2 = (W * (rng.random(n_samples) - 0.5) - E_t) * p1 - p2, p1    # psi_{n-1} from psi_n and psi_{n+1}
        if j in record:
            inc = np.abs((p2 - p1 / ph) / (ph - 1 / ph)) ** 2               # amplitude of the incoming wave
            out.append(-np.log(inc) - 2 * logs)
        s_ = np.abs(p1) + np.abs(p2); p1, p2 = p1 / s_, p2 / s_; logs += np.log(s_)
    return np.array(out)

L_um = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 1.0]); rec_wire = np.rint(L_um * 1e-6 / a_wire).astype(int)
lnT_w = wire_lnT(W_wire, ka_wire, rec_wire[-1], 20000, 11, set(rec_wire))
assert lnT_w.max() < 1e-9 and np.abs(wire_lnT(0.0, ka_wire, 50, 3, 0, {50})).max() < 1e-10            # T <= 1; perfect wire: T = 1
R_typ = R_q * np.exp(-lnT_w.mean(1)); R_ohm = R_q * (1 + L_um * 1e-6 / ell_b)
slope_w = -np.polyfit(L_um * 1e-6, lnT_w.mean(1), 1)[0] * ell_b
print("length (um)   Ohm + contact (kOhm)   coherent, typical (kOhm)   10%...90% of the samples (kOhm)")
for i_w, lum in enumerate(L_um):
    q10, q90 = R_q * np.exp(-np.quantile(lnT_w[i_w], [0.9, 0.1])) / 1e3
    print(f"{lum:9.1f}   {R_ohm[i_w] / 1e3:20.1f}   {R_typ[i_w] / 1e3:24.1f}   {q10:14.1f} ... {q90:.0f}")
print(f"-d<ln T>/dL times the backscattering length = {slope_w:.3f} (weak-disorder theory: 1)")
''',
    rw_md2=r"""
**Conclusion.** For wires shorter than the backscattering length (139 nm) the two pictures nearly agree. For longer ones Ohm's law fails badly: at 1 µm the engineer expects 0.1 MΩ, while the typical coherent wire has about 19 MΩ, because the resistance grows *exponentially* with length. The samples also differ from each other by orders of magnitude, so a single measurement says little about "the" resistance of such a wire.
In a real experiment, phonons and electron–electron scattering destroy the phase after a length $L_\varphi$, which grows as the wire is cooled. If $L_\varphi<\ell_b$, the incoherent formula applies and Ohm's law returns. A wire that becomes *more* resistive on cooling, with large fluctuations from sample to sample, therefore shows localization. With several occupied subbands the localization length is longer, roughly in proportion to their number.
""",
    checks=['checks["real problem: nanowire localization, <ln T> = -L/l_b within 8%"] = abs(slope_w - 1) < 0.08 and R_typ[-1] > 5 * R_ohm[-1]'])

ADDS["adv02"] = dict(
    lab_title="edge states under your control",
    lab_md=r"""
An open SSH chain with intracell hopping $v$, intercell hopping $w$, random bond disorder and a staggered on-site energy $\pm m$. The two states closest to zero energy are drawn. Parameters: $v$, $w$, number of cells, bond disorder and $m$.

**Experiments:** (1) Move $v$ through $w$: when do the zero modes appear? (2) In the topological phase, shorten the chain. How does the splitting depend on the length? (3) Add bond disorder, then the staggered energy. Which one moves the edge states away from zero, and which symmetry explains this?
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_ssh(v=0.5, w=1.0, cells=20, bond_disorder=0.0, stagger=0.0):
    from scipy.linalg import eigh_tridiagonal
    noise = np.random.default_rng(1).uniform(-0.5, 0.5, 2 * cells - 1)
    def chain(vv):
        hop = np.where(np.arange(2 * cells - 1) % 2 == 0, vv, w) + bond_disorder * noise
        return eigh_tridiagonal(stagger * (-1.0) ** np.arange(2 * cells), hop)
    vs = np.linspace(0, 2, 60); spec = np.array([chain(x)[0] for x in vs]); e, u = chain(v)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(vs, spec, color="C0", lw=0.6); ax[0].axvline(v, color="r", lw=0.8); ax[0].axvline(w, color="k", ls=":")
    ax[0].set(xlabel="$v$ (dotted: $v=w$)", ylabel="$E$", title="spectrum of the open chain")
    for i, c in zip(np.argsort(np.abs(e))[:2], ("C1", "C2")):
        ax[1].plot(u[:, i] ** 2, "o-", ms=3, lw=0.8, color=c, label=f"$E={e[i]:.2e}$")
    ax[1].set(xlabel="site", ylabel="$|\\psi|^2$", title="the two states nearest to $E=0$"); ax[1].legend(); plt.tight_layout(); plt.show()
    near = np.argsort(np.abs(e))[:2]; edge = np.sum(u[:4, near] ** 2) + np.sum(u[-4:, near] ** 2)
    print(f"bulk gap 2|v-w| = {2 * abs(v - w):.3f}; smallest |E| = {np.abs(e).min():.2e}; weight of the two states on the outer four sites at each end: {edge / 2:.3f}")
''' + widget_block("lab_ssh", v=(0.5, 0.0, 2.0, 0.05), w=(1.0, 0.1, 2.0, 0.05), cells=(20, 4, 60, 1), bond_disorder=(0.0, 0.0, 1.5, 0.05), stagger=(0.0, 0.0, 1.0, 0.05)),
    rw_title="solitons in polyacetylene",
    rw_md=r"""
**Problem.** The SSH model was invented for a plastic: *trans*-polyacetylene, (CH)$_x$. Undoped, it is a semiconductor with an optical gap of about 1.4–1.8 eV. Light doping creates a new absorption band in the *middle* of the gap. Explain it, and compute the energy needed to create the defect.

**Model (Su, Schrieffer and Heeger, 1979).** The atom positions $u_n$ change the hopping: $t_{n,n+1}=t_0-\alpha(u_{n+1}-u_n)$, at the elastic cost $\tfrac K2\sum(u_{n+1}-u_n)^2$. The parameters are $t_0=2.5$ eV, $\alpha=4.1$ eV/Å and $K=21$ eV/Å$^2$.
1. Minimize the total energy of a perfectly dimerized ring, $u_n=(-1)^nu_0$. This gives $u_0$ and the gap.
2. A ring with an *odd* number of atoms must contain a domain wall, $u_n=(-1)^nu_0\tanh[(n-n_0)/\xi]$. Minimize over $\xi$.
3. The creation energy is the difference from a perfect chain of the same length (interpolated between even rings). The continuum theory predicts $2\Delta/\pi$, with $2\Delta$ the gap.
""",
    rw_code=r'''
from scipy.optimize import minimize_scalar

t0_pa, al_pa, K_pa = 2.5, 4.1, 21.0                                         # eV, eV/A, eV/A^2

def ring_energy(u_disp, full=False):
    """Total energy (eV) of a (CH) ring with displacements u_disp (A), one pi electron per atom."""
    nat = len(u_disp); du_ = np.roll(u_disp, -1) - u_disp; hop = t0_pa - al_pa * du_
    Hring = np.zeros((nat, nat)); idx = np.arange(nat)
    Hring[idx, (idx + 1) % nat] = -hop; Hring[(idx + 1) % nat, idx] = -hop
    occ = np.zeros(nat); occ[: nat // 2] = 2
    if nat % 2:
        occ[nat // 2] = 1                                                   # the unpaired electron of an odd ring
    if full:
        ev_, vec_ = np.linalg.eigh(Hring)
        return occ @ ev_ + K_pa / 2 * np.sum(du_**2), ev_, vec_
    return occ @ np.linalg.eigvalsh(Hring) + K_pa / 2 * np.sum(du_**2)

nat_e = 202                                                                 # N = 4n + 2: closed shell
dimer = lambda nat, u0: u0 * (-1.0) ** np.arange(nat)
opt_u = minimize_scalar(lambda q: ring_energy(dimer(nat_e, q)), bounds=(0.005, 0.1), method="bounded", options=dict(xatol=1e-7))
u0_pa = opt_u.x
ev_dim = ring_energy(dimer(nat_e, u0_pa), full=True)[1]
gap_pa = ev_dim[nat_e // 2] - ev_dim[nat_e // 2 - 1]
print(f"dimerization u0 = {u0_pa:.4f} A, gap = {gap_pa:.3f} eV (8 alpha u0 = {8 * al_pa * u0_pa:.3f} eV)")
print(f"energy gained by dimerization: {(ring_energy(np.zeros(nat_e)) - opt_u.fun) / nat_e * 1e3:.2f} meV per atom")

nat_o = nat_e - 1
wall = lambda xi: u0_pa * (-1.0) ** np.arange(nat_o) * np.tanh((np.arange(nat_o) - nat_o // 2) / xi)
opt_xi = minimize_scalar(lambda q: ring_energy(wall(q)), bounds=(1.0, 20.0), method="bounded", options=dict(xatol=1e-4))
xi_pa = opt_xi.x
e_perfect = opt_u.fun * nat_o / nat_e
E_soliton = opt_xi.fun - e_perfect
_, ev_sol, vec_sol = ring_energy(wall(xi_pa), full=True)
mid_pa = nat_o // 2; dens_pa = vec_sol[:, mid_pa] ** 2
odd_share = min(dens_pa[::2].sum(), dens_pa[1::2].sum())
print(f"soliton: half-width xi = {xi_pa:.2f} atoms, creation energy {E_soliton:.3f} eV (continuum theory 2 Delta/pi = {gap_pa / np.pi:.3f} eV)")
print(f"mid-gap level at {ev_sol[mid_pa]:+.4f} eV; neighbours at {ev_sol[mid_pa - 1]:+.3f} and {ev_sol[mid_pa + 1]:+.3f} eV; weight on the minority sublattice {odd_share:.1e}")
fig_pa, ax_pa = plt.subplots(1, 2, figsize=(11, 3.6)); site_pa = np.arange(nat_o) - mid_pa
ax_pa[0].plot(site_pa, (-1.0) ** np.arange(nat_o) * wall(xi_pa), label="$(-1)^nu_n$ (A)"); ax_pa[0].plot(site_pa, dens_pa, label="mid-gap state $|\\psi_n|^2$"); ax_pa[0].set(xlabel="atom", xlim=(-40, 40)); ax_pa[0].legend()
xi_scan = np.linspace(2, 16, 25); ax_pa[1].plot(xi_scan, [ring_energy(wall(q)) - e_perfect for q in xi_scan]); ax_pa[1].plot(xi_pa, E_soliton, "ro")
ax_pa[1].set(xlabel="wall half-width $\\xi$ (atoms)", ylabel="creation energy (eV)"); plt.tight_layout(); plt.show()
''',
    rw_md2=r"""
**Conclusion.** The dimerization ($u_0=0.04$ Å) opens a gap of 1.31 eV, at the lower end of the measured range. A domain wall between the two dimerization patterns costs only 0.41 eV, less than half of the gap: it is cheaper to create a soliton than to put an extra electron into the conduction band. Dopant electrons or holes therefore enter solitons, whose level lies exactly in the middle of the gap, and this produces the mid-gap absorption.
The state is spread over about 15 atoms and lives on one sublattice only, like the edge states of §5.3; it is the same topological zero mode, bound to a wall instead of an end. A neutral soliton has spin ½ but no charge, and a charged one has charge $\pm e$ but no spin. The model neglects electron–electron repulsion and the coupling between chains, which change the numbers but not this counting.
""",
    checks=['checks["real problem: polyacetylene soliton (mid-gap level, one sublattice, energy near 2 Delta/pi)"] = abs(ev_sol[mid_pa]) < 0.01 and odd_share < 1e-3 and abs(E_soliton / (gap_pa / np.pi) - 1) < 0.1 and 5 < xi_pa < 10'])

ADDS["adv03"] = dict(
    lab_title="a spin on a loop: dynamical and geometric phase",
    lab_md=r"""
A spin-½ follows a field of strength $B$ whose direction goes once around a cone with opening angle $\theta$ in the time $T$; the cone can be deformed to an ellipse-like loop, $\theta(\varphi)=\theta+\epsilon\cos2\varphi$. The Schrödinger equation is solved numerically. Parameters: $\theta$, $\epsilon$, $B$ and $T$.

**Experiments:** (1) Make the loop slow: which part of the total phase grows with $T$, and which part does not? (2) At fixed $T$, lower $B$ until the spin no longer returns to its initial state. Which product controls this? (3) Deform the loop. Is the geometric phase still half of the solid angle?
""" + WIDGET_NOTE,
    lab_code=r'''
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
''' + widget_block("lab_spin_loop", theta=(1.0, 0.1, 2.8, 0.05), deform=(0.0, 0.0, 0.3, 0.02), field=(5.0, 0.5, 10.0, 0.25), duration=(60.0, 5.0, 150.0, 5.0)),
    rw_title="a quantum gate made of geometry",
    rw_md=r"""
**Problem.** The control field of a qubit drifts slowly by about 1 % during a day. A phase gate based on the *dynamical* phase then makes errors. Can a gate based on the *geometric* phase avoid them, and how fast can such a gate be? Leek et al. (*Science* **318**, 1889, 2007) did this experiment with a superconducting qubit.

**Method.** The effective field has the strength $\Omega/2\pi=50$ MHz and is tilted by $\theta=\arccos\tfrac34=41.4^\circ$. Its direction is moved once around the cone in a time $T$. A spin echo removes the dynamical phase: loop forwards, exchange the two states (ideal $\pi$ pulse), loop backwards. The dynamical phases cancel, and the geometric phases, which depend on the *direction* of the loop, add up. The adiabatic prediction for the relative phase is
$$\Phi=2\,\Omega_s=4\pi(1-\cos\theta)=\pi ,$$
that is, a $Z$ gate.
A uniformly rotating field can be solved exactly in the co-rotating frame, so there is no time-step error.
""",
    rw_code=r'''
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
''',
    rw_md2=r"""
**Conclusion.** The echo gate reaches the geometric value $\Phi=\pi$ with an error that falls as $1/T^2$: 0.08 rad for loops of 100 ns and 0.003 rad for 500 ns. A 1 % drift of the field strength changes the dynamical phase by 1.6 rad, which would ruin a dynamical gate of this length, but the geometric gate by less than $10^{-4}$ rad. The immunity has a price and a limit. The gate must be slow compared with $2\pi/\Omega=20$ ns, and the qubit
must stay coherent during both loops. Moreover, only errors of the field *strength* cancel: an error of 0.5° in the tilt angle changes the solid angle and shifts the phase by 0.07 rad. A geometric gate is robust against noise that preserves the enclosed area, not against every kind of noise.
""",
    checks=['checks["real problem: geometric gate reaches 4 pi (1 - cos theta) and ignores a drift of the field strength"] = err_T[2000] < 0.05 and err_T[2000] < err_T[200] and drift_echo < drift_dyn / 20'])

ADDS["adv04"] = dict(
    lab_title="a topological ribbon",
    lab_md=r"""
A ribbon of the Qi–Wu–Zhang model $\mathbf d=(A\sin k_x,A\sin k_y,u+\cos k_x+\cos k_y)$, periodic in $x$ and with $N_y$ rows. States are coloured by their position (red: lower edge, blue: upper edge). Parameters: $u$, the velocity $A$, the width, and a potential $V_e$ applied to the lower edge row.

**Experiments:** (1) Cross $u=0$ and $u=\pm2$: what happens to the edge states and the Chern number? (2) Make the ribbon narrow until the edge states open a gap. (3) Apply a strong edge potential. The edge band changes its shape, but can you *remove* it from the gap? (4) Reduce $A$: does the topology change?
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_ribbon(u=-1.0, velocity=1.0, rows=20, edge_potential=0.0):
    sx, sy, sz = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])
    ks = np.linspace(-np.pi, np.pi, 61); hop = sz / 2 + velocity * sy / 2j; s_up = np.diag(np.ones(rows - 1), 1)
    y = np.repeat(np.arange(rows), 2) / (rows - 1) * 2 - 1; pot = np.zeros(2 * rows); pot[:2] = edge_potential
    base = np.kron(s_up, hop); base = base + base.conj().T + np.diag(pot)
    h = base + np.array([np.kron(np.eye(rows), velocity * np.sin(k) * sx + (u + np.cos(k)) * sz) for k in ks])
    w, v = np.linalg.eigh(h); pos = np.einsum("kai,a->ki", np.abs(v) ** 2, y)
    q = 2 * np.pi * np.arange(40) / 40; kx, ky = np.meshgrid(q, q, indexing="ij")
    d = np.stack([velocity * np.sin(kx), velocity * np.sin(ky), u + np.cos(kx) + np.cos(ky)])
    _, vec = np.linalg.eigh(np.einsum("iab,ixy->xyab", np.array([sx, sy, sz]), d)); g = vec[..., 0]
    link = lambda ax: np.sum(g.conj() * np.roll(g, -1, ax), -1); ux, uy = link(0), link(1)
    flux = np.angle(ux * np.roll(uy, -1, 0) * np.conj(np.roll(ux, -1, 1)) * np.conj(uy)); gap = 2 * np.sqrt((d**2).sum(0)).min()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))
    sc = ax[0].scatter(np.repeat(ks, 2 * rows), w.ravel(), c=pos.ravel(), cmap="coolwarm_r", s=3, vmin=-1, vmax=1); fig.colorbar(sc, ax=ax[0], label="mean position (−1 lower, +1 upper edge)")
    ax[0].set(xlabel="$k_x$", ylabel="$E$", title="ribbon bands"); im = ax[1].pcolormesh(np.fft.fftshift(flux), cmap="RdBu", vmin=-np.abs(flux).max(), vmax=np.abs(flux).max())
    fig.colorbar(im, ax=ax[1]); ax[1].set(title="Berry flux per plaquette (centre: $k=0$)", xlabel="$k_y$ index", ylabel="$k_x$ index"); plt.tight_layout(); plt.show()
    print(f"Chern number of the lower band: {flux.sum() / 2 / np.pi:+.0f}" + ("  (gap nearly closed: not reliable)" if gap < 0.05 else "") + f"; smallest bulk gap on the grid {gap:.3f}")
''' + widget_block("lab_ribbon", u=(-1.0, -3.0, 3.0, 0.1), velocity=(1.0, 0.2, 2.0, 0.1), rows=(20, 4, 24, 1), edge_potential=(0.0, -3.0, 3.0, 0.1)),
    rw_title="a resistance standard without a magnet",
    rw_md=r"""
**Problem.** The quantum Hall effect defines the ohm in practice, but it needs a field of several tesla. A Chern insulator would give the resistance $h/e^2$ *without* a magnet. In thin films of magnetically doped (Bi,Sb)$_2$Te$_3$ this was observed in 2013, at 30 mK (Chang et al., *Science* **340**, 167). How cold must such a device be for an accuracy of one part per million, and why is the required temperature so low?

**Model.** We use the lattice model of §3 with realistic scales, $\mathbf d=(A\sin k_x,\,A\sin k_y,\,-m_0+2B(2-\cos k_x-\cos k_y))$ with $A=300$ meV, $B=150$ meV (lattice step 1 nm) and gap $2m_0$. At temperature $T$, with the Fermi level in the middle of the gap,
$$\sigma_{xy}=\frac{e^2}{h}\,\frac{1}{2\pi}\int d^2k\,\mathcal F_-(\mathbf k)\,[f(-|d|)-f(|d|)].$$
For a small gap, the curvature is concentrated in $|k|\lesssim m_0/A$. We therefore integrate with the substitution $k=\kappa\sinh y$, which places most points near $k=0$.
""",
    rw_code=r'''
from scipy import constants as SI
from scipy.optimize import brentq as brentq_hall
from scipy.special import expit

A_ti, B_ti = 300.0, 150.0                                                   # meV
R_K = SI.h / SI.e**2
gl_x, gl_w = np.polynomial.legendre.leggauss(160)

def hall_deviation(m0, T_K):
    """1 - |sigma_xy|/(e^2/h) for mass m0 (meV); returns also the zero-temperature value."""
    kap = m0 / A_ti; y_max = np.arcsinh(np.pi / kap)
    k = kap * np.sinh(y_max * gl_x); wk = gl_w * y_max * kap * np.cosh(y_max * gl_x)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    d1, d2, d3 = A_ti * np.sin(KX), A_ti * np.sin(KY), -m0 + 4 * B_ti * (np.sin(KX / 2) ** 2 + np.sin(KY / 2) ** 2)
    norm_d = np.sqrt(d1**2 + d2**2 + d3**2)
    # d . (dd/dkx x dd/dky) for this model
    trip_d = A_ti**2 * np.cos(KX) * np.cos(KY) * d3 - A_ti * np.cos(KY) * 2 * B_ti * np.sin(KX) * d1 - A_ti * np.cos(KX) * 2 * B_ti * np.sin(KY) * d2
    curv = trip_d / (2 * norm_d**3) * np.outer(wk, wk) / (2 * np.pi)
    lost = 2 * expit(-norm_d / (SI.k * T_K / SI.e * 1e3)) if T_K > 0 else np.zeros_like(norm_d)
    return np.abs(np.sum(curv * lost)), np.abs(np.sum(curv))

print(f"h/e^2 = {R_K:.3f} Ohm")
c_num = {m0: hall_deviation(m0, 0)[1] for m0 in (0.05, 0.5, 5.0, 25.0)}
print("integrated Chern number:", {2 * m0: round(float(c), 8) for m0, c in c_num.items()}, "(key: gap in meV)")
print("gap (meV)   T for 1 ppm (K)   T for 1 % (K)   gap/(k_B T) at 1 ppm")
T_ppm = {}
for m0 in c_num:
    kT0 = 2 * m0 / (SI.k / SI.e * 1e3)
    T_ppm[m0] = brentq_hall(lambda T: np.log(hall_deviation(m0, T)[0] / 1e-6), kT0 / 80, kT0 / 5)
    T_pc = brentq_hall(lambda T: np.log(hall_deviation(m0, T)[0] / 1e-2), kT0 / 80, kT0 / 2)
    print(f"{2 * m0:8.1f}   {T_ppm[m0]:15.4f}   {T_pc:13.4f}   {kT0 / T_ppm[m0]:15.1f}")
''',
    rw_md2=r"""
**Conclusion.** The integrated curvature is exactly 1 at zero temperature whatever the gap, and so the resistance is $h/e^2=25\,812.807$ Ω, independent of material parameters. At finite temperature, thermally excited carriers reduce $\sigma_{xy}$. An accuracy of 1 ppm needs $k_BT\lesssim E_\text{gap}/22$. An ideal magnetic gap of 10 meV would allow 5 K, but an *effective* gap of 0.1 meV requires about 50 mK. The very low temperatures needed in the first experiments
therefore point to an effective transport gap far below the ideal one, which is usually attributed to disorder in the doped films. The most useful improvement is a cleaner material with a larger gap, not a better refrigerator. The estimate leaves out the longitudinal conductance, which grows with the same activated law and is what experimenters monitor.
""",
    checks=['checks["real problem: Hall resistance h/e^2 = 25812.807 Ohm, Chern integral = 1, 1 ppm temperature scales with the gap"] = abs(R_K - 25812.807) < 0.001 and all(abs(c - 1) < 1e-5 for c in c_num.values()) and abs(T_ppm[5.0] / T_ppm[0.5] / 10 - 1) < 0.05'])

ADDS["adv05"] = dict(
    lab_title="sudden quenches of the Ising chain",
    lab_md=r"""
Start in the ground state of $H=-\sum\sigma^z_j\sigma^z_{j+1}-h_i\sum\sigma^x_j$ and switch the field suddenly to $h_f$. The free-fermion solution (§4.1) turns every pair $(k,-k)$ into a precessing two-level system. Parameters: $h_i$, $h_f$, chain length and observation time.

**Experiments:** (1) Quench within one phase and then across $h=1$. How do the excitation probabilities $p_k$ differ near $k=0$? (2) Observe long times in a short chain: when do revivals start? Compare the time with $N/2$ divided by the largest group velocity. (3) Which modes carry most of the energy after a quench from $h_i=3$ to $h_f=0.5$?
""" + WIDGET_NOTE,
    lab_code=r'''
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
''' + widget_block("lab_quench", h_start=(2.0, 0.0, 4.0, 0.05), h_end=(0.5, 0.0, 4.0, 0.05), length=(60, 8, 400, 2), t_max=(20.0, 1.0, 100.0, 1.0)),
    rw_title="how fast can a quantum annealer run?",
    rw_md=r"""
**Problem.** A quantum annealer solves optimization problems by slowly turning off a transverse field. The slowest point is a quantum phase transition, where the gap closes. For a chain of 2 000 superconducting qubits with a coupling $J/h=1$ GHz, how long must the ramp last so that less than one error (domain wall) is expected? Compare with a coherence time of tens of nanoseconds. Such an experiment was reported by King et al. (*Nature Physics* **18**, 1324, 2022).

**Method.** Ramp $h(t)/J=-t/\tau_Q$ from 5 to 0. Each pair $(k,-k)$ is a Landau–Zener problem (§4.1):
$$i\hbar\dot\psi_k=2J\left[(h/J-\cos k)\,\sigma^z+\sin k\,\sigma^x\right]\psi_k .$$
We integrate all modes with an exactly unitary midpoint propagator and count the domain walls at the end, $n=\frac1N\sum_kp_k$. The Kibble–Zurek law, with the exact prefactor of Dziarmaga (2005), is
$$n=\frac{1}{2\pi}\sqrt{\frac{\hbar}{2J\tau_Q}} .$$
The model has no noise and no disorder.
""",
    rw_code=r'''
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
''',
    rw_md2=r"""
**Conclusion.** The simulation confirms the exponent $-\tfrac12$ and the prefactor of the Kibble–Zurek law to better than 1 % for slow ramps. An error-free ramp of 2 000 qubits needs $\tau_Q\approx8$ µs, several hundred times longer than the assumed coherence time. A ramp with $\tau_Q=20$ ns stays coherent, but it leaves about 20 domain walls, one per 100 qubits. The scaling is unfavourable: since $n\propto\tau_Q^{-1/2}$, the ramp time grows with the *square* of the chain length.
Annealers thus work as approximate optimizers, or run longer than the coherence time and rely on relaxation. The good news is that the defect density is a quantitative test of quantum dynamics: coherent chains follow this law, and noise produces deviations at long times. The uniform chain is a benchmark, not a hard problem; in disordered problems the smallest gap can be much smaller.
""",
    checks=['checks["real problem: Kibble-Zurek defects (exponent -1/2, prefactor within 5%)"] = abs(slope_KZ + 0.5) < 0.02 and np.all(np.abs(n_def[3:] / n_KZ[3:] - 1) < 0.05) and dt_err < 1e-3'])

ADDS["adv06"] = dict(
    lab_title="magnetization and susceptibility of a spin ring",
    lab_md=r"""
Full diagonalization of the ring $H=\sum_j[1+(-1)^j\delta]\left(S^x_jS^x_{j+1}+S^y_jS^y_{j+1}+\Delta S^z_jS^z_{j+1}\right)-hS^z$ with $J=1$. Parameters: length, anisotropy $\Delta$, bond alternation $\delta$ and temperature.

**Experiments:** (1) At low temperature, count the magnetization steps and find the saturation field for $\Delta=1$. Does it depend on $N$? (2) Turn on the alternation: a plateau at $M=0$ appears. What does its width measure? (3) Set $\Delta=-1$ or below. What is the ground state now? (4) Raise the temperature until the steps disappear. Which energy scale controls this?
""" + WIDGET_NOTE,
    lab_code=r'''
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
''' + widget_block("lab_spin_ring", sites=[8, 4, 6, 10], anisotropy=(1.0, -2.0, 3.0, 0.1), alternation=(0.0, 0.0, 0.9, 0.05), temperature=(0.1, 0.02, 2.0, 0.02)),
    rw_title="a copper salt that is a Heisenberg chain",
    rw_md=r"""
**Problem.** In copper pyrazine dinitrate, Cu(C$_4$H$_4$N$_2$)(NO$_3$)$_2$, the Cu$^{2+}$ ions form nearly ideal spin-½ chains. Neutron scattering gives $J=0.90$ meV, and $g=2.13$ along the relevant direction (Hammar et al., *Phys. Rev. B* **59**, 1008, 1999). You plan an experiment: which magnet is needed to polarize the crystal completely, and at which temperature does the susceptibility have its maximum?

**Theory.** Above the saturation field all spins are parallel. One flipped spin (magnon, §4.2) costs $g\mu_BB-J(1-\cos k)$, which vanishes first at $k=\pi$, so $g\mu_BB_s=2J$ *exactly*, for any even ring. For the susceptibility we diagonalize rings with 6–12 spins at zero field. Even and odd effects are small at $k_BT\gtrsim0.5J$, so the maximum converges quickly to the Bonner–Fisher value of the infinite chain, $k_BT_\text{max}=0.641J$.
""",
    rw_code=r'''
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
''',
    rw_md2=r"""
**Conclusion.** A field of 14.6 T saturates the magnetization, so a standard superconducting laboratory magnet is sufficient. This is unusual, and it explains why the compound is a popular model system: typical copper oxides have $J/k_B$ of more than 1 000 K and would need fields of more than a thousand tesla. The susceptibility maximum should appear at 6.7 K, and measuring it gives an independent value of $J$.
The temperature matters as much as the field. At 5 K the magnetization at $B_s$ is only 69 % of its maximum, so the experiment should run well below 1 K to see the sharp approach to saturation. The steps in the coldest curve are a finite-size effect of the ring with 12 spins; an infinite chain has a smooth curve with infinite slope at $B_s$ for $T\to0$.
""",
    checks=['checks["real problem: Heisenberg chain compound (B_s = 2J/g mu_B exactly, T_max near 0.641 J)"] = all(abs(v - 2) < 1e-10 for v in h_sat.values()) and abs(T_peak[12] - 0.641) < 0.02 and abs(B_sat - 14.6) < 0.1'])
