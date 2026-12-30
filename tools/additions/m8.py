"""Additions for Module 8 (ADV-07, ADV-08)."""
from common import WIDGET_NOTE, widget_block
ADDS = {}

ADDS["adv07"] = dict(
    lab_title="a driven atom with every kind of noise",
    lab_md=r"""
Lindblad dynamics of a two-level atom, started in the ground state: drive $\Omega$, detuning $\Delta$, spontaneous emission (rate $\gamma=1$) enhanced by $\bar n$ thermal photons, and pure dephasing $\gamma_\phi$. The Liouvillian is a $4\times4$ matrix, so the evolution and the steady state are exact.

**Experiments:** (1) Increase $\Omega$ from 0.2 to 6: when do damped Rabi oscillations appear? (2) Can the steady-state excited population exceed ½? Try all parameters. (3) Compare dephasing with emission: which one destroys the coherence but leaves the populations alone when $\Omega=0$? (4) Set $\Omega=0$ and vary $\bar n$. Which temperature law do you find?
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_open_atom(rabi=3.0, detuning=0.0, n_thermal=0.0, dephasing=0.0, t_max=10.0):
    from scipy.linalg import expm
    sm = np.array([[0, 1], [0, 0]], complex); eye = np.eye(2); num = np.diag([0.0, 1.0])     # basis: ground, excited
    h = -detuning * num + rabi / 2 * (sm + sm.T); liou = -1j * (np.kron(h, eye) - np.kron(eye, h.T))
    for rate, op in ((1 + n_thermal, sm), (n_thermal, sm.T), (2 * dephasing, num.astype(complex))):
        dd = op.conj().T @ op; liou = liou + rate * (np.kron(op, op.conj()) - 0.5 * (np.kron(dd, eye) + np.kron(eye, dd.T)))
    ts = np.linspace(0, t_max, 400); step = expm(liou * (ts[1] - ts[0])); r = np.array([1, 0, 0, 0], complex); traj = [r]
    for _ in ts[1:]:
        r = step @ r; traj.append(r)
    traj = np.array(traj); a = np.vstack([liou, [1, 0, 0, 1]]); ss = np.linalg.lstsq(a, np.array([0, 0, 0, 0, 1], complex), rcond=None)[0]
    x, y, z = 2 * traj[:, 1].real, -2 * traj[:, 1].imag, np.real(traj[:, 0] - traj[:, 3])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9)); ax[0].plot(ts, traj[:, 3].real, label="excited population"); ax[0].plot(ts, np.abs(traj[:, 1]), label="|coherence|")
    ax[0].plot(ts, np.real(np.abs(traj) ** 2).sum(1), ":", color="gray", label="purity"); ax[0].axhline(ss[3].real, color="k", ls="--", lw=0.8); ax[0].set(xlabel="$\\gamma t$", ylim=(0, 1.03)); ax[0].legend(fontsize=8)
    c = np.linspace(0, 2 * np.pi, 200); ax[1].plot(np.cos(c), np.sin(c), "0.7"); ax[1].plot(np.hypot(x, y) * np.where(y >= 0, 1, -1), z); ax[1].plot(np.hypot(2 * ss[1].real, 2 * ss[1].imag) * (1 if ss[1].imag <= 0 else -1), (ss[0] - ss[3]).real, "ro")
    ax[1].set(aspect="equal", xlabel="transverse Bloch component (signed)", ylabel="$z$ (up: ground state)", title="path in the Bloch ball"); plt.tight_layout(); plt.show()
    print(f"steady state: excited population {ss[3].real:.4f}, coherence {abs(ss[1]):.4f}; slowest decay rate {np.sort(-np.linalg.eigvals(liou).real)[1]:.3f}")
''' + widget_block("lab_open_atom", rabi=(3.0, 0.0, 10.0, 0.1), detuning=(0.0, -10.0, 10.0, 0.1), n_thermal=(0.0, 0.0, 3.0, 0.1), dephasing=(0.0, 0.0, 5.0, 0.1), t_max=(10.0, 1.0, 40.0, 1.0)),
    rw_title="stopping an atomic beam with light",
    rw_md=r"""
**Problem.** A sodium beam leaves an oven with a velocity of about 800 m/s. A laser on the D$_2$ line (589.16 nm in vacuum, natural width $\Gamma/2\pi=9.79$ MHz) shines against the beam. How long must the slowing section be? How cold can atoms become afterwards in "optical molasses", between two counter-propagating beams?

**Method.** The atom is the driven, damped two-level system of §5.4. In the steady state it scatters photons at the rate $R=\Gamma\rho_{ee}$, and each photon transfers a momentum $\hbar k$, so $F=\hbar k\,\Gamma\rho_{ee}(\Delta)$. We take $\rho_{ee}$ from the null space of the Liouvillian and compare it with $\rho_{ee}=\tfrac{s/2}{1+s+4\Delta^2/\Gamma^2}$, $s=2\Omega^2/\Gamma^2$.
In the molasses, the Doppler shift $\Delta\mp kv$ makes the force $F(v)\approx-\beta v$. Random photon recoils heat the atom with a diffusion constant $D_p=\hbar^2k^2\,\Gamma\,(\rho_{ee}^{(1)}+\rho_{ee}^{(2)})$, half from absorption and half from emission (one-dimensional model). The balance gives $k_BT=D_p/\beta$. The model treats the two beams as independent, which requires $s\ll1$.
""",
    rw_code=r'''
from scipy import constants as SI
from scipy.optimize import minimize_scalar

lam_Na, Gam_Na, m_Na = 589.158e-9, 2 * np.pi * 9.79e6, 22.98977 * SI.atomic_mass
k_Na = 2 * np.pi / lam_Na
I_sat = np.pi * SI.h * SI.c * Gam_Na / (3 * lam_Na**3)

def rho_ee_lindblad(delta, s):
    """Steady-state excited population; delta in units of Gamma, s = saturation parameter."""
    Om_s = np.sqrt(s / 2); low = np.array([[0, 1], [0, 0]], complex); I2_s = np.eye(2); pe = np.diag([0, 1.0])
    H_s = -delta * pe + Om_s / 2 * (low + low.T)
    L_s = -1j * (np.kron(H_s, I2_s) - np.kron(I2_s, H_s.T)) + np.kron(low, low) - 0.5 * (np.kron(pe, I2_s) + np.kron(I2_s, pe))
    A_s = L_s.copy(); A_s[0] = [1, 0, 0, 1]                                 # replace one redundant row by the trace condition
    return np.linalg.solve(A_s, np.array([1, 0, 0, 0], complex))[3].real

rho_formula = lambda delta, s: s / 2 / (1 + s + 4 * delta**2)
dev_rho = max(abs(rho_ee_lindblad(d_, s_) - rho_formula(d_, s_)) for d_ in (-2, -0.5, 0, 1.0) for s_ in (0.01, 1, 10))
v_rec = SI.hbar * k_Na / m_Na
print(f"Liouvillian vs formula: {dev_rho:.1e};  recoil velocity {v_rec * 100:.2f} cm/s;  saturation intensity {I_sat / 10:.2f} mW/cm^2")
print(f"photons needed to stop 800 m/s: {800 / v_rec:.0f}")
print("  s    scattering rate (1/s)   deceleration (m/s^2)   stopping length (m)   time (ms)")
stop_len = {}
for s_ in (0.5, 1, 3, 10):
    rate_s = Gam_Na * rho_ee_lindblad(0, s_); acc = rate_s * v_rec; stop_len[s_] = 800**2 / (2 * acc)
    print(f"{s_:4.1f}   {rate_s:20.3g}   {acc:20.3g}   {stop_len[s_]:18.2f}   {800 / acc * 1e3:9.2f}")
print(f"Doppler shift at 800 m/s: {800 / lam_Na / 1e9:.2f} GHz = {800 * k_Na / Gam_Na:.0f} line widths")

def molasses_T(delta, s=0.01, dv=0.01):
    """Doppler temperature (K) for two weak beams with detuning delta (units of Gamma)."""
    force = lambda v: SI.hbar * k_Na * Gam_Na * (rho_ee_lindblad(delta - k_Na * v / Gam_Na, s) - rho_ee_lindblad(delta + k_Na * v / Gam_Na, s))
    beta = -(force(dv) - force(-dv)) / (2 * dv)
    diff = (SI.hbar * k_Na) ** 2 * Gam_Na * 2 * rho_ee_lindblad(delta, s)
    return diff / beta / SI.k

best_m = minimize_scalar(molasses_T, bounds=(-2, -0.1), method="bounded")
T_D = SI.hbar * Gam_Na / (2 * SI.k)
print(f"lowest molasses temperature {best_m.fun * 1e6:.0f} uK at a detuning of {best_m.x:.2f} Gamma; Doppler limit hbar Gamma/2k_B = {T_D * 1e6:.0f} uK")
''',
    rw_md2=r"""
**Conclusion.** Every photon changes the velocity by only 3 cm/s, but a saturated atom scatters more than $10^7$ photons per second. The resulting deceleration is about 80 000 times the acceleration of gravity, and a beam at 800 m/s stops within 0.4–1 m. The calculation assumes that the laser stays on resonance, while the Doppler shift changes by 1.4 GHz (139 line widths) during the slowing. Real machines compensate this with a spatially varying magnetic field (Zeeman slower) or a
frequency sweep. In the molasses the lowest temperature is 236 µK, at a detuning of $-\Gamma/2$, in agreement with the Doppler limit $\hbar\Gamma/2k_B=235$ µK. Experiments in 1988 found *lower* temperatures, about 40 µK (Lett et al., *Phys. Rev. Lett.* **61**, 169): a two-level atom is not the whole story, because the magnetic sublevels of sodium provide additional cooling mechanisms.
""",
    checks=['checks["real problem: laser cooling of sodium (steady state, Doppler limit at -Gamma/2)"] = dev_rho < 1e-12 and abs(best_m.fun / T_D - 1) < 0.03 and abs(best_m.x + 0.5) < 0.03 and 0.3 < stop_len[10] < stop_len[1] < 1'])

ADDS["adv08"] = dict(
    lab_title="four measures of a noisy entangled pair",
    lab_md=r"""
Start with $\cos\alpha|00\rangle+\sin\alpha|11\rangle$ and add noise: white noise (fraction $1-p$), dephasing of one qubit, and amplitude damping of one qubit. Shown: concurrence, negativity, the largest CHSH value (Horodecki formula; classical limit 2) and the entropy of the pair. Parameters: $\alpha$, $p$ and both noise strengths.

**Experiments:** (1) With $\alpha=45^\circ$ and white noise only, find the $p$ below which CHSH is not violated and the $p$ below which entanglement vanishes. Why are they different? (2) Does a weakly entangled *pure* state violate CHSH? (3) Compare dephasing and white noise. Which one never destroys entanglement completely for strength below 1?
""" + WIDGET_NOTE,
    lab_code=r'''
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
''' + widget_block("lab_noisy_pair", alpha_deg=(45, 0, 90, 1), p_signal=(0.9, 0.0, 1.0, 0.01), dephasing=(0.0, 0.0, 1.0, 0.02), damping=(0.0, 0.0, 1.0, 0.02)),
    rw_title="how far can entanglement travel in an optical fibre?",
    rw_md=r"""
**Problem.** A source in the middle of a telecom fibre sends one photon of each entangled pair to Alice and the other to Bob. The fibre loses 0.2 dB/km. At which distance is the entanglement no longer *detectable*, no longer *nonlocal* (CHSH), or no longer useful for a secret key?

**Model.** A lost photon does not spoil the state: only coincidences are kept. The enemy is the *accidental* coincidence, for example between a real photon and a dark count. With pair rate $\mu$, transmission and detector efficiency $\eta$ on each side, dark-count rate $d$ and coincidence window $\tau_w$,
$$C=\mu\eta^2,\qquad A=(\mu\eta+d)^2\tau_w .$$
Accidentals are uncorrelated, so the state in the coincidence basis is a Werner state (§4.1) with $p=V_0\,C/(C+A)$, where $V_0$ is the intrinsic visibility of the source. For this state: entangled if $p>\tfrac13$, CHSH violated if $p>1/\sqrt2$, and a secret key (one-way BB84-type protocol) if $1-2h_2\!\left(\tfrac{1-p}2\right)>0$, with the binary entropy $h_2$. The numbers used, $\mu=10^7$/s, detector efficiency 0.8, $d=100$/s, $\tau_w=1$ ns, $V_0=0.98$, are typical assumptions, not data of a specific experiment.
""",
    rw_code=r'''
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
''',
    rw_md2=r"""
**Conclusion.** Loss alone does not reduce the *quality* of the entanglement: up to 300 km the signal fraction stays at 0.97. The quality collapses only when the signal sinks to the level of the dark counts, and then the three limits follow within about 50 km of each other: first the key (551 km), then the CHSH violation (562 km), and finally the entanglement itself (601 km). The *rate* is the more serious limit. At 300 km there are only 6 coincidences per second, and at 500 km fewer than three
per hour. Better detectors extend the reach, but the exponential loss remains. A brighter source does not help beyond a point, because uncorrelated photons from different pairs then coincide by accident ($p=0.49$ at $10^9$ pairs/s). This is why satellites, whose loss is not exponential in distance, and quantum repeaters are being developed. The key formula applies to ideal, infinitely long protocols; real rates are lower.
""",
    checks=['checks["real problem: entanglement distribution (key < CHSH < entanglement distance, S = 2 sqrt(2) p)"] = limits_l["secret key"] < limits_l["CHSH violation"] < limits_l["entanglement"] and abs(werner_measures(0.8)[1] - 2 * np.sqrt(2) * 0.8) < 1e-12 and abs(werner_measures(0.8)[0] - 0.7) < 1e-9'])
