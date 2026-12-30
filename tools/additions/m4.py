"""Additions for Module 4 (SP-01 ... SP-03)."""
from common import WIDGET_NOTE, widget_block
ADDS = {}

ADDS["sp01"] = dict(
    lab_title="pulses, detuning and inhomogeneous samples",
    lab_md=r"""
A resonant field rotates a spin about the axis $(\Omega,0,\delta)$ of the rotating frame. Parameters: Rabi frequency $\Omega$, detuning $\delta$, pulse duration, and the spread of detunings in the sample (standard deviation of a Gaussian ensemble).

**Experiments:** (1) Find the duration of a $\pi$ pulse for $\Omega=2$ and $\delta=0$. (2) Set $\delta=\Omega$: what is the largest possible flip probability? (3) Turn on the spread. Why do the oscillations of the *average* decay although each spin evolves unitarily? (4) Which $\Omega$ makes the pulse insensitive to a given spread?
""" + WIDGET_NOTE,
    lab_code=r'''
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
''' + widget_block("lab_pulse", rabi=(2.0, 0.1, 6.0, 0.1), detuning=(0.0, -6.0, 6.0, 0.1), duration=(1.57, 0.0, 15.0, 0.01), spread=(0.0, 0.0, 3.0, 0.1)),
    rw_title="selecting a slice in an MRI scanner",
    rw_md=r"""
**Problem.** A 3 T MRI scanner must excite the protons in one 5 mm slice of the body and leave the neighbouring tissue untouched. Which carrier frequency, pulse length and peak radio-frequency field $B_1$ are required?

**Method.** A field gradient $G=10$ mT/m makes the Larmor frequency depend on position: $\delta(z)=\gamma Gz$. The slice then corresponds to a frequency band $\Delta f=\gamma G\Delta z/2\pi$. A pulse excites approximately the Fourier transform of its envelope, so a rectangular band needs a sinc-shaped pulse. We use a Hann-windowed sinc of duration $4/\Delta f$, scaled to a flip angle of $90^\circ$ at $z=0$.
The spin response is *not* linear, so we compute it exactly, as a product of SU(2) rotations (§4.1) at every $z$. A rectangular pulse of the same duration serves as a comparison. Relaxation is neglected, since the pulse is much shorter than $T_1$ and $T_2$.
""",
    rw_code=r'''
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
''',
    rw_md2=r"""
**Conclusion.** The scanner needs a carrier at 127.7 MHz, a pulse of about 1.9 ms and a peak field of about 12 µT. The windowed sinc excites a slice of 5.5 mm with almost no signal outside (2 %); the 10 % excess width is caused by the short, windowed pulse and can be corrected with a slightly stronger gradient. A rectangular pulse of the same length needs only a quarter of the peak field,
but its selected slice is too thin and its sidelobes reach 11 % in the neighbouring tissue. The price of a clean slice is therefore radio-frequency power: the peak power scales as $B_1^2$, here a factor of about 16, and heating of the patient limits it. The Fourier picture is only approximate at $90^\circ$, which is why the exact SU(2) calculation is needed.
""",
    checks=['checks["real problem: MRI slice near 5 mm with a clean outside for the sinc pulse"] = abs(fwhm_mm["sinc"] - 5) < 0.6 and outside["sinc"] < 0.03 < outside["rectangular"]'])

ADDS["sp02"] = dict(
    lab_title="two coupled angular momenta in a magnetic field",
    lab_md=r"""
Levels of $H=A\,\mathbf J_1\cdot\mathbf J_2+B(g_1J_{1z}+g_2J_{2z})$ against $B$. Parameters: $j_1$, $j_2$, the coupling $A$ and the ratio $g_2/g_1$ (with $g_1=1$). The right panel shows $\langle J^2\rangle$ at the marked field for each state.

**Experiments:** (1) At $B=0$, check the multiplets $J=|j_1-j_2|,\dots,j_1+j_2$ and their order for both signs of $A$. (2) Set $g_2/g_1=1$: why are all lines straight, and why does $\langle J^2\rangle$ stay constant? (3) Set $g_2\approx0$ (electron plus nucleus). At which field does $J$ stop being a good quantum number?
""" + WIDGET_NOTE,
    lab_code=r'''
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
''' + widget_block("lab_coupled_spins", j1=[0.5, 1.0, 1.5, 2.0], j2={"options": [0.5, 1.0, 1.5, 2.0, 2.5, 3.5], "value": 1.5},
                   coupling=(1.0, -2.0, 2.0, 0.1), g_ratio=(0.0, -1.0, 2.0, 0.05), b_mark=(1.0, 0.0, 5.0, 0.1)),
    rw_title="the 21-cm line of hydrogen",
    rw_md=r"""
**Problem.** Neutral hydrogen in the Galaxy is mapped with the radio line between the $F=1$ and $F=0$ levels of the ground state. (a) Predict its frequency. (b) A cloud is observed at 1420.026 MHz: how fast does it move? (c) A hydrogen maser uses the same transition as a clock. How well must its magnetic field be controlled for a relative stability of $10^{-13}$?

**Theory.** The coupling is $H=hA\,\mathbf S\cdot\mathbf I$ with the Fermi contact constant. The singlet–triplet splitting is
$$\nu_0=\frac{4}{3}\,g_e g_p\,\frac{m_e}{m_p}\,\alpha^2\,cR_\infty\left(1+\frac{m_e}{m_p}\right)^{-3}.$$
In a field, $H$ gains $\mu_B g_eB S_z-g_p\mu_NBI_z$. We diagonalize the $4\times4$ matrix. The "clock" transition $M_F=0\to0$ should shift only quadratically, $\nu_0\sqrt{1+x^2}$ with $x=(g_e\mu_B+g_p\mu_N)B/h\nu_0$ (Breit–Rabi formula).
""",
    rw_code=r'''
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
''',
    rw_md2=r"""
**Conclusion.** The theory gives 1420.49 MHz, which agrees with the measurement to 6 parts in $10^5$. The remaining difference is real physics: relativistic and radiative corrections and the structure of the proton. The cloud recedes at 80 km/s, a typical velocity in the rotating Galaxy (the correction for the motion of the Earth is omitted here).
In the maser, the $M_F=0\to0$ line shifts by only 0.28 Hz per µT$^2$, while the field-sensitive line shifts by 14 kHz per µT. Even so, at a working field of 0.1 µT the field has to be constant within about 2.6 nT, that is, about 1/20 000 of the Earth's field. This explains the several layers of magnetic shielding around such clocks.
""",
    checks=['checks["real problem: 21-cm line within 1e-4 of the measurement, clock shift = Breit-Rabi"] = abs(nu_pred / nu_meas - 1) < 1e-4 and abs(clock_num / clock_BR - 1) < 1e-6'])

ADDS["sp03"] = dict(
    lab_title="the magnetic-resonance spectrum of an NV centre",
    lab_md=r"""
Simulated spectrum (fluorescence against microwave frequency) of $H=D(S_z^2-\tfrac23)+E(S_x^2-S_y^2)+\gamma\mathbf B\cdot\mathbf S$ with $D=2.87$ GHz and $\gamma=28.03$ GHz/T. Parameters: field strength, its angle to the N–V axis, the strain splitting $E$ and the line width.

**Experiments:** (1) At $\theta=0$, read the splitting $2\gamma B$. (2) Rotate the field to $90^\circ$. Why do both lines move up? (3) With $E=5$ MHz, find the smallest field that changes the spectrum visibly. Why does strain make the sensor insensitive to weak fields?
""" + WIDGET_NOTE,
    lab_code=r'''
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
''' + widget_block("lab_nv", b_mT=(3.0, 0.0, 12.0, 0.1), theta_deg=(20.0, 0.0, 90.0, 1.0), strain=(2.0, 0.0, 15.0, 0.5), width=(4.0, 0.5, 20.0, 0.5)),
    rw_title="measuring a magnetic field with a diamond defect",
    rw_md=r"""
**Problem.** A diamond with a single NV centre is placed near a magnetic sample. The measured spectrum shows two dips. What are the strength of the field and its angle to the N–V axis?

**Method.** Let $f_1,f_2$ be the two transition frequencies and $b=\gamma B$. Two invariants of the matrix $H$ (without strain) contain all the information. From $\operatorname{tr}H=0$, $\operatorname{tr}H^2$ and $\det H$ one finds
$$b^2=\frac{f_1^2+f_2^2-f_1f_2-D^2}{3},\qquad \cos^2\theta=\frac13+\frac{\det H+2D^3/27}{D\,b^2},\qquad \det H=e_1e_2e_3,$$
with $e_1=-(f_1+f_2)/3$, $e_{2}=e_1+f_1$ and $e_3=e_1+f_2$. We *simulate* a noisy spectrum (true field 5 mT at $40^\circ$, 6 MHz line width), fit the two dips, invert the formulas and propagate the fit errors by random sampling.
""",
    rw_code=r'''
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
''',
    rw_md2=r"""
**Conclusion.** The two line positions determine both the strength and the direction of the field relative to the N–V axis. With 0.1 % noise per point the fit locates the lines within 0.1 MHz, which gives the field within about 0.02 mT and the angle within about 0.2°, in agreement with the values used in the simulation. The azimuth around the axis remains unknown; real vector magnetometers combine the four
possible N–V orientations in the crystal. Two limits matter in practice. Strain adds a splitting that mimics a weak field. A strong transverse field mixes the spin states and reduces the fluorescence contrast. The simulation includes neither.
""",
    checks=['checks["real problem: NV magnetometer inversion exact, simulated data within 4 sigma"] = abs(inv_test[0] - B_nv) < 1e-6 and abs(inv_test[1] - th_nv) < 1e-4 and abs(B_mc.mean() - B_nv) < 4 * B_mc.std() and abs(th_mc.mean() - th_nv) < 4 * th_mc.std()'])
