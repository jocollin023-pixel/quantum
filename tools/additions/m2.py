"""Additions for Module 2 (TD-01 ... TD-06)."""
WIDGET_NOTE = ("Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once "
               "with the default values.")
ADDS = {}

ADDS["td01"] = dict(
    lab_title="spreading, momentum and the box",
    lab_md=r"""
A free Gaussian packet ($\hbar=1$) propagated with the FFT in a periodic box, compared with the exact solution on the infinite line. Parameters: initial width $\sigma_0$, mean momentum $k_0$, mass, time and box length.

**Experiments:** (1) Halve $\sigma_0$: does the packet end up narrower or wider at $t=10$? (2) Shrink the box until the packet wraps around. At which time does the error appear? (3) Find the mass for which the width doubles at $t=10$.
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_free_packet(sigma0=1.0, k0=2.0, mass=1.0, t=10.0, box=120.0):
    n = 2048
    dx = box / n; x = (np.arange(n) - n // 2) * dx
    k = 2 * np.pi * np.fft.fftfreq(n, dx)
    psi0 = (2 * np.pi * sigma0**2) ** -0.25 * np.exp(-x**2 / (4 * sigma0**2) + 1j * k0 * x)
    psi = np.fft.ifft(np.exp(-0.5j * k**2 * t / mass) * np.fft.fft(psi0))
    s_t = sigma0 * np.sqrt(1 + (t / (2 * mass * sigma0**2)) ** 2); xc = k0 * t / mass
    exact = np.exp(-(x - xc) ** 2 / (2 * s_t**2)) / np.sqrt(2 * np.pi * s_t**2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(x, np.abs(psi0) ** 2, color="gray", lw=1, label="$t=0$")
    ax[0].plot(x, np.abs(psi) ** 2, label="FFT, periodic box"); ax[0].plot(x, exact, "k--", lw=1, label="exact, infinite line")
    ax[0].set(xlabel="$x$", ylabel="$|\\psi|^2$", title=f"$t={t:g}$"); ax[0].legend(fontsize=8)
    ts = np.linspace(0, max(2 * t, 1), 200)
    ax[1].plot(ts, sigma0 * np.sqrt(1 + (ts / (2 * mass * sigma0**2)) ** 2)); ax[1].plot(t, s_t, "ro")
    ax[1].set(xlabel="$t$", ylabel="$\\sigma(t)$", title="width")
    plt.tight_layout(); plt.show()
    print(f"width {sigma0:g} -> {s_t:.3f}; doubling time {2 * np.sqrt(3) * mass * sigma0**2:.3g}; "
          f"error from the periodic box {np.sum(np.abs(np.abs(psi)**2 - exact)) * dx:.1e}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_free_packet, sigma0=widgets.FloatSlider(value=1, min=0.3, max=5, step=0.1, continuous_update=False),
                     k0=widgets.FloatSlider(value=2, min=-5, max=5, step=0.1, continuous_update=False),
                     mass=widgets.FloatSlider(value=1, min=0.2, max=10, step=0.1, continuous_update=False),
                     t=widgets.FloatSlider(value=10, min=0, max=40, step=0.5, continuous_update=False),
                     box=widgets.FloatSlider(value=120, min=20, max=400, step=10, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_free_packet()
''',
    rw_title="diffraction of C$_{60}$ molecules",
    rw_md=r"""
**Problem.** In 1999 a beam of C$_{60}$ molecules ($m=720$ u, speed about 220 m/s) was sent through a grating with a period of 100 nm and detected 1.25 m behind it (Arndt et al., 1999). Where should the first diffraction maximum appear? Would it still be visible without cooling the beam,
i.e. with a velocity spread?

**Model.** Transverse motion behind the grating is *free propagation*. The transverse wave function just behind the grating is a row of nine packets, one for each coherently illuminated slit. We propagate it for the flight time $t=L/v$ with the exact FFT propagator of §5. We model each slit by a Gaussian of
$\sigma_0=12$ nm. The expected position is $x_1=L\lambda_\text{dB}/d$, with $\lambda_\text{dB}=h/mv$. The velocity spread is included by averaging the densities over a Gaussian distribution of $v$.
""",
    rw_code=r'''
from scipy import constants as SI

m_C60, d_grating, L_flight = 720 * SI.atomic_mass, 100e-9, 1.25

def c60_screen(v, n_slits=9, sigma_slit=12e-9, n=2**17, dx=2e-9):
    """Density on the screen (FFT free propagation of the transverse wave function)."""
    x = (np.arange(n) - n // 2) * dx
    psi = sum(np.exp(-(x - j * d_grating) ** 2 / (4 * sigma_slit**2)) for j in range(-(n_slits // 2), n_slits // 2 + 1))
    k = 2 * np.pi * np.fft.fftfreq(n, dx)
    rho = np.abs(np.fft.ifft(np.exp(-0.5j * SI.hbar * k**2 * L_flight / (v * m_C60)) * np.fft.fft(psi))) ** 2
    return x, rho / (rho.sum() * dx)

lam_C60 = SI.h / (m_C60 * 220)
x_first = L_flight * lam_C60 / d_grating
x_scr, rho_mono = c60_screen(220.0)
window_c60 = (x_scr > 15e-6) & (x_scr < 45e-6)
x_peak = x_scr[window_c60][np.argmax(rho_mono[window_c60])]
vs_c60 = 220 * (1 + 0.15 * np.linspace(-2.5, 2.5, 31))             # 15 % (rms) velocity spread
wt_c60 = np.exp(-0.5 * np.linspace(-2.5, 2.5, 31) ** 2)
rho_poly = sum(wv * c60_screen(vv)[1] for wv, vv in zip(wt_c60, vs_c60)) / wt_c60.sum()
print(f"de Broglie wavelength {lam_C60 * 1e12:.2f} pm: {0.7e-9 / lam_C60:.0f} times smaller than the molecule itself (0.7 nm)")
print(f"first maximum: h L/(m v d) = {x_first * 1e6:.2f} um; FFT propagation {x_peak * 1e6:.2f} um")
contrast_c60 = {}
for label_c60, rho_c60 in (("single velocity", rho_mono), ("15 % spread", rho_poly)):
    near_min = (x_scr > 8e-6) & (x_scr < 24e-6)
    hi_c60, lo_c60 = rho_c60[window_c60].max(), rho_c60[near_min].min()
    contrast_c60[label_c60] = (hi_c60 - lo_c60) / (hi_c60 + lo_c60)
    print(f"{label_c60:16s}: visibility of the first order = {contrast_c60[label_c60]:.3f}")
fig, ax = plt.subplots(figsize=(8, 3.5))
sel_c60 = np.abs(x_scr) < 80e-6
ax.plot(x_scr[sel_c60] * 1e6, rho_mono[sel_c60] / 1e6, lw=0.8, label="single velocity")
ax.plot(x_scr[sel_c60] * 1e6, rho_poly[sel_c60] / 1e6, lw=1.8, label="15 % velocity spread")
ax.set(xlabel="position on the screen (um)", ylabel="density (1/um)", title="C$_{60}$ behind a 100 nm grating"); ax.legend(); plt.show()
''',
    rw_md2=r"""
**Conclusion.** The first maximum appears about 31 µm from the centre, although the wavelength is hundreds of times smaller than the molecule. The slits act as sources of rapidly spreading packets: 12 nm initially, tens of micrometres at the screen. A 15 % velocity spread broadens the first order and lowers it, but the fringe
visibility stays near 0.9. That is why the original experiment worked with a thermal beam; later experiments used velocity selection for higher contrast. (We neglect the van der Waals attraction to the grating bars, which acts like a narrower slit.)
""",
    checks=["checks[\"real problem: C60 first diffraction order at h L/(m v d)\"] = abs(x_peak / x_first - 1) < 0.02 and 0.5 < contrast_c60[\"15 % spread\"] < contrast_c60[\"single velocity\"]"])

ADDS["td02"] = dict(
    lab_title="coherent, squeezed and kicked states",
    lab_md=r"""
A Gaussian packet in a harmonic trap ($\hbar=m=1$) with initial displacement, momentum kick, width ratio $r=\sigma/\sigma_\text{ground}$ and trap frequency. The packet stays Gaussian, so its motion is given in closed form. The panels show the density over two periods and the uncertainties.

**Experiments:** (1) Set $r=1$ and vary the displacement: does the shape ever change? (2) Set $r=0.5$: at what frequency does the width oscillate? (3) Is $\sigma_x\sigma_p=\frac12$ at all times for $r\ne1$?
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_trap_packet(x0=2.0, p0=0.0, r=1.0, omega=1.0):
    t = np.linspace(0, 4 * np.pi / omega, 300)
    s0 = r / np.sqrt(2 * omega); sp0 = 1 / (2 * s0)
    c, s = np.cos(omega * t), np.sin(omega * t)
    xc = x0 * c + p0 / omega * s
    sx = np.sqrt((s0 * c) ** 2 + (sp0 / omega * s) ** 2); spt = np.sqrt((sp0 * c) ** 2 + (omega * s0 * s) ** 2)
    xm = np.abs(xc).max() + 4 * sx.max(); x = np.linspace(-xm, xm, 400)
    dens = np.exp(-(x[:, None] - xc) ** 2 / (2 * sx**2)) / np.sqrt(2 * np.pi * sx**2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    im = ax[0].pcolormesh(t * omega / (2 * np.pi), x, dens, shading="auto", cmap="viridis"); ax[0].plot(t * omega / (2 * np.pi), xc, "w--", lw=0.8)
    ax[0].set(xlabel="$t/T$", ylabel="$x$", title="$|\\psi(x,t)|^2$ (dashed: classical orbit)"); fig.colorbar(im, ax=ax[0])
    ax[1].plot(t * omega / (2 * np.pi), sx, label="$\\sigma_x$"); ax[1].plot(t * omega / (2 * np.pi), spt, label="$\\sigma_p$")
    ax[1].plot(t * omega / (2 * np.pi), sx * spt, "k", label="$\\sigma_x\\sigma_p$"); ax[1].axhline(0.5, color="gray", ls=":")
    ax[1].set(xlabel="$t/T$", title="uncertainties", ylim=(0, None)); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    E = 0.5 * p0**2 + 0.5 * omega**2 * x0**2 + omega / 4 * (r**2 + 1 / r**2)
    print(f"mean energy {E:.3f} = {E / omega:.2f} hbar omega; mean excitation number {E / omega - 0.5:.3f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_trap_packet, x0=widgets.FloatSlider(value=2, min=-5, max=5, step=0.1, continuous_update=False),
                     p0=widgets.FloatSlider(value=0, min=-5, max=5, step=0.1, continuous_update=False),
                     r=widgets.FloatSlider(value=1, min=0.3, max=3, step=0.05, continuous_update=False),
                     omega=widgets.FloatSlider(value=1, min=0.3, max=3, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_trap_packet()
''',
    rw_title="moving a trapped ion without heating it",
    rw_md=r"""
**Problem.** Quantum computers based on trapped ions shuttle ions by moving the electrodes' potential minimum. A $^{40}$Ca$^+$ ion sits in the ground state of a trap with $\omega=2\pi\times1$ MHz. The minimum must move by $d=100$ nm. (a) How many vibrational quanta does a *sudden* move create?
(b) How long must a move at constant speed take to leave the ion cold? (c) How strong is the stray electric field that excites one quantum if it is switched on suddenly?

**Theory.** A moving minimum $x_0(t)$ creates a coherent state with $|\alpha|^2=\frac{m\omega}{2\hbar}\big|\int\dot x_0e^{i\omega t}dt\big|^2$. A sudden move gives $\bar n=(d/2x_z)^2$ with $x_z=\sqrt{\hbar/2m\omega}$. A linear ramp of duration $\tau$ gives $\bar n=(d/2x_z)^2\,\text{sinc}^2(\omega\tau/2)$,
which vanishes when $\tau$ is a multiple of the trap period. We test this with split-operator propagation. A field $E$ shifts the minimum by $eE/m\omega^2$.
""",
    rw_code=r'''
from scipy import constants as SI

m_Ca, w_ion = 39.9626 * SI.atomic_mass, 2 * np.pi * 1e6
x_zpf = np.sqrt(SI.hbar / (2 * m_Ca * w_ion))
d_move = 100e-9
n_sudden = (d_move / (2 * x_zpf)) ** 2

def shuttle(tau_periods, steps_per_period=400):
    """Mean phonon number after moving the trap by d_move in tau (in trap periods); split-operator, oscillator units."""
    a_ho = np.sqrt(SI.hbar / (m_Ca * w_ion)); d = d_move / a_ho
    n = 256; x = np.linspace(-10, 10 + d, n, endpoint=False); dx = x[1] - x[0]; k = 2 * np.pi * np.fft.fftfreq(n, dx)
    psi = np.pi**-0.25 * np.exp(-x**2 / 2) + 0j
    tau = 2 * np.pi * tau_periods; steps = int(np.ceil(steps_per_period * tau_periods))
    if steps:
        dt = tau / steps; kin = np.exp(-0.5j * dt * k**2)
        for j in range(steps):
            half = np.exp(-0.25j * dt * (x - d * (j + 0.5) / steps) ** 2)
            psi = half * np.fft.ifft(kin * np.fft.fft(half * psi))
    ek = 0.5 * np.sum(k**2 * np.abs(np.fft.fft(psi)) ** 2) / np.sum(np.abs(np.fft.fft(psi)) ** 2)
    return ek + 0.5 * np.sum((x - d) ** 2 * np.abs(psi) ** 2) * dx - 0.5

print(f"zero-point width x_z = {x_zpf * 1e9:.1f} nm; (a) sudden move of 100 nm: n = {n_sudden:.1f} quanta")
print("(b) tau (periods)   split-operator    theory")
ion_dev = 0.0
for tau_p in (0, 0.25, 0.5, 1, 1.5, 2, 2.5, 3):
    n_num, n_th = shuttle(tau_p), n_sudden * np.sinc(tau_p) ** 2      # np.sinc(x) = sin(pi x)/(pi x)
    ion_dev = max(ion_dev, abs(n_num - n_th))
    print(f"      {tau_p:5.2f}      {n_num:12.4f}   {n_th:10.4f}")
E_one = 2 * x_zpf * m_Ca * w_ion**2 / SI.e
print(f"(c) a sudden field of only {E_one:.2f} V/m creates one quantum on average")
''',
    rw_md2=r"""
**Conclusion.** A sudden move creates about 20 quanta, and a ramp lasting one and a half periods still leaves almost one. A ramp of exactly one trap period (1 µs) leaves the ion in its ground state, because the kicks at the start and the end of the motion cancel. "Fast but cold" ion transport uses exactly this interference (Bowler et al., 2012; Walther et al., 2012). The price is sensitivity:
the duration must match the trap frequency, so experiments use smoother ramps that are more tolerant. A field below 1 V/m already excites one quantum, which explains the effort put into shielding ion traps.
""",
    checks=["checks[\"real problem: ion shuttling, phonon number = sinc^2 law, zero after one period\"] = ion_dev < 2e-2 and shuttle(1) < 1e-3 and abs(n_sudden - 19.8) < 0.2"])

ADDS["td03"] = dict(
    lab_title="tunnelling through an adjustable barrier",
    lab_md=r"""
Stationary scattering from a barrier in electron-volt and nanometre units, computed with the sliced transfer matrix. Parameters: energy, barrier height, width, shape and an applied voltage that tilts the barrier.

**Experiments:** (1) Increase the width by 0.1 nm: by what factor does $T$ fall? (2) Compare rectangular and parabolic barriers with the same height and width. (3) Find an energy above the barrier with $T=1$. Why is there none for the parabolic shape?
""" + WIDGET_NOTE,
    lab_code=r'''
from scipy import constants as SI

def T_sliced(E, V, dz_nm, V_right=0.0):
    """Transmission through slices with potential V (eV) and thickness dz_nm; E in eV; free space before (V=0) and after (V_right)."""
    c2 = 2 * SI.m_e * SI.e / SI.hbar**2 * 1e-18                         # 2m/hbar^2 in 1/(eV nm^2)
    k = np.sqrt(c2 * (E - np.concatenate(([0.0], V, [V_right]))) + 0j) + 1e-14
    M = np.eye(2, dtype=complex)
    for j in range(len(k) - 1):
        ratio = k[j + 1] / k[j]
        D = 0.5 * np.array([[1 + ratio, 1 - ratio], [1 - ratio, 1 + ratio]])
        if j + 1 < len(k) - 1:
            ph = 1j * k[j + 1] * dz_nm; D = D @ np.diag([np.exp(-ph), np.exp(ph)])
        M = M @ D
    return float(k[-1].real / k[0].real / abs(M[0, 0]) ** 2)

def lab_barrier(E=1.0, V0=2.0, width_nm=0.6, shape="rectangular", bias=0.0):
    ns = 80; z = (np.arange(ns) + 0.5) / ns
    prof = {"rectangular": np.ones(ns), "parabolic": 4 * z * (1 - z), "Gaussian": np.exp(-((z - 0.5) / 0.2) ** 2)}[shape]
    V = V0 * prof - bias * z
    Es = np.linspace(0.02, max(3 * V0, 1.2 * E), 120)
    Ts = np.array([T_sliced(e, V, width_nm / ns, -bias) for e in Es]); T0 = T_sliced(E, V, width_nm / ns, -bias)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(z * width_nm, V, "k"); ax[0].fill_between(z * width_nm, np.minimum(V, 0), V, alpha=0.2); ax[0].axhline(E, color="r", label=f"$E={E:g}$ eV")
    ax[0].set(xlabel="$z$ (nm)", ylabel="$V$ (eV)", title=f"{shape} barrier"); ax[0].legend(fontsize=8)
    ax[1].semilogy(Es, np.maximum(Ts, 1e-30)); ax[1].plot(E, T0, "ro"); ax[1].axvline(V0, color="gray", ls=":")
    ax[1].set(xlabel="$E$ (eV)", ylabel="$T$", title=f"$T(E)={T0:.3e}$", ylim=(max(Ts.min(), 1e-15) / 2, 2))
    plt.tight_layout(); plt.show()

try:
    import ipywidgets as widgets
    widgets.interact(lab_barrier, E=widgets.FloatSlider(value=1, min=0.05, max=10, step=0.05, continuous_update=False),
                     V0=widgets.FloatSlider(value=2, min=0.2, max=10, step=0.1, continuous_update=False),
                     width_nm=widgets.FloatSlider(value=0.6, min=0.1, max=3, step=0.05, continuous_update=False),
                     shape=["rectangular", "parabolic", "Gaussian"],
                     bias=widgets.FloatSlider(value=0, min=0, max=2, step=0.05, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_barrier()
''',
    rw_title="why a scanning tunnelling microscope sees atoms",
    rw_md=r"""
**Problem.** In a scanning tunnelling microscope (Binnig, Rohrer et al., 1982) electrons tunnel between a sharp tip and a metal surface through about 0.5 nm of vacuum. The surface of a close-packed metal is corrugated by only about 0.01 nm (0.1 Å). (a) By how much does the current change when the gap grows by
1 Å? (b) How precisely must the current be measured to resolve the corrugation? (c) An atom that sticks out by 2.5 Å: which share of the current does it carry if it sits next to nine atoms in the lower layer?

**Model.** The current is proportional to $T(E_F)$. The barrier is rectangular with height $E_F+\phi$, $\phi=4.5$ eV (a typical metal work function) and $E_F=5$ eV. For thick barriers $T\propto e^{-2\kappa d}$, with $\kappa=\sqrt{2m\phi}/\hbar$. We use both the closed formula of §4 and the sliced transfer matrix.
We also repeat the calculation with a bias of 1 V.
""",
    rw_code=r'''
phi_stm, EF_stm = 4.5, 5.0
kappa_stm = np.sqrt(2 * SI.m_e * phi_stm * SI.e) / SI.hbar * 1e-10            # 1/Angstrom

def T_vac(d_A, bias=0.0, ns=200):
    """Transmission at E_F through a vacuum gap of d_A Angstrom (bias in V tilts the barrier)."""
    zz = (np.arange(ns) + 0.5) / ns
    return T_sliced(EF_stm, EF_stm + phi_stm - bias * zz, d_A / 10 / ns, -bias)

def T_rect_exact(d_A):
    q = np.sqrt(2 * SI.m_e * phi_stm * SI.e) / SI.hbar * d_A * 1e-10
    Vb = EF_stm + phi_stm
    return 1 / (1 + Vb**2 * np.sinh(q) ** 2 / (4 * EF_stm * phi_stm))

stm_dev = max(abs(T_vac(dd) / T_rect_exact(dd) - 1) for dd in (3, 5, 7))
f_1A, f_01A, f_atom = T_vac(5) / T_vac(6), T_vac(5) / T_vac(5.1), T_vac(5) / T_vac(7.5)
print(f"kappa = {kappa_stm:.3f} 1/A; T(5 A) = {T_vac(5):.2e}; sliced vs closed formula: {stm_dev:.1e}")
print(f"(a) 1 A closer: current x {f_1A:.2f}   (exp(2 kappa) = {np.exp(2 * kappa_stm):.2f}); with 1 V bias: x {T_vac(5, 1.0) / T_vac(6, 1.0):.2f}")
print(f"(b) corrugation of 0.1 A changes the current by {100 * (f_01A - 1):.0f} %")
share_atom = f_atom / (f_atom + 9)
print(f"(c) an atom 2.5 A closer carries {f_atom:.0f} times the current of a lower one: {100 * share_atom:.0f} % of the total against nine others")
''',
    rw_md2=r"""
**Conclusion.** Every ångström changes the current by almost a factor of nine, so a corrugation of 0.1 Å gives a 24 % signal, which is easy to measure. The same exponential produces the *lateral* resolution: the foremost atom of the tip carries almost all of the current, so even a rough tip ends in an "atomically sharp" one. The price is
mechanical: to keep the image stable, the gap must not vibrate by more than about 0.01 Å. This is why STMs hang on springs. A bias of 1 V lowers the mean barrier and weakens the distance dependence slightly.
""",
    checks=["checks[\"real problem: STM current changes ~9x per Angstrom (slices = closed formula)\"] = stm_dev < 1e-6 and 8 < f_1A < 10 and 0.2 < f_01A - 1 < 0.3 and share_atom > 0.9"])

ADDS["td04"] = dict(
    lab_title="tuning a resonance",
    lab_md=r"""
A double barrier in GaAs-like units (meV, nm, effective mass). Parameters: barrier height, barrier thickness, well width and effective mass. The plot shows $T(E)$ on a logarithmic scale and marks the lowest resonance with its width and lifetime.

**Experiments:** (1) Add 1 nm to both barriers: how does the lifetime change? Compare with $e^{2\kappa b}$. (2) Which parameter moves the resonance without changing its width much? (3) Find a design with two resonances below the barrier top.
""" + WIDGET_NOTE,
    lab_code=r'''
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
''',
    rw_title="how fast can a resonant-tunnelling oscillator be?",
    rw_md=r"""
**Problem.** Resonant-tunnelling diodes are among the fastest electronic oscillators. An electron must enter and leave the well during each cycle, so the lifetime $\tau=\hbar/\Gamma$ of the resonant state sets an intrinsic frequency limit $f\sim1/2\pi\tau$. A GaAs well ($w=5$ nm, $m^*=0.067m_e$) sits between AlGaAs barriers of 0.3 eV.
How thin must the barriers be for an intrinsic limit above 1 THz?

**Method.** Find the resonance and its width from the exact $T(E)$ for barrier thicknesses of 1.5–5 nm. Check the exponential law $\Gamma\propto e^{-2\kappa b}$, and verify one lifetime independently: a quasi-bound state must decay as $e^{-\Gamma t/\hbar}$, so $\Gamma$ must equal $-2\,\text{Im}E$ of the pole of $t(E)$. We find the pole with Newton's method
in the complex plane.
""",
    rw_code=r'''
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
''',
    rw_md2=r"""
**Conclusion.** Each extra nanometre of barrier slows the device by a factor of about 3.4 ($e^{2\kappa\cdot1\,\text{nm}}$). An intrinsic limit above 1 THz needs barriers thinner than about 3.1 nm, or eleven atomic layers of 0.28 nm, in this material. Real terahertz diodes therefore use very thin AlAs barriers. The resonance lifetime is only the *intrinsic* limit: capacitance and series resistance
usually reduce the speed further. The FWHM and the complex pole agree, so either can be used to design the device.
""",
    checks=["checks[\"real problem: RTD lifetime (FWHM = pole, d ln Gamma/db = -2 kappa within 5%)\"] = abs(-2 * pole.imag / rtd[3, 1] - 1) < 0.01 and abs(slope_b / (-2 * kap_b) - 1) < 0.05 and 3 < b_1THz < 4 and f_THz[2] > 1 > f_THz[3]"])

ADDS["td05"] = dict(
    lab_title="a sudden change of the trap",
    lab_md=r"""
A particle in the ground state of a trap with frequency $\omega_0$. At $t=0$ the frequency jumps to $\omega_1$ and the minimum moves by $d$ ($\hbar=m=1$). Left: the populations of the new levels. Right: the width and position of the packet afterwards.

**Experiments:** (1) With $d=0$, why are only even levels populated? (2) Compare $\omega_1/\omega_0=2$ and $\frac12$: are the populations the same? (3) How does the mean energy depend on $d$?
""" + WIDGET_NOTE,
    lab_code=r'''
from scipy.special import eval_hermite, gammaln

def lab_quench(omega0=1.0, omega1=0.5, d=0.0, n_levels=16):
    x = np.linspace(-14, 14, 2801) / np.sqrt(min(omega0, omega1)) + d / 2; dx = x[1] - x[0]
    g0 = (omega0 / np.pi) ** 0.25 * np.exp(-omega0 * x**2 / 2)
    q = np.sqrt(omega1) * (x - d); n = np.arange(n_levels)
    phi = np.array([np.exp(0.25 * np.log(omega1 / np.pi) - 0.5 * (j * np.log(2) + gammaln(j + 1)) - q**2 / 2) * eval_hermite(j, q) for j in n])
    P = (phi @ g0 * dx) ** 2
    t = np.linspace(0, 4 * np.pi / omega1, 300)
    s0 = 1 / np.sqrt(2 * omega0); sx = np.sqrt((s0 * np.cos(omega1 * t)) ** 2 + (np.sin(omega1 * t) / (2 * s0 * omega1)) ** 2)
    xc = d - d * np.cos(omega1 * t)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(n, P); ax[0].set(xlabel="new level $n$", ylabel="$P_n$", title=f"captured: {P.sum():.4f}")
    ax[1].plot(t * omega1 / (2 * np.pi), xc, label="centre"); ax[1].fill_between(t * omega1 / (2 * np.pi), xc - sx, xc + sx, alpha=0.25, label="$\\pm\\sigma_x$")
    ax[1].set(xlabel="$t/T_1$", ylabel="$x$", title="motion after the quench"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    E = omega0 / 4 + omega1**2 / (4 * omega0) + 0.5 * omega1**2 * d**2
    print(f"mean energy after the quench: {E:.4f} ({E / omega1 - 0.5:.3f} quanta above the new ground state); P_0 = {P[0]:.4f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_quench, omega0=widgets.FloatSlider(value=1, min=0.2, max=5, step=0.1, continuous_update=False),
                     omega1=widgets.FloatSlider(value=0.5, min=0.2, max=5, step=0.1, continuous_update=False),
                     d=widgets.FloatSlider(value=0, min=0, max=4, step=0.1, continuous_update=False),
                     n_levels=widgets.IntSlider(value=16, min=4, max=60, step=2, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_quench()
''',
    rw_title="switching off an optical tweezer",
    rw_md=r"""
**Problem.** Neutral-atom quantum computers hold single $^{87}$Rb atoms in tightly focused laser beams ("optical tweezers"). The tweezers must be switched *off* during a Rydberg gate and then back on. An atom starts in the ground state of a trap with $\omega=2\pi\times100$ kHz. How long may the trap stay off if the atom must remain in the ground state
with 90 % probability along one axis? How much energy does it gain?

**Theory.** This is a double quench: $\omega\to0\to\omega$. During the off time $t$ the packet spreads freely. Its overlap with the original ground state gives $P_0(t)=1/\sqrt{1+(\omega t/2)^2}$. The spreading adds the potential energy $\Delta E=\frac14\hbar\omega(\omega t)^2$. We check both with free FFT propagation and a projection onto the trap levels.
""",
    rw_code=r'''
from scipy import constants as SI

w_tw, m_Rb87 = 2 * np.pi * 100e3, 86.909180527 * SI.atomic_mass
x_tw = np.sqrt(SI.hbar / (2 * m_Rb87 * w_tw))

def release_recapture(t_off, n=1024, X=40.0):
    """(P0, energy gain in hbar*omega) after a free flight of t_off seconds; oscillator units, FFT."""
    x = np.linspace(-X, X, n, endpoint=False); dx = x[1] - x[0]; k = 2 * np.pi * np.fft.fftfreq(n, dx)
    g = np.pi**-0.25 * np.exp(-x**2 / 2)
    psi = np.fft.ifft(np.exp(-0.5j * k**2 * w_tw * t_off) * np.fft.fft(g))
    gain = 0.5 * np.sum(x**2 * (np.abs(psi) ** 2 - g**2)) * dx
    return abs(np.sum(g * psi) * dx) ** 2, gain

print(f"ground-state width of the atom: {x_tw * 1e9:.1f} nm")
print(" t_off (us)    P0 (FFT)   P0 (theory)   energy gain/(hbar w)   theory")
tw_dev = 0.0
for t_us in (0.5, 1.0, 1.5, 2.0, 5.0):
    u_tw = w_tw * t_us * 1e-6; p_num, g_num = release_recapture(t_us * 1e-6)
    tw_dev = max(tw_dev, abs(p_num - 1 / np.sqrt(1 + u_tw**2 / 4)), abs(g_num - u_tw**2 / 4))
    print(f"{t_us:8.1f}   {p_num:10.5f}   {1 / np.sqrt(1 + u_tw**2 / 4):10.5f}   {g_num:14.4f}   {u_tw**2 / 4:14.4f}")
t90 = 2 / w_tw * np.sqrt(1 / 0.9**2 - 1)
print(f"P0 = 0.9 is reached after t = {t90 * 1e6:.2f} us (energy gain {(w_tw * t90)**2 / 4:.3f} hbar w = {SI.hbar * w_tw * (w_tw * t90)**2 / 4 / SI.k * 1e6:.2f} uK x k_B)")
for f_low in (100e3, 25e3):
    print(f"trap frequency {f_low / 1e3:.0f} kHz: 90 % limit {2 / (2 * np.pi * f_low) * np.sqrt(1 / 0.81 - 1) * 1e6:.2f} us")
''',
    rw_md2=r"""
**Conclusion.** The atom survives in its ground state for about 1.5 µs. Rydberg gates take a fraction of a microsecond, so switching the tweezer off is acceptable, but repeated gates heat the atom step by step. A weaker trap allows a proportionally longer off time, because the packet is wider and spreads more slowly.
Experimentalists therefore first lower the trap depth adiabatically and then switch it off. Read backwards, the same measurement is a thermometer: "release and recapture" experiments deduce an atom's temperature from how quickly it is lost (Tuchendler et al., 2008).
""",
    checks=["checks[\"real problem: tweezer release-recapture (FFT = 1/sqrt(1+(wt/2)^2), 90% at 1.54 us)\"] = tw_dev < 1e-8 and abs(t90 * 1e6 - 1.54) < 0.01"])

ADDS["td06"] = dict(
    lab_title="driving a qubit",
    lab_md=r"""
A two-level system $H=\frac{\omega_0}2\sigma_z+\Omega\cos(\omega_0t+\Delta t)\,\sigma_x$ started in the lower state. The exact evolution is compared with the rotating-wave approximation (RWA). Parameters: drive strength $\Omega/\omega_0$, detuning $\Delta/\Omega$, pulse length and drive phase.

**Experiments:** (1) Raise $\Omega/\omega_0$ until the RWA curve misses the exact one by 10 %. (2) What limits the maximal excitation when $\Delta=\Omega$? (3) For a strong drive, does the drive phase matter? Should it in the RWA?
""" + WIDGET_NOTE,
    lab_code=r'''
def drive_exact(ratio, delta, periods, phase=0.0, per_cycle=60):
    """Excited-state population; time in Rabi periods; omega0 = 1, Omega = ratio, detuning = delta*ratio. Midpoint propagator."""
    T = periods * 2 * np.pi / ratio; wd = 1 + delta * ratio
    n = int(np.ceil(T / (2 * np.pi) * per_cycle * max(1, wd))); dt = T / n
    a, b = 0j, 1 + 0j; P = np.empty(n + 1); P[0] = 0
    f = ratio * np.cos(wd * (np.arange(n) + 0.5) * dt + phase)
    nrm = np.sqrt(0.25 + f**2); c, s = np.cos(nrm * dt), np.sin(nrm * dt) / nrm
    for j in range(n):
        a, b = (c[j] - 0.5j * s[j]) * a - 1j * f[j] * s[j] * b, (c[j] + 0.5j * s[j]) * b - 1j * f[j] * s[j] * a
        P[j + 1] = abs(a) ** 2
    return np.linspace(0, periods, n + 1), P

def lab_driven_qubit(ratio=0.1, delta=0.0, periods=2.0, phase=0.0):
    t, P = drive_exact(ratio, delta, periods, phase)
    W = np.sqrt(1 + delta**2); rwa = np.sin(np.pi * W * t) ** 2 / W**2
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(t, P, lw=1.2, label="exact"); ax.plot(t, rwa, "k--", lw=1, label="RWA (Rabi formula)")
    ax.set(xlabel="time (Rabi periods $2\\pi/\\Omega$)", ylabel="$P_e$", ylim=(-0.02, 1.05), title=f"$\\Omega/\\omega_0={ratio:.3g}$, $\\Delta/\\Omega={delta:g}$"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
    print(f"largest deviation from the RWA: {np.abs(P - rwa).max():.3f}; maximal excitation {P.max():.3f} (RWA {1 / W**2:.3f})")

try:
    import ipywidgets as widgets
    widgets.interact(lab_driven_qubit, ratio=widgets.FloatLogSlider(value=0.1, base=10, min=-2, max=0, step=0.05, continuous_update=False),
                     delta=widgets.FloatSlider(value=0, min=-3, max=3, step=0.05, continuous_update=False),
                     periods=widgets.FloatSlider(value=2, min=0.5, max=5, step=0.25, continuous_update=False),
                     phase=widgets.FloatSlider(value=0, min=0, max=6.28, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_driven_qubit()
''',
    rw_title="a $\\pi$ pulse that forgives errors",
    rw_md=r"""
**Problem.** A 5 GHz superconducting qubit is flipped by a 20 ns microwave $\pi$ pulse, so $\Omega/2\pi=25$ MHz. (a) How large is the error of the rotating-wave approximation? (b) The pulse amplitude drifts by a few per cent: which range of amplitudes keeps the flip probability above 99 %? (c) Can a smarter pulse sequence
widen this range?

**Method.** (a) Integrate the full laboratory-frame Hamiltonian. (b) In the RWA an amplitude error $\epsilon$ gives $P=\cos^2(\pi\epsilon/2)$. (c) Replace the pulse by Levitt and Freeman's (1979) composite pulse from NMR, $90^\circ_x\,180^\circ_y\,90^\circ_x$, and compute the product of the three rotations. Its error is of *fourth* order in $\epsilon$.
""",
    rw_code=r'''
from scipy.optimize import brentq

f_q, t_pi = 5.0e9, 20e-9
ratio_q = 1 / (2 * t_pi) / f_q                                     # Omega/omega_0
t_lab, P_lab = drive_exact(ratio_q, 0.0, 0.5, per_cycle=200)
rwa_error = 1 - P_lab[-1]
print(f"(a) Omega/omega_0 = {ratio_q:.4f}; pi pulse in the laboratory frame: P = {P_lab[-1]:.6f}, error {rwa_error:.1e}")

def rotation(theta, axis):
    s_ax = {"x": np.array([[0, 1], [1, 0]]), "y": np.array([[0, -1j], [1j, 0]])}[axis]
    return np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * s_ax

def flip_probability(eps, sequence):
    """Flip probability if every rotation angle is wrong by the factor 1 + eps (pulses applied left to right)."""
    U = np.eye(2)
    for deg, axis in sequence:
        U = rotation(np.radians(deg) * (1 + eps), axis) @ U
    return abs(U[1, 0]) ** 2

seq_simple, seq_levitt = [(180, "x")], [(90, "x"), (180, "y"), (90, "x")]
print("(b,c) amplitude error    simple pi pulse    composite 90x-180y-90x")
for ep in (0.0, 0.02, 0.05, 0.10, 0.20):
    print(f"        {100 * ep:4.0f} %            {flip_probability(ep, seq_simple):.6f}           {flip_probability(ep, seq_levitt):.6f}")
tol_simple = brentq(lambda ep: flip_probability(ep, seq_simple) - 0.99, 1e-3, 0.5)
tol_levitt = brentq(lambda ep: flip_probability(ep, seq_levitt) - 0.99, 1e-3, 0.45)
order_err = [np.log2((1 - flip_probability(0.1, q_seq)) / (1 - flip_probability(0.05, q_seq))) for q_seq in (seq_simple, seq_levitt)]
print(f"P > 99 % for amplitude errors up to {100 * tol_simple:.1f} % (simple) and {100 * tol_levitt:.1f} % (composite)")
print(f"order of the error in eps: {order_err[0]:.2f} and {order_err[1]:.2f}")
''',
    rw_md2=r"""
**Conclusion.** For $\Omega/\omega_0=0.5$ % the counter-rotating term hardly matters, so designing pulses in the rotating frame is safe. A simple $\pi$ pulse tolerates an amplitude error of about 6 %. The composite pulse tolerates three times more, because the errors of the outer pulses cancel to leading order. It costs twice the time, during which the qubit
also relaxes (ADV-07). Composite pulses were invented to cope with inhomogeneous fields in NMR magnets, and are now a standard tool in quantum computing.
""",
    checks=["checks[\"real problem: composite pi pulse (error order 2 -> 4, wider tolerance)\"] = rwa_error < 1e-3 and abs(order_err[0] - 2) < 0.1 and abs(order_err[1] - 4) < 0.15 and tol_levitt > 2.5 * tol_simple"])
