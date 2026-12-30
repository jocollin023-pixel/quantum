"""Additions for Module 6 (SC-01 ... SC-03)."""
from common import WIDGET_NOTE, widget_block
ADDS = {}

ADDS["sc01"] = dict(
    lab_title="design a potential and measure its reflectivity",
    lab_md=r"""
A potential step of height $V_R$ with an additional barrier (or well) in front of it, all edges rounded over a length $s$ ($\hbar=m=1$). Reflection and transmission come from sliced transfer matrices. Parameters: step height, barrier height, barrier width, edge length and the marked energy.

**Experiments:** (1) No barrier: how does the reflection above the step decrease when the edge becomes smooth? (2) Choose $V_R=2$, energy 3, and find a layer that *suppresses* the reflection (an antireflection coating). (3) For $E<V_R$, check that $R=1$ whatever the barrier. (4) Use a negative barrier: does an attractive well reflect?
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_step_barrier(step=2.0, barrier=0.0, width=1.5, smooth=0.05, energy=3.0):
    lo, hi = -width - 8 * smooth, 8 * smooth
    n = 500; edges = np.linspace(lo, hi, n + 1); mid = (edges[1:] + edges[:-1]) / 2; h = edges[1] - edges[0]
    up = lambda x: 0.5 * (1 + np.tanh(x / smooth))
    v = barrier * (up(mid + width) - up(mid)) + step * up(mid)
    def reflect(e):
        k1, k2 = np.sqrt(2 * e), np.sqrt(2 * (e - step) + 0j)
        psi, dpsi = np.ones_like(e, complex), 1j * k2                       # transmitted wave, integrated from right to left
        for vj in v[::-1]:
            q = np.sqrt(2 * (e - vj) + 0j) + 1e-12; c, s = np.cos(q * h), np.sin(q * h)
            psi, dpsi = c * psi - s / q * dpsi, q * s * psi + c * dpsi
        a, b = (psi + dpsi / (1j * k1)) / 2, (psi - dpsi / (1j * k1)) / 2
        return np.abs(b / a) ** 2, np.real(k2) / k1 / np.abs(a) ** 2
    es = np.linspace(0.02, 8, 400); r, t = reflect(es); r0, t0 = reflect(np.array([energy]))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    pad = np.r_[lo - 2, lo, mid, hi, hi + 2]; ax[0].plot(pad, np.r_[0, 0, v, step, step]); ax[0].axhline(energy, color="C3"); ax[0].set(xlabel="$x$", ylabel="$V$")
    ax[1].plot(es, r, label="$R$"); ax[1].plot(es, t, label="$T$"); ax[1].axvline(energy, color="C3", lw=0.8)
    ax[1].set(xlabel="$E$", ylim=(-0.02, 1.02)); ax[1].legend(); plt.tight_layout(); plt.show()
    print(f"R = {r0[0]:.5f}, T = {t0[0]:.5f}, R + T - 1 = {r0[0] + t0[0] - 1:.1e}")
''' + widget_block("lab_step_barrier", step=(2.0, -3.0, 6.0, 0.1), barrier=(0.0, -5.0, 6.0, 0.1), width=(1.5, 0.1, 4.0, 0.05), smooth=(0.05, 0.01, 1.0, 0.01), energy=(3.0, 0.1, 8.0, 0.1)),
    rw_title="a bottle for neutrons",
    rw_md=r"""
**Problem.** The lifetime of the free neutron (about 880 s) is measured by storing ultracold neutrons in a material bottle. Which neutrons does a nickel wall reflect? The bottle is made of aluminium with a thin nickel coating: how thick must the coating be so that a 150 neV neutron tunnels through it less than once in $10^{4}$ wall collisions?

**Model.** A slow neutron has a wavelength much longer than the atomic spacing, so matter acts as a constant potential (Fermi pseudopotential)
$$V=\frac{2\pi\hbar^2}{m_n}\,n\,b,$$
where $n$ is the number density of nuclei and $b$ the bound coherent scattering length: 10.3 fm for Ni and 3.45 fm for Al. The wall is therefore a barrier of thickness $d$ (Ni) followed by a lower step (Al): exactly the structure of §4.2. We match the waves at both interfaces and compare with the estimate $e^{-2\kappa d}$. Absorption is neglected.
""",
    rw_code=r'''
from scipy import constants as SI
from scipy.optimize import brentq as brentq_ucn

def fermi_potential(density, molar_mass, b_fm):
    """Fermi pseudopotential in neV; density in g/cm^3, molar mass in g/mol."""
    n_dens = density * 1e6 / molar_mass * SI.N_A
    return 2 * np.pi * SI.hbar**2 * n_dens * b_fm * 1e-15 / SI.m_n / SI.e * 1e9

V_wall = {"Ni": fermi_potential(8.908, 58.693, 10.3), "Al": fermi_potential(2.70, 26.982, 3.449)}
for el, vv in V_wall.items():
    print(f"{el}: V = {vv:.0f} neV, critical velocity {np.sqrt(2 * vv * 1e-9 * SI.e / SI.m_n):.2f} m/s, "
          f"temperature equivalent {vv * 1e-9 * SI.e / SI.k * 1e3:.1f} mK, height in gravity {vv * 1e-9 * SI.e / (SI.m_n * SI.g):.2f} m")

def coating_T(E_neV, d_nm):
    """Transmission vacuum -> Ni film (thickness d) -> bulk Al for normal incidence, by exact matching."""
    kk = lambda V: np.sqrt(2 * SI.m_n * (E_neV - V) * 1e-9 * SI.e + 0j) / SI.hbar * 1e-9          # 1/nm
    k1, k2, k3 = kk(0), kk(V_wall["Ni"]), kk(V_wall["Al"])
    c, s = np.cos(k2 * d_nm), np.sin(k2 * d_nm)
    amp = 2 * k1 / ((k1 + k3) * c - 1j * (k2 + k1 * k3 / k2) * s)
    return np.real(k3) / np.real(k1) * np.abs(amp) ** 2

E_ucn = 150.0
kap_ucn = np.sqrt(2 * SI.m_n * (V_wall["Ni"] - E_ucn) * 1e-9 * SI.e) / SI.hbar * 1e-9
print(f"\n150 neV neutron: velocity {np.sqrt(2 * E_ucn * 1e-9 * SI.e / SI.m_n):.2f} m/s, penetration depth 1/kappa = {1 / kap_ucn:.1f} nm")
for d_ni in (0, 20, 50, 100, 200):
    print(f"Ni thickness {d_ni:4d} nm: loss per collision {coating_T(E_ucn, d_ni):.2e}   (exp(-2 kappa d) = {np.exp(-2 * kap_ucn * d_ni):.2e})")
d_min = brentq_ucn(lambda d: np.log(coating_T(E_ucn, d) / 1e-4), 10, 300)
print(f"required thickness for 1e-4: {d_min:.0f} nm")
E_scan = np.linspace(1, 400, 800); plt.figure(figsize=(7.5, 3.6))
for d_ni in (20, 50, 100):
    plt.semilogy(E_scan, [coating_T(e, d_ni) if e > V_wall["Al"] else np.nan for e in E_scan], label=f"{d_ni} nm")
plt.axvline(V_wall["Ni"], color="k", ls=":"); plt.axvline(V_wall["Al"], color="0.6", ls=":"); plt.axhline(1e-4, color="C3", lw=0.8)
plt.xlabel("neutron energy (neV); dotted: Al and Ni potentials"); plt.ylabel("transmission into the wall"); plt.ylim(1e-9, 2); plt.legend(title="Ni coating"); plt.tight_layout(); plt.show()
''',
    rw_md2=r"""
**Conclusion.** Nickel reflects neutrons below 245 neV (slower than about 6.9 m/s) at *every* angle of incidence, so a nickel bottle can store them; aluminium alone holds only neutrons below 54 neV. For 150 neV the wave penetrates about 15 nm into the nickel, and a coating of only 78 nm reduces the tunnelling loss to $10^{-4}$ per collision. The simple estimate $e^{-2\kappa d}$ has the right slope but is too small by a factor of about 4,
because it leaves out the matching prefactor. In real bottles the losses are dominated by absorption and inelastic scattering in the first nanometres (often by hydrogen on the surface) and by neutrons just below the critical velocity. The same three numbers show why such neutrons are special: 245 neV corresponds to a temperature of 3 mK, or to a height of only 2.4 m in the Earth's gravitational field.
""",
    checks=['checks["real problem: UCN mirror (Ni 240-256 neV, Al 54 neV, thickness gives 1e-4)"] = 240 < V_wall["Ni"] < 256 and abs(V_wall["Al"] - 54) < 1.5 and abs(coating_T(E_ucn, d_min) / 1e-4 - 1) < 1e-6 and coating_T(40.0, 50) == 0'])

ADDS["sc02"] = dict(
    lab_title="a biased double barrier in real units",
    lab_md=r"""
Transmission through a GaAs/AlGaAs double barrier with an applied voltage (linear potential drop). Parameters: the two barrier thicknesses, the well width, the barrier height and the voltage.

**Experiments:** (1) Without voltage, make the barriers unequal. How does the peak transmission change? (2) Apply a voltage to *symmetric* barriers: the resonance shifts down, but why does its peak fall below 1? (3) Restore the peak by changing one barrier. Which one, and by how much? This is the design rule for a real diode.
""" + WIDGET_NOTE,
    lab_code=r'''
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
''' + widget_block("lab_biased_diode", left_nm=(3.0, 1.0, 6.0, 0.1), right_nm=(3.0, 1.0, 6.0, 0.1), well_nm=(5.0, 2.0, 12.0, 0.25), height_meV=(300, 100, 1000, 10), volt=(0.1, 0.0, 0.5, 0.01)),
    rw_title="the current of a resonant-tunnelling diode, in amperes",
    rw_md=r"""
**Problem.** A circuit designer needs numbers: at which voltage does an Al$_{0.3}$Ga$_{0.7}$As/GaAs diode (barriers 3 nm, well 5 nm) reach its peak current, how large is the current density, and does the negative differential resistance survive at room temperature?

**Method.** §5.5 used dimensionless units at $T=0$. Here we use SI units and a finite temperature (Tsu–Esaki formula):
$$J(U)=\frac{e\,m^*k_BT}{2\pi^2\hbar^3}\int_0^\infty T(E,U)\,\ln\!\frac{1+e^{(E_F-E)/k_BT}}{1+e^{(E_F-E-eU)/k_BT}}\,dE ,$$
with $m^*=0.067\,m_e$, barrier height 0.25 eV and $E_F=50$ meV in the contacts (kept fixed for both temperatures). The voltage drops linearly across the structure. The model is fully coherent: it contains no phonons, no space charge and no resistance of the contacts.
""",
    rw_code=r'''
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
''',
    rw_md2=r"""
**Conclusion.** The coherent model predicts a peak near 0.12 V with a current density of order $2\times10^5$ A/cm$^2$, that is, about 2 mA for a 1 µm$^2$ device. The peak lies below the estimate $2E_r/e=0.164$ V because the current is already largest when the resonance passes through the occupied states, before it reaches the band edge. Negative differential resistance survives at 300 K, but the peak-to-valley ratio falls from 11 to 4.4, since
hot electrons flow above the resonance. Treat the peak voltage as a *minimum*: in a real diode, part of the voltage drops across the contacts and depletion layers. The valley current is also underestimated, because scattering by phonons and rough interfaces opens additional paths. Measured ratios are therefore usually lower than the coherent prediction.
""",
    checks=['checks["real problem: RTD in SI units (peak below 2E_r/e, NDR at 77 K and 300 K, weaker at 300 K)"] = 0.7 * 2 * E_res0 < rtd_out[77][0] <= 2 * E_res0 * 1.1 and rtd_out[77][2] > rtd_out[300][2] > 1'])

ADDS["sc03"] = dict(
    lab_title="partial waves of a spherical well",
    lab_md=r"""
Scattering from $V=-V_0$ (or $+V_0$) for $r<R$, in units $\hbar^2/2\mu=1$. Phase shifts come from matching spherical Bessel functions. Parameters: strength (negative: repulsive), radius, wave number and the number of partial waves.

**Experiments:** (1) Lower $k$ until the angular distribution is flat. Which condition on $kR$ applies? (2) Vary the strength at $k=0.2$ and find the values with a huge cross section. What happens to the bound states there? (3) Use too few partial waves at large $kR$: is the optical theorem still satisfied? (4) Find a strength where the low-energy cross section almost vanishes (Ramsauer–Townsend effect).
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_partial_waves(strength=4.0, radius=1.0, k=1.0, l_max=6):
    from scipy.special import spherical_jn, spherical_yn, eval_legendre
    ls = np.arange(l_max + 1)
    def tan_delta(kk):
        """tan(delta_l) for an array of wave numbers, shape (l, k)."""
        out = []
        for l in ls:
            q = np.sqrt(kk**2 + strength + 0j) + 1e-10
            j_in, dj_in = spherical_jn(l, q * radius), spherical_jn(l, q * radius, True)
            j, dj, y, dy = (spherical_jn(l, kk * radius), spherical_jn(l, kk * radius, True), spherical_yn(l, kk * radius), spherical_yn(l, kk * radius, True))
            out.append(np.real((kk * dj * j_in - q * dj_in * j) / (kk * dy * j_in - q * dj_in * y)))
        return np.array(out)
    ks = np.linspace(0.02, 8, 300); td = tan_delta(ks); s_l = 4 * np.pi / ks**2 * (2 * ls[:, None] + 1) * td**2 / (1 + td**2)
    d0 = np.arctan(tan_delta(np.array([k]))[:, 0]); th = np.linspace(0, np.pi, 300)
    f = sum((2 * l + 1) * np.exp(1j * d) * np.sin(d) * eval_legendre(l, np.cos(th)) for l, d in zip(ls, d0)) / k
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].semilogy(ks, s_l.sum(0), "k", label="total")
    for l in ls[:4]:
        ax[0].semilogy(ks, s_l[l], lw=1, label=f"$\\ell={l}$")
    top = s_l.sum(0).max(); ax[0].axvline(k, color="r", lw=0.8); ax[0].set(xlabel="$k$", ylabel="$\\sigma$", ylim=(top * 1e-5, top * 2)); ax[0].legend(fontsize=8)
    ax[1].plot(np.degrees(th), np.abs(f) ** 2); ax[1].set(xlabel="scattering angle (degrees)", ylabel="$d\\sigma/d\\Omega$", title=f"$k={k:g}$", ylim=(0, None)); plt.tight_layout(); plt.show()
    sig = 4 * np.pi / k**2 * np.sum((2 * ls + 1) * np.sin(d0) ** 2)
    print(f"sigma = {sig:.4f} (geometric pi R^2 = {np.pi * radius**2:.3f}); optical theorem 4 pi Im f(0)/k = {4 * np.pi / k * f[0].imag:.4f}; largest partial wave included contributes {4 * np.pi / k**2 * (2 * l_max + 1) * np.sin(d0[-1])**2:.1e}")
''' + widget_block("lab_partial_waves", strength=(4.0, -30.0, 30.0, 0.1), radius=(1.0, 0.3, 3.0, 0.1), k=(1.0, 0.1, 8.0, 0.1), l_max=(6, 0, 25, 1)),
    rw_title="slow neutrons on protons, and the hidden spin dependence",
    rw_md=r"""
**Problem.** Water slows down neutrons in a reactor because neutrons scatter strongly from protons. The measured cross section for slow neutrons on free protons is about 20.4 barn. The deuteron, the only bound np state, has spin 1. If the force in this spin state were the whole story, how large would the cross section be? What does the difference tell us?

**Method.** Each spin state is modelled by a square well, whose depth and radius are fitted to the measured scattering length $a$ and effective range $r_0$: $a_t=5.42$ fm, $r_t=1.76$ fm (triplet), $a_s=-23.7$ fm, $r_s=2.75$ fm (singlet). For a well with $K_0R=\sqrt{2\mu V_0}R/\hbar$,
$$a=R\left(1-\frac{\tan K_0R}{K_0R}\right),\qquad r_0=R-\frac{1}{K_0^2a}-\frac{R^3}{3a^2}.$$
With *unpolarized* particles, $\sigma=\tfrac34\sigma_t+\tfrac14\sigma_s$. Only the s wave matters below 10 MeV, as we check. The deuteron energy is a prediction, not an input.
""",
    rw_code=r'''
from scipy import constants as SI
from scipy.optimize import brentq as brentq_np, fsolve
from scipy.special import spherical_jn, spherical_yn

mu_np = SI.m_n * SI.m_p / (SI.m_n + SI.m_p)
h2_2mu = SI.hbar**2 / (2 * mu_np) / (1e6 * SI.e) * 1e30                     # MeV fm^2

def fit_well(a, r0, K_guess, R_guess):
    """Depth (MeV) and radius (fm) of the square well with scattering length a and effective range r0."""
    eqs = lambda p: (np.cos(p[0]) * (a - p[1]) + p[1] * np.sin(p[0]) / p[0], p[1] - p[1] ** 2 / (p[0] ** 2 * a) - p[1] ** 3 / (3 * a**2) - r0)
    (x, R), info, ok, msg = fsolve(eqs, (K_guess, R_guess), full_output=True, xtol=1e-13)
    assert ok == 1, msg
    return h2_2mu * (x / R) ** 2, R

wells = {"triplet": fit_well(5.42, 1.76, 1.8, 2.0), "singlet": fit_well(-23.7, 2.75, 1.5, 2.6)}

def sigma_l(E_lab, V0, R, l):
    """Partial cross section in barn; E_lab in MeV (proton at rest)."""
    k = np.sqrt(E_lab * mu_np / SI.m_n / h2_2mu); q = np.sqrt(k**2 + V0 / h2_2mu)
    j_in, dj_in = spherical_jn(l, q * R), q * spherical_jn(l, q * R, True)
    num = k * spherical_jn(l, k * R, True) * j_in - dj_in * spherical_jn(l, k * R)
    den = k * spherical_yn(l, k * R, True) * j_in - dj_in * spherical_yn(l, k * R)
    return 4 * np.pi / k**2 * (2 * l + 1) * num**2 / (num**2 + den**2) * 0.01   # fm^2 -> barn

for chan, (V0, R) in wells.items():
    print(f"{chan}: V0 = {V0:.2f} MeV, R = {R:.3f} fm, K0 R / (pi/2) = {np.sqrt(V0 / h2_2mu) * R / (np.pi / 2):.3f}")
V0t, Rt = wells["triplet"]
E_deut = brentq_np(lambda Eb: np.sqrt(V0t - Eb) / np.tan(np.sqrt((V0t - Eb) / h2_2mu) * Rt) + np.sqrt(Eb), 0.1, 10)
print(f"triplet bound state: {E_deut:.3f} MeV (measured deuteron binding energy 2.225 MeV)")
def sigma_np(E_lab, l=0):
    return 0.75 * sigma_l(E_lab, *wells["triplet"], l) + 0.25 * sigma_l(E_lab, *wells["singlet"], l)
sig_low, sig_trip = sigma_np(1e-6), sigma_l(1e-6, *wells["triplet"], 0)
print(f"\nslow neutrons (1 eV): spin-independent guess {sig_trip:.2f} b; with both spin states {sig_low:.2f} b")
print("E_lab (MeV)   sigma s wave (b)   p-wave share")
for E_np in (0.01, 0.1, 1.0, 5.0, 10.0):
    print(f"{E_np:9.2f}   {sigma_np(E_np):14.3f}   {sigma_np(E_np, 1) / sigma_np(E_np):12.1e}")
Es_np = np.logspace(-5, 1, 200)
plt.figure(figsize=(7.5, 3.8)); plt.loglog(Es_np, sigma_np(Es_np), "k", label="unpolarized")
plt.loglog(Es_np, sigma_l(Es_np, *wells["triplet"], 0), "--", label="triplet only"); plt.loglog(Es_np, sigma_l(Es_np, *wells["singlet"], 0), ":", label="singlet only")
plt.xlabel("laboratory neutron energy (MeV)"); plt.ylabel("$\\sigma$ (barn)"); plt.legend(); plt.tight_layout(); plt.show()
''',
    rw_md2=r"""
**Conclusion.** The triplet force that binds the deuteron gives only 3.7 b for slow neutrons. The measured 20.4 b requires a second, much larger contribution (about 70 b in the singlet state, with weight ¼). This is how Wigner explained the data in 1935: nuclear forces depend on spin. The singlet well has 92 % of the depth needed for a bound state, so the np system with spin 0 is *almost* bound, and this near miss makes the scattering length
large and negative. The triplet well predicts the deuteron energy to better than 1 % from scattering data alone. The cross section falls to about 4.3 b at 1 MeV and 0.9 b at 10 MeV, so fast neutrons travel much farther in water than slow ones. In real water at thermal energies the proton is bound in a molecule, which raises the cross section further.
""",
    checks=['checks["real problem: np scattering 20.4 b needs the singlet state; deuteron energy within 3%"] = abs(sig_low - 20.4) < 0.2 and sig_trip < 4 and abs(E_deut / 2.225 - 1) < 0.03 and sigma_np(5.0, 1) / sigma_np(5.0) < 0.05'])
