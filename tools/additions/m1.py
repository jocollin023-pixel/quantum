"""Additions for Module 1 (QM-00 ... QM-08)."""
WIDGET_NOTE = ("Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once "
               "with the default values.")
ADDS = {}

ADDS["qm00"] = dict(
    lab_title="step size, stencil and noise",
    lab_md=r"""
The error of a finite-difference derivative has a truncation part $\propto h^p$ and a noise part $\propto\epsilon/h^d$ ($d$ = derivative order). Four parameters
control their competition: the function, the stencil, the point $x_0$ and the noise level $\epsilon$ of the function values.

**Experiments:** (1) Raise the noise from $10^{-16}$ to $10^{-6}$ and watch the optimal step move. (2) Switch from the 3-point to the 5-point stencil: when does the higher order stop helping?
""" + WIDGET_NOTE,
    lab_code=r'''
import numpy as np
import matplotlib.pyplot as plt

def lab_derivative(func="sin(x)", x0=1.0, stencil="3-point", log10_noise=-16.0):
    fs = {"sin(x)": (np.sin, lambda x: -np.sin(x)), "exp(x)": (np.exp, np.exp),
          "1/(1+x^2)": (lambda x: 1 / (1 + x**2), lambda x: (6 * x**2 - 2) / (1 + x**2) ** 3)}
    f, d2 = fs[func]
    w = {"3-point": ([1, -2, 1], [-1, 0, 1], 2), "5-point": ([-1/12, 4/3, -5/2, 4/3, -1/12], [-2, -1, 0, 1, 2], 4)}[stencil]
    rng = np.random.default_rng(0)
    eps = max(10.0**log10_noise, np.finfo(float).eps)
    hs = np.logspace(-6, 0, 121)
    err = []
    for h in hs:
        vals = [f(x0 + k * h) + 10.0**log10_noise * rng.standard_normal() for k in w[1]]
        err.append(abs(np.dot(w[0], vals) / h**2 - d2(x0)) + 1e-18)
    err = np.array(err)
    ib = np.argmin(err)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(hs, err, lw=1)
    ax.loglog(hs, 4 * eps * abs(f(x0)) / hs**2, "k--", lw=0.8, label="noise $\\sim4\\epsilon|f|/h^2$")
    ax.loglog(hs, err[-20] * (hs / hs[-20]) ** w[2], "k:", lw=0.8, label=f"truncation $\\propto h^{w[2]}$")
    ax.plot(hs[ib], err[ib], "ro", label=f"best: h = {hs[ib]:.1e}, error {err[ib]:.1e}")
    ax.set(xlabel="$h$", ylabel="error of $f''(x_0)$", title=f"{func}, {stencil} stencil, noise $10^{{{log10_noise:.0f}}}$", ylim=(1e-13, 1e3))
    ax.legend(fontsize=8); plt.show()

try:
    import ipywidgets as widgets
    widgets.interact(lab_derivative, func=["sin(x)", "exp(x)", "1/(1+x^2)"], stencil=["3-point", "5-point"],
                     x0=widgets.FloatSlider(value=1.0, min=-3, max=3, step=0.1, continuous_update=False),
                     log10_noise=widgets.FloatSlider(value=-16, min=-16, max=-3, step=0.5, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_derivative()
''',
    rw_title="the vibrational frequency of H$_2$ from noisy energies",
    rw_md=r"""
**Problem.** Quantum-chemistry programs return a molecule's energy $E(R)$ at chosen bond lengths, with noise from the finite convergence threshold of the self-consistent iterations. To obtain the
vibrational wavenumber, one needs $k=E''(R_e)$ from finite differences and then $\tilde\nu=\frac1{2\pi c}\sqrt{k/\mu}$. *Which displacement $h$ should one use?*

**Model.** We stand in for the electronic-structure program with a Morse potential $E(R)=D_e(1-e^{-a(R-R_e)})^2$ for H$_2$ ($D_e=4.747$ eV, $a=1.9426$ Å$^{-1}$, $R_e=0.7414$ Å), whose exact
curvature is $k=2D_ea^2$. To the energies we add random noise of $10^{-8}$ Hartree, a typical convergence threshold. The spectroscopic value is $\omega_e=4401.2$ cm$^{-1}$ (Huber and Herzberg, 1979).

**Theory.** Minimizing $\frac{h^2}{12}E''''+\frac{\sqrt6\,\epsilon}{h^2}$ gives $h_\text{opt}=\big(12\sqrt6\,\epsilon/|E''''|\big)^{1/4}$, with $E''''(R_e)=14D_ea^4$ for the Morse potential.
""",
    rw_code=r'''
from scipy import constants as C

mu_H2 = 1.00782503 / 2 * C.atomic_mass                       # reduced mass of H2, kg
De_J, a_M, Re = 4.747 * C.e, 1.9426e10, 0.7414e-10            # Morse parameters (SI)
E_morse = lambda R: De_J * (1 - np.exp(-a_M * (R - Re))) ** 2
k_exact = 2 * De_J * a_M**2
to_cm = lambda k: np.sqrt(k / mu_H2) / (2 * np.pi * C.c * 100)
noise_J = 1e-8 * C.physical_constants["Hartree energy"][0]
E4 = 14 * De_J * a_M**4
h_opt = (12 * np.sqrt(6) * noise_J / E4) ** 0.25

rng_h2 = np.random.default_rng(1)
def nu_fd(h, n_rep=200):
    """Mean and spread of the wavenumber (cm^-1) from noisy 3-point differences."""
    vals = []
    for _ in range(n_rep):
        e = [E_morse(Re + s * h) + noise_J * rng_h2.standard_normal() for s in (-1, 0, 1)]
        vals.append(to_cm((e[0] - 2 * e[1] + e[2]) / h**2))
    return np.mean(vals), np.std(vals)

print(f"exact Morse frequency: {to_cm(k_exact):.2f} cm^-1  (experimental omega_e = 4401.2 cm^-1)")
print(f"predicted optimal displacement: h = {h_opt * 1e10:.4f} Angstrom")
print("  h (A)     mean nu (cm^-1)   spread    bias")
rw_h = {}
for hA in (0.001, 0.003, h_opt * 1e10, 0.02, 0.05, 0.1):
    m, sd = nu_fd(hA * 1e-10); rw_h[hA] = (m, sd)
    print(f"{hA:8.4f}   {m:12.2f}     {sd:7.2f}   {m - to_cm(k_exact):+7.2f}")
rw_total = {hA: np.hypot(m - to_cm(k_exact), sd) for hA, (m, sd) in rw_h.items()}
rw_best = min(rw_total, key=rw_total.get)
print(f"smallest total error at h = {rw_best:.4f} A")
''',
    rw_md2=r"""
**Conclusion.** Too small a step amplifies the $10^{-8}$ Hartree noise into errors of tens of cm$^{-1}$; too large a step adds a truncation bias (about $+48$ cm$^{-1}$ at $0.1$ Å). The predicted optimum of
$\approx0.01$ Å keeps the error at the level of a wavenumber. That is why quantum-chemistry codes use displacements of about 0.005–0.01 Å for numerical Hessians: the same $h\sim\epsilon^{1/4}$ law as in §5, with an application.
""",
    checks=["checks[\"real problem: H2 frequency from noisy energies, optimal h near 0.01 A\"] = abs(to_cm(k_exact) - 4401.2) < 10 and 0.5 < rw_best / (h_opt * 1e10) < 2 and rw_total[rw_best] < 3"])

ADDS["qm01"] = dict(
    lab_title="a quantum well you can design",
    lab_md=r"""
Four parameters of a semiconductor quantum well (idealized with infinite walls): the well width, the effective mass, the state and the number of grid points. The left panel shows the levels and wave
functions in physical units (meV, nm); the right panel shows the finite-difference error of each level.

**Experiments:** (1) Find the width that gives a $1\to2$ transition at 10 µm for GaAs ($m^*=0.067$). (2) How many grid points does level 6 need for a 1 meV error? Compare with the $(k_nh)^2/12$ rule of §5.3.
""" + WIDGET_NOTE,
    lab_code=r'''
import scipy.linalg as sla_lab
from scipy import constants as C

def lab_well(L_nm=10.0, m_eff=0.067, n_states=4, N=60):
    Lw, m = L_nm * 1e-9, m_eff * C.m_e
    unit = C.hbar**2 / (m * Lw**2) / C.e * 1e3                 # energy unit hbar^2/(m L^2) in meV
    h = 1.0 / (N + 1)
    E, U = sla_lab.eigh_tridiagonal(np.full(N, 1 / h**2), np.full(N - 1, -0.5 / h**2), select="i", select_range=(0, n_states - 1))
    n = np.arange(1, n_states + 1)
    E_ex = (n * np.pi) ** 2 / 2 * unit
    E = E * unit
    xg = h * np.arange(1, N + 1) * L_nm
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    scale = 0.35 * (E_ex[-1] - E_ex[0] + 1e-9) / n_states if n_states > 1 else 0.3 * E_ex[0]
    for i in range(n_states):
        psi = U[:, i] / np.max(np.abs(U[:, i])) * np.sign(U[np.argmax(np.abs(U[:, i])), i])
        ax[0].axhline(E_ex[i], color=f"C{i}", lw=0.8, ls="--")
        ax[0].plot(xg, E[i] + scale * psi, color=f"C{i}")
        ax[0].text(L_nm * 1.02, E_ex[i], f"n={i+1}: {E_ex[i]:.1f} meV", fontsize=8, va="center")
    ax[0].set(xlabel="$x$ (nm)", ylabel="$E$ (meV)", title=f"$L={L_nm:g}$ nm, $m^*={m_eff:g}\\,m_e$", xlim=(0, L_nm * 1.35))
    ax[1].semilogy(n, np.abs(E - E_ex), "o-", label="FD error")
    ax[1].semilogy(n, E_ex * (n * np.pi * h) ** 2 / 12, "k--", lw=0.8, label="prediction $E_n(k_nh)^2/12$")
    ax[1].set(xlabel="$n$", ylabel="|error| (meV)", title=f"N = {N} grid points"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    if n_states > 1:
        E21 = E_ex[1] - E_ex[0]
        print(f"E_2 - E_1 = {E21:.1f} meV  ->  absorption wavelength {C.h * C.c / (E21 * 1e-3 * C.e) * 1e6:.2f} um")

try:
    import ipywidgets as widgets
    widgets.interact(lab_well, L_nm=widgets.FloatSlider(value=10, min=2, max=40, step=0.5, continuous_update=False),
                     m_eff=widgets.FloatSlider(value=0.067, min=0.02, max=1.0, step=0.001, readout_format=".3f", continuous_update=False),
                     n_states=widgets.IntSlider(value=4, min=1, max=8, continuous_update=False),
                     N=widgets.IntSlider(value=60, min=10, max=400, step=10, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_well()
''',
    rw_title="designing an infrared detector (first estimate)",
    rw_md=r"""
**Problem.** A quantum-well infrared photodetector (QWIP) absorbs light by lifting an electron from the lowest to the second subband of a thin GaAs layer. Design a well that absorbs CO$_2$-laser
light ($\lambda=10.6$ µm). How thick must the GaAs layer be, and how precisely must it be grown?

**Model.** To first approximation, the layer is an infinite well with GaAs effective mass $m^*=0.067\,m_e$. Then
$E_2-E_1=\frac{3\pi^2\hbar^2}{2m^*L^2}=\frac{hc}\lambda$, so $L=\pi\hbar\sqrt{3/(2m^*E_{21})}$, and $\delta\lambda/\lambda=2\,\delta L/L$.

We solve for $L$ analytically, then check it by using the finite-difference solver of §5 inside a root search.
""",
    rw_code=r'''
from scipy.optimize import brentq

m_GaAs = 0.067 * C.m_e
lam_CO2 = 10.6e-6
E21 = C.h * C.c / lam_CO2
L_inf = np.pi * C.hbar * np.sqrt(3 / (2 * m_GaAs * E21))

def E21_fd(Lw, N=400):
    """E_2 - E_1 (J) from finite differences for a well of width Lw (m)."""
    h = 1 / (N + 1)
    e = sla_lab.eigh_tridiagonal(np.full(N, 1 / h**2), np.full(N - 1, -0.5 / h**2), eigvals_only=True, select="i", select_range=(0, 1))
    return (e[1] - e[0]) * C.hbar**2 / (m_GaAs * Lw**2)

L_fd = brentq(lambda x: E21_fd(x * 1e-9) - E21, 5, 30) * 1e-9
a_GaAs = 0.56533e-9                                             # GaAs lattice constant; one monolayer = a/2
print(f"photon energy {E21 / C.e * 1e3:.1f} meV")
print(f"well width: analytic {L_inf * 1e9:.3f} nm, finite differences {L_fd * 1e9:.3f} nm  ({L_inf / (a_GaAs / 2):.1f} monolayers)")
dlam = 2 * (a_GaAs / 2) / L_inf * lam_CO2
print(f"growth error of one monolayer (0.28 nm) shifts the absorption by {dlam * 1e6:.2f} um")
''',
    rw_md2=r"""
**Conclusion.** A 12 nm layer (about 42 monolayers) absorbs at 10.6 µm in this model, and a growth error of a single monolayer shifts the absorption by about 0.5 µm. Molecular-beam epitaxy controls thickness at the
monolayer level, which is just good enough. The infinite walls overestimate the energies: real barriers are only a few tenths of an eV high. QM-02 §8 repeats the design with finite barriers and finds a much thinner well.
""",
    checks=["checks[\"real problem: QWIP width for 10.6 um (FD = analytic)\"] = abs(L_fd / L_inf - 1) < 1e-4 and 11.5e-9 < L_inf < 12.5e-9"])

ADDS["qm02"] = dict(
    lab_title="barrier height, width and mass",
    lab_md=r"""
A finite well in physical units: the barrier height $V_0$, the width $L$ and the effective mass decide how many electron states are bound and where the first transition lies.

**Experiments:** (1) Make the well shallower until the second state disappears: which $V_0L^2$ is critical? (2) Compare the transition energy with the infinite-well estimate. When is it wrong by a factor of 2?
""" + WIDGET_NOTE,
    lab_code=r'''
import scipy.linalg as sla_lab
from scipy import constants as C

def fd_well(L_nm, V0_meV, m_eff, n_max=8, N=1200, pad_nm=12):
    """Bound states (meV) and wave functions of a finite well of width L_nm (walls at +-L/2)."""
    X = L_nm / 2 + pad_nm
    x = np.linspace(-X, X, N); h = x[1] - x[0]
    s = C.hbar**2 / (m_eff * C.m_e * (h * 1e-9) ** 2) / C.e * 1e3       # hbar^2/(m h^2) in meV
    V = np.where(np.abs(x) < L_nm / 2, -V0_meV, 0.0)
    V[np.isclose(np.abs(x), L_nm / 2, rtol=0, atol=h / 2)] = -V0_meV / 2
    E, U = sla_lab.eigh_tridiagonal(s + V, np.full(N - 1, -0.5 * s), select="i", select_range=(0, n_max - 1))
    keep = E < 0
    return x, V, E[keep], U[:, keep]

def lab_finite_well(V0_meV=250.0, L_nm=8.0, m_eff=0.067):
    x, V, E, U = fd_well(L_nm, V0_meV, m_eff)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, V, "k", lw=1.2)
    for i in range(len(E)):
        psi = U[:, i] / np.abs(U[:, i]).max()
        ax.plot(x, E[i] + 0.12 * V0_meV * psi, color=f"C{i}")
        ax.axhline(E[i], color=f"C{i}", ls="--", lw=0.7)
    ax.set(xlabel="$x$ (nm)", ylabel="$E$ (meV, measured from the barrier top)", title=f"{len(E)} bound states")
    plt.tight_layout(); plt.show()
    z0 = L_nm / 2 * 1e-9 * np.sqrt(2 * m_eff * C.m_e * V0_meV * 1e-3 * C.e) / C.hbar
    print(f"z0 = {z0:.2f}; predicted number of bound states ceil(2 z0/pi) = {int(np.ceil(2 * z0 / np.pi))}")
    if len(E) > 1:
        E_inf = 3 * np.pi**2 * C.hbar**2 / (2 * m_eff * C.m_e * (L_nm * 1e-9) ** 2) / C.e * 1e3
        print(f"E_2 - E_1 = {E[1] - E[0]:.1f} meV (infinite well: {E_inf:.1f} meV); wavelength {1239.84 / (E[1] - E[0]):.2f} um")
    else:
        print("only one bound state: no intersubband transition between bound states")

try:
    import ipywidgets as widgets
    widgets.interact(lab_finite_well, V0_meV=widgets.FloatSlider(value=250, min=20, max=1000, step=10, continuous_update=False),
                     L_nm=widgets.FloatSlider(value=8, min=2, max=25, step=0.25, continuous_update=False),
                     m_eff=widgets.FloatSlider(value=0.067, min=0.02, max=0.5, step=0.001, readout_format=".3f", continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_finite_well()
''',
    rw_title="the infrared detector with real barriers",
    rw_md=r"""
**Problem.** Redo the 10.6 µm QWIP design of QM-01 with realistic Al$_{0.3}$Ga$_{0.7}$As barriers. Their conduction-band offset to GaAs is a few tenths of an eV; we take $V_0=0.25$ eV and $m^*=0.067\,m_e$ everywhere
(neglecting the slightly heavier mass in the barrier). Is the second state still bound?

**Method.** Solve the transcendental quantization conditions of §4 (even: $\sqrt{z_0^2-z^2}=z\tan z$, odd: $\sqrt{z_0^2-z^2}=-z\cot z$) for a trial width, and use `brentq` to match $E_2-E_1=hc/\lambda$. Then check with finite differences.
""",
    rw_code=r'''
from scipy.optimize import brentq

V0_J, m_w = 0.25 * C.e, 0.067 * C.m_e
E21_target = C.h * C.c / 10.6e-6

def levels_exact(L_m):
    """Bound-state energies (J, from the well bottom) from the exact quantization conditions."""
    a = L_m / 2
    z0 = a * np.sqrt(2 * m_w * V0_J) / C.hbar
    out = []
    for j in range(int(np.ceil(2 * z0 / np.pi))):
        lo, hi = j * np.pi / 2 + 1e-10, min((j + 1) * np.pi / 2 - 1e-10, z0)
        f = (lambda z: np.sqrt(z0**2 - z**2) - z * np.tan(z)) if j % 2 == 0 else (lambda z: np.sqrt(z0**2 - z**2) + z / np.tan(z))
        z = brentq(f, lo, hi)
        out.append((C.hbar * z / a) ** 2 / (2 * m_w))
    return np.array(out)

def E21_exact(L_m):
    e_dw = levels_exact(L_m)
    return e_dw[1] - e_dw[0]

L_min = np.pi * C.hbar / np.sqrt(2 * m_w * V0_J)              # below this width only one state is bound
L_design = brentq(lambda x: E21_exact(x) - E21_target, 1.05 * L_min, 14e-9)
e_dw = levels_exact(L_design)
x_fd, V_fd, E_fd, _ = fd_well(L_design * 1e9, 250.0, 0.067, N=4801, pad_nm=20)
print(f"second state is bound only for L > {L_min * 1e9:.2f} nm")
print(f"design width: {L_design * 1e9:.3f} nm  (infinite-well estimate: 12.00 nm)")
print(f"E_1 = {e_dw[0] / C.e * 1e3:.1f} meV, E_2 = {e_dw[1] / C.e * 1e3:.1f} meV above the well bottom; barrier top at 250 meV")
print(f"finite-difference check: E_2 - E_1 = {E_fd[1] - E_fd[0]:.2f} meV vs target {E21_target / C.e * 1e3:.2f} meV")
print(f"margin: the upper state lies {250 - e_dw[1] / C.e * 1e3:.1f} meV below the barrier top")
''',
    rw_md2=r"""
**Conclusion.** Finite barriers cut the required width from 12.0 to about 8.4 nm: evanescent tails in the barriers lower the confinement energy, so the well must be thinner for the same transition. The upper state is still bound by about 90 meV.
Real QWIPs often place it *near* the barrier top, so that the excited electron escapes easily and is collected as photocurrent. This trade-off between absorption and escape is exactly what the slider for $V_0$ lets you explore.
""",
    checks=["checks[\"real problem: QWIP with finite barriers (exact = FD, 8-9 nm)\"] = abs((E_fd[1] - E_fd[0]) - E21_target / C.e * 1e3) < 0.5 and 8e-9 < L_design < 9e-9"])

ADDS["qm03"] = dict(
    lab_title="a molecular vibration",
    lab_md=r"""
A harmonic oscillator described by the parameters a spectroscopist uses: wavenumber $\tilde\nu$, reduced mass $\mu$, temperature $T$ and the state $n$. Left: levels with thermal populations. Right: $|\psi_n|^2$ against the classical distribution
$1/(\pi\sqrt{A^2-x^2})$ with the same energy.

**Experiments:** (1) At which temperature is the $n=1$ level populated by 5 %? (2) How large is the zero-point amplitude compared with a bond length of about 1 Å? (3) Watch the quantum density approach the classical one as $n$ grows.
""" + WIDGET_NOTE,
    lab_code=r'''
from scipy import constants as C
from scipy.special import eval_hermite, gammaln

def lab_vibration(nu_cm=2170.0, mu_u=6.86, T=300.0, n=0):
    w = 2 * np.pi * C.c * 100 * nu_cm; mu = mu_u * C.atomic_mass
    x0 = np.sqrt(C.hbar / (mu * w))                                # oscillator length
    k = mu * w**2
    levels = np.arange(0, max(8, n + 4))
    pops = np.exp(-(levels) * C.h * C.c * 100 * nu_cm / (C.k * T)); pops /= pops.sum()
    A = x0 * np.sqrt(2 * n + 1)
    xs = np.linspace(-1.6 * A, 1.6 * A, 1201); q = xs / x0
    logc = -0.5 * (n * np.log(2) + gammaln(n + 1)) - 0.25 * np.log(np.pi)
    dens = (np.exp(logc - q**2 / 2) * eval_hermite(n, q)) ** 2 / (x0 * 1e12)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].barh(levels, pops, color="C1", alpha=0.7)
    ax[0].set(xlabel="population", ylabel="level $n$", title=f"Boltzmann populations at {T:.0f} K")
    ax[1].plot(xs * 1e12, dens, label=f"$|\\psi_{{{n}}}|^2$")
    inside = np.abs(xs) < A * 0.999
    ax[1].plot(xs[inside] * 1e12, 1 / (np.pi * np.sqrt(A**2 - xs[inside] ** 2)) / 1e12, "k--", lw=1, label="classical")
    ax[1].set(xlabel="displacement (pm)", ylabel="density (1/pm)", title=f"$n={n}$"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    print(f"force constant k = {k:.0f} N/m; hbar*omega = {C.h * C.c * 100 * nu_cm / C.e * 1e3:.1f} meV; zero-point rms displacement {x0 / np.sqrt(2) * 1e12:.2f} pm; P(n>=1) = {1 - pops[0]:.3g}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_vibration, nu_cm=widgets.FloatSlider(value=2170, min=50, max=4500, step=10, continuous_update=False),
                     mu_u=widgets.FloatSlider(value=6.86, min=0.5, max=50, step=0.1, continuous_update=False),
                     T=widgets.FloatSlider(value=300, min=10, max=4000, step=10, continuous_update=False),
                     n=widgets.IntSlider(value=0, min=0, max=30, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_vibration()
''',
    rw_title="reading a CO spectrum",
    rw_md=r"""
**Problem.** Carbon monoxide's infrared spectrum gives $\omega_e=2169.81$ cm$^{-1}$ (Huber and Herzberg, 1979). From this one number determine (a) the bond's force constant, (b) the zero-point energy and rms bond-length fluctuation, (c) the
fraction of vibrationally excited molecules at 300 K and 1000 K, and (d) where the $^{13}$C$^{16}$O line will appear, a shift used in geochemistry and astronomy to measure isotope ratios.

**Model.** The bond is a harmonic oscillator with the reduced mass $\mu=m_Cm_O/(m_C+m_O)$. The force constant does not depend on the isotope, so $\omega\propto\mu^{-1/2}$.
""",
    rw_code=r'''
nu_CO = 2169.81                                               # omega_e of 12C16O, cm^-1
mu_12 = 12.0 * 15.99491462 / (12.0 + 15.99491462) * C.atomic_mass
mu_13 = 13.00335484 * 15.99491462 / (13.00335484 + 15.99491462) * C.atomic_mass
w_CO = 2 * np.pi * C.c * 100 * nu_CO
k_CO = mu_12 * w_CO**2
E0_CO = 0.5 * C.hbar * w_CO
xrms = np.sqrt(C.hbar / (2 * mu_12 * w_CO))
print(f"(a) force constant: k = {k_CO:.0f} N/m")
print(f"(b) zero-point energy {E0_CO / C.e * 1e3:.1f} meV = {E0_CO * C.N_A / 1e3:.2f} kJ/mol; rms fluctuation {xrms * 1e12:.2f} pm (bond length 112.8 pm)")
beta = lambda T: C.h * C.c * 100 * nu_CO / (C.k * T)
pops = {T: np.exp(-beta(T)) for T in (300, 1000)}
print("(c) P(n >= 1) = exp(-hbar w / kT):", {T: f"{p:.2e}" for T, p in pops.items()})
nu_13 = nu_CO * np.sqrt(mu_12 / mu_13)
print(f"(d) predicted 13C16O: {nu_13:.2f} cm^-1, shift {nu_CO - nu_13:.2f} cm^-1")
# check (b) and the level spacing with the notebook's finite-difference method (dimensionless oscillator)
import scipy.linalg as sla_co
q = np.linspace(-6, 6, 1201); hq = q[1] - q[0]
e_ho = sla_co.eigh_tridiagonal(1 / hq**2 + 0.5 * q**2, np.full(len(q) - 1, -0.5 / hq**2), eigvals_only=True, select="i", select_range=(0, 1))
print(f"finite-difference check: E_0/(hbar w) = {e_ho[0]:.6f}, (E_1 - E_0)/(hbar w) = {e_ho[1] - e_ho[0]:.6f}")
''',
    rw_md2=r"""
**Conclusion.** The CO bond is very stiff: about 1900 N/m, comparable to a triple bond and several times stiffer than typical single bonds. Even in its ground state the bond length fluctuates by 3 pm. At room temperature only $3\times10^{-5}$ of the
molecules vibrate; at 1000 K it is 4 %, which is why hot CO in stars and flames shows additional "hot bands". The predicted isotope shift of about 48 cm$^{-1}$ is far larger than infrared line widths, so spectroscopy separates the isotopes cleanly.
""",
    checks=["checks[\"real problem: CO force constant, populations, isotope shift\"] = abs(k_CO - 1902) < 5 and abs(e_ho[0] - 0.5) < 1e-4 and 40 < nu_CO - nu_13 < 55"])

ADDS["qm04"] = dict(
    lab_title="when does perturbation theory work?",
    lab_md=r"""
Compare the partial sums of the perturbation series $E_n=\sum_k E_n^{(k)}\lambda^k$ of $H=\frac{p^2}2+\frac{x^2}2+\lambda x^4$ with exact diagonalization. Parameters: the coupling $\lambda$, the level $n$, the maximal order $K$ and the basis size.

**Experiments:** (1) Find the order at which the error is smallest for $\lambda=0.1$ and $\lambda=0.3$. (2) Why does the perturbative region shrink for higher levels? (3) Reduce the basis size: when does "exact" stop being exact?
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_x4(nb):
    A = np.diag(np.sqrt(np.arange(1, nb + 4)), 1); X = (A + A.T) / np.sqrt(2)
    return np.linalg.matrix_power(X, 4)[:nb, :nb]

def lab_rs_coeffs(n, K, nb=None):
    """Rayleigh-Schroedinger energy coefficients E^(1)...E^(K) for the perturbation x^4."""
    nb = nb or n + 4 * K + 10
    V = lab_x4(nb); E0 = np.arange(nb) + 0.5
    R = np.array([0 if m == n else 1 / (E0[n] - E0[m]) for m in range(nb)])
    psi = [np.eye(nb)[n]]; E = []
    for k in range(1, K + 1):
        E.append(V[n] @ psi[-1])
        rhs = V @ psi[-1] - sum(E[j - 1] * psi[k - j] for j in range(1, k + 1))
        psi.append(R * rhs)
    return np.array(E)

def lab_quartic(lam=0.1, n=0, K=8, nb=80):
    E_ex = np.linalg.eigvalsh(np.diag(np.arange(nb) + 0.5) + lam * lab_x4(nb))[n]
    c = lab_rs_coeffs(n, K)
    partial = n + 0.5 + np.cumsum(np.r_[0, c * lam ** np.arange(1, K + 1)])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(K + 1), partial, "o-", label="partial sums")
    ax[0].axhline(E_ex, color="k", ls="--", label="diagonalization")
    lo, hi = min(E_ex, n + 0.5), max(E_ex, partial[1])
    ax[0].set(xlabel="order $K$", ylabel="$E_n$", ylim=(lo - 0.5 * (hi - lo + 0.1), hi + 1.0 * (hi - lo + 0.1)), title=f"$\\lambda={lam:g}$, $n={n}$"); ax[0].legend(fontsize=8)
    err = np.abs(partial - E_ex) + 1e-17
    ax[1].semilogy(range(K + 1), err, "o-"); kb = int(np.argmin(err))
    ax[1].semilogy(kb, err[kb], "rs", label=f"best order {kb}: error {err[kb]:.1e}")
    ax[1].set(xlabel="order $K$", ylabel="|error|", title="optimal truncation"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()

try:
    import ipywidgets as widgets
    widgets.interact(lab_quartic, lam=widgets.FloatLogSlider(value=0.1, base=10, min=-3, max=0.5, step=0.05, continuous_update=False),
                     n=widgets.IntSlider(value=0, min=0, max=8, continuous_update=False),
                     K=widgets.IntSlider(value=8, min=1, max=20, continuous_update=False),
                     nb=widgets.IntSlider(value=80, min=10, max=150, step=5, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_quartic()
''',
    rw_title="anharmonicity in the HCl infrared spectrum",
    rw_md=r"""
**Problem.** The infrared spectrum of H$^{35}$Cl gas shows a fundamental band ($v=0\to1$) at $2885.98$ cm$^{-1}$ and a weak first overtone ($v=0\to2$) at $5667.98$ cm$^{-1}$: *less than twice* the fundamental. How does this measure the bond's
anharmonicity and dissociation energy?

**Model.** The spectroscopic constants $\omega_e=2990.95$ cm$^{-1}$ and $\omega_ex_e=52.82$ cm$^{-1}$ (Huber and Herzberg, 1979) define a Morse potential with $D_e=\omega_e^2/4\omega_ex_e$. Its levels are exactly
$G(v)=\omega_e(v+\frac12)-\omega_ex_e(v+\frac12)^2$. We solve the Morse potential in physical units with finite differences, and compare the bands with experiment and with the second-order perturbation theory of the cubic + quartic Taylor expansion (the method of §4).
""",
    rw_code=r'''
from scipy import constants as SI
import scipy.linalg as sla_hcl

we, wexe = 2990.95, 52.82                                     # cm^-1
cm = 100 * SI.h * SI.c                                          # J per cm^-1
mu_HCl = 1.00782503 * 34.96885268 / (1.00782503 + 34.96885268) * SI.atomic_mass
De_cm = we**2 / (4 * wexe)
w_e = 2 * np.pi * SI.c * 100 * we
a_HCl = w_e * np.sqrt(mu_HCl / (2 * De_cm * cm))
r = np.linspace(-0.6e-10, 4.0e-10, 8000); h_r = r[1] - r[0]
s = SI.hbar**2 / (mu_HCl * h_r**2) / cm                         # hbar^2/(mu h^2) in cm^-1
V_M = De_cm * (1 - np.exp(-a_HCl * r)) ** 2
E_v = sla_hcl.eigh_tridiagonal(s + V_M, np.full(len(r) - 1, -0.5 * s), eigvals_only=True, select="i", select_range=(0, 2))
band1, band2 = E_v[1] - E_v[0], E_v[2] - E_v[0]
f1, f2 = we - 2 * wexe, 2 * we - 6 * wexe
print(f"Morse potential: D_e = {De_cm:.0f} cm^-1 = {De_cm * cm / SI.e:.2f} eV, a = {a_HCl * 1e-10:.3f} A^-1")
print(f"{'band':18s} {'FD (cm^-1)':>12s} {'formula':>10s} {'measured':>10s} {'2 x fund.':>10s}")
print(f"{'fundamental 0->1':18s} {band1:12.2f} {f1:10.2f} {2885.98:10.2f}")
print(f"{'overtone 0->2':18s} {band2:12.2f} {f2:10.2f} {5667.98:10.2f} {2 * 2885.98:10.2f}")
# second-order perturbation theory for V = 1/2 k x^2 - a k x^3/2 + 7 a^2 k x^4/24 (Morse Taylor expansion)
wx_pt = SI.hbar**2 * a_HCl**2 / (2 * mu_HCl) / cm
print(f"perturbation theory (cubic + quartic, 2nd order): omega_e x_e = hbar^2 a^2/2mu = {wx_pt:.2f} cm^-1")
''',
    rw_md2=r"""
**Conclusion.** The Morse model reproduces both measured bands within 0.05 %. The overtone lies 104 cm$^{-1}$ below twice the fundamental, a direct fingerprint of the anharmonic potential: a harmonic oscillator would show no overtone shift at all (and, by
selection rules, no overtone). The second-order perturbation theory of §4 gives exactly the Morse anharmonicity $\omega_ex_e$. The extrapolated $D_e\approx5.2$ eV is larger than the true value (about 4.6 eV), because the Morse shape is only a good approximation
near the minimum. This is the classical "Birge–Sponer" caveat in spectroscopy.
""",
    checks=["checks[\"real problem: HCl bands (Morse FD = formula, within 0.1% of experiment)\"] = abs(band1 - f1) < 0.05 and abs(band1 / 2885.98 - 1) < 1e-3 and abs(band2 / 5667.98 - 1) < 1e-3 and abs(wx_pt - wexe) < 0.01"])

ADDS["qm05"] = dict(
    lab_title="tunnelling in a tunable double well",
    lab_md=r"""
Four parameters of a double well: barrier height $V_b$, half-distance $x_0$ between the minima, mass and a bias (tilt). The upper panel shows the two lowest states. The lower panel shows the probability of finding the particle on the left
when it starts there, computed from the two lowest states.

**Experiments:** (1) Double the mass: by what factor does the tunnelling time grow? Relate your answer to $e^{-S_0/\hbar}$. (2) Add a tiny bias and watch tunnelling stop. How large must the bias be compared with the splitting?
""" + WIDGET_NOTE,
    lab_code=r'''
import scipy.linalg as sla_lab

def dw_solve(Vb, x0, mass, tilt, N=900, k=6):
    X = 2.0 * x0 + 1.5
    x = np.linspace(-X, X, N); h = x[1] - x[0]
    V = Vb * ((x / x0) ** 2 - 1) ** 2 + tilt * x / x0
    E, U = sla_lab.eigh_tridiagonal(1 / (mass * h**2) + V, np.full(N - 1, -0.5 / (mass * h**2)), select="i", select_range=(0, k - 1))
    return x, V, E, U / np.sqrt(h)

def lab_double_well(Vb=5.0, x0=1.5, mass=1.0, tilt=0.0):
    x, V, E, U = dw_solve(Vb, x0, mass, tilt)
    h = x[1] - x[0]
    fig, ax = plt.subplots(2, 1, figsize=(8, 6.5))
    ax[0].plot(x, V, "k", lw=1)
    sc = 0.25 * Vb
    for i in range(2):
        ax[0].plot(x, E[i] + sc * U[:, i] / np.abs(U[:, i]).max(), label=f"$E_{i}={E[i]:.4f}$")
    ax[0].set(ylim=(min(V.min(), 0) - 0.1 * Vb, 1.6 * Vb + E[1]), xlabel="$x$", ylabel="$E$"); ax[0].legend(fontsize=8)
    dE = E[1] - E[0]
    # start in the state built from the two lowest levels that is most localized on the left
    left = x < 0
    P = np.array([[np.sum(U[left, i] * U[left, j]) * h for j in range(2)] for i in range(2)])
    w, c = np.linalg.eigh(P); c = c[:, 1]
    t = np.linspace(0, 3 * 2 * np.pi / max(dE, 1e-12), 400)
    amp = sum(c[i] * c[j] * P[i, j] * np.cos((E[i] - E[j]) * t) for i in range(2) for j in range(2))
    ax[1].plot(t, amp); ax[1].set(xlabel="$t$", ylabel="$P_{left}(t)$", ylim=(-0.05, 1.05))
    plt.tight_layout(); plt.show()
    print(f"splitting dE = {dE:.3e}; tunnelling period 2 pi/dE = {2 * np.pi / dE:.3e}; bias energy difference between minima = {2 * tilt:.3e}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_double_well, Vb=widgets.FloatSlider(value=5, min=0.5, max=20, step=0.5, continuous_update=False),
                     x0=widgets.FloatSlider(value=1.5, min=0.6, max=3, step=0.1, continuous_update=False),
                     mass=widgets.FloatSlider(value=1, min=0.5, max=5, step=0.1, continuous_update=False),
                     tilt=widgets.FloatSlider(value=0, min=-0.2, max=0.2, step=0.002, readout_format=".3f", continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_double_well()
''',
    rw_title="the ammonia clock",
    rw_md=r"""
**Problem.** In NH$_3$ the nitrogen atom tunnels through the plane of the three hydrogens. The splitting of the vibrational ground state is $0.793$ cm$^{-1}$ (23.8 GHz), the transition of the first maser (Gordon, Zeiger and Townes, 1955) and of the first
atomic clock (Lyons, 1949). In ND$_3$ it is only $0.053$ cm$^{-1}$. Can a simple one-dimensional double well explain both numbers?

**Model.** The coordinate is the height $x$ of N above the H plane, with effective mass $\mu=3m_Hm_N/(3m_H+m_N)$. We use the quartic double well $V=V_b[(x/x_0)^2-1]^2$ with the barrier height $V_b=2023$ cm$^{-1}$ and the equilibrium height
$x_0=0.383$ Å from the molecular geometry (Townes and Schawlow, 1955). There are no fitted parameters. We solve it with finite differences in physical units.
""",
    rw_code=r'''
from scipy import constants as C
import scipy.linalg as sla_nh3

cm_J = 100 * C.h * C.c
m_N, m_H, m_D = 14.00307401, 1.00782503, 2.01410178

def inversion_splitting(m_X, Vb=2023.0, x0=0.383e-10, N=4000):
    """Ground-state splitting (cm^-1) of a quartic double well for NX3."""
    mu = 3 * m_X * m_N / (3 * m_X + m_N) * C.atomic_mass
    x = np.linspace(-2.2 * x0, 2.2 * x0, N); h = x[1] - x[0]
    s = C.hbar**2 / (mu * h**2) / cm_J
    E = sla_nh3.eigh_tridiagonal(s + Vb * ((x / x0) ** 2 - 1) ** 2, np.full(N - 1, -0.5 * s),
                                 eigvals_only=True, select="i", select_range=(0, 1))
    return E[1] - E[0], mu / C.atomic_mass

dH, muH = inversion_splitting(m_H)
dD, muD = inversion_splitting(m_D)
dH_fine, _ = inversion_splitting(m_H, N=8000)
print(f"effective masses: NH3 {muH:.3f} u, ND3 {muD:.3f} u")
print(f"{'':8s}{'model (cm^-1)':>15s}{'model (GHz)':>13s}{'measured (cm^-1)':>18s}")
for name_x, d_x, meas in (("NH3", dH, 0.793), ("ND3", dD, 0.053)):
    print(f"{name_x:8s}{d_x:15.3f}{d_x * C.c * 100 / 1e9:13.2f}{meas:18.3f}")
print(f"isotope ratio: model {dH / dD:.1f}, measured {0.793 / 0.053:.1f}")
print(f"grid convergence: change of the NH3 splitting on halving h: {abs(dH_fine - dH) / dH:.1e}")
# how sensitive is the answer to the barrier height?
for Vb in (1800, 2023, 2300):
    print(f"  V_b = {Vb} cm^-1: NH3 splitting {inversion_splitting(m_H, Vb=Vb)[0]:.3f} cm^-1")
''',
    rw_md2=r"""
**Conclusion.** Without any fit the model gives 1.3 cm$^{-1}$ for NH$_3$: the right order of magnitude, 1.6 times too large. It gets the isotope effect right: deuteration suppresses tunnelling by a factor of 16 (measured 15). The splitting depends exponentially on the action,
so small errors in the potential's shape or height translate into large relative errors, as the barrier scan shows. The *ratio* is much more robust, because the same potential enters both numbers. Spectroscopists therefore use the splitting to *measure* the barrier.
""",
    checks=["checks[\"real problem: NH3/ND3 inversion splitting (order of magnitude; isotope ratio 13-19)\"] = 0.3 < dH < 3 and 13 < dH / dD < 19 and abs(dH_fine - dH) / dH < 1e-2"])

ADDS["qm06"] = dict(
    lab_title="depth and range of a Gaussian well",
    lab_md=r"""
The Gaussian well $V=-V_0e^{-x^2/b^2}$ with depth, range and mass as parameters. The left panel shows the bound states; the right panel shows how the levels emerge from the continuum as the depth grows, with your current depth marked.

**Experiments:** (1) Find the depth at which the first *odd* state appears. In 3D this is the threshold for binding an s-wave state (why?). (2) How does this threshold depend on $b$ and the mass?
""" + WIDGET_NOTE,
    lab_code=r'''
import scipy.linalg as sla_lab

def gauss_well(V0, b, m, N=1000, R=12.0):
    x = np.linspace(-R, R, N); h = x[1] - x[0]
    E, U = sla_lab.eigh_tridiagonal(1 / (m * h**2) - V0 * np.exp(-(x / b) ** 2), np.full(N - 1, -0.5 / (m * h**2)), select="i", select_range=(0, 5))
    return x, E, U / np.sqrt(h)

def lab_gaussian(V0=5.0, b=1.0, m=1.0):
    x, E, U = gauss_well(V0, b, m)
    bound = np.nonzero(E < 0)[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(x, -V0 * np.exp(-(x / b) ** 2), "k", lw=1)
    for i in bound:
        ax[0].plot(x, E[i] + 0.12 * V0 * U[:, i] / np.abs(U[:, i]).max(), color="C0" if i % 2 == 0 else "C3")
    ax[0].set(xlim=(-6, 6), xlabel="$x$", ylabel="$E$", title=f"{len(bound)} bound states (blue even, red odd)")
    depths = np.linspace(0.1, max(20, 1.5 * V0), 25)
    lev = np.array([gauss_well(d, b, m, N=500)[1][:4] for d in depths])
    for i in range(4):
        ax[1].plot(depths, np.minimum(lev[:, i], 0), color="C0" if i % 2 == 0 else "C3")
    ax[1].axvline(V0, color="k", ls=":"); ax[1].set(xlabel="$V_0$", ylabel="$E_n$", title="levels vs depth")
    plt.tight_layout(); plt.show()
    print("bound-state energies:", np.round(E[bound], 5), f"  strength m V0 b^2 = {m * V0 * b**2:.2f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_gaussian, V0=widgets.FloatSlider(value=5, min=0.1, max=30, step=0.1, continuous_update=False),
                     b=widgets.FloatSlider(value=1, min=0.3, max=3, step=0.05, continuous_update=False),
                     m=widgets.FloatSlider(value=1, min=0.2, max=5, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_gaussian()
''',
    rw_title="the deuteron, a barely bound nucleus",
    rw_md=r"""
**Problem.** The deuteron (one proton, one neutron) is bound by only $B=2.2246$ MeV. Assume the nuclear force is a Gaussian well of range $b=1.5$ fm. How deep must it be, and how large is the deuteron?

**Model.** For an s wave, $u(r)=r\psi(r)$ obeys the 1D equation on $r>0$ with $u(0)=0$: this is exactly an *odd* state of the 1D Gaussian well of this notebook. The reduced mass is $\mu=m_pm_n/(m_p+m_n)$, and $\hbar c=197.327$ MeV fm. We tune $V_0$
with `brentq` until the lowest odd level is at $-B$. Then we compute the matter radius $r_d=\frac12\sqrt{\langle r^2\rangle}$, because each nucleon is at distance $r/2$ from the centre of mass.
""",
    rw_code=r'''
from scipy import constants as C
from scipy.optimize import brentq
import scipy.linalg as sla_d

hbc = C.hbar * C.c / C.e * 1e9                               # hbar c in MeV fm
mp = C.physical_constants["proton mass energy equivalent in MeV"][0]
mn = C.physical_constants["neutron mass energy equivalent in MeV"][0]
mu_d = mp * mn / (mp + mn)                                    # MeV/c^2
B_d = 2.224566                                                # MeV

def deuteron_state(V0, b=1.5, N=4000, R=40.0):
    r = np.linspace(R / N, R, N); h = r[1] - r[0]
    s = hbc**2 / (mu_d * h**2)
    E, u = sla_d.eigh_tridiagonal(s - V0 * np.exp(-(r / b) ** 2), np.full(N - 1, -0.5 * s), select="i", select_range=(0, 0))
    return E[0], u[:, 0] / np.sqrt(np.sum(u[:, 0] ** 2) * h), r, h

V0_d = brentq(lambda v: deuteron_state(v)[0] + B_d, 40, 120)
E_d, u_d, r_d, h_d = deuteron_state(V0_d)
r_rms = 0.5 * np.sqrt(np.sum(u_d**2 * r_d**2) * h_d)
kappa = np.sqrt(2 * mu_d * B_d) / hbc
p_out = np.sum(u_d[r_d > 1.5] ** 2) * h_d
print(f"required depth V0 = {V0_d:.2f} MeV for range b = 1.5 fm")
print(f"bound state at {E_d:.4f} MeV; decay length 1/kappa = {1 / kappa:.2f} fm")
print(f"matter radius r_d = {r_rms:.2f} fm; probability outside r > b: {p_out:.2f}")
print(f"no second state: next odd level = {sla_d.eigh_tridiagonal(hbc**2 / (mu_d * h_d**2) - V0_d * np.exp(-(r_d / 1.5) ** 2), np.full(len(r_d) - 1, -0.5 * hbc**2 / (mu_d * h_d**2)), eigvals_only=True, select='i', select_range=(1, 1))[0]:.3f} MeV (> 0: unbound)")
''',
    rw_md2=r"""
**Conclusion.** A well 71 MeV deep holds the deuteron with only 2.2 MeV of binding energy: the kinetic energy of confinement almost cancels the attraction. As a result the wave function leaks far outside the force range. Its tail decays over $1/\kappa\approx4.3$ fm, most of the
probability lies outside $r=b$, and the matter radius comes out at 1.9 fm, close to the accepted value of about 1.97 fm. The deuteron has no bound excited state, consistent with our result that the second odd level is unbound. Nuclear potentials for real applications also
include a tensor force that mixes in a d-wave of a few per cent.
""",
    checks=["checks[\"real problem: deuteron depth and size (B = 2.2246 MeV, r_d = 1.8-2.1 fm)\"] = abs(E_d + B_d) < 1e-6 and 1.8 < r_rms < 2.1 and 60 < V0_d < 80"])

ADDS["qm07"] = dict(
    lab_title="a quantum bouncing ball",
    lab_md=r"""
A particle of mass $m$ in a gravitational field $g$ above a mirror. The parameters are the mass (in neutron masses), $g$ and the state $n$. The plot shows $|\psi_n|^2$ against height, with the classical turning point $z_n=E_n/mg$ marked.

**Experiments:** (1) On the Moon ($g=1.62$ m/s²) how much larger are the states? (2) Try a hydrogen atom and an electron. Why has this experiment been done with neutrons? (3) Compare the quantum density with the classical density $\propto1/\sqrt{z_n-z}$ for large $n$.
""" + WIDGET_NOTE,
    lab_code=r'''
from scipy import constants as C
from scipy.special import airy, ai_zeros

def lab_bouncer(mass_mn=1.0, g=9.81, n=1):
    m = mass_mn * C.m_n
    l0 = (C.hbar**2 / (2 * m**2 * g)) ** (1 / 3)                # length scale
    e0 = m * g * l0
    an = -ai_zeros(max(n, 1))[0][n - 1]
    zn = an * l0
    z = np.linspace(0, zn + 6 * l0, 1500)
    psi = airy(z / l0 - an)[0]
    psi /= np.sqrt(np.sum(psi**2) * (z[1] - z[0]))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(z * 1e6, psi**2 / 1e6, label=f"$|\\psi_{{{n}}}|^2$")
    inside = z < zn * 0.999
    ax.plot(z[inside] * 1e6, 1 / (2 * np.sqrt(zn * (zn - z[inside]))) / 1e6, "k--", lw=0.9, label="classical")
    ax.axvline(zn * 1e6, color="r", ls=":", label=f"$z_n={zn * 1e6:.1f}$ um")
    ax.set(xlabel="height $z$ (um)", ylabel="density (1/um)", title=f"$n={n}$, $E_n={an * e0 / C.e * 1e12:.3g}$ peV", ylim=(0, 1.3 * (psi**2).max() / 1e6)); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
    print(f"length scale {l0 * 1e6:.2f} um, energy scale {e0 / C.e * 1e12:.3g} peV")

try:
    import ipywidgets as widgets
    widgets.interact(lab_bouncer, mass_mn=widgets.FloatLogSlider(value=1.0, base=10, min=-3.3, max=1, step=0.05, continuous_update=False),
                     g=widgets.FloatSlider(value=9.81, min=0.5, max=25, step=0.01, continuous_update=False),
                     n=widgets.IntSlider(value=1, min=1, max=25, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_bouncer()
''',
    rw_title="neutrons bouncing in the Earth's gravity",
    rw_md=r"""
**Problem.** At the Institut Laue–Langevin in Grenoble, ultracold neutrons bounce on a polished glass mirror and occupy the quantum states of the Earth's gravitational field (Nesvizhevsky et al., 2002). The qBounce experiment then drove transitions between these
states by shaking the mirror (Jenke et al., 2011). Predict (a) the lowest four energies and classical heights, and (b) the mirror frequencies that drive $1\to3$ and $1\to4$.

**Model.** $V=mgz$ for $z>0$ and a hard mirror at $z=0$. This is the linear potential of §4, whose levels are Airy zeros: $E_n=(\hbar^2mg^2/2)^{1/3}|a_n|$. As an independent check, we solve the same problem numerically with finite differences in dimensionless units.
""",
    rw_code=r'''
import scipy.linalg as sla_n
from scipy.special import ai_zeros

g_loc = 9.80665
E_scale = (C.hbar**2 * C.m_n * g_loc**2 / 2) ** (1 / 3)
l_scale = (C.hbar**2 / (2 * C.m_n**2 * g_loc)) ** (1 / 3)
E_n = E_scale * -ai_zeros(4)[0]
z_n = E_n / (C.m_n * g_loc)
print(f"length scale {l_scale * 1e6:.3f} um, energy scale {E_scale / C.e * 1e12:.4f} peV")
print(" n    E_n (peV)   z_n (um)")
for i_n in range(4):
    print(f"{i_n + 1:2d}   {E_n[i_n] / C.e * 1e12:8.4f}   {z_n[i_n] * 1e6:7.2f}")
f13, f14 = (E_n[2] - E_n[0]) / C.h, (E_n[3] - E_n[0]) / C.h
print(f"mirror frequencies: 1->3 at {f13:.1f} Hz, 1->4 at {f14:.1f} Hz")
# numerical check: -psi'' + xi psi = eps psi on xi > 0, psi(0) = 0
N_fd, X = 4000, 20.0
h = X / (N_fd + 1); xi = h * np.arange(1, N_fd + 1)
eps_fd = sla_n.eigh_tridiagonal(2 / h**2 + xi, np.full(N_fd - 1, -1 / h**2), eigvals_only=True, select="i", select_range=(0, 3))
fd_dev = np.abs(eps_fd * E_scale - E_n).max() / E_n[0]
print(f"finite differences vs Airy zeros: max relative deviation {fd_dev:.1e}")
''',
    rw_md2=r"""
**Conclusion.** The lowest state is only 1.41 peV above the mirror, a trillionth of an electronvolt, and yet it reaches 13.7 µm: roughly a fifth of the width of a human hair. The mirror frequencies of a few hundred hertz are audible, so the qBounce experiment drives the transitions with a
precisely vibrated mirror. Because these are gravity's quantum levels, a tiny deviation from Newton's law at micrometre distances would shift them. That makes the experiment a search for new short-range forces and dark-energy candidates.
""",
    checks=["checks[\"real problem: neutron gravity states (E1 = 1.41 peV, z1 = 13.7 um, FD = Airy)\"] = abs(E_n[0] / C.e * 1e12 - 1.407) < 0.005 and abs(z_n[0] * 1e6 - 13.72) < 0.05 and fd_dev < 1e-4"])

ADDS["qm08"] = dict(
    lab_title="band structure of an adjustable lattice",
    lab_md=r"""
Bands of a cosine lattice $V=V_0\cos(2\pi x/a)$ or a rectangular (Kronig–Penney) lattice in the plane-wave basis. Energies are in units of $E_0=\hbar^2(\pi/a)^2/2m$, the free-electron energy at the zone boundary. Parameters: the potential strength, the shape, the barrier fraction
of the Kronig–Penney lattice and the number of bands.

**Experiments:** (1) For the cosine lattice, compare the first gap with $V_0$ and the second gap with $V_0^2$. (2) For Kronig–Penney, find a barrier fraction at which the *second* gap closes. Why does that happen? (3) How narrow does the lowest band become for deep lattices?
""" + WIDGET_NOTE,
    lab_code=r'''
def bands_pw(V0, shape="cosine", w=0.5, nb=4, nk=61, M=20):
    """Bands in units of hbar^2 (pi/a)^2/2m for q in [-1, 1] (units of pi/a)."""
    m = np.arange(-M, M + 1)
    if shape == "cosine":
        Vg = {0: 0.0, 1: V0 / 2, -1: V0 / 2}
    else:                                                       # rectangular barriers of height V0 and width fraction w
        Vg = {G: V0 * (w if G == 0 else np.sin(np.pi * G * w) / (np.pi * G)) for G in range(-2 * M, 2 * M + 1)}
    H0 = np.array([[Vg.get(i - j, 0.0) for j in m] for i in m], dtype=float)
    qs = np.linspace(-1, 1, nk)
    return qs, np.array([np.linalg.eigvalsh(H0 + np.diag((q + 2.0 * m) ** 2))[:nb] for q in qs])

def lab_bands(V0=2.0, shape="cosine", w=0.5, nb=4):
    qs, E = bands_pw(V0, shape, w, nb)
    free = bands_pw(0.0, shape, w, nb)[1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    for i in range(nb):
        ax[0].plot(qs, E[:, i], color=f"C{i}")
        ax[0].plot(qs, free[:, i], color="gray", lw=0.8, ls=":")
    ax[0].set(xlabel="$q$ ($\\pi/a$)", ylabel="$E/E_0$", title=f"{shape} lattice, $V_0={V0:g}E_0$ (dotted: free electron)")
    gaps = [E[:, i + 1].min() - E[:, i].max() for i in range(nb - 1)]
    widths = [E[:, i].max() - E[:, i].min() for i in range(nb)]
    ax[1].bar(range(1, nb + 1), widths, width=0.35, label="band width"); ax[1].bar(np.arange(1, nb) + 0.5, gaps, width=0.35, color="C3", label="gap")
    ax[1].set(xlabel="band index", title="widths and gaps"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    print("gaps (E0):", np.round(gaps, 4), "  lowest band width:", f"{widths[0]:.4f}")

try:
    import ipywidgets as widgets
    widgets.interact(lab_bands, V0=widgets.FloatSlider(value=2, min=0, max=30, step=0.1, continuous_update=False), shape=["cosine", "Kronig-Penney"],
                     w=widgets.FloatSlider(value=0.5, min=0.05, max=0.95, step=0.05, continuous_update=False), nb=widgets.IntSlider(value=4, min=2, max=6))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_bands()
''',
    rw_title="tunnelling of rubidium atoms in an optical lattice",
    rw_md=r"""
**Problem.** Two counter-propagating laser beams with $\lambda=1064$ nm trap $^{87}$Rb atoms in a sinusoidal "crystal of light" with period $\lambda/2$. The lattice depth $V_0=s\,E_R$ is set by the laser power, where $E_R=\hbar^2k_L^2/2m$ is the recoil energy. The hopping energy $J$ between neighbouring
sites controls the superfluid-to-Mott-insulator transition (Greiner et al., 2002). How fast do atoms hop at $s=5,10,20$, and how good is the standard deep-lattice formula
$J\simeq\frac4{\sqrt\pi}E_Rs^{3/4}e^{-2\sqrt s}$ (Zwerger, 2003)?

**Method.** Plane-wave band structure (§5) of $V=\frac{s}{2}E_R(1-\cos2k_Lx)$. For a cosine band the lowest band width is $4J$.
""",
    rw_code=r'''
from scipy import constants as C

m_Rb = 86.909180527 * C.atomic_mass
k_L = 2 * np.pi / 1064e-9
E_R = C.hbar**2 * k_L**2 / (2 * m_Rb)
print(f"recoil energy E_R/h = {E_R / C.h / 1e3:.3f} kHz")

def lattice_bands(s_lat, nk=81, M=20):
    """Bands (units E_R) of V = s_lat E_R sin^2(k_L x), q in units of k_L."""
    m = np.arange(-M, M + 1)
    H0 = np.eye(2 * M + 1) * s_lat / 2 - s_lat / 4 * (np.eye(2 * M + 1, k=1) + np.eye(2 * M + 1, k=-1))
    return np.array([np.linalg.eigvalsh(H0 + np.diag((q + 2 * m) ** 2))[:3] for q in np.linspace(-1, 1, nk)])

rw_J = {}
print("  s     J/E_R (bands)   J/E_R (formula)   J/h (Hz)   hopping time h/J (ms)   first gap (E_R)")
for s_lat in (5, 10, 20, 30):
    E = lattice_bands(s_lat)
    J = (E[:, 0].max() - E[:, 0].min()) / 4
    J_f = 4 / np.sqrt(np.pi) * s_lat**0.75 * np.exp(-2 * np.sqrt(s_lat))
    rw_J[s_lat] = (J, J_f)
    print(f"{s_lat:4d}   {J:12.5f}   {J_f:14.5f}   {J * E_R / C.h:9.2f}   {1e3 / (J * E_R / C.h):16.1f}   {E[:, 1].min() - E[:, 0].max():14.2f}")
''',
    rw_md2=r"""
**Conclusion.** At $s=10$ atoms hop about 39 times per second. At $s=20$ hopping drops to 5 Hz, and the interactions between atoms win: the superfluid becomes a Mott insulator. The deep-lattice formula overestimates $J$ by 30 % at $s=5$ and by 12 % at $s=20$; it converges to the exact band
structure as the lattice deepens. Experimentalists therefore calculate $J$ from the band structure, exactly as we did here. The exponential dependence $e^{-2\sqrt s}$ makes laser intensity a very precise tuning knob for $J$.
""",
    checks=["checks[\"real problem: Rb optical lattice (E_R/h = 2.03 kHz, deep-lattice formula converges)\"] = abs(E_R / C.h - 2027.8) < 2 and all(rw_J[s][1] / rw_J[s][0] > 1 for s in rw_J) and rw_J[30][1] / rw_J[30][0] < rw_J[5][1] / rw_J[5][0] < 1.4 and abs(rw_J[10][0] - 0.0192) < 2e-4"])
