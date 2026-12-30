"""Additions for Module 3 (3D-01 ... 3D-05)."""
from common import WIDGET_NOTE, widget_block
ADDS = {}

ADDS["3d01"] = dict(
    lab_title="box shape, filling and the Fermi level",
    lab_md=r"""
Fill the levels of a box ($\hbar=m=1$, $L_x=1$) with spin-½ fermions, two per spatial state. Parameters: the two side ratios, the number of fermions and the energy window.

**Experiments:** (1) Start with the cube and change $L_y$ by 5 %. Which degeneracies split, and which survive? (2) Find fillings with a large gap above the last occupied level ("closed shells"). Are they the same for a cube and a flat box? (3) Make $L_z\ll1$. When does the staircase follow the two-dimensional law instead of the three-dimensional one?
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_box_filling(ly=1.0, lz=1.0, n_fermions=20, e_window=150):
    n_max = int(np.sqrt(2 * e_window) * max(1, ly, lz) / np.pi) + 2
    n = np.arange(1, n_max + 1)
    lev = 0.5 * np.pi**2 * (n[:, None, None]**2 + n[None, :, None]**2 / ly**2 + n[None, None, :]**2 / lz**2)
    lev = np.sort(lev.ravel()); inside = lev[lev <= e_window]
    n_occ = (n_fermions + 1) // 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    distinct, deg = np.unique(np.round(inside, 6), return_counts=True)
    for e, g in zip(distinct, deg):
        full = n_occ <= len(inside) and e <= inside[n_occ - 1] + 1e-5
        ax[0].hlines(e, 0, g, color="C3" if full else "C0", lw=1.5)
    ax[0].set(xlabel="degeneracy (spatial)", ylabel="$E$", title="levels (red: occupied)", xlim=(0, None), ylim=(0, e_window))
    e = np.linspace(0.01, e_window, 400); k = np.sqrt(2 * e)
    vol, area = ly * lz, 2 * (ly + lz + ly * lz)
    ax[1].step(np.r_[0, inside], np.arange(len(inside) + 1), where="post", label="exact count")
    ax[1].plot(e, vol * k**3 / (6 * np.pi**2), "k:", label="volume term")
    ax[1].plot(e, np.maximum(vol * k**3 / (6 * np.pi**2) - area * k**2 / (16 * np.pi), 0), "k--", label="volume + surface")
    ax[1].axhline(n_occ, color="C3", lw=0.8)
    ax[1].set(xlabel="$E$", ylabel="states below $E$", title="staircase"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    if n_occ < len(inside):
        print(f"Fermi level {inside[n_occ - 1]:.2f}, gap to the next level {inside[n_occ] - inside[n_occ - 1]:.2f}")
    else:
        print("The last fermions lie above the energy window: enlarge it.")
''' + widget_block("lab_box_filling", ly=(1.0, 0.2, 2.0, 0.05), lz=(1.0, 0.1, 2.0, 0.05), n_fermions=(20, 1, 120, 1), e_window=(150, 20, 400, 10)),
    rw_title="the Fermi energy of sodium, from a cluster to a crystal",
    rw_md=r"""
**Problem.** Sodium has one conduction electron per atom, in a bcc lattice with $a=4.225$ Å (low temperature). What is the Fermi energy of the metal? How large must a sodium grain be before the bulk value is a good approximation?

**Model.** The electrons are independent particles in a cube with hard walls. We *count* states exactly for $10^2$ to $10^6$ electrons at fixed density $n=2/a^3$, and compare with the bulk formula $E_F=\hbar^2(3\pi^2n)^{2/3}/2m_e$. The leading correction comes from the surface: counting both spins,
$$N\simeq\frac{Vk_F^3}{3\pi^2}-\frac{Sk_F^2}{8\pi},$$
because standing waves with $n_i=0$ do not exist.
""",
    rw_code=r'''
from scipy import constants as SI
from scipy.optimize import brentq as brentq_na

a_Na = 4.225e-10
n_Na = 2 / a_Na**3
EF_bulk = SI.hbar**2 * (3 * np.pi**2 * n_Na) ** (2 / 3) / (2 * SI.m_e * SI.e)
sq = np.arange(1, 116) ** 2
n2_sorted = np.sort((sq[:, None, None] + sq[None, :, None] + sq[None, None, :]).ravel())
Ne_list = np.array([100, 1000, 10**4, 10**5, 10**6])
print(f"bulk: E_F = {EF_bulk:.3f} eV, T_F = {EF_bulk * SI.e / SI.k:.0f} K, v_F = {np.sqrt(2 * EF_bulk * SI.e / SI.m_e):.3g} m/s")
print("electrons   side (nm)   counted (eV)   volume+surface (eV)   excess over bulk")
EF_box, EF_surf = [], []
for Ne in Ne_list:
    side = (Ne / n_Na) ** (1 / 3)
    EF_box.append(n2_sorted[Ne // 2 - 1] * (SI.hbar * np.pi / side) ** 2 / (2 * SI.m_e * SI.e))
    kF = brentq_na(lambda k: side**3 * k**3 / (3 * np.pi**2) - 6 * side**2 * k**2 / (8 * np.pi) - Ne, 3 / side, 1e11)
    EF_surf.append((SI.hbar * kF) ** 2 / (2 * SI.m_e * SI.e))
    print(f"{Ne:9d}   {side * 1e9:9.2f}   {EF_box[-1]:12.3f}   {EF_surf[-1]:19.3f}   {EF_box[-1] / EF_bulk - 1:15.1%}")
EF_box, EF_surf = np.array(EF_box), np.array(EF_surf)
''',
    rw_md2=r"""
**Conclusion.** The bulk free-electron value is 3.24 eV, corresponding to a Fermi temperature near 38 000 K, so the electron gas in sodium is strongly degenerate at room temperature. The finite-size excess falls only as $1/L$: it is still about 1.5 % for a million atoms (a 34 nm grain). The surface term explains
almost all of it. Two limits of the model matter. Real electrons spill out beyond the surface, which reduces the excess. Photoemission finds an occupied band of only about 2.5–2.7 eV in sodium (Jensen and Plummer, *Phys. Rev. Lett.* **55**, 1912, 1985). That difference comes from electron–electron interactions, which this model leaves out, and not from the box.
""",
    checks=['checks["real problem: sodium E_F (bulk 3.24 eV, finite-size excess explained by the surface term)"] = abs(EF_bulk - 3.24) < 0.01 and np.all(np.abs(EF_box[1:] / EF_surf[1:] - 1) < 0.02) and EF_box[-1] / EF_bulk - 1 < 0.02'])

ADDS["3d02"] = dict(
    lab_title="a finite spherical well with adjustable mass",
    lab_md=r"""
Bound states of a finite spherical well ($\hbar=m_e=1$ units), from a finite-difference radial Hamiltonian. Parameters: radius, depth, particle mass, and the state $(n_r,\ell)$ that is drawn.

**Experiments:** (1) Reduce the depth until the last $s$ state disappears, and compare with $V_0R^2m=\pi^2/8$. (2) At fixed $V_0R^2m$, vary the radius. What happens to the number of bound states? (3) Compare the leakage outside the well for $\ell=0$ and $\ell=3$ at similar binding energies.
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_spherical_well(radius=2.0, depth=12.0, mass=1.0, n_r=0, ell=0):
    from scipy.linalg import eigh_tridiagonal
    r_max = radius + 8 / np.sqrt(2 * mass * depth) + 2 * radius
    n = 1200; h = r_max / n; r = (np.arange(n) + 1) * h
    v = np.where(r < radius, -depth, 0.0); v[np.abs(r - radius) < h / 2] = -depth / 2
    t = 1 / (2 * mass * h**2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); counts = []
    for l in range(7):
        w, u = eigh_tridiagonal(2 * t + v + l * (l + 1) / (2 * mass * r**2), -t * np.ones(n - 1), select="v", select_range=(-depth, -1e-6))
        counts.append(len(w))
        ax[0].hlines(w, l - 0.35, l + 0.35, color="C3" if l == ell else "C0")
        if l == ell and n_r < len(w):
            dens = u[:, n_r] ** 2 / h; e_sel = w[n_r]
            ax[1].plot(r, dens); ax[1].fill_between(r, dens, where=r >= radius, alpha=0.4)
            ax[1].set_title(f"$E={e_sel:.3f}$, probability outside {np.sum(dens[r > radius]) * h:.3f}")
    ax[1].axvline(radius, color="k", ls=":"); ax[1].set(xlabel="$r$", ylabel="$|u(r)|^2$")
    if n_r >= counts[ell]:
        ax[1].text(0.5, 0.5, "this state is not bound", ha="center", transform=ax[1].transAxes)
    ax[0].set(xlabel="$\\ell$", ylabel="$E$", ylim=(-depth, 0), title="bound levels"); plt.tight_layout(); plt.show()
    print("bound states for l = 0...6:", counts, f"| strength 2 m V0 R^2 = {2 * mass * depth * radius**2:.2f} (first s state at {np.pi**2 / 4:.2f})")
''' + widget_block("lab_spherical_well", radius=(2.0, 0.5, 5.0, 0.1), depth=(12.0, 0.5, 40.0, 0.5), mass=(1.0, 0.1, 3.0, 0.1), n_r=(0, 0, 3, 1), ell=(0, 0, 6, 1)),
    rw_title="which size of CdSe quantum dot is green?",
    rw_md=r"""
**Problem.** Colloidal CdSe quantum dots are used as colour converters in displays. What dot diameter gives a first absorption peak at 530 nm (green)?

**Model.** The effective-mass ("Brus") model treats electron and hole as particles in a sphere of radius $R$:
$$E(R)=E_g+E_{1s}^{(e)}(R)+E_{1s}^{(h)}(R)-\frac{1.8\,e^2}{4\pi\epsilon_0\epsilon R},$$
with $E_g=1.74$ eV, $m_e^*=0.13$, $m_h^*=0.45$, $\epsilon=10.6$. We first use infinite walls (§5.1) and then the finite well (§5.4) with several barrier heights. The result is tested against the empirical sizing curve of Yu et al. (*Chem. Mater.* **15**, 2854, 2003), which is a polynomial fit to electron-microscope sizes.
""",
    rw_code=r'''
from scipy import constants as SI
from scipy.optimize import brentq as brentq_qd

Eg_qd, me_qd, mh_qd, eps_qd = 1.74, 0.13, 0.45, 10.6
K_qd = SI.hbar**2 / (2 * SI.m_e * SI.e) * 1e18                             # hbar^2/2m_e in eV nm^2
C_qd = SI.e / (4 * np.pi * SI.epsilon_0) * 1e9                             # e^2/(4 pi eps0) in eV nm

def E1s_dot(m_eff, R, V=None):
    """Lowest s level (eV) in a sphere of radius R (nm); V = barrier height in eV (None: infinite); mass equal on both sides."""
    if V is None:
        return K_qd * np.pi**2 / (m_eff * R**2)
    z0 = R * np.sqrt(V * m_eff / K_qd)
    if z0 <= np.pi / 2:
        return V                                                           # no bound state: edge of the continuum
    z = brentq_qd(lambda s: s * np.cos(s) + np.sqrt(max(z0**2 - s**2, 0)) * np.sin(s), np.pi / 2, min(np.pi, z0))
    return K_qd * z**2 / (m_eff * R**2)

def gap_dot(R, V=None):
    return Eg_qd + E1s_dot(me_qd, R, V) + E1s_dot(mh_qd, R, V) - 1.8 * C_qd / (eps_qd * R)

def yu_diameter(lam_nm):
    return 1.6122e-9 * lam_nm**4 - 2.6575e-6 * lam_nm**3 + 1.6242e-3 * lam_nm**2 - 0.4277 * lam_nm + 41.57

lam_target = 530.0
E_target = SI.h * SI.c / (lam_target * 1e-9 * SI.e)
D_dot = {}
for V_qd in (None, 8.0, 4.0, 2.0, 1.0):
    D_dot[V_qd] = 2 * brentq_qd(lambda R: gap_dot(R, V_qd) - E_target, 0.6, 10)
    print(f"barrier {'infinite' if V_qd is None else f'{V_qd:.0f} eV':>8s}: D = {D_dot[V_qd]:.2f} nm")
print(f"target photon energy {E_target:.3f} eV; empirical sizing curve: D = {yu_diameter(lam_target):.2f} nm")
R_plot = np.linspace(1.0, 4.0, 120); lam_plot = np.linspace(450, 640, 100)
plt.figure(figsize=(7, 3.8))
for V_qd in (None, 4.0, 1.0):
    plt.plot(2 * R_plot, [1e9 * SI.h * SI.c / SI.e / gap_dot(R, V_qd) for R in R_plot],
             label="infinite walls" if V_qd is None else f"{V_qd:.0f} eV barrier")
plt.plot(yu_diameter(lam_plot), lam_plot, "k--", label="Yu et al. (empirical)")
plt.axhline(lam_target, color="green", lw=0.8)
plt.xlabel("diameter (nm)"); plt.ylabel("first absorption peak (nm)"); plt.ylim(400, 700); plt.legend(fontsize=8)
plt.tight_layout(); plt.show()
''',
    rw_md2=r"""
**Conclusion.** The effective-mass model gives the right trend, and it explains why one material can cover the visible spectrum. It is not accurate enough to design a dot, however: hard walls predict 4.6 nm where the sizing curve gives 2.7 nm. A finite barrier lets the wave functions leak out, which lowers the confinement energy
and moves the prediction in the right direction (3.4 nm for a 1 eV barrier). The remaining error comes mainly from the parabolic-band assumption, which overestimates the kinetic energy of such small dots. In practice one uses the empirical curve, or an atomistic calculation, and keeps the effective-mass model for scaling arguments. Emission is also slightly
red-shifted from the absorption peak used here.
""",
    checks=['checks["real problem: CdSe dot size (hard walls > finite barrier > empirical 2.7 nm)"] = D_dot[None] > D_dot[4.0] > D_dot[1.0] > yu_diameter(530) and abs(D_dot[None] - 4.6) < 0.05 and abs(gap_dot(D_dot[1.0] / 2, 1.0) - E_target) < 1e-8'])

ADDS["3d03"] = dict(
    lab_title="orbitals of hydrogen-like ions",
    lab_md=r"""
A section through the $x$–$z$ plane of the density $|\psi_{n\ell m}|^2$, together with the radial distribution. Parameters: $n$, $\ell$, $m$ and the nuclear charge $Z$. Values with $\ell\ge n$ or $|m|>\ell$ are reduced to the largest allowed one.

**Experiments:** (1) Count radial and angular nodes for fixed $n$. What is conserved when you change $\ell$? (2) Compare $\ell=n-1$ with $\ell=0$. Which state looks like a Bohr orbit? (3) Double $Z$. How do the size and the mean potential energy scale?
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_orbital(n=3, ell=1, m=0, charge=1):
    from scipy.special import eval_genlaguerre, gammaln, lpmv
    l = min(ell, n - 1); mm = min(m, l)
    def radial(r):
        rho = 2 * charge * r / n
        norm = np.sqrt((2 * charge / n) ** 3 * np.exp(gammaln(n - l) - gammaln(n + l + 1)) / (2 * n))
        return norm * np.exp(-rho / 2) * rho**l * eval_genlaguerre(n - l - 1, 2 * l + 1, rho)
    size = 2.2 * n**2 / charge + 3 / charge
    q = np.linspace(-size, size, 300); x, z = np.meshgrid(q, q); r = np.hypot(x, z) + 1e-12
    ang = (2 * l + 1) / (4 * np.pi) * np.exp(gammaln(l - mm + 1) - gammaln(l + mm + 1)) * lpmv(mm, l, z / r) ** 2
    dens = radial(r) ** 2 * ang
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    im = ax[0].pcolormesh(q, q, np.sqrt(dens), shading="auto", cmap="magma"); fig.colorbar(im, ax=ax[0], label="$|\\psi|$")
    ax[0].set(xlabel="$x/a_0$", ylabel="$z/a_0$", aspect="equal", title=f"$n={n},\\ \\ell={l},\\ m={mm},\\ Z={charge}$")
    rr = np.linspace(1e-6, 2 * size, 6000); p = rr**2 * radial(rr) ** 2; dr = rr[1] - rr[0]
    ax[1].plot(rr, p); r_mean = np.sum(rr * p) * dr
    ax[1].axvline(r_mean, color="k", ls=":", label=f"$\\langle r\\rangle={r_mean:.2f}\\,a_0$")
    ax[1].set(xlabel="$r/a_0$", ylabel="$r^2R^2$", title=f"{n - l - 1} radial nodes"); ax[1].legend()
    plt.tight_layout(); plt.show()
    print(f"E = {-charge**2 / (2 * n**2):.4f} Ha; norm {np.sum(p) * dr:.6f}; <r> formula {(3 * n**2 - l * (l + 1)) / (2 * charge):.3f}")
''' + widget_block("lab_orbital", n=(3, 1, 7, 1), ell=(1, 0, 6, 1), m=(0, 0, 6, 1), charge=(1, 1, 5, 1)),
    rw_title="discovering deuterium in the Balmer spectrum",
    rw_md=r"""
**Problem.** Natural hydrogen contains about 0.015 % deuterium. In 1932 Urey, Brickwedde and Murphy identified this isotope from weak satellites of the Balmer lines. How far from H$_\alpha$ ($3\to2$) is the deuterium line, and what resolving power does a spectrometer need to separate the two?

**Theory.** The nucleus is not infinitely heavy, so the reduced mass replaces $m_e$ and $E_n=-hcR_\infty\,\dfrac{1}{1+m_e/M}\,\dfrac1{n^2}$. The wavelength is $\lambda^{-1}=\dfrac{R_\infty}{1+m_e/M}\left(\dfrac14-\dfrac19\right)$. We then *simulate* a spectrum of an enriched sample (20 % D) with thermal Doppler broadening at 500 K and three instrumental resolving powers $\mathcal R=\lambda/\delta\lambda$.
""",
    rw_code=r'''
from scipy import constants as SI

M_nuc = {"H": SI.m_p, "D": SI.physical_constants["deuteron mass"][0]}
lam_Ha = {iso: 1 / (SI.Rydberg / (1 + SI.m_e / M) * (1 / 4 - 1 / 9)) for iso, M in M_nuc.items()}
shift_HD = lam_Ha["H"] - lam_Ha["D"]
R_needed = lam_Ha["H"] / shift_HD
fwhm_D = {iso: lam_Ha[iso] * np.sqrt(8 * np.log(2) * SI.k * 500 / (M * SI.c**2)) for iso, M in M_nuc.items()}
for iso in lam_Ha:
    print(f"{iso}: vacuum wavelength {lam_Ha[iso] * 1e9:.4f} nm, Doppler width at 500 K {fwhm_D[iso] * 1e12:.1f} pm")
print(f"isotope shift {shift_HD * 1e9:.4f} nm, required resolving power about {R_needed:.0f}")

wl = np.linspace(-0.35, 0.25, 3000) * 1e-9 + lam_Ha["H"]
plt.figure(figsize=(8, 3.6)); dip = {}
for Rp in (2000, 5000, 50000):
    prof = np.zeros_like(wl)
    for iso, frac in (("H", 0.8), ("D", 0.2)):
        s_tot = np.hypot(fwhm_D[iso], lam_Ha[iso] / Rp) / np.sqrt(8 * np.log(2))
        prof += frac * np.exp(-(wl - lam_Ha[iso]) ** 2 / (2 * s_tot**2)) / s_tot
    prof /= prof.max(); plt.plot(wl * 1e9, prof, label=f"$\\mathcal{{R}}={Rp}$")
    dip[Rp] = int(np.sum((prof[1:-1] > prof[:-2]) & (prof[1:-1] > prof[2:])))
    print(f"resolving power {Rp:6d}: {dip[Rp]} visible maxima")
plt.xlabel("vacuum wavelength (nm)"); plt.ylabel("intensity (normalized)"); plt.legend(); plt.tight_layout(); plt.show()
''',
    rw_md2=r"""
**Conclusion.** The deuterium line lies 0.179 nm to the blue of H$_\alpha$, so a resolving power of about 3 700 is needed, which a good grating reaches easily. The real difficulty was abundance: at 0.015 % the weak line must stand out from the wing of a line several thousand times stronger, so Urey's group enriched the sample by distilling liquid hydrogen. The absolute
wavelengths here omit fine structure (relative size $\sim\alpha^2\approx5\times10^{-5}$) and are vacuum values, but these corrections almost cancel in the isotope *shift*. The same reduced-mass argument identifies deuterium in planetary atmospheres and interstellar gas.
""",
    checks=['checks["real problem: H-alpha isotope shift 0.179 nm; lines merge at R = 2000 and split at R = 5000"] = abs(shift_HD * 1e9 - 0.1786) < 5e-4 and dip == {2000: 1, 5000: 2, 50000: 2}'])

ADDS["3d04"] = dict(
    lab_title="Stark maps of hydrogen manifolds",
    lab_md=r"""
Diagonalize $H_0+Fz$ in the basis of all bound states with $n\le n_\text{max}$ at fixed $m$ (atomic units). Parameters: $n_\text{max}$, $m$, the largest field (in units of the classical ionization field $1/16n_\text{max}^4$) and the state whose composition is shown.

**Experiments:** (1) Check that the levels of the top manifold are straight lines with spacing $3nF$. (2) Raise $m$: how many lines remain, and why? (3) At which field do neighbouring manifolds cross? Compare with $F\approx1/3n^5$. This basis contains no continuum states, so it cannot describe ionization, and the quadratic shifts are incomplete.
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_stark(n_max=5, m=0, f_scaled=0.8, state=0):
    from scipy.special import eval_genlaguerre, gammaln
    m = min(m, n_max - 1)
    basis = [(n, l) for n in range(m + 1, n_max + 1) for l in range(m, n)]
    r = np.linspace(1e-6, 6 * n_max**2 + 30, 8000); dr = r[1] - r[0]
    def u_nl(n, l):
        rho = 2 * r / n
        return r * np.sqrt((2 / n) ** 3 * np.exp(gammaln(n - l) - gammaln(n + l + 1)) / (2 * n)) * np.exp(-rho / 2) * rho**l * eval_genlaguerre(n - l - 1, 2 * l + 1, rho)
    u = np.array([u_nl(*b) for b in basis]); rad = (u * r) @ u.T * dr
    z = np.zeros_like(rad)
    for i, (_, l1) in enumerate(basis):
        for j, (_, l2) in enumerate(basis):
            if l1 == l2 + 1:
                z[i, j] = z[j, i] = rad[i, j] * np.sqrt((l1**2 - m**2) / (4 * l1**2 - 1))
    e0 = np.array([-0.5 / n**2 for n, _ in basis])
    fields = np.linspace(0, f_scaled / (16 * n_max**4), 60)
    ev = np.array([np.linalg.eigvalsh(np.diag(e0) + f * z) for f in fields])
    w, c = np.linalg.eigh(np.diag(e0) + fields[-1] * z)
    top = np.arange(len(basis) - (n_max - m), len(basis)); pick = top[min(state, len(top) - 1)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(fields * 1e6, ev, color="C0", lw=0.8); ax[0].plot(fields * 1e6, ev[:, pick], color="C3", lw=2)
    span = max(0.5 / (n_max - 1) ** 2 - 0.5 / n_max**2, 1e-3) if n_max > 1 else 0.1
    ax[0].set(xlabel="field ($10^{-6}$ a.u.)", ylabel="$E$ (Ha)", title=f"Stark map, $m={m}$", ylim=(-0.5 / n_max**2 - 1.6 * span, -0.5 / n_max**2 + span))
    ax[1].bar(range(len(basis)), c[:, pick] ** 2); ax[1].set_xticks(range(len(basis)), [f"{n},{l}" for n, l in basis], rotation=90, fontsize=6)
    ax[1].set(xlabel="$n,\\ell$", ylabel="weight", title="composition of the red state at the largest field")
    plt.tight_layout(); plt.show()
    dip = np.sum(c[:, pick] * (z @ c[:, pick]))
    print(f"mean dipole <z> of the red state = {dip:.3f} a0 (largest linear-Stark value 1.5 n(n-1) = {1.5 * n_max * (n_max - 1):.1f})")
''' + widget_block("lab_stark", n_max=(5, 2, 8, 1), m=(0, 0, 3, 1), f_scaled=(0.8, 0.1, 3.0, 0.1), state=(0, 0, 7, 1)),
    rw_title="detecting and protecting a Rydberg atom",
    rw_md=r"""
**Problem.** Rydberg atoms are used in quantum computers and as field sensors. An experiment uses hydrogen-like states with $n=30$. (a) Which field must the detector apply to ionize them? (b) How well must stray electric fields be controlled if the most sensitive state may shift by at most 1 MHz?

**Method.** (a) Classically the electron escapes over the saddle point of $-1/r+Fz$, which lies at the energy $-2\sqrt F$. Setting this equal to $-1/2n^2$ gives $F_c=1/16n^4$ (the Stark shift itself is neglected).
(b) Diagonalize $z$ in the 30-dimensional $n=30$, $m=0$ manifold. The radial integrals are known: $\langle n\ell|r|n,\ell-1\rangle=-\tfrac32n\sqrt{n^2-\ell^2}$. The eigenvalues must be $\tfrac32nk$ with $k=n-1,n-3,\dots$, which tests the matrix.
""",
    rw_code=r'''
from scipy import constants as SI

F_au = SI.physical_constants["atomic unit of electric field"][0] / 100     # V/cm
MHz_per_Vcm = SI.e * SI.physical_constants["Bohr radius"][0] * 100 / SI.h * 1e-6   # shift of a dipole e a0 in 1 V/cm

def z_manifold(n):
    """Eigenvalues of z (a0) in the hydrogen manifold n, m = 0."""
    l = np.arange(1, n)
    off = -1.5 * n * np.sqrt(n**2 - l**2) * l / np.sqrt(4 * l**2 - 1)
    return np.linalg.eigvalsh(np.diag(off, 1) + np.diag(off, -1))

z30 = z_manifold(30)
err_z30 = np.abs(z30 - 1.5 * 30 * np.arange(-29, 30, 2)).max()
print(f"n = 30: largest dipole {z30[-1]:.1f} e a0, deviation from (3/2) n k: {err_z30:.1e}")
print("  n    ionization field (V/cm)   shift of the outer state (MHz per V/cm)   stray field for 1 MHz (mV/cm)")
ryd = {}
for n_ryd in (20, 30, 50, 70):
    slope_ryd = z_manifold(n_ryd)[-1] * MHz_per_Vcm
    ryd[n_ryd] = (F_au / (16 * n_ryd**4), slope_ryd)
    print(f"{n_ryd:4d}   {ryd[n_ryd][0]:22.1f}   {slope_ryd:38.0f}   {1e3 / slope_ryd:29.3f}")
''',
    rw_md2=r"""
**Conclusion.** About 400 V/cm ionizes an $n=30$ atom, a field that is easy to apply between plates a centimetre apart; a ground-state atom would need about $3\times10^8$ V/cm by the same criterion. This selectivity is the basis of *selective field ionization*, the standard Rydberg detector. The price is sensitivity: the outermost $n=30$ state shifts by 1.7 GHz per V/cm, so a
1 MHz tolerance requires stray fields below 0.6 mV/cm. The scalings $F_c\propto n^{-4}$ and $\Delta E\propto n^2$ make both trends stronger at high $n$. Experiments therefore use compensation electrodes and, with alkali atoms, low-$\ell$ states whose quantum defects remove the linear shift. The classical criterion ignores tunnelling and the Stark shift: red-shifted states of
hydrogen in fact ionize near $1/9n^4$, and blue-shifted ones at higher fields still.
""",
    checks=['checks["real problem: Rydberg n = 30 dipoles equal (3/2) n k, ionization field near 400 V/cm"] = err_z30 < 1e-9 and abs(ryd[30][0] - 397) < 1 and abs(ryd[30][1] / 1670 - 1) < 0.01'])

ADDS["3d05"] = dict(
    lab_title="Zeeman patterns of real spectral lines",
    lab_md=r"""
Weak-field Zeeman pattern of five lines, computed from Landé factors and Clebsch–Gordan coefficients. Parameters: the line, the field, the line width (Gaussian, FWHM) and the angle between the field and the line of sight.

**Experiments:** (1) Which lines show the "normal" triplet? Relate the answer to the total spin. (2) Look along the field ($0^\circ$): which components vanish? (3) At fixed line width, find the smallest field at which you can recognize the splitting for each line. Which is the best magnetometer? The weak-field treatment fails once the splitting is comparable with the fine structure.
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_zeeman(line="Fe I 630.25 nm", b_tesla=0.3, width_pm=4.0, angle=60):
    from math import factorial as f
    # name: (wavelength nm, (S, L, J) upper, (S, L, J) lower)
    lines = {"Fe I 630.25 nm": (630.25, (2, 1, 1), (2, 2, 0)), "Na D1 589.59 nm": (589.59, (0.5, 1, 0.5), (0.5, 0, 0.5)),
             "Na D2 589.00 nm": (589.00, (0.5, 1, 1.5), (0.5, 0, 0.5)), "Cd I 643.85 nm": (643.85, (0, 2, 2), (0, 1, 1)),
             "Hg I 546.07 nm": (546.07, (1, 0, 1), (1, 1, 2))}
    lam, up, lo = lines[line]
    def lande(s, l, j):
        return 0.0 if j == 0 else 1.5 + (s * (s + 1) - l * (l + 1)) / (2 * j * (j + 1))
    def cg(j1, m1, j2, m2, j, m):
        """Clebsch-Gordan coefficient (Racah formula)."""
        if abs(m1 + m2 - m) > 1e-9 or abs(m) > j or abs(m1) > j1:
            return 0.0
        F = lambda a: f(int(round(a)))
        pre = (2 * j + 1) * F(j1 + j2 - j) * F(j1 - j2 + j) * F(-j1 + j2 + j) / F(j1 + j2 + j + 1)
        pre *= F(j1 + m1) * F(j1 - m1) * F(j2 + m2) * F(j2 - m2) * F(j + m) * F(j - m); tot = 0.0
        for k in range(20):
            den = [k, j1 + j2 - j - k, j1 - m1 - k, j2 + m2 - k, j - j2 + m1 + k, j - j1 - m2 + k]
            if min(den) > -1e-9:
                tot += (-1) ** k / np.prod([float(F(a)) for a in den])
        return np.sqrt(pre) * tot
    g_u, g_l = lande(*up), lande(*lo); j_u, j_l = up[2], lo[2]
    lorentz = (lam * 1e-9) ** 2 * 1.602176634e-19 * b_tesla / (4 * np.pi * 9.1093837e-31 * 2.99792458e8) * 1e12   # pm
    th = np.deg2rad(angle); comp = []
    for m_l in np.arange(-j_l, j_l + 1):
        for q in (-1, 0, 1):
            m_u = m_l + q
            if abs(m_u) <= j_u:
                pol = np.sin(th) ** 2 if q == 0 else (1 + np.cos(th) ** 2) / 2
                comp.append((-(g_u * m_u - g_l * m_l) * lorentz, cg(j_l, m_l, 1, q, j_u, m_u) ** 2 * pol, q))
    span = max(4 * lorentz, 3 * width_pm); d = np.linspace(-span, span, 1500); s = width_pm / 2.3548
    prof = sum(a * np.exp(-(d - p) ** 2 / (2 * s**2)) for p, a, _ in comp); peak = max(prof.max(), 1e-12)
    fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(d, prof / peak, "k")
    for p, a, q in comp:
        ax.vlines(p, 0, a / max(c[1] for c in comp), color={0: "C2", 1: "C0", -1: "C3"}[q], lw=2)
    ax.set(xlabel="wavelength shift (pm)", ylabel="intensity", title=f"{line}, B = {b_tesla:g} T, angle {angle}° (green: $\\pi$, blue/red: $\\sigma^\\pm$)")
    plt.tight_layout(); plt.show()
    print(f"g_upper = {g_u:.3f}, g_lower = {g_l:.3f}; {len({round(c[0], 6) for c in comp if c[1] > 1e-9})} distinct components; normal Lorentz shift {lorentz:.2f} pm")
''' + widget_block("lab_zeeman", line=["Fe I 630.25 nm", "Na D1 589.59 nm", "Na D2 589.00 nm", "Cd I 643.85 nm", "Hg I 546.07 nm"], b_tesla=(0.3, 0.01, 2.0, 0.01), width_pm=(4.0, 0.5, 20.0, 0.5), angle=(60, 0, 90, 5)),
    rw_title="the magnetic field of a sunspot",
    rw_md=r"""
**Problem.** In 1908 Hale showed that sunspots are magnetic, because spectral lines from a spot are split. Solar observatories still use the Fe I line at 630.25 nm ($^5P_1$–$^5D_0$). Given a noisy line profile from a spot, what is the field strength and how certain is it?

**Method.** The lower level has $J=0$, so the pattern is a simple triplet with shift
$$\Delta\lambda=\frac{e\,g\,\lambda^2B}{4\pi m_ec},\qquad g(^5P_1)=\tfrac52 .$$
We *simulate* an absorption profile (true field 0.28 T, Gaussian components with 4.5 pm standard deviation, 1 % noise, 1.5 pm pixels) and fit $B$, the width and the two depths. The true value is used only to judge the result. This is a deliberately simple model: real inversions solve the radiative-transfer equation for polarized light.
""",
    rw_code=r'''
from scipy import constants as SI
from scipy.optimize import curve_fit

S_up, L_up, J_up = 2, 1, 1
g_Fe = 1.5 + (S_up * (S_up + 1) - L_up * (L_up + 1)) / (2 * J_up * (J_up + 1))
lam_Fe = 630.25e-9
pm_per_T = SI.e * g_Fe * lam_Fe**2 / (4 * np.pi * SI.m_e * SI.c) * 1e12

def spot_profile(d_pm, B, width, depth_sigma, depth_pi):
    """Continuum-normalized intensity at the wavelength offset d_pm (pm)."""
    gauss = lambda c: np.exp(-(d_pm - c) ** 2 / (2 * width**2))
    return 1 - depth_sigma * (gauss(-pm_per_T * B) + gauss(pm_per_T * B)) - depth_pi * gauss(0)

B_true = 0.28
rng_spot = np.random.default_rng(1908)
d_pix = np.arange(-40, 40.1, 1.5)
data_spot = spot_profile(d_pix, B_true, 4.5, 0.35, 0.25) + 0.01 * rng_spot.standard_normal(d_pix.size)
par_spot, cov_spot = curve_fit(spot_profile, d_pix, data_spot, p0=(0.2, 5, 0.3, 0.3), sigma=np.full(d_pix.size, 0.01), absolute_sigma=True)
err_B = np.sqrt(cov_spot[0, 0])
print(f"Lande factor {g_Fe}, splitting {pm_per_T:.1f} pm per tesla")
print(f"fitted field {par_spot[0]:.4f} +- {err_B:.4f} T = {par_spot[0] * 1e4:.0f} +- {err_B * 1e4:.0f} G (true value {B_true} T)")
d_fine = np.linspace(-40, 40, 500)
plt.figure(figsize=(8, 3.5)); plt.plot(d_pix, data_spot, "k.", label="simulated data"); plt.plot(d_fine, spot_profile(d_fine, *par_spot), label="fit")
plt.xlabel("wavelength offset (pm)"); plt.ylabel("intensity / continuum"); plt.legend(); plt.tight_layout(); plt.show()
B_blend = 2 * par_spot[1] / pm_per_T / 2
print(f"field at which the shift equals the line width (one standard deviation): {B_blend:.3f} T")
''',
    rw_md2=r"""
**Conclusion.** With 1 % noise the fit recovers a field of 0.28 T (2.8 kG) with a statistical error well below 1 %; typical spot umbrae have 0.2–0.4 T. The line is a good magnetometer because $g=5/2$ is large and the pattern is a pure triplet. Below roughly 0.1 T the shift is smaller than the line width and the components blend. Then the *circular polarization* of the two $\sigma$ components, which have opposite signs, is
measured instead. The quoted error is only statistical; in real data the model (field gradients, scattered light) dominates the uncertainty.
""",
    checks=['checks["real problem: sunspot field recovered within 4 sigma, Lande g = 5/2"] = g_Fe == 2.5 and abs(par_spot[0] - B_true) < 4 * err_B and err_B < 0.01'])
