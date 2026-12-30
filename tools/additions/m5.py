"""Additions for Module 5 (AP-01 ... AP-03)."""
from common import WIDGET_NOTE, widget_block
ADDS = {}

ADDS["ap01"] = dict(
    lab_title="shaping a trial function by hand",
    lab_md=r"""
Be the optimizer. The trial function is $\psi\propto(1+\beta x^2)\,e^{-\alpha x^2}$ in units $\hbar=m=1$. Parameters: $\alpha$, $\beta$, the potential, and its strength $g$.

**Experiments:** (1) For the quartic well, minimize the energy with $\beta=0$ first and then with both parameters. How much does each step gain? (2) Compare the *energy* error with the *overlap* error: which is smaller, and why? (3) Try the double well. Which values of $\beta$ help, and what does the trial function look like?
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_trial(alpha=1.0, beta=0.0, potential="quartic", strength=1.0):
    from scipy.linalg import eigh_tridiagonal
    x = np.linspace(-7, 7, 1401); h = x[1] - x[0]
    v = {"harmonic": 0.5 * strength * x**2, "quartic": strength * x**4, "linear |x|": strength * np.abs(x), "double well": strength * (x**2 - 1.5) ** 2}[potential]
    w, u = eigh_tridiagonal(1 / h**2 + v, -0.5 / h**2 * np.ones(x.size - 1), select="i", select_range=(0, 0))
    exact = u[:, 0] / np.sqrt(h) * np.sign(u[x.size // 2, 0])
    def energy(a, b):
        g = (1 + b * x**2) * np.exp(-a * x**2); dg = (2 * b * x - 2 * a * x * (1 + b * x**2)) * np.exp(-a * x**2)
        return np.sum(0.5 * dg**2 + v * g**2) / np.sum(g**2), g / np.sqrt(np.sum(g**2) * h)
    e, psi = energy(alpha, beta)
    if np.sum(psi * exact) < 0:
        psi = -psi
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(x, exact, "k--", label="exact"); ax[0].plot(x, psi, "C3", label="trial"); ax[0].set(xlabel="$x$", ylabel="$\\psi$", xlim=(-4, 4)); ax[0].legend()
    aa = np.linspace(0.1, 4, 120); ax[1].plot(aa, [energy(a, beta)[0] for a in aa]); ax[1].axhline(w[0], color="k", ls="--"); ax[1].plot(alpha, e, "ro")
    ax[1].set(xlabel="$\\alpha$", ylabel="$\\langle H\\rangle$", title=f"energy at $\\beta={beta:g}$ (dashed: exact)", ylim=(w[0] - 0.1 * abs(w[0]) - 0.05, w[0] + 3 * abs(w[0]) + 0.5))
    plt.tight_layout(); plt.show()
    print(f"E_trial = {e:.5f}, E_exact = {w[0]:.5f}, excess {e - w[0]:.5f}; 1 - |overlap|^2 = {1 - (np.sum(psi * exact) * h) ** 2:.5f}")
''' + widget_block("lab_trial", alpha=(1.0, 0.1, 4.0, 0.05), beta=(0.0, -1.0, 5.0, 0.05), potential=["quartic", "harmonic", "linear |x|", "double well"], strength=(1.0, 0.1, 4.0, 0.1)),
    rw_title="is the negative hydrogen ion stable?",
    rw_md=r"""
**Problem.** The light of the Sun is absorbed mainly by H$^-$ ions in its atmosphere. This is only possible if a proton binds *two* electrons, that is, if the energy lies below $-0.5$ hartree (hydrogen atom plus a free electron). Does it? A variational calculation gives an upper bound, so *one* good trial function is a proof.

**Method.** We compare three levels of theory for a nuclear charge $Z=1$:
1. the screened product $e^{-\zeta(r_1+r_2)}$ of §4.4, with $E=-(Z-\tfrac5{16})^2$;
2. Chandrasekhar's "in–out" function $e^{-ar_1-br_2}+e^{-br_1-ar_2}$ (1944), where the two electrons sit at different distances;
3. Hylleraas functions $e^{-ks}s^it^{2j}u^m$, with $s=r_1+r_2$, $t=r_1-r_2$, $u=r_{12}$. They contain the electron–electron distance explicitly and lead to a generalized eigenvalue problem (§4.3).

All integrals are elementary. For the Hylleraas basis, $\int_0^\infty\!ds\int_0^s\!du\int_0^u\!dt\;s^at^bu^ce^{-2ks}=\dfrac{(a+b+c+2)!}{(b+1)(b+c+2)(2k)^{a+b+c+3}}$.
""",
    rw_code=r'''
from math import factorial
from scipy.linalg import eigh
from scipy.optimize import minimize, minimize_scalar
from scipy import constants as SI

def E_inout(p, Z=1.0):
    """Energy of exp(-a r1 - b r2) + exp(-b r1 - a r2)."""
    a, b = np.abs(p)
    I = lambda q: 8 * np.pi / q**3                                          # int exp(-q r) d3r
    K = lambda q: 4 * np.pi / q**2                                          # int exp(-q r)/r d3r
    J = lambda p_, q: 4 * np.pi * (8 * np.pi / q**3 * (1 / p_**2 - 1 / (p_ + q) ** 2) - 8 * np.pi / (q**2 * (p_ + q) ** 3))   # with 1/r12
    c = a + b
    norm = I(2 * a) * I(2 * b) + I(c) ** 2
    # -1/2 nabla^2 e^{-qr} = (-q^2/2 + q/r) e^{-qr}
    one = -(a**2 + b**2) / 2 * norm + (a - Z) * K(2 * a) * I(2 * b) + (b - Z) * I(2 * a) * K(2 * b) + (a + b - 2 * Z) * K(c) * I(c)
    return (one + J(2 * a, 2 * b) + J(c, c)) / norm

def hylleraas(k, basis, Z=1.0):
    """Lowest energy in the basis exp(-k s) s^i t^(2j) u^m."""
    def integral(terms):
        return sum(c * factorial(a + b + d + 2) / ((b + 1) * (b + d + 2) * (2 * k) ** (a + b + d + 3)) for (a, b, d), c in terms.items() if c != 0)
    def mul(p, q):
        out = {}
        for (a, b, c), x in p.items():
            for (d, e, f), y in q.items():
                out[a + d, b + e, c + f] = out.get((a + d, b + e, c + f), 0) + x * y
        return out
    def add(*ps):
        out = {}
        for p in ps:
            for key, x in p.items():
                out[key] = out.get(key, 0) + x
        return out
    f = [{(i, 2 * j, m): 1.0} for i, j, m in basis]
    ds = [add({(i, 2 * j, m): -k}, {(i - 1, 2 * j, m): i} if i else {}) for i, j, m in basis]
    dt = [{(i, 2 * j - 1, m): 2 * j} if j else {} for i, j, m in basis]
    du = [{(i, 2 * j, m - 1): m} if m else {} for i, j, m in basis]
    vol = {(2, 0, 1): 1.0, (0, 2, 1): -1.0}                                 # u (s^2 - t^2)
    su, tu = {(1, 0, 2): 1.0, (1, 2, 0): -1.0}, {(2, 1, 0): 1.0, (0, 1, 2): -1.0}   # s(u^2 - t^2), t(s^2 - u^2)
    pot = {(1, 0, 1): -4.0 * Z, (2, 0, 0): 1.0, (0, 2, 0): -1.0}
    nb = len(basis); Hm, Sm = np.zeros((nb, nb)), np.zeros((nb, nb))
    for p in range(nb):
        for q in range(p, nb):
            kin = add(mul(ds[p], ds[q]), mul(dt[p], dt[q]), mul(du[p], du[q]))
            cross = add(mul(su, add(mul(du[p], ds[q]), mul(du[q], ds[p]))), mul(tu, add(mul(du[p], dt[q]), mul(du[q], dt[p]))))
            ff = mul(f[p], f[q])
            Hm[p, q] = Hm[q, p] = integral(add(mul(vol, kin), cross, mul(pot, ff)))
            Sm[p, q] = Sm[q, p] = integral(mul(vol, ff))
    d = 1 / np.sqrt(np.diag(Sm))
    return eigh(Hm * np.outer(d, d), Sm * np.outer(d, d), eigvals_only=True)[0]

E_scr = -(1 - 5 / 16) ** 2
opt_io = minimize(E_inout, (1.0, 0.3), method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-12))
hyl_check = hylleraas(1.7, [(0, 0, 0)], Z=2) - (1.7**2 - 4 * 1.7 + 5 / 8 * 1.7)      # known one-term helium energy
print(f"Hylleraas code against the one-term helium formula: {hyl_check:.1e}")
print(f"screened product:         {E_scr:.6f} Ha")
print(f"in-out function:          {opt_io.fun:.6f} Ha   (a = {max(opt_io.x):.4f}, b = {min(opt_io.x):.4f})")
E_hyl = {}
for deg in (1, 2, 3, 4):
    bas = [(i, j, m) for i in range(deg + 1) for j in range(deg // 2 + 1) for m in range(deg + 1) if i + 2 * j + m <= deg]
    best = minimize_scalar(lambda k: hylleraas(k, bas), bounds=(0.35, 1.2), method="bounded", options=dict(xatol=1e-4))
    E_hyl[deg] = best.fun
    print(f"Hylleraas, {len(bas):2d} functions:  {best.fun:.6f} Ha   (k = {best.x:.3f})")
Ha_eV = SI.physical_constants["Hartree energy in eV"][0]
EA = (-0.5 - E_hyl[4]) * Ha_eV
print(f"electron affinity >= {EA:.3f} eV; detachment threshold {SI.h * SI.c / SI.e / EA * 1e9:.0f} nm")
''',
    rw_md2=r"""
**Conclusion.** Yes: H$^-$ is stable. The screened product gives $-0.473$ Ha and would *wrongly* suggest that the second electron is not bound; an upper bound above $-0.5$ proves nothing. Chandrasekhar's function gives $-0.5133$ Ha, below the threshold, and therefore *proves* binding. Its parameters ($a=1.04$, $b=0.28$) show the physics: one electron stays close to the proton and the other is far away.
The 22-term Hylleraas function reaches $-0.52767$ Ha (exact nonrelativistic value: $-0.52775$ Ha). The resulting electron affinity of 0.753 eV is close to the measured 0.754 eV. Light with a wavelength below about 1650 nm can detach the electron, so H$^-$ absorbs over the whole visible and near-infrared range, which makes it the main source of opacity in the solar photosphere.
""",
    checks=['checks["real problem: H- is bound (bounds decrease and stay above -0.527751 Ha)"] = abs(hyl_check) < 1e-12 and E_scr > -0.5 > opt_io.fun > E_hyl[2] > E_hyl[3] > E_hyl[4] > -0.527751 and abs(opt_io.fun + 0.5133) < 1e-4 and E_hyl[4] < -0.527'])

ADDS["ap02"] = dict(
    lab_title="when does the perturbation series help?",
    lab_md=r"""
The oscillator $\tfrac12p^2+\tfrac12x^2+\lambda_3x^3+\lambda_4x^4$. Parameters: both couplings, the level $n$, and the highest order of the Rayleigh–Schrödinger series. The reference is diagonalization in 90 oscillator states.

**Experiments:** (1) Set $\lambda_4=0.01$: how many orders are useful? (2) Raise $\lambda_4$ to 0.1. From which order does the error grow again? (3) Raise $n$. Why does the series fail earlier? (4) Set $\lambda_4=0$ and $\lambda_3=0.05$: why do odd orders vanish? (Without a quartic term the cubic potential has no true ground state. The basis only shows the long-lived one.)
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_series(cubic=0.0, quartic=0.03, level=0, order=12):
    m = 90; n = np.arange(m); x = np.diag(np.sqrt(n[1:] / 2), 1); x = x + x.T
    big = np.diag(np.sqrt(np.arange(1, m + 6) / 2), 1); big = big + big.T
    v = cubic * np.linalg.matrix_power(big, 3)[:m, :m] + quartic * np.linalg.matrix_power(big, 4)[:m, :m]
    e0 = n + 0.5; res = np.zeros(m); res[n != level] = 1 / (level - n[n != level])
    psi = [np.eye(m)[level]]; en = [e0[level]]
    for k in range(1, order + 1):                                          # Rayleigh-Schroedinger recursion
        en.append(v[level] @ psi[k - 1])
        psi.append(res * (v @ psi[k - 1] - sum(en[j] * psi[k - j] for j in range(1, k))))
    w, u = np.linalg.eigh(np.diag(e0) + v); exact = w[np.argmax(np.abs(u[level]))]
    partial = np.cumsum(en); err = np.abs(partial - exact) + 1e-16
    q = np.linspace(-6, 6, 300); fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(q, q**2 / 2, "k:", lw=1); ax[0].plot(q, q**2 / 2 + cubic * q**3 + quartic * q**4); ax[0].axhline(exact, color="C3")
    ax[0].set(xlabel="$x$", ylabel="$V$", ylim=(-1, max(6, 1.6 * exact)), title="potential and exact level")
    ax[1].semilogy(err, "o-"); ax[1].set(xlabel="order", ylabel="|partial sum − exact|", title="error of the series"); plt.tight_layout(); plt.show()
    print(f"exact {exact:.8f}; first order {partial[1]:.6f}; best order {np.argmin(err)} with error {err.min():.1e}")
''' + widget_block("lab_series", cubic=(0.0, -0.1, 0.1, 0.005), quartic=(0.03, 0.0, 0.3, 0.005), level=(0, 0, 8, 1), order=(12, 1, 25, 1)),
    rw_title="the proton radius from muonic hydrogen",
    rw_md=r"""
**Problem.** The proton is not a point. In 2010–2013 its charge radius was measured from the 2S–2P transition of *muonic* hydrogen, where a muon replaces the electron. The measured interval is 202.3706(23) meV (Antognini et al., *Science* **339**, 417, 2013). What is the radius? Why use muons?

**Method.** Inside the proton the potential is weaker than $-e^2/4\pi\epsilon_0r$. For *any* charge distribution with mean square radius $r_p^2$ much smaller than the atom, first-order perturbation theory gives
$$\Delta E_{nS}=\frac{2\pi}{3}\,\frac{e^2}{4\pi\epsilon_0}\,|\psi_{nS}(0)|^2r_p^2=\frac{2}{3}\,\frac{\alpha^4m_r^3c^4r_p^2}{\hbar^2n^3}.$$
P states are almost unaffected. We check the $r_p^2$ law by integrating the perturbation of a uniformly charged sphere (radius $\sqrt{5/3}\,r_p$) with the full 2S wave function. Then we combine our coefficient with the QED prediction for a pointlike proton. In the published theory, $\Delta E=206.0336-5.2275\,r_p^2+0.0332$ meV ($r_p$ in fm); the last term is two-photon exchange.
""",
    rw_code=r'''
from scipy import constants as SI
from scipy.integrate import quad

hc_fm = SI.hbar * SI.c / SI.e * 1e9                                         # hbar c in MeV fm (1e15 fm/m * 1e-6 MeV/eV)
masses = {"electron": SI.m_e, "muon": SI.physical_constants["muon mass"][0]}

def size_coeff(m_lep, n):
    """First-order shift of an nS level per r_p^2, in eV/fm^2."""
    mr = m_lep * SI.m_p / (m_lep + SI.m_p) * SI.c**2 / SI.e * 1e-6         # MeV
    return 2 / 3 * SI.alpha**4 * mr**3 / (hc_fm**2 * n**3) * 1e6

def sphere_shift_2S(m_lep, rp):
    """First-order shift (eV) of the 2S level by a uniformly charged sphere, with the full wave function."""
    mr = m_lep * SI.m_p / (m_lep + SI.m_p) * SI.c**2 / SI.e * 1e-6
    aB = hc_fm / (SI.alpha * mr); Rs = np.sqrt(5 / 3) * rp
    dV = lambda r: SI.alpha * hc_fm * (1 / r - (3 - (r / Rs) ** 2) / (2 * Rs))
    dens = lambda r: (1 - r / (2 * aB)) ** 2 * np.exp(-r / aB) / (2 * aB**3)               # R_20^2
    return quad(lambda r: dV(r) * dens(r) * r**2, 0, Rs, epsabs=0, epsrel=1e-11)[0] * 1e6

for lep, m_lep in masses.items():
    c2S = size_coeff(m_lep, 2)
    print(f"{lep:9s}: 2S shift {c2S:.4e} eV/fm^2 = {c2S * SI.e / SI.h * 1e-3:.4g} kHz/fm^2;  sphere integral / r^2 law at 0.84 fm: {sphere_shift_2S(m_lep, 0.84) / (c2S * 0.84**2):.5f}")
coef_mu = size_coeff(masses["muon"], 2) * 1e3                               # meV/fm^2
gain_mu = size_coeff(masses["muon"], 2) / size_coeff(masses["electron"], 2)
point_QED = 206.0336 + 0.0332                                               # meV, theory without the r_p^2 term
rp_first = np.sqrt((point_QED - 202.3706) / coef_mu)
rp_full = np.sqrt((point_QED - 202.3706) / 5.2275)
print(f"muonic shift is {gain_mu:.3g} times the electronic one")
print(f"coefficient: first order {coef_mu:.4f}, published {5.2275} meV/fm^2")
print(f"proton radius: {rp_first:.4f} fm (our coefficient), {rp_full:.4f} fm (published coefficient); effect of r_p on the interval {coef_mu * rp_first**2:.2f} meV")
''',
    rw_md2=r"""
**Conclusion.** The radius is 0.841 fm with the published coefficient; our first-order coefficient alone gives 0.843 fm. The 0.6 % difference between the coefficients comes mainly from relativistic and radiative corrections. The muon is 207 times heavier than the electron, so its orbit is smaller and $|\psi(0)|^2$ is larger by the cube of the reduced-mass ratio: the finite-size shift is 6.4 million times larger and
contributes 3.7 meV, or 2 % of the interval. This value was 4 % smaller than the radius accepted in 2010 (0.8768 fm), a discrepancy known as the "proton radius puzzle"; several later measurements with ordinary hydrogen and electron scattering support the smaller value. Perturbation theory is excellent here because $r_p$ is about 300 times smaller than the muonic Bohr radius: the exact integral deviates from the $r_p^2$ law by only 0.3 %.
""",
    checks=['checks["real problem: proton radius 0.84 fm from muonic hydrogen, coefficient within 1% of the published one"] = abs(coef_mu / 5.2275 - 1) < 0.01 and abs(rp_full - 0.8409) < 2e-4 and abs(sphere_shift_2S(masses["muon"], 0.84) / (coef_mu * 1e-3 * 0.84**2) - 1) < 0.01'])

ADDS["ap03"] = dict(
    lab_title="tunnelling through barriers of any shape",
    lab_md=r"""
Barrier $V(x)=V_0\,(1-|x/a|^p)$ for $|x|<a$ ($\hbar=m=1$ units with adjustable mass). WKB, $T=1/(1+e^{2S})$ with $S=\int\kappa\,dx$, is compared with a transfer-matrix solution. Parameters: height, half-width, shape exponent $p$, mass and energy.

**Experiments:** (1) $p=2$ is the parabolic barrier: where is WKB excellent? (2) Increase $p$ towards a rectangular barrier. Why does the *prefactor* become wrong while the slope of $\ln T$ stays right? (3) Make the barrier low or thin until $S\approx1$. What fails first? For $E>V_0$, WKB is not evaluated.
""" + WIDGET_NOTE,
    lab_code=r'''
def lab_wkb_barrier(height=4.0, half_width=1.5, power=2.0, mass=1.0, energy=1.5):
    n = 600; edges = np.linspace(-half_width, half_width, n + 1); mid = (edges[1:] + edges[:-1]) / 2; h = edges[1] - edges[0]
    v = height * (1 - np.abs(mid / half_width) ** power)
    def exact(e):
        """Product of layer matrices for (psi, psi'), vectorized in the energy."""
        k = np.sqrt(2 * mass * e); a, b, c, d = np.ones_like(e, complex), np.zeros_like(e, complex), np.zeros_like(e, complex), np.ones_like(e, complex)
        for vj in v:
            q = np.sqrt(2 * mass * (e - vj) + 0j) + 1e-12; co, si = np.cos(q * h), np.sin(q * h)
            a, b, c, d = co * a + si / q * c, co * b + si / q * d, -q * si * a + co * c, -q * si * b + co * d
        return 4 * k**2 / np.abs(1j * k * (a + d) + k**2 * b - c) ** 2
    def wkb(e):
        return 1 / (1 + np.exp(2 * np.sum(np.sqrt(np.maximum(2 * mass * (v - e), 0))) * h))
    es = np.linspace(0.02, 1.5, 150) * height; below = es < height
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(mid, v); ax[0].axhline(energy, color="C3"); ax[0].set(xlabel="$x$", ylabel="$V$", title="barrier and energy")
    ax[1].semilogy(es, exact(es), label="transfer matrix"); ax[1].semilogy(es[below], [wkb(e) for e in es[below]], "k--", label="WKB")
    ax[1].axvline(energy, color="C3", lw=0.8); ax[1].set(xlabel="$E$", ylabel="$T$"); ax[1].legend(); plt.tight_layout(); plt.show()
    t_ex = exact(np.array([energy]))[0]
    print(f"T exact {t_ex:.4e}" + (f", WKB {wkb(energy):.4e}, ratio {wkb(energy) / t_ex:.3f}" if energy < height else " (above the barrier)"))
''' + widget_block("lab_wkb_barrier", height=(4.0, 0.5, 15.0, 0.5), half_width=(1.5, 0.3, 4.0, 0.1), power=(2.0, 1.0, 20.0, 0.5), mass=(1.0, 0.2, 3.0, 0.1), energy=(1.5, 0.05, 15.0, 0.05)),
    rw_title="alpha decay: 24 orders of magnitude from one integral",
    rw_md=r"""
**Problem.** $^{212}$Po lives for less than a microsecond, $^{232}$Th for longer than the age of the universe. Their $\alpha$ energies differ only by a factor of 2.2. Explain this, and *predict* the half-life of $^{240}$Pu, which matters for the handling of plutonium.

**Model (Gamow; Gurney and Condon, 1928).** An $\alpha$ particle inside the daughter nucleus hits the Coulomb barrier with a frequency $\nu=v/2R$ and escapes with probability $P=e^{-2S}$:
$$S=\frac1\hbar\int_R^b\!\sqrt{2\mu\left(\frac{2Z_de^2}{4\pi\epsilon_0r}-Q\right)}\,dr,\qquad t_{1/2}=\frac{\ln2}{\nu\,P\,f}.$$
Here $R=1.2\,(A_d^{1/3}+4^{1/3})$ fm and $b$ is the outer turning point. The single adjustable number $f$ (probability that an $\alpha$ particle is preformed, and errors of the simple model) is fitted to ten nuclides and then used for $^{240}$Pu, which is *not* in the fit. $Q$ values and half-lives are rounded evaluated data for ground-state $\alpha$ decays of even–even nuclei.
""",
    rw_code=r'''
from scipy import constants as SI
from scipy.integrate import quad

yr = 365.25 * 86400
# nuclide: (Z, A, Q in MeV, half-life in s)
alpha_data = {"Po-212": (84, 212, 8.954, 2.95e-7), "Po-214": (84, 214, 7.834, 1.64e-4), "Rn-220": (86, 220, 6.405, 55.6),
              "Rn-222": (86, 222, 5.590, 3.823 * 86400), "Pu-238": (94, 238, 5.593, 87.7 * yr), "Ra-226": (88, 226, 4.871, 1600 * yr),
              "Th-230": (90, 230, 4.770, 7.54e4 * yr), "U-234": (92, 234, 4.858, 2.455e5 * yr), "U-238": (92, 238, 4.270, 4.468e9 * yr),
              "Th-232": (90, 232, 4.082, 1.40e10 * yr)}
MeV = 1e6 * SI.e
ke2 = SI.e**2 / (4 * np.pi * SI.epsilon_0)

def gamow_halflife(Z, A, Q):
    """log10 of the half-life (s) without preformation factor, and the exponent 2S."""
    mu = 4.0015 * (A - 4) / A * SI.atomic_mass
    R = 1.2e-15 * ((A - 4) ** (1 / 3) + 4 ** (1 / 3)); b = 2 * (Z - 2) * ke2 / (Q * MeV)
    S = quad(lambda th: 2 * b * np.sin(th) ** 2, 0, np.arccos(np.sqrt(R / b)))[0] * np.sqrt(2 * mu * Q * MeV) / SI.hbar   # r = b cos^2(th)
    nu = np.sqrt(2 * Q * MeV / mu) / (2 * R)
    return np.log10(np.log(2) / nu) + 2 * S / np.log(10), 2 * S

calc_a = np.array([gamow_halflife(*v[:3])[0] for v in alpha_data.values()])
expt_a = np.log10([v[3] for v in alpha_data.values()])
log_f = -np.mean(expt_a - calc_a)
resid_a = expt_a - (calc_a - log_f)
print("nuclide   Q (MeV)     2S    log10 t (model)   log10 t (data)")
for (nuc, v), c_t, x_t in zip(alpha_data.items(), calc_a, expt_a):
    print(f"{nuc:8s} {v[2]:7.3f} {gamow_halflife(*v[:3])[1]:8.1f} {c_t - log_f:14.2f} {x_t:16.2f}")
print(f"fitted factor f = {10**log_f:.3f}; rms deviation {np.sqrt(np.mean(resid_a**2)):.2f} decades over a range of {np.ptp(expt_a):.0f} decades")
t_Pu240 = 10 ** (gamow_halflife(94, 240, 5.256)[0] - log_f) / yr
print(f"prediction for Pu-240 (Q = 5.256 MeV): {t_Pu240:.0f} years; measured 6561 years")
sens_a = gamow_halflife(94, 240, 5.156)[0] - gamow_halflife(94, 240, 5.256)[0]
print(f"lowering Q by 0.1 MeV lengthens the half-life by a factor {10**sens_a:.1f}")
x_gn = np.array([(v[0] - 2) / np.sqrt(v[2]) for v in alpha_data.values()])
plt.figure(figsize=(7, 4)); plt.plot(x_gn, expt_a, "ko", label="data"); order_gn = np.argsort(x_gn); plt.plot(x_gn[order_gn], (calc_a - log_f)[order_gn], "C3x-", lw=0.8, label="WKB, one fitted constant")
for nuc, xx, yy in zip(alpha_data, x_gn, expt_a):
    plt.annotate(nuc, (xx, yy), textcoords="offset points", xytext=(6, -9), fontsize=7)
plt.xlabel("$Z_d/\\sqrt{Q}$ (MeV$^{-1/2}$)"); plt.ylabel("$\\log_{10}(t_{1/2}/\\mathrm{s})$"); plt.legend(); plt.tight_layout(); plt.show()
''',
    rw_md2=r"""
**Conclusion.** One integral and one fitted constant reproduce half-lives over 24 decades with an rms error of 0.2 decades. The prediction for $^{240}$Pu, 6 200 years, is within 5 % of the measured 6 561 years; an agreement that good is partly luck, since the typical error is a factor of 1.6. The exponent $2S$ varies only from 32 to 89, but it is exponentiated, and that explains the enormous range: a change of $Q$ by 0.1 MeV
changes the half-life of $^{240}$Pu by a factor of 4. The nuclear radius enters exponentially too, so the fitted $f$ depends strongly on the choice of 1.2 fm and should not be read as a measured preformation probability. The half-lives used are total ones; decays to excited daughter states (typically 20–30 % in the heavier nuclides) are ignored.
""",
    checks=['checks["real problem: alpha decay (rms < 0.5 decades, Pu-240 predicted within a factor 3)"] = np.sqrt(np.mean(resid_a**2)) < 0.5 and 1 / 3 < t_Pu240 / 6561 < 3'])
