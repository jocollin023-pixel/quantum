"""Builder for AP-03: WKB Approximation."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("AP-03", "The WKB Approximation: Quantization, Tunneling and Double Wells", module=5, week=11)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Bound-state energies of smooth wells, tunneling through a smooth barrier, tunnel splitting in a symmetric double well"),
    ("Analytical methods", "Expansion in $\\hbar$, connection formulas, Bohr–Sommerfeld quantization with Maslov index, Gamow factor, Landau–Lifshitz splitting formula"),
    ("Numerical methods", "Action integrals by quadrature with turning-point substitution, root finding, FD + Richardson reference spectra, backward ODE integration for exact transmission"),
    ("Prerequisites", "QM-03 (tunneling), QM-04 (oscillator), QM-07 (Airy functions), AP-02"),
    ("Packages", "`numpy`, `scipy` (`integrate`, `optimize`, `special`, `linalg`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 200 MB RAM, about 20 s"),
], ["Quadrature with endpoint singularities", "Root finding", "ODE integration", "FD eigenvalues"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Derive** the WKB wave function from an expansion of the phase in powers of $\hbar$, and state when it is valid.
2. **Apply** Bohr–Sommerfeld quantization $\oint p\,dx=2\pi\hbar(n+\mu/4)$, and explain the Maslov index $\mu$.
3. **Compute** WKB energies numerically for arbitrary smooth wells. Show that they are exact for the harmonic oscillator and that their error decreases with $n$ otherwise.
4. **Estimate** tunneling probabilities $T\approx e^{-2\theta}$ and double-well splittings, and compare them with exact results computed in the notebook.
""")

md(r"""
## 2. Physical background

The WKB (Wentzel–Kramers–Brillouin, with Jeffreys) method is the bridge between classical and quantum mechanics. When the de Broglie wavelength changes slowly on the scale of itself, a wave
follows classical trajectories with phase $\frac1\hbar\int p\,dx$. Bound states form when this phase fits the orbit. Old quantum theory guessed the rule; WKB derives it and corrects it by the Maslov index.

WKB gives the Gamow factor of α-decay (Gamow, 1928), field-emission currents (Fowler–Nordheim), the ammonia inversion splitting, instanton rates in chemistry, and semiclassical
spectra of atoms and quantum dots. It is accurate precisely where numerical methods become expensive: highly excited states and exponentially small tunneling rates.

**Questions investigated**

1. How accurate are Bohr–Sommerfeld energies, and how does the error depend on $n$?
2. How good is $e^{-2\theta}$ for transmission through a smooth barrier, deep in the tunneling regime and near the barrier top?
3. Can WKB predict the exponentially small splitting of a symmetric double well?
""")

md(r"""
## 3. Mathematical formulation

$$
-\frac{\hbar^2}{2m}\psi''+V(x)\psi=E\psi,\qquad p(x)=\sqrt{2m(E-V(x))},\qquad \kappa(x)=\sqrt{2m(V(x)-E)}.
$$

| Potential | Formula | Exact reference |
|---|---|---|
| harmonic | $\frac12x^2$ | $n+\frac12$ |
| quartic | $x^4$ | FD + Richardson (computed here) |
| linear | $|x|$ | Airy zeros (QM-07) |
| Morse | $D(1-e^{-\alpha x})^2$ | $\omega(n+\frac12)-\frac{\omega^2}{4D}(n+\frac12)^2$, $\omega=\alpha\sqrt{2D}$ |
| barrier | $V_0\,\mathrm{sech}^2(x/a)$ | closed form (Landau–Lifshitz §25) and ODE integration |
| double well | $\frac{1}{8a^2}(x^2-a^2)^2$ | FD + Richardson |

Units: $\hbar=m=1$. The double well is normalized so that each well has $\omega=1$; its barrier height is $a^2/8$.
""")

code(STANDARD_IMPORTS + r'''
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import ai_zeros, beta

print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Expansion in $\hbar$

Write $\psi=e^{iS(x)/\hbar}$ with $S=S_0+\hbar S_1+\hbar^2S_2+\dots$. The Schrödinger equation becomes $S'^2-i\hbar S''=p^2$. Order by order:

$$
\hbar^0:\ S_0'^2=p^2\Rightarrow S_0=\pm\int p\,dx,\qquad \hbar^1:\ 2S_0'S_1'=iS_0''\Rightarrow S_1=\tfrac i2\ln p,
$$

$$
\psi_\text{WKB}=\frac{C_\pm}{\sqrt{p}}\exp\Big(\pm\frac i\hbar\int^xp\,dx'\Big)\ \ (E>V),\qquad \frac{D_\pm}{\sqrt{\kappa}}\exp\Big(\pm\frac1\hbar\int^x\kappa\,dx'\Big)\ \ (E<V).
$$

The amplitude $1/\sqrt p$ is the classical probability density, proportional to the time spent near $x$. The expansion requires $|\hbar S_1'|\ll|S_0'|$, i.e. $\big|\frac{d\lambda}{dx}\big|\ll2\pi$ with $\lambda=2\pi\hbar/p$. This **fails at the
classical turning points**, where $p=0$.

### 4.2 Connection formulas and Bohr–Sommerfeld

Near a linear turning point the exact solution is an Airy function (QM-07). Its asymptotics give the connection formula that matches a decaying exponential to

$$
\frac{2}{\sqrt p}\cos\Big(\frac1\hbar\int_x^{x_2}p\,dx'-\frac\pi4\Big).
$$

Each smooth turning point contributes a phase loss of $\pi/2$ per round trip, and each hard wall a loss of $\pi$. Single-valuedness then gives

$$
\oint p\,dx=2\pi\hbar\Big(n+\frac\mu4\Big),\qquad \mu=\#\text{smooth turning points}+2\times\#\text{hard walls}\quad(\mu=2\text{ for a smooth well}).
$$

### 4.3 Tunneling and splitting

Between turning points $x_1<x_2$ under a barrier, the decaying solution reduces the amplitude by $e^{-\theta}$, with $\theta=\frac1\hbar\int_{x_1}^{x_2}\kappa\,dx$, so $T\approx e^{-2\theta}$. The uniform (Kemble, 1935) version
$T\approx(1+e^{2\theta})^{-1}$ stays finite at the barrier top. In a symmetric double well, the two lowest states are the even and odd combinations of the single-well states. Their splitting is (Landau and Lifshitz, §50)

$$
\Delta E\approx\frac{\hbar\omega}{\pi}e^{-\theta},\qquad\theta=\frac1\hbar\int_{-x_0}^{x_0}\kappa\,dx\ \ \text{at the Bohr–Sommerfeld energy of one well}.
$$

### 4.4 Closed forms (SymPy)

* Harmonic oscillator: $\oint p\,dx=2\pi E$, so $E_n=n+\frac12$, **exact**.
* Linear potential: $\oint p\,dx=\frac{8\sqrt2}{3}E^{3/2}$, so $E_n=\big[\frac{3\pi}{4\sqrt2}(n+\frac12)\big]^{2/3}$.
* Quartic: $\oint p\,dx=2\sqrt2\,E^{3/4}I$ with $I=\int_{-1}^1\sqrt{1-u^4}\,du=\frac12B(\frac14,\frac32)$, so $E_n=\big[\frac{\pi(n+\frac12)}{\sqrt2\,I}\big]^{4/3}$.
* $\mathrm{sech}^2$ barrier: $\theta=\pi a(\sqrt{2V_0}-\sqrt{2E})$.
""")

code(r'''
E, x, u = smp.symbols("E x u", positive=True)
ho_action = 2 * smp.integrate(smp.sqrt(2 * E - x**2), (x, -smp.sqrt(2 * E), smp.sqrt(2 * E)))
lin_action = 4 * smp.integrate(smp.sqrt(2 * (E - x)), (x, 0, E))
I_quart = smp.integrate(smp.sqrt(1 - u**4), (u, -1, 1))
I_quart_num = float(I_quart.evalf()) if I_quart.is_number else float(smp.N(smp.Integral(smp.sqrt(1 - u**4), (u, -1, 1))))
print("HO:     oint p dx =", smp.simplify(ho_action), " -> E_n =", smp.solve(smp.Eq(smp.simplify(ho_action), 2 * smp.pi * (smp.Symbol("n") + smp.Rational(1, 2))), E))
print("linear: oint p dx =", smp.simplify(lin_action))
print(f"quartic: I = {I_quart} = {I_quart_num:.12f};  B(1/4, 3/2)/2 = {beta(0.25, 1.5) / 2:.12f}")
# theta for sech^2 barrier: check numerically against pi a (sqrt(2 V0) - sqrt(2 E))
V0t, at, Et = 2.0, 1.5, 0.7
xt = at * np.arccosh(np.sqrt(V0t / Et))
theta_num = quad(lambda s: np.sqrt(max(2 * (V0t / np.cosh(s / at)**2 - Et), 0)), -xt, xt, epsabs=1e-13, epsrel=1e-13, limit=200)[0]
theta_formula = np.pi * at * (np.sqrt(2 * V0t) - np.sqrt(2 * Et))
print(f"sech^2 barrier: theta by quadrature {theta_num:.12f}, formula {theta_formula:.12f}")
sym_ok = (smp.simplify(ho_action - 2 * smp.pi * E) == 0 and smp.simplify(lin_action - 8 * smp.sqrt(2) / 3 * E**smp.Rational(3, 2)) == 0
          and abs(I_quart_num - beta(0.25, 1.5) / 2) < 1e-12 and abs(theta_num - theta_formula) < 1e-9)
assert sym_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 A general Bohr–Sommerfeld solver

**Algorithm.**
1. For a trial energy $E$, find the turning points $x_\pm(E)$ by bracketing and `brentq`.
2. Compute $J(E)=\oint p\,dx$ with the substitution $x=c-r\cos t$ ($c=\frac{x_++x_-}2$, $r=\frac{x_+-x_-}2$). This removes the square-root singularities at the endpoints, so Gauss–Kronrod quadrature converges fast.
3. Solve $J(E_n)=2\pi(n+\frac12)$ with `brentq`. The function $J$ is monotonic in $E$.
""")

code(r'''
def turning_points(V, E, x0):
    """Turning points left and right of the well minimum x0 (requires E > V(x0))."""
    f = lambda y: V(y) - E
    xl = x0 - 1.0
    while f(xl) < 0:
        xl = x0 - 2 * (x0 - xl)
    xr = x0 + 1.0
    while f(xr) < 0:
        xr = x0 + 2 * (xr - x0)
    return brentq(f, xl, x0, xtol=1e-15), brentq(f, x0, xr, xtol=1e-15)


def action(V, E, x0):
    xm, xp = turning_points(V, E, x0)
    c, r = (xm + xp) / 2, (xp - xm) / 2
    g = lambda t: np.sqrt(max(2 * (E - V(c - r * np.cos(t))), 0.0)) * r * np.sin(t)
    return 2 * quad(g, 0, np.pi, epsabs=1e-13, epsrel=1e-13, limit=400)[0]


def bs_levels(V, x0, nmax, Emax, mu=2):
    Vmin = V(x0)
    out = []
    for n in range(nmax):
        target = 2 * np.pi * (n + mu / 4)
        out.append(brentq(lambda e: action(V, e, x0) - target, Vmin + 1e-12, Emax, xtol=1e-14))
    return np.array(out)


def fd_levels(V, L, N, k):
    h = 2 * L / (N + 1)
    xg = -L + h * np.arange(1, N + 1)
    return sla.eigh_tridiagonal(1 / h**2 + V(xg), -0.5 / h**2 * np.ones(N - 1), select="i", select_range=(0, k - 1), eigvals_only=True)


def fd_reference(V, L, k, shift=0.0):
    Vs = lambda y: V(y + shift)
    return (4 * fd_levels(Vs, L, 7999, k) - fd_levels(Vs, L, 3999, k)) / 3


t0 = time.perf_counter()
nlev = 16
V_ho = lambda y: 0.5 * y**2
V_q = lambda y: y**4
V_lin = lambda y: abs(y)
Dm, am = 10.0, 0.5
V_morse = lambda y: Dm * (1 - np.exp(-am * y))**2
om_m = am * np.sqrt(2 * Dm)

E_bs = {"harmonic": bs_levels(V_ho, 0.0, nlev, 100.0),
        "quartic": bs_levels(V_q, 0.0, nlev, 200.0),
        "linear |x|": bs_levels(V_lin, 0.0, nlev, 50.0),
        "Morse": bs_levels(V_morse, 0.0, 8, Dm * 0.9999)}
az, azp = ai_zeros(nlev)[0], ai_zeros(nlev)[1]
lin_exact = np.sort(np.concatenate([2**(-1 / 3) * np.abs(azp[: (nlev + 1) // 2]), 2**(-1 / 3) * np.abs(az[: nlev // 2])]))
E_ex = {"harmonic": np.arange(nlev) + 0.5,
        "quartic": fd_reference(V_q, 6.0, nlev),
        "linear |x|": lin_exact,
        "Morse": om_m * (np.arange(8) + 0.5) - om_m**2 / (4 * Dm) * (np.arange(8) + 0.5)**2}
E_closed = {"quartic": (np.pi * (np.arange(nlev) + 0.5) / (np.sqrt(2) * I_quart_num))**(4 / 3),
            "linear |x|": (3 * np.pi / (4 * np.sqrt(2)) * (np.arange(nlev) + 0.5))**(2 / 3)}
print(f"Bohr-Sommerfeld solver time {time.perf_counter() - t0:.1f} s")
print(f"numerical BS vs closed form: quartic {np.max(np.abs(E_bs['quartic'] - E_closed['quartic'])):.1e}, linear {np.max(np.abs(E_bs['linear |x|'] - E_closed['linear |x|'])):.1e}")
print(f"FD check against Airy for |x| (lowest 6): {np.max(np.abs(fd_reference(V_lin, 25.0, 6) - lin_exact[:6])):.1e}   (grid contains the kink at x = 0)")
print(f"{'n':>3} | {'quartic BS':>11} {'exact':>11} {'rel err':>9} | {'|x| BS':>9} {'exact':>9} {'rel err':>9} | {'Morse err':>9} | {'HO err':>8}")
for k in (0, 1, 2, 3, 5, 7, 10, 15):
    rq = (E_bs["quartic"][k] - E_ex["quartic"][k]) / E_ex["quartic"][k]
    rl = (E_bs["linear |x|"][k] - E_ex["linear |x|"][k]) / E_ex["linear |x|"][k]
    me = f"{abs(E_bs['Morse'][k] - E_ex['Morse'][k]):.1e}" if k < 8 else ""
    print(f"{k:>3} | {E_bs['quartic'][k]:>11.6f} {E_ex['quartic'][k]:>11.6f} {rq:>9.1e} | {E_bs['linear |x|'][k]:>9.5f} {E_ex['linear |x|'][k]:>9.5f} {rl:>9.1e} | {me:>9} | {abs(E_bs['harmonic'][k] - k - 0.5):>8.1e}")
ho_exact_err = np.max(np.abs(E_bs["harmonic"] - E_ex["harmonic"]))
morse_exact_err = np.max(np.abs(E_bs["Morse"] - E_ex["Morse"]))
relq = np.abs(E_bs["quartic"] - E_ex["quartic"]) / E_ex["quartic"]
rell = np.abs(E_bs["linear |x|"] - E_ex["linear |x|"]) / E_ex["linear |x|"]
slope_q = np.polyfit(np.log(np.arange(4, nlev) + 0.5), np.log(relq[4:]), 1)[0]
slope_l = np.polyfit(np.log(np.arange(4, nlev) + 0.5), np.log(rell[4:]), 1)[0]
print(f"HO max error {ho_exact_err:.1e} | Morse max error {morse_exact_err:.1e} | relative-error decay exponents: quartic {slope_q:.2f}, linear {slope_l:.2f}")
assert ho_exact_err < 1e-10 and morse_exact_err < 1e-9
''')

md(r"""
**Results.**
* WKB is **exact for the harmonic oscillator and the Morse potential**. For both, all higher-order corrections in $\hbar$ to the quantization condition vanish.
* For the quartic and linear potentials, the relative error falls roughly as $(n+\frac12)^{-2}$. The quantization is semiclassically exact in the limit $n\to\infty$ (correspondence principle).
* The ground-state error is large: 18 % (quartic) and 9 % (linear), worse than a one-parameter variational estimate (2 %, AP-01), which also has the advantage of being an upper bound. Already at $n=3$, however, WKB is accurate to 0.3 %, and it gives the **entire spectrum** at once.

### 5.2 WKB wave functions and their breakdown at turning points
""")

code(r'''
nw = 10
Lw, Nw = 6.0, 6000
hw = 2 * Lw / (Nw + 1)
xw = -Lw + hw * np.arange(1, Nw + 1)
Ew, Uw = sla.eigh_tridiagonal(1 / hw**2 + xw**4, -0.5 / hw**2 * np.ones(Nw - 1), select="i", select_range=(nw, nw))
psi_ex = Uw[:, 0] / np.sqrt(hw)
Eb = E_bs["quartic"][nw]
xtp = Eb**0.25
inside = np.abs(xw) < xtp
p_w = np.sqrt(np.maximum(2 * (Eb - xw**4), 1e-300))
phase = np.zeros_like(xw)
phase[inside] = np.array([quad(lambda s: np.sqrt(max(2 * (Eb - s**4), 0)), xx, xtp, limit=200)[0] for xx in xw[inside]])
period = 2 * quad(lambda s: 1 / np.sqrt(max(2 * (Eb - s**4), 1e-300)), -xtp, xtp, limit=400)[0]
psi_wkb = np.where(inside, np.sqrt(4 / period) / np.sqrt(p_w) * np.cos(phase - np.pi / 4), np.nan)
if psi_ex[np.argmin(np.abs(xw - 0.5 * xtp))] * psi_wkb[np.argmin(np.abs(xw - 0.5 * xtp))] < 0:
    psi_ex = -psi_ex
mid = np.abs(xw) < 0.7 * xtp
wf_dev_mid = np.max(np.abs(psi_wkb[mid] - psi_ex[mid])) / np.max(np.abs(psi_ex))
print(f"n = {nw}: max |psi_WKB - psi_exact| / max|psi| for |x| < 0.7 x_t: {wf_dev_mid:.3f};  normalization from classical period T = {period:.4f}")
''')

md(r"""
Away from the turning points the primitive WKB function, normalized by the classical period ($|C|^2=4/T$), agrees with the exact state to better than 1 % at $n=10$. At $x\to\pm x_t$ it diverges, which is where the
Airy-function matching of §4.2 takes over.

### 5.3 Tunneling through a smooth barrier

**Algorithm.**
1. *Exact transmission, numerically*: set $\psi=e^{ikx}$ at $x=+X$ (transmitted wave only) and integrate the TISE backward to $x=-X$ with `solve_ivp` (DOP853, rtol $10^{-11}$). Decompose into $Ae^{ikx}+Be^{-ikx}$; then $T=1/|A|^2$.
   Backward integration from the transmitted side follows the growing solution, so it is stable even for $T\sim10^{-12}$.
2. *Closed form* for $V_0\,\mathrm{sech}^2(x/a)$ with $8V_0a^2>1$: $T=\dfrac{\sinh^2(\pi ka)}{\sinh^2(\pi ka)+\cosh^2\big(\frac\pi2\sqrt{8V_0a^2-1}\big)}$.
3. *WKB*: $e^{-2\theta}$ and Kemble's $(1+e^{2\theta})^{-1}$, with $\theta=\pi a(\sqrt{2V_0}-\sqrt{2E})$.
""")

code(r'''
def T_numeric(E, V0, a, X=None):
    k = np.sqrt(2 * E)
    X = X or 20 * a
    V = lambda s: V0 / np.cosh(s / a)**2
    rhs = lambda s, y: [y[1], 2 * (V(s) - E) * y[0]]
    sol = solve_ivp(rhs, [X, -X], [np.exp(1j * k * X), 1j * k * np.exp(1j * k * X)], method="DOP853", rtol=1e-11, atol=1e-14)
    psi, dpsi = sol.y[0, -1], sol.y[1, -1]
    A = (psi + dpsi / (1j * k)) / (2 * np.exp(-1j * k * X))
    B_ = (psi - dpsi / (1j * k)) / (2 * np.exp(1j * k * X))
    return 1 / abs(A)**2, abs(B_)**2 / abs(A)**2


def T_exact(E, V0, a):
    k = np.sqrt(2 * E)
    return np.sinh(np.pi * k * a)**2 / (np.sinh(np.pi * k * a)**2 + np.cosh(np.pi / 2 * np.sqrt(8 * V0 * a**2 - 1))**2)


theta_b = lambda E, V0, a: np.pi * a * (np.sqrt(2 * V0) - np.sqrt(2 * E))
V0b = 1.0
t0 = time.perf_counter()
Eg = np.linspace(0.05, 0.98, 24)
tun = {}
for ab in (1.0, 3.0):
    Tn = np.array([T_numeric(e, V0b, ab) for e in Eg])
    tun[ab] = dict(Tnum=Tn[:, 0], Rnum=Tn[:, 1], Tex=T_exact(Eg, V0b, ab), Tg=np.exp(-2 * theta_b(Eg, V0b, ab)), Tk=1 / (1 + np.exp(2 * theta_b(Eg, V0b, ab))))
print(f"barrier calculations: {time.perf_counter() - t0:.1f} s")
num_vs_exact = max(np.max(np.abs(tun[ab]["Tnum"] / tun[ab]["Tex"] - 1)) for ab in tun)
unit = max(np.max(np.abs(tun[ab]["Tnum"] + tun[ab]["Rnum"] - 1)) for ab in tun)
print(f"ODE integration vs closed form: max relative deviation {num_vs_exact:.1e};  R + T - 1: {unit:.1e}")
for ab in tun:
    i_lo, i_hi = 0, -1
    print(f"a = {ab}: E = {Eg[i_lo]:.2f}: T_exact = {tun[ab]['Tex'][i_lo]:.3e}, e^(-2 theta) = {tun[ab]['Tg'][i_lo]:.3e} (ratio {tun[ab]['Tex'][i_lo] / tun[ab]['Tg'][i_lo]:.3f});"
          f"  E = {Eg[i_hi]:.2f}: T_exact = {tun[ab]['Tex'][i_hi]:.3f}, Kemble = {tun[ab]['Tk'][i_hi]:.3f}, e^(-2 theta) = {tun[ab]['Tg'][i_hi]:.3f}")
semi = [T_exact(0.3, V0b, ab) / np.exp(-2 * theta_b(0.3, V0b, ab)) for ab in (1.0, 2.0, 4.0, 8.0)]
print("T_exact / e^(-2 theta) at E = 0.3 for a = 1, 2, 4, 8:", np.round(semi, 4), "; predicted exp(pi(sqrt(8V0a^2) - sqrt(8V0a^2-1))):",
      np.round([np.exp(np.pi * (np.sqrt(8 * V0b * ab**2) - np.sqrt(8 * V0b * ab**2 - 1))) for ab in (1.0, 2.0, 4.0, 8.0)], 4))
assert num_vs_exact < 1e-6 and unit < 1e-8
''')

md(r"""
**Results.**
* The backward ODE integration reproduces the closed-form transmission to about $10^{-10}$ relative accuracy, even at $T\sim10^{-9}$, and conserves $R+T=1$.
* Deep in the tunneling regime, $e^{-2\theta}$ gets the **exponent** right. The remaining prefactor tends to 1 as the barrier becomes semiclassical ($a\to\infty$): the ratio is $e^{\pi(\sqrt{8V_0a^2}-\sqrt{8V_0a^2-1})}\to1$.
* Near the barrier top $e^{-2\theta}\to1$ fails, while Kemble's uniform formula correctly gives $T\to\frac12$ at $E=V_0$.

### 5.4 Tunnel splitting in a symmetric double well

**Algorithm.**
1. For $V=\frac1{8a^2}(x^2-a^2)^2$ with $a=2.5,\dots,5$, solve Bohr–Sommerfeld in one well for $E_0$, and compute the classical frequency $\omega(E_0)=2\pi/T(E_0)$ and $\theta(E_0)$.
2. Evaluate the Landau–Lifshitz formula.
3. Compute the exact splitting as the difference of the two lowest FD eigenvalues, with Richardson extrapolation. Discretization errors of the even and odd states nearly cancel in the difference.
""")

code(r'''
def dw_wkb(a):
    V = lambda y: (y**2 - a**2)**2 / (8 * a**2)
    Eb0 = brentq(lambda e: action(V, e, a) - np.pi, 1e-10, a**2 / 8 * 0.999, xtol=1e-15)
    xm, xp = turning_points(V, Eb0, a)
    c, r = (xm + xp) / 2, (xp - xm) / 2
    Tcl = 2 * quad(lambda t: r * np.sin(t) / np.sqrt(max(2 * (Eb0 - V(c - r * np.cos(t))), 1e-300)), 0, np.pi, epsabs=1e-14, epsrel=1e-12, limit=400)[0]
    th = quad(lambda y: np.sqrt(max(2 * (V(y) - Eb0), 0)), -xm, xm, epsabs=1e-14, epsrel=1e-13, limit=400)[0]
    return Eb0, 2 * np.pi / Tcl, th, (2 * np.pi / Tcl) / np.pi * np.exp(-th)


def dw_exact(a):
    V = lambda y: (y**2 - a**2)**2 / (8 * a**2)
    sp_ = []
    for N in (8001, 16003):
        e = fd_levels(V, a + 6, N, 2)
        sp_.append((e[1] - e[0], e[0]))
    return (4 * sp_[1][0] - sp_[0][0]) / 3, sp_[1][1]


t0 = time.perf_counter()
a_list = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
dw = {a: (dw_wkb(a), dw_exact(a)) for a in a_list}
print(f"double-well calculations: {time.perf_counter() - t0:.1f} s")
print(f"{'a':>4} {'V_b':>6} {'E0 (BS)':>9} {'E0 (FD)':>9} {'omega(E0)':>9} {'theta':>7} {'dE exact':>11} {'dE LL':>11} {'ratio':>7}")
ratios = []
for a in a_list:
    (Eb0, om, th, LL), (dEx, E0fd) = dw[a]
    ratios.append(dEx / LL)
    print(f"{a:>4} {a**2 / 8:>6.3f} {Eb0:>9.5f} {E0fd:>9.5f} {om:>9.5f} {th:>7.3f} {dEx:>11.4e} {LL:>11.4e} {dEx / LL:>7.4f}")
print(f"sqrt(pi/e) = {np.sqrt(np.pi / np.e):.4f}")
dw_ok = all(0.95 < r < 1.1 for r in ratios) and all(np.diff(ratios) > 0) and dw[5.0][1][0] < 1e-6
assert dw_ok
''')

md(r"""
**Results.** The splitting falls by five orders of magnitude between $a=2.5$ and $a=5$, and the Landau–Lifshitz formula follows it to within 2–7 %. The exponent $e^{-\theta}$ carries the essential physics. The ratio
exact/LL is not 1, however. It grows slowly with barrier height, toward the value $\sqrt{\pi/e}\approx1.075$ that Garg (2000) derived for the deep-barrier limit: the simple matching at the well bottom misses this prefactor. Exponentially
small quantities are where WKB is indispensable, because a direct numerical calculation must resolve a difference of nearly equal eigenvalues.

## 6. Comparison of numerical methods

| Quantity | WKB | Exact or numerical | WKB quality |
|---|---|---|---|
| HO, Morse levels | Bohr–Sommerfeld | analytic | exact |
| quartic, linear levels | Bohr–Sommerfeld | FD / Airy | error $\propto n^{-2}$; 10–20 % at $n=0$ |
| deep tunneling $T$ | $e^{-2\theta}$ | closed form, ODE | exponent exact, prefactor $\to1$ semiclassically |
| near-top $T$ | Kemble $(1+e^{2\theta})^{-1}$ | closed form | qualitatively right, $T(V_0)=\frac12$ |
| tunnel splitting | Landau–Lifshitz | FD + Richardson | 2–7 % over five decades |
""")

code(r'''
print(f"quartic n=0 rel. error {relq[0]:.2e}, n=15 {relq[15]:.2e} | splitting ratio range {min(ratios):.3f}-{max(ratios):.3f}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
nn = np.arange(nlev) + 0.5
ax.loglog(nn, relq, "o-", label="quartic $x^4$")
ax.loglog(nn, rell, "s-", label="linear $|x|$")
ax.loglog(nn, np.maximum(np.abs(E_bs["harmonic"] - E_ex["harmonic"]) / E_ex["harmonic"], 1e-16), "^", label="harmonic (exact)")
ax.loglog(nn[:8], np.maximum(np.abs(E_bs["Morse"] - E_ex["Morse"]) / E_ex["Morse"], 1e-16), "v", label="Morse (exact)")
ax.loglog(nn, 0.01 * nn**-2.0, "k:", lw=1, label=r"$\propto(n+\frac{1}{2})^{-2}$")
ax.set_xlabel(r"$n+\frac{1}{2}$"); ax.set_ylabel("relative error of Bohr-Sommerfeld energy"); ax.legend(fontsize=8)
ax.set_title("Bohr-Sommerfeld accuracy")

ax = axs[0, 1]
ax.plot(xw, psi_ex, "k", lw=1.2, label=f"exact (FD), n = {nw}")
ax.plot(xw, psi_wkb, "C3--", lw=1.2, label="primitive WKB")
ax.axvline(xtp, color="gray", ls=":"); ax.axvline(-xtp, color="gray", ls=":")
ax.set_ylim(-1.5, 1.5); ax.set_xlim(-2.6, 2.6); ax.set_xlabel("x"); ax.set_ylabel(r"$\psi$")
ax.legend(fontsize=8); ax.set_title(r"Quartic well: WKB wave function (dotted: turning points)")

ax = axs[1, 0]
for ab, c in zip((1.0, 3.0), ("C0", "C1")):
    ax.semilogy(Eg, tun[ab]["Tex"], color=c, lw=2, label=f"exact, a = {ab}")
    ax.semilogy(Eg, tun[ab]["Tnum"], "o", color=c, ms=3, mfc="none", label="ODE integration" if ab == 1.0 else None)
    ax.semilogy(Eg, tun[ab]["Tg"], "--", color=c, label=r"$e^{-2\theta}$" if ab == 1.0 else None)
    ax.semilogy(Eg, tun[ab]["Tk"], ":", color=c, lw=2, label=r"Kemble $(1+e^{2\theta})^{-1}$" if ab == 1.0 else None)
ax.set_xlabel(r"$E/V_0$"); ax.set_ylabel("T"); ax.legend(fontsize=8)
ax.set_title(r"Transmission through $V_0\,\mathrm{sech}^2(x/a)$")

ax = axs[1, 1]
ax.semilogy(a_list, [dw[a][1][0] for a in a_list], "ko-", label="exact (FD + Richardson)")
ax.semilogy(a_list, [dw[a][0][3] for a in a_list], "C3s--", label=r"Landau-Lifshitz $\frac{\omega}{\pi}e^{-\theta}$")
ax2 = ax.twinx(); ax2.plot(a_list, ratios, "C2^:", label="ratio exact/LL"); ax2.axhline(np.sqrt(np.pi / np.e), color="C2", lw=0.8, ls="--")
ax2.set_ylim(0.9, 1.15); ax2.set_ylabel("ratio exact / LL", color="C2")
ax.set_xlabel("well separation a  (barrier height a²/8)"); ax.set_ylabel(r"splitting $\Delta E$")
ax.legend(loc="lower left", fontsize=8); ax.set_title("Double-well tunnel splitting")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(power=4.0, n=0):
    V = lambda y: abs(y)**power
    Ebs = bs_levels(V, 0.0, n + 1, 1e3)[-1]
    Efd = fd_reference(V, 1.5 * Ebs**(1 / power) + 3, n + 1)[-1]
    print(f"V = |x|^{power:.2f}, n = {n}: E_BS = {Ebs:.6f}, E_FD = {Efd:.6f}, rel. error {(Ebs - Efd) / Efd:.2e}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, power=widgets.FloatSlider(value=4.0, min=1.0, max=8.0, step=0.5), n=widgets.IntSlider(value=0, min=0, max=10))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: tunnelling through barriers of any shape

Barrier $V(x)=V_0\,(1-|x/a|^p)$ for $|x|<a$ ($\hbar=m=1$ units with adjustable mass). WKB, $T=1/(1+e^{2S})$ with $S=\int\kappa\,dx$, is compared with a transfer-matrix solution. Parameters: height, half-width, shape exponent $p$, mass and energy.

**Experiments:** (1) $p=2$ is the parabolic barrier: where is WKB excellent? (2) Increase $p$ towards a rectangular barrier. Why does the *prefactor* become wrong while the slope of $\ln T$ stays right? (3) Make the barrier low or thin until $S\approx1$. What fails first? For $E>V_0$, WKB is not evaluated.
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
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

try:
    import ipywidgets as widgets
    widgets.interact(lab_wkb_barrier, height=widgets.FloatSlider(value=4.0, min=0.5, max=15.0, step=0.5, continuous_update=False),
                     half_width=widgets.FloatSlider(value=1.5, min=0.3, max=4.0, step=0.1, continuous_update=False),
                     power=widgets.FloatSlider(value=2.0, min=1.0, max=20.0, step=0.5, continuous_update=False),
                     mass=widgets.FloatSlider(value=1.0, min=0.2, max=3.0, step=0.1, continuous_update=False),
                     energy=widgets.FloatSlider(value=1.5, min=0.05, max=15.0, step=0.05, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_wkb_barrier()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Classical orbits carry quantum phases.** Bohr–Sommerfeld states that each eigenstate occupies an area $2\pi\hbar$ of phase space. The Maslov correction $\mu/4$ is the wave-mechanical memory of the turning points: a
reflected wave loses a quarter period at each smooth caustic. The exactness for the oscillator and Morse potential is special. For generic potentials the correction terms vanish only as $\hbar\to0$, i.e. for large $n$.

**Exponentials dominate tunneling.** Transmission and splittings depend exponentially on $\theta=\frac1\hbar\int\kappa\,dx$, which grows with the barrier area and with $\sqrt m$. This explains why electrons tunnel through nanometre barriers while protons hardly
do, and why ammonia inverts at 24 GHz while heavier analogues invert far more slowly. Prefactors are corrections of order one. Getting them right needs care (uniform approximations, instantons) but rarely changes the order of magnitude.

**Where WKB fails.** Near turning points, for low-lying states of strongly anharmonic potentials, near barrier tops, and whenever the potential varies on the scale of the wavelength (a step, a hard
wall). The Maslov index then changes; see the Level 3 challenge.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: alpha decay: 24 orders of magnitude from one integral

**Problem.** $^{212}$Po lives for less than a microsecond, $^{232}$Th for longer than the age of the universe. Their $\alpha$ energies differ only by a factor of 2.2. Explain this, and *predict* the half-life of $^{240}$Pu, which matters for the handling of plutonium.

**Model (Gamow; Gurney and Condon, 1928).** An $\alpha$ particle inside the daughter nucleus hits the Coulomb barrier with a frequency $\nu=v/2R$ and escapes with probability $P=e^{-2S}$:
$$S=\frac1\hbar\int_R^b\!\sqrt{2\mu\left(\frac{2Z_de^2}{4\pi\epsilon_0r}-Q\right)}\,dr,\qquad t_{1/2}=\frac{\ln2}{\nu\,P\,f}.$$
Here $R=1.2\,(A_d^{1/3}+4^{1/3})$ fm and $b$ is the outer turning point. The single adjustable number $f$ (probability that an $\alpha$ particle is preformed, and errors of the simple model) is fitted to ten nuclides and then used for $^{240}$Pu, which is *not* in the fit. $Q$ values and half-lives are rounded evaluated data for ground-state $\alpha$ decays of even–even nuclei.
""")

code(r'''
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
''')

md(r"""
**Conclusion.** One integral and one fitted constant reproduce half-lives over 24 decades with an rms error of 0.2 decades. The prediction for $^{240}$Pu, 6 200 years, is within 5 % of the measured 6 561 years; an agreement that good is partly luck, since the typical error is a factor of 1.6. The exponent $2S$ varies only from 32 to 89, but it is exponentiated, and that explains the enormous range: a change of $Q$ by 0.1 MeV
changes the half-life of $^{240}$Pu by a factor of 4. The nuclear radius enters exponentially too, so the fitted $f$ depends strongly on the choice of 1.2 fm and should not be read as a measured preformation probability. The half-lives used are total ones; decays to excited daughter states (typically 20–30 % in the heavier nuclides) are ignored.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does the WKB amplitude scale as $1/\sqrt{p}$? Interpret it classically.
2. Why does the quantization condition contain $n+\frac12$ and not $n$?
3. Why is the WKB tunneling probability more reliable for thick barriers than for thin ones?

### B. Guided mathematical exercises
4. Derive $E_n^\text{WKB}$ for $V=|x|^\nu$ in closed form in terms of Beta functions. Recover the $\nu=1,2,4$ cases.
5. Show that $\theta=\pi a(\sqrt{2V_0}-\sqrt{2E})$ for the $\mathrm{sech}^2$ barrier.
6. Derive the Landau–Lifshitz splitting formula from the even and odd combinations of single-well WKB states.

### C. Programming exercises
7. Compute the second-order WKB correction to the quantization condition for $x^4$, and check that it reduces the ground-state error.
8. Implement WKB transmission for an arbitrary smooth barrier (Eckart, Gaussian) and compare it with backward ODE integration.

### D. Numerical investigation
9. For the double well, compare the LL formula with the instanton formula $\Delta E=2\omega\sqrt{\frac{\omega a^2}{\pi}}\,\dots$ (see Garg, 2000). Which prefactor matches your FD data?
10. Study how the ground-state WKB error of $|x|^\nu$ depends on $\nu$ for $\nu\in[1,10]$. Where is WKB worst?

### E. Independent problem
11. **Gamow factor.** Model α-decay with a Coulomb barrier outside a square well. Compute $\theta$ analytically, and compare the decay-rate ratio of two isotopes with the Geiger–Nuttall law.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1 for $V=\cosh x-1$, using FD as the reference. Does the error decrease with $n$ as for the quartic well?

### Level 2 — Independent investigation: uniform approximations
Replace the primitive WKB wave function near the turning points by the Airy-function (Langer) uniform approximation, and compare with the exact $n=0,1,10$ states of the quartic oscillator. Quantify the improvement in $\langle x^2\rangle$.

### Level 3 — Research question: quantization with hard walls
*Hypothesis:* "For a potential with one hard wall and one smooth turning point (e.g. the half-oscillator $V=\frac12x^2$, $x>0$, or a linear potential on a hard floor), Bohr–Sommerfeld quantization with Maslov index $\mu=3$,
i.e. $\oint p\,dx=2\pi(n+\frac34)$, is exact or nearly exact. With two hard walls ($\mu=4$) it reproduces the infinite well exactly."

Test it for the half-oscillator (exact: the odd HO levels), the "quantum bouncer" $V=x$, $x>0$ (exact: Airy zeros), and a box with a tilted floor (FD reference). When does a steep but smooth wall make the
transition from $\mu=2$ to $\mu=3$? Study $V=x^{2k}$ for large $k$.
""")

md(r"""
## 11. References

### Foundational
1. G. Wentzel, "Eine Verallgemeinerung der Quantenbedingungen für die Zwecke der Wellenmechanik", *Z. Phys.* **38**, 518 (1926).
2. H. A. Kramers, "Wellenmechanik und halbzahlige Quantisierung", *Z. Phys.* **39**, 828 (1926).
3. L. Brillouin, "La mécanique ondulatoire de Schrödinger", *C. R. Acad. Sci.* **183**, 24 (1926).
4. G. Gamow, "Zur Quantentheorie des Atomkernes", *Z. Phys.* **51**, 204 (1928).
5. E. C. Kemble, "A contribution to the theory of the B. W. K. method", *Phys. Rev.* **48**, 549 (1935).
6. L. D. Landau and E. M. Lifshitz, *Quantum Mechanics (Non-relativistic Theory)*, 3rd ed., Pergamon (1977), §§46–50 and §25 (sech² barrier).
7. A. Garg, "Tunnel splittings for one-dimensional potential wells revisited", *Am. J. Phys.* **68**, 430 (2000).

### Further reading (optional)
8. M. Brack and R. K. Bhaduri, *Semiclassical Physics*, Westview (2003).
9. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), ch. 9.
""")

self_test_cell(B, r'''
checks["real problem: alpha decay (rms < 0.5 decades, Pu-240 predicted within a factor 3)"] = np.sqrt(np.mean(resid_a**2)) < 0.5 and 1 / 3 < t_Pu240 / 6561 < 3  # added: real-world
checks["SymPy: HO action 2 pi E, linear action, quartic integral, sech^2 theta"] = sym_ok
checks["WKB exact for harmonic oscillator"] = ho_exact_err < 1e-10
checks["WKB exact for Morse potential"] = morse_exact_err < 1e-9
checks["numerical BS equals closed forms"] = np.max(np.abs(E_bs["quartic"] - E_closed["quartic"])) < 1e-9 and np.max(np.abs(E_bs["linear |x|"] - E_closed["linear |x|"])) < 1e-9
checks["BS error decreases with n (quartic, linear)"] = slope_q < -1.5 and slope_l < -1.5 and relq[-1] < relq[0] / 100 and rell[-1] < rell[0] / 100
checks["WKB wave function agrees away from turning points"] = wf_dev_mid < 0.1
checks["ODE transmission matches closed form, R+T=1"] = num_vs_exact < 1e-6 and unit < 1e-8
checks["Kemble T(V0) -> 1/2, e^-2theta prefactor -> 1"] = abs(1 / (1 + np.exp(2 * theta_b(1.0, 1.0, 3.0))) - 0.5) < 1e-12 and abs(semi[-1] - 1) < abs(semi[0] - 1)
checks["double-well splitting: LL within 10 %"] = dw_ok
''')

OUTPUT = B.save("notebooks/05_approximation_methods/AP-03_wkb_approximation.ipynb")
