"""Builder for SC-03: Central-Potential Scattering."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("SC-03", "Scattering by a Central Potential: Partial Waves, Phase Shifts and Cross Sections", module=6, week=12)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Elastic scattering by a hard sphere, a square well and an attractive Gaussian well"),
    ("Analytical methods", "Partial-wave expansion, optical theorem, hard-sphere and square-well phase shifts, effective range limit, Levinson's theorem"),
    ("Numerical methods", "Numerov integration of the radial equation matched to $j_\\ell,n_\\ell$; Calogero's variable-phase method; Gauss–Legendre angular integration; FD bound-state counting"),
    ("Prerequisites", "3D-02 (spherical well, Numerov with $\\ell$), SC-01, SC-02"),
    ("Packages", "`numpy`, `scipy` (`special`, `integrate`, `linalg`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 20 s"),
], ["Numerov", "Variable-phase ODE", "Gaussian quadrature", "Tridiagonal eigenvalues"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Expand** a scattering solution in partial waves, and express $f(\theta)$, $d\sigma/d\Omega$ and $\sigma$ through the phase shifts $\delta_\ell(k)$.
2. **Compute** phase shifts numerically by integrating the radial equation with Numerov and matching to spherical Bessel functions. Validate them against the hard sphere and the square well.
3. **Verify** the optical theorem, the low-energy limit $\sigma\to4\pi a_s^2$, and the unitarity bound $\sigma_\ell\leq4\pi(2\ell+1)/k^2$.
4. **Apply** Levinson's theorem, which relates the zero-energy phase shift to the number of bound states, and recognize a shape resonance.
""")

md(r"""
## 2. Physical background

Almost everything we know about interactions at small scales comes from scattering. Examples: Rutherford's nucleus, nuclear forces from neutron–proton scattering, the interatomic potentials behind
Bose–Einstein condensates (characterized by a single number, the scattering length), and electron–atom collisions in plasmas and gas discharges.

For a spherically symmetric potential, angular momentum is conserved. Each partial wave $\ell$ scatters independently, and its entire effect is a **phase shift** $\delta_\ell$ of the outgoing wave. At low energy only a few
partial waves contribute, because the centrifugal barrier keeps slow particles with $\ell\geq1$ away from a short-range potential. This makes the partial-wave method the natural tool for cold collisions, nuclear physics and atomic physics.

**Questions investigated**

1. How large is the cross section of a hard sphere, at low and at high energy, compared with its geometric size $\pi a^2$?
2. How do phase shifts encode bound states (Levinson) and quasi-bound states (resonances)?
3. How can the optical theorem serve as a numerical consistency check?
""")

md(r"""
## 3. Mathematical formulation

$$
\psi\xrightarrow{r\to\infty}e^{ikz}+f(\theta)\frac{e^{ikr}}{r},\qquad \psi=\sum_\ell(2\ell+1)i^\ell\frac{u_\ell(r)}{kr}P_\ell(\cos\theta),
$$

$$
u_\ell''+\Big[k^2-\frac{\ell(\ell+1)}{r^2}-U(r)\Big]u_\ell=0,\qquad U=2V\ \ (\hbar=m=1),\qquad u_\ell(0)=0.
$$

Beyond the range of $V$: $u_\ell/r\propto\cos\delta_\ell\,j_\ell(kr)-\sin\delta_\ell\,n_\ell(kr)\to\sin(kr-\ell\pi/2+\delta_\ell)/kr$.

| Potential | Definition |
|---|---|
| hard sphere | $V=\infty$ for $r<a$ |
| square well | $V=-V_0$ for $r<a$ |
| Gaussian well | $V=-V_0e^{-r^2}$, $V_0=12$ (two s, one p bound state) |
""")

code(STANDARD_IMPORTS + r'''
from scipy.special import spherical_jn, spherical_yn, eval_legendre
from scipy.integrate import solve_ivp

print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Amplitude, cross sections and the optical theorem

Comparing the asymptotic form with the expansion of $e^{ikz}$ gives

$$
f(\theta)=\frac1k\sum_\ell(2\ell+1)e^{i\delta_\ell}\sin\delta_\ell\,P_\ell(\cos\theta),\qquad
\sigma=\frac{4\pi}{k^2}\sum_\ell(2\ell+1)\sin^2\delta_\ell=\frac{4\pi}{k}\,\mathrm{Im}f(0).
$$

The last equality is the **optical theorem**: the flux removed from the forward beam equals the total scattered flux. Each partial wave is bounded by the **unitarity limit** $\sigma_\ell\leq\frac{4\pi}{k^2}(2\ell+1)$, reached at $\delta_\ell=\pi/2$.

### 4.2 Benchmarks

* **Hard sphere** ($u_\ell(a)=0$): $\tan\delta_\ell=j_\ell(ka)/n_\ell(ka)$. For s-waves $\delta_0=-ka$, so $\sigma\to4\pi a^2$ as $k\to0$: four times the geometric cross section. At high energy $\sigma\to2\pi a^2$: geometric
  absorption $\pi a^2$ plus an equal diffraction peak (the "shadow").
* **Square well** ($K=\sqrt{k^2+2V_0}$): matching logarithmic derivatives at $r=a$ gives
  $\tan\delta_\ell=\dfrac{k\,j_\ell'(ka)j_\ell(Ka)-K\,j_\ell(ka)j_\ell'(Ka)}{k\,n_\ell'(ka)j_\ell(Ka)-K\,n_\ell(ka)j_\ell'(Ka)}$. The scattering length is $a_s=a\big(1-\tan(K_0a)/(K_0a)\big)$ with $K_0=\sqrt{2V_0}$.
* **Threshold law**: for short-range potentials $\tan\delta_\ell\propto k^{2\ell+1}$ as $k\to0$, and $\delta_0\approx-ka_s$, so $\sigma\to4\pi a_s^2$.

### 4.3 Levinson's theorem

With $\delta_\ell(\infty)=0$ and $\delta_\ell(k)$ continuous in $k$,

$$
\delta_\ell(0)=N_\ell\,\pi,
$$

where $N_\ell$ is the number of bound states with angular momentum $\ell$. The exception, an s-wave zero-energy resonance, adds $\pi/2$. Phase shifts *know* the bound-state spectrum. In the Friedel-sum picture of SC-02, each bound state
"removes" one continuum state.

### 4.4 Shape resonances

An attractive well plus the centrifugal barrier $\ell(\ell+1)/2r^2$ can hold a quasi-bound state at $E>0$. Near it $\delta_\ell$ rises rapidly through $\pi/2$, and $\sigma_\ell$ reaches the unitarity limit in a Breit–Wigner peak. This is the 3D, angular-momentum version of the
double barrier (SC-02).
""")

code(r'''
k_, a_, d_ = smp.symbols("k a delta", positive=True)
x_ = smp.symbols("x", positive=True)
j0 = smp.sin(x_) / x_
n0 = -smp.cos(x_) / x_
tan_d0 = smp.simplify((j0 / n0).subs(x_, k_ * a_))
print("hard sphere, l = 0: tan delta_0 =", tan_d0, " -> delta_0 = -k a")
sig0 = smp.limit(4 * smp.pi / k_**2 * smp.sin(-k_ * a_)**2, k_, 0)
print("low-energy hard-sphere cross section:", sig0)
opt = smp.simplify(smp.im(smp.exp(smp.I * d_) * smp.sin(d_)) - smp.sin(d_)**2)
print("per partial wave: Im(e^{i delta} sin delta) - sin^2 delta =", opt)
V0s = smp.symbols("V_0", positive=True)
K0 = smp.sqrt(2 * V0s)
kk = smp.symbols("kk", positive=True)
Kk = smp.sqrt(kk**2 + 2 * V0s)
delta0_sw = smp.atan(kk / Kk * smp.tan(Kk * a_)) - kk * a_
a_s = smp.limit(-delta0_sw / kk, kk, 0)
print("square well scattering length a_s =", smp.simplify(a_s))
sym_ok = tan_d0 == -smp.tan(k_ * a_) and sig0 == 4 * smp.pi * a_**2 and opt == 0 and smp.simplify(a_s - a_ * (1 - smp.tan(K0 * a_) / (K0 * a_))) == 0
assert sym_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 Numerov integration and matching

**Algorithm.**
1. Grid $r_n=r_0+nh$ on $[r_0,r_\text{max}]$, with $r_0=0$ (or $r_0=a$ for the hard sphere) and $u_0=0$, $u_1=h^{\ell+1}$. Here $r_\text{max}$ lies beyond the range of $V$.
2. Numerov recursion $f_{n+1}u_{n+1}=(12-10f_n)u_n-f_{n-1}u_{n-1}$ with $f_n=1-\frac{h^2}{12}g_n$ and $g=\frac{\ell(\ell+1)}{r^2}+U-k^2$.
3. Match at two radii $r_1<r_2$ beyond the potential: with $\gamma=u(r_2)/u(r_1)$,
   $\tan\delta_\ell=\dfrac{\gamma r_1j_\ell(kr_1)-r_2j_\ell(kr_2)}{\gamma r_1n_\ell(kr_1)-r_2n_\ell(kr_2)}$.

This gives $\delta_\ell$ modulo $\pi$. The absolute phase follows by continuity in $k$, starting from high energy where $\delta_\ell\to0$ (§5.3).
""")

code(r'''
def numerov_delta(U, k, l, rmax, N, r0=0.0):
    r = np.linspace(r0, rmax, N + 1)
    h = r[1] - r[0]
    g = np.zeros_like(r)
    rr = r[1:] if r0 == 0 else r
    g[(1 if r0 == 0 else 0):] = l * (l + 1) / rr**2 + U(rr) - k * k
    f = 1 - h * h * g / 12
    u = np.zeros_like(r)
    u[1] = h**(l + 1)
    for n in range(1, N):
        u[n + 1] = ((12 - 10 * f[n]) * u[n] - f[n - 1] * u[n - 1]) / f[n + 1]
    r1, r2, u1, u2 = r[-11], r[-1], u[-11], u[-1]
    gam = u2 / u1
    return np.arctan((gam * r1 * spherical_jn(l, k * r1) - r2 * spherical_jn(l, k * r2)) / (gam * r1 * spherical_yn(l, k * r1) - r2 * spherical_yn(l, k * r2)))


def same_mod_pi(d1, d2):
    return abs(np.angle(np.exp(2j * (d1 - d2)))) / 2


# hard sphere a = 1: start at r0 = a with u(a) = 0 and no potential outside
a_hs = 1.0
hs_dev = 0.0
for l in range(4):
    for k in (0.3, 1.0, 3.0):
        dn = numerov_delta(lambda r: 0 * r, k, l, a_hs + 6.0, 3000, r0=a_hs)
        de = np.arctan(spherical_jn(l, k * a_hs) / spherical_yn(l, k * a_hs))
        hs_dev = max(hs_dev, same_mod_pi(dn, de))
print(f"hard sphere: Numerov vs tan(delta) = j_l(ka)/n_l(ka), l = 0..3, k = 0.3, 1, 3: max deviation {hs_dev:.1e}")


# square well V0 = 2, a = 1 (discontinuous: r = a on the grid, mean value there)
V0_sw, a_sw = 2.0, 1.0


def U_sw(r):
    return np.where(np.isclose(r, a_sw, rtol=0, atol=1e-12), -V0_sw, np.where(r < a_sw, -2 * V0_sw, 0.0))   # mean value at the jump


def delta_sw_exact(k, l):
    K = np.sqrt(k**2 + 2 * V0_sw)
    jn_, jnp = spherical_jn(l, k * a_sw), spherical_jn(l, k * a_sw, derivative=True)
    yn_, ynp = spherical_yn(l, k * a_sw), spherical_yn(l, k * a_sw, derivative=True)
    jK, jKp = spherical_jn(l, K * a_sw), spherical_jn(l, K * a_sw, derivative=True)
    return np.arctan((k * jnp * jK - K * jn_ * jKp) / (k * ynp * jK - K * yn_ * jKp))


sw_err = {}
for N in (1000, 2000, 4000, 8000):
    sw_err[N] = max(same_mod_pi(numerov_delta(U_sw, k, l, 8.0, N), delta_sw_exact(k, l)) for l in range(3) for k in (0.5, 1.5))
sw_order = -np.polyfit(np.log(list(sw_err)), np.log(list(sw_err.values())), 1)[0]
print("square well: Numerov error vs N:", {N: f"{e:.1e}" for N, e in sw_err.items()}, f" order {sw_order:.2f} (discontinuity)")
a_s_sw = a_sw * (1 - np.tan(np.sqrt(2 * V0_sw) * a_sw) / (np.sqrt(2 * V0_sw) * a_sw))
k_small = 1e-3
a_s_num = -np.tan(numerov_delta(U_sw, k_small, 0, 8.0, 8000)) / k_small
print(f"square-well scattering length: formula {a_s_sw:.6f}, from Numerov delta_0 at k = 1e-3: {a_s_num:.6f}")
assert hs_dev < 1e-8 and sw_err[8000] < 1e-5 and abs(a_s_num / a_s_sw - 1) < 1e-4
''')

md(r"""
Numerov reproduces the hard-sphere phase shifts to $10^{-10}$. For the square well its order drops from four to two because of the discontinuity at $r=a$ (with the mean value $-V_0$ used at the grid point on the jump; SC-01 found a similar loss of order for a rectangular barrier). It still reaches $2.5\times10^{-7}$ with 8000 points. For
this well, with $K_0a=2>\pi/2$, the scattering length is positive and larger than the well: $a_s\approx2.1a$. Why it is positive although the well is attractive is the subject of exercise 4.

### 5.2 Calogero's variable-phase method

**Algorithm.** Define $\delta_\ell(r)$ as the phase shift produced by the potential truncated at $r$. It obeys the first-order nonlinear ODE

$$
\frac{d\delta_\ell}{dr}=-\frac{U(r)}{k}\big[\hat\jmath_\ell(kr)\cos\delta_\ell-\hat n_\ell(kr)\sin\delta_\ell\big]^2,\qquad \delta_\ell(0)=0,
$$

with Riccati–Bessel functions $\hat\jmath_\ell=x\,j_\ell(x)$ and $\hat n_\ell=x\,n_\ell(x)$. We integrate it with `solve_ivp` (DOP853). It yields the **absolute** phase shift, not just its value modulo $\pi$, because $\delta_\ell(r)$ evolves continuously from 0. It is
an independent check of §5.1.
""")

code(r'''
V0g = 12.0
U_g = lambda r: -2 * V0g * np.exp(-r**2)


def vpm_delta(U, k, l, rmax=8.0):
    def rhs(r, d):
        x = k * r
        return [-(U(r) / k) * (x * spherical_jn(l, x) * np.cos(d[0]) - x * spherical_yn(l, x) * np.sin(d[0]))**2]
    return solve_ivp(rhs, [1e-6, rmax], [0.0], rtol=1e-11, atol=1e-13, method="DOP853").y[0, -1]


t0 = time.perf_counter()
vpm_rows, vpm_dev = [], 0.0
for l in range(3):
    for k in (0.2, 1.0, 3.0):
        dv = vpm_delta(U_g, k, l)
        dn = numerov_delta(U_g, k, l, 10.0, 3000)
        vpm_dev = max(vpm_dev, same_mod_pi(dv, dn))
        vpm_rows.append((l, k, dv, dn))
print(f"variable-phase method: {time.perf_counter() - t0:.1f} s")
for l, k, dv, dn in vpm_rows:
    print(f"  l = {l}, k = {k}: VPM delta = {dv:+.8f} ({dv / np.pi:+.4f} pi), Numerov (mod pi) = {dn:+.8f}")
print(f"max deviation modulo pi: {vpm_dev:.1e}")
assert vpm_dev < 1e-6
''')

md(r"""
At $k=0.2$ the VPM s-wave phase is close to $2\pi$, while Numerov returns the same value reduced modulo $\pi$. The absolute value carries physical information, as Levinson's theorem shows next.

### 5.3 Gaussian well: phase shifts, Levinson's theorem and a shape resonance

**Algorithm.**
1. Compute $\delta_\ell(k)$ with Numerov on a grid from $k=8$ down to $k=0.01$, denser at low $k$.
2. Make the phase continuous in $k$ (`np.unwrap` of $2\delta$) and fix the branch by $\delta_\ell(8)\approx0$.
3. Count bound states independently by FD diagonalization of the radial Hamiltonian (3D-02).
4. Compare $\delta_\ell(0)/\pi$ with $N_\ell$.
""")

code(r'''
def bound_states(l, V0=V0g, N=3000, R=15.0):
    h = R / (N + 1)
    r = h * np.arange(1, N + 1)
    d = 1 / h**2 + l * (l + 1) / (2 * r**2) - V0 * np.exp(-r**2)
    return sla.eigh_tridiagonal(d, -0.5 / h**2 * np.ones(N - 1), select="v", select_range=(-1e3, 0.0), eigvals_only=True)


t0 = time.perf_counter()
k_grid = np.concatenate([np.linspace(8.0, 2.0, 90, endpoint=False), np.linspace(2.0, 0.01, 260)])
lmax_g = 5
delta_g = np.zeros((lmax_g + 1, len(k_grid)))
for l in range(lmax_g + 1):
    d = np.array([numerov_delta(U_g, k, l, 10.0, 2000) for k in k_grid])
    du = np.unwrap(2 * d) / 2
    delta_g[l] = du - np.round(du[0] / np.pi) * np.pi
print(f"phase shifts for l = 0..{lmax_g} at {len(k_grid)} momenta: {time.perf_counter() - t0:.1f} s")
lev_ok = True
for l in range(4):
    Eb = bound_states(l)
    print(f"  l = {l}: bound states {np.round(Eb, 5)} (N = {len(Eb)});  delta_l(k = 0.01)/pi = {delta_g[l, -1] / np.pi:.4f}")
    lev_ok &= abs(delta_g[l, -1] / np.pi - len(Eb)) < 0.05

sig_l = 4 * np.pi / k_grid**2 * (2 * np.arange(lmax_g + 1)[:, None] + 1) * np.sin(delta_g)**2
low = k_grid < 2.0
i_res = np.argmax(sig_l[2] * low)
k_res = k_grid[i_res]
unit_lim = 4 * np.pi * 5 / k_res**2
print(f"d-wave shape resonance: sigma_2 peaks at k = {k_res:.3f} (E = {k_res**2 / 2:.3f}) with {sig_l[2, i_res]:.2f} = {sig_l[2, i_res] / unit_lim:.4f} x unitarity limit; "
      f"delta_2 there = {delta_g[2, i_res] / np.pi:.3f} pi")
assert lev_ok and sig_l[2, i_res] / unit_lim > 0.99
''')

md(r"""
**Levinson's theorem holds.** The s-wave phase starts at $2\pi$ (two s bound states), the p-wave at $\pi$ (one), and $\ell\geq2$ at 0. The d wave has no bound state, but the well is close to binding one (the threshold depth
is $V_0\approx13.45$). The almost-bound level sits above zero energy behind the centrifugal barrier: a **shape resonance**, where $\delta_2$ passes $\pi/2$ and $\sigma_2$ reaches the unitarity limit.

### 5.4 Optical theorem by angular integration, and the low-energy limit

**Algorithm.** At given $k$, build $f(\theta)$ from $\delta_0,\dots,\delta_{\ell_\text{max}}$. Integrate $|f|^2$ over the sphere with 200-point Gauss–Legendre quadrature in $\cos\theta$, and compare with $\frac{4\pi}k\mathrm{Im}f(0)$ and with the partial-wave sum.
This is a genuine numerical test: it checks $f(\theta)$ at all angles, the quadrature and the Legendre summation.
""")

code(r'''
xq, wq = np.polynomial.legendre.leggauss(200)


def amplitude(deltas, k, mu):
    ls = np.arange(len(deltas))
    return np.sum(((2 * ls + 1) * np.exp(1j * deltas) * np.sin(deltas))[:, None] * np.array([eval_legendre(l, mu) for l in ls]), axis=0) / k


opt_dev = 0.0
for k_opt in (0.5, k_res, 2.5, 5.0):
    i = np.argmin(np.abs(k_grid - k_opt))
    kk = k_grid[i]
    dl = delta_g[:, i]
    lt = int(np.max(np.nonzero(np.abs(np.sin(dl)) > 1e-10)[0])) if np.any(np.abs(np.sin(dl)) > 1e-10) else 0
    f_q = amplitude(dl, kk, xq)
    sig_int = 2 * np.pi * np.sum(wq * np.abs(f_q)**2)
    sig_opt = 4 * np.pi / kk * amplitude(dl, kk, np.array([1.0]))[0].imag
    sig_pw = 4 * np.pi / kk**2 * np.sum((2 * np.arange(len(dl)) + 1) * np.sin(dl)**2)
    opt_dev = max(opt_dev, abs(sig_int / sig_opt - 1), abs(sig_pw / sig_opt - 1))
    print(f"k = {kk:.3f}: sigma (angular integral) = {sig_int:.8f}, optical theorem = {sig_opt:.8f}, partial-wave sum = {sig_pw:.8f};  "
          f"|delta_{lmax_g}| = {abs(dl[-1]):.1e}")
print(f"max relative deviation: {opt_dev:.1e}")

# low energy: sigma -> 4 pi a_s^2 for the Gaussian well and the hard sphere
a_s_g = -np.tan(numerov_delta(U_g, 1e-3, 0, 12.0, 6000)) / 1e-3
sig_low_g = 4 * np.pi / k_grid[-1]**2 * np.sum((2 * np.arange(lmax_g + 1) + 1) * np.sin(delta_g[:, -1])**2)
print(f"Gaussian well: scattering length a_s = {a_s_g:.5f};  sigma(k = 0.01) = {sig_low_g:.4f} vs 4 pi a_s^2 = {4 * np.pi * a_s_g**2:.4f}")
assert opt_dev < 1e-8 and abs(sig_low_g / (4 * np.pi * a_s_g**2) - 1) < 0.02
''')

md(r"""
### 5.5 Hard-sphere cross section from $ka\ll1$ to $ka\gg1$

**Algorithm.** Use the closed-form $\tan\delta_\ell=j_\ell(ka)/n_\ell(ka)$ with $\ell_\text{max}=ka+30$. Beyond $\ell\approx ka$ the phase shifts are exponentially small: a classical particle with impact parameter $b=\ell/k>a$ misses the sphere.
Track $\sigma/\pi a^2$ from 4 down to the high-energy limit 2.
""")

code(r'''
def sigma_hs(ka):
    lmax = int(ka + 30)
    ls = np.arange(lmax + 1)
    d = np.arctan(spherical_jn(ls, ka) / spherical_yn(ls, ka))
    return 4 * np.pi / ka**2 * np.sum((2 * ls + 1) * np.sin(d)**2)


ka_list = np.concatenate([np.logspace(-2, 0, 30), np.linspace(1.1, 80, 120)])
sig_hs = np.array([sigma_hs(ka) for ka in ka_list]) / np.pi
print(f"hard sphere sigma / (pi a^2): ka = 0.01 -> {sig_hs[0]:.6f};  ka = 10 -> {sigma_hs(10) / np.pi:.4f};  ka = 40 -> {sigma_hs(40) / np.pi:.4f};  ka = 80 -> {sigma_hs(80) / np.pi:.4f}")
hs_corr = [(sigma_hs(ka) / np.pi - 2) * ka**(2 / 3) for ka in (20, 40, 80)]
print(f"approach to 2: (sigma/pi a^2 - 2) * (ka)^(2/3) at ka = 20, 40, 80: {np.round(hs_corr, 3)}  (roughly constant: correction ~ (ka)^(-2/3))")
hs_ok = abs(sig_hs[0] - 4) < 1e-3 and abs(sigma_hs(80) / np.pi - 2) < 0.15 and np.std(hs_corr) < 0.05
assert hs_ok
''')

md(r"""
The approach to $2\pi a^2$ is slow. The correction decreases as $(ka)^{-2/3}$, consistent with the asymptotic form $\sigma\approx2\pi a^2[1+c\,(ka)^{-2/3}]$ with $c\approx1$. It comes from edge (Fock) diffraction at the sphere's rim, a hallmark of short-wavelength scattering from smooth convex
obstacles (Nussenzveig, 1992).

## 6. Comparison of numerical methods

| Method | Gives | Accuracy here | Strengths / limits |
|---|---|---|---|
| closed forms (hard sphere, square well) | $\delta_\ell$ exactly | — | benchmarks only |
| Numerov + Bessel matching | $\delta_\ell$ mod $\pi$ | $10^{-10}$ smooth; $10^{-7}$ (2nd order) discontinuous | fast ($\sim$ms); unwrap in $k$ for absolute phase |
| variable-phase method | absolute $\delta_\ell$ | $10^{-7}$ | conceptually transparent; slower ODE |
| FD bound states | $N_\ell$, $E_b$ | — | independent check of Levinson |
| angular quadrature | $\sigma$ from $|f|^2$ | $10^{-12}$ | tests $f(\theta)$ at all angles |
""")

code(r'''
print(f"hard sphere {hs_dev:.1e} | square well (N=8000) {sw_err[8000]:.1e} | VPM vs Numerov {vpm_dev:.1e} | optical theorem {opt_dev:.1e}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
ax.semilogx(ka_list, sig_hs, "C0", lw=2)
ax.axhline(4, color="gray", ls=":"); ax.axhline(2, color="gray", ls="--"); ax.axhline(1, color="gray", lw=0.8)
ax.text(0.012, 4.05, r"$4\pi a^2$ (s-wave)"); ax.text(1.5, 1.8, r"$2\pi a^2$ (geometric + shadow)"); ax.text(0.012, 1.05, r"$\pi a^2$ (geometric)")
ax.set_xlabel("ka"); ax.set_ylabel(r"$\sigma/\pi a^2$"); ax.set_ylim(0, 4.5); ax.set_title("Hard sphere: total cross section")

ax = axs[0, 1]
for l in range(4):
    ax.plot(k_grid, delta_g[l] / np.pi, label=fr"$\ell={l}$ ($N_\ell={len(bound_states(l))}$)")
ax.set_xlabel("k"); ax.set_ylabel(r"$\delta_\ell/\pi$"); ax.set_xlim(0, 8); ax.legend(fontsize=8)
ax.set_title(r"Gaussian well: Levinson's theorem $\delta_\ell(0)=N_\ell\pi$")

ax = axs[1, 0]
Eg_ = k_grid**2 / 2
for l in range(4):
    ax.semilogy(Eg_, sig_l[l], label=fr"$\sigma_{l}$")
ax.semilogy(Eg_, 4 * np.pi * 5 / k_grid**2, "k:", lw=1, label=r"unitarity limit $\ell=2$")
ax.semilogy(Eg_, sig_l.sum(axis=0), "k", lw=1.5, label=r"$\sigma$ total")
ax.set_xlim(0, 4); ax.set_ylim(1e-2, 1e4); ax.set_xlabel("E"); ax.set_ylabel("cross section")
ax.legend(fontsize=8, ncol=2); ax.set_title("Partial cross sections: d-wave shape resonance")

ax = axs[1, 1]
th = np.linspace(0, np.pi, 400)
for k_show, c in [(0.3, "C0"), (k_res, "C3"), (3.0, "C2")]:
    i = np.argmin(np.abs(k_grid - k_show))
    ax.semilogy(np.degrees(th), np.abs(amplitude(delta_g[:, i], k_grid[i], np.cos(th)))**2, color=c, label=f"k = {k_grid[i]:.2f}" + (" (resonance)" if k_show == k_res else ""))
ax.set_xlabel(r"$\theta$ (degrees)"); ax.set_ylabel(r"$d\sigma/d\Omega$"); ax.legend(fontsize=8)
ax.set_title(r"Angular distributions (resonance: $|P_2(\cos\theta)|^2$ pattern)")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(V0=12.0, k=1.0):
    U = lambda r: -2 * V0 * np.exp(-r**2)
    ds = [numerov_delta(U, k, l, 10.0, 2000) for l in range(6)]
    sig = 4 * np.pi / k**2 * sum((2 * l + 1) * np.sin(d)**2 for l, d in enumerate(ds))
    print(f"V0 = {V0}, k = {k}: delta_l mod pi = {np.round(ds, 4)}, sigma = {sig:.4f}, bound states per l = {[len(bound_states(l, V0)) for l in range(4)]}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, V0=widgets.FloatSlider(value=12.0, min=0.5, max=25.0, step=0.5), k=widgets.FloatSlider(value=1.0, min=0.05, max=5.0, step=0.05))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: partial waves of a spherical well

Scattering from $V=-V_0$ (or $+V_0$) for $r<R$, in units $\hbar^2/2\mu=1$. Phase shifts come from matching spherical Bessel functions. Parameters: strength (negative: repulsive), radius, wave number and the number of partial waves.

**Experiments:** (1) Lower $k$ until the angular distribution is flat. Which condition on $kR$ applies? (2) Vary the strength at $k=0.2$ and find the values with a huge cross section. What happens to the bound states there? (3) Use too few partial waves at large $kR$: is the optical theorem still satisfied? (4) Find a strength where the low-energy cross section almost vanishes (Ramsauer–Townsend effect).
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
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

try:
    import ipywidgets as widgets
    widgets.interact(lab_partial_waves, strength=widgets.FloatSlider(value=4.0, min=-30.0, max=30.0, step=0.1, continuous_update=False),
                     radius=widgets.FloatSlider(value=1.0, min=0.3, max=3.0, step=0.1, continuous_update=False),
                     k=widgets.FloatSlider(value=1.0, min=0.1, max=8.0, step=0.1, continuous_update=False),
                     l_max=widgets.IntSlider(value=6, min=0, max=25, step=1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_partial_waves()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Low energy: one number.** As $k\to0$ only the s wave survives, and the whole interaction is summarized by the scattering length $a_s$. The cross section $4\pi a_s^2$ can far exceed the geometric size, and $a_s$ can be
positive for an attractive well that holds bound states. This is why ultracold gases are described by $a_s$ alone, and why tuning it with Feshbach resonances controls their interactions.

**Bound states leave fingerprints in the continuum.** Levinson's theorem shows that the scattering phase at zero energy counts the bound states. Scattering data alone thus constrain the bound spectrum; inverse
scattering theory builds on this. A state that is *almost* bound shows up as a resonance just above threshold.

**High energy: waves and shadows.** A hard sphere removes $\pi a^2$ of the beam *and* creates a forward diffraction peak carrying another $\pi a^2$. This is Babinet's principle in quantum form. The total $2\pi a^2$ is twice the classical answer
at any wavelength short enough to resolve the sphere: the shadow is part of the scattering.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: slow neutrons on protons, and the hidden spin dependence

**Problem.** Water slows down neutrons in a reactor because neutrons scatter strongly from protons. The measured cross section for slow neutrons on free protons is about 20.4 barn. The deuteron, the only bound np state, has spin 1. If the force in this spin state were the whole story, how large would the cross section be? What does the difference tell us?

**Method.** Each spin state is modelled by a square well, whose depth and radius are fitted to the measured scattering length $a$ and effective range $r_0$: $a_t=5.42$ fm, $r_t=1.76$ fm (triplet), $a_s=-23.7$ fm, $r_s=2.75$ fm (singlet). For a well with $K_0R=\sqrt{2\mu V_0}R/\hbar$,
$$a=R\left(1-\frac{\tan K_0R}{K_0R}\right),\qquad r_0=R-\frac{1}{K_0^2a}-\frac{R^3}{3a^2}.$$
With *unpolarized* particles, $\sigma=\tfrac34\sigma_t+\tfrac14\sigma_s$. Only the s wave matters below 10 MeV, as we check. The deuteron energy is a prediction, not an input.
""")

code(r'''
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
''')

md(r"""
**Conclusion.** The triplet force that binds the deuteron gives only 3.7 b for slow neutrons. The measured 20.4 b requires a second, much larger contribution (about 70 b in the singlet state, with weight ¼). This is how Wigner explained the data in 1935: nuclear forces depend on spin. The singlet well has 92 % of the depth needed for a bound state, so the np system with spin 0 is *almost* bound, and this near miss makes the scattering length
large and negative. The triplet well predicts the deuteron energy to better than 1 % from scattering data alone. The cross section falls to about 4.3 b at 1 MeV and 0.9 b at 10 MeV, so fast neutrons travel much farther in water than slow ones. In real water at thermal energies the proton is bound in a molecule, which raises the cross section further.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why do only low partial waves contribute at low energy? Estimate $\ell_\text{max}$ from the impact-parameter argument $\ell\approx ka$.
2. Why is the low-energy hard-sphere cross section $4\pi a^2$ and not $\pi a^2$?
3. What does a phase shift of exactly $\pi$ (modulo $\pi$: zero) mean for the cross section? (Ramsauer–Townsend.)

### B. Guided mathematical exercises
4. Derive the square-well scattering length $a_s=a(1-\tan K_0a/K_0a)$. Show that $a_s\to\pm\infty$ when a new bound state appears ($K_0a=\pi/2,3\pi/2,\dots$), and explain why $a_s>0$ for $\pi/2<K_0a<\pi$.
5. Derive the variable-phase equation from the radial Schrödinger equation.
6. Show that $\tan\delta_\ell\propto k^{2\ell+1}$ at low energy for a short-range potential.

### C. Programming exercises
7. Implement the Born approximation $\delta_\ell^B=-k\int_0^\infty U(r)j_\ell(kr)^2r^2dr$ and compare it with the exact phase shifts of the Gaussian well at several depths.
8. Compute the effective-range expansion $k\cot\delta_0=-1/a_s+\frac12r_ek^2$ for the Gaussian well, and extract $r_e$.

### D. Numerical investigation
9. Vary $V_0$ of the Gaussian well from 10 to 16. Track the d-wave resonance energy and width as it moves to threshold and becomes bound at $V_0\approx13.45$.
10. Check Levinson's theorem for the square well at the depth where $K_0a=\pi/2$ exactly (a zero-energy s-wave resonance). What is $\delta_0(0)$?

### E. Independent problem
11. **Neutron–proton scattering.** Model the singlet and triplet np interactions as square wells reproducing $a_s=-23.7$ fm and $a_t=5.4$ fm with range 2 fm. Compute the cross section for 1 eV–10 MeV neutrons on protons, and compare with $\sigma\approx20$ b at low energy.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.3 for $V_0=20$ (two s, two p, one d bound state). Verify Levinson's theorem for each $\ell$.

### Level 2 — Independent investigation: resonance poles
Continue the Numerov solution to complex $k$, and locate the S-matrix pole $S_\ell(k)=e^{2i\delta_\ell}$ of the d-wave resonance. Compare $E_r$ and $\Gamma$ from the pole with a Breit–Wigner fit of $\sigma_2(E)$ and with the
Wigner time delay $2\,d\delta_2/dE$ (SC-02).

### Level 3 — Research question: the Ramsauer–Townsend effect
*Hypothesis:* "For an attractive well whose s-wave phase shift passes through $\pi$ at low energy while higher partial waves are still negligible, the total cross section has a deep minimum, reproducing the anomalous transparency
of noble gases to slow electrons (Ramsauer, 1921; Townsend and Bailey, 1922)."

Find square-well and Gaussian-well parameters with such a minimum, quantify how deep it is (it is limited by the p-wave contribution), and model electron–argon scattering at $\approx1$ eV with a well of atomic size. Compare with the measured minimum near 0.3 eV qualitatively.
""")

md(r"""
## 11. References

### Foundational
1. H. Faxén and J. Holtsmark, "Beitrag zur Theorie des Durchganges langsamer Elektronen durch Gase", *Z. Phys.* **45**, 307 (1927).
2. N. Levinson, "On the uniqueness of the potential in a Schrödinger equation for a given asymptotic phase", *Kgl. Danske Videnskab. Selskab, Mat.-fys. Medd.* **25**, no. 9 (1949).
3. F. Calogero, *Variable Phase Approach to Potential Scattering*, Academic Press (1967).
4. J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 3rd ed., Cambridge University Press (2020), ch. 6.
5. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), ch. 10.

### Further reading (optional)
6. J. R. Taylor, *Scattering Theory*, Dover (2006).
7. H. M. Nussenzveig, *Diffraction Effects in Semiclassical Scattering*, Cambridge University Press (1992).
8. C. Ramsauer, "Über den Wirkungsquerschnitt der Gasmoleküle gegenüber langsamen Elektronen", *Ann. Phys.* **369**, 513 (1921).
""")

self_test_cell(B, r'''
checks["real problem: np scattering 20.4 b needs the singlet state; deuteron energy within 3%"] = abs(sig_low - 20.4) < 0.2 and sig_trip < 4 and abs(E_deut / 2.225 - 1) < 0.03 and sigma_np(5.0, 1) / sigma_np(5.0) < 0.05  # added: real-world
checks["SymPy: hard-sphere delta_0, 4 pi a^2, optical identity, square-well a_s"] = sym_ok
checks["Numerov reproduces hard-sphere tan delta = j/n"] = hs_dev < 1e-8
checks["Numerov reproduces square-well phase shifts and a_s"] = sw_err[8000] < 1e-5 and abs(a_s_num / a_s_sw - 1) < 1e-4
checks["variable-phase method equals Numerov (mod pi)"] = vpm_dev < 1e-6
checks["Levinson's theorem delta_l(0) = N_l pi"] = lev_ok
checks["d-wave shape resonance reaches unitarity limit"] = sig_l[2, i_res] / unit_lim > 0.99
checks["optical theorem (angular integration)"] = opt_dev < 1e-8
checks["low-energy limit sigma -> 4 pi a_s^2"] = abs(sig_low_g / (4 * np.pi * a_s_g**2) - 1) < 0.02
checks["hard sphere: 4 pi a^2 at low, -> 2 pi a^2 at high energy"] = hs_ok
''')

OUTPUT = B.save("notebooks/06_quantum_scattering/SC-03_central_potential_scattering.ipynb")
