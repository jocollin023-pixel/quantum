"""Builder for ADV-01: Anderson Localization."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("ADV-01", "Anderson Localization in a Disordered Chain", module=7, week=13)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Tight-binding electron on a 1D chain with random on-site energies (Anderson model)"),
    ("Analytical methods", "Clean band structure and open-chain eigenstates, inverse participation ratio, weak-disorder (Thouless) localization length, Kappus–Wegner band-centre anomaly"),
    ("Numerical methods", "Tridiagonal and sparse shift-invert diagonalization, ensemble averaging with fixed seeds, vectorized transfer-matrix Lyapunov exponents"),
    ("Prerequisites", "QM-08 (periodic potentials, tight binding), SC-02 (transfer matrices)"),
    ("Packages", "`numpy`, `scipy` (`linalg.eigh_tridiagonal`, `sparse.linalg.eigsh`, `special`), `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 300 MB RAM, about 30 s"),
], ["Sparse eigensolvers", "Monte Carlo ensemble averages", "Transfer matrices", "Scaling analysis"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Set up** the Anderson model as a sparse tridiagonal Hamiltonian, and diagonalize it efficiently: all eigenpairs in an energy window, or a few eigenpairs by shift-invert Lanczos.
2. **Quantify** localization by the inverse participation ratio (IPR). Distinguish extended states (IPR $\sim1/N$) from localized states (IPR independent of $N$) by finite-size scaling of ensemble averages.
3. **Compute** the localization length as the inverse Lyapunov exponent of the transfer-matrix product, and compare it with the weak-disorder result $\xi^{-1}=W^2/[24(4t^2-E^2)]$.
4. **Detect** a subtle non-perturbative effect, the Kappus–Wegner anomaly at the band centre, with controlled statistical errors.
""")

md(r"""
## 2. Physical background

In a perfect crystal electrons move ballistically in Bloch waves. Anderson (1958) showed that sufficiently strong disorder stops diffusion altogether: eigenstates become **exponentially localized**, and the system
is an insulator even though the band is partially filled. In one and two dimensions, any disorder localizes all states, according to the scaling theory of Abrahams, Anderson, Licciardello and Ramakrishnan (1979). The localization length grows as the
disorder weakens, but stays finite.

Anderson localization is a wave interference effect. It has been observed with electrons, light in disordered media, microwaves, ultrasound and, most directly, with ultracold atoms in 1D speckle potentials (Billy et al., 2008).
It also underlies the quantized Hall plateaus and many-body localization.

**Questions investigated**

1. How does the localization length depend on disorder strength and energy?
2. How can finite-size scaling distinguish localized from extended states?
3. How accurate is weak-disorder perturbation theory, and where does it fail?
""")

md(r"""
## 3. Mathematical formulation

$$
H=-t\sum_{n=1}^{N-1}\big(|n\rangle\langle n+1|+|n+1\rangle\langle n|\big)+\sum_{n=1}^N\varepsilon_n|n\rangle\langle n|,\qquad \varepsilon_n\ \text{i.i.d. uniform in}\ [-W/2,W/2].
$$

| Quantity | Definition |
|---|---|
| IPR | $P^{-1}=\sum_n|\psi_n|^4$ (equals $1/N$ for a uniform state, 1 for a single site) |
| Lyapunov exponent | $\gamma(E)=\lim_{N\to\infty}\frac1N\ln\|\mathsf T_N\cdots\mathsf T_1\|$, with $\mathsf T_n=\begin{pmatrix}(E-\varepsilon_n)/t&-1\\1&0\end{pmatrix}$ |
| localization length | $\xi=1/\gamma$ (amplitude decays as $e^{-|n-n_0|/\xi}$) |

Units: $t=1$. All random numbers come from `numpy.random.default_rng` with fixed seeds, so the results are reproducible.
""")

code(STANDARD_IMPORTS + r'''
from scipy.special import gamma as Gamma

T_HOP = 1.0
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Clean chain

For $W=0$ and open boundaries, $\psi_j^{(n)}=\sqrt{\frac2{N+1}}\sin(k_nj)$ with $k_n=\frac{n\pi}{N+1}$ and $E_n=-2t\cos k_n$: the band $[-2t,2t]$ with density of states $\rho(E)=\frac{1}{\pi\sqrt{4t^2-E^2}}$. Using
$\sum_{j=1}^N\sin^4(k_nj)=\frac38(N+1)$ (for $2n\neq N+1$),

$$
P^{-1}_\text{clean}=\frac{3}{2(N+1)}\quad\Rightarrow\quad\text{IPR}\propto N^{-1}.
$$

### 4.2 Weak disorder: perturbative localization length

Write $\psi_{n+1}+\psi_{n-1}=(E-\varepsilon_n)\psi_n$ (with $t=1$) and use the ansatz $\psi_n=R_n\cos(kn+\phi_n)$ with $E=2\cos k$. To second order in $\varepsilon$, averaging over the phase gives (Thouless, 1979)

$$
\gamma(E)=\frac{\langle\varepsilon^2\rangle}{2(4-E^2)}=\frac{W^2}{24(4-E^2)}\qquad(\langle\varepsilon^2\rangle=W^2/12).
$$

### 4.3 The band-centre anomaly

The phase average in §4.2 assumes $\phi_n$ is uniformly distributed. At $E=0$ ($k=\pi/2$) the map $\phi\to\phi+2k$ has period 2 and the phase distribution is non-uniform even at weak disorder. A careful calculation (Kappus and
Wegner, 1981; Derrida and Gardner, 1984) gives

$$
\gamma(0)=\frac{W^2}{96}\cdot8\left(\frac{\Gamma(3/4)}{\Gamma(1/4)}\right)^2=\frac{W^2}{96}\times0.9139\ldots\approx\frac{W^2}{105.05}.
$$

The 9 % deviation is a clean test of numerical precision.
""")

code(r'''
j, N_s = smp.symbols("j N", positive=True, integer=True)
# sum of sin^4 for a specific (N, n) checked symbolically, and the general closed form numerically
checks_sin4 = []
for N_ in (10, 11, 40):
    for n_ in range(1, N_ + 1):
        if 2 * n_ == N_ + 1:
            continue
        s = smp.nsimplify(sum(smp.sin(smp.pi * n_ * jj / (N_ + 1))**4 for jj in range(1, N_ + 1)).evalf(30), rational=False)
        checks_sin4.append(abs(float(s) - 3 * (N_ + 1) / 8))
print(f"sum_j sin^4(k_n j) = 3(N+1)/8 for N = 10, 11, 40 (all n with 2n != N+1): max deviation {max(checks_sin4):.1e}")
kw_ratio = 8 * (Gamma(0.75) / Gamma(0.25))**2
print(f"Kappus-Wegner factor 8 (Gamma(3/4)/Gamma(1/4))^2 = {kw_ratio:.6f};  96 / factor = {96 / kw_ratio:.3f}")
W_, E_ = smp.symbols("W E", positive=True)
eps = smp.symbols("epsilon", real=True)
var_eps = smp.integrate(eps**2 / W_, (eps, -W_ / 2, W_ / 2))
print("variance of uniform disorder:", var_eps, " -> gamma(E) =", smp.simplify(var_eps / (2 * (4 - E_**2))))
sym_ok = max(checks_sin4) < 1e-20 and var_eps == W_**2 / 12
assert sym_ok
''')

md(r"""
## 5. Numerical methods

### 5.1 Diagonalization: tridiagonal and sparse

**Algorithm.** $H$ is tridiagonal.
* `scipy.linalg.eigh_tridiagonal` (LAPACK bisection with inverse iteration) returns all eigenpairs in a chosen energy window at cost $O(N\times\#\text{states})$, with no dense $N\times N$ matrix.
* For very long chains, `scipy.sparse.linalg.eigsh` in shift-invert mode ($\sigma=E_0$) finds the eigenpairs closest to $E_0$ via a sparse LU factorization.

We check the clean limit against §4.1, and the two solvers against each other on a disordered chain of $2\times10^4$ sites.
""")

code(r'''
def chain_eigs(eps, window=None, vectors=True):
    N = len(eps)
    off = -T_HOP * np.ones(N - 1)
    if window is None:
        return sla.eigh_tridiagonal(eps, off, eigvals_only=not vectors)
    return sla.eigh_tridiagonal(eps, off, select="v", select_range=window, eigvals_only=not vectors)


N0 = 400
E0, V0 = chain_eigs(np.zeros(N0))
E_exact = -2 * T_HOP * np.cos(np.arange(1, N0 + 1) * np.pi / (N0 + 1))
ipr0 = np.sum(V0**4, axis=0)
clean_dev = np.max(np.abs(E0 - E_exact))
ipr_dev = np.max(np.abs(ipr0 - 1.5 / (N0 + 1)))
print(f"clean chain N = {N0}: max |E - (-2 cos k_n)| = {clean_dev:.1e};  max |IPR - 3/(2(N+1))| = {ipr_dev:.1e}")

rng = np.random.default_rng(2024)
Nbig, Wbig = 20000, 2.0
eps_big = Wbig * (rng.random(Nbig) - 0.5)
t0 = time.perf_counter()
Hs = sp.diags([-T_HOP * np.ones(Nbig - 1), eps_big, -T_HOP * np.ones(Nbig - 1)], [-1, 0, 1], format="csc")
ev_s, vec_s = spla.eigsh(Hs, k=12, sigma=0.0, which="LM")
t_sparse = time.perf_counter() - t0
t0 = time.perf_counter()
ev_t = chain_eigs(eps_big, window=(ev_s.min() - 1e-9, ev_s.max() + 1e-9), vectors=False)
t_tri = time.perf_counter() - t0
solver_dev = np.max(np.abs(np.sort(ev_s) - ev_t))
print(f"N = {Nbig}, W = {Wbig}: 12 eigenvalues closest to 0 from eigsh (shift-invert, {t_sparse:.2f} s) and eigh_tridiagonal window ({t_tri:.2f} s): "
      f"{len(ev_t)} values, max difference {solver_dev:.1e}")
assert clean_dev < 1e-12 and ipr_dev < 1e-12 and len(ev_t) == 12 and solver_dev < 1e-10
''')

md(r"""
### 5.2 Finite-size scaling of the IPR

**Algorithm.**
1. For $W\in\{0.5,2,5\}$ and $N=100,\dots,3200$, draw $M(N)=\max(8,12800/N)$ disorder realizations (seed fixed per $(W,N)$).
2. Collect all eigenstates with $|E|<0.3$ (band centre) and average their IPR.
3. Fit the local slope $d\ln\langle P^{-1}\rangle/d\ln N$: $-1$ means extended on the scale $N$, $0$ means localized.

The statistical error is the standard error of the mean over states. States of one realization are correlated, so it slightly underestimates the true error. This is acceptable for the trends studied here.
""")

code(r'''
t0 = time.perf_counter()
N_list = [100, 200, 400, 800, 1600, 3200]
W_list = [0.5, 2.0, 5.0]
ipr_mean, ipr_err = {}, {}
for W in W_list:
    for N in N_list:
        rng_wn = np.random.default_rng(1000 * int(10 * W) + N)
        vals = []
        for _ in range(max(8, 12800 // N)):
            eps = W * (rng_wn.random(N) - 0.5)
            _, Vw = chain_eigs(eps, window=(-0.3, 0.3))
            vals.append(np.sum(Vw**4, axis=0))
        vals = np.concatenate(vals)
        ipr_mean[(W, N)], ipr_err[(W, N)] = vals.mean(), vals.std() / np.sqrt(len(vals))
print(f"IPR ensemble ({len(W_list) * len(N_list)} (W, N) pairs): {time.perf_counter() - t0:.1f} s")
print(f"{'N':>6} {'clean 3/2(N+1)':>15} " + " ".join(f"{'W=' + str(W):>16}" for W in W_list))
for N in N_list:
    print(f"{N:>6} {1.5 / (N + 1):>15.2e} " + " ".join(f"{ipr_mean[(W, N)]:>9.2e}+-{ipr_err[(W, N)]:.0e}" for W in W_list))
slopes = {W: np.diff(np.log([ipr_mean[(W, N)] for N in N_list])) / np.diff(np.log(N_list)) for W in W_list}
for W in W_list:
    print(f"  W = {W}: local slopes d ln IPR / d ln N = {np.round(slopes[W], 2)}")
ipr_ok = slopes[0.5][0] < -0.6 and abs(slopes[5.0][-1]) < 0.05 and abs(slopes[2.0][-1]) < 0.1 and slopes[0.5][-1] > slopes[0.5][0]
assert ipr_ok
''')

md(r"""
At $W=5$ the IPR is independent of $N$ from the start: states are localized on a few sites. At $W=2$ the IPR saturates once $N$ exceeds a few localization lengths ($\xi\approx26$). At $W=0.5$ the
chain is shorter than $\xi\approx420$ for small $N$, so states look nearly extended (slope $-0.84$ at the smallest sizes). The slope bends toward 0 as $N$ grows past $\xi$, and reaches $-0.18$ at $N=3200$. **Localization is a statement about $N\to\infty$.** A finite sample shorter than
$\xi$ cannot tell the difference.

### 5.3 Localization length from transfer matrices

**Algorithm.**
1. Iterate $\psi_{n+1}=(E-\varepsilon_n)\psi_n-\psi_{n-1}$ for many independent chains at once, vectorized over energies and chains.
2. Renormalize the pair $(\psi_n,\psi_{n-1})$ every 8 steps, accumulating the logarithms of the norms.
3. Then $\gamma=\frac1L\sum\ln(\text{norms})$ per chain. The mean over chains estimates $\gamma(E)$, and the standard error of the mean gives the statistical uncertainty.

The method is $O(L)$ per energy with $O(1)$ memory, and reaches chain lengths of $10^5$–$10^7$ that diagonalization cannot.
""")

code(r'''
def lyapunov(E, W, L, n_chain, seed):
    rng_l = np.random.default_rng(seed)
    Ea = np.asarray(E, float)[:, None] * np.ones((1, n_chain))
    p_prev, p_cur, logs = np.zeros_like(Ea), np.ones_like(Ea), np.zeros_like(Ea)
    for n in range(L):
        eps = W * (rng_l.random(Ea.shape) - 0.5)
        p_prev, p_cur = p_cur, (Ea - eps) * p_cur - p_prev
        if n % 8 == 7:
            nrm = np.sqrt(p_prev**2 + p_cur**2)
            logs += np.log(nrm); p_prev /= nrm; p_cur /= nrm
    logs += np.log(np.sqrt(p_prev**2 + p_cur**2))
    g = logs / L
    return g.mean(axis=1), g.std(axis=1) / np.sqrt(n_chain)


gamma_pert = lambda E, W: W**2 / (24 * (4 - E**2))
t0 = time.perf_counter()
E_scan = np.linspace(-1.9, 1.9, 39)
scan = {W: lyapunov(E_scan, W, 20000, 60, seed=int(100 * W)) for W in (1.0, 2.0)}
print(f"gamma(E) scan for W = 1, 2: {time.perf_counter() - t0:.1f} s")
t0 = time.perf_counter()
g_hi, e_hi = lyapunov([0.0, 1.0], 0.5, 100000, 300, seed=11)
print(f"high-precision runs (W = 0.5, L = 1e5, 300 chains): {time.perf_counter() - t0:.1f} s")
r0, r1 = g_hi / gamma_pert(np.array([0.0, 1.0]), 0.5)
dr0, dr1 = e_hi / gamma_pert(np.array([0.0, 1.0]), 0.5)
print(f"W = 0.5, E = 1: gamma / gamma_pert = {r1:.4f} +- {dr1:.4f}   (perturbation theory: 1)")
print(f"W = 0.5, E = 0: gamma / gamma_pert = {r0:.4f} +- {dr0:.4f}   (Kappus-Wegner: {kw_ratio:.4f})")
print(f"localization lengths at E = 0: W = 0.5 -> xi = {1 / g_hi[0]:.0f};  W = 2 -> xi = {1 / scan[2.0][0][19]:.1f}")
lyap_ok = abs(r1 - 1) < 3 * dr1 + 0.01 and abs(r0 - kw_ratio) < 3 * dr0 + 0.01 and abs(r0 - 1) > 5 * dr0
assert lyap_ok
''')

md(r"""
Away from the band centre, weak-disorder perturbation theory agrees with the numerical exponent to 0.5 %, within 1.5 standard errors. At $E=0$ the measured exponent lies 9 % below it, more than 20 standard errors away, and agrees with
the Kappus–Wegner value. Perturbation theory also fails near the band edges, $|E|\to2$, where the formula diverges while the true $\gamma$ stays finite (Lifshitz tails).

### 5.4 Consistency: eigenstates decay with the Lyapunov exponent

**Algorithm.** For $W=2$ and $N=2000$, take the eigenstates with $|E|<0.3$. Align each at its maximum, and average $\ln|\psi_{n_0+d}|$ over states and both directions. Fit the slope for $5\leq d\leq80$ and compare with $-\gamma(0)$.
""")

code(r'''
rng_s = np.random.default_rng(77)
Wd, Nd = 2.0, 2000
logs_d = []
for _ in range(6):
    eps = Wd * (rng_s.random(Nd) - 0.5)
    _, Vd = chain_eigs(eps, window=(-0.3, 0.3))
    for v in Vd.T:
        n0 = np.argmax(np.abs(v))
        if 100 < n0 < Nd - 100:
            seg = np.log(np.abs(v[n0:n0 + 100]) + 1e-300)
            seg2 = np.log(np.abs(v[n0 - 99:n0 + 1][::-1]) + 1e-300)
            logs_d.append(seg); logs_d.append(seg2)
logs_d = np.array(logs_d)
d = np.arange(100)
fitw = (d >= 5) & (d <= 80)
slope_d = np.polyfit(d[fitw], logs_d.mean(axis=0)[fitw], 1)[0]
g_ref = scan[2.0][0][19]
print(f"W = 2: decay rate of <ln|psi|> = {-slope_d:.4f} from {len(logs_d)} tails;  Lyapunov gamma(0) = {g_ref:.4f};  ratio {-slope_d / g_ref:.3f}")
decay_ok = abs(-slope_d / g_ref - 1) < 0.15
assert decay_ok
''')

md(r"""
The typical (log-averaged) decay of eigenstates matches the transfer-matrix exponent to within 8 %. Both measure the same localization length; the residual difference comes from the finite fitting window near the localization centre. Averaging $\ln|\psi|$ rather than $|\psi|$ matters: $|\psi|$ itself has a broad, log-normal distribution,
and its mean is dominated by rare states.

## 6. Comparison of numerical methods

| Method | Measures | Size reached | Cost | Notes |
|---|---|---|---|---|
| clean analytics | band, IPR $=3/2(N+1)$ | — | — | exact benchmark |
| eigh_tridiagonal (window) | eigenpairs near $E$ | $10^4$–$10^5$ | $O(N\cdot n_\text{states})$ | IPR, wave functions |
| eigsh shift-invert | few eigenpairs near $\sigma$ | $10^6$ | sparse LU | general sparse $H$ (also 2D/3D) |
| transfer-matrix Lyapunov | $\gamma(E)=1/\xi$ | $10^5$–$10^7$ per chain | $O(L)$, $O(1)$ memory | most precise for 1D/quasi-1D |
| perturbation theory | $W^2/24(4-E^2)$ | — | — | fails at $E=0$ (anomaly) and band edges |
""")

code(r'''
print(f"clean benchmark {clean_dev:.1e} | solvers agree {solver_dev:.1e} | E=1 ratio {r1:.4f} | E=0 ratio {r0:.4f} vs {kw_ratio:.4f} | eigenstate decay ratio {-slope_d / g_ref:.3f}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
rng_v = np.random.default_rng(5)
Nv = 600
for W, c in [(0.0, "gray"), (1.0, "C0"), (4.0, "C3")]:
    eps = W * (rng_v.random(Nv) - 0.5)
    Ev, Vv = chain_eigs(eps, window=(-0.15, 0.15))
    v = Vv[:, np.argmin(np.abs(Ev))]
    ax.semilogy(np.arange(Nv), v**2 + 1e-32, color=c, lw=1, label=f"W = {W}, E = {Ev[np.argmin(np.abs(Ev))]:.3f}")
ax.set_ylim(1e-30, 1); ax.set_xlabel("site n"); ax.set_ylabel(r"$|\psi_n|^2$"); ax.legend(fontsize=8)
ax.set_title("Eigenstates near the band centre")

ax = axs[0, 1]
ax.loglog(N_list, [1.5 / (N + 1) for N in N_list], "k--", label="clean 3/2(N+1)")
for W, c in zip(W_list, ["C0", "C1", "C3"]):
    ax.errorbar(N_list, [ipr_mean[(W, N)] for N in N_list], yerr=[ipr_err[(W, N)] for N in N_list], fmt="o-", color=c, ms=4, capsize=2, label=f"W = {W}")
ax.set_xlabel("N"); ax.set_ylabel(r"$\langle\mathrm{IPR}\rangle$ (|E| < 0.3)"); ax.legend(fontsize=8)
ax.set_title("Finite-size scaling of the IPR")

ax = axs[1, 0]
for W, c in [(1.0, "C0"), (2.0, "C1")]:
    g, e = scan[W]
    ax.errorbar(E_scan, g, yerr=e, fmt="o", color=c, ms=3, capsize=1.5, label=f"transfer matrix, W = {W}")
    Ef = np.linspace(-1.9, 1.9, 300)
    ax.plot(Ef, gamma_pert(Ef, W), color=c, lw=1, label=r"$W^2/24(4-E^2)$")
ax.errorbar([0.0], [g_hi[0] / 0.25], yerr=[e_hi[0] / 0.25], fmt="k*", ms=9, label=r"W = 0.5 (rescaled $\times4$)")
ax.set_ylim(0, 0.2); ax.set_xlabel("E"); ax.set_ylabel(r"Lyapunov exponent $\gamma=1/\xi$"); ax.legend(fontsize=7)
ax.set_title("Inverse localization length vs energy (dip at E = 0)")

ax = axs[1, 1]
rng_h = np.random.default_rng(9)
bins = np.linspace(-4.7, 4.7, 120)
for W, c in [(0.0, "gray"), (2.0, "C1"), (5.0, "C3")]:
    evs = np.concatenate([chain_eigs(W * (rng_h.random(2000) - 0.5), vectors=False) for _ in range(10)])
    ax.hist(evs, bins=bins, density=True, histtype="step", color=c, lw=1.5, label=f"W = {W}")
Ef = np.linspace(-1.995, 1.995, 400)
ax.plot(Ef, 1 / (np.pi * np.sqrt(4 - Ef**2)), "k:", lw=1, label=r"$1/\pi\sqrt{4-E^2}$")
ax.set_ylim(0, 0.6); ax.set_xlabel("E"); ax.set_ylabel("density of states"); ax.legend(fontsize=8)
ax.set_title("Density of states: band broadening and Lifshitz tails")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(W=2.0, N=800, seed=0):
    eps = W * (np.random.default_rng(seed).random(N) - 0.5)
    Ev, Vv = chain_eigs(eps, window=(-0.3, 0.3))
    print(f"W = {W}, N = {N}: {len(Ev)} states with |E| < 0.3, mean IPR = {np.mean(np.sum(Vv**4, axis=0)):.4f}, "
          f"perturbative xi(E=0) ~ {96 / max(W, 1e-9)**2 * kw_ratio**-1:.1f}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, W=widgets.FloatSlider(value=2.0, min=0.1, max=8.0, step=0.1), N=widgets.IntSlider(value=800, min=100, max=4000, step=100),
                     seed=widgets.IntSlider(value=0, min=0, max=20))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

md(r"""
## 8. Physical interpretation

**Interference, not trapping.** At $W=1$ the random potential is weaker than the bandwidth $4t$. Every site is classically allowed, yet the eigenstates are exponentially localized on scales of $\sim100$ sites.
Localization arises because multiply scattered waves interfere destructively on average in the forward direction. It is a coherent, quantum effect, destroyed by dephasing (e.g. inelastic scattering at finite temperature).

**One dimension is special.** Every state is localized for any $W>0$, with $\xi\propto W^{-2}$ at weak disorder. A long enough disordered wire is therefore an insulator. In 3D, by contrast, a mobility edge separates localized from extended states.
The IPR scaling shows how hard it is to see this in a finite sample: when $N<\xi$, the states look extended.

**Precision reveals subtle physics.** The 9 % band-centre anomaly is invisible to the naive perturbative argument. It arises from a resonance between the disorder and the wavelength $\lambda=4$ lattice
sites. Controlled statistics (ensembles, standard errors, fixed seeds) turn a numerical experiment into a quantitative test of theory.
""")

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why does the IPR of a uniformly spread state scale as $1/N$?
2. Why must one average $\ln|\psi|$ rather than $|\psi|$ to obtain the typical decay?
3. What happens to localization if the disorder is correlated over many sites?

### B. Guided mathematical exercises
4. Derive $\gamma(E)=\langle\varepsilon^2\rangle/[2(4-E^2)]$ by second-order perturbation theory in the phase–amplitude representation.
5. Show that for a state $|\psi_n|^2\propto e^{-2|n|/\xi}$, the IPR is $\tanh^2(1/\xi)\coth(2/\xi)\approx1/(2\xi)$.
6. Show that the transfer matrices $\mathsf T_n$ have unit determinant. What does this imply for the two Lyapunov exponents?

### C. Programming exercises
7. Replace the uniform disorder by a Gaussian of the same variance. Does $\gamma(E=1)$ change at weak disorder? At strong disorder?
8. Compute the level-spacing distribution for $W=0.5$ and $W=5$ (ensemble of $N=1000$ chains). Compare with Poisson and Wigner–Dyson statistics.

### D. Numerical investigation
9. Determine $\xi(W)$ at $E=0$ for $W\in[0.5,10]$, and find where the weak-disorder law $\xi\approx105/W^2$ fails.
10. Measure the variance of $\ln|\psi_L|$ along the chain, and test single-parameter scaling: $\mathrm{var}=2\gamma L$.

### E. Independent problem
11. **Quasi-1D wires.** Build an Anderson model on a strip of width $M=2,4,8$, and compute the smallest Lyapunov exponent with QR-stabilized transfer matrices. How does $\xi$ grow with $M$?
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.2–5.3 for $W=1.5$, and estimate the crossover chain length $N^*$ where the IPR slope changes. Compare $N^*$ with $\xi$.

### Level 2 — Independent investigation: dynamics
Propagate a particle initially on one site (Crank–Nicolson or exact eigen-decomposition). Measure $\langle x^2(t)\rangle$ for several $W$, and show that it saturates at a value $\propto\xi^2$.

### Level 3 — Research question: the Aubry–André model
*Hypothesis:* "In the quasi-periodic Aubry–André model $\varepsilon_n=\lambda\cos(2\pi\beta n+\phi)$ with $\beta=(\sqrt5-1)/2$, all states are extended for $\lambda<2t$ and localized for $\lambda>2t$, with Lyapunov
exponent $\gamma=\ln(\lambda/2t)$ independent of energy (self-duality)."

Test the transition with IPR scaling and transfer matrices. Find the multifractal critical point at $\lambda=2t$. Compare with correlated random disorder, which has no such transition in 1D.
""")

md(r"""
## 11. References

### Foundational
1. P. W. Anderson, "Absence of diffusion in certain random lattices", *Phys. Rev.* **109**, 1492 (1958).
2. E. Abrahams, P. W. Anderson, D. C. Licciardello and T. V. Ramakrishnan, "Scaling theory of localization: absence of quantum diffusion in two dimensions", *Phys. Rev. Lett.* **42**, 673 (1979).
3. D. J. Thouless, "Percolation and localization", in *Ill-Condensed Matter*, ed. R. Balian, R. Maynard and G. Toulouse, North-Holland (1979).
4. M. Kappus and F. Wegner, "Anomaly in the band centre of the one-dimensional Anderson model", *Z. Phys. B* **45**, 15 (1981).
5. B. Derrida and E. Gardner, "Lyapounov exponent of the one dimensional Anderson model: weak disorder expansions", *J. Physique* **45**, 1283 (1984).
6. J. Billy et al., "Direct observation of Anderson localization of matter waves in a controlled disorder", *Nature* **453**, 891 (2008).

### Further reading (optional)
7. B. Kramer and A. MacKinnon, "Localization: theory and experiment", *Rep. Prog. Phys.* **56**, 1469 (1993).
8. F. Evers and A. D. Mirlin, "Anderson transitions", *Rev. Mod. Phys.* **80**, 1355 (2008).
""")

self_test_cell(B, r'''
checks["sin^4 sum and disorder variance (SymPy)"] = sym_ok
checks["clean band -2 cos k and IPR 3/(2(N+1))"] = clean_dev < 1e-12 and ipr_dev < 1e-12
checks["sparse shift-invert equals tridiagonal window"] = len(ev_t) == 12 and solver_dev < 1e-10
checks["IPR scaling: extended-like at weak W, saturated at strong W"] = ipr_ok
checks["Lyapunov exponent: perturbative at E=1, Kappus-Wegner at E=0"] = lyap_ok
checks["eigenstate decay equals Lyapunov exponent"] = decay_ok
''')

OUTPUT = B.save("notebooks/07_advanced_quantum_models/ADV-01_anderson_localization.ipynb")
