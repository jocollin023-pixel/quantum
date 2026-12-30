"""Builder for SC-01: Potential Step and Barrier Scattering."""
from nbtools import NotebookBuilder, header, self_test_cell, STANDARD_IMPORTS

B = NotebookBuilder("SC-01", "Stationary Scattering in One Dimension: Steps, Barriers and Arbitrary Potentials", module=6, week=12)
md, code = B.md, B.code

header(B, [
    ("Physical problem", "Reflection and transmission of a stationary beam by sharp and smooth steps, a rectangular barrier and an asymmetric smooth potential"),
    ("Analytical methods", "Probability current, matching conditions (SymPy), exact Woods–Saxon (Fermi) step, reciprocity from the Wronskian"),
    ("Numerical methods", "Numerov integration from the transmitted side; transfer matrices of a sliced potential; convergence and unitarity tests"),
    ("Prerequisites", "QM-02 (finite well), TD-03 (wave-packet scattering), TD-04 (transfer matrices), AP-03 (WKB)"),
    ("Packages", "`numpy`, `scipy`, `matplotlib`, `sympy`; optional `ipywidgets`"),
    ("Resources", "1 CPU core, < 100 MB RAM, about 15 s"),
], ["Numerov recursion (complex)", "Transfer matrices", "Convergence analysis"])

md(r"""
## 1. Learning objectives

After completing this notebook you should be able to:

1. **Define** reflection and transmission probabilities through the probability current, including the velocity factor $k_R/k_L$ when the asymptotic potentials differ.
2. **Derive** $R$ and $T$ for the potential step and the rectangular barrier by solving the matching conditions symbolically.
3. **Compute** $R$ and $T$ for arbitrary smooth potentials by two independent methods: Numerov integration from the transmitted side, and transfer matrices of a sliced potential. Analyse their convergence.
4. **Verify** $R+T=1$ and reciprocity ($T$ and $R$ are the same for incidence from the left and from the right), and explain why the reflection *phases* differ.
""")

md(r"""
## 2. Physical background

Scattering experiments are how we learn about interactions: electrons on surfaces and interfaces, neutrons on nuclei, cold atoms on optical potentials, electrons in nanowires and heterostructures. In
one dimension the whole content of a stationary scattering experiment is two complex numbers per energy, the amplitudes $r$ and $t$.

Two quantum effects have no classical counterpart. A particle with $E>V_0$ is **partially reflected** by a step: classical particles never are. A particle with $E<V_0$ penetrates the forbidden region and
**tunnels** through a barrier. Both are wave phenomena. They depend strongly on how *sharp* the potential is compared with the de Broglie wavelength. Over-barrier reflection from a smooth step
is exponentially small (AP-03), while a sharp step reflects strongly.

**Questions investigated**

1. How does the reflection from a step depend on its sharpness?
2. How do two numerical methods for arbitrary potentials converge, and what does each conserve exactly?
3. What symmetry guarantees that transmission is the same from both sides of an asymmetric potential?
""")

md(r"""
## 3. Mathematical formulation

$$
-\frac12\psi''+V(x)\psi=E\psi,\qquad V(x)\to V_L\ (x\to-\infty),\quad V(x)\to V_R\ (x\to+\infty),
$$

$$
\psi=\begin{cases}e^{ik_Lx}+r\,e^{-ik_Lx}&x\to-\infty\\ t\,e^{ik_Rx}&x\to+\infty\end{cases},\qquad k_{L,R}=\sqrt{2(E-V_{L,R})},\qquad j=\mathrm{Im}(\psi^*\psi').
$$

$$
R=|r|^2,\qquad T=\frac{k_R}{k_L}|t|^2.
$$

| Potential | Formula |
|---|---|
| sharp step | $V_0\,\Theta(x)$ |
| Woods–Saxon (Fermi) step | $V_0/(1+e^{-x/a})$ |
| rectangular barrier | $V_0$ for $0<x<b$ |
| asymmetric test potential | $V_1e^{-x^2}(1+0.6\tanh2x)+V_2/(1+e^{-x/0.4})$ |

Units: $\hbar=m=1$.
""")

code(STANDARD_IMPORTS + r'''
print(f"numpy {np.__version__} | scipy {scipy.__version__} | sympy {smp.__version__}")
''')

md(r"""
## 4. Analytical derivation

### 4.1 Probability current

From the time-dependent Schrödinger equation, $\partial_t|\psi|^2+\partial_xj=0$. For a stationary state $j$ is therefore **constant in $x$**. Evaluating it on both sides gives $k_L(1-|r|^2)=k_R|t|^2$, i.e. $R+T=1$.
The factor $k_R/k_L$ in $T$ is the ratio of the velocities of the transmitted and incident beams.

### 4.2 Step and barrier by matching (SymPy)

Continuity of $\psi$ and $\psi'$ at each discontinuity gives a linear system for the amplitudes. For the step,

$$
r=\frac{k_L-k_R}{k_L+k_R},\qquad t=\frac{2k_L}{k_L+k_R},\qquad R=\Big(\frac{k_L-k_R}{k_L+k_R}\Big)^2.
$$

For $E<V_0$, $k_R=i\kappa$, so $|r|=1$: total reflection with a phase shift $-2\arctan(\kappa/k)$ and an evanescent tail of depth $1/\kappa$. The rectangular barrier gives
$T=\big[1+\frac{V_0^2\sinh^2(\kappa b)}{4E(V_0-E)}\big]^{-1}$ for $E<V_0$, and the same with $\sinh\to\sin$, $\kappa\to q$ for $E>V_0$.

### 4.3 The smooth step (exact)

For $V=V_0/(1+e^{-x/a})$ the Schrödinger equation reduces to the hypergeometric equation. For $E>V_0$ it gives (Landau and Lifshitz, §25)

$$
R=\left(\frac{\sinh\pi a(k_L-k_R)}{\sinh\pi a(k_L+k_R)}\right)^2\ \xrightarrow{a\to0}\ \Big(\frac{k_L-k_R}{k_L+k_R}\Big)^2,\qquad R\approx e^{-4\pi ak_R}\ \ (ak_R\gg1).
$$

Reflection is exponentially suppressed once the step is smooth on the scale of the wavelength. This is the semiclassical limit.

### 4.4 Reciprocity

For two solutions of the same real-potential equation the Wronskian $W=\psi_1\psi_2'-\psi_1'\psi_2$ is constant. Applying it to the left- and right-incident solutions gives $k_Lt_{L\to R}=k_Rt_{R\to L}$, so
$T_{L\to R}=T_{R\to L}$ and hence $R_L=R_R$. This holds even for asymmetric potentials. The reflection **phases** need not agree: a scatterer looks different from its two sides, but
transmits equally well in both directions.
""")

code(r'''
kL, kR, kap, b_, V0s, Es = smp.symbols("k_L k_R kappa b V_0 E", positive=True)
r_, t_ = smp.symbols("r t")
x = smp.symbols("x", real=True)
# step at x = 0
sol_step = smp.solve([smp.Eq(1 + r_, t_), smp.Eq(smp.I * kL * (1 - r_), smp.I * kR * t_)], [r_, t_])
R_step = smp.simplify(sol_step[r_]**2)
T_step = smp.simplify(kR / kL * sol_step[t_]**2)
print("step: r =", sol_step[r_], " t =", sol_step[t_], "  R + T =", smp.simplify(R_step + T_step))
# total reflection E < V0: k_R -> i kappa
r_tot = sol_step[r_].subs(kR, smp.I * kap)
print("E < V0: |r|^2 =", smp.simplify(r_tot * smp.conjugate(r_tot)))
# rectangular barrier 0 < x < b, E < V0
A2, B2 = smp.symbols("A_2 B_2")
k = smp.symbols("k", positive=True)
psiL = smp.exp(smp.I * k * x) + r_ * smp.exp(-smp.I * k * x)
psiM = A2 * smp.exp(kap * x) + B2 * smp.exp(-kap * x)
psiR = t_ * smp.exp(smp.I * k * x)
eqs = [smp.Eq(psiL.subs(x, 0), psiM.subs(x, 0)), smp.Eq(smp.diff(psiL, x).subs(x, 0), smp.diff(psiM, x).subs(x, 0)),
       smp.Eq(psiM.subs(x, b_), psiR.subs(x, b_)), smp.Eq(smp.diff(psiM, x).subs(x, b_), smp.diff(psiR, x).subs(x, b_))]
sb = smp.solve(eqs, [r_, t_, A2, B2], dict=True)[0]
T_bar = smp.simplify(smp.expand_complex(sb[t_] * smp.conjugate(sb[t_])))
T_bar_formula = 1 / (1 + (k**2 + kap**2)**2 * smp.sinh(kap * b_)**2 / (4 * k**2 * kap**2))
vals = {k: 0.8, kap: 1.1, b_: 1.7}
print(f"barrier: |t|^2 symbolic -> {float(T_bar.subs(vals)):.12f};  textbook formula {float(T_bar_formula.subs(vals)):.12f}")
sym_ok = (smp.simplify(R_step + T_step - 1) == 0 and smp.simplify(r_tot * smp.conjugate(r_tot) - 1) == 0
          and abs(float(T_bar.subs(vals)) - float(T_bar_formula.subs(vals))) < 1e-12)
assert sym_ok
''')

md(r"""
With $k^2+\kappa^2=2V_0$ and $k^2\kappa^2=4E(V_0-E)$, the symbolic barrier result is the textbook formula.

## 5. Numerical methods

### 5.1 Numerov integration from the transmitted side

**Algorithm.** Choose $[x_L,x_R]$ so that $V\approx V_{L,R}$ at the ends.
1. Start at the right with the purely transmitted wave $\psi=e^{ik_Rx}$, or $e^{-\kappa_Rx}$ below the right threshold, at two grid points.
2. Run the Numerov recursion leftward: $f_{n-1}\psi_{n-1}=(12-10f_n)\psi_n-f_{n+1}\psi_{n+1}$, with $f_n=1-\frac{h^2}{12}g_n$ and $g=2(V-E)$.
3. Decompose the solution at the left end into $Ae^{ik_Lx}+Be^{-ik_Lx}$. Then $t=1/A$ and $r=B/A$.

Integrating *backward* fixes the boundary condition (no wave incoming from the right) exactly, with no shooting. The method has local error $O(h^6)$ and global error $O(h^4)$ for smooth $V$.
Flux conservation is not built in, so $R+T-1$ measures the discretization error.
""")

code(r'''
def numerov_scatter(V, E, xL, xR, N, VL, VR, return_psi=False):
    xg = np.linspace(xL, xR, N + 1)
    h = xg[1] - xg[0]
    g = 2 * (V(xg) - E)
    f = 1 - h * h * g / 12
    k_L = np.sqrt(2 * (E - VL) + 0j)
    k_R = np.sqrt(2 * (E - VR) + 0j)          # imaginary below the right threshold -> decaying wave
    psi = np.zeros(N + 1, complex)
    psi[N], psi[N - 1] = np.exp(1j * k_R * xg[N]), np.exp(1j * k_R * xg[N - 1])
    for n in range(N - 1, 0, -1):
        psi[n - 1] = ((12 - 10 * f[n]) * psi[n] - f[n + 1] * psi[n + 1]) / f[n - 1]
    Mx = np.array([[np.exp(1j * k_L * xg[0]), np.exp(-1j * k_L * xg[0])], [np.exp(1j * k_L * xg[1]), np.exp(-1j * k_L * xg[1])]])
    A, Bc = np.linalg.solve(Mx, psi[:2])
    r, t = Bc / A, 1 / A
    R, T = abs(r)**2, (k_R.real / k_L.real) * abs(t)**2
    if return_psi:
        return R, T, r, t, xg, psi / A
    return R, T, r, t


V0 = 1.0
step_ws = lambda a: (lambda y: V0 / (1 + np.exp(-np.clip(y / a, -700, 700))))


def R_ws_exact(E, a):
    k1, k2 = np.sqrt(2 * E), np.sqrt(2 * (E - V0))
    return (np.sinh(np.pi * a * (k1 - k2)) / np.sinh(np.pi * a * (k1 + k2)))**2


Etest, atest = 1.6, 0.5
R_ex = R_ws_exact(Etest, atest)
print(f"Woods-Saxon step a = {atest}, E = {Etest}: exact R = {R_ex:.12e}")
num_conv = []
for N in (500, 1000, 2000, 4000, 8000):
    R, T, _, _ = numerov_scatter(step_ws(atest), Etest, -20, 20, N, 0.0, V0)
    num_conv.append((N, abs(R - R_ex), abs(R + T - 1)))
    print(f"  Numerov N = {N:>5}: |R - R_exact| = {abs(R - R_ex):.2e},  |R + T - 1| = {abs(R + T - 1):.2e}")
num_order = np.polyfit(np.log([c[0] for c in num_conv[:4]]), np.log([c[1] for c in num_conv[:4]]), 1)[0]
print(f"Numerov convergence order: {-num_order:.2f}")

R_tr, T_tr, r_tr, _ = numerov_scatter(step_ws(0.3), 0.6, -20, 20, 4000, 0.0, V0)
print(f"below threshold (E = 0.6 < V0): R = {R_tr:.12f}, T = {T_tr}, reflection phase {np.angle(r_tr):.4f}")
assert abs(-num_order - 4) < 0.3 and abs(R_tr - 1) < 1e-8
''')

md(r"""
### 5.2 Transfer matrices of a sliced potential

**Algorithm.**
1. Replace $V$ on $[x_L,x_R]$ by $N$ constant slices with the midpoint value $V_j=V(\bar x_j)$.
2. In each slice, $\psi=A_je^{ik_j(x-x_j)}+B_je^{-ik_j(x-x_j)}$, with amplitudes referenced to the slice's left edge to avoid overflow.
3. Propagate across slice $j$ with $\mathrm{diag}(e^{ik_jd},e^{-ik_jd})$, and across each interface with $\frac12\begin{pmatrix}1+k_j/k_{j+1}&1-k_j/k_{j+1}\\1-k_j/k_{j+1}&1+k_j/k_{j+1}\end{pmatrix}$ (TD-04).
4. From the total matrix $\mathsf M$: $r=-M_{21}/M_{22}$ and $t=\det\mathsf M/M_{22}$.

The staircase is an **exactly solved** approximate Hamiltonian, so $R+T=1$ holds to machine precision for every $N$. The error lies entirely in the staircase approximation of $V$, which converges as $O(h^2)$.
For piecewise-constant potentials with slice edges at the discontinuities the method is exact.
""")

code(r'''
def slice_scatter(V, E, xL, xR, N, VL, VR, edges=None, values=None):
    if edges is None:
        edges = np.linspace(xL, xR, N + 1)
        values = V((edges[:-1] + edges[1:]) / 2)
    d = np.diff(edges)
    ks = np.concatenate([[np.sqrt(2 * (E - VL) + 0j)], np.sqrt(2 * (E - values) + 0j), [np.sqrt(2 * (E - VR) + 0j)]])
    M = np.eye(2, dtype=complex)
    for j in range(len(ks) - 1):
        kj, kn = ks[j], ks[j + 1]
        if j >= 1:
            ph = np.exp(1j * kj * d[j - 1])
            M = np.array([[ph, 0], [0, 1 / ph]]) @ M
        M = 0.5 * np.array([[1 + kj / kn, 1 - kj / kn], [1 - kj / kn, 1 + kj / kn]]) @ M
    r = -M[1, 0] / M[1, 1]
    t = np.linalg.det(M) / M[1, 1]
    return abs(r)**2, (ks[-1].real / ks[0].real) * abs(t)**2, r, t


sl_conv = []
for N in (500, 1000, 2000, 4000, 8000):
    R, T, _, _ = slice_scatter(step_ws(atest), Etest, -20, 20, N, 0.0, V0)
    sl_conv.append((N, abs(R - R_ex), abs(R + T - 1)))
    print(f"  slices N = {N:>5}: |R - R_exact| = {abs(R - R_ex):.2e},  |R + T - 1| = {abs(R + T - 1):.2e}")
sl_order = np.polyfit(np.log([c[0] for c in sl_conv]), np.log([c[1] for c in sl_conv]), 1)[0]
print(f"slicing convergence order: {-sl_order:.2f};  max unitarity defect {max(c[2] for c in sl_conv):.1e}")

# rectangular barrier: exact with two slices; Numerov loses its order at the discontinuities
bw = 1.5
T_rect = lambda E: 1 / (1 + V0**2 * np.sinh(np.sqrt(2 * (V0 - E)) * bw)**2 / (4 * E * (V0 - E)))
E_r = 0.5
Rs, Ts, _, _ = slice_scatter(None, E_r, 0, bw, 1, 0.0, 0.0, edges=np.array([0.0, bw]), values=np.array([V0]))
rect_slice_err = abs(Ts - T_rect(E_r))
V_rect = lambda y: np.where(np.isclose(y, 0, rtol=0, atol=1e-12) | np.isclose(y, bw, rtol=0, atol=1e-12), V0 / 2, np.where((y > 0) & (y < bw), V0, 0.0))   # mean value on the jumps
rect_num = []
for N in (400, 800, 1600, 3200):
    _, Tn, _, _ = numerov_scatter(V_rect, E_r, -5, 5, N, 0.0, 0.0)
    rect_num.append(abs(Tn - T_rect(E_r)))
rect_order = -np.polyfit(np.log([400, 800, 1600, 3200]), np.log(rect_num), 1)[0]
print(f"rectangular barrier E = {E_r}: one-slice transfer matrix error {rect_slice_err:.1e};  Numerov errors {np.array2string(np.array(rect_num), precision=2)} -> order {rect_order:.2f}")
print(f"grid contains both edges: {np.any(np.isclose(np.linspace(-5, 5, 401), 0, atol=1e-12))}, {np.any(np.isclose(np.linspace(-5, 5, 401), bw, atol=1e-12))}")
assert abs(-sl_order - 2) < 0.1 and max(c[2] for c in sl_conv) < 1e-12 and rect_slice_err < 1e-14 and 2.5 < rect_order < 3.5
''')

md(r"""
**Two methods, complementary strengths.** Numerov converges as $h^4$ for smooth potentials but conserves flux only approximately. Slicing conserves flux exactly but converges as $h^2$. At a
discontinuity Numerov loses accuracy: here it converges as $h^3$ instead of $h^4$, with grid points on the edges and the mean value $V_0/2$ there. Its error expansion assumes a smooth $V$. Placing the grid point on the wrong side of a jump, or with a wrong value there, drops it to first order. Transfer matrices aligned with the
discontinuities are exact. **Choose the method that matches the smoothness of the potential.**

### 5.3 Reflection from steps of varying sharpness
""")

code(r'''
Eg = np.linspace(0.02, 3.0, 150)
k1g = np.sqrt(2 * Eg)
k2g = np.sqrt(2 * (Eg - V0) + 0j)
R_sharp = np.abs((k1g - k2g) / (k1g + k2g))**2
a_list = [0.05, 0.2, 0.5, 1.0]
R_ws_num = {a: np.array([numerov_scatter(step_ws(a), E, -max(30 * a, 6), max(30 * a, 6), 3000, 0.0, V0)[0] for E in Eg]) for a in a_list}
above = Eg > V0
dev_ws = max(np.max(np.abs(R_ws_num[a][above] - R_ws_exact(Eg[above], a))) for a in a_list)
print(f"Numerov vs exact Woods-Saxon R (E > V0, all a): max deviation {dev_ws:.1e}")
print(f"below threshold all R = 1 within {max(np.max(np.abs(R_ws_num[a][~above] - 1)) for a in a_list):.1e}")
i2 = np.argmin(np.abs(Eg - 2.0))
for a in a_list:
    print(f"  a = {a:>4}: R(E = 2 V0) = {R_ws_num[a][i2]:.3e}   sharp step {R_sharp[i2]:.3e}   e^(-4 pi a k_R) = {np.exp(-4 * np.pi * a * np.sqrt(2 * (Eg[i2] - V0))):.3e}")
assert dev_ws < 1e-7
''')

md(r"""
At $E=2V_0$ a sharp step reflects 3 % of the beam. A step of width $a=1$ (about a quarter of the transmitted wavelength $2\pi/k_R$) reflects only $2\times10^{-8}$, in line with the asymptotic law $e^{-4\pi ak_R}$. A step much narrower than the wavelength ($a=0.05$)
reflects almost like the sharp step (2.7 % vs 2.9 %).

### 5.4 Asymmetric potential: unitarity and reciprocity

**Algorithm.** Compute $(r_L,t_L)$ for incidence from the left. For incidence from the right, mirror the potential, $V(x)\to V(-x)$, and swap $V_L\leftrightarrow V_R$. Compare $R$, $T$ and the phases of $r$.
Check that the current computed from the Numerov wave function is constant across the potential.
""")

code(r'''
V1, V2 = 1.2, 0.4
V_asym = lambda y: V1 * np.exp(-y**2) * (1 + 0.6 * np.tanh(2 * y)) + V2 / (1 + np.exp(-np.clip(y / 0.4, -700, 700)))
V_mirror = lambda y: V_asym(-y)
xl, xr, Nn = -12.0, 12.0, 6000
E_list = np.linspace(0.45, 3.0, 40)
recip = []
for E in E_list:
    RL, TL, rL, tL = numerov_scatter(V_asym, E, xl, xr, Nn, 0.0, V2)
    RR, TR, rR, tR = numerov_scatter(V_mirror, E, xl, xr, Nn, V2, 0.0)
    RLs, TLs, _, _ = slice_scatter(V_asym, E, xl, xr, 12000, 0.0, V2)
    recip.append((E, RL, TL, RR, TR, np.angle(rL), np.angle(rR), TLs))
recip = np.array(recip)
recip_dev = np.max(np.abs(recip[:, 2] - recip[:, 4]))
unit_dev = np.max(np.abs(recip[:, 1] + recip[:, 2] - 1))
methods_dev = np.max(np.abs(recip[:, 2] - recip[:, 7]))
phase_diff = np.max(np.abs(np.angle(np.exp(1j * (recip[:, 5] - recip[:, 6])))))
print(f"asymmetric potential, {len(E_list)} energies: max |T_L - T_R| = {recip_dev:.1e};  max |R + T - 1| = {unit_dev:.1e};  Numerov vs slicing |dT| = {methods_dev:.1e}")
print(f"reflection phases differ by up to {phase_diff:.2f} rad: the two sides look different, transmission does not")

E_show = 1.0
_, T_show, _, t_show, xs, psi_s = numerov_scatter(V_asym, E_show, xl, xr, Nn, 0.0, V2, return_psi=True)
hs = xs[1] - xs[0]
dpsi = np.gradient(psi_s, hs)
j_x = np.imag(np.conj(psi_s) * dpsi)
j_expect = np.sqrt(2 * (E_show - V2)) * abs(t_show)**2
j_dev = np.max(np.abs(j_x[2:-2] - j_expect)) / j_expect
print(f"E = {E_show}: current j(x) constant to {j_dev:.1e} (relative; limited by the O(h^2) derivative), j = k_R |t|^2 = {j_expect:.6f} = k_L T = {np.sqrt(2 * E_show) * T_show:.6f}")
_, _, _, _, xs_m, psi_m = numerov_scatter(V_mirror, E_show, xl, xr, Nn, V2, 0.0, return_psi=True)
assert recip_dev < 1e-8 and unit_dev < 1e-8 and methods_dev < 1e-5 and j_dev < 1e-4
''')

md(r"""
## 6. Comparison of numerical methods

| Method | Order (smooth $V$) | $R+T=1$ | Discontinuities | Cost per energy |
|---|---|---|---|---|
| analytic matching | exact | exact | natural | — (special cases only) |
| Numerov from transmitted side | $h^4$ | to $O(h^4)$ | order drops ($h^3$ here, with mean value on the jump) | $O(N)$, one sweep |
| sliced transfer matrices | $h^2$ | machine precision | exact if aligned | $O(N)$ $2\times2$ products |
| wave packets (TD-03) | $\Delta t^2,h^2$ | norm conserved | fine | $O(N\,N_t)$, all energies at once |
""")

code(r'''
print(f"N = 4000 on the smooth step: Numerov error {num_conv[3][1]:.1e}, slicing error {sl_conv[3][1]:.1e}; Numerov unitarity defect {num_conv[3][2]:.1e}, slicing {sl_conv[3][2]:.1e}")
''')

md(r"""
## 7. Visualization
""")

code(r'''
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
ax.plot(Eg / V0, R_sharp, "k", lw=2, label="sharp step R (analytic)")
ax.plot(Eg / V0, 1 - R_sharp, "k--", lw=1, label="sharp step T")
for a, c in zip(a_list, ["C0", "C1", "C2", "C3"]):
    ax.plot(Eg / V0, R_ws_num[a], color=c, lw=1.2, label=f"smooth step a = {a} (Numerov)")
ax.set_xlabel(r"$E/V_0$"); ax.set_ylabel("R, T"); ax.legend(fontsize=8); ax.set_title("Reflection from steps of varying sharpness")

ax = axs[0, 1]
for a, c in zip(a_list, ["C0", "C1", "C2", "C3"]):
    ax.semilogy(Eg[above] / V0, R_ws_num[a][above], color=c, lw=1.5, label=f"a = {a}")
    ax.semilogy(Eg[above][::8] / V0, R_ws_exact(Eg[above][::8], a), "o", color=c, mfc="none", ms=4)
ax.semilogy(Eg[above] / V0, R_sharp[above], "k", lw=1, label="sharp step")
ax.set_ylim(1e-14, 1.2); ax.set_xlabel(r"$E/V_0$"); ax.set_ylabel("R")
ax.legend(fontsize=8); ax.set_title("Over-barrier reflection (circles: exact formula)")

ax = axs[1, 0]
Ns = [c[0] for c in num_conv]
ax.loglog(Ns, [c[1] for c in num_conv], "o-", label="Numerov |R - R_exact|")
ax.loglog(Ns, [max(c[2], 1e-17) for c in num_conv], "o:", label="Numerov |R + T - 1|")
ax.loglog(Ns, [c[1] for c in sl_conv], "s-", label="slicing |R - R_exact|")
ax.loglog(Ns, [max(c[2], 1e-17) for c in sl_conv], "s:", label="slicing |R + T - 1|")
ax.loglog(Ns, 2e5 * np.array(Ns, float)**-4, "k--", lw=0.8, label=r"$N^{-4}$")
ax.loglog(Ns, 0.6 * np.array(Ns, float)**-2, "k-.", lw=0.8, label=r"$N^{-2}$")
ax.set_xlabel("number of grid points / slices N"); ax.set_ylabel("error"); ax.legend(fontsize=7)
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_title("Convergence on the Woods-Saxon step (a = 0.5, E = 1.6)")

ax = axs[1, 1]
xv = np.linspace(-6, 6, 600)
ax.plot(xv, V_asym(xv), "k", lw=2, label="V(x)")
ax.plot(xs, np.abs(psi_s)**2 / 4, "C0", label=r"$|\psi|^2/4$, incident from left")
ax.plot(-xs_m, np.abs(psi_m)**2 / 4, "C3", alpha=0.8, label=r"$|\psi|^2/4$, incident from right")
ax.axhline(E_show, color="gray", ls=":", label=f"E = {E_show}")
ax.set_xlim(-6, 6); ax.set_ylim(0, 1.9); ax.set_xlabel("x"); ax.legend(fontsize=8, loc="upper left")
ax.set_title(f"Asymmetric potential: T_L = T_R = {T_show:.4f}, different standing-wave patterns")
plt.tight_layout()
plt.show()
''')

md(r"""
### 7.1 Interactive exploration (optional)
""")

code(r'''
def explore(a=0.3, E=1.5):
    R, T, r, t = numerov_scatter(step_ws(a), E, -max(30 * a, 6), max(30 * a, 6), 3000, 0.0, V0)
    exact = R_ws_exact(E, a) if E > V0 else 1.0
    print(f"a = {a:.2f}, E = {E:.2f}: R = {R:.6e} (exact {exact:.6e}), T = {T:.6f}, arg r = {np.angle(r):.4f}")


try:
    import ipywidgets as widgets
    widgets.interact(explore, a=widgets.FloatSlider(value=0.3, min=0.02, max=2.0, step=0.02), E=widgets.FloatSlider(value=1.5, min=0.1, max=4.0, step=0.05))
except ImportError:
    print("ipywidgets not installed: static example.")
    explore()
''')

# >>> added: interactive laboratory
md(r"""
### 7.2 Interactive parameter laboratory: design a potential and measure its reflectivity

A potential step of height $V_R$ with an additional barrier (or well) in front of it, all edges rounded over a length $s$ ($\hbar=m=1$). Reflection and transmission come from sliced transfer matrices. Parameters: step height, barrier height, barrier width, edge length and the marked energy.

**Experiments:** (1) No barrier: how does the reflection above the step decrease when the edge becomes smooth? (2) Choose $V_R=2$, energy 3, and find a layer that *suppresses* the reflection (an antireflection coating). (3) For $E<V_R$, check that $R=1$ whatever the barrier. (4) Use a negative barrier: does an attractive well reflect?
Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once with the default values.
""")

code(r'''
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

try:
    import ipywidgets as widgets
    widgets.interact(lab_step_barrier, step=widgets.FloatSlider(value=2.0, min=-3.0, max=6.0, step=0.1, continuous_update=False),
                     barrier=widgets.FloatSlider(value=0.0, min=-5.0, max=6.0, step=0.1, continuous_update=False),
                     width=widgets.FloatSlider(value=1.5, min=0.1, max=4.0, step=0.05, continuous_update=False),
                     smooth=widgets.FloatSlider(value=0.05, min=0.01, max=1.0, step=0.01, continuous_update=False),
                     energy=widgets.FloatSlider(value=3.0, min=0.1, max=8.0, step=0.1, continuous_update=False))
except ImportError:
    print("ipywidgets not installed: static example.")
    lab_step_barrier()
''')
# <<< added: interactive laboratory

md(r"""
## 8. Physical interpretation

**Reflection measures sharpness.** Quantum reflection above a barrier comes from the Fourier components of $V$ at the momentum transfer $k_L+k_R$. A smooth step has exponentially small Fourier
components there, so it reflects exponentially weakly. This is why WKB (AP-03) ignores over-barrier reflection, why graded heterojunctions reduce interface reflection, and why atoms reflect from the attractive tail of a
surface potential only at very low energies (quantum reflection).

**Flux, not density.** $T$ includes the velocity ratio $k_R/k_L$. A beam entering a region of lower kinetic energy slows down and becomes denser, without any change in the number of particles per unit time.

**Reciprocity.** Time-reversal symmetry (a real potential) and current conservation together fix $T_{L\to R}=T_{R\to L}$. A potential cannot act as a one-way valve for a stationary beam,
however asymmetric it is. This is the quantum analogue of the reciprocity theorems of optics and acoustics. Breaking it requires a magnetic field or dissipation.
""")

# >>> added: real-world problem
md(r"""
### 8.1 Real-world problem: a bottle for neutrons

**Problem.** The lifetime of the free neutron (about 880 s) is measured by storing ultracold neutrons in a material bottle. Which neutrons does a nickel wall reflect? The bottle is made of aluminium with a thin nickel coating: how thick must the coating be so that a 150 neV neutron tunnels through it less than once in $10^{4}$ wall collisions?

**Model.** A slow neutron has a wavelength much longer than the atomic spacing, so matter acts as a constant potential (Fermi pseudopotential)
$$V=\frac{2\pi\hbar^2}{m_n}\,n\,b,$$
where $n$ is the number density of nuclei and $b$ the bound coherent scattering length: 10.3 fm for Ni and 3.45 fm for Al. The wall is therefore a barrier of thickness $d$ (Ni) followed by a lower step (Al): exactly the structure of §4.2. We match the waves at both interfaces and compare with the estimate $e^{-2\kappa d}$. Absorption is neglected.
""")

code(r'''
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
''')

md(r"""
**Conclusion.** Nickel reflects neutrons below 245 neV (slower than about 6.9 m/s) at *every* angle of incidence, so a nickel bottle can store them; aluminium alone holds only neutrons below 54 neV. For 150 neV the wave penetrates about 15 nm into the nickel, and a coating of only 78 nm reduces the tunnelling loss to $10^{-4}$ per collision. The simple estimate $e^{-2\kappa d}$ has the right slope but is too small by a factor of about 4,
because it leaves out the matching prefactor. In real bottles the losses are dominated by absorption and inelastic scattering in the first nanometres (often by hydrogen on the surface) and by neutrons just below the critical velocity. The same three numbers show why such neutrons are special: 245 neV corresponds to a temperature of 3 mK, or to a height of only 2.4 m in the Earth's gravitational field.
""")
# <<< added: real-world problem

md(r"""
## 9. Exercises

### A. Basic understanding
1. Why is $T\neq|t|^2$ when $V_L\neq V_R$?
2. Why is the reflection probability of a sharp step independent of the step's sign (up or down)?
3. Why does the transfer-matrix method conserve flux exactly while Numerov does not?

### B. Guided mathematical exercises
4. Derive the rectangular-barrier transmission for $E>V_0$, and find the transmission resonances $qb=n\pi$.
5. Prove $k_Lt_{L\to R}=k_Rt_{R\to L}$ from the constancy of the Wronskian.
6. Show from the exact formula that $R\approx e^{-4\pi ak_R}$ for the smooth step when $\pi a(k_L-k_R)\gg1$. What happens close to threshold, where $k_R\to0$?

### C. Programming exercises
7. Modify `numerov_scatter` to start from the discrete plane wave that solves the Numerov recursion exactly in the asymptotic region. Show that $R+T-1$ then drops to round-off for a piecewise-constant tail.
8. Implement the Woods–Saxon *barrier* $V_0/(1+e^{(|x|-L)/a})$ and compare Numerov with slicing.

### D. Numerical investigation
9. For the smooth step, determine the slice width needed for $10^{-8}$ accuracy as a function of $a$ and $E$. Explain the scaling.
10. Compute the reflection time delay $\partial\arg r/\partial E$ for the step below threshold, and compare it with the penetration depth $1/\kappa$.

### E. Independent problem
11. **Electron at a metal surface.** Model the surface barrier as a smooth step of height equal to the work function plus the Fermi energy. Compute the reflection probability of electrons approaching from inside, and discuss how its dependence on the surface width compares with the sharp-step value.
""")

md(r"""
## 10. Research challenge

### Level 1 — Guided reproduction
Reproduce §5.1–5.2 for the sech² barrier of AP-03. Check the closed form, and confirm the convergence orders of both methods.

### Level 2 — Independent investigation: smooth barriers
Compute $T(E)$ for Eckart ($V_0\,\mathrm{sech}^2(x/a)$) and Woods–Saxon barriers of equal height and area. Determine which features of the shape control the tunneling regime, which the over-barrier regime, and how fast both
approach the WKB/Kemble predictions of AP-03 as the barrier widens.

### Level 3 — Research question: reflectionless potentials
*Hypothesis:* "The Pöschl–Teller well $V=-\frac{\nu(\nu+1)}{2}\mathrm{sech}^2x$ is reflectionless at all energies for integer $\nu$, and reflection appears quadratically in $\nu-n$ near integer values."

Test it with both numerical methods, down to $R\sim10^{-14}$. Relate the result to the bound states of the well and to supersymmetric quantum mechanics.
""")

md(r"""
## 11. References

### Foundational
1. L. D. Landau and E. M. Lifshitz, *Quantum Mechanics (Non-relativistic Theory)*, 3rd ed., Pergamon (1977), §25 (transmission through barriers, smooth step).
2. E. Merzbacher, *Quantum Mechanics*, 3rd ed., Wiley (1998), ch. 6.
3. B. Numerov, "Note on the numerical integration of d²x/dt² = f(x,t)", *Astron. Nachr.* **230**, 359 (1927).
4. D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed., Cambridge University Press (2018), ch. 2.

### Further reading (optional)
5. D. W. L. Sprung, H. Wu and J. Martorell, "Scattering by a finite periodic potential", *Am. J. Phys.* **61**, 1118 (1993).
6. J. W. Lekner, *Theory of Reflection*, 2nd ed., Springer (2016).
""")

self_test_cell(B, r'''
checks["real problem: UCN mirror (Ni 240-256 neV, Al 54 neV, thickness gives 1e-4)"] = 240 < V_wall["Ni"] < 256 and abs(V_wall["Al"] - 54) < 1.5 and abs(coating_T(E_ucn, d_min) / 1e-4 - 1) < 1e-6 and coating_T(40.0, 50) == 0  # added: real-world
checks["SymPy: step R+T=1, total reflection, barrier formula"] = sym_ok
checks["Numerov converges as h^4 on smooth step"] = abs(-num_order - 4) < 0.3
checks["total reflection below threshold"] = abs(R_tr - 1) < 1e-8
checks["slicing converges as h^2 and conserves flux exactly"] = abs(-sl_order - 2) < 0.1 and max(c[2] for c in sl_conv) < 1e-12
checks["rectangular barrier exact with aligned slices"] = rect_slice_err < 1e-14
checks["Numerov on rectangular barrier: reduced order h^3"] = 2.5 < rect_order < 3.5
checks["Numerov matches exact Woods-Saxon R"] = dev_ws < 1e-7
checks["reciprocity T_L = T_R (asymmetric V)"] = recip_dev < 1e-8
checks["R + T = 1 and Numerov = slicing"] = unit_dev < 1e-8 and methods_dev < 1e-5
checks["probability current constant in x"] = j_dev < 1e-4
''')

OUTPUT = B.save("notebooks/06_quantum_scattering/SC-01_step_and_barrier_scattering.ipynb")
