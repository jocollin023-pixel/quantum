# Problem Set 3: Time-Dependent Quantum Mechanics (TD-01 to TD-06)

**Due:** end of week 6 · Units: $\hbar=m=1$.

---

### Problem 1: Spreading of a free packet (TD-01), 20 points

$\psi(x,0)=(2\pi\sigma_0^2)^{-1/4}\exp(-x^2/4\sigma_0^2+ik_0x)$.

(a) Show that $\langle x\rangle=k_0t$ and $\sigma(t)=\sigma_0\sqrt{1+(t/2\sigma_0^2)^2}$.
(b) Verify both with exact FFT propagation for $\sigma_0=1$ and $k_0=2$ up to $t=20$. How large must the box be?

### Problem 2: Order of the split-operator method (TD-02), 25 points

Propagate the coherent state $\psi_0\propto e^{-(x-2)^2/2}$ in $V=x^2/2$ with Strang splitting $e^{-iV\delta t/2}e^{-iT\delta t}e^{-iV\delta t/2}$.

(a) Write down the exact solution, including its phase.
(b) Measure the $L^2$ error at $t=0.74\pi$ for $\delta t=0.04\dots0.005$, and determine the order.
(c) Which error do you get for $t=2\pi$, and why?

### Problem 3: Crank–Nicolson (TD-03), 25 points

(a) Show that $(1+iH\delta t/2)^{-1}(1-iH\delta t/2)$ is unitary for Hermitian $H$, and that its phase error is $O(\delta t^3)$ per step.
(b) Propagate the same coherent state on a finite-difference grid with a sparse LU factorization. Compare with `expm_multiply` on the *same* grid: show that the norm is conserved to round-off and that the error is $O(\delta t^2)$.

### Problem 4: Landau–Zener transitions (TD-06), 30 points

$H(t)=\frac{vt}{2}\sigma_z+\frac\Delta2\sigma_x$, starting in $|\uparrow\rangle$ at $t\to-\infty$.

(a) State the Landau–Zener formula for the probability to remain in the diabatic state $|\uparrow\rangle$: $P=e^{-\pi\Delta^2/2v}$.
(b) Integrate the Schrödinger equation with `solve_ivp` from $t=-T$ to $T$ ($T=100$) for $v=1$ and $\Delta=0.5,1,1.5$. First start in $|\uparrow\rangle$ and measure $|\langle\uparrow|\psi(T)\rangle|^2$; then start in the instantaneous adiabatic state that coincides with $|\uparrow\rangle$ at $-T$, and project on the adiabatic state that continues $|\uparrow\rangle$ at $+T$. Compare both with (a).
(c) Explain why the diabatic measurement deviates by $O(10^{-3})$ and does not improve with $T$, while the adiabatic measurement converges rapidly as $T$ grows.
