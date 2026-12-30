# Instructor Guide

## Course design at a glance

* 36 problem-centred notebooks plus 1 optional primer, all developed and validated, in 8 modules over 16 weeks ([weekly schedule](../syllabus/weekly_schedule.md)).
* Each notebook is self-contained and validated from a fresh kernel (`pytest -m notebooks`).
* Methods recur across notebooks in a deliberate spiral (see the methods coverage matrix in [course_overview.md](../syllabus/course_overview.md#6-methods-coverage-matrix)).

## Using a notebook in class

| Phase | Suggested use |
|---|---|
| Lecture (90 min) | Sections 2–4 on the board; show 1–2 key figures from Section 7. |
| Lab (2 h) | Students run Section 5, do the numbered experiments of the interactive laboratory (Section 7) in pairs, and work through one numerical-investigation exercise. |
| Discussion (20 min) | The real-world problem at the end of Section 8: which approximation limits the answer, and how could it be tested? The [list of all laboratories and problems](labs_and_real_problems.md) helps with the choice. |
| Homework | Guided mathematical + programming exercises; one Level-1 or Level-2 research challenge per module. |

## Shortened course

QM-06, QM-07, TD-05 and SP-03 are marked optional; skipping them does not break later notebooks.

## Notes per notebook

### QM-01 Infinite square well
* **Key idea to emphasize:** the FD spectrum is known *exactly* ($E_n^{(N)} = \frac{2\hbar^2}{mh^2}\sin^2\frac{k_nh}{2}$), so all numerical errors can be predicted. Students often find it surprising that the eigenvectors are exact samples of the continuum solution. Stress that this is special to the box.
* **Common misconceptions:** "more grid points always means more accuracy" (§5.3 and §6 show the round-off floor); "a banded solver is always cheap" (the `eig_banded` warning in §5.4.4).
* **Timing:** whole notebook ≈ 20–30 s on a laptop; the solver timing cell is the slowest (≈ 8 s).
* **Exercise 8 (Neumann BCs)** is a good assessed task: it requires a ghost-point derivation and the symmetrization question has a non-trivial answer (scale the boundary rows by 1/2, equivalent to a trapezoidal inner product).
* **Research challenge L3** connects directly to QM-08 and ADV-01; it works well as a short project for strong students.

### QM-00 Numerical toolkit primer *(optional, self-study)*
* **Key idea:** truncation and round-off errors compete. The optimal step for a second derivative is $h\sim\epsilon^{1/4}$, and the best achievable error is $\sim\sqrt\epsilon$.
* **Pitfall:** students read "smaller $h$ is always better" from textbooks; the error-vs-$h$ plot in this notebook is the antidote. Assign it before week 1 to students without a numerics background.

### QM-02 Finite square well
* **Key idea:** the order of a method depends on the smoothness of $V$. A naive grid gives first order at the jump; using the cell average $V(\pm a)=-V_0/2$ with the jump on a node restores second order. Numerov drops from 4 to lower order unless the discontinuity is treated.
* **Pitfall:** truncation of the domain. The error $\sim e^{-2\kappa X}$ is verified in the notebook, and weakly bound states need a much larger box.
* **Good assessed task:** PS1 Problem 2.

### QM-03 Harmonic oscillator
* **Key idea:** three routes (FD, Hermite basis, variational) with three different error behaviours: algebraic, exponential and upper-bound.
* **Pitfall:** computing $x^2$ as `X @ X` in a truncated basis violates the variational bound. This is checked in the notebook and revisited in PS1 Problem 3.

### QM-04 Anharmonic oscillator
* **Key idea:** perturbation series are asymptotic. The Rayleigh–Schrödinger coefficients match Bender–Wu, grow factorially, and optimal truncation gives an error $\sim e^{-1/(3\lambda)}$.
* **Pitfall:** "more orders = more accurate". Let students find the optimal order themselves for $\lambda=0.1$.

### QM-05 Double well
* **Key idea:** tunnelling splitting $\propto e^{-S_0/\hbar}$. The Herring formula is verified within 5 %, and the two-level reduction reproduces the dynamics.
* **Pitfall:** splittings below the round-off floor. The notebook checks that the computed $\Delta E$ is resolvable; ask students what happens for wider wells.

### QM-06 Gaussian potential *(optional)*
* **Key idea:** limits as validation. The weak-binding limit (second order in the depth) and the harmonic limit bracket the numerics.
* **Use:** a short lab on cross-validating FD and Numerov, and on domain independence.

### QM-07 Linear potential *(optional)*
* **Key idea:** a problem with a closed-form solution (Airy zeros) that still teaches error analysis: the FD error coefficient $-mh^2E^2/30$ is derived and confirmed, and the WKB error constants are checked.
* **Highlights:** collapse and revival, and the classical period from the level spacing. These make good class demonstrations.

### QM-08 Periodic potential
* **Key idea:** plane waves converge super-exponentially for a smooth (cosine) potential but only algebraically ($M^{-3}$) for Kronig–Penney. Smoothness controls spectral convergence.
* **Pitfall:** confusing the extended and reduced zone schemes. Check that students can verify $E(k)=E(-k)=E(k+G)$ themselves.

### TD-01 Free Gaussian packet
* **Key idea:** FFT propagation is exact for free motion. Every remaining error is either wrap-around (an image sum, verified) or time stepping.
* **Pitfall:** explicit Euler's norm growth and RK4's stability limit are predicted analytically. Students should derive $\delta t_\text{crit}$ before running.

### TD-02 Packet in a harmonic oscillator
* **Key idea:** coherent states move classically, while squeezed states breathe. The zero-point phase gives $\psi(T)=-\psi(0)$.
* **Pitfall:** split-operator schemes conserve the norm but shift the frequency, to $(2/\delta t)\arcsin(\delta t/2)$. Norm conservation is not accuracy.

### TD-03 Barrier scattering
* **Key idea:** the transmission of a packet equals the momentum average of the stationary $T(k)$. Time-dependent and stationary pictures agree to $10^{-7}$ after Richardson extrapolation.
* **Timing:** the slowest notebook in the course (about 30 s), still within the limit.

### TD-04 Double-barrier tunnelling
* **Key idea:** a resonance is a pole of the transfer matrix. Its width equals the Lorentzian FWHM and the decay rate of a trapped state (agreement within 1 %, independent of the absorbing potential).
* **Links:** SC-02 recomputes the decay rate with the S-matrix.

### TD-05 Quantum quench *(optional)*
* **Key idea:** exact revivals at $T_\text{rev}$ and mirror revivals at $T_\text{rev}/2$ follow from the quadratic spectrum. The overlaps are computed symbolically and numerically.
* **Pitfall:** completeness sums converge slowly ($N=4000$ terms). Discuss why energy conservation is a sharper test than the norm.

### TD-06 Driven two-level system
* **Key idea:** midpoint (order 2) vs Magnus (order 4) propagators. The rotating-wave error scales linearly in $\Omega/\omega_0$, and the Bloch–Siegert coefficient $\frac14$ is extracted.
* **Pitfall:** `solve_ivp` at loose tolerance loses the norm, which the notebook demonstrates. Always set `rtol`/`atol` deliberately.

### 3D-01 Particle in a 3D box
* **Key idea:** symmetric and accidental degeneracies. On the grid the accidental pair $(1,1,5)/(3,3,3)$ splits by $16\pi^4h^2$, while symmetry multiplets stay exact.
* **Extension:** level statistics (Poisson for a generic box) are a good bridge to quantum chaos; see PS4 Problem 1 for Weyl's law.

### 3D-02 Spherical well
* **Key idea:** the radial equation and its centrifugal barrier. Numerov loses an order for $l=1$ unless the start-up is fixed (order 3 raw, order 4 fixed).
* **Physics hook:** shell closures 2, 8, 18, 20, 34, 40 (nuclear and cluster magic numbers).

### 3D-03 Hydrogen atom
* **Key idea:** a logarithmic grid handles the Coulomb singularity: Numerov gives $E_{1s}$ to $10^{-8}$ Ha at order 4. Gaussian bases converge slowly for $s$ states because of the cusp.
* **Pitfall:** a uniform grid gives only about $10^{-5}$ relative accuracy for 1s (PS4 Problem 2). Ask students to explain why.

### 3D-04 Stark effect
* **Key idea:** the polarizability $\alpha=\frac92$ by three independent routes (SymPy Dalgarno–Lewis, grid Dalgarno–Lewis, exact diagonalization). Bound states supply only 81 % of $\alpha$; the rest is continuum.
* **Assessed task:** PS4 Problem 3 asks students to reproduce the grid route.

### 3D-05 Zeeman effect *(taught after SP-02)*
* **Key idea:** the crossover from $g_Jm_J$ (weak field) to Paschen–Back (strong field) in one Hamiltonian. Stretched states remain exactly linear in $B$.
* **Pitfall:** students forget the trace is field-independent (a sum rule checked in the notebook).

### SP-01 Spin-1/2 in a magnetic field
* **Key idea:** the closed-form exponential of $\mathbf n\cdot\boldsymbol\sigma$ matches `expm` to $10^{-13}$, and quantum precession reproduces the classical gyroscope.
* **Lab idea:** the tomography section (shot noise) is a natural place to discuss statistical errors.

### SP-02 Addition of angular momentum
* **Key idea:** Clebsch–Gordan coefficients from diagonalizing $\mathbf J^2$ agree with SymPy to $10^{-12}$, together with orthogonality, symmetry and phase conventions (Condon–Shortley).
* **Pitfall:** the sign conventions of CG coefficients. Insist that students check against a reference table.

### SP-03 Spin-1 *(optional)*
* **Key idea:** $R(2\pi)=+1$ for integer spin. The NV-centre Hamiltonian shows zero-field splitting, anticrossings and quadrupole moments that spin-1/2 cannot have.

### AP-01 Variational method
* **Key idea:** upper bounds and Hylleraas–Undheim–MacDonald interleaving. Helium with $Z_\text{eff}=\frac{27}{16}$ gives $E=-(27/16)^2$, above the accepted value as required.
* **Pitfall:** a Monte Carlo estimate of $\langle1/r_{12}\rangle$ needs an error bar, which is checked in the notebook.

### AP-02 Perturbation theory
* **Key idea:** error scaling $O(\lambda^{n+1})$ at order $n$ must be *measured* in a window where higher orders do not contaminate it ($\lambda\sim10^{-4}$–$10^{-3}$). The two-level series converges only below $\lambda_c=\Delta/2v$.
* **Pitfall:** fitting slopes over too wide a $\lambda$ range gives wrong orders. Let students find the window themselves.

### AP-03 WKB approximation
* **Key idea:** WKB is exact for the harmonic oscillator and Morse potentials. For quartic and linear potentials the error falls like $n^{-2}$. The Kemble formula fixes barrier transmission near the top.
* **Assessed task:** PS5 Problem 2.

### SC-01 Step and barrier scattering
* **Key idea:** Numerov is order 4 on a smooth step but order 3 on a rectangular barrier, unless the jump sits on a node with the mean value. Transfer-matrix slicing conserves flux exactly.
* **Pitfall:** `r < a` is False at $r=a$; the potential at the jump must be set explicitly.

### SC-02 Resonant tunnelling
* **Key idea:** S-matrix unitarity and reciprocity. The Breit–Wigner fit, the Wigner–Smith delay and the decay rate all agree with the pole. Partial widths explain why asymmetric structures have $T_\text{max}<1$.
* **Application:** the resonant-tunnelling diode with negative differential resistance in the predicted voltage window.

### SC-03 Central-potential scattering
* **Key idea:** phase shifts from Numerov and from the variable-phase method agree. Levinson's theorem counts bound states, and the optical theorem holds to $10^{-13}$.
* **Pitfall:** the hard sphere's high-energy limit is $2\pi a^2$, not $\pi a^2$ (shadow scattering). Ask students to explain the factor 2.

### ADV-01 Anderson localization
* **Key idea:** the Lyapunov exponent from transfer matrices equals the decay rate of eigenstates. At $E=1$ it agrees with perturbation theory; at $E=0$ it shows the Kappus–Wegner anomaly (factor 0.9139).
* **Pitfall:** the initial transient biases short transfer-matrix runs (PS6 Problem 1 makes students discover this).

### ADV-02 SSH model
* **Key idea:** bulk–boundary correspondence: $2\nu$ zero modes for the winding number $\nu$. The edge state is exactly $(-v/w)^{n-1}$, and it is robust to chiral disorder but not to on-site disorder.
* **Assessed task:** PS6 Problem 2 (the prefactor of the edge splitting).

### ADV-03 Berry phase
* **Key idea:** the discrete Wilson loop is gauge invariant and converges as $M^{-2}$. Slow real-time evolution approaches the Berry phase with $1/T$ corrections.
* **Links:** the Zak phase ties back to ADV-02, and the Chern number on the sphere to ADV-04.

### ADV-04 Chern insulator
* **Key idea:** Fukui–Hatsugai–Suzuki gives exact integers on grids with $N\ge4$. The Chern number jumps only at gap closings $u=-2,0,2$. Ribbon spectra show one chiral edge mode per edge.
* **Pitfall:** sign conventions (band, orientation) change the sign of $C$. Require students to state their convention.

### ADV-05 Transverse-field Ising chain
* **Key idea:** ED and the free-fermion solution agree to $10^{-10}$ *in the correct parity sector* (NS/R boundary conditions). Finite-size signatures (gap, Binder cumulant, fidelity susceptibility) locate $h=J$.
* **Pitfall:** comparing ED with the wrong fermion sector gives $O(1/N)$ discrepancies.

### ADV-06 Heisenberg chain
* **Key idea:** $S^z$ blocks and Lanczos reach $N=20$. $E_0/N$ extrapolates to $\frac14-\ln2$ within $1.5\times10^{-6}$. Exact theorems (singlet, Marshall sign, Lieb–Mattis) serve as unit tests.
* **Pitfall:** $N\Delta_N$ approaches $\pi^2/2$ only logarithmically; naive extrapolation fails (research challenge L2).

### ADV-08 Quantum entanglement *(taught before ADV-07)*
* **Key idea:** a partial trace written three ways, Schmidt decomposition by SVD, PPT and concurrence agreeing on 5000 random two-qubit states, and the central charge from Calabrese–Cardy fits ($c=0.501$ for the Ising chain, $1.018$ for the Heisenberg chain).
* **Pitfall:** index ordering in multi-qubit reshapes (Kronecker order vs bit order). The notebook states the convention explicitly; insist students do too.

### ADV-07 Open quantum systems
* **Key idea:** the vectorized Liouvillian makes open-system dynamics linear algebra. Its spectrum is $\{0,-1/T_1,-1/T_2\pm i\omega_0\}$, steady states are null vectors, and two-time correlations follow from the quantum regression theorem ($g^{(2)}(0)=0$).
* **Pitfall:** row- vs column-stacking conventions in $\operatorname{vec}$. The notebook tests the identity directly. Quantum trajectories need statistical error bars (z-scores are checked).

## Problem sets and solutions

Six problem sets accompany the schedule (weeks 2, 4, 6, 9, 12 and 14): [exercises/problems/](../exercises/problems/). Each has four problems that mix derivation, implementation, convergence analysis and interpretation.

Worked solutions are in [exercises/solutions/](../exercises/solutions/) (**instructors only**). Every Python block in them ends with `assert` statements, and `pytest tests/test_solutions.py` executes all of them (about 25 s). If you change a problem, change the solution and rerun the test. Several solutions contain deliberate teaching points that students tend to miss:

* the truncated-basis $X^4$ artefact (PS1 P3);
* diabatic vs adiabatic measurement in Landau–Zener (PS3 P4);
* the initial-transient bias in Lyapunov exponents (PS6 P1).

Exercises *inside* the notebooks (Section 9) and the research challenges (Section 10) are intentionally open-ended and have no official solutions. Level-3 challenges are the recommended seeds for research projects ([research_projects/](../research_projects/README.md)).

## Grading guidance for notebook submissions

| Criterion | What to look for |
|---|---|
| Runs from a fresh kernel | *Restart & Run All* works; no hidden state |
| Verification | normalization, symmetry, conservation laws and known limits checked numerically, not by eye |
| Convergence | an error-vs-parameter study showing the asymptotic order, not a single "converged" run |
| Interpretation | numbers connected to physics; uncertainties stated |
| Presentation | labelled axes with units; concise text |

## Validation workflow when editing a notebook

1. Edit the notebook.
2. *Restart & Run All* and check that the final cell prints **ALL CHECKS PASSED**.
3. Run `pytest -m notebooks -k <ID>` to execute it in a clean kernel and check the runtime limit.
4. If a numerical result changes, update the corresponding text in Sections 5–8.
