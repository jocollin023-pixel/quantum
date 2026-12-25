# Notebook Specifications (Stage 2)

Every notebook follows the standard 11-section structure (Learning Objectives → Physical Background → Mathematical
Formulation → Analytical Derivation → Numerical Methods → Comparison → Visualization → Physical Interpretation →
Exercises → Research Challenge → References). For each numerical method, Section 5 contains: mathematical
foundation, step-by-step derivation, discretization/matrix form, algorithm, advantages/limitations, Python
implementation, results and verification.

**Common requirements for all notebooks**
* Runs from a fresh kernel; explicit imports; no dependence on other notebooks or on `src/cqm` for core algorithms.
* Natural units in code ($\hbar = m = 1$ plus a system-specific length/energy scale), with at least one SI conversion via `scipy.constants`.
* A cell of **verification checks** (`assert` statements with tolerances) that fails loudly if results are wrong.
* Ordinary cells ≤ 30 s, advanced cells ≤ 2 min on 1–2 CPU cores, < 1 GB RAM.
* Optional `ipywidgets` cells wrapped in `try/except ImportError`; every result is also produced by plain code.
* Research challenges have three levels: **L1** guided reproduction, **L2** independent investigation, **L3** open research question.

Status legend: ✅ developed and validated · ⏳ specified, not yet developed

---

## Module 1 — Foundations of Computational Quantum Mechanics

### QM-00 Numerical Toolkit Primer *(optional, self-study)* ✅
* **Problem.** A refresher on the numerical ideas used all course, motivated by a single question: *how accurately can a computer represent a second derivative?*
* **Objectives.** Vectorize with NumPy; understand floating-point round-off and machine epsilon; derive finite-difference stencils from Taylor series; measure convergence order on log–log plots; know when to use dense, banded and sparse eigensolvers; time code and estimate memory.
* **Mathematics.** Taylor expansion, truncation vs. round-off error, optimal step size $h_\text{opt}\sim\epsilon^{1/4}$ for the central second difference, Hermitian eigenproblems, condition numbers.
* **Methods.** (1) Forward/central differences; (2) Richardson extrapolation; (3) `numpy.linalg.eigh`, `scipy.linalg.eigh_tridiagonal`, `scipy.sparse.linalg.eigsh`.
* **Visualizations.** Total error vs. $h$ (V-shaped curve); runtime vs. matrix size.
* **Verification.** Measured orders 1, 2, 4 match theory; eigenvalues of a test matrix agree between solvers to $10^{-10}$.
* **Exercises.** Derive the 5-point stencil; find $h_\text{opt}$ experimentally; vectorize a loop and time it.
* **Challenge.** L2: compare float32 vs. float64 error floors.
* **References.** Newman ch. 5; LeVeque ch. 1; Trefethen & Bau lectures 24–27.

### QM-01 Particle in an Infinite Square Well ✅
* **Problem.** Particle of mass $m$ confined to $0 < x < L$ by infinitely high walls; benchmark for every grid method in the course.
* **Objectives.** Derive the analytical spectrum and eigenfunctions; derive the 3-point FD Hamiltonian and its *exact* discrete spectrum; measure $O(h^2)$ convergence; derive a 4th-order stencil; improve accuracy by Richardson extrapolation; compare dense, tridiagonal and sparse eigensolvers.
* **Mathematics.** Separation of the TISE, Dirichlet BCs, quantization $E_n=n^2\pi^2\hbar^2/(2mL^2)$, normalization/orthogonality, $\langle x\rangle,\langle x^2\rangle,\langle p^2\rangle$, $\Delta x\Delta p$; Taylor error of the stencil; discrete sine eigenvectors; dispersion relation of the lattice Laplacian.
* **Methods.** (1) 3-point FD + dense `eigh`; (2) tridiagonal and sparse (shift-invert `eigsh`) solvers; (3) 5-point FD with odd-reflection boundary; (4) Richardson extrapolation.
* **Implementation.** `build_fd_hamiltonian`, `solve_*` functions, normalization by quadrature, sign convention, timing/memory comparison.
* **Visualizations.** Potential with energy levels and offset eigenfunctions; probability densities; analytical vs. numerical overlay; log–log convergence; relative error vs. $nh/L$ (lattice dispersion); interactive $N$, $n$ slider.
* **Verification.** Hermiticity; numerical eigenvalues equal the discrete closed form to ~$10^{-10}$ relative; observed orders ≈ 2 and ≈ 4; orthonormality; $\langle x^2\rangle$ vs. analytical; node count $n-1$.
* **Exercises.** Basic: zero-point energy, nodes; Guided: derive discrete eigenvalues; Programming: Neumann BCs; Investigation: error vs. quantum number; Independent: non-uniform grid.
* **Challenge.** L1 reproduce $O(h^2)$/$O(h^4)$; L2 how many states are accurate to 1 % for given $N$ (derive the $nh/L$ criterion); L3 the FD Hamiltonian as a tight-binding chain — relate the discrete dispersion to bands (preview of QM-08/ADV-01).
* **References.** Griffiths & Schroeter §2.2; Thijssen ch. 3; LeVeque ch. 2.

### QM-02 Finite Square Well ✅
* **Problem.** Well of depth $V_0$ and width $2a$: finite number of bound states plus a continuum.
* **Objectives.** Derive the even/odd transcendental equations $z\tan z=\sqrt{z_0^2-z^2}$, $-z\cot z=\sqrt{z_0^2-z^2}$ with $z_0=a\sqrt{2mV_0}/\hbar$; count bound states; implement FD, Numerov and shooting; handle an infinite domain by truncation.
* **Methods.** (1) Root finding (`brentq`) on transcendental equations — reference; (2) FD on a truncated domain (domain-size *and* grid convergence); (3) Numerov recursion (derivation, $O(h^6)$ local error); (4) shooting with node counting + bisection, matching at a classical turning point.
* **Visualizations.** Graphical solution of transcendental equations; bound states inside the well; evanescent tails; spurious "box" states from FD in the continuum.
* **Verification.** Number of bound states equals $\lceil 2z_0/\pi\rceil$; energies agree with `brentq` reference to $10^{-8}$; Numerov convergence order 4 (global).
* **Challenge.** L2 how domain truncation length must scale with $\kappa^{-1}$ near threshold; L3 behaviour of the last bound state as $V_0\to$ threshold.
* **References.** Griffiths & Schroeter §2.6; Thijssen ch. 3; Numerov (1924).

### QM-03 Quantum Harmonic Oscillator ✅
* **Problem.** $V=\tfrac12 m\omega^2x^2$; the canonical benchmark for basis methods.
* **Objectives.** Ladder-operator solution; Hermite functions via stable recursion; FD; basis-expansion matrix elements of $x$, $p$, $x^2$ from ladder operators; Gaussian variational method; convergence comparison.
* **Methods.** (1) Analytical (ladder operators, SymPy checks of $[a,a^\dagger]=1$); (2) FD; (3) diagonalize $H$ in a truncated *scaled* HO basis with frequency $\Omega\neq\omega$ (shows basis-size convergence and truncation artifacts of $x^2$ computed as $X\cdot X$); (4) variational Gaussian (exact for the ground state) and a two-parameter trial function for the first excited state.
* **Visualizations.** Wavefunctions over the potential; classical vs. quantum probability density for large $n$; convergence vs. $N$ for each method.
* **Verification.** $E_n=\hbar\omega(n+\tfrac12)$ to $10^{-10}$ (basis, $\Omega=\omega$); Hermite-function orthonormality; virial theorem $\langle T\rangle=\langle V\rangle$.
* **Challenge.** L2 optimal $\Omega$ for fixed $N$; L3 classical–quantum correspondence of probability densities.
* **References.** Griffiths & Schroeter §2.3; Sakurai §2.3.

### QM-04 Anharmonic Oscillator ✅
* **Problem.** $V=\tfrac12 x^2+\lambda x^4$ (and $\lambda x^3$, pure quartic).
* **Objectives.** Matrix elements of $x^4$ via ladder operators (banded structure); perturbation series to second order derived by hand and compared with diagonalization; divergence/asymptotic nature of the series.
* **Methods.** (1) HO-basis diagonalization with convergence in $N$; (2) Rayleigh–Schrödinger perturbation theory ($E_0=\tfrac12+\tfrac34\lambda-\tfrac{21}{8}\lambda^2+\dots$, derived); (3) FD cross-check; (4) higher-order coefficients obtained numerically by polynomial fitting at small $\lambda$.
* **Visualizations.** $E_n(\lambda)$ exact vs. 1st/2nd-order PT; level spacings vs. $n$ (WKB scaling $E_n\propto n^{4/3}$ for pure quartic).
* **Verification.** Exact diagonalization converged to $10^{-10}$ in $N$; small-$\lambda$ slope equals $3/4$; FD and basis agree.
* **Challenge.** L2 radius of practical validity of PT; L3 reproduce the growth of perturbation coefficients discussed by Bender & Wu (1969).
* **References.** Sakurai §5.1; Bender & Wu (1969).

### QM-05 Double-Well Potential ✅
* **Problem.** $V=V_0\,(x^2/a^2-1)^2$; tunneling between two minima.
* **Objectives.** Symmetric/antisymmetric eigenstates; tunneling splitting $\Delta E$; its exponential dependence on barrier height and separation; link to tunneling dynamics (preview of time dependence).
* **Methods.** (1) FD (sparse); (2) HO-basis expansion centred at $x=0$ (shows slow convergence for deep wells → method choice); (3) two-state model from localized states.
* **Visualizations.** Splitting vs. $V_0$ on a semi-log plot; localized combinations $(\psi_0\pm\psi_1)/\sqrt2$.
* **Verification.** Parity of eigenstates; FD/basis agreement; $\ln\Delta E$ linear in barrier action (compare with WKB estimate, revisited in AP-03).
* **Challenge.** L2 asymmetric double well (tilt) and localization; L3 tunneling time $\pi\hbar/\Delta E$ vs. barrier parameters.
* **References.** Griffiths & Schroeter ch. 9 (WKB; double-well problems); see also the AP-03 references.

### QM-06 Gaussian Potential *(optional)* ✅
* **Problem.** $V=-V_0\,e^{-x^2/(2\sigma^2)}$: smooth well with no closed-form spectrum.
* **Objectives.** Use cross-validation between independent methods as the verification strategy when no analytical solution exists; spectra as functions of $V_0$ and $\sigma$; bound-state thresholds.
* **Methods.** FD, Numerov, shooting; comparison against the square-well and harmonic limits.
* **Verification.** Three methods agree to $10^{-8}$; harmonic approximation $\omega=\sqrt{V_0/(m\sigma^2)}$ reproduces deep-well low levels; a 1D attractive well always has at least one bound state.
* **Challenge.** L2 number of bound states vs. $V_0\sigma^2$; L3 compare with WKB counting.
* **References.** Thijssen ch. 3; Griffiths & Schroeter §2.5–2.6.

### QM-07 Linear Potential *(optional)* ✅
* **Problem.** "Quantum bouncer": $V=Fx$ for $x>0$ with a hard wall at $x=0$.
* **Objectives.** Airy-function solution; $E_n=-a_n\,(\hbar^2F^2/2m)^{1/3}$ with Airy zeros $a_n$; numerical Airy functions from `scipy.special`.
* **Methods.** Analytical (Airy), Numerov, FD; WKB comparison for large $n$.
* **Visualizations.** Numerical vs. Airy wavefunctions; relative error vs. $n$.
* **Verification.** Agreement with `scipy.special.ai_zeros` to $10^{-8}$.
* **Challenge.** L2 SI estimate for neutrons in Earth's gravity; L3 accuracy of the WKB formula vs. $n$.
* **References.** Griffiths & Schroeter §9 (Airy functions).

### QM-08 Periodic Potential ✅
* **Problem.** Particle in a 1D periodic potential (cosine potential and Kronig–Penney).
* **Objectives.** Bloch theorem; Brillouin zone; plane-wave (central-equation) expansion; band gaps $\approx 2|V_G|$ in the weak-potential limit; tight-binding limit for deep potentials.
* **Methods.** (1) Plane-wave basis diagonalization at each $k$; (2) FD on one unit cell with Bloch (twisted) boundary conditions $\psi(x+a)=e^{ika}\psi(x)$; (3) Kronig–Penney transcendental dispersion as reference.
* **Visualizations.** Band structures (extended/reduced zone); gap vs. $V_0$; Bloch functions.
* **Verification.** Free-electron limit; first-order gap formula; plane-wave vs. Bloch-FD agreement; Kronig–Penney root comparison.
* **Challenge.** L2 effective mass at band edges; L3 crossover from nearly-free to tight-binding bands.
* **References.** Kronig & Penney (1931); Ashcroft & Mermin ch. 8–9 (optional).

---

## Module 2 — Time-Dependent Quantum Mechanics

### TD-01 Free Gaussian Wave Packet ✅
* **Problem.** Free evolution of a Gaussian wave packet.
* **Objectives.** Analytical evolution and spreading $\sigma(t)=\sigma_0\sqrt{1+(\hbar t/2m\sigma_0^2)^2}$; discrete Fourier transform conventions; FFT propagation as exact free evolution in a periodic box.
* **Methods.** (1) Analytical solution; (2) FFT momentum-space propagation; (3) comparison with explicit Euler (to show instability).
* **Visualizations.** $|\psi(x,t)|^2$ waterfall/animation; width vs. time; momentum distribution (time-independent).
* **Verification.** Norm conserved to $10^{-12}$; width matches analytical; $\langle p\rangle$ constant; periodic-wrap artifacts identified.
* **Challenge.** L2 aliasing and the Nyquist condition; L3 chirp and the phase-space (Wigner) picture.
* **References.** Griffiths & Schroeter §2.4; Newman ch. 9.

### TD-02 Wave Packet in a Harmonic Oscillator ✅
* **Problem.** Displaced and squeezed Gaussians in a harmonic trap.
* **Objectives.** Eigenstate expansion; matrix exponential `expm` vs. eigen-decomposition; coherent states (Poisson statistics, classical motion of $\langle x\rangle$); breathing of squeezed states.
* **Methods.** (1) Eigenbasis expansion; (2) `scipy.linalg.expm` and `expm_multiply`; (3) split-operator (link to TD-03).
* **Verification.** Ehrenfest equations; period $2\pi/\omega$; unitarity.
* **Challenge.** L3 dynamics in the anharmonic oscillator (dephasing and revivals).
* **References.** Sakurai §2.3; Moler & Van Loan (2003).

### TD-03 Quantum Barrier Scattering ✅
* **Problem.** Gaussian wave packet incident on a rectangular (and smooth) barrier.
* **Objectives.** Derive and implement split-operator FFT ($O(\Delta t^2)$ Strang splitting) and Crank–Nicolson (unitary, unconditionally stable); compute $R$ and $T$ from final probabilities; time-step convergence.
* **Methods.** Split-operator; Crank–Nicolson with banded solver (`solve_banded`); absorbing boundaries (complex absorbing potential, optional).
* **Verification.** Norm conservation; $R+T=1$; $T$ matches the momentum-averaged stationary $T(E)$ (computed in-notebook from the analytical formula); order-2 convergence in $\Delta t$.
* **Challenge.** L2 packet energy below vs. above the barrier; L3 tunneling time debate (phase time vs. dwell time).
* **References.** Feit, Fleck & Steiger (1982); Crank & Nicolson (1947).

### TD-04 Double-Barrier Tunneling ✅
* **Problem.** Resonant transmission through two rectangular barriers.
* **Objectives.** Transfer matrices for piecewise-constant potentials (derived from continuity of $\psi,\psi'$); resonance conditions; quasi-bound states and their lifetimes in the time domain.
* **Methods.** (1) Transfer matrix $T(E)$; (2) wave-packet propagation (Crank–Nicolson); (3) decay of probability inside the well vs. resonance width.
* **Verification.** $|r|^2+|t|^2=1$; peaks at quasi-bound energies; decay rate $\Gamma/\hbar$ consistent with resonance width.
* **Challenge.** L2 narrow vs. broad packets; L3 compare with Tsu & Esaki (1973) qualitative I–V picture.
* **References.** Tsu & Esaki (1973); Griffiths & Schroeter problem set on transfer matrices.

### TD-05 Quantum Quench *(optional)* ✅
* **Problem.** Sudden change of the Hamiltonian: infinite well width doubled; HO frequency quench.
* **Objectives.** Sudden approximation; overlap integrals; time evolution in the new eigenbasis; quantum revivals with period $T_\text{rev}=4mL^2/(\pi\hbar)$.
* **Methods.** Overlaps (analytical + quadrature), eigen-expansion, Crank–Nicolson cross-check.
* **Verification.** $\sum_n|c_n|^2=1$; energy after quench equals $\langle\psi_0|H_1|\psi_0\rangle$ and is conserved; revival observed at the predicted time.
* **Challenge.** L3 quantum carpets; Loschmidt echo.
* **References.** Griffiths & Schroeter problems on the sudden expansion.

### TD-06 Driven Two-Level Quantum System ✅
* **Problem.** Two-level atom driven by $H(t)=\tfrac{\hbar\omega_0}{2}\sigma_z+\hbar\Omega\cos(\omega t)\sigma_x$.
* **Objectives.** Rotating-wave approximation and the Rabi formula $P=\frac{\Omega^2}{\Omega^2+\Delta^2}\sin^2(\tfrac12\sqrt{\Omega^2+\Delta^2}\,t)$; numerical ODE integration of the full Hamiltonian; validity of RWA.
* **Methods.** (1) Analytical RWA; (2) piecewise matrix exponential; (3) `solve_ivp` (RK45/DOP853) with tolerance study.
* **Verification.** Unitarity; RWA agreement for $\Omega\ll\omega_0$; Bloch–Siegert-type deviation at strong drive.
* **Challenge.** L2 π-pulses and Ramsey fringes; L3 Landau–Zener sweeps.
* **References.** Sakurai §5.5; Griffiths & Schroeter §11.

---

## Module 3 — Three-Dimensional Quantum Mechanics

### 3D-01 Particle in a Three-Dimensional Box ✅
* **Objectives.** Separation of variables; degeneracies (cube vs. rectangular box, accidental degeneracies); Kronecker-sum construction of the 3D FD Hamiltonian $H=H_x\oplus H_y\oplus H_z$ (sparse).
* **Methods.** Analytical, sparse Kronecker-sum diagonalization, separable 1D solution reuse (cost comparison).
* **Verification.** Degeneracy pattern; isosurface/slice densities; agreement with analytical energies.
* **Challenge.** L2 Weyl's law for the counting function $N(E)$; L3 breaking degeneracy by deformation.

### 3D-02 Spherical Potential Well ✅
* **Objectives.** Radial equation for $u(r)=rR(r)$ with centrifugal term; infinite well energies from zeros of $j_\ell$; finite well matching with $h_\ell$.
* **Methods.** FD on $u(r)$ with $u(0)=0$; Numerov; shooting.
* **Verification.** Agreement with spherical Bessel zeros (`scipy.special.spherical_jn` + root finding); $\ell$-ordering of levels.
* **Challenge.** L3 shell structure / "magic numbers" in a finite spherical well.

### 3D-03 Hydrogen Atom ✅
* **Objectives.** Analytical hydrogenic solution ($E_n=-\tfrac{1}{2n^2}$ Ha), $\ell$-degeneracy; Numerov on a logarithmic grid; Gaussian basis set with overlap matrix (generalized eigenproblem `eigh(H,S)`).
* **Verification.** $E_{1s}$ to $10^{-8}$ Ha (Numerov); variational upper bound property of the Gaussian basis; radial densities and $\langle r\rangle=\tfrac12[3n^2-\ell(\ell+1)]$.
* **Challenge.** L2 even-tempered basis optimization; L3 screened Coulomb (Yukawa) potential and the disappearance of bound states.

### 3D-04 Stark Effect ⏳
* **Objectives.** Linear Stark effect in $n=2$ (degenerate PT, splitting $\pm3eaF$), quadratic Stark effect of the ground state (polarizability $\alpha=\tfrac92 a_0^3$ in atomic units $4\pi\epsilon_0=1$); exact diagonalization in a truncated basis.
* **Verification.** Small-field agreement with PT; selection rules $\Delta\ell=\pm1$, $\Delta m=0$ visible in the matrix.
* **Challenge.** L3 field ionization: why the basis-truncated problem hides it.

### 3D-05 Zeeman Effect *(taught after SP-02)* ⏳
* **Objectives.** Orbital (normal) and spin (anomalous) Zeeman effect; fine structure in the $n=2$ manifold; Landé $g_J$; weak-field (coupled basis) vs. strong-field (Paschen–Back) regimes via exact diagonalization of $H_\text{FS}+H_Z$ in the 8-dimensional $n=2$ space.
* **Verification.** Weak-field slopes $g_J m_J\mu_B$; strong-field slopes $(m_\ell+2m_s)\mu_B$; trace and degeneracy checks.
* **Challenge.** L2 Breit–Rabi-type crossover; L3 hyperfine Zeeman effect of the hydrogen ground state.

---

## Module 4 — Spin and Angular Momentum

### SP-01 Spin-1/2 in a Magnetic Field ⏳
* **Objectives.** Pauli algebra (SymPy-verified); $U(t)=\exp(-iHt/\hbar)$ closed form vs. `expm`; Larmor precession; Bloch-sphere representation; time-dependent fields (magnetic resonance).
* **Verification.** Unitarity; $|\vec r|=1$ for pure states; precession frequency $\gamma B$.
* **Challenge.** L2 spin echo; L3 adiabatic following.

### SP-02 Addition of Angular Momentum ⏳
* **Objectives.** Tensor products with `np.kron`; build $\vec J=\vec J_1\otimes 1+1\otimes\vec J_2$; numerical diagonalization of $J^2,J_z$; Clebsch–Gordan coefficients numerically (with phase convention fixing) vs. `sympy.physics.quantum.cg`.
* **Verification.** Multiplets $j=|j_1-j_2|,\dots,j_1+j_2$; CG orthogonality; SymPy agreement to $10^{-12}$.
* **Challenge.** L3 three spins and recoupling (6j symbols).

### SP-03 Spin-1 Quantum System *(optional)* ⏳
* **Objectives.** Spin-1 matrices from ladder operators; single-ion anisotropy $DS_z^2$; dynamics and comparison with spin-1/2 (no Bloch-sphere for general states; quadrupolar moments).
* **Verification.** Commutation relations; $S^2=2\hbar^2$.
* **Challenge.** L3 spin-1 as two symmetrized spin-1/2s.

---

## Module 5 — Approximation Methods

### AP-01 Variational Method ⏳
* **Objectives.** Proof of the variational principle; parametric trial functions with SymPy expectation values; numerical quadrature; `scipy.optimize`; linear variation (Rayleigh–Ritz) and the Hylleraas–Undheim/MacDonald interleaving theorem; helium ground state with screened charge $Z_\text{eff}=27/16$.
* **Verification.** Upper-bound property; helium estimate $-(27/16)^2$ Ha compared with the accepted ground-state energy (cited).
* **Challenge.** L3 multi-parameter trial functions for helium.

### AP-02 Perturbation Theory ⏳
* **Objectives.** Non-degenerate and degenerate PT to second order in matrix form; comparison with exact diagonalization; validity criterion $|V_{mn}|\ll|E_m-E_n|$.
* **Verification.** Error scaling $O(\lambda^3)$ for 2nd-order energies.
* **Challenge.** L3 Brillouin–Wigner vs. Rayleigh–Schrödinger.

### AP-03 WKB Approximation ⏳
* **Objectives.** Derivation from $\hbar$ expansion; connection formulas; Bohr–Sommerfeld quantization with Maslov index; tunneling probability $e^{-2\int\kappa\,dx}$; double-well splitting estimate.
* **Verification.** Exact for HO energies; error decreasing with $n$ for other potentials; compare with FD from in-notebook computation.
* **Challenge.** L3 quantization with hard walls (Maslov index changes).

---

## Module 6 — Quantum Scattering

### SC-01 Potential Step and Barrier Scattering ⏳
* **Objectives.** Analytical $R,T$; probability current; numerical integration of the TISE from the transmitted side for arbitrary potentials; transfer matrices for arbitrary potentials by slicing.
* **Verification.** $R+T=1$; analytical agreement; reciprocity.
* **Challenge.** L2 smooth (Eckart/Woods–Saxon) barriers; L3 reflectionless potentials.

### SC-02 Resonant Tunneling ⏳
* **Objectives.** S-matrix, unitarity; resonance positions/widths; Breit–Wigner fit; relation to quasi-bound states.
* **Verification.** $S^\dagger S=1$; fitted widths vs. TD-04 decay rates (recomputed in-notebook).
* **Challenge.** L3 superlattices and miniband formation.

### SC-03 Central-Potential Scattering ⏳
* **Objectives.** Partial waves; phase shifts from Numerov integration matched to $j_\ell,n_\ell$; cross sections; optical theorem; hard-sphere and square-well benchmarks; Levinson's theorem.
* **Verification.** Hard-sphere $\tan\delta_\ell=j_\ell(ka)/n_\ell(ka)$; low-energy $\sigma\to4\pi a^2$; optical theorem.
* **Challenge.** L3 Ramsauer–Townsend effect.

---

## Module 7 — Advanced Quantum Models

### ADV-01 Anderson Localization ⏳
* **Objectives.** Tight-binding chain with on-site disorder $W$; sparse diagonalization; inverse participation ratio; Lyapunov exponent via transfer matrices; ensemble averaging with fixed seeds.
* **Verification.** Clean limit band $E=-2t\cos k$; IPR scaling $\sim1/N$ (extended) vs. $N$-independent (localized); weak-disorder localization length compared with the perturbative result.
* **Challenge.** L3 correlated disorder or the Aubry–André model.

### ADV-02 Su–Schrieffer–Heeger Model ⏳
* **Objectives.** Bloch Hamiltonian $d(k)$; chiral symmetry; winding number; zero-energy edge states in open chains; phase transition at $v=w$.
* **Verification.** Winding number 0/1; edge-state count; gap closing.
* **Challenge.** L3 disorder robustness of edge states.

### ADV-03 Berry Phase ⏳
* **Objectives.** Berry connection; gauge invariance; discrete (Wilson-loop) Berry phase; spin-1/2 in a rotating field (phase $=-\Omega/2$, half the solid angle); Zak phase of the SSH model.
* **Verification.** Gauge-invariant discrete formula converges; solid-angle result.

### ADV-04 Chern Insulator ⏳
* **Objectives.** Two-band lattice model (Qi–Wu–Zhang); Berry curvature; Chern number via the Fukui–Hatsugai–Suzuki method; phase diagram vs. mass parameter; chiral edge states in a ribbon.
* **Verification.** Integer Chern numbers on coarse grids; transitions at gap closings.

### ADV-05 Transverse-Field Ising Model ⏳
* **Objectives.** Many-body Hilbert space; sparse Hamiltonian from Kronecker products; exact diagonalization up to ~14–16 spins; magnetization, gap, fidelity susceptibility; finite-size scaling near $h/J=1$; comparison with the exact free-fermion (Jordan–Wigner) spectrum computed in-notebook.
* **Verification.** ED vs. free-fermion ground energy to $10^{-10}$ (periodic BC, correct parity sector).
* **Challenge.** L3 data collapse with critical exponents.

### ADV-06 Heisenberg Spin Chain ⏳
* **Objectives.** $S^z_\text{tot}$ symmetry blocks; sparse Lanczos (`eigsh`); spin–spin correlations; energy per site vs. $N$ extrapolated towards the Bethe-ansatz value $\tfrac14-\ln2$.
* **Verification.** Block vs. full ED agreement; singlet ground state for even $N$.
* **Challenge.** L3 Haldane gap (spin-1 chain) comparison.

---

## Module 8 — Entanglement, Open Systems and Research Applications

### ADV-08 Quantum Entanglement *(taught before ADV-07)* ⏳
* **Objectives.** Pure vs. mixed states; partial trace (reshape/`einsum` implementation); von Neumann entropy; Schmidt decomposition via SVD; concurrence; PPT criterion on Werner states; ground-state entanglement in TFIM/Heisenberg chains.
* **Verification.** Bell-state entropy $\ln2$; Werner state separable for $p\le1/3$; SVD vs. partial-trace entropies identical.
* **Challenge.** L3 entanglement entropy scaling at criticality (Calabrese–Cardy).

### ADV-07 Open Quantum Systems ⏳
* **Objectives.** Lindblad (GKSL) master equation; amplitude damping and dephasing; $T_1$, $T_2$; vectorized Liouvillian superoperator; `solve_ivp` vs. Liouvillian exponential; optional QuTiP cross-check.
* **Verification.** Trace preservation; positivity; analytical decay curves; steady state from null space of the Liouvillian.
* **Challenge.** L3 driven–dissipative steady states and Mollow-triplet-like spectra.

### Research projects (weeks 11–16)
Templates are provided in `research_projects/`: proposal (hypothesis, method, validation plan), progress report, and final report (with references).
