# Learning Objectives

## Course-level objectives

By the end of the course, students will be able to:

1. **Formulate** a quantum mechanical problem precisely: Hamiltonian, boundary conditions, symmetries, relevant observables and natural units.
2. **Derive** analytical solutions or controlled approximations where they exist, and use them as benchmarks.
3. **Transform** a continuous quantum problem into a numerical one (discretization, basis truncation, time stepping), deriving the resulting matrix or recursion and its error terms.
4. **Implement** these methods in clean, vectorized, documented Python using NumPy, SciPy, Matplotlib and SymPy.
5. **Verify** numerical results through normalization, Hermiticity, unitarity, conservation laws, analytical limits and convergence studies.
6. **Compare** methods quantitatively by accuracy, convergence order, stability, cost and scalability, and choose an appropriate method for a new problem.
7. **Interpret** numerical results physically, explaining *why* the quantum system behaves as it does.
8. **Investigate** open-ended questions: formulate a hypothesis, design a numerical experiment, analyse the results and relate them to the published literature.

## Module-level objectives

### Module 1 – Foundations of Computational QM (weeks 1–4)
* Derive the second- and fourth-order finite-difference Hamiltonians and their truncation errors; measure convergence order numerically.
* Implement Numerov integration and the shooting method; explain node counting and eigenvalue bracketing.
* Construct Hamiltonian matrices in a truncated basis (harmonic oscillator, plane waves) and analyse basis-size convergence.
* Apply variational and perturbative approximations to oscillators and compare them with exact diagonalization.
* Explain tunneling splittings, the dependence of bound states on potential parameters, and band formation in periodic potentials (Bloch theorem).
* Use dense, banded and sparse eigensolvers appropriately.

### Module 2 – Time-Dependent QM (weeks 5–6)
* Solve the time-dependent Schrödinger equation via eigenstate expansion, matrix exponentials, FFT, split-operator and Crank–Nicolson methods.
* Prove and verify numerically the unitarity (norm conservation) of each propagator, and analyse time-step errors.
* Compute reflection/transmission probabilities from wave-packet dynamics and from stationary transfer matrices, and reconcile the two.
* Analyse coherent states, quench dynamics and Rabi oscillations.

### Module 3 – Three-Dimensional QM (weeks 7–9)
* Separate variables in Cartesian and spherical coordinates; reduce to radial equations with effective potentials.
* Solve the hydrogen radial problem analytically and numerically (Numerov, basis expansion).
* Use degenerate and non-degenerate perturbation theory and exact diagonalization for Stark and Zeeman splittings; identify weak- and strong-field regimes.

### Module 4 – Spin and Angular Momentum (week 9)
* Build spin operators for spin-1/2 and spin-1, construct tensor-product spaces, and diagonalize total angular momentum numerically.
* Compute Clebsch–Gordan coefficients numerically and verify them against tabulated or symbolic values.
* Simulate spin precession and visualize it on the Bloch sphere.

### Module 5 – Approximation Methods (weeks 10–11)
* Prove the variational principle and implement parametric and linear (Rayleigh–Ritz) variational methods with SciPy optimization.
* Compute perturbative corrections to second order, assess their validity, and compare with exact diagonalization.
* Derive WKB quantization and tunneling formulas, evaluate them by quadrature, and identify where they fail.

### Module 6 – Quantum Scattering (week 12)
* Compute reflection/transmission coefficients for arbitrary 1D potentials by numerical integration and transfer matrices, verifying flux conservation.
* Construct S-matrices and characterize resonances (position, width, Breit–Wigner shape).
* Compute partial-wave phase shifts and cross sections for central potentials.

### Module 7 – Advanced Quantum Models (weeks 13–14)
* Construct tight-binding and spin-chain Hamiltonians as sparse matrices; use exact and sparse diagonalization.
* Quantify localization (inverse participation ratio, localization length) and topology (winding number, Berry phase, Chern number) numerically.
* Perform finite-size analyses of ground-state properties and correlation functions.

### Module 8 – Entanglement, Open Systems and Research (weeks 15–16)
* Work with density matrices, the partial trace and the von Neumann entropy; quantify entanglement in small spin systems.
* Derive and integrate the Lindblad master equation; analyse decoherence and dissipation.
* Carry out and report an independent computational research project.

Per-notebook learning objectives are listed in [notebook_specifications.md](notebook_specifications.md) and at the top of each notebook.
