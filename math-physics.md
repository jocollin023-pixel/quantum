# Project: Computational Mathematical Physics

## Role

Act as a senior scientific Python developer, computational physicist, numerical analyst, and university-level course designer.

Design and implement a comprehensive Computational Mathematical Physics course using Python and Jupyter notebooks.

The project is intended for intermediate undergraduate physics students. The course must teach students how to use numerical methods to solve mathematical problems arising in real physical systems.

The educational approach must emphasize numerical computation and practical physical applications. Mathematical foundations and analytical derivations should be explained briefly and clearly, while most of the teaching effort should focus on numerical algorithms, Python implementation, validation, visualization, and physical interpretation.

Do not create a traditional mathematics textbook with occasional Python examples. Build a practical computational learning environment.

---

## 1. Project objectives

Create a complete 16-week course containing eight modules and 40 independent core Jupyter notebooks.

Students should learn to:

- Understand the mathematical formulation of physical problems.
- Understand the fundamental idea behind numerical algorithms.
- Implement numerical methods using Python and NumPy.
- Use SciPy and other scientific Python libraries.
- Compare different numerical approaches to the same problem.
- Analyze numerical errors, convergence, stability, and computational cost.
- Apply mathematical methods to real physical systems.
- Visualize and interpret computational results.
- Validate numerical solutions against analytical or trusted reference solutions.
- Develop independent computational investigations.

## 2. Teaching architecture

Every notebook must follow this four-part educational structure.

### Part I — Mathematical Foundation

Explain the mathematical background briefly and clearly.

Include:
- Motivation and relevant physical context.
- Definitions and essential mathematical concepts.
- Governing equations.
- Necessary assumptions and boundary conditions.
- Brief analytical derivation of important formulas.
- A simple analytical example.
- Explanation of the numerical problem.

Do not include lengthy textbook-style proofs unless necessary for understanding the numerical method.

### Part II — Numerical Methods

This is the primary teaching section.

For each numerical method:

1. Explain the basic idea.
2. Derive the computational formula.
3. Present the algorithm step by step.
4. Implement the algorithm using Python.
5. Explain the role of numerical parameters.
6. Visualize the numerical results.
7. Validate the implementation.
8. Compare against analytical or trusted reference results.
9. Investigate accuracy and convergence.
10. Discuss numerical stability and limitations.
11. Compare computational performance where meaningful.

Implement important fundamental algorithms from scratch using NumPy before demonstrating established SciPy or NumPy functions.

### Part III — Real Physics Applications

Every notebook must contain at least one meaningful physical application.

Follow this sequence:

1. Introduce the physical system.
2. Explain its physical assumptions.
3. Define the physical variables and parameters.
4. Formulate the mathematical model.
5. Identify the mathematical concepts required.
6. Select a suitable numerical method.
7. Implement the solution.
8. Visualize the physical behavior.
9. Interpret the result physically.
10. Investigate how changing physical parameters affects the result.

Applications must be physically meaningful and appropriate for intermediate undergraduate students.

### Part IV — Exercises and Investigation

Include four levels of exercises:

- Conceptual understanding.
- Numerical implementation.
- New physical applications.
- Independent computational investigation.

Exercises must encourage reasoning and interpretation, not just copying existing code.

---

## 3. Required curriculum

Create the following eight modules and 40 notebooks.

### Module 1: Ordinary Differential Equations

1. ODE-01 First-Order Differential Equations
   - Euler, improved Euler, RK2, RK4, adaptive RK45.
   - Applications: radioactive decay, Newton's law of cooling, rate equations.

2. ODE-02 Second-Order Differential Equations
   - Reduction to first-order systems, Euler, RK4, SciPy solvers.
   - Applications: harmonic oscillator, LC circuit, small oscillations.

3. ODE-03 Damped and Driven Oscillators
   - RK4, adaptive integration, transient and steady-state analysis.
   - Applications: mechanical damping, resonance, driven RLC circuits.

4. ODE-04 Coupled Differential Equations
   - Vector ODE solvers, matrix formulation, eigenmode analysis.
   - Applications: coupled oscillators and coupled circuits.

5. ODE-05 Boundary-Value Problems
   - Shooting method, finite differences, relaxation.
   - Applications: beam deflection and equilibrium profiles.

### Module 2: Linear Algebra and Eigenvalue Problems

6. LA-01 Matrix Operations and Transformations
   - Matrix operations and transformations.
   - Applications: rotations, coordinate transformations, polarization.

7. LA-02 Solving Linear Systems
   - Gaussian elimination, LU decomposition, Jacobi and Gauss–Seidel.
   - Applications: electrical networks and discretized physical systems.

8. LA-03 Eigenvalues and Eigenvectors
   - Power iteration, QR algorithm concepts, NumPy/SciPy solvers.
   - Applications: normal modes and dynamical stability.

9. LA-04 Matrix Diagonalization
   - Similarity transformations and numerical diagonalization.
   - Applications: coupled mechanical systems and small quantum systems.

10. LA-05 Hermitian Matrices and Physical Operators
    - Hermitian eigensolvers, orthogonality, Rayleigh quotient.
    - Applications: quantum observables and spin systems.

### Module 3: Partial Differential Equations

11. PDE-01 One-Dimensional Heat Equation
    - Explicit, implicit, and Crank–Nicolson methods.
    - Application: heat diffusion in a metal rod.

12. PDE-02 One-Dimensional Wave Equation
    - Finite differences and leapfrog method.
    - Application: vibrating strings and wave propagation.

13. PDE-03 Two-Dimensional Laplace Equation
    - Finite differences, Jacobi, Gauss–Seidel, SOR.
    - Application: electrostatic potential.

14. PDE-04 Poisson Equation
    - Finite-difference discretization and sparse solvers.
    - Application: electric potential from charge distributions.

15. PDE-05 Boundary and Initial Conditions
    - Numerical grid construction and boundary implementation.
    - Applications: thermal, electrostatic, and wave systems.

### Module 4: Fourier Analysis and Integral Transforms

16. FT-01 Fourier Series
    - Numerical coefficients, reconstruction, truncation, Gibbs phenomenon.
    - Applications: vibrating strings and heat distributions.

17. FT-02 Fourier Transform
    - Numerical Fourier integration and frequency-domain analysis.
    - Applications: wave packets and diffraction.

18. FT-03 Discrete Fourier Transform and FFT
    - Implement DFT and compare with FFT.
    - Applications: signal and vibration analysis.

19. FT-04 Convolution and Filtering
    - Direct and FFT-based convolution.
    - Applications: noise reduction and instrument response.

20. FT-05 Laplace Transform Applications
    - Symbolic and numerical transform methods.
    - Applications: transient circuits and damped systems.

### Module 5: Special Functions

21. SF-01 Legendre Polynomials
    - Recurrence relations and orthogonality.
    - Applications: multipole expansions.

22. SF-02 Bessel Functions
    - Series, recurrence relations, numerical evaluation.
    - Applications: cylindrical waves and circular membranes.

23. SF-03 Hermite Polynomials
    - Recurrence relations and normalization.
    - Application: quantum harmonic oscillator.

24. SF-04 Laguerre Polynomials
    - Recurrence relations and weighted orthogonality.
    - Application: hydrogen-like radial wavefunctions.

25. SF-05 Spherical Harmonics
    - Numerical evaluation and angular visualization.
    - Applications: atomic orbitals and multipole fields.

26. SF-06 Orthogonality and Completeness
    - Numerical quadrature, expansion, and reconstruction.
    - Applications: function and quantum-state expansion.

### Module 6: Complex Analysis

27. CA-01 Complex Functions and Analyticity
    - Complex-plane visualization and numerical differentiation.
    - Applications: complex potentials in electrostatics and fluid flow.

28. CA-02 Complex Integration
    - Numerical contour integration and quadrature.
    - Applications: complex integrals in physical models.

29. CA-03 Cauchy's Integral Theorem
    - Numerical contour integration and identity verification.
    - Applications: analytic-function integral identities.

30. CA-04 Residue Theorem
    - Pole identification and residue computation.
    - Applications: real integrals and selected response integrals.

31. CA-05 Branch Cuts and Multivalued Functions
    - Complex logarithms, roots, and branch visualization.
    - Applications: phase and complex response functions.

### Module 7: Vector Calculus and Tensor Analysis

32. VC-01 Gradient, Divergence, and Curl
    - Finite-difference field derivatives.
    - Applications: electric, magnetic, and fluid fields.

33. VC-02 Line and Surface Integrals
    - Numerical quadrature over paths and surfaces.
    - Applications: work, electric flux, and magnetic flux.

34. VC-03 Green, Gauss, and Stokes Theorems
    - Numerical verification of integral identities.
    - Applications: electrostatics and magnetostatics.

35. VC-04 Curvilinear Coordinates and Tensors
    - Coordinate transformations and numerical tensor operations.
    - Applications: cylindrical and spherical fields, stress and strain.

### Module 8: Variational Methods and Advanced Mathematical Physics

36. VM-01 Calculus of Variations
    - Discretized functionals and numerical minimization.
    - Applications: minimum-energy configurations and shortest paths.

37. VM-02 Euler–Lagrange Equations
    - Numerical differential equation solution and minimization comparison.
    - Applications: classical mechanics and action principles.

38. VM-03 Green's Functions
    - Numerical construction and integration.
    - Applications: electrostatic potentials and response to localized sources.

39. VM-04 Sturm–Liouville Problems
    - Finite differences, matrix eigenvalue methods, orthogonality.
    - Applications: normal modes and quantum bound-state models.

40. VM-05 Integral Equations
    - Numerical quadrature, Nyström method, linear-system formulation.
    - Applications: simple scattering and physical response models.

Do not silently remove, rename, or merge any core notebook. If a topic needs advanced material, keep the core version appropriate for undergraduate students and place advanced content in optional extensions.

---

## 4. Numerical implementation requirements

Use:

- Python 3.11+
- JupyterLab / Jupyter Notebook
- NumPy
- SciPy
- SymPy
- Matplotlib
- ipywidgets
- Pandas
- Optional mpmath
- pytest
- nbformat
- nbclient

### From-scratch implementation

Teach fundamental algorithms by implementing them using Python and NumPy.

Examples:
- Euler and RK4.
- Gaussian elimination.
- Jacobi and Gauss–Seidel.
- Finite-difference derivatives.
- Numerical quadrature.
- DFT.
- Convolution.
- Basic finite-difference PDE solvers.

After the educational implementation, compare with trusted scientific library implementations.

Do not reimplement every advanced library algorithm. Focus on the central computational concepts.

### Numerical validation

Where applicable, include:

- Absolute and relative errors.
- Residuals.
- Grid refinement.
- Time-step refinement.
- Convergence analysis.
- Stability analysis.
- Conservation checks.
- Comparison with analytical solutions.
- Comparison with established library results.
- Runtime comparisons.

---

## 5. Performance constraints

The notebooks must run on ordinary computers and modest JupyterHub sessions.

Target environment:
- 1–2 CPU cores.
- Approximately 1 GB RAM per notebook session.
- No GPU requirement.
- Typical exercises under 30 seconds.
- Advanced exercises generally under 2 minutes.

Suggested computational sizes:
- ODE: 100–2,000 time steps.
- 1D PDE: 50–300 spatial points.
- 2D PDE: 30×30 to 100×100.
- Eigenvalue matrices: 2×2 to 100×100.
- Fourier signals: 256–4,096 samples.
- Special functions: 100–1,000 points.
- Complex-plane grids: 100×100 to 300×300.

Optional advanced extensions may use larger problems, but they must not be required for core learning outcomes.

---

## 6. Visualization

Use Matplotlib for static plots and ipywidgets for interactive exploration.

Include relevant controls such as:
- Physical parameters.
- Time step and grid resolution.
- Number of Fourier terms.
- Initial and boundary conditions.
- Matrix parameters.
- Frequency and sampling rate.
- Quantum number and physical constants.

Useful visualizations include:
- Time-dependent solutions.
- Phase-space trajectories.
- Heatmaps.
- Wave propagation.
- Eigenmodes.
- Fourier reconstruction.
- Frequency spectra.
- Special-function plots.
- Complex-plane visualizations.
- Vector fields.
- Numerical convergence curves.

Every plot must have labeled axes, units where appropriate, a useful title, and an explanation of what it means physically or mathematically.

Widgets must have sensible defaults. Notebooks must remain usable without widgets.

---

## 7. Repository structure

Create this project structure:

computational-mathematical-physics/
- README.md
- COURSE_GUIDE.md
- CONTRIBUTING.md
- LICENSE
- requirements.txt
- environment.yml
- notebooks/
  - 01_ordinary_differential_equations/
  - 02_linear_algebra/
  - 03_partial_differential_equations/
  - 04_fourier_analysis/
  - 05_special_functions/
  - 06_complex_analysis/
  - 07_vector_calculus/
  - 08_variational_methods/
- src/computational_physics/
  - numerical_methods/
  - visualization/
  - analysis/
  - utilities/
- exercises/
  - solutions/
  - problem_sets/
- tests/
- assets/
  - images/
  - data/
- docs/
  - installation.md
  - notebook_guide.md
  - instructor_guide.md
  - references.md

Keep central educational algorithm implementations visible inside the notebooks. Use shared modules for reusable utilities and common plotting functions, not to hide the algorithms students are supposed to learn.

---

## 8. Notebook independence

Every notebook must:

- Execute from beginning to end in a fresh kernel.
- Define its own required variables and parameters.
- Import all required dependencies.
- Avoid dependence on execution order or variables from other notebooks.
- Include necessary explanations and equations.
- Have reproducible results.
- Include appropriate metadata.
- Avoid unnecessarily large data files.

Use consistent notebook IDs, filenames, headings, and formatting.

---

## 9. Assessment

Use the following assessment distribution:

- Mathematical and conceptual exercises: 20%.
- Numerical implementation assignments: 25%.
- Physics application investigations: 25%.
- Final computational project: 30%.

Final project examples:
- Coupled oscillators and normal modes.
- Two-dimensional heat diffusion.
- Vibrating membrane eigenmodes.
- Numerical solution of the one-dimensional Schrödinger equation.
- Fourier analysis of physical signals.
- Electrostatic potential in a nontrivial geometry.
- Quantum harmonic oscillator using numerical eigenvalue methods.

---

## 10. Testing and quality assurance

Use pytest for algorithm testing, nbformat for notebook validation, and nbclient for execution tests.

Every notebook must be tested from a fresh kernel.

Check:
- Mathematical correctness.
- Numerical correctness.
- Execution success.
- Runtime and memory usage.
- Plot quality.
- Physical interpretation.
- Exercise completeness.
- Reproducibility.

Do not mark a notebook complete if its numerical implementation has not been validated.

---

## 11. Course schedule

Organize the course over 16 weeks:

1. First- and second-order ODEs.
2. Oscillators, coupled systems, and boundary-value problems.
3. Matrix operations and linear systems.
4. Eigenvalues, diagonalization, and Hermitian matrices.
5. Heat and wave equations.
6. Laplace, Poisson, and boundary conditions.
7. Fourier series and transforms.
8. DFT, FFT, convolution, and Laplace transforms.
9. Legendre, Bessel, and Hermite functions.
10. Laguerre functions, spherical harmonics, and orthogonality.
11. Complex functions and integration.
12. Residues and branch cuts.
13. Vector calculus and tensors.
14. Variational methods.
15. Green's functions and Sturm–Liouville problems.
16. Integral equations and course review.

Treat notebooks as guided laboratory work and independent study. Do not overload weekly class sessions.

---

## 12. Development workflow

Develop the project incrementally.

### Phase 1
Establish the repository, environment, documentation, and notebook template.

### Phase 2
Develop four prototype notebooks:
- ODE-02
- LA-03
- PDE-01
- FT-01

### Phase 3
Review the prototypes for educational quality, mathematical correctness, numerical accuracy, performance, and usability.

### Phase 4
Develop the remaining notebooks module by module.

### Phase 5
Test and validate all notebooks, algorithms, and exercises.

### Phase 6
Finalize documentation, installation instructions, and course materials.

Do not generate all 40 notebooks in one unreviewed operation. Build and validate them incrementally.

---

## 13. Critical educational principles

1. Mathematical foundations and derivations must be concise but correct.
2. Numerical methods must receive the greatest emphasis.
3. Every notebook must demonstrate how its methods solve a meaningful physical problem.
4. Multiple numerical approaches should be compared within the same notebook when educationally useful.
5. Physical interpretation is mandatory.
6. Computational cost must remain low.
7. Every notebook must be independent.
8. The entire course must form a coherent learning sequence.
9. Advanced content must not overwhelm undergraduate students.
10. The notebooks must be understandable without requiring students to read external documentation while following the lesson.

## 14. First task

Begin by creating the project foundation and a detailed implementation plan.

Then develop ODE-02, LA-03, PDE-01, and FT-01 as prototype notebooks.

Do not proceed to all remaining notebooks until the prototypes demonstrate the required educational structure, numerical quality, performance, and consistency.

Before implementation, report the proposed repository structure, notebook template, dependency configuration, and validation strategy. Then implement the prototypes and test them.

The final deliverable should be a complete, high-quality, reproducible university-level Computational Mathematical Physics course, not merely a collection of demonstration notebooks.