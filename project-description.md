# Project Specification: Computational Quantum Mechanics Course

## 1. Project Overview

Develop a comprehensive, research-oriented Computational Quantum Mechanics course for university students majoring in theoretical physics.

The course will combine rigorous mathematical foundations, analytical quantum mechanics, numerical methods, scientific Python programming, computational experiments, and introductory research applications.

The main educational objective is to teach students how to solve quantum mechanical problems analytically and numerically, understand the mathematical foundations of different computational approaches, compare their accuracy and efficiency, and apply these techniques to investigate more advanced physical systems.

The course will be delivered through a collection of independent, interactive Jupyter notebooks. Each notebook will focus on a particular physical problem and introduce multiple analytical or numerical methods as subsections.

Although every notebook must be independently executable, all notebooks will follow a carefully designed sequence that forms one coherent 16-week university course.

**Proposed course title:**

Computational Quantum Mechanics: From Fundamental Problems to Research Applications

## 2. Target Audience and Course Level

- Target audience: Undergraduate and graduate students majoring in theoretical physics.
- Academic level: Advanced undergraduate to beginning graduate.
- Duration: 16 weeks.
- Teaching format: Problem-based computational laboratories.
- Programming language: Python.
- Primary environment: Jupyter Notebook / JupyterLab.
- Mathematical level: Advanced undergraduate quantum mechanics, linear algebra, differential equations, Fourier analysis, and introductory numerical analysis.

Assume students have already studied introductory quantum mechanics, classical mechanics, calculus, and linear algebra.

Provide additional mathematical explanations whenever advanced concepts are introduced.

## 3. Core Educational Philosophy

The course must follow these principles:

### 3.1 Physics-first learning

Start with a physical problem rather than introducing a numerical algorithm without physical motivation.

Students should understand:
- What physical system is being investigated.
- What assumptions are being made.
- Which quantum mechanical principles govern the system.
- What mathematical equations describe the system.
- What quantities must be calculated.
- Why numerical computation is necessary.

### 3.2 Multiple methods for the same problem

A central feature of this course is comparing different methods for solving the same physical problem.

Do not create a separate notebook for every numerical method.

Instead, organize each notebook around one physical problem and introduce relevant methods as subsections.

For example, the quantum harmonic oscillator notebook should include:
1. Analytical solution using ladder operators.
2. Numerical solution using finite differences.
3. Matrix diagonalization using the harmonic oscillator basis.
4. Variational approximation.
5. Convergence and accuracy comparison.

Students should understand not only how each method works but also why different methods may produce different results.

### 3.3 Mathematical rigor

Every numerical method must be supported by sufficient mathematical derivation.

Do not simply provide Python code and numerical outputs.

Explain the mathematical transformation from the original quantum mechanical problem to the numerical formulation.

Derive the equations, define the notation, state assumptions, and explain approximations.

### 3.4 Research-oriented learning

The course should gradually transition from textbook problems to research-level computational investigations.

Students should eventually be able to:
- Implement computational quantum mechanical models.
- Reproduce known analytical and numerical results.
- Investigate the effects of changing physical parameters.
- Evaluate numerical accuracy and convergence.
- Compare computational methods.
- Read and reproduce selected scientific publications.
- Design small independent computational research projects.

## 4. Notebook Architecture

Create approximately 30–35 main notebooks organized into eight thematic modules.

Each notebook must be an independent learning artifact.

### Independence requirements

Every notebook must:
- Run from a fresh Jupyter kernel.
- Import all required packages explicitly.
- Define its own variables, parameters, functions, and classes.
- Include all necessary theoretical background.
- Include complete executable Python implementations.
- Avoid relying on variables or execution order from other notebooks.
- Clearly document required packages and computational resources.
- Include expected results and verification procedures.

Common helper libraries may be used for reusable functionality, but students must be able to understand the underlying implementation. Important numerical algorithms must not be hidden inside unexplained black-box functions.

## 5. Course Syllabus

### Module 1: Foundations of Computational Quantum Mechanics
**Weeks 1–4**

**QM-01: Particle in an Infinite Square Well**
- Analytical solution of the time-independent Schrödinger equation.
- Boundary conditions and energy eigenvalues.
- Finite-difference discretization.
- Hamiltonian matrix construction.
- Numerical eigenvalue calculation.
- Comparison between analytical and numerical eigenstates.
- Grid-size convergence.

**QM-02: Finite Square Well**
- Bound states and continuum states.
- Transcendental eigenvalue equations.
- Finite-difference method.
- Numerov method.
- Shooting method.
- Comparison of bound-state energies.

**QM-03: Quantum Harmonic Oscillator**
- Analytical solution and ladder operators.
- Finite-difference method.
- Harmonic oscillator basis expansion.
- Matrix diagonalization.
- Variational method.
- Convergence and computational comparison.

**QM-04: Anharmonic Oscillator**
- Quartic and other anharmonic potentials.
- Basis expansion.
- Matrix diagonalization.
- Perturbation theory.
- Numerical energy corrections.
- Comparison with analytical approximations.

**QM-05: Double-Well Potential**
- Potential structure and tunneling.
- Finite-difference method.
- Basis expansion.
- Symmetric and antisymmetric eigenstates.
- Energy splitting.
- Dependence on barrier height and well separation.

**QM-06: Gaussian Potential**
- Bound-state solutions.
- Finite-difference method.
- Numerov method.
- Shooting method.
- Parameter-dependent energy spectra.

**QM-07: Linear Potential**
- Airy-function analytical solution.
- Numerov method.
- Finite-difference method.
- Comparison between analytical and numerical wavefunctions.

**QM-08: Periodic Potential**
- Bloch theorem.
- Periodic boundary conditions.
- Plane-wave expansion.
- Matrix diagonalization.
- Band structures.
- Energy gaps and parameter dependence.

### Module 2: Time-Dependent Quantum Mechanics
**Weeks 5–6**

**TD-01: Free Gaussian Wave Packet**
- Analytical wave-packet evolution.
- Fourier transform.
- FFT-based propagation.
- Probability density evolution.
- Wave-packet spreading.

**TD-02: Wave Packet in a Harmonic Oscillator**
- Time-dependent Schrödinger equation.
- Basis expansion.
- Matrix exponential.
- Coherent states.
- Oscillatory dynamics.

**TD-03: Quantum Barrier Scattering**
- Wave-packet interaction with a potential barrier.
- Split-operator FFT method.
- Crank–Nicolson method.
- Reflection and transmission probabilities.
- Time-step convergence.

**TD-04: Double-Barrier Tunneling**
- Transfer matrix method.
- Time-dependent wave-packet propagation.
- Resonance conditions.
- Transmission resonances.
- Comparison of stationary and time-dependent approaches.

**TD-05: Quantum Quench**
- Sudden changes in the potential.
- Expansion in eigenstates.
- Time evolution.
- Expectation values.
- Quantum transition probabilities.

**TD-06: Driven Two-Level Quantum System**
- Time-dependent Hamiltonian.
- Matrix exponential.
- Numerical ODE integration.
- Rabi oscillations.
- Resonant and off-resonant driving.

### Module 3: Three-Dimensional Quantum Mechanics
**Weeks 7–8**

**3D-01: Particle in a Three-Dimensional Box**
- Separation of variables.
- Analytical energy eigenstates.
- Degeneracy.
- Matrix representation.
- Probability densities.

**3D-02: Spherical Potential Well**
- Spherical coordinates.
- Radial Schrödinger equation.
- Finite-difference method.
- Numerov method.
- Angular momentum dependence.

**3D-03: Hydrogen Atom**
- Coulomb potential.
- Analytical hydrogenic solutions.
- Radial equation.
- Numerov method.
- Basis expansion.
- Radial probability distributions.

**3D-04: Stark Effect**
- Hydrogen atom in an electric field.
- Perturbation theory.
- Matrix representation.
- Numerical diagonalization.
- Energy-level splitting.

**3D-05: Zeeman Effect**
- Magnetic-field interaction.
- Angular momentum operators.
- Matrix diagonalization.
- Energy-level splitting.
- Comparison between weak- and strong-field regimes.

### Module 4: Spin and Angular Momentum
**Week 9**

**SP-01: Spin-1/2 in a Magnetic Field**
- Pauli matrices.
- Spin operators.
- Hamiltonian construction.
- Matrix exponential.
- Bloch sphere representation.
- Time evolution.

**SP-02: Addition of Angular Momentum**
- Tensor products.
- Coupled and uncoupled bases.
- Clebsch–Gordan coefficients.
- Numerical construction of angular momentum states.

**SP-03: Spin-1 Quantum System**
- Spin-1 matrices.
- Eigenstates and eigenvalues.
- Magnetic-field interactions.
- Time evolution.
- Comparison with spin-1/2 systems.

### Module 5: Approximation Methods
**Weeks 10–11**

**AP-01: Variational Method**
- Variational principle.
- Trial wavefunctions.
- Analytical expectation values.
- Numerical integration.
- Optimization using SciPy.
- Accuracy and convergence.

**AP-02: Perturbation Theory**
- Time-independent perturbation theory.
- First- and second-order corrections.
- Matrix representation.
- Numerical comparison with exact diagonalization.
- Validity of perturbative approximations.

**AP-03: WKB Approximation**
- Semiclassical approximation.
- Classical turning points.
- WKB wavefunctions.
- Tunneling probability.
- Numerical integration.
- Comparison with exact numerical solutions.

### Module 6: Quantum Scattering
**Week 12**

**SC-01: Potential Step and Barrier Scattering**
- Analytical scattering solutions.
- Boundary matching.
- Numerical integration.
- Transfer matrix method.
- Reflection and transmission coefficients.

**SC-02: Resonant Tunneling**
- Double-barrier system.
- Transfer matrix.
- Scattering matrix.
- Resonance conditions.
- Transmission spectra.

**SC-03: Central-Potential Scattering**
- Partial-wave expansion.
- Radial Schrödinger equation.
- Phase shifts.
- Numerical radial integration.
- Scattering cross sections.

### Module 7: Advanced Quantum Models
**Weeks 13–14**

**ADV-01: Anderson Localization**
- One-dimensional disordered potential.
- Tight-binding Hamiltonian.
- Sparse diagonalization.
- Localization length.
- Inverse participation ratio.
- Disorder dependence.

**ADV-02: Su–Schrieffer–Heeger (SSH) Model**
- Tight-binding Hamiltonian.
- Bloch Hamiltonian.
- Energy bands.
- Edge states.
- Winding number.
- Topological phase transition.

**ADV-03: Berry Phase**
- Parameter-dependent Hamiltonian.
- Eigenstate evolution.
- Berry connection.
- Berry phase calculation.
- Discrete numerical integration.

**ADV-04: Chern Insulator**
- Two-dimensional lattice Hamiltonian.
- Brillouin-zone discretization.
- Berry curvature.
- Chern number.
- Topological phase transitions.

**ADV-05: Transverse-Field Ising Model**
- Spin operators.
- Tensor-product Hamiltonian.
- Exact diagonalization.
- Ground-state properties.
- Finite-size effects.

**ADV-06: Heisenberg Spin Chain**
- Spin-chain Hamiltonian.
- Sparse matrix construction.
- Exact diagonalization.
- Correlation functions.
- Finite-size analysis.

### Module 8: Open Quantum Systems and Research Applications
**Weeks 15–16**

**ADV-07: Open Quantum Systems**
- Density matrix formalism.
- Lindblad master equation.
- Numerical ODE integration.
- Decoherence and dissipation.
- Population dynamics.

**ADV-08: Quantum Entanglement**
- Pure and mixed states.
- Density matrices.
- Partial trace.
- Reduced density matrix.
- von Neumann entropy.
- Entanglement in small spin systems.

## 6. Standard Structure of Every Notebook

Use the following structure consistently.

### Section 1: Learning Objectives
Clearly state what students should understand and be able to implement after completing the notebook.

### Section 2: Physical Background
Explain the physical system, its significance, and the questions being investigated.

### Section 3: Mathematical Formulation
Present the governing equations, Hamiltonian, boundary conditions, assumptions, and relevant physical quantities.

Define every symbol and parameter.

### Section 4: Analytical Derivation
Provide complete mathematical derivations wherever analytical solutions or approximations are available.

Do not skip important intermediate steps.

Explain the physical meaning of the mathematical results.

### Section 5: Numerical Methods
Introduce each applicable numerical method as a separate subsection.

For every method include:
1. Mathematical foundation.
2. Step-by-step derivation.
3. Discretization or matrix formulation.
4. Numerical algorithm.
5. Advantages and limitations.
6. Complete Python implementation.
7. Numerical results.
8. Verification against known results where possible.

### Section 6: Comparison of Numerical Methods
Compare the methods using the same physical parameters and comparable accuracy requirements.

Evaluate:
- Numerical accuracy.
- Convergence.
- Stability.
- Computational time.
- Memory requirements.
- Scalability.
- Applicability and limitations.

### Section 7: Visualization
Include meaningful scientific visualizations, such as:
- Potential-energy diagrams.
- Wavefunctions.
- Probability densities.
- Energy eigenvalues.
- Band structures.
- Time-dependent wave-packet evolution.
- Transmission and reflection spectra.
- Parameter-dependent physical quantities.

Use Matplotlib for plots and animations where appropriate.

### Section 8: Physical Interpretation
Explain the numerical results in terms of quantum mechanical principles.

Students must understand what the results mean physically rather than simply obtaining numerical values.

### Section 9: Exercises
Include:
- Basic understanding questions.
- Guided mathematical exercises.
- Programming exercises.
- Numerical investigation exercises.
- Independent problem-solving assignments.

### Section 10: Research Challenge
Provide a more advanced investigation that encourages independent thinking.

Where appropriate, ask students to reproduce a result from a scientific publication, investigate a new parameter regime, or compare alternative physical models.

### Section 11: References
Provide relevant textbook chapters, original research papers, and reliable educational resources.

Clearly distinguish foundational references from optional advanced reading.

## 7. Numerical Computing Requirements

The course must prioritize low computational cost.

The primary target is an ordinary CPU-based environment, not a GPU or HPC cluster.

### Primary Python libraries

- NumPy: Numerical arrays and vectorized operations.
- SciPy: Numerical integration, optimization, sparse matrices, eigensolvers, and ODE solvers.
- Matplotlib: Scientific visualization and animation.
- SymPy: Symbolic mathematics and analytical verification.

Additional libraries may be introduced only when they provide a clear educational benefit.

QuTiP may be used selectively for open quantum systems or quantum information topics. However, students should understand the underlying equations and implementations rather than relying entirely on the library.

### Preferred computational approaches

- Finite-difference methods.
- Numerov method.
- Shooting method.
- Sparse matrix diagonalization.
- Basis expansion.
- Matrix exponentiation.
- FFT and split-operator methods.
- Crank–Nicolson method.
- Transfer matrix method.
- Numerical quadrature.
- Numerical optimization.
- Small-system exact diagonalization.

### Resource constraints

Use these as design targets:
- CPU: 1–2 cores.
- Memory: approximately 1 GB per notebook.
- Ordinary exercises: ideally complete within 30 seconds.
- Advanced exercises: ideally complete within 2 minutes.
- No mandatory GPU computation.
- No mandatory distributed computing.
- Avoid unnecessary large matrices and expensive iterative calculations.

These are targets, not guaranteed runtime limits. Explain when a calculation may require additional resources.

Whenever possible, demonstrate how numerical accuracy can be improved by adjusting grid spacing, basis size, or solver tolerance rather than simply increasing computational resources.

## 8. Interactive Learning Features

Use Jupyter notebook features to make the course engaging.

Where appropriate, include:
- Interactive sliders for physical parameters.
- Dropdown menus for selecting numerical methods.
- Buttons for running simulations.
- Dynamic wavefunction and probability-density plots.
- Time-evolution animations.
- Interactive energy-level diagrams.
- Parameter-dependent band structures.
- Side-by-side numerical comparisons.

Use ipywidgets when appropriate.

However, interactive elements must not be required for the core notebook to execute. Every important result should also be reproducible using ordinary Python code cells.

## 9. Verification and Scientific Reliability

Numerical correctness is essential.

For every notebook:
- Check mathematical expressions and derivations.
- Verify boundary conditions.
- Check normalization of wavefunctions.
- Confirm Hermiticity of Hamiltonians where applicable.
- Check probability conservation in closed-system time evolution.
- Check energy conservation when physically expected.
- Compare numerical results with analytical solutions whenever possible.
- Include convergence studies.
- Explain numerical errors and approximations.
- Use reproducible random seeds for stochastic calculations.

Do not invent numerical results, references, or published findings.

If an analytical result is unavailable, clearly explain the numerical verification strategy.

## 10. Research-Oriented Assignments

Introduce three levels of research challenges.

**Level 1: Guided reproduction**
Students reproduce a known physical result using the supplied implementation.

**Level 2: Independent investigation**
Students modify physical parameters, compare computational approaches, and explain observed behavior.

**Level 3: Research challenge**
Students formulate a hypothesis, design a numerical experiment, analyze the results, and compare their findings with published literature.

Potential research topics include:
- Disorder-driven localization.
- Topological phase transitions.
- Quantum tunneling and resonance.
- Quantum quench dynamics.
- Finite-size scaling in spin chains.
- Berry curvature and topological invariants.
- Decoherence in open quantum systems.

## 11. Teaching and Assessment

Design the course to support lectures, independent notebook study, laboratory sessions, and computational assignments.

Suggested assessment components:
- Mathematical derivations.
- Notebook implementation and correctness.
- Numerical accuracy and convergence analysis.
- Physical interpretation.
- Computational problem-solving.
- Research challenge reports.

Students should submit executable notebooks with explanations, figures, numerical results, and conclusions.

For advanced assignments, require a short scientific report with references.

## 12. Documentation and Presentation Standards

All notebooks must use professional scientific writing.

Requirements:
- Clear section hierarchy.
- Consistent mathematical notation.
- LaTeX-rendered equations.
- Well-commented Python code.
- Meaningful variable and function names.
- Properly labeled figures and axes.
- SI units where appropriate.
- Citations for external scientific material.
- Explanation of numerical parameters.
- Clear separation between theory, implementation, results, and interpretation.

Avoid excessive text that does not contribute to learning. Explanations should be detailed enough for students to study independently without constant instructor assistance.

## 13. Project Deliverables

Develop the project in the following stages.

### Stage 1: Course architecture
- Final course syllabus.
- Learning objectives for each module.
- Prerequisite map.
- Notebook dependency map.
- Weekly teaching schedule.
- References and recommended textbooks.

### Stage 2: Notebook specifications
For every notebook, prepare:
- Physical problem description.
- Learning objectives.
- Mathematical topics.
- Analytical derivations.
- Numerical methods and their subsections.
- Python implementation requirements.
- Expected visualizations.
- Verification criteria.
- Exercises.
- Research challenge.
- References.

### Stage 3: Notebook development
Create complete, executable Jupyter notebooks for all course topics.

Each notebook must contain full explanations, mathematical derivations, numerical implementations, plots, exercises, and references.

### Stage 4: Testing and validation
- Execute every notebook from a fresh kernel.
- Check that all code cells run in order.
- Validate numerical results.
- Check normalization and physical constraints.
- Test convergence.
- Check computational resource usage.
- Verify that notebooks are independent.

### Stage 5: Course documentation
Prepare:
- Course introduction.
- Student learning guide.
- Installation instructions.
- Python environment requirements.
- Notebook index.
- Weekly schedule.
- Assignment instructions.
- Research project guidelines.
- Instructor notes and solutions where appropriate.

## 14. Recommended Project Directory Structure

Organize the project as follows:

```text
computational-quantum-mechanics/
│
├── README.md
├── syllabus/
│   ├── course_overview.md
│   ├── weekly_schedule.md
│   ├── learning_objectives.md
│   └── references.md
│
├── environment/
│   ├── requirements.txt
│   └── environment.yml
│
├── notebooks/
│   ├── 01_foundations/
│   ├── 02_time_dependent_qm/
│   ├── 03_three_dimensional_qm/
│   ├── 04_spin_angular_momentum/
│   ├── 05_approximation_methods/
│   ├── 06_quantum_scattering/
│   ├── 07_advanced_quantum_models/
│   └── 08_open_systems_research/
│
├── src/
│   └── cqm/
│       ├── operators.py
│       ├── potentials.py
│       ├── solvers.py
│       ├── propagation.py
│       ├── visualization.py
│       └── validation.py
│
├── exercises/
│   ├── problems/
│   └── solutions/
│
├── research_projects/
│
├── tests/
│
└── docs/
    ├── student_guide.md
    ├── installation.md
    └── instructor_guide.md
```

The shared library should contain reusable, well-documented numerical utilities. It must not hide the central algorithms that students are expected to learn.

## 15. Development Instructions for the AI

Work systematically and prioritize educational quality and scientific correctness.

Do not attempt to generate all notebooks in one step.

Follow this workflow:

1. Review and finalize the course architecture.
2. Identify missing prerequisites and improve the learning progression.
3. Produce a detailed specification for every notebook.
4. Develop one notebook at a time.
5. Validate its mathematics and numerical implementation.
6. Test execution from a fresh kernel.
7. Review explanations and visualizations.
8. Continue to the next notebook.
9. Periodically check consistency across the entire course.

For each notebook, provide the complete `.ipynb` file and any necessary supporting source files.

Do not provide only an outline, pseudocode, or incomplete examples when a complete notebook has been requested.

Do not sacrifice mathematical rigor for shorter code or superficial demonstrations.

Do not use computationally expensive methods when a simpler method can achieve the same educational objective.

## 16. Final Quality Standard

The final result should be a complete university-level computational quantum mechanics course that:

- Teaches quantum mechanics through meaningful physical problems.
- Provides full mathematical derivations.
- Demonstrates multiple computational methods for relevant problems.
- Includes complete Python implementations.
- Compares numerical accuracy, convergence, and efficiency.
- Uses interactive scientific visualizations.
- Runs on ordinary CPU-based environments.
- Progresses from foundational quantum mechanics to advanced research applications.
- Supports independent learning and university teaching.
- Prepares students to perform computational research in theoretical and condensed matter physics.

**The central philosophy of the project is:**

Learn the physics, derive the mathematics, implement the methods, compare the results, and investigate new problems.

The goal is not merely to teach students how to use Python to solve quantum mechanical equations. The goal is to teach them how to think like computational physicists and develop the skills needed to conduct independent scientific research.