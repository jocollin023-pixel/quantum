# Computational Quantum Mechanics: From Fundamental Problems to Research Applications

**Course overview and architecture (Stage 1)**

| | |
|---|---|
| Audience | Advanced undergraduate / beginning graduate students in theoretical physics |
| Duration | 16 weeks, problem-based computational laboratories |
| Language / environment | Python 3.10+, Jupyter Notebook / JupyterLab |
| Core libraries | NumPy, SciPy, Matplotlib, SymPy (ipywidgets for optional interactivity; QuTiP optional in Module 8) |
| Hardware target | 1–2 CPU cores, ~1 GB RAM per notebook, no GPU |

## 1. Course philosophy in one line

> Learn the physics, derive the mathematics, implement the methods, compare the results, and investigate new problems.

Every notebook is organized around **one physical problem**. Numerical methods appear as subsections of that problem, so
students always see *why* a method is needed and *how it compares* with alternatives applied to the same system.

## 2. Module structure

| Module | Weeks | Theme | Notebooks |
|---|---|---|---|
| 1 | 1–4 | Foundations of computational QM | QM-00 (primer), QM-01 … QM-08 |
| 2 | 5–6 | Time-dependent quantum mechanics | TD-01 … TD-06 |
| 3 | 7–9 | Three-dimensional quantum mechanics | 3D-01 … 3D-05 |
| 4 | 9 | Spin and angular momentum | SP-01 … SP-03 |
| 5 | 10–11 | Approximation methods | AP-01 … AP-03 |
| 6 | 12 | Quantum scattering | SC-01 … SC-03 |
| 7 | 13–14 | Advanced quantum models | ADV-01 … ADV-06 |
| 8 | 15–16 | Entanglement, open systems, research | ADV-08, ADV-07, research projects |

Total: 36 problem notebooks + 1 optional primer (QM-00). See [weekly_schedule.md](weekly_schedule.md) for the
week-by-week plan and [learning_objectives.md](learning_objectives.md) for module-level objectives.
Detailed per-notebook specifications are in [notebook_specifications.md](notebook_specifications.md).

## 3. Review of the original architecture: missing prerequisites and changes to the order

Reviewing the proposed syllabus against the "physics first, rigor, independence" principles turned up the issues
below. Each one is fixed without removing any of the original topics.

| # | Issue found | Resolution |
|---|---|---|
| 1 | Students arrive with uneven fluency in NumPy, floating-point arithmetic, discretization error and eigen-solvers, yet QM-01 immediately requires all four. | Add **QM-00 Numerical Toolkit Primer** (optional, self-study in week 1): arrays and vectorization, floating-point round-off, Taylor-series derivation of finite differences, measuring convergence order, dense vs. sparse eigensolvers, timing and memory. QM-01 remains fully self-contained; QM-00 is a refresher, not a dependency. |
| 2 | **3D-05 Zeeman effect** requires electron spin, spin–orbit coupling and the coupled basis $\lvert j, m_j\rangle$ (Landé $g$-factor, anomalous Zeeman effect), but spin and addition of angular momentum are taught only in week 9 (Module 4). | Teach 3D-05 **after SP-02** (end of week 9). The ID is unchanged; only its position in the sequence moves. |
| 3 | **ADV-07 (open systems)** relies on density matrices and the partial trace (reduced dynamics), which are introduced systematically in **ADV-08 (entanglement)**. | Teach **ADV-08 before ADV-07** (weeks 15 and 16 respectively). |
| 4 | **Transfer matrices** first appear in TD-04 (week 6), while the stationary scattering theory they belong to is in SC-01/SC-02 (week 12). TD-04 and SC-02 also both study the double barrier. | TD-04 introduces the transfer-matrix method for **piecewise-constant** potentials only, as a stationary reference for wave-packet dynamics (focus: time domain, resonance lifetime, dwell time). SC-01 generalizes to **arbitrary** potentials (numerical integration, flux conservation). SC-02 adds the **S-matrix**, Breit–Wigner line shapes and resonance widths (focus: energy domain). The overlap becomes a deliberate spiral rather than a repetition. |
| 5 | The variational method (QM-03) and perturbation theory (QM-04) are used in weeks 2–3, but their systematic treatment is in AP-01/AP-02 (week 10). | Kept deliberately as a **spiral curriculum**: QM-03/QM-04 give a complete but problem-specific derivation; AP-01/AP-02 generalize (variational theorem proof, Rayleigh–Ritz, degenerate and second-order theory, radius of convergence). Each early notebook states the result it uses and derives it for its own system, so independence is preserved. |
| 6 | Sparse matrices and iterative eigensolvers (needed for ADV-01, ADV-05, ADV-06) would otherwise first appear in week 13. | Introduce `scipy.sparse` and `eigsh` (with shift-invert) already in **QM-01**, alongside dense and tridiagonal solvers, with a timing/memory comparison. |
| 7 | 3D-04 (Stark effect) needs **degenerate** perturbation theory (linear Stark effect in $n=2$), which precedes AP-02. | 3D-04 derives degenerate first-order perturbation theory for the $n=2$ manifold in full; AP-02 later places it in the general framework. |
| 8 | ADV-02 (SSH winding number) and ADV-03 (Berry phase) are logically linked through the Zak phase. | Keep the order SSH → Berry → Chern. ADV-03 includes a short section revisiting the SSH model as a Berry-phase (Zak-phase) example, linking the two notebooks without making either depend on the other. |
| 9 | The specification lists 36 problem notebooks, slightly above the suggested 30–35. | All topics are kept, because each one serves a distinct method or physical idea. Instructors who need a shorter course can treat QM-06, QM-07, SP-03 and TD-05 as optional (see the schedule). |

## 4. Prerequisite map (concepts → first notebook that requires them)

| Concept | Assumed from prior courses | Introduced / derived in |
|---|---|---|
| Schrödinger equation, operators, eigenstates | ✔ | reviewed in QM-01 |
| Linear algebra: Hermitian matrices, eigen-decomposition | ✔ | numerical aspects in QM-00 / QM-01 |
| Taylor series, finite differences, truncation error | partly | QM-00, derived in QM-01 |
| Sparse matrices, iterative eigensolvers | ✘ | QM-01 |
| Transcendental equations, root finding | partly | QM-02 |
| Numerov / shooting methods | ✘ | QM-02 |
| Ladder operators, Hermite functions | ✔ (basic) | QM-03 |
| Basis expansion / Rayleigh–Ritz | ✘ | QM-03 (spiral → AP-01) |
| Perturbation theory | ✔ (basic) | QM-04 (spiral → AP-02) |
| Special functions (Airy) | ✘ | QM-07 |
| Bloch theorem, Brillouin zone | ✘ | QM-08 |
| Fourier transform, FFT | ✔ (continuous FT) | TD-01 |
| Matrix exponential, unitary propagation | ✘ | TD-02 |
| Crank–Nicolson, split-operator methods | ✘ | TD-03 |
| Transfer matrices | ✘ | TD-04 (spiral → SC-01, SC-02) |
| Spherical harmonics, radial equation | ✔ (basic) | 3D-02 |
| Degenerate perturbation theory | partly | 3D-04 |
| Spin, Pauli matrices | ✔ (basic) | SP-01 |
| Tensor products, Clebsch–Gordan | partly | SP-02 |
| WKB | ✘ | AP-03 |
| Partial waves, phase shifts | ✘ | SC-03 |
| Tight-binding models | ✘ | QM-08 (as a limit), ADV-01 |
| Berry connection / curvature | ✘ | ADV-03 |
| Density matrix, partial trace, entropy | partly | ADV-08 |
| Lindblad master equation | ✘ | ADV-07 |

## 5. Notebook dependency map

The arrows show **conceptual** dependencies (recommended order). They are **not** code dependencies: every notebook
runs from a fresh kernel without any other notebook having been executed.

```text
QM-00 (primer, optional)
  │
QM-01 Infinite well ──► QM-02 Finite well ──► QM-06 Gaussian well
  │                       │                   QM-07 Linear potential
  │                       └──► TD-04 Double barrier ──► SC-01 ──► SC-02 Resonant tunneling
  ▼
QM-03 Harmonic oscillator ──► QM-04 Anharmonic ──► AP-02 Perturbation theory ──► 3D-04 Stark*
  │       │                 └► QM-05 Double well ──► AP-03 WKB
  │       └──► AP-01 Variational
  │       └──► TD-02 HO wave packet ──► TD-05 Quench
  ▼
QM-08 Periodic potential ──► ADV-01 Anderson ──► ADV-02 SSH ──► ADV-03 Berry ──► ADV-04 Chern
TD-01 Free packet ──► TD-03 Barrier scattering (split-operator, Crank–Nicolson)
TD-06 Two-level system ◄──── SP-01 Spin-1/2 (same mathematics; either order works)
3D-01 ──► 3D-02 ──► 3D-03 Hydrogen ──► 3D-04 Stark*   (*degenerate PT derived in place)
                          └──► SC-03 Central-potential scattering
SP-01 ──► SP-02 Angular-momentum addition ──► 3D-05 Zeeman (moved after SP-02)
             │                           └──► SP-03 Spin-1
             └──► ADV-05 Transverse-field Ising ──► ADV-06 Heisenberg chain
                       └──► ADV-08 Entanglement ──► ADV-07 Open systems (Lindblad)
```

## 6. Methods coverage matrix

| Method | First introduced | Reused in |
|---|---|---|
| Finite differences (FD) | QM-01 | QM-02, 03, 05, 06, 07, 3D-02, ADV-01 |
| Numerov | QM-02 | QM-06, 07, 3D-02, 3D-03, SC-03 |
| Shooting | QM-02 | QM-06, 3D-02 |
| Basis expansion / diagonalization | QM-03 | QM-04, 05, 08, 3D-03, 3D-04, 3D-05, AP-01 |
| Sparse eigensolvers | QM-01 | ADV-01, ADV-05, ADV-06 |
| Variational optimization | QM-03 | AP-01 |
| Perturbation theory | QM-04 | AP-02, 3D-04, 3D-05 |
| FFT / split operator | TD-01 | TD-03, TD-04 |
| Crank–Nicolson | TD-03 | TD-04, TD-05 |
| Matrix exponential | TD-02 | TD-06, SP-01, SP-03 |
| ODE integration (`solve_ivp`) | TD-06 | ADV-07 |
| Transfer matrix | TD-04 | SC-01, SC-02 |
| WKB / quadrature | AP-03 | SC-01 |
| Exact diagonalization (many-body) | ADV-05 | ADV-06, ADV-08 |
| Discretized Berry phase / Chern number | ADV-03 | ADV-04 |

## 7. Conventions used throughout the course

* **Units.** Derivations keep $\hbar$, $m$ and the system's natural length explicit. Code uses dimensionless
  ("natural") units with these set to 1, and every notebook includes at least one conversion to SI units
  (for example, an electron in a 1 nm well) computed with `scipy.constants`.
* **Notation.** $\hat H$ is the Hamiltonian operator and $\mathsf H$ its matrix representation; $h$ (or $\Delta x$) is the grid spacing; $N$ is the
  number of interior grid points or basis functions; $E_n$ are exact energies and $E_n^{(N)}$ numerical ones.
* **Indexing.** Quantum numbers are written as in physics ($n = 1, 2, \dots$ or $n = 0, 1, \dots$, as the
  problem requires); array indices are 0-based in code, and the notebook states the mapping explicitly.
* **Reproducibility.** Stochastic calculations use `numpy.random.default_rng(seed)` with a seed stated in the notebook.
* **Verification.** Every notebook ends its numerical sections with explicit `assert`-style checks
  (normalization, Hermiticity, orthogonality, agreement with analytical results, convergence order), so running
  the notebook is itself a test.
