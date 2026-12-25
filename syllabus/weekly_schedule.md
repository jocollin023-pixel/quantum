# Weekly Teaching Schedule (16 weeks)

Each week assumes **one lecture (~90 min)** introducing the physics and the mathematics, **one computational
laboratory (~2 h)** working through the notebooks, and **independent study** (~4–6 h) on exercises.
Notebooks marked *(opt.)* can be skipped in a shortened course without breaking the sequence.

| Week | Module | Notebooks | Lecture focus | Assessment |
|---|---|---|---|---|
| 1 | 1 Foundations | QM-00 *(self-study)*, **QM-01** Infinite square well, **QM-02** Finite square well | Discretizing the Schrödinger equation; truncation error; Numerov and shooting | Lab check-in |
| 2 | 1 | **QM-03** Harmonic oscillator, **QM-04** Anharmonic oscillator | Ladder operators; basis expansion; variational bounds; perturbation series | Problem set 1 (QM-01–03) |
| 3 | 1 | **QM-05** Double well, **QM-06** Gaussian potential *(opt.)* | Tunneling splitting; parameter scans | — |
| 4 | 1 | **QM-07** Linear potential *(opt.)*, **QM-08** Periodic potential | Airy functions; Bloch theorem; band structure | Problem set 2 (QM-04–08) |
| 5 | 2 Time-dependent QM | **TD-01** Free Gaussian packet, **TD-02** Packet in HO, **TD-03** Barrier scattering | FFT propagation; unitary evolution; split-operator and Crank–Nicolson | — |
| 6 | 2 | **TD-04** Double-barrier tunneling, **TD-05** Quantum quench *(opt.)*, **TD-06** Driven two-level system | Transfer matrices (piecewise constant); resonances; Rabi physics | Problem set 3 (Module 2) |
| 7 | 3 3D QM | **3D-01** 3D box, **3D-02** Spherical well | Separation of variables; degeneracy; radial equation | — |
| 8 | 3 | **3D-03** Hydrogen atom, **3D-04** Stark effect | Coulomb problem; degenerate perturbation theory | Mid-term computational exam |
| 9 | 4 Spin (+3D-05) | **SP-01** Spin-1/2, **SP-02** Addition of angular momentum, **SP-03** Spin-1 *(opt.)*, then **3D-05** Zeeman effect | Pauli algebra; tensor products; Clebsch–Gordan; weak vs. strong field | Problem set 4 (Modules 3–4) |
| 10 | 5 Approximations | **AP-01** Variational method, **AP-02** Perturbation theory | Rayleigh–Ritz; convergence of perturbation series | — |
| 11 | 5 | **AP-03** WKB approximation; *research-project proposal* | Semiclassics; turning points; tunneling | Project proposal due |
| 12 | 6 Scattering | **SC-01** Step/barrier, **SC-02** Resonant tunneling, **SC-03** Central potential | Flux conservation; S-matrix; partial waves and phase shifts | Problem set 5 (Modules 5–6) |
| 13 | 7 Advanced models | **ADV-01** Anderson localization, **ADV-02** SSH model, **ADV-03** Berry phase | Disorder; topology in 1D; geometric phases | — |
| 14 | 7 | **ADV-04** Chern insulator, **ADV-05** Transverse-field Ising, **ADV-06** Heisenberg chain | Chern number; exact diagonalization; finite-size effects | Problem set 6 (Module 7) |
| 15 | 8 Research | **ADV-08** Quantum entanglement | Density matrices; partial trace; entanglement entropy | Project progress report |
| 16 | 8 | **ADV-07** Open quantum systems; research-project presentations | Lindblad equation; decoherence | Final research report and presentation |

## Order changes relative to the original specification

* **3D-05 Zeeman** is taught after **SP-02** (week 9), because the anomalous Zeeman effect requires spin and the coupled basis.
* **ADV-08 Entanglement** precedes **ADV-07 Open systems**, because density matrices and the partial trace are prerequisites for reduced dynamics.

The reasons are given in [course_overview.md §3](course_overview.md#3-review-of-the-original-architecture-missing-prerequisites-and-changes-to-the-order).

## Suggested assessment weighting

| Component | Weight |
|---|---|
| Problem sets (6), covering derivations, implementation, convergence analysis and interpretation | 40 % |
| Mid-term computational exam (week 8) | 15 % |
| Research project (proposal, progress report, final report with references, presentation) | 35 % |
| Laboratory participation and notebook check-ins | 10 % |
