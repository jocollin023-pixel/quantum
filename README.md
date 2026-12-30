# Computational Quantum Mechanics: From Fundamental Problems to Research Applications

A 16-week, research-oriented computational quantum mechanics course for advanced undergraduate and beginning
graduate students in theoretical physics, delivered as independent, executable Jupyter notebooks.

> **Learn the physics, derive the mathematics, implement the methods, compare the results, and investigate new problems.**

Each notebook is built around **one physical problem** and develops several analytical and numerical methods for it.
Every method comes with its derivation, implementation, verification and a quantitative comparison with the others.
All notebooks run on an ordinary laptop CPU.

Each notebook also has an **interactive laboratory** (sliders for several parameters, with suggested experiments) and a
**real-world problem** solved in physical units, from MRI slice selection to quantum-dot colours and alpha decay:
see the [full list](docs/labs_and_real_problems.md).

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r environment/requirements.txt
jupyter lab
```

Then open `notebooks/01_foundations/QM-01_infinite_square_well.ipynb`. See [docs/installation.md](docs/installation.md) for conda and troubleshooting.

## Repository layout

| Path | Contents |
|---|---|
| [syllabus/](syllabus/) | Course overview and architecture, weekly schedule, learning objectives, notebook specifications, references |
| [notebooks/](notebooks/) | The course notebooks, one folder per module |
| [src/cqm/](src/cqm/) | Small, transparent helper library (operators, validation). Notebooks do **not** depend on it |
| [tests/](tests/) | Unit tests for `cqm`; executes every notebook from a fresh kernel |
| [exercises/](exercises/) | Supplementary problems and (instructor) solutions |
| [research_projects/](research_projects/) | Research-project guidelines and report templates |
| [docs/](docs/) | Installation, student guide, instructor guide, list of laboratories and real-world problems |
| [environment/](environment/) | `requirements.txt` and `environment.yml` |

## Notebook index and development status

✅ developed and validated (specifications: [syllabus/notebook_specifications.md](syllabus/notebook_specifications.md))

| Week | ID | Notebook | Status |
|---|---|---|---|
| 1 | QM-00 | [Numerical toolkit primer](notebooks/01_foundations/QM-00_numerical_toolkit_primer.ipynb) *(optional)* | ✅ |
| 1 | QM-01 | [Particle in an infinite square well](notebooks/01_foundations/QM-01_infinite_square_well.ipynb) | ✅ |
| 1 | QM-02 | [Finite square well](notebooks/01_foundations/QM-02_finite_square_well.ipynb) | ✅ |
| 2 | QM-03 | [Quantum harmonic oscillator](notebooks/01_foundations/QM-03_harmonic_oscillator.ipynb) | ✅ |
| 2 | QM-04 | [Anharmonic oscillator](notebooks/01_foundations/QM-04_anharmonic_oscillator.ipynb) | ✅ |
| 3 | QM-05 | [Double-well potential](notebooks/01_foundations/QM-05_double_well.ipynb) | ✅ |
| 3 | QM-06 | [Gaussian potential](notebooks/01_foundations/QM-06_gaussian_potential.ipynb) | ✅ |
| 4 | QM-07 | [Linear potential](notebooks/01_foundations/QM-07_linear_potential.ipynb) | ✅ |
| 4 | QM-08 | [Periodic potential](notebooks/01_foundations/QM-08_periodic_potential.ipynb) | ✅ |
| 5 | TD-01 | [Free Gaussian wave packet](notebooks/02_time_dependent_qm/TD-01_free_gaussian_packet.ipynb) | ✅ |
| 5 | TD-02 | [Wave packet in a harmonic oscillator](notebooks/02_time_dependent_qm/TD-02_harmonic_oscillator_packet.ipynb) | ✅ |
| 5 | TD-03 | [Quantum barrier scattering](notebooks/02_time_dependent_qm/TD-03_barrier_scattering.ipynb) | ✅ |
| 6 | TD-04 | [Double-barrier tunneling](notebooks/02_time_dependent_qm/TD-04_double_barrier_tunneling.ipynb) | ✅ |
| 6 | TD-05 | [Quantum quench](notebooks/02_time_dependent_qm/TD-05_quantum_quench.ipynb) | ✅ |
| 6 | TD-06 | [Driven two-level system](notebooks/02_time_dependent_qm/TD-06_driven_two_level_system.ipynb) | ✅ |
| 7 | 3D-01 | [Particle in a 3D box](notebooks/03_three_dimensional_qm/3D-01_particle_in_3d_box.ipynb) | ✅ |
| 7 | 3D-02 | [Spherical potential well](notebooks/03_three_dimensional_qm/3D-02_spherical_potential_well.ipynb) | ✅ |
| 8 | 3D-03 | [Hydrogen atom](notebooks/03_three_dimensional_qm/3D-03_hydrogen_atom.ipynb) | ✅ |
| 8 | 3D-04 | [Stark effect](notebooks/03_three_dimensional_qm/3D-04_stark_effect.ipynb) | ✅ |
| 9 | SP-01 | [Spin-1/2 in a magnetic field](notebooks/04_spin_angular_momentum/SP-01_spin_half_magnetic_field.ipynb) | ✅ |
| 9 | SP-02 | [Addition of angular momentum](notebooks/04_spin_angular_momentum/SP-02_addition_of_angular_momentum.ipynb) | ✅ |
| 9 | SP-03 | [Spin-1 system](notebooks/04_spin_angular_momentum/SP-03_spin_one_system.ipynb) | ✅ |
| 9 | 3D-05 | [Zeeman effect](notebooks/03_three_dimensional_qm/3D-05_zeeman_effect.ipynb) *(after SP-02)* | ✅ |
| 10 | AP-01 | [Variational method](notebooks/05_approximation_methods/AP-01_variational_method.ipynb) | ✅ |
| 10 | AP-02 | [Perturbation theory](notebooks/05_approximation_methods/AP-02_perturbation_theory.ipynb) | ✅ |
| 11 | AP-03 | [WKB approximation](notebooks/05_approximation_methods/AP-03_wkb_approximation.ipynb) | ✅ |
| 12 | SC-01 | [Potential step and barrier scattering](notebooks/06_quantum_scattering/SC-01_step_and_barrier_scattering.ipynb) | ✅ |
| 12 | SC-02 | [Resonant tunneling](notebooks/06_quantum_scattering/SC-02_resonant_tunneling.ipynb) | ✅ |
| 12 | SC-03 | [Central-potential scattering](notebooks/06_quantum_scattering/SC-03_central_potential_scattering.ipynb) | ✅ |
| 13 | ADV-01 | [Anderson localization](notebooks/07_advanced_quantum_models/ADV-01_anderson_localization.ipynb) | ✅ |
| 13 | ADV-02 | [SSH model](notebooks/07_advanced_quantum_models/ADV-02_ssh_model.ipynb) | ✅ |
| 13 | ADV-03 | [Berry phase](notebooks/07_advanced_quantum_models/ADV-03_berry_phase.ipynb) | ✅ |
| 14 | ADV-04 | [Chern insulator](notebooks/07_advanced_quantum_models/ADV-04_chern_insulator.ipynb) | ✅ |
| 14 | ADV-05 | [Transverse-field Ising model](notebooks/07_advanced_quantum_models/ADV-05_transverse_field_ising.ipynb) | ✅ |
| 14 | ADV-06 | [Heisenberg spin chain](notebooks/07_advanced_quantum_models/ADV-06_heisenberg_chain.ipynb) | ✅ |
| 15 | ADV-08 | [Quantum entanglement](notebooks/08_open_systems_research/ADV-08_entanglement.ipynb) *(before ADV-07)* | ✅ |
| 16 | ADV-07 | [Open quantum systems](notebooks/08_open_systems_research/ADV-07_open_quantum_systems.ipynb) | ✅ |

The two order changes (3D-05 after SP-02; ADV-08 before ADV-07) are explained in
[syllabus/course_overview.md](syllabus/course_overview.md#3-review-of-the-original-architecture-missing-prerequisites-and-changes-to-the-order).

## Testing

```bash
pip install -e .                 # makes the cqm helper package importable
pytest tests/test_cqm.py         # helper-library unit tests
pytest tests/test_labs.py        # call every interactive laboratory at all slider limits (~1 min)
pytest tests/test_solutions.py   # run and check all worked problem-set solutions (~25 s)
pytest -m notebooks              # execute every notebook from a fresh kernel (Stage 4 validation, ~8 min)
```

**Validation status:** all 37 notebooks execute from a fresh kernel and print `ALL CHECKS PASSED`; the slowest takes about 30 s on one CPU core.

## Documentation

| Audience | Document |
|---|---|
| Everyone | [Course overview and architecture](syllabus/course_overview.md), [weekly schedule](syllabus/weekly_schedule.md), [learning objectives](syllabus/learning_objectives.md), [references](syllabus/references.md) |
| Students | [Installation](docs/installation.md), [student guide](docs/student_guide.md) (how to work through a notebook, assignment instructions), [problem sets](exercises/README.md), [research-project guidelines](research_projects/README.md) |
| Instructors | [Instructor guide](docs/instructor_guide.md) (notes for every notebook, grading guidance), [worked solutions](exercises/solutions/) |

Every notebook ends with a self-test cell that must print `ALL CHECKS PASSED`.
