# Instructor Guide

## Course design at a glance

* 36 problem-centred notebooks + 1 optional primer, in 8 modules over 16 weeks ([weekly schedule](../syllabus/weekly_schedule.md)).
* Each notebook is self-contained and validated from a fresh kernel (`pytest -m notebooks`).
* Methods recur across notebooks in a deliberate spiral (see the methods coverage matrix in [course_overview.md](../syllabus/course_overview.md#6-methods-coverage-matrix)).

## Using a notebook in class

| Phase | Suggested use |
|---|---|
| Lecture (90 min) | Sections 2–4 on the board; show 1–2 key figures from Section 7. |
| Lab (2 h) | Students run Section 5 and work through one numerical-investigation exercise in pairs. |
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

*(Notes for further notebooks are added as they are developed.)*

## Solutions

Solutions to exercises live in `exercises/solutions/` (to be distributed only to instructors). They are added together with each notebook.

## Validation workflow when editing a notebook

1. Edit the notebook.
2. *Restart & Run All* and check that the final cell prints **ALL CHECKS PASSED**.
3. Run `pytest -m notebooks -k <ID>` to execute it in a clean kernel and check the runtime limit.
4. If a numerical result changes, update the corresponding text in Sections 5–8.
