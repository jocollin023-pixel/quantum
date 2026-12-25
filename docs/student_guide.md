# Student Learning Guide

## How each notebook is organized

Every notebook has the same 11 sections, so you always know where to find things:

1. **Learning objectives**: what you should be able to do afterwards. Use them as a checklist.
2. **Physical background**: the system and the questions being asked.
3. **Mathematical formulation**: Hamiltonian, boundary conditions, notation (a table of symbols).
4. **Analytical derivation**: complete derivations, verified with SymPy where possible.
5. **Numerical methods**: one subsection per method: foundation → derivation → matrix/discretization → algorithm → advantages/limitations → code → results → verification.
6. **Comparison of methods**: same physical parameters, same accuracy target, compared on accuracy, cost and memory.
7. **Visualization**: figures and optional interactive widgets.
8. **Physical interpretation**: what the numbers mean.
9. **Exercises**: basic, guided mathematical, programming, numerical investigation, independent.
10. **Research challenge**: three levels, from guided reproduction to an open question.
11. **References**: foundational vs. optional reading.

## Recommended way to work through a notebook

1. **Before the lab:** read Sections 1–4 with pen and paper. Redo the derivations yourself; do not just read them.
2. **In the lab:** run the notebook from the top (*Restart & Run All*), then go back through Section 5 cell by cell. Change parameters (grid size, basis size, time step) and predict the effect *before* running the cell.
3. **After the lab:** do the exercises. Programming exercises should be solved in a *copy* of the notebook, so that the original stays a working reference.
4. **Always verify.** A plot that "looks right" is not a verification. Check normalization, symmetry, conservation laws, limiting cases and convergence, as the notebooks do.

## Habits of a computational physicist (what we assess)

* State the **physical question** before writing code.
* Derive the **numerical formulation** and its expected error before implementing it.
* Test against a **known result** first (analytical solution, limiting case, another method).
* Perform a **convergence study** and identify the asymptotic range (Section 5.3 of QM-01 shows how).
* Report numbers **with their uncertainty** (discretization error, statistical error).
* Explain results **physically**.

## Submitting work

Submit executable notebooks that run from a fresh kernel, with explanations, labelled figures, numerical results
and conclusions. Research-challenge reports follow the template in `research_projects/`.

## Getting help

When asking for help, include: what you expected, what you got, the smallest piece of code that reproduces the
problem, and what you have already checked.
