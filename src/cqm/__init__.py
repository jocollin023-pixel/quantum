"""cqm — small, transparent helpers for the Computational Quantum Mechanics course.

Design rule: this package contains *reusable utilities* (operator builders, validation checks).
The central algorithms that students are expected to learn are always derived and implemented
inside the notebooks themselves; notebooks never depend on this package to run.
Modules are added as the notebooks that need them are developed.
"""

from . import operators, validation

__all__ = ["operators", "validation"]
__version__ = "0.1.0"
