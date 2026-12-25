"""Tiny helpers shared by the notebook builder scripts.

Each builder script (build_<id>.py) assembles one course notebook from markdown and code cells
with nbformat. The generated .ipynb is then executed in a fresh kernel by tools/build.py, which
stores the outputs. Edit the builder, not the generated notebook, so changes stay reproducible.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]


class NotebookBuilder:
    def __init__(self, nb_id, title, module, week):
        self.nb = nbf.v4.new_notebook()
        self.cells = []
        self.meta = {"id": nb_id, "module": module, "week": week, "title": title}

    def md(self, s):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s):
        self.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    def save(self, relpath):
        self.nb["cells"] = self.cells
        self.nb["metadata"] = {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "cqm": self.meta,
        }
        out = ROOT / relpath
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            nbf.write(self.nb, f)
        print("wrote", out.relative_to(ROOT))
        return out


MODULE_NAMES = {
    1: "Foundations of Computational Quantum Mechanics",
    2: "Time-Dependent Quantum Mechanics",
    3: "Three-Dimensional Quantum Mechanics",
    4: "Spin and Angular Momentum",
    5: "Approximation Methods",
    6: "Quantum Scattering",
    7: "Advanced Quantum Models",
    8: "Open Quantum Systems and Research Applications",
}

SECTIONS = ["Learning objectives", "Physical background", "Mathematical formulation", "Analytical derivation",
            "Numerical methods", "Comparison of numerical methods", "Visualization", "Physical interpretation",
            "Exercises", "Research challenge", "References"]

STANDARD_IMPORTS = r'''
import time

import numpy as np
import scipy
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import constants
import sympy as smp
import matplotlib
import matplotlib.pyplot as plt

%matplotlib inline
plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
'''


def _anchor(i, name):
    return f"#{i}.-" + name.replace(" ", "-")


def header(B, rows, methods, intro=""):
    """Title cell with a summary table, plus a contents cell listing the method subsections."""
    m = B.meta
    table = "\n".join(f"| **{k}** | {v} |" for k, v in rows)
    B.md(f"""
# {m['id']} · {m['title']}

**Computational Quantum Mechanics: From Fundamental Problems to Research Applications**
Module {m['module']} — {MODULE_NAMES[m['module']]} · Week {m['week']}

---

| | |
|---|---|
{table}

{intro}

This notebook is **self-contained**: run it top to bottom from a fresh kernel (*Kernel → Restart & Run All*).
""")
    lines = []
    for i, s in enumerate(SECTIONS, start=1):
        lines.append(f"{i}. [{s}]({_anchor(i, s)})")
        if i == 5:
            lines += [f"   - 5.{j} {t}" for j, t in enumerate(methods, start=1)]
    B.md("## Contents\n\n" + "\n".join(lines))


def self_test_cell(B, checks_code):
    """Final self-test: checks_code must fill a dict named `checks` with name -> bool."""
    B.md("""
---
### Notebook self-test

The final cell repeats the essential checks in one place. If it prints **ALL CHECKS PASSED**, the notebook's
numerical results are consistent with the theory.
""")
    B.code("checks = {}\n" + checks_code.strip("\n") + r'''

for name, ok in checks.items():
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
assert all(checks.values()), "Some checks failed."
print("\nALL CHECKS PASSED")
''')
