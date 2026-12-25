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
        nbf.write(self.nb, out)
        print("wrote", out.relative_to(ROOT))
        return out
