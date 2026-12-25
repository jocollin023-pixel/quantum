"""Stage 4 validation: execute every course notebook from a fresh kernel.

Each notebook is run in its own new kernel, which also verifies independence: no notebook can rely on
variables defined by another. Notebooks contain their own `assert`-based verification cells, so a
successful execution means the numerical results passed the notebook's physics checks.

Run with:  pytest -m notebooks          (all notebooks)
           pytest -m notebooks -k QM-01 (a single notebook)
"""

import time
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").rglob("*.ipynb"))
NOTEBOOKS = [p for p in NOTEBOOKS if ".ipynb_checkpoints" not in p.parts]

# Resource target from the course specification (advanced cells <= 2 min; whole notebook generous bound).
MAX_NOTEBOOK_SECONDS = 300


@pytest.mark.notebooks
@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_executes_from_fresh_kernel(path):
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
    t0 = time.perf_counter()
    client.execute()
    elapsed = time.perf_counter() - t0
    assert elapsed < MAX_NOTEBOOK_SECONDS, f"{path.name} took {elapsed:.0f} s"

    # Notebooks that include a self-test cell must report success.
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
    if "ALL CHECKS PASSED" in "".join(c.source for c in nb.cells):
        assert "ALL CHECKS PASSED" in text


def test_notebook_metadata_and_structure():
    """Every notebook carries course metadata and the 11 standard sections."""
    required = ["Learning objectives", "Physical background", "Mathematical formulation", "Analytical derivation",
                "Numerical methods", "Comparison of numerical methods", "Visualization",
                "Physical interpretation", "Exercises", "Research challenge", "References"]
    for path in NOTEBOOKS:
        nb = nbformat.read(path, as_version=4)
        assert "cqm" in nb.metadata, f"{path.name}: missing cqm metadata"
        headings = [line for c in nb.cells if c.cell_type == "markdown"
                    for line in c.source.splitlines() if line.startswith("## ")]
        for i, sec in enumerate(required, start=1):
            assert any(h.startswith(f"## {i}. {sec}") for h in headings), f"{path.name}: missing section {i}. {sec}"
