"""Execute the Python blocks of every worked-solution file and check their assertions."""
import os
import re
import time
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
SOLUTIONS = sorted((ROOT / "exercises" / "solutions").glob("PS*_solutions.md"))
MAX_SECONDS = 120


def code_blocks(path):
    return re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), flags=re.S)


@pytest.mark.parametrize("path", SOLUTIONS, ids=[p.stem for p in SOLUTIONS])
def test_solution_file_runs(path, capsys):
    blocks = code_blocks(path)
    assert blocks, f"{path.name} has no code"
    ns = {"__name__": "__solutions__"}
    t0 = time.perf_counter()
    for i, block in enumerate(blocks, 1):
        exec(compile(block, f"{path.name}[block {i}]", "exec"), ns)
    assert time.perf_counter() - t0 < MAX_SECONDS


def test_every_problem_set_has_solutions():
    problems = sorted((ROOT / "exercises" / "problems").glob("PS*.md"))
    assert len(problems) == 6
    for p in problems:
        assert (ROOT / "exercises" / "solutions" / f"{p.name.split('_')[0]}_solutions.md").exists(), p.name
