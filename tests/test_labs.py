"""Drive every interactive laboratory directly: defaults, both ends of each slider and every dropdown option.

`ipywidgets.interact` displays exceptions inside the widget instead of raising them, so executing a notebook does not
prove that its laboratory works. Here a stand-in for ipywidgets calls the laboratory function itself.
"""
import sys
import time
import types
from pathlib import Path

import matplotlib
import nbformat
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*/*.ipynb"))
MAX_CALL_SECONDS = 5.0


class Control:
    def __init__(self, value=None, min=None, max=None, options=None, base=None, **_):
        self.default = value
        if options is not None:
            self.values = list(options.values()) if isinstance(options, dict) else list(options)
            self.default = self.values[0] if value is None else value
        elif isinstance(value, bool):
            self.values = [True, False]
        else:
            self.values = [min, max] if base is None else [base**min, base**max]


def make_control(c):
    return c if isinstance(c, Control) else Control(options=c) if isinstance(c, (list, dict)) else Control(value=c)


def lab_cell(path):
    nb = nbformat.read(path, as_version=4)
    for i, c in enumerate(nb.cells):
        if c.cell_type == "markdown" and "Interactive parameter laboratory" in c.source:
            return nb.cells[i + 1].source
    return None


def drive(source, on_call=None):
    """Run the cell with a fake ipywidgets; return the number of calls and of parameters."""
    log = []

    def interact(f, **controls):
        ctl = {k: make_control(v) for k, v in controls.items()}
        base = {k: c.default for k, c in ctl.items()}
        for kw in [base] + [{**base, k: v} for k, c in ctl.items() for v in c.values if v != c.default]:
            t0 = time.perf_counter()
            with np.errstate(over="ignore", under="ignore"):
                f(**kw)
            log.append((kw, time.perf_counter() - t0))
            if on_call:
                on_call(kw, len(log))
            plt.close("all")
        log.append(len(ctl))

    fake = types.ModuleType("ipywidgets")
    for name in ("FloatSlider", "IntSlider", "FloatLogSlider", "Dropdown", "Checkbox"):
        setattr(fake, name, Control)
    fake.interact = interact
    saved, show = sys.modules.get("ipywidgets"), plt.show
    sys.modules["ipywidgets"], plt.show = fake, lambda *a, **k: None
    try:
        exec(compile(source, "lab", "exec"), {"np": np, "plt": plt, "__name__": "lab"})
    finally:
        plt.show = show
        if saved is None:
            del sys.modules["ipywidgets"]
        else:
            sys.modules["ipywidgets"] = saved
    return log[:-1], log[-1]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_laboratory(path, capsys):
    source = lab_cell(path)
    assert source, f"{path.name}: no interactive laboratory"
    calls, n_params = drive(source)
    assert n_params >= 3, f"{path.name}: only {n_params} parameters"
    slow = [(kw, round(t, 1)) for kw, t in calls if t > MAX_CALL_SECONDS]
    assert not slow, f"{path.name}: slow settings {slow}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_real_world_problem_present(path):
    text = "\n".join(c.source for c in nbformat.read(path, as_version=4).cells)
    assert "Real-world problem:" in text and 'checks["real problem' in text, path.name
