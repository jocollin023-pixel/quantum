# Installation

The course needs Python ≥ 3.10 and a handful of standard scientific packages. No GPU is required.

## Option A: pip + virtual environment

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate
pip install -r environment/requirements.txt
pip install -e .            # optional: course helper package `cqm` (needed only for the tests)
jupyter lab
```

## Option B: conda / mamba

```bash
conda env create -f environment/environment.yml
conda activate cqm
pip install -e .            # optional
jupyter lab
```

## Verifying the installation

```bash
python -c "import numpy, scipy, matplotlib, sympy; print('OK')"
pytest tests/test_cqm.py
```

Then open `notebooks/01_foundations/QM-01_infinite_square_well.ipynb`, choose *Kernel → Restart Kernel and Run All
Cells*, and check that the last cell prints **ALL CHECKS PASSED**.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Sliders are not displayed (static output only) | `pip install ipywidgets` and restart JupyterLab. The notebooks work without widgets; interactive cells fall back to a static plot. |
| `ModuleNotFoundError` inside Jupyter but not in the terminal | The notebook kernel uses a different Python. Run `python -m ipykernel install --user --name cqm` and select the *cqm* kernel. |
| Timing numbers differ from those in the notebook | Expected: absolute timings depend on the machine. The *scaling* with problem size is what matters. |
| Optional QuTiP cells (Module 8) fail | `pip install qutip`. Every QuTiP cell has a pure NumPy/SciPy equivalent. |
