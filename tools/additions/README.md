# Laboratories and real-world problems

`m1.py` … `m8.py` hold the text and code of the interactive laboratory and the real-world problem of each notebook (one file per module).
The notebooks are generated, so edit these files and not the `.ipynb` files.

```bash
python tools/additions/insert.py m3          # write the additions of module 3 into tools/builders/ (safe to repeat)
python tools/build.py 3d01                   # build and execute one notebook
python tools/additions/collisions.py 3d01    # names in the added cells that would overwrite names of the notebook
pytest tests/test_labs.py -k 3D-01           # call the laboratory with all slider limits and menu options
python tools/additions/make_index.py         # refresh docs/labs_and_real_problems.md
```
