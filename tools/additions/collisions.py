"""Report top-level names that an added cell redefines although the original notebook already defines them.

Usage: python tools/additions/collisions.py qm04 ...   (reads the generated notebooks)
"""
import ast
import glob
import sys

import nbformat


def top_names(src):
    """Names bound at module level (assignments, defs, loops), and separately the imported names."""
    names, imported = set(), {}
    class V(ast.NodeVisitor):
        def visit_FunctionDef(self, n): names.add(n.name)
        visit_ClassDef = visit_FunctionDef
        def visit_Lambda(self, n): pass
        def visit_ListComp(self, n): pass
        visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp
        def visit_Name(self, n):
            if isinstance(n.ctx, ast.Store): names.add(n.id)
        def visit_Import(self, n):
            for a in n.names: imported[a.asname or a.name.split(".")[0]] = a.name
        def visit_ImportFrom(self, n):
            for a in n.names: imported[a.asname or a.name] = f"{n.module}.{a.name}"
    V().visit(ast.parse("\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("%", "!")))))
    return names, imported


def collisions(path):
    nb = nbformat.read(path, 4)
    names, imps, bad, added = set(), {}, {}, False
    for c in nb.cells:
        if c.cell_type == "markdown":
            added = "Interactive parameter laboratory" in c.source or "Real-world problem:" in c.source
            continue
        n, im = top_names(c.source)
        if added:
            hit = (n & (names | set(imps))) | {k for k, v in im.items() if k in names or imps.get(k, v) != v}
            if hit: bad.setdefault(path, set()).update(hit)
            added = False
        else:
            names |= n - {"_", "fig", "ax"}; imps.update(im)
    return sorted(bad.get(path, []))


if __name__ == "__main__":
    rc = 0
    for nid in sys.argv[1:]:
        key = "ADV-" + nid[3:] if nid.startswith("adv") else nid[:2].upper() + "-" + nid[2:]
        hit = collisions(glob.glob(f"notebooks/*/{key}_*.ipynb")[0])
        if hit: rc = 1; print(nid, hit)
    sys.exit(rc)
