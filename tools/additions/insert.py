"""Insert (or refresh) the 'Interactive parameter laboratory' and 'Real-world problem' subsections into builders.

Each module file tools/additions/mN.py defines ADDS = {builder_id: dict(lab_title, lab_md, lab_code,
rw_title, rw_md, rw_code, rw_md2, checks)}. Running `python tools/additions/insert.py mN` rewrites the
corresponding builders. Inserted regions are delimited by marker comments, so re-running replaces them.
"""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILDERS = ROOT / "tools" / "builders"
LAB_B, LAB_E = "# >>> added: interactive laboratory", "# <<< added: interactive laboratory"
RW_B, RW_E = "# >>> added: real-world problem", "# <<< added: real-world problem"
CHECK_TAG = "  # added: real-world"
CODE_Q = "'" * 3


def strip_old(s):
    for b, e in ((LAB_B, LAB_E), (RW_B, RW_E)):
        s = re.sub(r"\n" + re.escape(b) + r".*?" + re.escape(e) + r"\n", "", s, flags=re.S)
    return "\n".join(l for l in s.split("\n") if not l.endswith(CHECK_TAG))


def next_sub(s, sec, start, end):
    nums = [int(m) for m in re.findall(rf"^### {sec}\.(\d+)", s[start:end], flags=re.M)]
    return max(nums, default=0) + 1


def check_text(t, delim='"""'):
    """Strip outer newlines; the snippet must not contain the delimiter it is wrapped in."""
    assert delim not in t, f"snippet contains {delim}"
    return t.strip("\n")


def insert(bid, a):
    p = BUILDERS / f"build_{bid}.py"
    s = strip_old(p.read_text(encoding="utf-8"))
    m8 = re.search(r'\nmd\(r?"""\s*\n## 8\. Physical interpretation', s)
    m7 = re.search(r'## 7\. Visualization', s)
    assert m8 and m7, bid
    n7 = next_sub(s, 7, m7.start(), m8.start())
    lab = (f"\n{LAB_B}\nmd(r\"\"\"\n### 7.{n7} Interactive parameter laboratory: {a['lab_title']}\n\n{check_text(a['lab_md'])}\n\"\"\")\n\n"
           f"code(r'''\n{check_text(a['lab_code'], CODE_Q)}\n''')\n{LAB_E}\n")
    s = s[:m8.start()] + lab + s[m8.start():]
    m8 = re.search(r'## 8\. Physical interpretation', s)
    m9 = re.search(r'\nmd\(r?"""\s*\n## 9\. Exercises', s)
    assert m9, bid
    n8 = next_sub(s, 8, m8.start(), m9.start())
    rw = f"\n{RW_B}\nmd(r\"\"\"\n### 8.{n8} Real-world problem: {a['rw_title']}\n\n{check_text(a['rw_md'])}\n\"\"\")\n\n" \
         f"code(r'''\n{check_text(a['rw_code'], CODE_Q)}\n''')\n"
    if a.get("rw_md2"):
        rw += f"\nmd(r\"\"\"\n{check_text(a['rw_md2'])}\n\"\"\")\n"
    rw += f"{RW_E}\n"
    s = s[:m9.start()] + rw + s[m9.start():]
    checks = "\n".join(c + CHECK_TAG for c in a["checks"]) + "\n"
    anchor = "self_test_cell(B, r'''\n"
    if anchor in s:
        s = s.replace(anchor, anchor + checks, 1)
    else:
        assert s.count("checks = {}\n") == 1, bid
        s = s.replace("checks = {}\n", "checks = {}\n" + checks, 1)
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f"{bid}: 7.{n7} lab, 8.{n8} real-world, {len(a['checks'])} checks")


if __name__ == "__main__":
    for mod in sys.argv[1:]:
        spec = importlib.util.spec_from_file_location(mod, Path(__file__).parent / f"{mod}.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        only = None
        for bid, a in m.ADDS.items():
            insert(bid, a)
