"""Mark a notebook as developed in README.md and syllabus/notebook_specifications.md.

Usage: python tools/mark_done.py <ID> <notebook path relative to repo root>
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb_id, nb_path = sys.argv[1], sys.argv[2]

readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8")
pattern = re.compile(rf"^(\| [^|]* \| {re.escape(nb_id)} \| )(.+?)( \| )⏳( \|)$", re.M)
m = pattern.search(text)
if m:
    title = m.group(2)
    title = re.sub(r"^\[(.*)\]\(.*\)$", r"\1", title)
    plain, extra = (title.split(" *(", 1) + [""])[:2]
    extra = f" *({extra}" if extra else ""
    text = text[: m.start()] + f"{m.group(1)}[{plain}]({nb_path}){extra}{m.group(3)}✅{m.group(4)}" + text[m.end():]
    readme.write_text(text, encoding="utf-8", newline="\n")
    print("README updated")
else:
    print("README row not found or already done")

spec = ROOT / "syllabus" / "notebook_specifications.md"
s = spec.read_text(encoding="utf-8")
s2 = re.sub(rf"^(### {re.escape(nb_id)} .*?) ⏳$", r"\1 ✅", s, flags=re.M)
if s2 != s:
    spec.write_text(s2, encoding="utf-8", newline="\n")
    print("spec updated")
