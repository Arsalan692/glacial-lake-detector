"""Quick structural checks of the paper sources (no LaTeX needed): braces, environments,
dollar signs, bare underscores, citations against refs.bib, and labels against refs.

Run from the repository root:  python paper/check_tex.py
"""
import glob
import re

files = ["paper/main.tex"] + sorted(glob.glob("paper/tables/*.tex"))
ok = True
for f in files:
    s = open(f, encoding="utf-8").read()
    s2 = re.sub(r"\\[{}%$&_]", "", s)
    s2 = re.sub(r"(?<!\\)%.*", "", s2)
    if s2.count("{") != s2.count("}"):
        print(f, "unbalanced braces", s2.count("{"), s2.count("}")); ok = False
    b, e = re.findall(r"\\begin\{(\w+\*?)\}", s2), re.findall(r"\\end\{(\w+\*?)\}", s2)
    if sorted(b) != sorted(e):
        print(f, "environment mismatch", b, e); ok = False
    for line in s.splitlines():
        if "&" in line and not line.lstrip().startswith("%") and not line.rstrip().endswith(chr(92) * 2):
            print(f, "table row not ending in two backslashes:", line[:70]); ok = False
    if s2.count("$") % 2:
        print(f, "odd number of $"); ok = False
    bare = re.sub(r"\$[^$]*\$|\\(url|nolinkurl|label|ref|input|cite|includegraphics|bibliography|bibliographystyle|graphicspath)(\[[^]]*\])?\{[^}]*\}", "", s2)
    if re.search(r"_", bare):
        print(f, "bare underscore near:", bare[bare.index("_") - 40: bare.index("_") + 20]); ok = False

main = open("paper/main.tex", encoding="utf-8").read()
alltex = "".join(open(f, encoding="utf-8").read() for f in files)
cites = {c.strip() for g in re.findall(r"\\cite\{([^}]*)\}", main) for c in g.split(",")}
bib = set(re.findall(r"@\w+\{([^,]+),", open("paper/refs.bib", encoding="utf-8").read()))
labels = set(re.findall(r"\\label\{([^}]*)\}", alltex))
refs = set(re.findall(r"\\ref\{([^}]*)\}", alltex))
for name, bad in [("citations missing in refs.bib", cites - bib), ("refs.bib entries never cited", bib - cites),
                  ("references to undefined labels", refs - labels), ("labels never referenced", labels - refs)]:
    if bad:
        print(name + ":", sorted(bad)); ok = ok and name.startswith(("refs.bib", "labels"))
for inp in re.findall(r"\\input\{([^}]*)\}", main):
    try:
        open("paper/" + inp, encoding="utf-8")
    except OSError:
        print("missing input file", inp); ok = False
for g in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", main):
    try:
        open("paper/figures/" + g, "rb")
    except OSError:
        print("missing figure", g); ok = False
print("CHECK OK" if ok else "CHECK FOUND PROBLEMS")
