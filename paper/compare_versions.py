"""Checks that a rewrite of paper/main.tex changed wording only.

Usage (from the repository root):  python paper/compare_versions.py OLD.tex [NEW.tex]
NEW defaults to paper/main.tex. Compares every number, citation key, reference, label,
included file, environment and section heading; prints OK or what was added/removed.
"""
import collections
import re
import sys

old = open(sys.argv[1], encoding="utf-8").read().replace("\r\n", "\n")
new = open(sys.argv[2] if len(sys.argv) > 2 else "paper/main.tex", encoding="utf-8").read().replace("\r\n", "\n")

BS = re.escape(chr(92))
PATTERNS = {
    "numbers": r"(?<![A-Za-z])\d[\d,.{}]*\d|(?<![A-Za-z\d.])\d(?![\d.])",
    "cite keys": BS + r"cite\{([^}]*)\}",
    "refs": BS + r"ref\{([^}]*)\}",
    "labels": BS + r"label\{([^}]*)\}",
    "inputs/figures": BS + r"(?:input|includegraphics)(?:\[[^]]*\])?\{([^}]*)\}",
    "environments": BS + r"begin\{([^}]*)\}",
    "section headings": BS + r"(?:sub)?section\*?\{([^}]*)\}",
}
same = True
for name, pat in PATTERNS.items():
    a, b = collections.Counter(re.findall(pat, old)), collections.Counter(re.findall(pat, new))
    if a == b:
        print(f"OK    {name} ({sum(a.values())})")
    else:
        same = False
        print(f"DIFF  {name}: only in old {dict(a - b)} | only in new {dict(b - a)}")
print("words old / new:", len(old.split()), "/", len(new.split()))
print("ALL SAME" if same else "SOMETHING CHANGED: check the lines above")
