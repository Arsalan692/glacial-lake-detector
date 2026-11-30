# Paper (IEEE, LaTeX)

- `main.tex`: the paper (IEEEtran, conference format). `refs.bib`: references (DOIs checked against Crossref on 1 Dec 2026).
- `tables/*.tex`: made by `python paper/make_tables.py` from `results/*.csv`. Never type numbers into them by hand; rerun the script.
- `figures/`: copies of `figures/*.png` and `docs/journal/img/basins_overview.jpg`.
- `python paper/check_tex.py`: quick checks (braces, environments, citations, labels, files) without LaTeX.

**Overleaf:** New Project → Upload Project → choose the zip of this folder (main.tex, refs.bib, tables/, figures/). Compiler: pdfLaTeX. Before submitting: fill in the roll numbers in `main.tex`.
