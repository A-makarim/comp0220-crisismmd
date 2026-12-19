# Report

ACM `acmart` (acmsmall, single column) source of the coursework report.

```
report/
├── main.tex          # report
├── references.bib    # bibliography
└── figures/          # copies of the figures used, from results/figures/
```

## Building

On Overleaf: create a new project, upload the contents of this folder (keeping
`figures/`), set the main document to `main.tex` and compile with pdfLaTeX. The
`acmart` class is part of TeX Live, so no template files are needed.

Locally, with a TeX distribution:

```bash
latexmk -pdf main.tex
```

## Updating figures

The figures are produced by the scripts in `scripts/` and written to
`results/figures/`. After re-running an analysis, copy the changed files into
`report/figures/`.
