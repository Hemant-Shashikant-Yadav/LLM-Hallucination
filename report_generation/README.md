# report_generation/ — M.Tech Dissertation Phase–I report

Builds `output/MTech_Dissertation_Report.docx` from the repository's own code, results and docs.
Every number in the report comes from a file in this repository; missing items are marked
`[TODO: …]` (highlighted) instead of being invented.

## Build

```bash
python report_generation/scripts/generate_figures.py   # 19 figures (300 DPI) + figures/derived_stats.json
python report_generation/scripts/expected_values.py    # expected (not measured) Objective 1-2 values -> figures/expected_values.json
python report_generation/scripts/build_docx.py         # .docx; Word updates TOC/LOF/LOT; then verification
python report_generation/scripts/build_docx.py --no-word   # without Microsoft Word (fields update on open)
python report_generation/scripts/verify_docx.py        # verification only
```

Needs `python-docx`, `matplotlib`, `numpy`, `pandas`, `scikit-learn`, `Pillow` (and `sympy` for the
answer reader the figure script reuses). The Word step (`scripts/update_fields.ps1`) needs Microsoft
Word on Windows; it fills the Contents, List of Figures and List of Tables, then saves a PDF copy
beside the `.docx` for checking.

## Files

| Path | What it is |
|---|---|
| `audit_summary.md` | Phase 1 audit: architecture, files, models, dependencies, datasets, every stored result, and what is missing |
| `templates/first_pages.docx(.docx)` | College front pages (title, certificate, approval sheet, declaration, acknowledgement) |
| `chapters/00_…06_*.md` | The report text, one file per part |
| `scripts/generate_figures.py` | Diagrams drawn from the architecture; charts computed from `evaluation/results/` and `data/` |
| `scripts/expected_values.py` | Expected (not measured) values for the pending Objective 1–2 results (Tables 4.11–4.14), with the model's validation against the stored runs |
| `scripts/build_docx.py` | Markdown → Word, with the template's front pages first |
| `scripts/update_fields.ps1` | Word automation: update fields, paginate, export PDF |
| `scripts/verify_docx.py` | Checks page setup, breaks, embeds, fields, captions, references, `[TODO]` count |
| `figures/` | `fig_*.png` (300 DPI), `equations/` (rendered equations), `derived_stats.json` |
| `output/` | The `.docx`, a PDF copy, `build_manifest.json`, `verification_report.md` |

## Markdown conventions used by `build_docx.py`

| Syntax | Result |
|---|---|
| `<!-- section: front -->`, `<!-- section: chapter header="…" start=1 -->`, `<!-- section: back header="…" -->` | New section: Roman numbers (front) or Arabic (chapters, back matter), running header with a rule, none on the opening page |
| `<!-- toc -->`, `<!-- lof -->`, `<!-- lot -->` | Word `TOC` fields (contents, figures, tables) |
| `<!-- pagebreak -->` | New page (as "page break before" when a heading follows) |
| `# CHAPTER 2: …` / `## 2.1. …` / `### 2.1.1. …` | 16 pt centred / 14 pt / 12 pt bold headings (in the TOC) |
| `![Title](fig_x.png){#fig:label width=6}` | Figure (max 5.75 in wide) with caption `Figure 2.1: Title` below |
| `Table: Title {#tbl:label widths=1,2,3 font=10}` + pipe table | Caption `Table 2.1: Title` above, shaded header row, borders, header repeated on page breaks; `nonumber` for untitled lists |
| `$$ latex $$ {#eq:label}` | Display equation (mathtext, STIX), numbered `(2.1)` at the right |
| `@fig:label`, `@tbl:label`, `@eq:label` | "Figure 2.1", "Table 2.1", "(2.1)" |
| `[@key]` / `[@a; @b]` and `[@key]: entry` lines | IEEE citations `[n]`, numbered in order of first use; reference list at `<!-- references -->` |
| `**bold**`, `*italic*`, `` `code` ``, `H~sem~`, `10^−6^` | Inline formatting, subscript, superscript |
| ```` ``` ```` blocks | Consolas 9.5 pt in a light-grey box |
| `[TODO: …]` | Bold red text on yellow highlight |
