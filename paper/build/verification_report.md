# Scopus Manuscript Verification Report

- **Manuscript DOCX:** `paper\build\Scopus_Manuscript.docx`
- **Rendered PDF:** `paper\build\Scopus_Manuscript.pdf` (8 A4 pages)
- **Verification Result:** **11 / 11 checks passed**
- **Total Document Word Count:** ~7,049 words (Abstract: 235 words)

| Check | Status | Detail |
|---|---|---|
| DOCX and PDF outputs exist | PASS | docx=True, pdf=True |
| Page count in IEEE conference target (6-8 pages) | PASS | 8 pages (A4 2-col) |
| Zero [TODO] placeholders across manuscript and scripts | PASS | hits=[] |
| Zero IEEE template sample boilerplate remaining | PASS | found=[] |
| Author privacy check (only Chougule & Shikalgar, zero forbidden names) | PASS | authors=['Sakshi Sunil Chougule', 'A. J. Shikalgar'], forbidden=[] |
| Zero leftover Markdown/LaTeX syntax or broken math tokens | PASS | hits=[] |
| All 5 figures, 5 tables, 4 OMML equations, and Algorithm 1 built cleanly | PASS | figs=5/5, tabs=5/5, omath=4/4, alg=True |
| Every figure, table, equation, and algorithm cited in prose | PASS | figs=True, tabs=True, eqs=True, alg=True |
| Citations [1]..[30] sequential with zero uncited entries | PASS | refs=30, uncited=[], unique_cites=30 |
| Abstract word count in IEEE range (150-250 words) | PASS | 235 words |
| All headline metrics match paper_metrics.json ground truth | PASS | checked=14, missing=[] |
