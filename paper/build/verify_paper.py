"""
Programmatic verification of the Scopus IEEE conference manuscript:
checks build integrity, template cleanup, forbidden names, [TODO] markers,
leftover Markdown/LaTeX, sequential citations [1]..[31], figures/tables/equations,
PDF page count (target 6-8), and ground-truth metric consistency against paper_metrics.json.

Outputs: paper/build/verification_report.md
Usage: python paper/build/verify_paper.py
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
DOCX_PATH = PAPER_DIR / "build" / "Scopus_Manuscript.docx"
PDF_PATH = PAPER_DIR / "build" / "Scopus_Manuscript.pdf"
MANIFEST_PATH = PAPER_DIR / "build" / "build_manifest.json"
METRICS_PATH = PAPER_DIR / "experiments" / "paper_metrics.json"
REPORT_PATH = PAPER_DIR / "build" / "verification_report.md"


def extract_all_docx_text(docx_path: Path) -> tuple[str, str, list[str]]:
    doc = Document(str(docx_path))
    parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                parts.append(cell.text)
    xml = zipfile.ZipFile(docx_path).read("word/document.xml").decode("utf-8")
    # Also extract full plain text from XML (captures OMML equations & runs)
    raw_xml_text = " ".join(re.findall(r"<(?:w|m):t[^>]*>([^<]*)</(?:w|m):t>", xml))
    return "\n".join(parts), xml, [raw_xml_text]


def pdf_page_count_from_bytes(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    # Count /Type /Page objects cleanly (excluding /Pages)
    matches = re.findall(rb"/Type\s*/Page(?![a-zA-Z])", data)
    return len(matches)


def main() -> int:
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = ""):
        results.append((name, bool(ok), detail))

    check("DOCX and PDF outputs exist", DOCX_PATH.exists() and PDF_PATH.exists(),
          f"docx={DOCX_PATH.exists()}, pdf={PDF_PATH.exists()}")
    if not DOCX_PATH.exists():
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    body_txt, doc_xml, xml_chunks = extract_all_docx_text(DOCX_PATH)
    full_xml_txt = xml_chunks[0]

    # 1. Page count in target 6-8 pages
    n_pages = pdf_page_count_from_bytes(PDF_PATH) if PDF_PATH.exists() else 0
    check("Page count in IEEE conference target (6-8 pages)", 6 <= n_pages <= 8, f"{n_pages} pages (A4 2-col)")

    # 2. Zero [TODO] and zero template sample leftovers
    all_paper_files = list((PAPER_DIR / "build").glob("*.md")) + list((PAPER_DIR / "experiments").glob("*.py"))
    todo_hits = re.findall(r"\[TODO[^\]]*\]|\bTODO\b", body_txt, flags=re.I)
    for pf in all_paper_files:
        if pf.name == "verification_report.md":
            continue
        todo_hits.extend(re.findall(r"\[TODO[^\]]*\]", pf.read_text(encoding="utf-8"), flags=re.I))
    check("Zero [TODO] placeholders across manuscript and scripts", len(todo_hits) == 0, f"hits={todo_hits}")

    tmpl_phrases = [
        "This electronic document is a",
        "Selecting a Template",
        "Maintaining the Integrity of the Specifications",
        "Prepare Your Paper Before Styling",
        "G. Eason",
        "Y. Yorozu",
        "1st Given Name",
        "Table Type Styles",
        "Paper Title*",
    ]
    tmpl_found = [s for s in tmpl_phrases if s in body_txt]
    check("Zero IEEE template sample boilerplate remaining", len(tmpl_found) == 0, f"found={tmpl_found}")

    # 3. Forbidden author / name check across entire paper/ folder
    forbidden = []
    for p in PAPER_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".md", ".py", ".json", ".txt") and p.name != "verify_paper.py":
            t = p.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"hemant|yadav", t, flags=re.I):
                forbidden.append(str(p.relative_to(ROOT)))
    if re.search(r"hemant|yadav", full_xml_txt, flags=re.I):
        forbidden.append("Scopus_Manuscript.docx")
    check("Author privacy check (only Chougule & Shikalgar, zero forbidden names)",
          len(forbidden) == 0 and "Sakshi Sunil Chougule" in body_txt and "A. J. Shikalgar" in body_txt,
          f"authors={manifest.get('authors')}, forbidden={forbidden}")

    # 4. Leftover Markdown / raw LaTeX tokens check (allow superscript statistical ** p < 0.01)
    bad_syntax = re.findall(r"\[@[a-zA-Z0-9_]+|\{#(?:fig|tab):|\*\*[A-Za-z0-9]|\$\$|\\quad|\\theta|\\phi|\\mathcal|\\times|\\to|\bAUPR\b", full_xml_txt)
    check("Zero leftover Markdown/LaTeX syntax or broken math tokens", len(bad_syntax) == 0, f"hits={bad_syntax[:10]}")

    # 5. Embedded images, tables, equations, algorithm
    z = zipfile.ZipFile(DOCX_PATH)
    rels = z.read("word/_rels/document.xml.rels").decode("utf-8")
    rel_map = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels))
    embeds = re.findall(r'r:embed="(rId\d+)"', doc_xml)
    missing_emb = [e for e in embeds if e not in rel_map]
    omath_cnt = len(re.findall(r"<m:oMath\b", doc_xml))
    figs_ok = len(manifest.get("figures_embedded", [])) == 5 and len(embeds) == 5 and not missing_emb
    tabs_ok = manifest.get("tables_built", []) == ["tab_related", "tab_headline", "tab_l1", "tab_ablation", "tab_cases"]
    alg_ok = "Algorithm 1: Defense-in-Depth Mitigation State Machine" in body_txt
    eq_ok = omath_cnt == 4 and manifest.get("equations_built") == 4
    check("All 5 figures, 5 tables, 4 OMML equations, and Algorithm 1 built cleanly",
          figs_ok and tabs_ok and alg_ok and eq_ok,
          f"figs={len(embeds)}/5, tabs={len(manifest.get('tables_built', []))}/5, omath={omath_cnt}/4, alg={alg_ok}")

    # Cite check for Fig. 1..5, Table I..V, Eq. (1)..(4) / numbered eqs (1)..(4), and Algorithm 1
    compact_txt = re.sub(r"\s+", " ", full_xml_txt)
    prose_checks = [
        all(f"Fig. {i}" in body_txt for i in range(1, 6)),
        all(f"Table {r}" in body_txt for r in ("I", "II", "III", "IV", "V")),
        all(f"({i})" in compact_txt for i in range(1, 5)) and all(f"Eq. ({i})" in body_txt for i in range(1, 4)),
        "Algorithm 1" in body_txt,
    ]
    check("Every figure, table, equation, and algorithm cited in prose", all(prose_checks),
          f"figs={prose_checks[0]}, tabs={prose_checks[1]}, eqs={prose_checks[2]}, alg={prose_checks[3]}")

    # 6. Citations [1]..[31] sequential order & 100% coverage
    n_refs = manifest.get("references_count", 0)
    uncited = manifest.get("uncited_references", [])
    cite_nums = sorted({int(x) for x in re.findall(r"\[(\d{1,2})\]", body_txt)})
    cites_ok = (n_refs == 31 and not uncited and cite_nums == list(range(1, 32)))
    check("Citations [1]..[31] sequential with zero uncited entries", cites_ok,
          f"refs={n_refs}, uncited={uncited}, unique_cites={len(cite_nums)}")

    # 7. Abstract word count check (150-250 words)
    abs_m = re.search(r"Abstract\u2014(.+?)\nIndex Terms\u2014", body_txt, flags=re.S)
    abs_words = len(re.findall(r"\b[\w.%:-]+\b", abs_m.group(1))) if abs_m else 0
    check("Abstract word count in IEEE range (150-250 words)", 150 <= abs_words <= 250, f"{abs_words} words")

    # 8. Quantitative ground-truth cross-check against paper_metrics.json
    pb = metrics["paired_benchmarks"]
    dev = metrics["dev_iterations"]
    l1 = metrics["layer1_uncertainty"]
    v8 = metrics["v8"]
    cc = v8["cost"]["qwen_gsm8k_heldout"]
    expected_tokens = [
        f"{v8['qwen_gsm8k_heldout']['raw_pct']:.1f}",
        f"{v8['qwen_gsm8k_heldout']['fw_pct']:.1f}",
        f"{v8['llama32_gsm8k_heldout']['raw_pct']:.1f}",
        f"{v8['llama32_gsm8k_heldout']['fw_pct']:.1f}",
        f"{v8['qwen_reasoning_pooled']['fw_pct']:.1f}",
        f"{v8['popqa_both_models']['raw_pct']:.1f}",
        f"{v8['popqa_both_models']['fw_pct']:.1f}",
        f"{pb['qwen_gsm8k_v7']['fw_pct']:.1f}",
        f"{dev['v3_gsm8k']['fw_pct']:.1f}",
        f"{pb['qwen_tqa_v5_truthful']['fw_pct']:.1f}",
        f"{pb['phase1_llama2_tqa_truthful']['raw_pct']:.1f}",
        f"{pb['phase1_llama2_tqa_truthful']['fw_pct']:.1f}",
        f"{l1['v8_qwen_gsm8k_heldout']['auroc']:.3f}",
        f"{l1['v8_llama32_gsm8k_heldout']['auroc']:.3f}",
        f"{l1['v8_qwen_tqa']['auroc']:.3f}",
        f"{l1['qwen_gsm8k_v7']['auroc']:.3f}",
        f"{l1['llama2_tqa']['auroc']:.3f}",
        f"{cc['fw_mean_s']:.2f}",
        f"{cc['routes']['safe']['fw_acc_pct']:.1f}",
        f"{metrics['scoring_flips_audit']['total_flips']}",
    ]
    # Inline math is split into several Word runs, so also search the paragraph text.
    body_compact = re.sub(r"\s+", " ", body_txt)
    missing_vals = [v for v in expected_tokens if v not in compact_txt and v not in body_compact]
    check("All headline metrics match paper_metrics.json ground truth", len(missing_vals) == 0,
          f"checked={len(expected_tokens)}, missing={missing_vals}")

    # Body word count
    total_words = len(re.findall(r"\b\w+\b", body_txt))

    passed = sum(1 for _, ok, _ in results if ok)
    lines = [
        "# Scopus Manuscript Verification Report",
        "",
        f"- **Manuscript DOCX:** `{DOCX_PATH.relative_to(ROOT)}`",
        f"- **Rendered PDF:** `{PDF_PATH.relative_to(ROOT)}` ({n_pages} A4 pages)",
        f"- **Verification Result:** **{passed} / {len(results)} checks passed**",
        f"- **Total Document Word Count:** ~{total_words:,} words (Abstract: {abs_words} words)",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in results:
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail.replace('|', '/')} |")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Verification complete: {passed}/{len(results)} passed | {n_pages} pages | {total_words} words -> {REPORT_PATH.relative_to(ROOT)}")
    for name, ok, detail in results:
        if not ok:
            print(f"  FAIL: {name} -> {detail}")
    return 0 if passed == len(results) else 2


if __name__ == "__main__":
    sys.exit(main())
