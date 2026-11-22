"""
Verify the built report: page setup, section and page breaks, image embeds, fields, captions,
cross-references, leftover Markdown and [TODO] placeholders. Writes output/verification_report.md.

Usage (repository root):
    python report_generation/scripts/verify_docx.py
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

RG = Path(__file__).resolve().parents[1]
DOCX = RG / "output" / "MTech_Dissertation_Report.docx"
MANIFEST = RG / "output" / "build_manifest.json"
REPORT = RG / "output" / "verification_report.md"
CHAPTERS = RG / "chapters"

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def body_text(doc) -> str:
    parts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                parts.append(c.text)
    return "\n".join(parts)


def main() -> int:
    if not DOCX.exists():
        print("Missing", DOCX)
        return 1
    doc = Document(str(DOCX))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    results: list[tuple[str, bool, str]] = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    # 1. Page setup of the report sections (template sections keep their own top/bottom margins)
    secs = doc.sections
    report_secs = secs[5:] if len(secs) > 5 else secs
    bad = []
    for i, s in enumerate(report_secs, 5):
        dims = (round(s.page_width.inches, 2), round(s.page_height.inches, 2), round(s.left_margin.inches, 2),
                round(s.right_margin.inches, 2), round(s.top_margin.inches, 2), round(s.bottom_margin.inches, 2))
        if dims != (8.27, 11.69, 1.5, 1.0, 1.0, 1.0):
            bad.append((i, dims))
    check("A4 page and margins L1.5/R1.0/T1.0/B1.0 on report sections", not bad, f"{len(report_secs)} sections; off: {bad}")
    tmpl = [(round(s.left_margin.inches, 2), round(s.right_margin.inches, 2)) for s in secs[:5]]
    check("Template front pages keep their designed layout (A4)", all(
        round(s.page_width.inches, 2) == 8.27 for s in secs[:5]), f"template L/R margins kept: {tmpl}")

    # 2. Page numbering: Roman before Chapter 1, Arabic restarting at 1 on Chapter 1
    fmts = []
    for s in secs:
        pg = s._sectPr.find(qn("w:pgNumType"))
        fmt = pg.get(qn("w:fmt")) if pg is not None else None
        fmts.append((fmt or "decimal", pg.get(qn("w:start")) if pg is not None else None))  # Word omits the default
    first_decimal = next((i for i, (f, _) in enumerate(fmts) if f == "decimal"), None)
    ok_num = first_decimal is not None and fmts[first_decimal][1] == "1" and all(
        f == "lowerRoman" for f, _ in fmts[:first_decimal]) and all(f == "decimal" for f, _ in fmts[first_decimal:]) \
        and all(st is None for _, st in fmts[first_decimal + 1:])
    check("Roman numerals in front matter, Arabic from 1 at Chapter 1", ok_num, str(fmts))

    # 3. Chapter openings: every chapter heading is in its own new-page section; headers suppressed there
    xml = zipfile.ZipFile(DOCX).read("word/document.xml").decode("utf-8")
    chapter_heads = [p.text for p in doc.paragraphs if p.style.name == "Report Heading 1"]
    chapters = [h for h in chapter_heads if h.startswith("CHAPTER")]
    check("Six chapter headings present", len(chapters) == 6, "; ".join(chapters))
    titlepg = sum(1 for s in secs if s.different_first_page_header_footer)
    check("Chapter/back sections suppress the header on their opening page", titlepg >= 9, f"{titlepg} sections with a distinct first page")
    page_breaks = xml.count('w:type="page"') + xml.count("<w:pageBreakBefore")
    section_breaks = xml.count("<w:sectPr")
    check("Page and section breaks present", page_breaks >= 6 and section_breaks >= 14,
          f"{page_breaks} page breaks (manual or before headings), {section_breaks} section properties")

    # 4. Images: every r:embed resolves to a non-empty media part
    z = zipfile.ZipFile(DOCX)
    rels = z.read("word/_rels/document.xml.rels").decode("utf-8")
    rel_map = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels))
    embeds = re.findall(r'r:embed="(rId\d+)"', xml)
    missing = [e for e in embeds if e not in rel_map]
    empty = []
    for e in embeds:
        t = rel_map.get(e)
        if t and not t.startswith("http"):
            name = "word/" + t if not t.startswith("/") else t[1:]
            try:
                if z.getinfo(name).file_size == 0:
                    empty.append(name)
            except KeyError:
                empty.append(name)
    inline_pics = xml.count("<wp:inline")
    exp_figs = len(manifest.get("figures_embedded", []))
    exp_eqs = len(manifest.get("equations_embedded", []))
    md_figs = sum(len(re.findall(r"^!\[", f.read_text(encoding="utf-8"), re.M)) for f in CHAPTERS.glob("0*.md"))
    md_eqs = sum(len(re.findall(r"^\$\$", f.read_text(encoding="utf-8"), re.M)) for f in CHAPTERS.glob("0*.md"))
    check("No missing or empty image embeds", not missing and not empty, f"{len(embeds)} embeds; missing {missing}; empty {empty}")
    check("All Markdown figures and equations embedded", inline_pics >= md_figs + md_eqs and exp_figs == md_figs and exp_eqs == md_eqs,
          f"inline pictures {inline_pics}; figures {exp_figs}/{md_figs}; equations {exp_eqs}/{md_eqs}")

    # 5. Fields: TOC, LOF, LOT and SEQ captions
    instr = re.findall(r"<w:instrText[^>]*>([^<]*)</w:instrText>", xml)
    tocs = [i for i in instr if i.strip().startswith("TOC")]
    seq_fig = [i for i in instr if "SEQ Figure" in i]
    seq_tab = [i for i in instr if "SEQ Table" in i]
    check("TOC, List of Figures and List of Tables fields present", len(tocs) == 3, " | ".join(t.strip() for t in tocs))
    caps = manifest.get("captions", [])
    n_fig_caps = sum(1 for c in caps if c.startswith("Figure"))
    n_tab_caps = sum(1 for c in caps if c.startswith("Table"))
    check("SEQ fields on every caption", len(seq_fig) == n_fig_caps and len(seq_tab) == n_tab_caps,
          f"Figure {len(seq_fig)}/{n_fig_caps}, Table {len(seq_tab)}/{n_tab_caps}")

    # 6. Caption numbering is consecutive within each chapter
    seq_ok = True
    last = {}
    for c in caps:
        m = re.match(r"(Figure|Table) ([0-9A-Z]+)\.(\d+):", c)
        if not m:
            seq_ok = False
            continue
        key = (m.group(1), m.group(2))
        if int(m.group(3)) != last.get(key, 0) + 1:
            seq_ok = False
        last[key] = int(m.group(3))
    check("Figure/table numbers consecutive per chapter", seq_ok, f"{n_fig_caps} figures, {n_tab_caps} tables")
    check("Every figure and table referenced in the text", not manifest.get("unreferenced_labels"),
          str(manifest.get("unreferenced_labels")))

    # 7. Text: no leftover Markdown / unresolved references; TODO placeholders counted
    text = body_text(doc)
    leftovers = re.findall(r"@(?:fig|tbl|eq):[\w-]+|\[@[\w-]+|\{#|\?\?|\*\*|\$\$", text)
    check("No unresolved references or leftover Markdown", not leftovers, str(sorted(set(leftovers))[:10]))
    todos = re.findall(r"\[TODO:[^\]]*\]", text)
    check("[TODO] placeholders counted (missing items from the repository)", True, f"{len(todos)} placeholders")
    cites = sorted({int(n) for n in re.findall(r"\[(\d{1,3})\]", text)})
    nref = manifest.get("references_count", 0)
    check("Citations [1]..[n] all resolve to the reference list", cites and max(cites) == nref and len(cites) >= nref,
          f"{nref} references; highest citation [{max(cites) if cites else 0}]")
    check("No bibliography entry uncited / no citation without entry",
          not manifest.get("uncited_bib_entries") and not manifest.get("citations_without_entry"),
          f"uncited {manifest.get('uncited_bib_entries')}; missing {manifest.get('citations_without_entry')}")

    # 8. Fonts of the report styles
    fonts_ok = all(doc.styles[s].font.name in ("Times New Roman", "Consolas") for s in
                   ("Report Body", "Report Heading 1", "Report Heading 2", "Report Heading 3", "Report Caption",
                    "Report Table Text", "Report Code"))
    sizes = {s: doc.styles[s].font.size.pt for s in ("Report Body", "Report Heading 1", "Report Heading 2",
                                                     "Report Heading 3", "Report Code")}
    check("Fonts and sizes (TNR 12/16/14/12, Consolas 9.5)", fonts_ok and sizes == {
        "Report Body": 12.0, "Report Heading 1": 16.0, "Report Heading 2": 14.0, "Report Heading 3": 12.0,
        "Report Code": 9.5}, str(sizes))

    # 9. Front pages metadata
    meta = manifest.get("metadata_present", {})
    check("Front-page metadata present", meta and all(meta.values()), str(meta))
    check("Word updated fields and paginated", str(manifest.get("word_update", "")).startswith("ok"),
          str(manifest.get("word_update")))

    words = len(re.findall(r"\b\w+\b", text))
    abstract = ""
    paras = [p.text for p in doc.paragraphs]
    if "ABSTRACT" in paras:
        i = paras.index("ABSTRACT") + 1
        buf = []
        while i < len(paras) and not paras[i].startswith("LIST OF") and not paras[i].startswith("Keywords"):
            buf.append(paras[i])
            i += 1
        abstract = " ".join(buf)
    abs_words = len(re.findall(r"\b[\w.%:-]+\b", abstract))
    check("Abstract length 250–350 words", 250 <= abs_words <= 350, f"{abs_words} words")

    passed = sum(1 for _, ok, _ in results if ok)
    lines = ["# Verification report", "", f"File: `{DOCX.relative_to(RG.parent)}`", "",
             f"**{passed} of {len(results)} checks passed.** Body words ≈ {words:,}; [TODO] placeholders: {len(todos)}.", "",
             "| Check | Result | Detail |", "|---|---|---|"]
    for name, ok, detail in results:
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail.replace('|', '/')[:300]} |")
    lines += ["", "## [TODO] placeholders", ""] + [f"- {t}" for t in todos]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Verification: {passed}/{len(results)} checks passed; {len(todos)} TODO placeholders; report -> {REPORT.relative_to(RG.parent)}")
    for name, ok, detail in results:
        if not ok:
            print(f"  FAIL {name}: {detail[:200]}")
    return 0 if passed == len(results) else 2


if __name__ == "__main__":
    sys.exit(main())
