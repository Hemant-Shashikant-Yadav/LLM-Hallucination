"""
Build the M.Tech Dissertation Phase-I report (.docx) from the chapter Markdown files.

Steps
  1. Open templates/first_pages.docx(.docx) and update its front pages with METADATA.
  2. Append the Contents (TOC field), Abstract, List of Figures / Tables (TOC \\c fields),
     Abbreviations and Symbols, the six chapters, References and the Annexures.
  3. Convert Markdown: headings, paragraphs, lists, pipe tables (shaded header, borders,
     captions above), figures (300 DPI PNGs, captions below), display equations (rendered
     with matplotlib mathtext, numbered per chapter), code blocks (Consolas 9.5 pt in a
     grey box), IEEE citations [n] in order of first use, and @fig/@tbl/@eq references.
  4. Page setup (A4; margins L 1.5 in, R/T/B 1.0 in), Roman page numbers for the front
     matter, Arabic from Chapter 1, running chapter headers with a rule (none on chapter
     opening pages or front matter).
  5. Save, optionally let Microsoft Word update the TOC/LOF/LOT fields (scripts/update_fields.ps1),
     then run scripts/verify_docx.py.

Usage (repository root):
    python report_generation/scripts/build_docx.py            # build + Word field update + verify
    python report_generation/scripts/build_docx.py --no-word  # skip Word (fields update on open)
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.style import WD_STYLE_TYPE  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_LINE_SPACING  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402

RG = Path(__file__).resolve().parents[1]
ROOT = RG.parent
TEMPLATE_CANDIDATES = [RG / "templates" / "first_pages.docx", RG / "templates" / "first_pages.docx.docx"]
CHAPTERS = RG / "chapters"
FIGURES = RG / "figures"
EQ_DIR = FIGURES / "equations"
OUTPUT = RG / "output" / "MTech_Dissertation_Report.docx"
BUILD_INFO = RG / "output" / "build_manifest.json"

METADATA = {
    "title": "HALLUCINATION MITIGATION IN LARGE LANGUAGE MODELS",
    "report_type": "A DISSERTATION PHASE–I REPORT",
    "student": "Ms. SAKSHI SUNIL CHOUGULE",
    "urn": "1025230001",
    "guide": "Dr. A. J. Shikalgar",
    "hod": "Dr. S. S. Sayyad",
    "director": "Dr. L. Y. Waghmode",
    "pg_project_coordinator": "Dr. Prashant S. Mali",
    "pg_coordinator": "Dr. A. B. Shikalgar",
    "institution": "Annasaheb Dange College of Engineering and Technology, Ashta",
    "affiliation": "Shivaji University, Kolhapur",
    "academic_year": "2026-27",
}
# Text fixes applied to the template's front pages (old -> new)
TEMPLATE_FIXES = [
    ("carried out by the him/her under", "carried out by the candidate under"),
    ("Chougule(1025230001)", "Chougule (1025230001)"),
]

FONT = "Times New Roman"
CODE_FONT = "Consolas"
TEXT_WIDTH_IN = 8.27 - 1.5 - 1.0          # A4 width minus left and right margins
MAX_FIG_WIDTH_IN = 5.75
MAX_FIG_HEIGHT_IN = 8.3
HEADER_FILL = "D9E2F3"
BORDER_COLOR = "7F7F7F"
TODO_RE = re.compile(r"\[TODO:[^\]]*\]")


# ═════════════════════════════════════════════════════════════════════════════════════════
# Low-level XML helpers
# ═════════════════════════════════════════════════════════════════════════════════════════

def set_run_font(run, name=FONT, size=None, bold=None, italic=None, color=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def style_fonts(style, name=FONT):
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]


def add_field(paragraph, instr: str, result: str = "", bold=False, size=None, italic=False):
    """Insert a complex field (begin / instrText / separate / result / end)."""
    def fld(kind):
        r = paragraph.add_run()
        set_run_font(r, size=size, bold=bold, italic=italic)
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), kind)
        if kind == "begin":
            fc.set(qn("w:dirty"), "true")
        r._element.append(fc)
        return r
    fld("begin")
    r = paragraph.add_run()
    set_run_font(r, size=size, bold=bold, italic=italic)
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r._element.append(it)
    fld("separate")
    r = paragraph.add_run(result)
    set_run_font(r, size=size, bold=bold, italic=italic)
    fld("end")


def para_border_bottom(paragraph, sz=6, color="808080", space=1):
    ppr = paragraph._element.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), str(sz))
    b.set(qn("w:space"), str(space))
    b.set(qn("w:color"), color)
    pbdr.append(b)
    ppr.append(pbdr)


def add_tab_stop(paragraph_format_or_style_pf, pos_in, align="right", leader=None):
    from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
    al = {"right": WD_TAB_ALIGNMENT.RIGHT, "center": WD_TAB_ALIGNMENT.CENTER, "left": WD_TAB_ALIGNMENT.LEFT}[align]
    ld = {None: WD_TAB_LEADER.SPACES, "dots": WD_TAB_LEADER.DOTS}[leader]
    paragraph_format_or_style_pf.tab_stops.add_tab_stop(Inches(pos_in), al, ld)


def set_cell_shading(cell, fill):
    tcpr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def set_cell_margins(cell, top=50, bottom=50, left=80, right=80):
    tcpr = cell._element.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for side, v in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tcpr.append(mar)


def set_table_borders(table, color=BORDER_COLOR, sz=4):
    tblpr = table._element.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), color)
        borders.append(e)
    tblpr.append(borders)


def set_table_fixed(table, widths_in):
    tblpr = table._element.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblpr.append(layout)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(sum(widths_in) * 1440)))
    tw.set(qn("w:type"), "dxa")
    old = tblpr.find(qn("w:tblW"))
    if old is not None:
        tblpr.remove(old)
    tblpr.append(tw)
    grid = table._element.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths_in):
        gc.set(qn("w:w"), str(int(w * 1440)))
    for row in table.rows:
        for cell, w in zip(row.cells, widths_in):
            cell.width = Inches(w)


def repeat_header(row):
    trpr = row._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trpr.append(h)


def cant_split(row):
    trpr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:cantSplit")
    e.set(qn("w:val"), "true")
    trpr.append(e)


def set_pgnum(section, fmt=None, start=None):
    sectpr = section._sectPr
    pg = sectpr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        # keep schema order: pgNumType comes after pgMar/pgBorders/lnNumType and before cols
        cols = sectpr.find(qn("w:cols"))
        if cols is not None:
            cols.addprevious(pg)
        else:
            sectpr.append(pg)
    if fmt:
        pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))
    elif pg.get(qn("w:start")) is not None:
        # a copied sectPr may carry the previous section's restart; numbering must continue
        del pg.attrib[qn("w:start")]


def clear_story(story):
    """Remove all block content of a header/footer part."""
    el = story._element
    for child in list(el):
        el.remove(child)


def page_number_paragraph(story, size=11):
    p = story.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    add_field(p, "PAGE", "1", size=size)
    return p


# ═════════════════════════════════════════════════════════════════════════════════════════
# Styles
# ═════════════════════════════════════════════════════════════════════════════════════════

def add_style(doc, name, base=None, size=12, bold=False, italic=False, align=None, before=0, after=6,
              line=1.0, keep_next=False, outline=None, font=FONT, page_break_before=False):
    styles = doc.styles
    try:
        st = styles[name]
    except KeyError:
        st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    if base:
        st.base_style = styles[base]
    st.font.size = Pt(size)
    st.font.bold = bold
    st.font.italic = italic
    style_fonts(st, font)
    pf = st.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if line == 1.0:
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    elif line == 1.5:
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    else:
        pf.line_spacing = line
    if align is not None:
        pf.alignment = align
    pf.keep_with_next = keep_next
    pf.widow_control = True
    pf.page_break_before = page_break_before
    if outline is not None:
        ppr = st.element.get_or_add_pPr()
        ol = OxmlElement("w:outlineLvl")
        ol.set(qn("w:val"), str(outline))
        ppr.append(ol)
    st.quick_style = True
    return st


def add_named_style_xml(doc, style_id, name, size=12, tab_in=None, indent_in=0.0, before=0, after=4,
                        bold=False):
    """Create built-in-named styles such as 'toc 1' and 'table of figures' with explicit formatting."""
    styles_el = doc.styles.element
    for s in styles_el.findall(qn("w:style")):
        if s.get(qn("w:styleId")) == style_id:
            styles_el.remove(s)
    st = OxmlElement("w:style")
    st.set(qn("w:type"), "paragraph")
    st.set(qn("w:styleId"), style_id)
    nm = OxmlElement("w:name")
    nm.set(qn("w:val"), name)
    st.append(nm)
    based = OxmlElement("w:basedOn")
    based.set(qn("w:val"), "Normal")
    st.append(based)
    nxt = OxmlElement("w:next")
    nxt.set(qn("w:val"), "Normal")
    st.append(nxt)
    ui = OxmlElement("w:uiPriority")
    ui.set(qn("w:val"), "39")
    st.append(ui)
    ppr = OxmlElement("w:pPr")
    if tab_in:
        tabs = OxmlElement("w:tabs")
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), "right")
        tab.set(qn("w:leader"), "dot")
        tab.set(qn("w:pos"), str(int(tab_in * 1440)))
        tabs.append(tab)
        ppr.append(tabs)
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), str(int(before * 20)))
    sp.set(qn("w:after"), str(int(after * 20)))
    sp.set(qn("w:line"), "276")
    sp.set(qn("w:lineRule"), "auto")
    ppr.append(sp)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:left"), str(int(indent_in * 1440)))
    ind.set(qn("w:right"), str(int(0.35 * 1440)))
    ppr.append(ind)
    st.append(ppr)
    rpr = OxmlElement("w:rPr")
    rf = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)
    rpr.append(rf)
    if bold:
        rpr.append(OxmlElement("w:b"))
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rpr.append(sz)
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(int(size * 2)))
    rpr.append(szcs)
    st.append(rpr)
    styles_el.append(st)


def define_styles(doc):
    J = WD_ALIGN_PARAGRAPH.JUSTIFY
    C = WD_ALIGN_PARAGRAPH.CENTER
    L = WD_ALIGN_PARAGRAPH.LEFT
    add_style(doc, "Report Body", size=12, align=J, after=6, line=1.5)
    add_style(doc, "Report List", size=12, align=J, after=3, line=1.5)
    add_style(doc, "Report Heading 1", size=16, bold=True, align=C, before=0, after=24, line=1.5,
              keep_next=True, outline=0)
    add_style(doc, "Report Heading 2", size=14, bold=True, align=L, before=18, after=6, line=1.5,
              keep_next=True, outline=1)
    add_style(doc, "Report Heading 3", size=12, bold=True, align=L, before=12, after=6, line=1.5,
              keep_next=True, outline=2)
    add_style(doc, "Report Title", size=16, bold=True, align=C, before=0, after=24, line=1.5, keep_next=True)
    add_style(doc, "Report Caption", size=11, align=C, before=4, after=12, line=1.0)
    add_style(doc, "Report Table Caption", size=11, align=C, before=12, after=6, line=1.0, keep_next=True)
    add_style(doc, "Report Figure", size=12, align=C, before=12, after=2, line=1.0, keep_next=True)
    add_style(doc, "Report Equation", size=12, align=L, before=6, after=6, line=1.0)
    add_style(doc, "Report Table Text", size=10.5, align=L, before=0, after=0, line=1.0)
    add_style(doc, "Report Code", size=9.5, align=L, before=0, after=0, line=1.0, font=CODE_FONT)
    add_style(doc, "Report Reference", size=11, align=J, before=0, after=6, line=1.15)
    add_style(doc, "Report Header", size=10, italic=True, align=WD_ALIGN_PARAGRAPH.RIGHT, before=0, after=0)
    add_style(doc, "Report TODO", size=12, bold=True, align=C, before=12, after=12, line=1.5)
    add_named_style_xml(doc, "TOC1", "toc 1", size=12, tab_in=TEXT_WIDTH_IN, indent_in=0.0, before=6, after=2,
                        bold=True)
    add_named_style_xml(doc, "TOC2", "toc 2", size=12, tab_in=TEXT_WIDTH_IN, indent_in=0.3, before=0, after=2)
    add_named_style_xml(doc, "TOC3", "toc 3", size=11.5, tab_in=TEXT_WIDTH_IN, indent_in=0.6, before=0, after=2)
    add_named_style_xml(doc, "TableofFigures", "table of figures", size=12, tab_in=TEXT_WIDTH_IN,
                        indent_in=0.0, before=0, after=4)


# ═════════════════════════════════════════════════════════════════════════════════════════
# Template front pages
# ═════════════════════════════════════════════════════════════════════════════════════════

def replace_in_paragraph(p, old: str, new: str) -> bool:
    runs = p.runs
    full = "".join(r.text for r in runs)
    idx = full.find(old)
    if idx < 0:
        return False
    pos = 0
    start_run = end_run = None
    for i, r in enumerate(runs):
        L = len(r.text)
        if start_run is None and idx < pos + L:
            start_run, start_off = i, idx - pos
        if start_run is not None and idx + len(old) <= pos + L:
            end_run, end_off = i, idx + len(old) - pos
            break
        pos += L
    if start_run is None or end_run is None:
        return False
    if start_run == end_run:
        t = runs[start_run].text
        runs[start_run].text = t[:start_off] + new + t[end_off:]
    else:
        t = runs[start_run].text
        runs[start_run].text = t[:start_off] + new
        for j in range(start_run + 1, end_run):
            runs[j].text = ""
        runs[end_run].text = runs[end_run].text[end_off:]
    return True


def iter_all_paragraphs(doc):
    for p in doc.paragraphs:
        yield p
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    yield p


def update_front_pages(doc, log: dict):
    fixes = []
    for old, new in TEMPLATE_FIXES:
        for p in iter_all_paragraphs(doc):
            if replace_in_paragraph(p, old, new):
                fixes.append(f"{old!r} -> {new!r}")
    # The template highlights one coordinator's name in red with an underline while every other
    # name is plain bold (an editing mark); normalise it so all names look the same.
    for p in iter_all_paragraphs(doc):
        if METADATA["pg_project_coordinator"].replace("Dr. ", "") not in p.text:
            continue
        for r in p.runs:
            rpr = r._element.rPr
            if rpr is None:
                continue
            col = rpr.find(qn("w:color"))
            und = rpr.find(qn("w:u"))
            if col is not None and col.get(qn("w:val"), "").upper() == "FF0000" and und is not None:
                rpr.remove(col)
                rpr.remove(und)
                fixes.append(f"removed red underline highlight from {r.text!r}")
    text = "\n".join(p.text for p in iter_all_paragraphs(doc))
    norm = lambda s: re.sub(r"[\s\-–—]+", " ", s).lower()  # noqa: E731
    checks = {}
    for k, v in METADATA.items():
        probe = v.replace("Ms. ", "").replace("Dr. ", "")
        checks[k] = norm(probe) in norm(text)
    log["template_fixes"] = fixes
    log["metadata_present"] = checks
    cp = doc.core_properties
    cp.title = METADATA["title"].title()
    cp.subject = "M.Tech Dissertation Phase-I Report"
    cp.author = METADATA["student"].replace("Ms. ", "").title()
    cp.keywords = "hallucination mitigation; large language models; semantic entropy; NLI; self-consistency"
    cp.comments = f"URN {METADATA['urn']}; Guide {METADATA['guide']}; {METADATA['institution']}"


def margins(section, left=1.5, right=1.0, top=1.0, bottom=1.0, header=0.5, footer=0.5, lr_only=False):
    section.left_margin = Inches(left)
    section.right_margin = Inches(right)
    if not lr_only:
        section.top_margin = Inches(top)
        section.bottom_margin = Inches(bottom)
        section.header_distance = Inches(header)
        section.footer_distance = Inches(footer)


# ═════════════════════════════════════════════════════════════════════════════════════════
# Markdown model
# ═════════════════════════════════════════════════════════════════════════════════════════

ATTR_RE = re.compile(r"\{([^{}]*)\}\s*$")
CITE_RE = re.compile(r"\[(@[\w-]+(?:\s*;\s*@[\w-]+)*)\](?!:)")
REF_RE = re.compile(r"@(fig|tbl|eq):([\w-]+)")
BIBDEF_RE = re.compile(r"^\[@([\w-]+)\]:\s*(.+)$")
FIG_RE = re.compile(r"^!\[(.*?)\]\((.*?)\)\s*(\{.*\})?\s*$")
EQ_RE = re.compile(r"^\$\$(.+?)\$\$\s*(\{.*\})?\s*$")
CAPTION_RE = re.compile(r"^Table:\s*(.+)$")


def parse_attrs(s: str | None) -> dict:
    out = {"label": None, "flags": set()}
    if not s:
        return out
    s = s.strip().strip("{}")
    for tok in s.split():
        if tok.startswith("#"):
            out["label"] = tok[1:]
        elif tok.startswith("."):
            out["flags"].add(tok[1:])
        elif "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
        else:
            out["flags"].add(tok)
    return out


@dataclass
class Numbering:
    labels: dict = field(default_factory=dict)        # "fig:arch" -> "2.1"
    kinds: dict = field(default_factory=dict)         # "fig:arch" -> "fig"
    first_in_chapter: set = field(default_factory=set)
    citations: list = field(default_factory=list)    # keys in order of first use
    bib: dict = field(default_factory=dict)
    used_refs: dict = field(default_factory=dict)


def full_label(kind: str, label: str | None) -> str:
    """'{#fig:arch}' and '{#arch}' both become 'fig:arch'."""
    label = label or ""
    return label if label.startswith(kind + ":") else f"{kind}:{label}"


def chapter_key(h1: str):
    m = re.match(r"CHAPTER\s+(\d+)", h1)
    if m:
        return m.group(1)
    m = re.match(r"ANNEXURE\s+([A-Z])", h1)
    if m:
        return m.group(1)
    return None


def prescan(files: list[Path]) -> Numbering:
    num = Numbering()
    counters = {}
    chap = None
    for f in files:
        in_code = False
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            m = BIBDEF_RE.match(line)
            if m:
                num.bib[m.group(1)] = m.group(2).strip()
                continue
            if line.startswith("# "):
                chap = chapter_key(ATTR_RE.sub("", line[2:]).strip())
                continue
            for cm in CITE_RE.finditer(line):
                for key in re.findall(r"@([\w-]+)", cm.group(1)):
                    if key not in num.citations:
                        num.citations.append(key)
            kind = label = None
            fm = FIG_RE.match(line)
            em = EQ_RE.match(line)
            tm = CAPTION_RE.match(line)
            if fm:
                a = parse_attrs(fm.group(3))
                kind, label = "fig", a["label"]
            elif em:
                a = parse_attrs(em.group(2))
                kind, label = "eq", a["label"]
            elif tm:
                a = parse_attrs(ATTR_RE.search(tm.group(1)).group(0) if ATTR_RE.search(tm.group(1)) else None)
                if "nonumber" in a["flags"]:
                    continue
                kind, label = "tbl", a["label"]
            if kind:
                if chap is None:
                    raise ValueError(f"{kind} {label} outside a numbered chapter in {f.name}")
                key = (kind, chap)
                full = full_label(kind, label)
                counters[key] = counters.get(key, 0) + 1
                if counters[key] == 1:
                    num.first_in_chapter.add(full)
                num.labels[full] = f"{chap}.{counters[key]}"
                num.kinds[full] = kind
    return num


# ═════════════════════════════════════════════════════════════════════════════════════════
# Inline rendering
# ═════════════════════════════════════════════════════════════════════════════════════════

INLINE_RE = re.compile(
    r"(\[TODO:[^\]]*\])"                      # 1 TODO
    r"|(\[(?:@[\w-]+(?:\s*;\s*@[\w-]+)*)\])"  # 2 citation
    r"|(@(?:fig|tbl|eq):[\w-]+)"              # 3 cross reference
    r"|\*\*(.+?)\*\*"                         # 4 bold
    r"|(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])"  # 5 italic
    r"|`([^`]+)`"                             # 6 code
    r"|~([^~\s][^~]*?)~"                      # 7 subscript
    r"|\^([^\^\s][^\^]*?)\^"                  # 8 superscript
)
ESC = {"\\*": "\u0001", "\\_": "\u0002", "\\\\": "\u0003", "\\~": "\u0004", "\\^": "\u0005"}
UNESC = {"\u0001": "*", "\u0002": "_", "\u0003": "\\", "\u0004": "~", "\u0005": "^"}


class Renderer:
    def __init__(self, doc, num: Numbering, log: dict):
        self.doc = doc
        self.num = num
        self.log = log
        self.chap = None
        self.ref_text = {"fig": "Figure", "tbl": "Table"}
        self.break_before_next = False

    # ── inline ────────────────────────────────────────────────────────────────────────────
    def resolve_ref(self, token: str) -> str:
        kind, label = token[1:].split(":", 1)
        key = f"{kind}:{label}"
        if key not in self.num.labels:
            self.log.setdefault("unresolved_refs", []).append(key)
            return f"[??{key}]"
        self.num.used_refs[key] = self.num.used_refs.get(key, 0) + 1
        n = self.num.labels[key]
        return f"({n})" if kind == "eq" else f"{self.ref_text[kind]} {n}"

    def cite(self, token: str) -> str:
        keys = re.findall(r"@([\w-]+)", token)
        parts = []
        for k in keys:
            if k not in self.num.bib:
                self.log.setdefault("missing_bib", []).append(k)
            parts.append(f"[{self.num.citations.index(k) + 1}]")
        return ", ".join(parts)

    def inline(self, p, text: str, size=None, base_bold=False, base_italic=False, font=FONT):
        if "<br>" in text:  # explicit line break (e.g. long table headers)
            for n, part in enumerate(text.split("<br>")):
                if n:
                    p.add_run().add_break()
                self.inline(p, part, size=size, base_bold=base_bold, base_italic=base_italic, font=font)
            return
        for k, v in ESC.items():
            text = text.replace(k, v)
        pos = 0

        def emit(s, bold=False, italic=False, code=False, sub=False, sup=False, todo=False):
            if not s:
                return
            for k, v in UNESC.items():
                s = s.replace(k, v)
            r = p.add_run(s)
            set_run_font(r, name=CODE_FONT if code else font, size=(size - 1 if code and size else
                                                                     (10.5 if code and not size else size)),
                         bold=bold or base_bold, italic=italic or base_italic)
            if sub:
                r.font.subscript = True
            if sup:
                r.font.superscript = True
            if todo:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
                r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
                r.bold = True

        for m in INLINE_RE.finditer(text):
            emit(text[pos:m.start()])
            if m.group(1):
                emit(m.group(1), todo=True)
            elif m.group(2):
                emit(self.cite(m.group(2)))
            elif m.group(3):
                emit(self.resolve_ref(m.group(3)))
            elif m.group(4) is not None:
                self.inline_nested(p, m.group(4), size, True, base_italic, emit)
            elif m.group(5) is not None:
                self.inline_nested(p, m.group(5), size, base_bold, True, emit)
            elif m.group(6) is not None:
                emit(m.group(6), code=True)
            elif m.group(7) is not None:
                emit(m.group(7), sub=True, italic=base_italic)
            elif m.group(8) is not None:
                emit(m.group(8), sup=True, italic=base_italic)
            pos = m.end()
        emit(text[pos:])

    def inline_nested(self, p, text, size, bold, italic, emit):
        """Bold/italic spans may contain refs, citations, italics or sub/superscripts."""
        pos = 0
        for m in INLINE_RE.finditer(text):
            emit(text[pos:m.start()], bold=bold, italic=italic)
            if m.group(1):
                emit(m.group(1), todo=True)
            elif m.group(2):
                emit(self.cite(m.group(2)), bold=bold, italic=italic)
            elif m.group(3):
                emit(self.resolve_ref(m.group(3)), bold=bold, italic=italic)
            elif m.group(4) is not None:
                emit(m.group(4), bold=True, italic=italic)
            elif m.group(5) is not None:
                emit(m.group(5), bold=bold, italic=True)
            elif m.group(6) is not None:
                emit(m.group(6), code=True, bold=bold)
            elif m.group(7) is not None:
                emit(m.group(7), sub=True, bold=bold, italic=italic)
            elif m.group(8) is not None:
                emit(m.group(8), sup=True, bold=bold, italic=italic)
            pos = m.end()
        emit(text[pos:], bold=bold, italic=italic)

    # ── blocks ────────────────────────────────────────────────────────────────────────────
    def paragraph(self, text, style="Report Body"):
        p = self.doc.add_paragraph(style=style)
        self.inline(p, text)
        return p

    def heading(self, level, text, flags):
        if level == 1:
            self.chap = chapter_key(text)
            p = self.doc.add_paragraph(style="Report Heading 1")
            r = p.add_run(text.upper())
            set_run_font(r, size=16, bold=True)
        else:
            style = {2: "Report Heading 2", 3: "Report Heading 3"}.get(level, "Report Heading 3")
            p = self.doc.add_paragraph(style=style)
            self.inline(p, text, base_bold=True)
        if self.break_before_next:
            # a break *on* the heading never leaves an empty spill-over page behind
            p.paragraph_format.page_break_before = True
            self.break_before_next = False
        return p

    def list_item(self, marker, text, level=0):
        p = self.doc.add_paragraph(style="Report List")
        pf = p.paragraph_format
        pf.left_indent = Inches(0.5 + 0.3 * level)
        pf.first_line_indent = Inches(-0.3)
        add_tab_stop(pf, 0.5 + 0.3 * level, align="left")
        r = p.add_run(f"{marker}\t")
        set_run_font(r, size=12)
        self.inline(p, text)

    def page_break(self):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.add_run().add_break(WD_BREAK.PAGE)

    def caption(self, kind, label, title, style):
        key = full_label(kind, label)
        n = self.num.labels[key]
        chap, idx = n.rsplit(".", 1)
        word = "Figure" if kind == "fig" else "Table"
        p = self.doc.add_paragraph(style=style)
        r = p.add_run(f"{word} {chap}.")
        set_run_font(r, size=11, bold=True)
        sw = r" \r 1" if key in self.num.first_in_chapter else ""
        add_field(p, f"SEQ {word} \\* ARABIC{sw}", idx, bold=True, size=11)
        r = p.add_run(": ")
        set_run_font(r, size=11, bold=True)
        self.inline(p, title, size=11)
        self.log.setdefault("captions", []).append(f"{word} {n}: {re.sub(r'[*`]', '', title)}")
        return p

    def figure(self, cap, src, attrs):
        path = FIGURES / src
        if not path.exists():
            self.log.setdefault("missing_images", []).append(src)
            self.paragraph(f"[TODO: MISSING FIGURE FILE {src}]", style="Report TODO")
            return
        from PIL import Image
        with Image.open(path) as im:
            w_px, h_px = im.size
        width = min(float(attrs.get("width", MAX_FIG_WIDTH_IN)), MAX_FIG_WIDTH_IN)
        if width * h_px / w_px > MAX_FIG_HEIGHT_IN:
            width = MAX_FIG_HEIGHT_IN * w_px / h_px
        p = self.doc.add_paragraph(style="Report Figure")
        p.add_run().add_picture(str(path), width=Inches(width))
        self.log.setdefault("figures_embedded", []).append(src)
        self.caption("fig", attrs["label"], cap, "Report Caption")

    def equation(self, latex, attrs):
        label = full_label("eq", attrs["label"])
        n = self.num.labels[label]
        img = render_equation(latex, EQ_DIR / f"eq_{n.replace('.', '_')}_{label.split(':', 1)[1]}.png")
        p = self.doc.add_paragraph(style="Report Equation")
        pf = p.paragraph_format
        pf.keep_together = True
        ta = OxmlElement("w:textAlignment")  # centre the number vertically on the equation image
        ta.set(qn("w:val"), "center")
        p._element.get_or_add_pPr().append(ta)
        add_tab_stop(pf, TEXT_WIDTH_IN / 2, align="center")
        add_tab_stop(pf, TEXT_WIDTH_IN, align="right")
        p.add_run("\t")
        from PIL import Image
        with Image.open(img) as im:
            w_px, h_px = im.size
        w_in = w_px / 300.0
        if w_in > TEXT_WIDTH_IN - 0.9:
            w_in = TEXT_WIDTH_IN - 0.9
        p.add_run().add_picture(str(img), width=Inches(w_in))
        r = p.add_run(f"\t({n})")
        set_run_font(r, size=12)
        self.log.setdefault("equations_embedded", []).append(n)

    def code(self, lines):
        t = self.doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_fixed(t, [TEXT_WIDTH_IN])
        set_table_borders(t, color="BFBFBF", sz=4)
        cell = t.rows[0].cells[0]
        set_cell_shading(cell, "F2F2F2")
        set_cell_margins(cell, 80, 80, 120, 120)
        first = True
        for ln in lines:
            p = cell.paragraphs[0] if first else cell.add_paragraph()
            first = False
            p.style = self.doc.styles["Report Code"]
            r = p.add_run(ln.replace("\t", "    ") if ln else " ")
            set_run_font(r, name=CODE_FONT, size=9.5)
        self.doc.add_paragraph(style="Report Body").paragraph_format.space_after = Pt(0)

    def table(self, rows, cap, attrs):
        hdr = rows[0]
        body = rows[1:]
        ncol = len(hdr)
        widths = attrs.get("widths")
        if widths:
            ws = [float(x) for x in widths.split(",")]
            if len(ws) != ncol:
                ws = [1.0] * ncol
        else:
            ws = [1.0] * ncol
        scale = TEXT_WIDTH_IN / sum(ws)
        ws = [w * scale for w in ws]
        fsize = float(attrs.get("font", 10.5))
        numbered = "nonumber" not in attrs["flags"]
        if numbered:
            self.caption("tbl", attrs["label"], cap, "Report Table Caption")
        t = self.doc.add_table(rows=len(rows), cols=ncol)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_fixed(t, ws)
        set_table_borders(t)
        for i, row in enumerate(rows):
            tr = t.rows[i]
            if i == 0:
                repeat_header(tr)
            cant_split(tr)
            for j in range(ncol):
                cell = tr.cells[j]
                set_cell_margins(cell)
                txt = row[j] if j < len(row) else ""
                p = cell.paragraphs[0]
                p.style = self.doc.styles["Report Table Text"]
                if i == 0:
                    set_cell_shading(cell, HEADER_FILL)
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    self.inline(p, txt, size=fsize, base_bold=True)
                else:
                    self.inline(p, txt, size=fsize)
        # Keep short tables on one page with their caption; long ones keep at least the header
        # and the first two rows together, so a caption or header is never stranded at a page foot.
        keep_rows = len(rows) - 1 if len(rows) <= 16 else 3
        for r_i in range(min(keep_rows, len(rows) - 1)):
            for cell in t.rows[r_i].cells:
                for cp in cell.paragraphs:
                    cp.paragraph_format.keep_with_next = True
        self.log.setdefault("tables_embedded", []).append(attrs.get("label"))
        sp = self.doc.add_paragraph(style="Report Body")
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE

    def references(self):
        uncited = [k for k in self.num.bib if k not in self.num.citations]
        missing = [k for k in self.num.citations if k not in self.num.bib]
        self.log["uncited_bib_entries"] = uncited
        self.log["citations_without_entry"] = missing
        for i, key in enumerate(self.num.citations, 1):
            p = self.doc.add_paragraph(style="Report Reference")
            pf = p.paragraph_format
            pf.left_indent = Inches(0.5)
            pf.first_line_indent = Inches(-0.5)
            add_tab_stop(pf, 0.5, align="left")
            r = p.add_run(f"[{i}]\t")
            set_run_font(r, size=11)
            self.inline(p, self.num.bib.get(key, f"[TODO: MISSING REFERENCE ENTRY FOR {key}]"), size=11)
        self.log["references_count"] = len(self.num.citations)


# ═════════════════════════════════════════════════════════════════════════════════════════
# Equations (matplotlib mathtext, STIX = Times-like)
# ═════════════════════════════════════════════════════════════════════════════════════════

def render_equation(latex: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
    fig = plt.figure(figsize=(0.01, 0.01))
    display = re.sub(r"\\frac(?=\{)", r"\\dfrac", latex.strip())  # display-style fractions
    fig.text(0, 0, f"${display}$", fontsize=12.5, color="black")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    return path


# ═════════════════════════════════════════════════════════════════════════════════════════
# Sections, headers and footers
# ═════════════════════════════════════════════════════════════════════════════════════════

def new_section(doc, kind: str, header_text: str | None, start: int | None, log: dict):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    margins(sec)
    # add_section copies the previous sectPr, including its header/footer references; drop them so
    # that the parts created below are new and the previous section's header is left untouched.
    sectpr = sec._sectPr
    for tag in ("w:headerReference", "w:footerReference"):
        for el in sectpr.findall(qn(tag)):
            sectpr.remove(el)
    for hf in (sec.header, sec.footer, sec.first_page_header, sec.first_page_footer):
        hf.is_linked_to_previous = False
        clear_story(hf)
    if kind == "front":
        sec.different_first_page_header_footer = False
        set_pgnum(sec, fmt="lowerRoman")
        sec.header.add_paragraph()
        page_number_paragraph(sec.footer)
        sec.first_page_header.add_paragraph()
        page_number_paragraph(sec.first_page_footer)
    else:
        sec.different_first_page_header_footer = True
        set_pgnum(sec, fmt="decimal", start=start)
        hp = sec.header.add_paragraph(style="Report Header")
        r = hp.add_run(header_text or "")
        set_run_font(r, size=10, italic=True)
        para_border_bottom(hp, sz=6, color="808080", space=4)
        sec.first_page_header.add_paragraph()
        page_number_paragraph(sec.footer)
        page_number_paragraph(sec.first_page_footer)
    log.setdefault("sections", []).append({"kind": kind, "header": header_text, "start": start})
    return sec


# ═════════════════════════════════════════════════════════════════════════════════════════
# Document assembly
# ═════════════════════════════════════════════════════════════════════════════════════════

def build(word_update: bool = True) -> dict:
    template = next((p for p in TEMPLATE_CANDIDATES if p.exists()), None)
    if template is None:
        sys.exit(f"Template not found: {TEMPLATE_CANDIDATES}")
    files = sorted(CHAPTERS.glob("0*.md"))
    log: dict = {"template": str(template.relative_to(ROOT)), "chapter_files": [f.name for f in files]}
    num = prescan(files)
    log["citation_order"] = num.citations
    log["labels"] = num.labels

    doc = Document(str(template))
    define_styles(doc)
    update_front_pages(doc, log)

    # Template sections keep their designed margins (the 1.5 in binding margin reflows the title page,
    # signature blocks and page borders); they get Roman page numbers and a plain centred footer.
    secs = doc.sections
    for i, s in enumerate(secs):
        set_pgnum(s, fmt="lowerRoman", start=2 if i == 1 else None)
    if len(secs) > 1:
        foot = secs[1].footer
        foot.is_linked_to_previous = False
        clear_story(foot)
        page_number_paragraph(foot)

    R = Renderer(doc, num, log)
    for f in files:
        lines = f.read_text(encoding="utf-8").splitlines()
        i = 0
        para_buf: list[str] = []
        pending_caption = None

        def flush():
            if para_buf:
                R.paragraph(" ".join(s.strip() for s in para_buf))
                para_buf.clear()

        while i < len(lines):
            line = lines[i]
            s = line.strip()
            # multi-line HTML comment (notes) — skip; single-line directives handled below
            if s.startswith("<!--") and not s.endswith("-->"):
                while i < len(lines) and "-->" not in lines[i]:
                    i += 1
                i += 1
                continue
            if s.startswith("<!--") and s.endswith("-->"):
                flush()
                d = s[4:-3].strip()
                if d.startswith("section:"):
                    rest = d[len("section:"):].strip()
                    kind = rest.split()[0]
                    hm = re.search(r'header="([^"]*)"', rest)
                    sm = re.search(r"start=(\d+)", rest)
                    new_section(doc, kind, hm.group(1) if hm else None, int(sm.group(1)) if sm else None, log)
                elif d == "toc":
                    p = doc.add_paragraph(style="Report Title")
                    r = p.add_run("CONTENTS")
                    set_run_font(r, size=16, bold=True)
                    p = doc.add_paragraph(style="Report Body")
                    add_field(p, 'TOC \\h \\z \\t "Report Heading 1,1,Report Heading 2,2,Report Heading 3,3"',
                              "Right-click here and choose Update Field to build the table of contents.")
                elif d == "lof":
                    p = doc.add_paragraph(style="Report Body")
                    add_field(p, 'TOC \\h \\z \\c "Figure"', "Right-click here and choose Update Field.")
                elif d == "lot":
                    p = doc.add_paragraph(style="Report Body")
                    add_field(p, 'TOC \\h \\z \\c "Table"', "Right-click here and choose Update Field.")
                elif d == "pagebreak":
                    nxt = next((ln.strip() for ln in lines[i + 1:] if ln.strip()), "")
                    if nxt.startswith("#"):
                        R.break_before_next = True
                    else:
                        R.page_break()
                elif d == "references":
                    R.references()
                i += 1
                continue
            if not s:
                flush()
                i += 1
                continue
            if s.startswith("```"):
                flush()
                code = []
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    code.append(lines[i])
                    i += 1
                R.code(code)
                i += 1
                continue
            if BIBDEF_RE.match(s):
                flush()
                i += 1
                continue
            hm = re.match(r"^(#{1,4})\s+(.*)$", s)
            if hm:
                flush()
                level = len(hm.group(1))
                txt = hm.group(2)
                am = ATTR_RE.search(txt)
                flags = parse_attrs(am.group(0))["flags"] if am else set()
                txt = ATTR_RE.sub("", txt).strip()
                R.heading(level, txt, flags)
                i += 1
                continue
            fm = FIG_RE.match(s)
            if fm:
                flush()
                R.figure(fm.group(1), fm.group(2), parse_attrs(fm.group(3)))
                i += 1
                continue
            em = EQ_RE.match(s)
            if em:
                flush()
                R.equation(em.group(1), parse_attrs(em.group(2)))
                i += 1
                continue
            cm = CAPTION_RE.match(s)
            if cm:
                flush()
                body = cm.group(1)
                am = ATTR_RE.search(body)
                pending_caption = (ATTR_RE.sub("", body).strip(), parse_attrs(am.group(0) if am else None))
                i += 1
                continue
            if s.startswith("|"):
                flush()
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    row = lines[i].strip()
                    cells = [c.strip() for c in re.split(r"(?<!\\)\|", row.strip("|"))]
                    if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                        rows.append([c.replace("\\|", "|") for c in cells])
                    i += 1
                cap, attrs = pending_caption if pending_caption else ("", {"label": None, "flags": {"nonumber"}})
                R.table(rows, cap, attrs)
                pending_caption = None
                continue
            lm = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
            if lm:
                flush()
                indent = len(lm.group(1)) // 2
                marker = "•" if lm.group(2) in ("-", "*") else lm.group(2)
                text = lm.group(3)
                i += 1
                # continuation lines of the same item
                while i < len(lines) and lines[i].strip() and not re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[i]) \
                        and lines[i].startswith("  "):
                    text += " " + lines[i].strip()
                    i += 1
                R.list_item(marker, text, indent)
                continue
            if s.startswith("[TODO:") and s.endswith("]") and not para_buf:
                p = doc.add_paragraph(style="Report TODO")
                R.inline(p, s)
                i += 1
                continue
            para_buf.append(line)
            i += 1
        flush()

    # unreferenced figures/tables (every one must be discussed in the text)
    log["unreferenced_labels"] = [k for k in num.labels if num.used_refs.get(k, 0) == 0 and not k.startswith("eq:")]
    log["unreferenced_equations"] = [k for k in num.labels if k.startswith("eq:") and num.used_refs.get(k, 0) == 0]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT))
    log["output"] = str(OUTPUT.relative_to(ROOT))
    log["word_update"] = "skipped"
    if word_update:
        log["word_update"] = run_word_update(OUTPUT)
    if not str(log["word_update"]).startswith("ok"):
        set_update_fields_on_open(OUTPUT)
        log["update_fields_on_open"] = True
    strip_zip_dir_entries(OUTPUT)
    BUILD_INFO.write_text(json.dumps(log, indent=1, ensure_ascii=False, default=list), encoding="utf-8")
    return log


def set_update_fields_on_open(path: Path):
    """Ask Word to refresh TOC / LOF / LOT when the file is opened (fallback if Word automation failed)."""
    tmp = path.with_suffix(".tmp.docx")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/settings.xml":
                xml = data.decode("utf-8")
                if "w:updateFields" not in xml:
                    xml = re.sub(r"(<w:settings[^>]*>)", r'\1<w:updateFields w:val="true"/>', xml, count=1)
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    shutil.move(str(tmp), str(path))


def strip_zip_dir_entries(path: Path):
    tmp = path.with_suffix(".tmp.docx")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename.endswith("/"):
                continue
            zout.writestr(item, zin.read(item.filename))
    shutil.move(str(tmp), str(path))


def run_word_update(path: Path) -> str:
    ps1 = Path(__file__).with_name("update_fields.ps1")
    pdf = path.with_suffix(".pdf")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1),
                              "-Docx", str(path), "-Pdf", str(pdf)],
                             capture_output=True, text=True, timeout=900)
    except Exception as exc:  # Word not installed, not Windows, timeout
        return f"failed: {exc}"
    text = (out.stdout or "") + (out.stderr or "")
    m = re.search(r"PAGES=(\d+)", text)
    if out.returncode == 0 and m:
        return f"ok; pages={m.group(1)}; pdf={pdf.name}"
    return f"failed: {text.strip()[:400]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-word", action="store_true", help="skip the Microsoft Word field update")
    args = ap.parse_args()
    log = build(word_update=not args.no_word)
    print("Built", log["output"])
    print("  sections:", len(log.get("sections", [])), "| figures:", len(log.get("figures_embedded", [])),
          "| equations:", len(log.get("equations_embedded", [])), "| tables:", len(log.get("tables_embedded", [])),
          "| references:", log.get("references_count"))
    print("  Word field update:", log["word_update"])
    for k in ("unresolved_refs", "missing_bib", "citations_without_entry", "uncited_bib_entries", "missing_images",
              "unreferenced_labels"):
        if log.get(k):
            print(f"  WARNING {k}: {log[k]}")
    print("  metadata present:", all(log["metadata_present"].values()), log["metadata_present"])
    verify = Path(__file__).with_name("verify_docx.py")
    subprocess.run([sys.executable, str(verify)], check=False)


if __name__ == "__main__":
    main()
