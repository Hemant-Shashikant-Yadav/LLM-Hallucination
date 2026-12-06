"""
Build IEEE Conference A4 Manuscript DOCX (`paper/build/Scopus_Manuscript.docx`)
directly from `paper/build/manuscript.md` using `paper/IEEE-conference-template-a4.docx`.

Preserves all native IEEE styles and Word auto-numbering (`numId` 1, 2, 4, 8, 9),
constructs native Word OMML equations, booktabs IEEE tables with fixed widths,
continuous 2-col / 1-col spanning floats, sequential IEEE citations [1]..[N],
and exports/renders PDF if `--pdf` is passed.

Usage (system Python where python-docx is installed):
    python paper/build/build_paper_docx.py
"""

from __future__ import annotations

import copy
import json
import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DOCX = ROOT / "paper" / "IEEE-conference-template-a4.docx"
MANUSCRIPT_MD = ROOT / "paper" / "build" / "manuscript.md"
FIGURES_DIR = ROOT / "paper" / "figures"
OUT_DOCX = ROOT / "paper" / "build" / "Scopus_Manuscript.docx"
MANIFEST_JSON = ROOT / "paper" / "build" / "build_manifest.json"

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"

# A4 geometry in twips (1 inch = 1440 dxa)
A4_W = 11906
A4_H = 16838
COL2_MARGIN_LR = 907       # matches IEEE-conference-template-a4 body section
COL2_MARGIN_TOP = 1080
COL2_MARGIN_BOT = 1440
COL2_GAP = 360
# Single column width = (11906 - 907 - 907 - 360) / 2 = 4866 dxa = 3.379 in
SINGLE_COL_DXA = 4866
FULL_SPAN_DXA = 10092      # 11906 - 907 - 907 = 7.008 in


# ---------------------------------------------------------------------------
# XML / Style Helpers
# ---------------------------------------------------------------------------

def _make_sect_pr(
    *,
    num_cols: int = 2,
    space: int = COL2_GAP,
    top: int = COL2_MARGIN_TOP,
    bottom: int = COL2_MARGIN_BOT,
    left: int = COL2_MARGIN_LR,
    right: int = COL2_MARGIN_LR,
    continuous: bool = True,
    first_footer_rid: str | None = None,
) -> OxmlElement:
    sect = OxmlElement("w:sectPr")
    if first_footer_rid:
        fref = OxmlElement("w:footerReference")
        fref.set(qn("w:type"), "first")
        fref.set(qn("r:id"), first_footer_rid)
        sect.append(fref)
    if continuous:
        stype = OxmlElement("w:type")
        stype.set(qn("w:val"), "continuous")
        sect.append(stype)
    pg_sz = OxmlElement("w:pgSz")
    pg_sz.set(qn("w:w"), str(A4_W))
    pg_sz.set(qn("w:h"), str(A4_H))
    pg_sz.set(qn("w:code"), "9")
    sect.append(pg_sz)
    pg_mar = OxmlElement("w:pgMar")
    pg_mar.set(qn("w:top"), str(top))
    pg_mar.set(qn("w:right"), str(right))
    pg_mar.set(qn("w:bottom"), str(bottom))
    pg_mar.set(qn("w:left"), str(left))
    pg_mar.set(qn("w:header"), "720")
    pg_mar.set(qn("w:footer"), "720")
    pg_mar.set(qn("w:gutter"), "0")
    sect.append(pg_mar)
    cols = OxmlElement("w:cols")
    if num_cols > 1:
        cols.set(qn("w:num"), str(num_cols))
    cols.set(qn("w:space"), str(space))
    sect.append(cols)
    if first_footer_rid:
        sect.append(OxmlElement("w:titlePg"))
    grid = OxmlElement("w:docGrid")
    grid.set(qn("w:linePitch"), "360")
    sect.append(grid)
    return sect


def _attach_sect_pr(paragraph, sect_pr: OxmlElement) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    existing = pPr.find(qn("w:sectPr"))
    if existing is not None:
        pPr.remove(existing)
    pPr.append(sect_pr)


def _add_spacer_sect(doc: Document, sect_pr: OxmlElement):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), "0")
    sp.set(qn("w:after"), "0")
    sp.set(qn("w:line"), "20")
    sp.set(qn("w:lineRule"), "exact")
    pPr.append(sp)
    rPr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "2")
    rPr.append(sz)
    pPr.append(rPr)
    pPr.append(sect_pr)
    return p


def _set_run_font(run, font_name: str = "Times New Roman", size_pt: float | None = None,
                  bold: bool | None = None, italic: bool | None = None,
                  sub: bool = False, sup: bool = False, color_hex: str | None = None):
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if color_hex:
        run.font.color.rgb = RGBColor.from_string(color_hex)
    rPr = run._r.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rPr.insert(0, rf)
    rf.set(qn("w:ascii"), font_name)
    rf.set(qn("w:hAnsi"), font_name)
    rf.set(qn("w:cs"), font_name)
    if sub or sup:
        va = OxmlElement("w:vertAlign")
        va.set(qn("w:val"), "subscript" if sub else "superscript")
        rPr.append(va)


def _set_keep_next(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    if pPr.find(qn("w:keepNext")) is None:
        pPr.append(OxmlElement("w:keepNext"))


def _suppress_numbering(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    numPr = pPr.find(qn("w:numPr"))
    if numPr is None:
        numPr = OxmlElement("w:numPr")
        pPr.append(numPr)
    else:
        for child in list(numPr):
            numPr.remove(child)
    nid = OxmlElement("w:numId")
    nid.set(qn("w:val"), "0")
    numPr.append(nid)


# ---------------------------------------------------------------------------
# Inline Markdown + LaTeX Math + Citation Renderer
# ---------------------------------------------------------------------------

LATEX_SYMBOLS = {
    r"\to": "\u2192",
    r"\leftarrow": "\u2190",
    r"\le": "\u2264",
    r"\leq": "\u2264",
    r"\ge": "\u2265",
    r"\geq": "\u2265",
    r"\neq": "\u2260",
    r"\ne": "\u2260",
    r"\approx": "\u2248",
    r"\times": "\u00d7",
    r"\cdot": "\u00b7",
    r"\in": "\u2208",
    r"\neg": "\u00ac",
    r"\emptyset": "\u2205",
    r"\dots": "\u2026",
    r"\ldots": "\u2026",
    r"\theta": "\u03b8",
    r"\tau": "\u03c4",
    r"\kappa": "\u03ba",
    r"\phi": "\u03c6",
    r"\Delta": "\u0394",
    r"\arg\max": "arg max",
    r"\mathcal{C}": "\U0001D49E",
    r"\mathcal{J}": "\U0001D4A5",
    r"\mathcal{M}": "\u2133",
    r"\mathcal{N}": "\U0001D4A9",
    r"\_": "_",
    r"\%": "%",
}

CAMBRIA_CHARS = set("\u2133\U0001D49E\U0001D4A5\U0001D4A9\u2208\u2205\u00ac\u2190\u2192\u2264\u2265\u2260\u2212")


def _emit_styled_text(paragraph, text: str, *, base_pt: float | None = None,
                      bold: bool | None = None, italic: bool | None = None,
                      sub: bool = False, sup: bool = False, font_name: str = "Times New Roman",
                      color_hex: str | None = None):
    if not text:
        return
    # Split characters needing Cambria Math fallback for sharp glyph rendering in Word PDF
    buf = []
    cur_cambria = None
    for ch in text:
        need_c = ch in CAMBRIA_CHARS
        if cur_cambria is None:
            cur_cambria = need_c
        if need_c != cur_cambria and buf:
            r = paragraph.add_run("".join(buf))
            _set_run_font(r, "Cambria Math" if cur_cambria else font_name,
                          size_pt=base_pt, bold=bold, italic=italic, sub=sub, sup=sup, color_hex=color_hex)
            buf = []
            cur_cambria = need_c
        buf.append(ch)
    if buf:
        r = paragraph.add_run("".join(buf))
        _set_run_font(r, "Cambria Math" if cur_cambria else font_name,
                      size_pt=base_pt, bold=bold, italic=italic, sub=sub, sup=sup, color_hex=color_hex)


def _extract_braced(s: str, pos: int) -> tuple[str, int]:
    assert s[pos] == "{"
    depth = 0
    i = pos
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[pos + 1 : i], i + 1
        i += 1
    return s[pos + 1 :], len(s)


def _render_inline_math(paragraph, expr: str, *, base_pt: float | None = None,
                        bold: bool | None = None, sub: bool = False, sup: bool = False):
    expr = expr.strip()
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            _emit_styled_text(paragraph, " ", base_pt=base_pt, bold=bold, sub=sub, sup=sup)
            while i < n and expr[i].isspace():
                i += 1
            continue
        if ch == "{":
            grp, i = _extract_braced(expr, i)
            _render_inline_math(paragraph, grp, base_pt=base_pt, bold=bold, sub=sub, sup=sup)
            continue
        if ch in ("_", "^"):
            is_sub = ch == "_"
            i += 1
            while i < n and expr[i].isspace():
                i += 1
            if i < n and expr[i] == "{":
                arg, i = _extract_braced(expr, i)
            elif i < n and expr[i] == "\\":
                m_cmd = re.match(r"\\[A-Za-z]+", expr[i:])
                if m_cmd:
                    arg = m_cmd.group(0)
                    i += len(arg)
                else:
                    arg, i = expr[i], i + 1
            elif i < n:
                arg, i = expr[i], i + 1
            else:
                arg = ""
            # Render script upright for \text{...}, italic for single letters
            _render_inline_math(paragraph, arg, base_pt=base_pt, bold=bold, sub=is_sub, sup=not is_sub)
            continue
        if ch == "\\":
            # Match known multi-token commands first
            matched = False
            if expr.startswith(r"\text{", i):
                arg, i = _extract_braced(expr, i + 5)
                arg = arg.replace(r"\_", "_")
                _emit_styled_text(paragraph, arg, base_pt=base_pt, bold=bold, italic=False, sub=sub, sup=sup)
                matched = True
            elif expr.startswith(r"\mathcal{", i):
                arg, i = _extract_braced(expr, i + 8)
                sym = LATEX_SYMBOLS.get(rf"\mathcal{{{arg}}}", arg)
                _emit_styled_text(paragraph, sym, base_pt=base_pt, bold=bold, italic=False, sub=sub, sup=sup)
                matched = True
            elif expr.startswith(r"\arg\max", i):
                _emit_styled_text(paragraph, "arg max", base_pt=base_pt, bold=bold, italic=False, sub=sub, sup=sup)
                i += 8
                matched = True
            if matched:
                continue
            m = re.match(r"\\[A-Za-z]+", expr[i:])
            if m:
                tok = m.group(0)
                sym = LATEX_SYMBOLS.get(tok, tok[1:])
                is_it = sym in ("\u03b8", "\u03c4", "\u03ba", "\u03c6")
                _emit_styled_text(paragraph, sym, base_pt=base_pt, bold=bold, italic=is_it, sub=sub, sup=sup)
                i += len(tok)
                continue
            # Escaped single punctuation like \_ or \%
            if i + 1 < n:
                esc = expr[i : i + 2]
                _emit_styled_text(paragraph, LATEX_SYMBOLS.get(esc, expr[i + 1]),
                                  base_pt=base_pt, bold=bold, italic=False, sub=sub, sup=sup)
                i += 2
                continue
        if ch.isalpha():
            # Multi-letter alpha runs remain italic only for single variable letters
            j = i
            while j < n and expr[j].isalpha():
                j += 1
            word = expr[i:j]
            # Wait: check if sub-word like "T" before "_", or "rhs"
            use_italic = (len(word) == 1) and (word not in ("p", "s") if expr.endswith(r"\text{ s}") else True)
            if len(word) == 1:
                use_italic = True
            else:
                use_italic = False
            _emit_styled_text(paragraph, word, base_pt=base_pt, bold=bold, italic=use_italic, sub=sub, sup=sup)
            i = j
            continue
        if ch == "-":
            _emit_styled_text(paragraph, "\u2212", base_pt=base_pt, bold=bold, italic=False, sub=sub, sup=sup)
            i += 1
            continue
        _emit_styled_text(paragraph, ch, base_pt=base_pt, bold=bold, italic=False, sub=sub, sup=sup)
        i += 1


class CitationTracker:
    def __init__(self, defined_keys: list[str]):
        self.defined = set(defined_keys)
        self.order: list[str] = []
        self.key_to_num: dict[str, int] = {}

    def register(self, key: str) -> int:
        if key not in self.defined:
            raise ValueError(f"Undefined citation key: @{key}")
        if key not in self.key_to_num:
            self.order.append(key)
            self.key_to_num[key] = len(self.order)
        return self.key_to_num[key]

    def format_group(self, raw_inner: str) -> str:
        keys = [m.group(1) for m in re.finditer(r"@([a-zA-Z0-9_]+)", raw_inner)]
        nums = sorted({self.register(k) for k in keys})
        if not nums:
            return raw_inner
        # IEEE formatting: [1], [1], [2], or [1]–[3] for 3+ consecutive
        ranges: list[str] = []
        start = prev = nums[0]
        for x in nums[1:]:
            if x == prev + 1:
                prev = x
            else:
                if prev - start >= 2:
                    ranges.append(f"[{start}]\u2013[{prev}]")
                elif prev - start == 1:
                    ranges.append(f"[{start}], [{prev}]")
                else:
                    ranges.append(f"[{start}]")
                start = prev = x
        if prev - start >= 2:
            ranges.append(f"[{start}]\u2013[{prev}]")
        elif prev - start == 1:
            ranges.append(f"[{start}], [{prev}]")
        else:
            ranges.append(f"[{start}]")
        return ", ".join(ranges)


INLINE_TOKEN_RE = re.compile(
    r"(\\[*]|\$\$.*?\$\$|\$[^$\n]+\$|\[(?:@[a-zA-Z0-9_]+(?:\s*;\s*@[a-zA-Z0-9_]+)*)\]|`[^`]+`|\*\*(?:[^*]|\\\*)+?\*\*|\*[^*\n]+\*|\\quad)"
)


def add_rich_runs(paragraph, text: str, cites: CitationTracker, *,
                  base_pt: float | None = None, code_scale: float = 0.90,
                  force_bold: bool | None = None, force_italic: bool | None = None,
                  color_hex: str | None = None):
    text = text.replace("--", "\u2013") if "--" in text and "`" not in text else text
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            _emit_styled_text(
                paragraph, text[pos : m.start()],
                base_pt=base_pt, bold=force_bold, italic=force_italic, color_hex=color_hex
            )
        tok = m.group(0)
        if tok == r"\*":
            _emit_styled_text(paragraph, "*", base_pt=base_pt, bold=force_bold, italic=force_italic, color_hex=color_hex)
        elif tok == r"\quad":
            _emit_styled_text(paragraph, "   ", base_pt=base_pt, bold=force_bold, italic=force_italic, color_hex=color_hex)
        elif tok.startswith("$") and tok.endswith("$"):
            inner = tok.strip("$")
            _render_inline_math(paragraph, inner, base_pt=base_pt, bold=force_bold)
        elif tok.startswith("[@"):
            formatted = cites.format_group(tok[1:-1])
            _emit_styled_text(paragraph, formatted, base_pt=base_pt, bold=force_bold, italic=force_italic, color_hex=color_hex)
        elif tok.startswith("`") and tok.endswith("`"):
            cpt = round((base_pt or 10.0) * code_scale, 1)
            code_txt = tok[1:-1]
            # Insert zero-width break after / or _ inside very long identifiers so justified columns don't stretch
            if len(code_txt) > 18:
                code_txt = re.sub(r"([/_])", r"\1" + "\u200b", code_txt)
            _emit_styled_text(paragraph, code_txt, base_pt=cpt, bold=force_bold, italic=False, font_name="Consolas", color_hex=color_hex)
        elif tok.startswith("**") and tok.endswith("**"):
            add_rich_runs(paragraph, tok[2:-2], cites, base_pt=base_pt, code_scale=code_scale,
                          force_bold=True, force_italic=force_italic, color_hex=color_hex)
        elif tok.startswith("*") and tok.endswith("*"):
            add_rich_runs(paragraph, tok[1:-1], cites, base_pt=base_pt, code_scale=code_scale,
                          force_bold=force_bold, force_italic=True, color_hex=color_hex)
        pos = m.end()
    if pos < len(text):
        _emit_styled_text(
            paragraph, text[pos:],
            base_pt=base_pt, bold=force_bold, italic=force_italic, color_hex=color_hex
        )


# ---------------------------------------------------------------------------
# Native Word OMML Equation Builders (Cambria Math 10 pt)
# ---------------------------------------------------------------------------

def _omml_r(txt: str, plain: bool = False) -> str:
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    safe = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="20"/></w:rPr><m:t>{safe}</m:t></m:r>'


def _omml_sub(base_xml: str, sub_xml: str) -> str:
    return f"<m:sSub><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>"


def _omml_subsup(base_xml: str, sub_xml: str, sup_xml: str) -> str:
    return f"<m:sSubSup><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup></m:sSubSup>"


def _omml_frac(num_xml: str, den_xml: str) -> str:
    return f"<m:f><m:num>{num_xml}</m:num><m:den>{den_xml}</m:den></m:f>"


def _omml_d(inner_xml: str, beg: str = "(", end: str = ")") -> str:
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{inner_xml}</m:e></m:d>'


def _omml_nary(op: str, sub_xml: str, sup_xml: str | None, body_xml: str) -> str:
    sup_block = f"<m:sup>{sup_xml}</m:sup>" if sup_xml else "<m:sup/>"
    hide_sup = '<m:supHide m:val="1"/>' if not sup_xml else ""
    return (
        f'<m:nary><m:naryPr><m:chr m:val="{op}"/><m:limLoc m:val="subSup"/>{hide_sup}</m:naryPr>'
        f"<m:sub>{sub_xml}</m:sub>{sup_block}<m:e>{body_xml}</m:e></m:nary>"
    )


def build_omml_equation(eq_id: str) -> OxmlElement:
    if eq_id == "hsem":
        inner = (
            _omml_sub(_omml_r("H"), _omml_r("sem", plain=True))
            + _omml_d(_omml_r("q"))
            + _omml_r(" = \u2212")
            + _omml_frac(_omml_r("1"), _omml_r("log ", plain=True) + _omml_r("N"))
            + _omml_nary(
                "\u2211",
                _omml_r("c \u2208 \U0001D49E"),
                None,
                _omml_r("p") + _omml_d(_omml_r("c")) + _omml_r(" log ", plain=True) + _omml_r("p") + _omml_d(_omml_r("c")),
            )
        )
    elif eq_id == "nli":
        ak = _omml_sub(_omml_r("a"), _omml_r("k"))
        ej = _omml_sub(_omml_r("e"), _omml_r("j"))
        wj = _omml_sub(_omml_r("w"), _omml_r("j"))
        mk = _omml_sub(_omml_r("M"), _omml_r("k"))
        pent = _omml_sub(_omml_r("P"), _omml_r("entail", plain=True)) + _omml_d(ej + _omml_r(", ") + ak)
        pcon = _omml_sub(_omml_r("P"), _omml_r("contra", plain=True)) + _omml_d(ej + _omml_r(", ") + ak)
        num = _omml_nary("\u2211", _omml_r("j=1"), mk, wj + _omml_d(pent + _omml_r(" \u2212 ") + pcon, "[", "]"))
        den = _omml_nary("\u2211", _omml_r("j=1"), mk, wj)
        inner = _omml_r("S") + _omml_d(ak) + _omml_r(" = ") + _omml_frac(num, den)
    elif eq_id == "vote":
        inner = (
            _omml_r("score", plain=True) + _omml_d(_omml_r("v"))
            + _omml_r(" = ")
            + _omml_sub(_omml_r("n"), _omml_r("s", plain=True)) + _omml_d(_omml_r("v"))
            + _omml_r(" + ")
            + _omml_sub(_omml_r("w"), _omml_r("prog", plain=True))
            + _omml_r(" \u00b7 ")
            + _omml_sub(_omml_r("n"), _omml_r("p", plain=True)) + _omml_d(_omml_r("v"))
            + _omml_r(",   ")
            + _omml_sub(_omml_r("w"), _omml_r("prog", plain=True))
            + _omml_r(" = 0.5")
        )
    elif eq_id == "conf":
        vstar = _omml_r("v") + _omml_r("*")  # keep clean: v^*
        vstar = f'<m:sSup><m:e>{_omml_r("v")}</m:e><m:sup>{_omml_r("*")}</m:sup></m:sSup>'
        num = _omml_r("score", plain=True) + _omml_d(vstar)
        den = _omml_nary("\u2211", _omml_r("v"), None, _omml_r("score", plain=True) + _omml_d(_omml_r("v")))
        inner = _omml_r("conf", plain=True) + _omml_d(vstar) + _omml_r(" = ") + _omml_frac(num, den)
    else:
        raise ValueError(f"Unknown equation id: {eq_id}")
    return parse_xml(f'<m:oMath {nsdecls("m", "w")}>{inner}</m:oMath>')


def add_equation_paragraph(doc: Document, eq_id: str, eq_num: int):
    p = doc.add_paragraph(style="equation")
    pPr = p._p.get_or_add_pPr()
    # Set exact 1-column tab stops: center=2433 dxa, right=4866 dxa
    tabs = OxmlElement("w:tabs")
    for val, pos in [("center", str(SINGLE_COL_DXA // 2)), ("right", str(SINGLE_COL_DXA))]:
        t = OxmlElement("w:tab")
        t.set(qn("w:val"), val)
        t.set(qn("w:pos"), pos)
        tabs.append(t)
    pPr.append(tabs)
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), "55")
    sp.set(qn("w:after"), "55")
    sp.set(qn("w:line"), "210")
    sp.set(qn("w:lineRule"), "auto")
    pPr.append(sp)

    r_tab1 = p.add_run("\t")
    _set_run_font(r_tab1, "Times New Roman", size_pt=10)
    p._p.append(build_omml_equation(eq_id))
    r_tab2 = p.add_run("\t")
    _set_run_font(r_tab2, "Times New Roman", size_pt=10)
    r_num = p.add_run(f"({eq_num})")
    _set_run_font(r_num, "Times New Roman", size_pt=10)
    return p


# ---------------------------------------------------------------------------
# IEEE Tables & Algorithm Box
# ---------------------------------------------------------------------------

def _set_cell_margins(cell, *, top=40, bottom=40, left=45, right=45):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    tcPr.append(tcMar)


def _set_cell_borders(cell, *, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for side, spec in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        if spec is None:
            continue
        el = OxmlElement(f"w:{side}")
        val, sz, color = spec
        el.set(qn("w:val"), val)
        if sz:
            el.set(qn("w:sz"), str(sz))
        if color:
            el.set(qn("w:color"), color)
        el.set(qn("w:space"), "0")
        tcBorders.append(el)


def _set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def _set_cell_width_and_align(cell, width_dxa: int, valign: str = "center"):
    tcPr = cell._tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:tcW")):
        tcPr.remove(existing)
    tcW = OxmlElement("w:tcW")
    tcW.set(qn("w:w"), str(width_dxa))
    tcW.set(qn("w:type"), "dxa")
    tcPr.append(tcW)
    va = OxmlElement("w:vAlign")
    va.set(qn("w:val"), valign)
    tcPr.append(va)


def _configure_booktabs_table(table, col_widths: list[int]):
    tbl = table._tbl
    tblPr = tbl.tblPr
    for tag in ("w:tblW", "w:tblBorders", "w:tblLayout", "w:jc"):
        el = tblPr.find(qn(tag))
        if el is not None:
            tblPr.remove(el)
    total_w = sum(col_widths)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(total_w))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    tblPr.append(jc)

    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)

    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideV w:val="none"/><w:insideH w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    # Set exact gridCol widths
    grid = tbl.tblGrid
    for gc in list(grid):
        grid.remove(gc)
    for w in col_widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w))
        grid.append(gc)


# Tuned column width specs in twips for each table ID
TABLE_SPECS = {
    "tab_related": {
        "widths": [1680, 1340, 1650, 1750, 1950, 1630],  # sum = 10000 (6.94 in)
        "font_pt": 7.5,
        "hdr_pt": 7.5,
        "pad_lr": 45,
        "left_cols": {0, 1, 2, 3, 4, 5},
        "sep_rows": {5},  # highlight proposed row rule above index 5 (data row index)
    },
    "tab_headline": {
        "widths": [2300, 1680, 480, 1460, 1720, 1180, 1180],  # sum = 10000 (6.94 in)
        "font_pt": 7.5,
        "hdr_pt": 7.5,
        "pad_lr": 40,
        "left_cols": {0, 1},
        "sep_rows": {6, 8, 11},
    },
    "tab_l1": {
        "widths": [1040, 910, 540, 680, 610, 560, 500],  # sum = 4840 (3.36 in)
        "font_pt": 6.8,
        "hdr_pt": 6.8,
        "pad_lr": 16,
        "left_cols": {0},
        "sep_rows": set(),
        "keep_together": True,
    },
    "tab_ablation": {
        "widths": [1820, 310, 530, 840, 600, 740],  # sum = 4840 (3.36 in)
        "font_pt": 7.0,
        "hdr_pt": 7.0,
        "pad_lr": 20,
        "left_cols": {0},
        "sep_rows": {6, 11},
        "keep_together": True,
        "footnote": "*Statistically significant paired improvement (p = 0.016, two-sided exact McNemar test).",
    },
    "tab_cases": {
        "widths": [1260, 1520, 3820, 3400],  # sum = 10000 (6.94 in)
        "font_pt": 7.4,
        "hdr_pt": 7.5,
        "pad_lr": 42,
        "left_cols": {0, 1, 2, 3},
        "sep_rows": {4},
        "keep_together": True,
    },
}


def add_ieee_table(doc: Document, tab_id: str, caption_text: str, headers: list[str],
                   rows: list[list[str]], cites: CitationTracker, span: int = 1):
    # Caption above table (`tablehead` style auto-adds TABLE I., II., ...)
    cap_p = doc.add_paragraph(style="tablehead")
    pPr = cap_p._p.get_or_add_pPr()
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), "75")
    sp.set(qn("w:after"), "40")
    sp.set(qn("w:line"), "205")
    sp.set(qn("w:lineRule"), "auto")
    pPr.append(sp)
    _set_keep_next(cap_p)
    add_rich_runs(cap_p, caption_text, cites, base_pt=8.0, code_scale=0.9)

    spec = TABLE_SPECS[tab_id]
    col_widths = spec["widths"]
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    _configure_booktabs_table(tbl, col_widths)

    def fill_row(tr_obj, cells_text, is_hdr=False, r_idx=-1):
        trPr = tr_obj._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if is_hdr:
            trPr.append(OxmlElement("w:tblHeader"))
        keep_row = spec.get("keep_together", False) and (is_hdr or r_idx < len(rows) - 1)
        for c_idx, cell in enumerate(tr_obj.cells):
            w = col_widths[c_idx]
            _set_cell_width_and_align(cell, w, "center")
            _set_cell_margins(cell, top=28, bottom=28, left=spec["pad_lr"], right=spec["pad_lr"])
            if is_hdr:
                _set_cell_borders(cell, bottom=("single", 6, "000000"))
                _set_cell_shading(cell, "F4F6F9")
            else:
                if r_idx in spec.get("sep_rows", set()):
                    _set_cell_borders(cell, top=("single", 4, "B0B7C3"))
                if r_idx == len(rows) - 1 and tab_id in ("tab_related", "tab_ablation"):
                    _set_cell_shading(cell, "F7F9FC")
            p = cell.paragraphs[0]
            p.style = doc.styles["table col head" if is_hdr else "table copy"]
            if keep_row and c_idx == 0:
                _set_keep_next(p)
            pPr = p._p.get_or_add_pPr()
            sp_c = OxmlElement("w:spacing")
            sp_c.set(qn("w:before"), "0")
            sp_c.set(qn("w:after"), "0")
            sp_c.set(qn("w:line"), "182")
            sp_c.set(qn("w:lineRule"), "auto")
            pPr.append(sp_c)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx in spec["left_cols"] else WD_ALIGN_PARAGRAPH.CENTER
            f_pt = spec["hdr_pt"] if is_hdr else spec["font_pt"]
            add_rich_runs(p, cells_text[c_idx], cites, base_pt=f_pt, code_scale=0.90,
                          force_bold=(True if is_hdr else None))

    fill_row(tbl.rows[0], headers, is_hdr=True)
    for r_i, row in enumerate(rows):
        fill_row(tbl.rows[r_i + 1], row, is_hdr=False, r_idx=r_i)

    if spec.get("footnote"):
        fn_p = doc.add_paragraph(style="tablefootnote")
        _suppress_numbering(fn_p)
        fn_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pPr = fn_p._p.get_or_add_pPr()
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), "0")
        ind.set(qn("w:firstLine"), "0")
        pPr.append(ind)
        sp_f = OxmlElement("w:spacing")
        sp_f.set(qn("w:before"), "30")
        sp_f.set(qn("w:after"), "80")
        pPr.append(sp_f)
        add_rich_runs(fn_p, spec["footnote"], cites, base_pt=6.8)
        return fn_p
    sp_p = doc.add_paragraph()
    pPr = sp_p._p.get_or_add_pPr()
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), "0")
    sp.set(qn("w:after"), "60")
    sp.set(qn("w:line"), "40")
    sp.set(qn("w:lineRule"), "exact")
    pPr.append(sp)
    return sp_p


def add_algorithm_box(doc: Document, title_line: str, body_lines: list[str], cites: CitationTracker):
    tbl = doc.add_table(rows=2, cols=1)
    _configure_booktabs_table(tbl, [4840])

    # Header row: Algorithm 1 title
    c0 = tbl.cell(0, 0)
    _set_cell_width_and_align(c0, 4840, "center")
    _set_cell_margins(c0, top=40, bottom=40, left=55, right=55)
    _set_cell_borders(c0, bottom=("single", 6, "000000"))
    _set_cell_shading(c0, "F4F6F9")
    tr0 = tbl.rows[0]._tr.get_or_add_trPr()
    tr0.append(OxmlElement("w:cantSplit"))
    p0 = c0.paragraphs[0]
    p0.style = doc.styles["table col head"]
    p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p0._p.get_or_add_pPr().append(parse_xml(f'<w:spacing {nsdecls("w")} w:before="0" w:after="0" w:line="195" w:lineRule="auto"/>'))
    _set_keep_next(p0)
    add_rich_runs(p0, title_line, cites, base_pt=8.0, force_bold=True)

    # Body row: Input + lines 1..15 inside single cantSplit cell
    c1 = tbl.cell(1, 0)
    _set_cell_width_and_align(c1, 4840, "top")
    _set_cell_margins(c1, top=45, bottom=45, left=55, right=55)
    tr1 = tbl.rows[1]._tr.get_or_add_trPr()
    tr1.append(OxmlElement("w:cantSplit"))

    for idx, line in enumerate(body_lines):
        p = c1.paragraphs[0] if idx == 0 else c1.add_paragraph()
        p.style = doc.styles["table copy"]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pPr = p._p.get_or_add_pPr()
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), "210" if idx > 0 else "0")
        ind.set(qn("w:hanging"), "210" if idx > 0 else "0")
        pPr.append(ind)
        pPr.append(parse_xml(f'<w:spacing {nsdecls("w")} w:before="15" w:after="15" w:line="195" w:lineRule="auto"/>'))
        add_rich_runs(p, line, cites, base_pt=7.8, code_scale=0.92)


# ---------------------------------------------------------------------------
# Manuscript Parser & Builder
# ---------------------------------------------------------------------------

def parse_yaml_header(lines: list[str]) -> tuple[dict, int]:
    assert lines[0].strip() == "---"
    end_idx = lines[1:].index("---") + 1
    meta = {"title": "", "authors": [], "keywords": []}
    section = None
    cur_author = None
    for raw in lines[1:end_idx]:
        s = raw.strip()
        if raw.startswith("title:"):
            meta["title"] = raw.split(":", 1)[1].strip()
            section = None
        elif raw.startswith("authors:"):
            section = "authors"
        elif raw.startswith("keywords:"):
            section = "keywords"
        elif section == "authors":
            if s.startswith("- "):
                if cur_author:
                    meta["authors"].append(cur_author)
                cur_author = {}
                kv = s[2:]
                k, v = kv.split(":", 1)
                cur_author[k.strip()] = v.strip().strip('"')
            elif ":" in s and cur_author is not None:
                k, v = s.split(":", 1)
                cur_author[k.strip()] = v.strip().strip('"')
        elif section == "keywords" and s.startswith("- "):
            meta["keywords"].append(s[2:].strip())
    if cur_author:
        meta["authors"].append(cur_author)
    return meta, end_idx + 1


def build_docx():
    md_text = MANUSCRIPT_MD.read_text(encoding="utf-8")
    lines = md_text.splitlines()
    meta, pos = parse_yaml_header(lines)

    # Pre-scan defined reference keys in <!-- REFERENCES -->
    ref_section_idx = next(i for i, l in enumerate(lines) if l.strip() == "<!-- REFERENCES -->")
    ref_map: dict[str, str] = {}
    for l in lines[ref_section_idx + 1 :]:
        m = re.match(r"-\s+\[@([a-zA-Z0-9_]+)\]:\s*(.+)", l.strip())
        if m:
            ref_map[m.group(1)] = m.group(2).strip()
    cites = CitationTracker(list(ref_map.keys()))

    # Parse body blocks cleanly into an AST list so we can batch consecutive SPAN: 2 items
    abstract_lines: list[str] = []
    mode = None
    blocks: list[dict] = []

    i = pos
    n = len(lines)
    while i < n:
        line = lines[i].rstrip()
        st = line.strip()
        if st == "<!-- ABSTRACT -->":
            mode = "abstract"
            i += 1
            continue
        if st == "<!-- BODY -->":
            mode = "body"
            i += 1
            continue
        if st == "<!-- ACKNOWLEDGMENT -->":
            mode = "ack"
            i += 1
            continue
        if st == "<!-- REFERENCES -->":
            break
        if mode == "abstract":
            if st:
                abstract_lines.append(st)
            i += 1
            continue

        # Body & Acknowledgment blocks
        if st == "<!-- SPAN: 2 -->" or st == "<!-- END_SPAN -->":
            # Span handled per table/figure metadata or explicit span block
            i += 1
            continue
        if st.startswith("<!-- TABLE:"):
            tab_id = st.split(":", 1)[1].rstrip(" ->").strip()
            span = 1
            j = i + 1
            if j < n and lines[j].strip() == "<!-- SPAN: 2 -->":
                span = 2
                j += 1
            cap_line = lines[j].strip()
            cap_text = re.sub(r"^Table:\s*", "", cap_line)
            cap_text = re.sub(r"\s*\{#[^}]+\}$", "", cap_text).strip()
            j += 1
            headers = [c.strip() for c in lines[j].strip().strip("|").split("|")]
            j += 2  # skip separator row |---|---|
            trows = []
            while j < n and lines[j].strip().startswith("|"):
                trows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            if j < n and lines[j].strip() == "<!-- END_SPAN -->":
                j += 1
            blocks.append({"type": "table", "id": tab_id, "span": span, "caption": cap_text, "headers": headers, "rows": trows})
            i = j
            continue
        if st.startswith("<!-- FIGURE:"):
            inner = st[len("<!-- FIGURE:") : -3].strip()
            parts = [p.strip() for p in inner.split("|")]
            fname = parts[0]
            kv = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
            width = float(kv.get("width", "3.34"))
            span = int(kv.get("span", "1"))
            cap_line = lines[i + 1].strip()
            cap_text = re.sub(r"^Caption:\s*", "", cap_line)
            cap_text = re.sub(r"\s*\{#[^}]+\}$", "", cap_text).strip()
            blocks.append({"type": "figure", "fname": fname, "width": width, "span": span, "caption": cap_text})
            i += 2
            continue
        if st.startswith("<!-- EQ:"):
            eq_id = st.split(":", 1)[1].rstrip(" ->").strip()
            i += 2  # skip $$...$$ line right below
            blocks.append({"type": "eq", "id": eq_id, "span": 1})
            continue
        if st.startswith("<!-- ALGORITHM:"):
            j = i + 1
            title_l = lines[j].strip()
            j += 1
            alg_lines = []
            while j < n and lines[j].strip().startswith("- "):
                alg_lines.append(lines[j].strip()[2:].strip())
                j += 1
            blocks.append({"type": "alg", "title": title_l, "lines": alg_lines, "span": 1})
            i = j
            continue
        if st.startswith("# "):
            blocks.append({"type": "h5" if mode == "ack" else "h1", "text": st[2:].strip(), "span": 1})
            i += 1
            continue
        if st.startswith("## "):
            blocks.append({"type": "h2", "text": st[3:].strip(), "span": 1})
            i += 1
            continue
        if st.startswith("- "):
            blocks.append({"type": "bullet", "text": st[2:].strip(), "span": 1})
            i += 1
            continue
        m_num = re.match(r"^(\d+)\.\s+(.+)$", st)
        if m_num:
            blocks.append({"type": "num_para", "num": m_num.group(1), "text": m_num.group(2).strip(), "span": 1})
            i += 1
            continue
        if st:
            blocks.append({"type": "para", "text": st, "span": 1})
        i += 1

    # Load template and clear existing sample body children while keeping doc-level sectPr
    doc = Document(str(TEMPLATE_DOCX))
    body_el = doc._body._body
    for child in list(body_el):
        if child.tag != qn("w:sectPr"):
            body_el.remove(child)

    # Remove trailing empty docGrid sectPr at end by configuring it properly after emitting body
    # 1) Title section (1-column, page 1 first footer rId8)
    title_p = doc.add_paragraph(style="papertitle")
    pPr = title_p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:spacing {nsdecls("w")} w:before="40" w:after="80"/>'))
    r_t = title_p.add_run(meta["title"])
    _set_run_font(r_t, "Times New Roman", size_pt=24)

    _add_spacer_sect(
        doc,
        _make_sect_pr(
            num_cols=1, space=720, top=540, bottom=1440, left=893, right=893,
            continuous=False, first_footer_rid="rId8"
        ),
    )

    # 2) Author block (2-column continuous section for 2 authors)
    for idx, auth in enumerate(meta["authors"]):
        ap = doc.add_paragraph(style="Author")
        ap._p.get_or_add_pPr().append(
            parse_xml(f'<w:spacing {nsdecls("w")} w:before="40" w:after="60" w:line="216" w:lineRule="auto"/>')
        )
        r_name = ap.add_run(auth["name"])
        _set_run_font(r_name, "Times New Roman", size_pt=11)
        for line_txt, is_it in [
            (auth["dept"], True),
            (auth["org"], True),
            (auth["city"], False),
            (auth["email"], False),
        ]:
            r_br = ap.add_run()
            r_br.add_break()
            r_ln = ap.add_run(line_txt)
            _set_run_font(r_ln, "Times New Roman", size_pt=9, italic=is_it)
        if idx == 0 and len(meta["authors"]) > 1:
            r_col = ap.add_run()
            br = OxmlElement("w:br")
            br.set(qn("w:type"), "column")
            r_col._r.append(br)

    _add_spacer_sect(
        doc,
        _make_sect_pr(
            num_cols=2, space=720, top=450, bottom=1440, left=893, right=893,
            continuous=True, first_footer_rid="rId8"
        ),
    )

    # 3) Abstract + Index Terms (Keywords) inside 2-column body
    abs_p = doc.add_paragraph(style="Abstract")
    abs_p._p.get_or_add_pPr().append(
        parse_xml(f'<w:spacing {nsdecls("w")} w:before="40" w:after="100" w:line="205" w:lineRule="auto"/>')
    )
    r_albl = abs_p.add_run("Abstract")
    _set_run_font(r_albl, "Times New Roman", size_pt=9, bold=True, italic=True)
    r_adash = abs_p.add_run("\u2014")
    _set_run_font(r_adash, "Times New Roman", size_pt=9, bold=True, italic=False)
    add_rich_runs(abs_p, " ".join(abstract_lines), cites, base_pt=9.0, code_scale=0.90, force_bold=True)

    kw_p = doc.add_paragraph(style="Keywords")
    kw_p._p.get_or_add_pPr().append(
        parse_xml(f'<w:spacing {nsdecls("w")} w:before="0" w:after="120" w:line="205" w:lineRule="auto"/>')
    )
    kw_line = ", ".join(meta["keywords"]) + "."
    r_klbl = kw_p.add_run("Index Terms\u2014")
    _set_run_font(r_klbl, "Times New Roman", size_pt=9, bold=True, italic=True)
    r_ktxt = kw_p.add_run(kw_line)
    _set_run_font(r_ktxt, "Times New Roman", size_pt=9, bold=True, italic=True)

    # 4) Render Body Blocks with automatic continuous 2-col <-> 1-col section transitions
    cur_span = 1  # currently in 2-col section (blocks with span=1)
    eq_counter = 0
    figs_embedded = []
    tables_built = []
    headings_built = []
    last_para = kw_p

    def switch_span(target_span: int):
        nonlocal cur_span, last_para
        if target_span == cur_span:
            return
        sect = _make_sect_pr(
            num_cols=(2 if cur_span == 1 else 1),
            space=(COL2_GAP if cur_span == 1 else 720),
            continuous=True,
        )
        # Prefer attaching sectPr to last paragraph if safe, else add minimal spacer
        if last_para is not None and body_el[-2] is last_para._p:
            _attach_sect_pr(last_para, sect)
        else:
            _add_spacer_sect(doc, sect)
        cur_span = target_span

    for blk in blocks:
        btype = blk["type"]
        target_span = blk.get("span", 1)
        switch_span(target_span)

        if btype == "h1":
            p = doc.add_paragraph(style="Heading1")
            p._p.get_or_add_pPr().append(parse_xml(f'<w:spacing {nsdecls("w")} w:before="115" w:after="48"/>'))
            add_rich_runs(p, blk["text"], cites, base_pt=10.0)
            headings_built.append(("H1", blk["text"]))
            last_para = p
        elif btype == "h2":
            p = doc.add_paragraph(style="Heading2")
            p._p.get_or_add_pPr().append(parse_xml(f'<w:spacing {nsdecls("w")} w:before="88" w:after="38"/>'))
            add_rich_runs(p, blk["text"], cites, base_pt=10.0, force_italic=True)
            headings_built.append(("H2", blk["text"]))
            last_para = p
        elif btype == "h5":
            p = doc.add_paragraph(style="Heading5")
            p._p.get_or_add_pPr().append(parse_xml(f'<w:spacing {nsdecls("w")} w:before="105" w:after="45"/>'))
            add_rich_runs(p, blk["text"], cites, base_pt=10.0)
            headings_built.append(("H5", blk["text"]))
            last_para = p
        elif btype == "para":
            p = doc.add_paragraph(style="BodyText")
            p._p.get_or_add_pPr().append(
                parse_xml(f'<w:spacing {nsdecls("w")} w:after="58" w:line="210" w:lineRule="auto"/>')
            )
            add_rich_runs(p, blk["text"], cites, base_pt=10.0, code_scale=0.90)
            last_para = p
        elif btype == "num_para":
            p = doc.add_paragraph(style="BodyText")
            p._p.get_or_add_pPr().append(
                parse_xml(f'<w:spacing {nsdecls("w")} w:after="52" w:line="210" w:lineRule="auto"/>')
            )
            _emit_styled_text(p, f"{blk['num']}) ", base_pt=10.0, bold=False)
            add_rich_runs(p, blk["text"], cites, base_pt=10.0, code_scale=0.90)
            last_para = p
        elif btype == "bullet":
            p = doc.add_paragraph(style="bulletlist")
            p._p.get_or_add_pPr().append(
                parse_xml(f'<w:spacing {nsdecls("w")} w:after="35" w:line="208" w:lineRule="auto"/>')
            )
            add_rich_runs(p, blk["text"], cites, base_pt=9.5, code_scale=0.90)
            last_para = p
        elif btype == "eq":
            eq_counter += 1
            last_para = add_equation_paragraph(doc, blk["id"], eq_counter)
        elif btype == "alg":
            add_algorithm_box(doc, blk["title"], blk["lines"], cites)
            last_para = None
        elif btype == "table":
            last_para = add_ieee_table(doc, blk["id"], blk["caption"], blk["headers"], blk["rows"], cites, span=target_span)
            tables_built.append(blk["id"])
        elif btype == "figure":
            img_path = FIGURES_DIR / blk["fname"]
            assert img_path.exists(), f"Missing figure: {img_path}"
            fig_p = doc.add_paragraph()
            fig_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fig_p._p.get_or_add_pPr().append(
                parse_xml(f'<w:spacing {nsdecls("w")} w:before="80" w:after="30"/>')
            )
            _set_keep_next(fig_p)
            r_img = fig_p.add_run()
            r_img.add_picture(str(img_path), width=Inches(blk["width"]))

            cap_p = doc.add_paragraph(style="figurecaption")
            cap_p._p.get_or_add_pPr().append(
                parse_xml(f'<w:spacing {nsdecls("w")} w:before="30" w:after="80" w:line="198" w:lineRule="auto"/>')
            )
            add_rich_runs(cap_p, blk["caption"], cites, base_pt=8.0, code_scale=0.90)
            figs_embedded.append(blk["fname"])
            last_para = cap_p

    # Return to 2-column mode for References!
    switch_span(1)
    ref_h = doc.add_paragraph(style="Heading5")
    ref_h._p.get_or_add_pPr().append(parse_xml(f'<w:spacing {nsdecls("w")} w:before="90" w:after="40"/>'))
    ref_h.add_run("References")

    last_ref_p = None
    for num, key in enumerate(cites.order, start=1):
        rp = doc.add_paragraph(style="references")
        rp._p.get_or_add_pPr().append(
            parse_xml(f'<w:spacing {nsdecls("w")} w:after="24" w:line="170" w:lineRule="exact"/>')
        )
        add_rich_runs(rp, ref_map[key], cites, base_pt=8.0, code_scale=0.90)
        last_ref_p = rp

    # Close References in a continuous 2-col section before an empty 1-col final sectPr
    # so Word automatically balances the final page's two columns evenly.
    if last_ref_p is not None:
        _attach_sect_pr(last_ref_p, _make_sect_pr(num_cols=2, space=COL2_GAP, continuous=True))
    final_sect = _make_sect_pr(num_cols=1, space=720, continuous=True)
    old_sect = body_el.find(qn("w:sectPr"))
    if old_sect is not None:
        body_el.remove(old_sect)
    body_el.append(final_sect)

    doc.save(str(OUT_DOCX))

    uncited = [k for k in ref_map if k not in cites.key_to_num]
    manifest = {
        "out_docx": str(OUT_DOCX.relative_to(ROOT)),
        "title": meta["title"],
        "authors": [a["name"] for a in meta["authors"]],
        "figures_embedded": figs_embedded,
        "tables_built": tables_built,
        "equations_built": eq_counter,
        "headings_built": headings_built,
        "references_count": len(cites.order),
        "reference_order": cites.order,
        "uncited_references": uncited,
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built {OUT_DOCX.relative_to(ROOT)} | figs={len(figs_embedded)} | tabs={len(tables_built)} | eqs={eq_counter} | refs={len(cites.order)} | uncited={uncited}")


if __name__ == "__main__":
    build_docx()
