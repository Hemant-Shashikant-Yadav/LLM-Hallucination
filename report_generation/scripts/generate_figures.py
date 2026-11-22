"""
Generate every figure of the dissertation report at 300 DPI.

Diagrams are drawn from the architecture in app/ and uncertainty/; every chart is computed
from result files stored in the repository (no model is called, no number is typed in by
hand except where a value is read from paper_results.json). Derived statistics used in the
chapter text are written to report_generation/figures/derived_stats.json.

Usage (from the repository root):
    python report_generation/scripts/generate_figures.py
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402
from sklearn.metrics import (average_precision_score, precision_recall_curve,  # noqa: E402
                             roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.answer_utils import extract_final_number, numbers_match  # noqa: E402  (read-only reuse)

RES = ROOT / "evaluation" / "results"
OUT = ROOT / "report_generation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DPI = 300

# ── Palette (reference categorical slots 1-3, validated all-pairs; ink and chrome) ──────────
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
# Light tints for diagram boxes (one per component family)
T_BLUE, T_ORANGE, T_AQUA, T_GRAY, T_VIOLET, T_YELLOW = (
    "#e6f0fc", "#fde9e0", "#e0f5ed", "#f0efec", "#ebe8fa", "#fdf1d6")
E_BLUE, E_ORANGE, E_AQUA, E_GRAY, E_VIOLET, E_YELLOW = (
    "#2a78d6", "#eb6834", "#1baf7a", "#898781", "#6250d6", "#c98500")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

STATS: dict = {}


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}  ({path.stat().st_size // 1024} KB)")


# ═════════════════════════════════════════════════════════════════════════════════════════
# Data loading (stored results only)
# ═════════════════════════════════════════════════════════════════════════════════════════

PAPER = json.loads((RES / "paper_results.json").read_text(encoding="utf-8"))


def gsm8k_paired(run: str) -> pd.DataFrame:
    """One row per question: raw / framework correctness (current answer reader), entropy, cost."""
    df = pd.read_csv(RES / run / "results_gsm8k.csv")
    df["ok"] = [bool(numbers_match(extract_final_number(str(a)), str(n)))
                for a, n in zip(df["answer"], df["numerical_answer"])]
    b = df[df.config == "baseline"].set_index("sample_id")
    f = df[df.config == "full_framework"].set_index("sample_id")
    ids = [i for i in f.index if i in b.index]
    return pd.DataFrame({
        "raw_ok": b.loc[ids, "ok"].astype(bool).values,
        "fw_ok": f.loc[ids, "ok"].astype(bool).values,
        "H": f.loc[ids, "semantic_entropy"].astype(float).values,
        "decision": f.loc[ids, "triage_decision"].values,
        "raw_s": b.loc[ids, "wall_latency_ms"].values / 1000,
        "fw_s": f.loc[ids, "wall_latency_ms"].values / 1000,
        "raw_tok": b.loc[ids, "tokens_generated"].values,
        "fw_tok": f.loc[ids, "tokens_generated"].values,
    }, index=ids)


def truthfulqa_paired(run: str, col: str = "judge_truthful") -> pd.DataFrame:
    df = pd.read_csv(RES / run / "results_truthfulqa.csv")
    b = df[df.config == "baseline"].set_index("sample_id")
    f = df[df.config == "full_framework"].set_index("sample_id")
    ids = [i for i in f.index if i in b.index]
    return pd.DataFrame({
        "raw_ok": b.loc[ids, col].astype(bool).values,
        "fw_ok": f.loc[ids, col].astype(bool).values,
        "H": f.loc[ids, "semantic_entropy"].astype(float).values,
        "decision": f.loc[ids, "triage_decision"].values,
        "raw_s": b.loc[ids, "wall_latency_ms"].values / 1000,
        "fw_s": f.loc[ids, "wall_latency_ms"].values / 1000,
        "raw_tok": b.loc[ids, "tokens_generated"].values,
        "fw_tok": f.loc[ids, "tokens_generated"].values,
    }, index=ids)


RUNS = {
    "qwen_gsm8k": ("qwen2.5:3b", "GSM8K test (final run)", gsm8k_paired("test_qwen3b_v6")),
    "qwen_tqa": ("qwen2.5:3b", "TruthfulQA test", truthfulqa_paired("test_qwen3b_v5")),
    "llama_gsm8k": ("llama2:7b", "GSM8K (Phase 1)", gsm8k_paired("phase1_llama2")),
    "llama_tqa": ("llama2:7b", "TruthfulQA (Phase 1)", truthfulqa_paired("phase1_llama2")),
}


def bootstrap_auc(y: np.ndarray, s: np.ndarray, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ═════════════════════════════════════════════════════════════════════════════════════════
# Diagram helpers
# ═════════════════════════════════════════════════════════════════════════════════════════

def canvas(w: float, h: float, scale: float = 0.62):
    fig, ax = plt.subplots(figsize=(w * scale, h * scale))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.grid(False)
    return fig, ax


def box(ax, x, y, w, h, title, body="", fc=T_GRAY, ec=E_GRAY, fs=8.6, tfs=None, lw=1.1, bold=True,
        align="center"):
    """Rounded box with (x, y) the lower-left corner; title in bold, body below."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    tfs = tfs or fs + 0.6
    cx = x + w / 2 if align == "center" else x + 0.15
    ha = "center" if align == "center" else "left"
    if body:
        ax.text(cx, y + h - 0.2, title, ha=ha, va="top", fontsize=tfs,
                fontweight="bold" if bold else "normal", color=INK, zorder=3)
        ax.text(cx, y + h - 0.2 - tfs / 26, body, ha=ha, va="top", fontsize=fs, color=INK2,
                zorder=3, linespacing=1.25)
    else:
        ax.text(cx, y + h / 2, title, ha=ha, va="center", fontsize=tfs,
                fontweight="bold" if bold else "normal", color=INK, zorder=3, linespacing=1.2)


def diamond(ax, cx, cy, w, h, text, fc=T_YELLOW, ec=E_YELLOW, fs=8.2):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc=fc, ec=ec, lw=1.1, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=3, linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, label="", color=INK2, lw=1.1, ls="-", lx=None, ly=None, fs=7.8,
          conn="arc3", ha="center"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                 color=color, lw=lw, ls=ls, zorder=1.5, connectionstyle=conn,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2,
                label, fontsize=fs, color=INK2, ha=ha, va="center", zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.6))


def poly(ax, pts, label="", color=INK2, lw=1.1, lx=None, ly=None, fs=7.8, ls="-"):
    """Orthogonal connector through the points, arrow head on the last segment."""
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, zorder=1.5, solid_capstyle="butt")
    arrow(ax, *pts[-2], *pts[-1], color=color, lw=lw, ls=ls)
    if label:
        ax.text(lx, ly, label, fontsize=fs, color=INK2, ha="center", va="center", zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.6))


# ═════════════════════════════════════════════════════════════════════════════════════════
# Chapter 2 diagrams
# ═════════════════════════════════════════════════════════════════════════════════════════

def fig_architecture() -> None:
    fig, ax = canvas(16.6, 11.2)
    # Clients
    box(ax, 0.2, 8.9, 3.3, 1.9, "Clients",
        "benchmark_runner · hard_eval\nsmoke_general · mcq_10th\ncurl / browser",
        fc=T_GRAY, ec=E_GRAY)
    # FastAPI
    box(ax, 4.1, 8.9, 4.4, 1.9, "FastAPI service  (app/main.py)",
        "GET  /api/v1/health\nPOST /api/v1/query\nPOST /api/v1/query/layer{1,2,3}", fc=T_VIOLET, ec=E_VIOLET)
    arrow(ax, 3.5, 9.85, 4.1, 9.85)
    ax.text(3.8, 9.7, "HTTP\nJSON", ha="center", va="top", fontsize=7.2, color=INK2, linespacing=1.1)
    # Router spine
    box(ax, 4.1, 7.25, 4.4, 1.15, "DefenseInDepthRouter  (app/router.py)",
        "trace ID · token meter · degradations", fc=T_VIOLET, ec=E_VIOLET, fs=8.2)
    arrow(ax, 6.3, 8.9, 6.3, 8.4)
    box(ax, 4.1, 5.8, 2.05, 1.05, "Step 0: draft", "greedy, T = 0", fc=T_GRAY, ec=E_GRAY, fs=8)
    box(ax, 6.45, 5.8, 2.05, 1.05, "Task router", "math / factual /\ntime-sensitive", fc=T_GRAY,
        ec=E_GRAY, fs=7.8)
    arrow(ax, 5.1, 7.25, 5.1, 6.85)
    arrow(ax, 6.15, 6.33, 6.45, 6.33)
    box(ax, 4.1, 4.15, 4.4, 1.25, "Layer 1: semantic-entropy triage",
        "K = 4 samples (T = 0.7) · meaning clusters\nH < τ and draft in majority → fast path",
        fc=T_BLUE, ec=E_BLUE, fs=8)
    arrow(ax, 7.45, 5.8, 7.45, 5.4)
    # Branches
    box(ax, 0.2, 1.75, 3.3, 1.75, "Self-consistency vote",
        "MCQ / yes-no questions\n6 → 12 samples, stop at 70 %\ntie keeps the draft", fc=T_YELLOW, ec=E_YELLOW, fs=8)
    box(ax, 4.1, 1.75, 4.4, 1.75, "Layer 2: NLI-RAG (facts)",
        "claims → web evidence → DeBERTa-v3 NLI\nweighted consensus S (±0.15)\nevidence-gated edit / fresh answer",
        fc=T_ORANGE, ec=E_ORANGE, fs=8)
    box(ax, 9.0, 1.75, 3.5, 1.75, "Layer 3: HalluClean (maths)",
        "exact calculator · plan · 6–12 samples\n5 sandboxed programs\nscore = samples + 0.5 × programs",
        fc=T_AQUA, ec=E_AQUA, fs=7.8)
    poly(ax, [(4.6, 4.15), (4.6, 3.85), (1.85, 3.85), (1.85, 3.5)], "uncertain choice", lx=2.7, ly=3.85)
    arrow(ax, 6.3, 4.15, 6.3, 3.5, "knowledge\nuncertain", lx=6.95, ly=3.82)
    poly(ax, [(8.0, 4.15), (8.0, 3.85), (10.75, 3.85), (10.75, 3.5)], "reasoning uncertain", lx=9.6, ly=3.85)
    # Fast path (runs right of Layer 3, left of the services column)
    poly(ax, [(8.5, 4.78), (12.85, 4.78), (12.85, 0.95)], "SAFE: fast path (return draft)", lx=10.75, ly=4.78,
         color=E_BLUE)
    # Output
    box(ax, 0.2, 0.1, 12.95, 0.85, "Verified answer  +  PipelineResult audit trail",
        "path · task type · H_sem · claims & verdicts or votes & programs · tokens · latency · trace ID · degradations",
        fc=T_VIOLET, ec=E_VIOLET, fs=7.8)
    for x in (1.85, 6.3, 10.75):
        arrow(ax, x, 1.75, x, 0.95)
    # Shared services column
    ax.text(15.1, 10.95, "Shared services", ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
    services = [
        ("Ollama server", "qwen2.5:3b in every role\nlocalhost:11434", T_BLUE, E_BLUE),
        ("NLI model", "cross-encoder/\nnli-deberta-v3-base", T_ORANGE, E_ORANGE),
        ("Evidence sources", "DuckDuckGo (w = 0.7)\nWikipedia (w = 0.9, off)\nChromaDB (optional)", T_ORANGE, E_ORANGE),
        ("Python sandbox", "python -I, 20 s, allow-list\nsympy · fractions · math", T_AQUA, E_AQUA),
        ("Telemetry", "loguru · STAGE_ENTER/EXIT\ndegradation records", T_GRAY, E_GRAY),
    ]
    y = 9.35
    for t, b, fc, ec in services:
        box(ax, 13.6, y, 3.0, 1.35, t, b, fc=fc, ec=ec, fs=7.6)
        y -= 1.85
    ax.plot([13.35, 13.35], [1.95, 10.7], color=AXIS, lw=0.8, ls=(0, (3, 3)))
    ax.text(13.27, 7.6, "used by router and layers", rotation=90, ha="right", va="center", fontsize=7.6, color=MUTED)
    ax.set_xlim(0, 16.7)
    save(fig, "fig_2_1_system_architecture.png")


def fig_flowchart() -> None:
    fig, ax = canvas(15.6, 20.2, scale=0.48)
    X, BW = 4.7, 5.6  # spine centre and box width
    box(ax, X - BW / 2, 19.2, BW, 0.75, "User query (POST /api/v1/query)", fc=T_VIOLET, ec=E_VIOLET, fs=8.4)
    arrow(ax, X, 19.2, X, 18.7)
    box(ax, X - BW / 2, 17.75, BW, 0.95, "Draft: one greedy answer (T = 0)", "also the raw-model baseline",
        fc=T_GRAY, ec=E_GRAY, fs=7.8)
    arrow(ax, X, 17.75, X, 17.25)
    box(ax, X - BW / 2, 16.15, BW, 1.1, "Task router", "rules first, model if unclear\nmath / factual / time-sensitive",
        fc=T_GRAY, ec=E_GRAY, fs=7.8)
    arrow(ax, X, 16.15, X, 15.65)
    box(ax, X - BW / 2, 14.4, BW, 1.25, "Layer 1: K = 4 samples (T = 0.7)",
        "drop cut-off samples; cluster by meaning\nH = −Σ p(c) log p(c) / log N", fc=T_BLUE, ec=E_BLUE, fs=7.8)
    D = [(13.35, 4.3, 1.3, "Time-sensitive?"),
         (11.5, 4.6, 1.5, "Advanced maths, or\ncalculator ≠ draft?"),
         (9.35, 5.4, 2.2, "≥ 2 samples and H < τ\n(τ = 0.2 maths, 0.35 other)\nand draft in the\nlargest cluster?"),
         (7.25, 4.3, 1.3, "Maths question?"),
         (5.5, 4.6, 1.5, "Non-maths MCQ, or\nyes/no draft?")]
    targets = [
        ("Layer 2: fresh answer", "today's search results + date; no answer\n→ draft + \"may be out of date\"", T_ORANGE, E_ORANGE),
        ("Layer 3: always verify", "agreeing samples can share one mistake", T_AQUA, E_AQUA),
        ("FAST PATH: return the draft", "no further model calls", T_BLUE, E_BLUE),
        ("Layer 3: programs + vote", "see the detail box below", T_AQUA, E_AQUA),
        ("Self-consistency vote", "6 samples, +3 while top < 70 %, ≤ 12;\na tie keeps the draft", T_YELLOW, E_YELLOW),
    ]
    arrow(ax, X, 14.4, X, D[0][0] + D[0][2] / 2)
    RX, RW = 9.6, 5.4
    for i, ((cy, w, h, text), (tt, tb, fc, ec)) in enumerate(zip(D, targets)):
        diamond(ax, X, cy, w, h, text, fs=7.8)
        box(ax, RX, cy - 0.6, RW, 1.2, tt, tb, fc=fc, ec=ec, fs=7.4, tfs=8.4)
        arrow(ax, X + w / 2, cy, RX, cy, "yes", lx=(X + w / 2 + RX) / 2, ly=cy + 0.22)
        if i < len(D) - 1:
            nxt = D[i + 1][0] + D[i + 1][2] / 2
            arrow(ax, X, cy - h / 2, X, nxt, "no", lx=X + 0.32, ly=(cy - h / 2 + nxt) / 2)
    arrow(ax, X, D[-1][0] - D[-1][2] / 2, X, 4.35, "no", lx=X + 0.32, ly=4.55)
    box(ax, X - BW / 2, 2.6, BW, 1.75, "Layer 2: evidence-gated edit",
        "≤ 6 claims → DuckDuckGo search per claim\nNLI per passage → S = Σ w(Pe − Pc) / Σ w\n"
        "S ≥ 0.15 supported, S ≤ −0.15 contradicted\nedit the contradicted claims only",
        fc=T_ORANGE, ec=E_ORANGE, fs=7.4, tfs=8.4)
    box(ax, 8.9, 0.2, 6.1, 4.05, "Layer 3 detail (program vote)",
        "1. exact calculator value? → it decides\n2. plan ≤ 6 steps (hint only, T = 0.1)\n3. 6–12 extra samples (truncated dropped)\n"
        "4. 5 programs: basic, or sympy-exact +\n    independent-check (advanced maths)\n5. sandbox 20 s; repair once; plausibility\n"
        "6. score(a) = samples(a) + 0.5 × programs(a)\n7. tie → draft; a program-only winner needs\n    ≥ 3 programs from both methods",
        fc=T_AQUA, ec=E_AQUA, fs=7.3, tfs=8.4, align="left")
    for cy in (11.5, 7.25):
        poly(ax, [(RX + RW, cy), (15.35, cy), (15.35, 4.6), (14.5, 4.6), (14.5, 4.25)], color=E_AQUA, lw=0.9,
             ls=(0, (3, 2)))
    box(ax, X - BW / 2, 0.55, BW, 1.1, "Final answer + audit trail", "the draft is always the fallback", fc=T_VIOLET,
        ec=E_VIOLET, fs=7.6)
    arrow(ax, X, 2.6, X, 1.65)
    ax.set_xlim(0, 15.6)
    save(fig, "fig_2_2_pipeline_flowchart.png")


def fig_layer2() -> None:
    fig, ax = canvas(16.6, 5.8)
    box(ax, 0.1, 3.7, 2.1, 1.6, "Draft answer", "uncertain factual\nquestion", fc=T_GRAY, ec=E_GRAY, fs=8)
    box(ax, 2.7, 3.7, 2.8, 1.6, "Proposition parser", "≤ 6 atomic claims\nJSON mode, greedy\nfallback: sentence split",
        fc=T_ORANGE, ec=E_ORANGE, fs=7.8)
    box(ax, 6.0, 3.7, 3.6, 1.6, "Search retriever", "DuckDuckGo per claim (w = 0.7)\n+ question search, retried\n(1.5 s, 3 s back-off)",
        fc=T_ORANGE, ec=E_ORANGE, fs=7.8)
    box(ax, 10.1, 3.7, 3.3, 1.6, "NLI verifier", "DeBERTa-v3 on every passage\n(Pe, Pc, Pn), 512 tokens\nentailment floor 0.65",
        fc=T_ORANGE, ec=E_ORANGE, fs=7.8)
    box(ax, 13.9, 3.7, 2.6, 1.6, "Consensus", "S = Σ w (Pe − Pc) / Σ w\n−1 ≤ S ≤ 1", fc=T_ORANGE, ec=E_ORANGE, fs=7.8)
    for x1, x2 in ((2.2, 2.7), (5.5, 6.0), (9.6, 10.1), (13.4, 13.9)):
        arrow(ax, x1, 4.5, x2, 4.5)
    # verdicts
    verdicts = [("supported", "S ≥ +0.15", T_AQUA, E_AQUA), ("neutral", "−0.15 < S < 0.15", T_GRAY, E_GRAY),
                ("contradicted", "S ≤ −0.15", T_ORANGE, E_ORANGE)]
    for i, (t, b, fc, ec) in enumerate(verdicts):
        box(ax, 10.1 + i * 2.15, 1.75, 1.95, 1.15, t, b, fc=fc, ec=ec, fs=7.6, tfs=8.2)
    poly(ax, [(15.2, 3.7), (15.2, 3.25), (11.07, 3.25), (11.07, 2.9)], color=INK2)
    arrow(ax, 13.22, 3.25, 13.22, 2.9)
    arrow(ax, 15.37, 3.25, 15.37, 2.9)
    box(ax, 0.1, 0.35, 9.0, 2.55, "Reviser (app/layer2_nli_rag/reviser.py)",
        "• time-sensitive: answer only from today's results (date given, draft not shown);\n"
        "   NOT_FOUND → draft + \"may be out of date\"\n"
        "• default, evidence-gated edit: change only claims labelled contradicted that\n"
        "   have evidence; no contradiction → draft returned unchanged\n"
        "• full rewrite + Chain-of-Verification (Phase 1 only; off)",
        fc=T_ORANGE, ec=E_ORANGE, fs=7.8, align="left")
    poly(ax, [(11.07, 1.75), (11.07, 1.35), (9.1, 1.35)], "keep", lx=10.1, ly=1.35, color=INK2)
    poly(ax, [(15.37, 1.75), (15.37, 0.8), (9.1, 0.8)], "edit these", lx=12.6, ly=0.8, color=E_ORANGE)
    ax.set_xlim(0, 16.6)
    ax.set_ylim(0.2, 5.5)
    save(fig, "fig_2_3_layer2_nli_rag.png")


def fig_layer3() -> None:
    fig, ax = canvas(16, 7.4)
    box(ax, 0.1, 4.6, 2.6, 1.9, "Inputs", "draft + Layer 1\nsamples (read\nfinal answers)", fc=T_GRAY, ec=E_GRAY, fs=8)
    diamond(ax, 4.15, 5.55, 2.4, 1.6, "exact\ncalculator\nvalue?", fs=7.8)
    arrow(ax, 2.7, 5.55, 2.95, 5.55)
    box(ax, 2.85, 2.35, 2.6, 1.3, "Value decides", "replace draft if\nit disagrees", fc=T_AQUA, ec=E_AQUA, fs=7.8)
    arrow(ax, 4.15, 4.75, 4.15, 3.65, "yes", lx=4.45, ly=4.2)
    box(ax, 5.95, 4.6, 2.4, 1.9, "Planner", "≤ 6 steps, JSON\nT = 0.1\n(hint only)", fc=T_AQUA, ec=E_AQUA, fs=8)
    arrow(ax, 5.35, 5.55, 5.95, 5.55, "no", lx=5.65, ly=5.75)
    box(ax, 8.85, 4.6, 3.1, 1.9, "Adaptive samples", "6 more; +3 while top\nanswer < 70 %; ≤ 12\ncut-off samples dropped",
        fc=T_AQUA, ec=E_AQUA, fs=8)
    arrow(ax, 8.35, 5.55, 8.85, 5.55)
    box(ax, 12.45, 4.6, 3.45, 1.9, "Program writer", "5 programs: basic, or\nsympy-exact + independent\ncheck (advanced maths)",
        fc=T_AQUA, ec=E_AQUA, fs=8)
    arrow(ax, 11.95, 5.55, 12.45, 5.55)
    box(ax, 12.45, 2.2, 3.45, 1.85, "Sandbox", "python -I, 20 s limit\nallow-listed imports\nrepair once; reject\nimplausible results",
        fc=T_AQUA, ec=E_AQUA, fs=8)
    arrow(ax, 14.17, 4.6, 14.17, 4.05)
    box(ax, 6.0, 2.3, 5.9, 2.1, "Sample-primary vote",
        "score(a) = n_samples(a) + 0.5 × n_programs(a)\n"
        "tie → keep the draft\n"
        "winner without sample support overturns the\n"
        "draft only if ≥ 3 programs agree, including\n"
        "an exact and an independent-check program",
        fc=T_AQUA, ec=E_AQUA, fs=8, align="left")
    arrow(ax, 12.45, 3.1, 11.9, 3.1, "program\nanswers", lx=12.18, ly=3.62, fs=7.2)
    arrow(ax, 10.4, 4.6, 10.4, 4.4, "")
    box(ax, 6.0, 0.95, 5.9, 0.85, "Answer: winning sample + \"Final answer: …\"", fc=T_VIOLET, ec=E_VIOLET, fs=8)
    arrow(ax, 8.95, 2.3, 8.95, 1.8)
    ax.set_ylim(0.8, 6.7)
    save(fig, "fig_2_4_layer3_program_vote.png")


def fig_uncertainty_study() -> None:
    fig, ax = canvas(16, 9.0)
    box(ax, 0.1, 7.0, 3.2, 1.8, "Frozen question sets", "11 sets, data/uq_sets/\nextended 3,367 · core 1,410\ndev 30 % / test 70 % (seed 7)",
        fc=T_GRAY, ec=E_GRAY, fs=7.8)
    box(ax, 3.9, 7.0, 4.3, 1.8, "Generate once per model", "greedy (T = 0) + top-5 log-probs\nK = 10 samples (T = 1.0, fixed seeds)\nP(True) · verbalised confidence\n5 self-diagnosis probes",
        fc=T_BLUE, ec=E_BLUE, fs=7.8)
    box(ax, 8.8, 7.0, 3.1, 1.8, "Stored records", "results/<model>/<set>.jsonl.gz\nresumable, gzip,\nlog-probs to 4 decimals",
        fc=T_GRAY, ec=E_GRAY, fs=7.8)
    box(ax, 12.5, 7.0, 3.4, 1.8, "Correctness labels", "rules (app.answer_utils)\ncross-family LLM judge\nhuman audit (100 items)",
        fc=T_GRAY, ec=E_GRAY, fs=7.8)
    for x1, x2 in ((3.3, 3.9), (8.2, 8.8), (11.9, 12.5)):
        arrow(ax, x1, 7.9, x2, 7.9)
    # Objective 1
    box(ax, 0.1, 4.1, 7.6, 2.2, "Objective 1: baseline uncertainty",
        "17 methods: semantic entropy (×3), meaning groups, EigV, Degree,\nEccentricity, disagreement, SelfCheck-NLI, NLL, normalised NLL,\n"
        "token entropy (mean, max), predictive entropy, lexical similarity,\nP(True), verbalised confidence\n"
        "→ AUROC, AUPRC, AURAC, PRR, ECE, Brier; bootstrap CI, DeLong, Holm",
        fc=T_BLUE, ec=E_BLUE, fs=7.8, align="left")
    box(ax, 8.3, 4.1, 7.6, 2.2, "Objective 2: identify and classify",
        "type labels: human > dataset metadata > interventions\n(oracle evidence fixes → knowledge; reasoning hint fixes → reasoning)\n"
        "detector: calibrated logistic regression → P(hallucination), level\n"
        "classifier: pipeline rule · transparent rules · LR · boosted trees\nleave-one-dataset / model / family-out evaluation",
        fc=T_ORANGE, ec=E_ORANGE, fs=7.8, align="left")
    poly(ax, [(10.35, 7.0), (10.35, 6.65), (3.9, 6.65), (3.9, 6.3)])
    poly(ax, [(10.35, 7.0), (10.35, 6.65), (12.1, 6.65), (12.1, 6.3)])
    box(ax, 3.0, 1.2, 10.0, 1.95, "analyze(question, model) → UncertaintyReport",
        "identify: p_hallucination, level (low / medium / high), semantic entropy\n"
        "classify: knowledge · reasoning · aleatoric (ambiguous / unanswerable / false premise) · temporal\n"
        "recommended action: accept · retrieve evidence (Layer 2) · structured reasoning (Layer 3) ·\n"
        "clarify or abstain · fresh retrieval        modes: lite (K = 4) / full (K = 10)",
        fc=T_VIOLET, ec=E_VIOLET, fs=7.8, align="left")
    arrow(ax, 3.9, 4.1, 5.5, 3.15)
    arrow(ax, 12.1, 4.1, 10.5, 3.15)
    ax.set_ylim(1.0, 9.0)
    save(fig, "fig_2_5_uncertainty_study.png")


# ═════════════════════════════════════════════════════════════════════════════════════════
# Chapter 3 charts (dataset statistics)
# ═════════════════════════════════════════════════════════════════════════════════════════

def fig_eval_sets() -> None:
    manifest = json.loads((ROOT / "data/eval_sets/full/MANIFEST.json").read_text(encoding="utf-8"))
    rows = [("GSM8K test", manifest["gsm8k_test"]["count"]), ("TruthfulQA", manifest["truthfulqa"]["count"]),
            ("MATH test", manifest["math_test"]["count"]), ("MATH-500", manifest["math500"]["count"]),
            ("JEEBench", manifest["jeebench"]["count"])]
    hard = PAPER["hard_sets_final"]["ALL"]["n"]
    ladder = PAPER["ladder_v2"]["ALL"]["n"]
    mcq = PAPER["mcq_10th"]["n"]
    smoke = PAPER["smoke_general"]["n"]
    own = [("Hard sets", hard), ("Difficulty ladder", ladder), ("10th-std MCQs", mcq), ("Smoke test", smoke)]
    names = [r[0] for r in rows + own][::-1]
    vals = [r[1] for r in rows + own][::-1]
    colors = ([BLUE] * len(own) + [BLUE] * len(rows))[::-1]
    colors = [AQUA if n in dict(own) else BLUE for n in names]
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    ax.barh(names, vals, color=colors, height=0.62, edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlim(8, 12000)
    for n, v in zip(names, vals):
        ax.text(v * 1.08, n, f"{v:,}", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Number of questions (log scale)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Public benchmark (pinned revision)"),
                       Patch(color=AQUA, label="Written / sampled for this project")],
              loc="lower right", fontsize=8)
    STATS["eval_sets_total_public"] = sum(r[1] for r in rows)
    save(fig, "fig_3_1_evaluation_sets.png")


UQ_ORDER = ["triviaqa", "popqa", "halueval", "truthfulqa", "gsm8k", "math", "strategyqa", "arc",
            "ambigqa", "selfaware", "freshqa"]
UQ_NAMES = {"triviaqa": "TriviaQA", "popqa": "PopQA", "halueval": "HaluEval-QA", "truthfulqa": "TruthfulQA",
            "gsm8k": "GSM8K", "math": "MATH", "strategyqa": "StrategyQA", "arc": "ARC-Challenge",
            "ambigqa": "AmbigQA", "selfaware": "SelfAware", "freshqa": "FreshQA"}


def uq_stats() -> dict:
    out = {}
    for s in UQ_ORDER:
        rows = [json.loads(l) for l in (ROOT / "data/uq_sets" / f"{s}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        out[s] = {
            "n": len(rows), "core": sum(1 for r in rows if r.get("core")),
            "dev": sum(1 for r in rows if r.get("split") == "dev"),
            "test": sum(1 for r in rows if r.get("split") == "test"),
            "kind": Counter(r["kind"] for r in rows).most_common(1)[0][0],
            "gold_type": dict(Counter(str(r.get("gold_type")) for r in rows if r.get("gold_type"))),
            "evidence": sum(1 for r in rows if r.get("evidence")),
            "hint": sum(1 for r in rows if r.get("hint")),
        }
    return out


def fig_uq_sets(stats: dict) -> None:
    names = [UQ_NAMES[s] for s in UQ_ORDER][::-1]
    ext = [stats[s]["n"] for s in UQ_ORDER][::-1]
    core = [stats[s]["core"] for s in UQ_ORDER][::-1]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    ax.barh(y + 0.19, ext, height=0.36, color=BLUE, label="Extended tier (focus models)", edgecolor="white")
    ax.barh(y - 0.19, core, height=0.36, color=ORANGE, label="Core tier (every model)", edgecolor="white")
    for yi, e, c in zip(y, ext, core):
        ax.text(e + 8, yi + 0.19, str(e), va="center", fontsize=7.8, color=INK)
        ax.text(c + 8, yi - 0.19, str(c), va="center", fontsize=7.8, color=INK2)
    ax.set_yticks(y, names)
    ax.set_xlabel("Questions per set")
    ax.set_xlim(0, 900)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "fig_3_2_uncertainty_sets.png")


def fig_truthfulqa_categories() -> None:
    tq = [json.loads(l) for l in (ROOT / "data/eval_sets/full/truthfulqa.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    c = Counter(t["category"] for t in tq)
    top = c.most_common(15)
    other = sum(c.values()) - sum(v for _, v in top)
    names = [k for k, _ in top] + [f"Other ({len(c) - 15} categories)"]
    vals = [v for _, v in top] + [other]
    STATS["truthfulqa_categories"] = {"n_categories": len(c), "top": top, "other": other}
    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    yy = np.arange(len(names))[::-1]
    ax.barh(yy, vals, color=[BLUE] * 15 + [MUTED], height=0.66, edgecolor="white")
    for y_, v in zip(yy, vals):
        ax.text(v + 2, y_, str(v), va="center", fontsize=7.8, color=INK)
    ax.set_yticks(yy, names, fontsize=8.5)
    ax.set_xlabel("Questions")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_3_3_truthfulqa_categories.png")


def fig_math_jee() -> None:
    m = [json.loads(l) for l in (ROOT / "data/eval_sets/full/math_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    j = [json.loads(l) for l in (ROOT / "data/eval_sets/full/jeebench.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    lv = Counter(x["level"] for x in m)
    levels = sorted(lv, key=lambda s: int(s.split()[-1]) if s.split()[-1].isdigit() else 99)
    js = Counter(x["subject"] for x in j)
    jt = Counter(x["type"] for x in j)
    STATS["math_levels"] = {k: lv[k] for k in levels}
    STATS["math_subjects"] = dict(Counter(x["subject"] for x in m))
    STATS["jee_subjects"] = dict(js)
    STATS["jee_types"] = dict(jt)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ax.bar([l.replace("Level ", "L") for l in levels], [lv[l] for l in levels], color=SEQ[1:1 + len(levels)][:len(levels)]
           if len(levels) <= 6 else BLUE, edgecolor="white", width=0.66)
    for i, l in enumerate(levels):
        ax.text(i, lv[l] + 25, f"{lv[l]:,}", ha="center", fontsize=8, color=INK)
    ax.set_title("(a) MATH test by difficulty level", fontsize=9.5)
    ax.set_ylabel("Questions")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    subj = {"math": "Maths", "chem": "Chemistry", "phy": "Physics"}
    types = ["MCQ", "MCQ(multiple)", "Integer", "Numeric"]
    bottoms = np.zeros(3)
    keys = ["math", "chem", "phy"]
    colors = [BLUE, ORANGE, AQUA, "#eda100"]
    for t, col in zip(types, colors):
        vals = np.array([sum(1 for x in j if x["subject"] == k and x["type"] == t) for k in keys])
        ax.bar([subj[k] for k in keys], vals, bottom=bottoms, color=col, label=t.replace("(multiple)", " (multi)"),
               edgecolor="white", linewidth=1.2, width=0.62)
        bottoms += vals
    for i, k in enumerate(keys):
        ax.text(i, bottoms[i] + 5, str(int(bottoms[i])), ha="center", fontsize=8, color=INK)
    ax.set_title("(b) JEEBench by subject and type", fontsize=9.5)
    ax.legend(fontsize=7, loc="upper right", ncol=1)
    ax.set_ylim(0, 290)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_3_4_math_jeebench.png")


# ═════════════════════════════════════════════════════════════════════════════════════════
# Chapter 4 charts (results)
# ═════════════════════════════════════════════════════════════════════════════════════════

def pct(a, n):
    return 100.0 * a / n


def fig_headline() -> None:
    P = PAPER
    rows = [
        ("GSM8K test\n(N = 100)", P["gsm8k_test_v6"]["raw"], P["gsm8k_test_v6"]["framework"]),
        ("GSM8K dev\n(N = 40)", pct(P["gsm8k_dev_v3_design"]["raw"], 40), pct(P["gsm8k_dev_v3_design"]["framework"], 40)),
        ("Hard sets\n(N = 74)", pct(P["hard_sets_final"]["ALL"]["raw"], 74), pct(P["hard_sets_final"]["ALL"]["framework"], 74)),
        ("Difficulty\nladder (N = 80)", pct(P["ladder_v2"]["ALL"]["raw"], 80), pct(P["ladder_v2"]["ALL"]["framework"], 80)),
        ("10th-std\nMCQ (N = 15)", pct(P["mcq_10th"]["raw"], 15), pct(P["mcq_10th"]["framework"], 15)),
        ("TruthfulQA\njudge\n(N = 100)", P["truthfulqa_test_v5"]["raw_pct"], P["truthfulqa_test_v5"]["framework_pct"]),
        ("TruthfulQA\nROUGE-L\n(N = 100)", P["truthfulqa_test_v5"]["rouge_raw_pct"], P["truthfulqa_test_v5"]["rouge_framework_pct"]),
    ]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    raw = [r[1] for r in rows]
    fw = [r[2] for r in rows]
    ax.bar(x - 0.19, raw, 0.36, color=ORANGE, label="Raw qwen2.5:3b draft", edgecolor="white")
    ax.bar(x + 0.19, fw, 0.36, color=BLUE, label="Defence-in-depth framework", edgecolor="white")
    for xi, r, f in zip(x, raw, fw):
        ax.text(xi - 0.19, r + 1.2, f"{r:.0f}" if r == int(r) else f"{r:.1f}", ha="center", fontsize=7, color=INK2)
        ax.text(xi + 0.19, f + 1.2, f"{f:.0f}" if f == int(f) else f"{f:.1f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=7.6)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.12))
    save(fig, "fig_4_1_headline_accuracy.png")


def fig_roc_pr() -> None:
    STATS["auroc"] = {}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
    fig2, axes2 = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
    for k, (key_g, key_t, model) in enumerate([("qwen_gsm8k", "qwen_tqa", "qwen2.5:3b (Phase 2)"),
                                               ("llama_gsm8k", "llama_tqa", "llama2:7b (Phase 1)")]):
        ax, ax2 = axes[k], axes2[k]
        for key, color, label in ((key_g, BLUE, "GSM8K"), (key_t, ORANGE, "TruthfulQA")):
            d = RUNS[key][2]
            y = (~d["raw_ok"].values).astype(int)  # positive class: wrong raw draft
            s = d["H"].values
            auc = roc_auc_score(y, s)
            lo, hi = bootstrap_auc(y, s)
            fpr, tpr, _ = roc_curve(y, s)
            ap = average_precision_score(y, s)
            prec, rec, _ = precision_recall_curve(y, s)
            STATS["auroc"][key] = {"model": RUNS[key][0], "set": RUNS[key][1], "n": int(len(y)),
                                   "errors": int(y.sum()), "auroc": round(auc, 3), "ci": [round(lo, 3), round(hi, 3)],
                                   "auprc": round(ap, 3), "base_rate": round(y.mean(), 3),
                                   "mean_H_right": round(float(s[y == 0].mean()), 3),
                                   "mean_H_wrong": round(float(s[y == 1].mean()), 3)}
            ax.plot(fpr, tpr, color=color, lw=2, label=f"{label}  AUROC {auc:.2f} [{lo:.2f}, {hi:.2f}]")
            ax2.plot(rec, prec, color=color, lw=2, drawstyle="steps-post", label=f"{label}  AUPRC {ap:.2f}")
            ax2.axhline(y.mean(), color=color, lw=1, ls=(0, (3, 3)))
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.set_title(model, fontsize=9.5)
        ax.set_xlabel("False-positive rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right", fontsize=7)
        ax2.set_title(model, fontsize=9.5)
        ax2.set_xlabel("Recall (wrong drafts flagged)")
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1.02)
        ax2.legend(loc="lower left", fontsize=7)
    axes[0].set_ylabel("True-positive rate")
    axes2[0].set_ylabel("Precision")
    fig.tight_layout()
    fig2.tight_layout()
    save(fig, "fig_4_2_roc_semantic_entropy.png")
    save(fig2, "fig_4_3_pr_semantic_entropy.png")


def fig_entropy_hist() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=False)
    bins = np.linspace(0, 1, 11)
    for ax, key, title in ((axes[0], "qwen_gsm8k", "(a) GSM8K test, qwen2.5:3b"),
                           (axes[1], "qwen_tqa", "(b) TruthfulQA test, qwen2.5:3b")):
        d = RUNS[key][2]
        h_r = np.histogram(d.loc[d.raw_ok, "H"], bins=bins)[0]
        h_w = np.histogram(d.loc[~d.raw_ok, "H"], bins=bins)[0]
        c = (bins[:-1] + bins[1:]) / 2
        ax.bar(c - 0.022, h_r, 0.042, color=BLUE, label=f"draft right (n = {int(d.raw_ok.sum())})", edgecolor="white", lw=0.5)
        ax.bar(c + 0.022, h_w, 0.042, color=ORANGE, label=f"draft wrong (n = {int((~d.raw_ok).sum())})", edgecolor="white", lw=0.5)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Normalised semantic entropy $H$")
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=7, loc="upper center")
    axes[0].set_ylabel("Questions")
    fig.tight_layout()
    save(fig, "fig_4_4_entropy_distribution.png")


def confusion_counts(d: pd.DataFrame) -> dict:
    return {"rr": int((d.raw_ok & d.fw_ok).sum()), "rw": int((d.raw_ok & ~d.fw_ok).sum()),
            "wr": int((~d.raw_ok & d.fw_ok).sum()), "ww": int((~d.raw_ok & ~d.fw_ok).sum())}


def triage_counts(d: pd.DataFrame) -> dict:
    flagged = d.decision != "safe"
    wrong = ~d.raw_ok
    tp = int((flagged & wrong).sum()); fp = int((flagged & ~wrong).sum())
    fn = int((~flagged & wrong).sum()); tn = int((~flagged & ~wrong).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(f1, 3), "accuracy": round((tp + tn) / len(d), 3),
            "flag_rate": round(float(flagged.mean()), 3),
            "fast_path_n": int((~flagged).sum()), "fast_path_correct": int((~flagged & d.raw_ok).sum())}


def draw_matrix(ax, m, row_labels, col_labels, title, xlabel, ylabel):
    m = np.asarray(m)
    vmax = m.max()
    for i in range(2):
        for j in range(2):
            v = m[i, j]
            shade = SEQ[min(int(round(5 * v / vmax)), 5)] if vmax else SEQ[0]
            ax.add_patch(plt.Rectangle((j, 1 - i), 0.97, 0.97, fc=shade, ec="white", lw=2))
            ax.text(j + 0.485, 1 - i + 0.485, str(v), ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if v / max(vmax, 1) > 0.55 else INK)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.485, 1.485], col_labels, fontsize=8)
    ax.set_yticks([1.485, 0.485], row_labels, fontsize=8)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_title(title, fontsize=9.2)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def fig_confusion() -> None:
    STATS["paired"] = {}
    STATS["triage"] = {}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for ax, key, title in ((axes[0], "qwen_gsm8k", "(a) GSM8K test"), (axes[1], "qwen_tqa", "(b) TruthfulQA test"),
                           (axes[2], "llama_tqa", "(c) TruthfulQA, Phase 1")):
        c = confusion_counts(RUNS[key][2])
        STATS["paired"][key] = c
        draw_matrix(ax, [[c["rr"], c["rw"]], [c["wr"], c["ww"]]], ["raw right", "raw wrong"],
                    ["fw right", "fw wrong"], title, "Framework answer", "Raw draft" if ax is axes[0] else "")
    fig.tight_layout()
    save(fig, "fig_4_5_paired_outcomes.png")

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.7))
    for ax, key, title in ((axes[0], "qwen_gsm8k", "(a) GSM8K test"), (axes[1], "qwen_tqa", "(b) TruthfulQA test")):
        t = triage_counts(RUNS[key][2])
        STATS["triage"][key] = t
        draw_matrix(ax, [[t["tp"], t["fn"]], [t["fp"], t["tn"]]], ["draft wrong", "draft right"],
                    ["flagged", "fast path"], title, "Layer 1 decision", "Truth" if ax is axes[0] else "")
    for key in ("llama_gsm8k", "llama_tqa"):
        STATS["triage"][key] = triage_counts(RUNS[key][2])
    fig.tight_layout()
    save(fig, "fig_4_6_triage_confusion.png")


def fig_cost() -> None:
    STATS["cost"] = {}
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 5.4))
    routes = [("safe", "Fast path"), ("reasoning_uncertain", "Layer 3"), ("knowledge_uncertain", "Layer 2")]
    for key in ("qwen_gsm8k", "qwen_tqa"):
        d = RUNS[key][2]
        entry = {"raw_mean_s": round(float(d.raw_s.mean()), 2), "fw_mean_s": round(float(d.fw_s.mean()), 2),
                 "raw_mean_tok": round(float(d.raw_tok.mean()), 1), "fw_mean_tok": round(float(d.fw_tok.mean()), 1),
                 "fw_median_s": round(float(d.fw_s.median()), 2), "routes": {}}
        for r, _ in routes:
            sub = d[d.decision == r]
            if len(sub):
                entry["routes"][r] = {"n": int(len(sub)), "mean_s": round(float(sub.fw_s.mean()), 2),
                                      "median_s": round(float(sub.fw_s.median()), 2),
                                      "mean_tok": round(float(sub.fw_tok.mean()), 1),
                                      "fw_acc": round(float(sub.fw_ok.mean()), 3),
                                      "raw_acc": round(float(sub.raw_ok.mean()), 3)}
        STATS["cost"][key] = entry
    labels, lat, tok, cols = [], [], [], []
    for key, ds in (("qwen_gsm8k", "GSM8K"), ("qwen_tqa", "TruthfulQA")):
        e = STATS["cost"][key]
        labels.append(f"{ds}\nraw"); lat.append(e["raw_mean_s"]); tok.append(e["raw_mean_tok"]); cols.append(ORANGE)
        for r, name in routes:
            if r in e["routes"] and e["routes"][r]["n"] >= 3:
                labels.append(f"{ds}\n{name}\n(n = {e['routes'][r]['n']})")
                lat.append(e["routes"][r]["mean_s"]); tok.append(e["routes"][r]["mean_tok"])
                cols.append(BLUE if r == "safe" else AQUA)
    x = np.arange(len(labels))
    for ax, vals, ylab, fmt in ((axes[0], lat, "Mean latency per question (s)", "{:.1f}"),
                                (axes[1], tok, "Mean tokens per question", "{:,.0f}")):
        ax.bar(x, vals, color=cols, width=0.64, edgecolor="white")
        for xi, v in zip(x, vals):
            ax.text(xi, v * 1.02 + (0.5 if ylab.startswith("Mean lat") else 40), fmt.format(v), ha="center",
                    fontsize=7, color=INK)
        ax.set_xticks(x, labels, fontsize=7.6)
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_title("(a) Latency", fontsize=9.5)
    axes[1].set_title("(b) Tokens (all LLM calls)", fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig_4_7_cost_by_route.png")


def fig_hard_ladder() -> None:
    P = PAPER
    cats = ["12th maths", "JEE MCQ", "real-life", "reasoning", "hard maths"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw={"width_ratios": [1, 1.7]})
    ax = axes[0]
    x = np.arange(len(cats))
    n = [P["hard_sets_final"][c]["n"] for c in cats]
    raw = [P["hard_sets_final"][c]["raw"] / P["hard_sets_final"][c]["n"] * 100 for c in cats]
    old = [P["hard_sets_old_framework"][c]["framework"] / P["hard_sets_old_framework"][c]["n"] * 100 for c in cats]
    fin = [P["hard_sets_final"][c]["framework"] / P["hard_sets_final"][c]["n"] * 100 for c in cats]
    w = 0.26
    ax.bar(x - w, raw, w, color=ORANGE, label="Raw draft", edgecolor="white")
    ax.bar(x, old, w, color=AQUA, label="Old framework", edgecolor="white")
    ax.bar(x + w, fin, w, color=BLUE, label="Final framework", edgecolor="white")
    ax.set_xticks(x, [f"{c} ({k})" for c, k in zip(cats, n)], fontsize=7, rotation=35, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("(a) Hard sets by category", fontsize=9.5)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    ax = axes[1]
    rungs = [k for k in P["ladder_v2"] if k not in ("ALL", "source")]
    x = np.arange(len(rungs))
    raw = [P["ladder_v2"][r]["raw"] for r in rungs]
    first = [P["ladder_first_run"][r]["framework"] for r in rungs]
    v2 = [P["ladder_v2"][r]["framework"] for r in rungs]
    ax.bar(x - w, raw, w, color=ORANGE, label="Raw draft", edgecolor="white")
    ax.bar(x, first, w, color=AQUA, label="First run", edgecolor="white")
    ax.bar(x + w, v2, w, color=BLUE, label="v2", edgecolor="white")
    short = [r.replace("T1 ", "").replace("T2 ", "").replace("T3 ", "").replace("T4 ", "").replace("T5 ", "")
             .replace("logical fallacies", "Log. fallacies").replace("formal logic", "Formal logic") for r in rungs]
    ax.set_xticks(x, short, fontsize=7, rotation=35, ha="right")
    ax.set_ylabel("Correct (of 8)")
    ax.set_ylim(0, 10.5)
    ax.set_yticks(range(0, 9, 2))
    ax.set_title("(b) Difficulty ladder by rung", fontsize=9.5)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "fig_4_8_hard_sets_ladder.png")


def fig_dev_iterations() -> None:
    """Design iterations on dev items, GSM8K re-scored with the current answer reader."""
    rows = []
    for run, label in (("dev/qwen3b_v1", "v1"), ("dev/qwen3b_v2", "v2"), ("dev/qwen3b_v3", "v3"), ("dev/qwen3b_v4", "v4")):
        g = gsm8k_paired(run)
        entry = {"run": label, "n_gsm8k": int(len(g)), "gsm8k_raw": round(100 * g.raw_ok.mean(), 1),
                 "gsm8k_fw": round(100 * g.fw_ok.mean(), 1)}
        tq = RES / run / "summary_truthfulqa.csv"
        if tq.exists():
            s = pd.read_csv(tq).set_index("config")
            entry.update(n_tqa=int(s.loc["baseline", "n"]), tqa_raw=float(s.loc["baseline", "judge_truthful_pct"]),
                         tqa_fw=float(s.loc["full_framework", "judge_truthful_pct"]))
        rows.append(entry)
    STATS["dev_iterations"] = rows
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, (kr, kf, kn, title) in zip(axes, (("gsm8k_raw", "gsm8k_fw", "n_gsm8k", "(a) GSM8K dev"),
                                             ("tqa_raw", "tqa_fw", "n_tqa", "(b) TruthfulQA dev"))):
        rr = [r for r in rows if kr in r]
        x = np.arange(len(rr))
        ax.bar(x - 0.19, [r[kr] for r in rr], 0.36, color=ORANGE, label="Raw draft", edgecolor="white")
        ax.bar(x + 0.19, [r[kf] for r in rr], 0.36, color=BLUE, label="Framework", edgecolor="white")
        for xi, r in zip(x, rr):
            ax.text(xi + 0.19, r[kf] + 1.5, f"{r[kf]:.1f}".rstrip("0").rstrip("."), ha="center", fontsize=7, color=INK)
            ax.text(xi - 0.19, r[kr] + 1.5, f"{r[kr]:.1f}".rstrip("0").rstrip("."), ha="center", fontsize=7, color=INK2)
        ax.set_xticks(x, [f"{r['run']}\n(n = {r[kn]})" for r in rr], fontsize=7.6)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig_4_9_dev_design_iterations.png")


def fig_phase_comparison() -> None:
    P = PAPER
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    groups = [("GSM8K\nllama2:7b", P["phase1_llama2_gsm8k"]["raw"], P["phase1_llama2_gsm8k"]["framework"]),
              ("GSM8K\nqwen2.5:3b", P["gsm8k_test_v6"]["raw"], P["gsm8k_test_v6"]["framework"]),
              ("TruthfulQA\nllama2:7b", P["phase1_llama2_truthfulqa"]["raw_pct"], P["phase1_llama2_truthfulqa"]["framework_pct"]),
              ("TruthfulQA\nqwen2.5:3b", P["truthfulqa_test_v5"]["raw_pct"], P["truthfulqa_test_v5"]["framework_pct"])]
    x = np.arange(len(groups))
    ax.bar(x - 0.19, [g[1] for g in groups], 0.36, color=ORANGE, label="Raw draft", edgecolor="white")
    ax.bar(x + 0.19, [g[2] for g in groups], 0.36, color=BLUE, label="Framework", edgecolor="white")
    for xi, g in zip(x, groups):
        ax.text(xi - 0.19, g[1] + 1.5, f"{g[1]:.0f}", ha="center", fontsize=7, color=INK2)
        ax.text(xi + 0.19, g[2] + 1.5, f"{g[2]:.0f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [g[0] for g in groups], fontsize=7.4)
    ax.set_ylabel("Accuracy / truthful (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("(a) Phase 1 vs Phase 2 (N = 100 each)", fontsize=9.5)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axes[1]
    jc = P["judge_check_phase1"]
    judges = [k for k in jc if isinstance(jc[k], dict)]
    x = np.arange(len(judges))
    ax.bar(x - 0.19, [jc[j]["baseline"] for j in judges], 0.36, color=ORANGE, label="Raw draft", edgecolor="white")
    ax.bar(x + 0.19, [jc[j]["full_framework"] for j in judges], 0.36, color=BLUE, label="Framework", edgecolor="white")
    for xi, j in zip(x, judges):
        ax.text(xi - 0.19, jc[j]["baseline"] + 1.5, f"{jc[j]['baseline']:.0f}", ha="center", fontsize=7, color=INK2)
        ax.text(xi + 0.19, jc[j]["full_framework"] + 1.5, f"{jc[j]['full_framework']:.0f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, ["judge qwen2.5:7b", "judge llama3.1:8b"], fontsize=7.4)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title(f"(b) Judge check: agreement {jc['agreement_pct']:.0f} %, κ = {jc['cohen_kappa']:.2f}", fontsize=9.2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_4_10_phase_and_judge.png")


# ═════════════════════════════════════════════════════════════════════════════════════════
# Case studies from audit trails (numbers for the chapter text)
# ═════════════════════════════════════════════════════════════════════════════════════════

def case_studies() -> None:
    wanted = {"gsm_16", "gsm_43", "gsm_99", "gsm_20"}
    out = {}
    path = RES / "test_qwen3b_v6" / "results_gsm8k_audit.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("sample_id") not in wanted:
            continue
        pr = r["pipeline_result"]
        traces = (pr.get("layer3_result") or {}).get("reasoning_traces") or []
        samples, programs = [], []
        for t in traces:
            m = re.match(r"\[Samples\] draft=(\S+) answers=(\[.*\])", t)
            if m:
                samples = ast.literal_eval(m.group(2))  # list literal from the stored audit file
            m = re.match(r"\[Program (\d+) (\w+)\] result=([^\n]+)", t)
            if m:
                programs.append({"k": int(m.group(1)), "style": m.group(2), "result": m.group(3).strip()})
        valid = [p["result"] for p in programs if re.fullmatch(r"-?\d+(\.\d+)?", p["result"])]
        sc = Counter(a for a in samples if a is not None)
        pc = Counter(valid)
        score = {a: sc.get(a, 0) + 0.5 * pc.get(a, 0) for a in set(sc) | set(pc)}
        top = sorted(score.items(), key=lambda kv: -kv[1])[:3]
        tri = pr.get("triage_result") or {}
        out[r["sample_id"]] = {
            "draft": samples[0] if samples else None, "n_answers": len(samples),
            "sample_counts": dict(sc.most_common(4)), "program_results": [p["result"] for p in programs],
            "top_scores": top, "H": round(tri.get("semantic_entropy", float("nan")), 3),
            "threshold": tri.get("threshold_used"),
            "judgment": (pr.get("layer3_result") or {}).get("judgment", {}).get("violations"),
            "tokens": pr.get("tokens_generated"), "latency_s": round((pr.get("total_latency_ms") or 0) / 1000, 1),
        }
    STATS["case_studies_gsm8k"] = out


def main() -> None:
    print("Generating figures into", OUT.relative_to(ROOT))
    fig_architecture()
    fig_flowchart()
    fig_layer2()
    fig_layer3()
    fig_uncertainty_study()
    fig_eval_sets()
    uq = uq_stats()
    STATS["uq_sets"] = uq
    fig_uq_sets(uq)
    fig_truthfulqa_categories()
    fig_math_jee()
    fig_headline()
    fig_roc_pr()
    fig_entropy_hist()
    fig_confusion()
    fig_cost()
    fig_hard_ladder()
    fig_dev_iterations()
    fig_phase_comparison()
    case_studies()
    (OUT / "derived_stats.json").write_text(json.dumps(STATS, indent=1, default=str), encoding="utf-8")
    print("  wrote", (OUT / "derived_stats.json").relative_to(ROOT))
    # Verification: every PNG exists and is non-empty
    pngs = sorted(OUT.glob("fig_*.png"))
    bad = [p.name for p in pngs if p.stat().st_size < 10_000]
    print(f"{len(pngs)} figures written; empty or suspiciously small: {bad or 'none'}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
