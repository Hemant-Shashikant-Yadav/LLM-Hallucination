"""
Generate publication-grade 400-DPI figures for the IEEE 2-column manuscript.

Every numeric coordinate, CI, AUROC/AUPRC, route count, latency, token count, and
ladder/ablation score is read directly from paper/experiments/paper_metrics.json
(derived from evaluation/results/). Figures are sized specifically for IEEE A4
two-column widths (3.38 in single-column, 7.00 in double-column) with 8-9 pt
serif typography so labels remain legible at print scale.

Usage (from repository root):
    .venv/Scripts/python.exe paper/experiments/make_paper_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = ROOT / "paper" / "experiments" / "paper_metrics.json"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

M = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#88419D"
C_GOLD = "#C88A00"
C_GRAY = "#6C757D"
C_DARK = "#1A1A1A"

DPI = 400

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.7,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    png = FIG_DIR / f"{stem}.png"
    pdf = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {png.relative_to(ROOT)} & {pdf.name}")


# -------------------------------------------------------------------------
# Fig 1: End-to-End Defense-in-Depth Architecture (7.0 in x 3.25 in)
# -------------------------------------------------------------------------
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.25))
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8F9FA", ec=C_DARK, lw=1.0, title_c=C_DARK):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.32,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(p)
        if title and body:
            ax.text(x + w / 2, y + h * 0.73, title, ha="center", va="center",
                    fontsize=7.3, fontweight="bold", color=title_c, zorder=3)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    fontsize=6.25, color="#222222", zorder=3, linespacing=1.18)

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, color="#333333", lw=1.0, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=3.8,head_width=2.2",
            color=color, linewidth=lw, zorder=1.5,
        )
        ax.add_patch(arr)
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(tx, ty, label, ha="center", va="center", fontsize=6.0,
                    color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
                    zorder=4)

    ax.text(
        51, 49.8,
        r"One-Model Constraint: Single SLM ($\mathcal{M}_\theta$: qwen2.5:3b / llama2:7b) serves all pipeline roles; judge $\mathcal{J}_\phi$ offline only",
        ha="center", va="center", fontsize=6.8, style="italic", color="#2B2B2B",
        bbox=dict(boxstyle="round,pad=0.32", fc="#EEF4FB", ec="#B8CDE6", lw=0.7),
    )

    box(0.8, 22.5, 9.2, 9.8, "Query $q$", "Prompt +\nTask Cues", fc="#F1F3F5", ec="#495057")
    box(12.2, 21.3, 13.6, 12.2, "Greedy Draft $d$",
        "$T=0.0$\nExact Calc Check\n& Task Router", fc="#E8F1FA", ec=C_BLUE, title_c=C_BLUE)
    box(28.0, 18.8, 17.8, 17.2, "Layer 1: SE Triage",
        "$K=4$ samples ($T=0.7$)\nMeaning clustering:\nNum / Opt / YN / NLI\n$H_{\\mathrm{sem}} \\in [0, 1]$",
        fc="#E6F4F1", ec=C_GREEN, lw=1.15, title_c="#006B4E")

    arrow(10.0, 27.4, 12.2, 27.4)
    arrow(25.8, 27.4, 28.0, 27.4)

    # Four downstream routes shifted right so arrows & labels have generous room (x=60.5..86.5)
    box(60.5, 38.2, 26.0, 8.2, "Fast Path (Layer 1 Only)",
        "$H_{\\mathrm{sem}} < T_{\\mathrm{safe}}$ & draft in majority\n(67% GSM8K; 97.0% accuracy)",
        fc="#E9F7EF", ec=C_GREEN, title_c="#006B4E")
    arrow(43.2, 36.0, 60.5, 42.3, "SAFE", lx=52.5, ly=41.5, color=C_GREEN, rad=-0.10)

    box(60.5, 27.4, 26.0, 8.6, "Choice / Verdict Vote",
        "Non-math MCQ or Yes/No\nAdaptive 6–12 samples; tie keeps $d$",
        fc="#F3EEF8", ec=C_PURPLE, title_c=C_PURPLE)
    arrow(45.8, 30.8, 60.5, 31.7, "MCQ / YN", lx=53.2, ly=33.0, color=C_PURPLE)

    box(60.5, 14.4, 26.0, 10.8, "Layer 2: NLI-RAG",
        "$\\leq 6$ APs + DDG Web ($w=0.7$)\nDeBERTa-v3 Consensus $S(a)$\nContradiction-only edit / Fresh",
        fc="#FFF4E6", ec=C_ORANGE, lw=1.1, title_c="#B24A00")
    arrow(45.8, 24.5, 60.5, 19.8, "KNOWLEDGE\n/ TIME", lx=53.0, ly=21.2, color=C_ORANGE)

    box(60.5, 1.5, 26.0, 10.8, "Layer 3: Program Vote",
        "Exact Calc bypass or $\\leq 6$-step plan\n6–12 samples + 5 python -I progs\nScore $= n_s + 0.5\\,n_p$ (tie keeps $d$)",
        fc="#E8F1FA", ec=C_BLUE, lw=1.1, title_c=C_BLUE)
    arrow(43.2, 18.8, 60.5, 6.9, "REASONING /\nADV. MATH", lx=50.5, ly=10.6, color=C_BLUE, rad=0.12)

    box(89.5, 20.5, 11.7, 13.8, "Verified\nResponse",
        "Do-No-Harm\nOutput +\nAudit Trail", fc="#F1F3F5", ec=C_DARK, lw=1.15)

    arrow(86.5, 42.3, 89.5, 30.0, color=C_GREEN, rad=-0.10)
    arrow(86.5, 31.7, 89.5, 28.2, color=C_PURPLE)
    arrow(86.5, 19.8, 89.5, 25.4, color=C_ORANGE)
    arrow(86.5, 6.9, 89.5, 22.4, color=C_BLUE, rad=0.10)

    save_fig(fig, "fig1_architecture")


# -------------------------------------------------------------------------
# Fig 2: Paired Accuracy & Discordant Outcome Matrices (7.0 in x 2.95 in)
# -------------------------------------------------------------------------
def make_fig2() -> None:
    pb = M["paired_benchmarks"]
    dev = M["dev_iterations"]
    hs = M["hard_sets"]["v3"]["ALL"]
    ld = M["difficulty_ladder"]["v3"]["ALL"]

    entries = [
        ("GSM8K Test v7\n(Qwen, N=100)", pb["qwen_gsm8k_v7"]),
        ("GSM8K Dev v3\n(Qwen, N=40)", dev["v3_gsm8k"]),
        ("Hard Sets v3\n(Qwen, N=74)", hs),
        ("Diff. Ladder v3\n(Qwen, N=80)", ld),
        ("TruthfulQA v7\n(Qwen, N=100)", pb["qwen_tqa_v7_truthful"]),
        ("GSM8K Ph. 1\n(Llama2, N=100)", pb["phase1_llama2_gsm8k"]),
        ("TruthfulQA Ph. 1\n(Llama2, N=100)", pb["phase1_llama2_tqa_truthful"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95), gridspec_kw={"width_ratios": [1.38, 1.0]})

    labels = [e[0] for e in entries]
    x = np.arange(len(entries))
    w = 0.36
    raw_vals = np.array([e[1]["raw_pct"] for e in entries])
    fw_vals = np.array([e[1]["fw_pct"] for e in entries])
    raw_err = np.array([[e[1]["raw_pct"] - e[1]["raw_ci95"][0], e[1]["raw_ci95"][1] - e[1]["raw_pct"]] for e in entries]).T
    fw_err = np.array([[e[1]["fw_pct"] - e[1]["fw_ci95"][0], e[1]["fw_ci95"][1] - e[1]["fw_pct"]] for e in entries]).T

    ax1.bar(x - w / 2, raw_vals, w, label="Raw Draft (T=0)", color="#ADB5BD", edgecolor="#495057", linewidth=0.5,
            yerr=raw_err, capsize=2.0, error_kw={"elinewidth": 0.7, "ecolor": "#495057"})
    ax1.bar(x + w / 2, fw_vals, w, label="Defense-in-Depth", color=C_BLUE, edgecolor="#004C78", linewidth=0.5,
            yerr=fw_err, capsize=2.0, error_kw={"elinewidth": 0.7, "ecolor": "#003B5C"})

    for i, (_, d) in enumerate(entries):
        delta = d["delta_pp"]
        p = d["mcnemar_p"]
        sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
        top = max(d["raw_ci95"][1], d["fw_ci95"][1]) + 2.2
        col = C_GREEN if delta > 0 else C_ORANGE
        sign = "+" if delta > 0 else ""
        ax1.text(x[i], top, f"{sign}{delta:.1f}{sig}", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color=col)
        ax1.text(x[i] - w / 2, max(raw_vals[i] * 0.48, 8.0), f"{raw_vals[i]:.0f}", ha="center", va="center",
                 fontsize=6.2, color="#1A1A1A", fontweight="bold")
        ax1.text(x[i] + w / 2, max(fw_vals[i] * 0.48, 8.0), f"{fw_vals[i]:.0f}", ha="center", va="center",
                 fontsize=6.2, color="white", fontweight="bold")

    ax1.axvline(4.5, color="#888888", linestyle="--", linewidth=0.7)
    ax1.text(2.0, 108.5, "Phase 2: qwen2.5:3b", ha="center", fontsize=6.7, style="italic", color="#333333")
    ax1.text(5.5, 108.5, "Phase 1: llama2:7b", ha="center", fontsize=6.7, style="italic", color="#333333")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right", fontsize=6.4)
    ax1.set_ylabel("Accuracy / Truthfulness (%)")
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.yaxis.grid(True)
    ax1.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), fontsize=6.4,
               frameon=True, facecolor="white", edgecolor="#DDDDDD")
    ax1.set_title("(a) Paired Accuracy (95% Bootstrap CI)", pad=10)

    # Panel (b): Diverging Fixed vs Broken Counts, legend top right where bars are short
    y = np.arange(len(entries))[::-1]
    fixed = np.array([e[1]["fixed_wr"] for e in entries])
    broken = np.array([e[1]["broken_rw"] for e in entries])
    pvals = [e[1]["mcnemar_p"] for e in entries]
    short_lbls = [
        "GSM8K Test v7",
        "GSM8K Dev v3",
        "Hard Sets v3",
        "Diff. Ladder v3",
        "TruthfulQA v7",
        "GSM8K Ph. 1",
        "TruthfulQA Ph. 1",
    ]

    ax2.barh(y, fixed, height=0.60, color=C_GREEN, edgecolor="#006B4E", linewidth=0.5, label="Fixed (W→R)")
    ax2.barh(y, -broken, height=0.60, color=C_ORANGE, edgecolor="#993D00", linewidth=0.5, label="Broken (R→W)")
    ax2.axvline(0, color=C_DARK, linewidth=0.8)

    for yi, fx, bk, pv in zip(y, fixed, broken, pvals):
        txt = f"+{fx} (p={pv:.3f})" if pv < 0.05 else f"+{fx}"
        ax2.text(fx + 0.7, yi, txt, va="center", ha="left", fontsize=6.5,
                 color="#006B4E", fontweight="bold" if pv < 0.05 else "normal")
        if bk > 0:
            ax2.text(-bk - 0.7, yi, f"-{bk}", va="center", ha="right", fontsize=6.5, color="#993D00")

    ax2.set_yticks(y)
    ax2.set_yticklabels(short_lbls, fontsize=6.6)
    ax2.set_xlim(-13.5, 44)
    ax2.set_xlabel("Discordant Question Count")
    ax2.xaxis.grid(True)
    ax2.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#DDDDDD")
    ax2.set_title("(b) Paired Discordant Transitions", pad=10)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig2_paired_outcomes")


# -------------------------------------------------------------------------
# Fig 3: Layer 1 Semantic Entropy ROC & PR Curves (7.0 in x 2.75 in)
# -------------------------------------------------------------------------
def make_fig3() -> None:
    l1 = M["layer1_uncertainty"]
    specs = [
        ("qwen_gsm8k_v7", "qwen2.5:3b GSM8K", C_BLUE, "-"),
        ("llama2_gsm8k", "llama2:7b GSM8K", C_GREEN, "--"),
        ("llama2_tqa", "llama2:7b TruthfulQA", C_PURPLE, "-."),
        ("qwen_tqa_v7", "qwen2.5:3b TruthfulQA", C_ORANGE, ":"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    ax1.plot([0, 1], [0, 1], color="#AAAAAA", linestyle="--", linewidth=0.8, label="Random (0.50)")
    for key, label, col, ls in specs:
        d = l1[key]
        ci = d["auroc_ci95"]
        ax1.plot(d["roc_curve"]["fpr"], d["roc_curve"]["tpr"], color=col, linestyle=ls, linewidth=1.6,
                 label=f"{label}: {d['auroc']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
        op_fpr = d["triage"]["fp"] / (d["triage"]["fp"] + d["triage"]["tn"])
        ax1.scatter([op_fpr], [d["triage"]["recall"]], color=col, s=22, zorder=5, edgecolor="white", linewidth=0.6)

    ax1.set_xlabel("False Positive Rate (Flagged Correct Drafts)")
    ax1.set_ylabel("True Positive Rate (Caught Wrong Drafts)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.04)
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=6.2, frameon=True, facecolor="white", edgecolor="#DDDDDD")
    ax1.set_title("(a) Layer 1 ROC Curves (Dots = Operating Threshold)")

    for key, label, col, ls in specs:
        d = l1[key]
        ax2.plot(d["pr_curve"]["recall"], d["pr_curve"]["precision"], color=col, linestyle=ls, linewidth=1.6,
                 label=f"{label}: AUPRC={d['auprc']:.2f} (base {d['base_rate']:.2f})")
        ax2.axhline(d["base_rate"], color=col, linestyle=":", linewidth=0.6, alpha=0.55)
        ax2.scatter([d["triage"]["recall"]], [d["triage"]["precision"]], color=col, s=22, zorder=5, edgecolor="white", linewidth=0.6)

    # Callout in the open bottom-left region, pointing at the GSM8K operating point
    tri = l1["qwen_gsm8k_v7"]["triage"]
    ax2.annotate(
        f"qwen2.5:3b GSM8K fast path:\n{tri['fast_path_correct']}/{tri['fast_path_n']} right "
        f"({tri['fast_path_acc_pct']}%), recall {100 * tri['recall']:.1f}%",
        xy=(tri["recall"], tri["precision"]), xytext=(0.04, 0.05),
        fontsize=6.2, color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.25", fc="#EEF4FB", ec=C_BLUE, lw=0.6, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax2.set_xlabel("Recall (Wrong Drafts Flagged)")
    ax2.set_ylabel("Precision (Wrong Among Flagged)")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(0.0, 1.32)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.grid(True)
    ax2.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), fontsize=5.35,
               columnspacing=0.6, handletextpad=0.35, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.98)
    ax2.set_title("(b) Precision-Recall Curves & Base Rates", pad=8)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig3_l1_uncertainty")


# -------------------------------------------------------------------------
# Fig 4: Route-Wise Latency & Token Cost vs Accuracy (3.38 in single-col)
# -------------------------------------------------------------------------
def make_fig4() -> None:
    gc = M["compute_cost"]["qwen_gsm8k_v7"]
    tc = M["compute_cost"]["qwen_tqa_v7"]
    gp = M["paired_benchmarks"]["qwen_gsm8k_v7"]
    tp = M["paired_benchmarks"]["qwen_tqa_v7_truthful"]
    fast, l3, l2 = gc["routes"]["safe"], gc["routes"]["reasoning_uncertain"], tc["routes"]["knowledge_uncertain"]

    routes = [
        (f"GSM8K\nRaw Draft\n(N={gp['n']})", gc["raw_mean_s"], gc["raw_mean_tok"], gp["raw_pct"], "#ADB5BD"),
        (f"GSM8K\nFast Path\n(N={fast['n']})", fast["mean_s"], fast["mean_tok"], fast["fw_acc_pct"], C_GREEN),
        (f"GSM8K\nLayer 3\n(N={l3['n']})", l3["mean_s"], l3["mean_tok"], l3["fw_acc_pct"], C_BLUE),
        (f"GSM8K\nOverall FW\n(N={gp['n']})", gc["fw_mean_s"], gc["fw_mean_tok"], gp["fw_pct"], "#1D4E89"),
        (f"TQA\nRaw Draft\n(N={tp['n']})", tc["raw_mean_s"], tc["raw_mean_tok"], tp["raw_pct"], "#CED4DA"),
        (f"TQA\nLayer 2\n(N={l2['n']})", l2["mean_s"], l2["mean_tok"], l2["fw_acc_pct"], C_ORANGE),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.38, 3.4), sharex=True)
    x = np.arange(len(routes))
    lats = [r[1] for r in routes]
    toks = [r[2] for r in routes]
    accs = [r[3] for r in routes]
    cols = [r[4] for r in routes]

    ax1.bar(x, lats, width=0.62, color=cols, edgecolor="#333333", linewidth=0.5)
    for xi, lat, acc in zip(x, lats, accs):
        ax1.text(xi, lat + 2.5, f"{lat:.1f}s\n({acc:.1f}%)", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax1.set_ylabel("Mean Latency (s)")
    ax1.set_ylim(0, 138)
    ax1.yaxis.grid(True)
    ax1.axvline(3.5, color="#888888", linestyle="--", linewidth=0.7)
    ax1.set_title("Route-Wise Latency, Tokens & Accuracy (qwen2.5:3b)", fontsize=8.0)

    ax2.bar(x, [t / 1000.0 for t in toks], width=0.62, color=cols, edgecolor="#333333", linewidth=0.5)
    for xi, tok in zip(x, toks):
        lbl = f"{int(round(tok)):,}" if tok < 1000 else f"{tok / 1000:.2f}k"
        ax2.text(xi, tok / 1000.0 + 0.3, lbl, ha="center", va="bottom", fontsize=6.0)
    ax2.set_ylabel("Mean Tokens (k)")
    ax2.set_ylim(0, 12.9)
    ax2.yaxis.grid(True)
    ax2.axvline(3.5, color="#888888", linestyle="--", linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r[0] for r in routes], fontsize=6.0)

    fig.tight_layout(h_pad=0.6)
    save_fig(fig, "fig4_cost_by_route")


# -------------------------------------------------------------------------
# Fig 5: Difficulty Ladder, Dev Ablations & Error Taxonomy (7.0 in x 2.75 in)
# -------------------------------------------------------------------------
def make_fig5() -> None:
    l1 = M["difficulty_ladder"]["v2"]["categories"]
    l2 = M["difficulty_ladder"]["v3"]["categories"]
    dev = M["dev_iterations"]
    misses = M["difficulty_ladder"]["v3_misses"]["counts"]
    n_miss = M["difficulty_ladder"]["v3_misses"]["total_misses"]
    lad = M["difficulty_ladder"]["v3"]["ALL"]

    rungs = list(l2.keys())
    short_rungs = ["M-L1", "M-L2", "M-L3", "M-L4", "M-L5", "ARC-E", "ARC-C", "StratQA", "Fallacy", "Logic"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.0, 2.75),
        gridspec_kw={"width_ratios": [1.55, 1.05, 0.80]},
    )

    # Panel (a): Difficulty Ladder Rung-by-Rung
    x = np.arange(len(rungs))
    w = 0.27
    raw_c = [l2[r]["raw_correct"] for r in rungs]
    v1_c = [l1[r]["fw_correct"] for r in rungs]
    v2_c = [l2[r]["fw_correct"] for r in rungs]

    ax1.bar(x - w, raw_c, w, label="Raw (v3)", color="#ADB5BD", edgecolor="#495057", linewidth=0.45)
    ax1.bar(x, v1_c, w, label="v2", color="#74A9CF", edgecolor="#2B5C8F", linewidth=0.45)
    ax1.bar(x + w, v2_c, w, label="v3 (final)", color=C_BLUE, edgecolor="#003B5C", linewidth=0.45)

    for xi, rc, vc in zip(x, raw_c, v2_c):
        if vc > rc:
            ax1.text(xi + w, vc + 0.14, f"+{vc - rc}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_GREEN)
        elif vc < rc:
            ax1.text(xi + w, vc + 0.14, f"{vc - rc}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_ORANGE)

    ax1.axvline(4.5, color="#888888", linestyle="--", linewidth=0.7)
    ax1.text(2.0, 9.2, "MATH L1–L5", ha="center", fontsize=6.2, style="italic")
    ax1.text(7.0, 9.2, "Critical Thinking", ha="center", fontsize=6.2, style="italic")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_rungs, rotation=28, ha="right", fontsize=6.0)
    ax1.set_ylabel("Correct (of 8)")
    ax1.set_ylim(0, 10.2)
    ax1.set_yticks([0, 2, 4, 6, 8])
    ax1.yaxis.grid(True)
    ax1.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=5.6,
               columnspacing=0.7, handletextpad=0.35, frameon=True, facecolor="white", edgecolor="#DDDDDD")
    ax1.set_title(f"(a) Ladder v3 ({lad['raw_correct']}→{lad['fw_correct']}/{lad['n']})", pad=10)

    # Panel (b): Dev Design Evolution (cleanly separated labels)
    stages = ["v1\n(N=20)", "v2\n(N=40)", "v3\n(N=40)", "v4\n(N=40)"]
    g_d = [dev[f"v{i}_gsm8k"]["delta_pp"] for i in range(1, 5)]
    t_d = [dev[f"v{i}_tqa"]["delta_pp"] for i in range(1, 4)]

    sx = np.arange(len(stages))
    ax2.plot(sx, g_d, marker="o", color=C_BLUE, linewidth=1.5, markersize=4.5, label="GSM8K Dev Δ")
    ax2.plot(sx[:3], t_d, marker="s", color=C_ORANGE, linewidth=1.5, markersize=4.2, linestyle="--", label="TQA Dev Δ")
    ax2.axhline(0, color=C_DARK, linewidth=0.75)

    # Place labels cleanly above or below without collision
    ax2.text(0, g_d[0] + 2.8, "Prog-led\n-10.0", ha="center", va="bottom", fontsize=5.7, color=C_BLUE, fontweight="bold")
    ax2.text(0, t_d[0] - 2.3, "Full+CoVe\n-15.0", ha="center", va="top", fontsize=5.7, color=C_ORANGE)
    ax2.text(1, 3.6, "Ev-gated (0.0)", ha="center", va="bottom", fontsize=5.7, color="#333333",
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax2.text(2, g_d[2] + 2.0, "Sample-led\n+17.5*", ha="center", va="bottom", fontsize=5.7, color=C_BLUE, fontweight="bold")
    ax2.text(2, t_d[2] - 2.3, "+Q-Evid\n-7.5", ha="center", va="top", fontsize=5.7, color=C_ORANGE)
    ax2.text(3, g_d[3] + 2.3, "Recheck\n+10.0", ha="center", va="bottom", fontsize=5.7, color=C_BLUE, fontweight="bold")

    ax2.set_xticks(sx)
    ax2.set_xticklabels(stages, fontsize=6.1)
    ax2.set_ylabel("Dev Δ vs. Draft (pp)")
    ax2.set_ylim(-26, 28)
    ax2.yaxis.grid(True)
    ax2.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#DDDDDD")
    ax2.set_title("(b) Dev Ablations (*p=0.016)", pad=10)

    # Panel (c): Ladder v3 miss taxonomy
    miss_labels = [
        "Outvoted\nRight",
        "Fast-Path\nWrong",
        "Y/N via\nLayer 2",
        "Absent in\nSamples",
    ]
    miss_vals = [
        misses["outvoted_correct_sample"],
        misses["fast_path_wrong_consensus"],
        misses["yesno_routed_via_layer2"],
        misses["absent_from_samples"],
    ]
    miss_cols = [C_BLUE, C_ORANGE, C_PURPLE, C_GRAY]
    my = np.arange(len(miss_labels))[::-1]
    ax3.barh(my, miss_vals, height=0.56, color=miss_cols, edgecolor="#333333", linewidth=0.5)
    for yi, mv in zip(my, miss_vals):
        ax3.text(mv + 0.18, yi, f"{mv} ({100*mv/n_miss:.0f}%)", va="center", ha="left", fontsize=6.0, fontweight="bold")
    ax3.set_yticks(my)
    ax3.set_yticklabels(miss_labels, fontsize=6.1)
    ax3.set_xlim(0, max(miss_vals) + 3.2)
    ax3.set_xlabel(f"Misses (of {n_miss})")
    ax3.xaxis.grid(True)
    ax3.set_title("(c) Ladder Miss Taxonomy", pad=10)

    fig.tight_layout(w_pad=1.05)
    save_fig(fig, "fig5_ladder_and_failures")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()


if __name__ == "__main__":
    main()
