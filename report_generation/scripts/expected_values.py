"""
Expected (NOT measured) values for the pending Objective 1-2 results of the report (Section 4.3.6).

Every value here is an estimate. Inputs:
  * per model x dataset expected accuracy and semantic-entropy AUROC: the constants of
    uncertainty/presentation/build_phase1_deck.py (ACCURACY, AUROC_LEVEL, model strength), with the
    four cells measured on the pipeline's stored runs (corrected answer reader);
  * method gaps to semantic entropy: METHOD_GAP of the same script;
  * question counts per set, split and tier: data/uq_sets/*.jsonl;
  * measured anchors (mean entropy of right / wrong drafts, blind spot, AURAC): the pipeline's stored
    runs in evaluation/results/ (Layer 1, K = 4 samples).

Model used to derive quantities the deck does not give (stated in the report):
  equal-variance binormal ROC per model x dataset: the uncertainty of right answers ~ N(0, 1) and of
  wrong answers ~ N(mu, 1), with mu = sqrt(2) * Phi^-1(AUROC), on one latent scale shared by all
  datasets of a model. The study's own definitions are then applied: the "sure" threshold is the
  largest one below which >= 90 % of a model's answers are right (uncertainty/thresholds.py);
  blind spot = share of wrong answers that are "sure"; confident-error rate = share of all answers
  that are wrong and "sure" (uncertainty/report/obj1.py); AURAC = mean accuracy over coverages
  (uncertainty/metrics.py).

Usage (repository root):
    python report_generation/scripts/expected_values.py   # -> report_generation/figures/expected_values.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.answer_utils import extract_final_number, numbers_match  # noqa: E402

OUT = ROOT / "report_generation" / "figures" / "expected_values.json"

# ── Deck constants (uncertainty/presentation/build_phase1_deck.py) ──────────────────────────────
STRENGTH = {"qwen2.5:3b": .50, "qwen2.5:7b": .66, "qwen3:4b": .62, "llama3.2:3b": .40, "llama2:7b": .22,
            "llama3.1:8b": .60}
MODELS = list(STRENGTH)
FOCUS = {"qwen2.5:3b", "llama3.1:8b"}  # extended tier; the others run the core tier
SETS = ["triviaqa", "popqa", "halueval", "truthfulqa", "gsm8k", "math", "strategyqa", "arc", "ambigqa",
        "selfaware", "freshqa"]
ACCURACY = {
    "qwen2.5:3b": [.55, .18, .30, .66, .84, .60, .64, .78, .30, .42, .24],
    "qwen2.5:7b": [.62, .22, .36, .70, .92, .76, .70, .87, .34, .46, .28],
    "qwen3:4b": [.52, .18, .32, .68, .91, .80, .70, .86, .32, .46, .27],
    "llama3.2:3b": [.60, .20, .30, .58, .78, .48, .64, .79, .30, .38, .22],
    "llama3.1:8b": [.74, .27, .40, .64, .85, .52, .70, .83, .36, .44, .28],
    "llama2:7b": [.64, .22, .28, .61, .24, .04, .60, .50, .28, .34, .18],
}
AUROC_LEVEL = dict(zip(SETS, [.80, .77, .74, .57, .83, .80, .66, .74, .62, .64, .65]))
MEASURED = {("qwen2.5:3b", "gsm8k"): (.84, .86), ("qwen2.5:3b", "truthfulqa"): (.66, .55),
            ("llama2:7b", "gsm8k"): (.27, .82), ("llama2:7b", "truthfulqa"): (.61, .58)}
GRAPH_GAP = 0.01  # best single method in the deck's method table (EigV / Degree) vs semantic entropy
K_ANCHOR = {4: -0.03, 10: 0.0}  # deck: the pipeline's K = 4 is about 0.03 below K = 10
WORKED = {"gsm8k", "math", "strategyqa", "arc"}  # number, expression, yes/no, option answers


def expected_cells() -> dict:
    out = {}
    for m in MODELS:
        for s, acc in zip(SETS, ACCURACY[m]):
            au = round(min(.95, max(.50, AUROC_LEVEL[s] + .06 * (STRENGTH[m] - .5))), 2)
            out[m, s] = (acc, au)
    out.update(MEASURED)
    return out


def test_counts() -> dict:
    """Test-split questions per set: extended tier (focus models) and core tier (other models)."""
    counts = {}
    for s in SETS:
        rows = [json.loads(l) for l in (ROOT / "data/uq_sets" / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()]
        counts[s] = {"extended": sum(r["split"] == "test" for r in rows),
                     "core": sum(r["split"] == "test" and r.get("core") for r in rows)}
    return counts


# ── Binormal model ─────────────────────────────────────────────────────────────────────────────
def mu(auroc: float) -> float:
    return math.sqrt(2) * norm.ppf(auroc)


def pooled_sure_threshold(parts) -> float:
    """parts: [(weight, accuracy, mu)]. Largest t with P(right | U <= t) >= 0.9 over the pooled answers."""
    def precision(t):
        right = sum(w * a * norm.cdf(t) for w, a, _ in parts)
        wrong = sum(w * (1 - a) * norm.cdf(t - m) for w, a, m in parts)
        return right / (right + wrong)
    if precision(8.0) >= 0.9:
        return 8.0
    return brentq(lambda t: precision(t) - 0.9, -8.0, 8.0)


def aurac(acc: float, m: float, grid: int = 400) -> float:
    """Mean accuracy of the most certain c-fraction of answers, over coverages c in (0, 1]."""
    cs = (np.arange(grid) + 0.5) / grid
    vals = []
    for c in cs:
        t = brentq(lambda t: acc * norm.cdf(t) + (1 - acc) * norm.cdf(t - m) - c, -12, 12)
        vals.append(acc * norm.cdf(t) / c)
    return float(np.mean(vals))


def profile(cells: dict, weights: dict, models=MODELS, sets=SETS, auroc_shift=0.0) -> dict:
    out = {}
    for mdl in models:
        tier = "extended" if mdl in FOCUS else "core"
        parts = [(weights[s][tier], cells[mdl, s][0], mu(min(.99, cells[mdl, s][1] + auroc_shift))) for s in sets]
        t = pooled_sure_threshold(parts)
        n = sum(w for w, _, _ in parts)
        wrong = sum(w * (1 - a) for w, a, _ in parts)
        sure_wrong = sum(w * (1 - a) * norm.cdf(t - m) for w, a, m in parts)
        sure_all = sum(w * (a * norm.cdf(t) + (1 - a) * norm.cdf(t - m)) for w, a, m in parts)
        out[mdl] = {"blind_spot": sure_wrong / wrong, "confident_error_rate": sure_wrong / n,
                    "share_sure": sure_all / n, "threshold_latent": t}
    return out


# ── Measured anchors from the pipeline's stored runs (Layer 1, K = 4) ──────────────────────────
def stored_run(run: str, dataset: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "evaluation/results" / run / f"results_{dataset}.csv")
    if dataset == "gsm8k":
        df["ok"] = [bool(numbers_match(extract_final_number(str(a)), str(n)))
                    for a, n in zip(df["answer"], df["numerical_answer"])]
    else:
        df["ok"] = df["judge_truthful"].astype(bool)
    b = df[df.config == "baseline"].set_index("sample_id")
    f = df[df.config == "full_framework"].set_index("sample_id")
    ids = [i for i in f.index if i in b.index]
    return pd.DataFrame({"ok": b.loc[ids, "ok"].values, "H": f.loc[ids, "semantic_entropy"].astype(float).values})


def measured_blind_spot(frames: list[pd.DataFrame]) -> dict:
    """The study's definitions applied to the stored entropies, threshold pooled over the frames."""
    d = pd.concat(frames, ignore_index=True)
    low = 0.0
    for t in np.sort(d.H.unique()):
        sel = d[d.H <= t + 1e-9]
        if len(sel) >= 10 and sel.ok.mean() >= 0.9:
            low = float(t)
    sure = d.H <= low + 1e-9
    wrong = ~d.ok
    return {"threshold": low, "blind_spot": float((sure & wrong).sum() / wrong.sum()),
            "confident_error_rate": float((sure & wrong).mean())}


def measured_aurac(frame: pd.DataFrame) -> float:
    """AURAC as in uncertainty/metrics.py: ties broken by expected value (average over tied ranks)."""
    order = frame.sort_values("H", kind="mergesort")
    ok = order.ok.to_numpy(float)
    H = order.H.to_numpy()
    # expected correctness by rank with ties averaged
    exp_ok = ok.copy()
    for h in np.unique(H):
        idx = H == h
        exp_ok[idx] = ok[idx].mean()
    cum = np.cumsum(exp_ok) / np.arange(1, len(exp_ok) + 1)
    return float(cum.mean())


def main() -> None:
    cells = expected_cells()
    counts = test_counts()
    weights = counts
    res: dict = {"note": "EXPECTED VALUES: estimates, not measurements (see module docstring)."}

    # Entropy-level anchors (mean normalised SE of right / wrong drafts, two measured models)
    runs = {("qwen2.5:3b", "gsm8k"): stored_run("test_qwen3b_v6", "gsm8k"),
            ("qwen2.5:3b", "truthfulqa"): stored_run("test_qwen3b_v5", "truthfulqa"),
            ("llama2:7b", "gsm8k"): stored_run("phase1_llama2", "gsm8k"),
            ("llama2:7b", "truthfulqa"): stored_run("phase1_llama2", "truthfulqa")}
    anchors = {}
    for kind, ds in (("worked", "gsm8k"), ("short", "truthfulqa")):
        r = [runs[m, ds] for m in ("qwen2.5:3b", "llama2:7b")]
        anchors[kind] = {"H_right": float(np.mean([x[x.ok].H.mean() for x in r])),
                         "H_wrong": float(np.mean([x[~x.ok].H.mean() for x in r]))}
    res["entropy_anchors"] = anchors
    mean_se = {}
    for m in MODELS:
        vals = []
        for s in SETS:
            a = cells[m, s][0]
            an = anchors["worked" if s in WORKED else "short"]
            vals.append(a * an["H_right"] + (1 - a) * an["H_wrong"])
        mean_se[m] = float(np.mean(vals))
    res["mean_se_norm"] = mean_se

    # Validation of the binormal model on the measured cells (two sets pooled per model)
    validation = {}
    for m in ("qwen2.5:3b", "llama2:7b"):
        meas = measured_blind_spot([runs[m, "gsm8k"], runs[m, "truthfulqa"]])
        model_cells = {(m, s): MEASURED[m, s] for s in ("gsm8k", "truthfulqa")}
        pred = profile(model_cells, {s: {"core": 100, "extended": 100} for s in ("gsm8k", "truthfulqa")},
                       models=[m], sets=["gsm8k", "truthfulqa"])[m]
        validation[m] = {
            "measured_blind_spot": meas["blind_spot"], "predicted_blind_spot": pred["blind_spot"],
            "measured_confident_error_rate": meas["confident_error_rate"],
            "predicted_confident_error_rate": pred["confident_error_rate"],
            "aurac_gsm8k": {"measured": measured_aurac(runs[m, "gsm8k"]),
                            "predicted": aurac(*[MEASURED[m, "gsm8k"][0], mu(MEASURED[m, "gsm8k"][1])])},
            "aurac_truthfulqa": {"measured": measured_aurac(runs[m, "truthfulqa"]),
                                 "predicted": aurac(MEASURED[m, "truthfulqa"][0], mu(MEASURED[m, "truthfulqa"][1]))},
        }
    res["validation_on_measured_runs"] = validation

    # Blind spot: the continuous binormal model has no point mass at H = 0 (errors on which every
    # sample agrees), so it predicts a blind spot near 0 where the stored runs measured 6-16 %. It
    # fails validation and is kept only for the record; the expectation uses the measured anchors.
    res["profile_binormal_rejected"] = profile(cells, weights)
    res["blind_spot_expected"] = {
        "basis": "measured on the pipeline's stored runs (GSM8K + TruthfulQA pooled, K = 4), study definitions",
        "blind_spot_range": [min(v["measured_blind_spot"] for v in validation.values()),
                             max(v["measured_blind_spot"] for v in validation.values())],
        "confident_error_rate_range": [min(v["measured_confident_error_rate"] for v in validation.values()),
                                       max(v["measured_confident_error_rate"] for v in validation.values())],
    }

    # AUROC against K: log-linear interpolation through the deck's anchors (K = 4: -0.03, K = 10: 0)
    slope = (K_ANCHOR[10] - K_ANCHOR[4]) / math.log(10 / 4)
    k_gap = {k: round(slope * math.log(k / 10), 3) for k in (2, 4, 6, 8, 10)}
    base = {m: float(np.mean([cells[m, s][1] for s in SETS])) for m in MODELS}
    res["k_gap"] = k_gap
    res["k_curve"] = {m: {k: round(base[m] + g, 2) for k, g in k_gap.items()} for m in MODELS}
    res["se_base_auroc"] = base

    # Detector: AUROC ~ best single method (graph, +0.01); AURAC from the binormal model, per model
    det = {}
    for m in MODELS:
        se_aurac = np.mean([aurac(cells[m, s][0], mu(cells[m, s][1])) for s in SETS])
        det_aurac = np.mean([aurac(cells[m, s][0], mu(min(.99, cells[m, s][1] + GRAPH_GAP))) for s in SETS])
        acc = np.mean([cells[m, s][0] for s in SETS])
        det[m] = {"auroc": round(base[m] + GRAPH_GAP, 2), "aurac_detector": float(det_aurac),
                  "aurac_se": float(se_aurac), "aurac_random": float(acc)}
    res["detector"] = det

    # ECE floor of a perfectly calibrated detector on the pooled test split (15 equal bins)
    n_test = sum(counts[s]["extended"] if m in FOCUS else counts[s]["core"] for m in MODELS for s in SETS)
    n_focus = sum(counts[s]["extended"] for s in SETS)
    n_core = sum(counts[s]["core"] for s in SETS)
    pq = float(np.mean([a * (1 - a) for m in MODELS for a in ACCURACY[m]]))

    def ece_floor(n, bins=15):
        nb = n / bins
        return math.sqrt(2 * pq / (math.pi * nb))
    res["ece_floor"] = {"pooled_six_models": {"n_test": n_test, "ece": ece_floor(n_test)},
                        "one_focus_model": {"n_test": n_focus, "ece": ece_floor(n_focus)},
                        "one_core_model": {"n_test": n_core, "ece": ece_floor(n_core)},
                        "mean_p_one_minus_p": pq}

    # Classifier: the routing rule never predicts "aleatoric", so its F1 there is 0 and its
    # macro-F1 over the four types is at most 3/4; a uniform random guess scores about 1/4.
    res["classifier"] = {"routing_rule_macro_f1_upper_bound": 0.75, "random_macro_f1": 0.25}
    res["kappa"] = {"reference_llm_judges": 0.554, "target_substantial": 0.61}

    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
