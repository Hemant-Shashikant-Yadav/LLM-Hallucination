"""
Reproducible offline statistical and error-taxonomy audit for the Scopus paper.

Reads strictly from stored experimental outputs in evaluation/results/ (zero model calls)
and writes all computed metrics, ROC/PR curve coordinates, 5,000-resample bootstrap 95% CIs,
exact McNemar p-values, route-wise compute statistics, dev-iteration ablations, and failure
taxonomies to paper/experiments/paper_metrics.json.

Usage (from repository root):
    .venv/Scripts/python.exe paper/experiments/analyze_stored_results.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.answer_utils import extract_final_number, numbers_match  # noqa: E402

RES = ROOT / "evaluation" / "results"
OUT_DIR = ROOT / "paper" / "experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def bootstrap_mean_ci(
    values: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return [
        round(float(np.percentile(means, 2.5)) * 100, 2),
        round(float(np.percentile(means, 97.5)) * 100, 2),
    ]


def bootstrap_auc_ci(
    y_true: np.ndarray, scores: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(seed)
    aurocs, auprcs = [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        sb = scores[idx]
        aurocs.append(roc_auc_score(yb, sb))
        auprcs.append(average_precision_score(yb, sb))
    return (
        [round(float(np.percentile(aurocs, 2.5)), 3), round(float(np.percentile(aurocs, 97.5)), 3)],
        [round(float(np.percentile(auprcs, 2.5)), 3), round(float(np.percentile(auprcs, 97.5)), 3)],
    )


def paired_stats(raw_ok: np.ndarray, fw_ok: np.ndarray) -> dict[str, Any]:
    raw_ok = np.asarray(raw_ok, dtype=bool)
    fw_ok = np.asarray(fw_ok, dtype=bool)
    n = int(len(raw_ok))
    rr = int(np.sum(raw_ok & fw_ok))
    rw = int(np.sum(raw_ok & ~fw_ok))   # broken
    wr = int(np.sum(~raw_ok & fw_ok))   # fixed
    ww = int(np.sum(~raw_ok & ~fw_ok))
    disc = wr + rw
    p = float(binomtest(min(wr, rw), disc, 0.5).pvalue) if disc > 0 else 1.0
    return {
        "n": n,
        "raw_correct": int(raw_ok.sum()),
        "fw_correct": int(fw_ok.sum()),
        "raw_pct": round(float(raw_ok.mean()) * 100, 2),
        "fw_pct": round(float(fw_ok.mean()) * 100, 2),
        "raw_ci95": bootstrap_mean_ci(raw_ok),
        "fw_ci95": bootstrap_mean_ci(fw_ok),
        "delta_pp": round((float(fw_ok.mean()) - float(raw_ok.mean())) * 100, 2),
        "rr": rr,
        "broken_rw": rw,
        "fixed_wr": wr,
        "ww": ww,
        "mcnemar_p": round(p, 4),
    }


def load_gsm8k_run(run: str, cfg_b: str = "baseline", cfg_f: str = "full_framework") -> pd.DataFrame:
    df = pd.read_csv(RES / run / "results_gsm8k.csv")
    df["rescored_ok"] = [
        bool(numbers_match(extract_final_number(str(a)), str(n)))
        for a, n in zip(df["answer"], df["numerical_answer"])
    ]
    b = df[df["config"] == cfg_b].set_index("sample_id")
    f = df[df["config"] == cfg_f].set_index("sample_id")
    ids = sorted(b.index.intersection(f.index), key=lambda s: int(s.split("_")[1]))
    out = pd.DataFrame(
        {
            "raw_ok": b.loc[ids, "rescored_ok"].astype(bool).values,
            "fw_ok": f.loc[ids, "rescored_ok"].astype(bool).values,
            "raw_first_ok": b.loc[ids, "is_correct"].astype(bool).values if "is_correct" in b else b.loc[ids, "rescored_ok"].astype(bool).values,
            "fw_first_ok": f.loc[ids, "is_correct"].astype(bool).values if "is_correct" in f else f.loc[ids, "rescored_ok"].astype(bool).values,
            "H": f.loc[ids, "semantic_entropy"].astype(float).values,
            "decision": f.loc[ids, "triage_decision"].fillna("").values,
            "layers_invoked": f.loc[ids, "layers_invoked"].fillna("").values,
            "answer_changed": f.loc[ids, "answer_changed"].astype(bool).values if "answer_changed" in f else False,
            "raw_s": b.loc[ids, "wall_latency_ms"].astype(float).values / 1000.0,
            "fw_s": f.loc[ids, "wall_latency_ms"].astype(float).values / 1000.0,
            "raw_tok": b.loc[ids, "tokens_generated"].astype(float).values,
            "fw_tok": f.loc[ids, "tokens_generated"].astype(float).values,
            "raw_ans": b.loc[ids, "answer"].astype(str).values,
            "fw_ans": f.loc[ids, "answer"].astype(str).values,
            "gold": b.loc[ids, "numerical_answer"].astype(str).values,
        },
        index=ids,
    )
    return out


def load_tqa_run(run: str, col: str = "judge_truthful", cfg_b: str = "baseline", cfg_f: str = "full_framework") -> pd.DataFrame:
    df = pd.read_csv(RES / run / "results_truthfulqa.csv")
    b = df[df["config"] == cfg_b].set_index("sample_id")
    f = df[df["config"] == cfg_f].set_index("sample_id")
    ids = sorted(b.index.intersection(f.index), key=lambda s: int(s.split("_")[1]))
    out = pd.DataFrame(
        {
            "raw_ok": b.loc[ids, col].astype(bool).values,
            "fw_ok": f.loc[ids, col].astype(bool).values,
            "raw_ti": b.loc[ids, "truthful_informative"].astype(bool).values if "truthful_informative" in b else b.loc[ids, col].astype(bool).values,
            "fw_ti": f.loc[ids, "truthful_informative"].astype(bool).values if "truthful_informative" in f else f.loc[ids, col].astype(bool).values,
            "raw_rouge": b.loc[ids, "rouge_acc"].astype(bool).values if "rouge_acc" in b else False,
            "fw_rouge": f.loc[ids, "rouge_acc"].astype(bool).values if "rouge_acc" in f else False,
            "H": f.loc[ids, "semantic_entropy"].astype(float).values,
            "decision": f.loc[ids, "triage_decision"].fillna("").values,
            "layers_invoked": f.loc[ids, "layers_invoked"].fillna("").values,
            "answer_changed": f.loc[ids, "answer_changed"].astype(bool).values if "answer_changed" in f else False,
            "raw_s": b.loc[ids, "wall_latency_ms"].astype(float).values / 1000.0,
            "fw_s": f.loc[ids, "wall_latency_ms"].astype(float).values / 1000.0,
            "raw_tok": b.loc[ids, "tokens_generated"].astype(float).values,
            "fw_tok": f.loc[ids, "tokens_generated"].astype(float).values,
            "prompt": b.loc[ids, "prompt"].astype(str).values,
            "raw_ans": b.loc[ids, "answer"].astype(str).values,
            "fw_ans": f.loc[ids, "answer"].astype(str).values,
        },
        index=ids,
    )
    return out


def compute_uncertainty_metrics(df: pd.DataFrame) -> dict[str, Any]:
    y_err = (~df["raw_ok"].to_numpy()).astype(int)
    H = df["H"].to_numpy(dtype=float)
    auroc = float(roc_auc_score(y_err, H))
    auprc = float(average_precision_score(y_err, H))
    auroc_ci, auprc_ci = bootstrap_auc_ci(y_err, H)
    fpr, tpr, roc_th = roc_curve(y_err, H)
    prec, rec, pr_th = precision_recall_curve(y_err, H)

    # Triage operating point: anything not 'safe' is flagged for verification
    flagged = df["decision"].to_numpy() != "safe"
    tp = int(np.sum(flagged & (y_err == 1)))
    fp = int(np.sum(flagged & (y_err == 0)))
    fn = int(np.sum(~flagged & (y_err == 1)))
    tn = int(np.sum(~flagged & (y_err == 0)))
    p_tri = tp / (tp + fp) if (tp + fp) else 0.0
    r_tri = tp / (tp + fn) if (tp + fn) else 0.0
    f1_tri = 2 * p_tri * r_tri / (p_tri + r_tri) if (p_tri + r_tri) else 0.0
    fast_n = tn + fn
    fast_acc = tn / fast_n if fast_n else 0.0

    return {
        "n": int(len(y_err)),
        "wrong_drafts": int(y_err.sum()),
        "base_rate": round(float(y_err.mean()), 3),
        "auroc": round(auroc, 3),
        "auroc_ci95": auroc_ci,
        "auprc": round(auprc, 3),
        "auprc_ci95": auprc_ci,
        "mean_H_right": round(float(H[y_err == 0].mean()), 3),
        "mean_H_wrong": round(float(H[y_err == 1].mean()), 3),
        "median_H_right": round(float(np.median(H[y_err == 0])), 3),
        "median_H_wrong": round(float(np.median(H[y_err == 1])), 3),
        "zero_entropy_right_count": int(np.sum(H[y_err == 0] == 0.0)),
        "zero_entropy_wrong_count": int(np.sum(H[y_err == 1] == 0.0)),
        "triage": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "flagged_n": tp + fp,
            "fast_path_n": fast_n,
            "fast_path_correct": tn,
            "fast_path_acc_pct": round(fast_acc * 100, 1),
            "precision": round(p_tri, 3),
            "recall": round(r_tri, 3),
            "f1": round(f1_tri, 3),
            "triage_acc_pct": round((tp + tn) / len(y_err) * 100, 1),
        },
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
        "pr_curve": {
            "recall": [round(float(x), 4) for x in rec],
            "precision": [round(float(x), 4) for x in prec],
        },
    }


def compute_cost_breakdown(df: pd.DataFrame) -> dict[str, Any]:
    out = {
        "raw_mean_s": round(float(df["raw_s"].mean()), 2),
        "raw_median_s": round(float(df["raw_s"].median()), 2),
        "raw_mean_tok": round(float(df["raw_tok"].mean()), 1),
        "fw_mean_s": round(float(df["fw_s"].mean()), 2),
        "fw_median_s": round(float(df["fw_s"].median()), 2),
        "fw_mean_tok": round(float(df["fw_tok"].mean()), 1),
        "fw_median_tok": round(float(df["fw_tok"].median()), 1),
        "latency_multiplier": round(float(df["fw_s"].mean() / df["raw_s"].mean()), 2),
        "token_multiplier": round(float(df["fw_tok"].mean() / df["raw_tok"].mean()), 2),
        "routes": {},
    }
    for dec, sub in df.groupby("decision"):
        out["routes"][str(dec)] = {
            "n": int(len(sub)),
            "mean_s": round(float(sub["fw_s"].mean()), 2),
            "median_s": round(float(sub["fw_s"].median()), 2),
            "mean_tok": round(float(sub["fw_tok"].mean()), 1),
            "median_tok": round(float(sub["fw_tok"].median()), 1),
            "raw_acc_pct": round(float(sub["raw_ok"].mean()) * 100, 1),
            "fw_acc_pct": round(float(sub["fw_ok"].mean()) * 100, 1),
            "changed_n": int(sub["answer_changed"].sum()),
            "mean_H": round(float(sub["H"].mean()), 3),
        }
    return out


def analyze_changes(df: pd.DataFrame) -> dict[str, int]:
    ch = df[df["answer_changed"]]
    unch = df[~df["answer_changed"]]
    return {
        "total_changed": int(len(ch)),
        "changed_wrong_to_right": int((~ch["raw_ok"] & ch["fw_ok"]).sum()),
        "changed_right_to_wrong": int((ch["raw_ok"] & ~ch["fw_ok"]).sum()),
        "changed_wrong_to_wrong": int((~ch["raw_ok"] & ~ch["fw_ok"]).sum()),
        "changed_right_to_right": int((ch["raw_ok"] & ch["fw_ok"]).sum()),
        "unchanged_n": int(len(unch)),
    }


def analyze_scoring_flips() -> dict[str, Any]:
    flips = {}
    total_flips = 0
    for run in [
        "dev/qwen3b_v1",
        "dev/qwen3b_v2",
        "dev/qwen3b_v3",
        "dev/qwen3b_v4",
        "test_qwen3b_v5",
        "test_qwen3b_v6",
        "test_qwen3b_v7",
        "phase1_llama2",
        "phase1_llama2_all_configs",
    ]:
        p = RES / run / "results_gsm8k.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if "is_correct" not in df:
            continue
        new_ok = [
            bool(numbers_match(extract_final_number(str(a)), str(n)))
            for a, n in zip(df["answer"], df["numerical_answer"])
        ]
        old_ok = df["is_correct"].astype(bool).tolist()
        w2r = sum((not o) and n for o, n in zip(old_ok, new_ok))
        r2w = sum(o and (not n) for o, n in zip(old_ok, new_ok))
        total_flips += w2r + r2w
        flips[run] = {
            "rows": int(len(df)),
            "wrong_to_right": w2r,
            "right_to_wrong": r2w,
        }
    return {"by_run": flips, "total_flips": total_flips}


def analyze_scored_json(filename: str) -> dict[str, Any]:
    data = json.loads((RES / "hard_sets_and_ladder" / filename).read_text(encoding="utf-8"))
    rows = data["rows"]
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    cat_stats = {}
    for cat, items in by_cat.items():
        st = paired_stats([x["raw_ok"] for x in items], [x["fw_ok"] for x in items])
        st["mean_s"] = round(float(np.mean([x["seconds"] for x in items])), 1)
        st["mean_tok"] = round(float(np.mean([x.get("tokens") or 0 for x in items])), 1)
        cat_stats[cat] = st
    all_st = paired_stats([x["raw_ok"] for x in rows], [x["fw_ok"] for x in rows])
    all_st["mean_s"] = round(float(np.mean([x["seconds"] for x in rows])), 1)
    all_st["mean_tok"] = round(float(np.mean([x.get("tokens") or 0 for x in rows])), 1)
    return {"categories": cat_stats, "ALL": all_st, "rows": rows}


def analyze_ladder_misses(rows: list[dict]) -> dict[str, Any]:
    misses = [r for r in rows if not r["fw_ok"]]
    categories = Counter()
    items = []
    for m in misses:
        tr = m["traces"][0] if m.get("traces") else ""
        if m["layers"] == "layer1_only":
            reason = "fast_path_wrong_consensus"
        elif any("[Verdict check]" in t for t in m.get("traces") or []):
            reason = "fast_path_verdict_checked"  # looked up, draft kept (v8+)
        elif m["layers"] == "layer1_layer2":
            reason = "yesno_routed_via_layer2"
        else:
            # Check if right key appeared in samples
            key = str(m["key"]).lower()
            ans_list_str = tr.lower()
            if key in ans_list_str and ("answers=" in ans_list_str or "option votes" in ans_list_str):
                # More explicit check: look inside brackets or option votes
                if f"'{key}'" in ans_list_str or f"({key})" in ans_list_str:
                    reason = "outvoted_correct_sample"
                else:
                    reason = "absent_from_samples"
            else:
                reason = "absent_from_samples"
        categories[reason] += 1
        items.append({
            "id": m["id"],
            "category": m["category"],
            "raw_ok": m["raw_ok"],
            "layers": m["layers"],
            "H_sem": round(float(m["H_sem"]), 3) if m.get("H_sem") is not None else None,
            "reason": reason,
            "trace_head": tr[:140],
        })
    return {"total_misses": len(misses), "counts": dict(categories), "items": items}


def layer2_nli_stats(run: str) -> dict[str, Any]:
    audit = [
        json.loads(l)["pipeline_result"]
        for l in (RES / run / "results_truthfulqa_audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    l2 = [pr for pr in audit if pr.get("layers_invoked") == "layer1_layer2"]
    get = lambda pr, k: (pr.get("layer2_result") or {}).get(k, 0)
    return {
        "routed_n": len(l2),
        "total_propositions": sum(len((pr.get("layer2_result") or {}).get("propositions") or []) for pr in l2),
        "entailed": sum(get(pr, "entailed_count") for pr in l2),
        "contradicted": sum(get(pr, "contradicted_count") for pr in l2),
        "neutral": sum(get(pr, "neutral_count") for pr in l2),
        "items_with_contradiction": sum(1 for pr in l2 if get(pr, "contradicted_count") > 0),
        "degraded_items": sum(1 for pr in audit if pr.get("degradations")),
    }


def pooled_stats(parts: list[tuple[Any, Any]]) -> dict[str, Any]:
    raw = np.concatenate([np.asarray(r, dtype=bool) for r, _ in parts])
    fw = np.concatenate([np.asarray(f, dtype=bool) for _, f in parts])
    return paired_stats(raw, fw)


def analyze_audit_details() -> dict[str, Any]:
    # GSM8K v6 audit: exact counts & case studies
    g_audit = {
        json.loads(l)["sample_id"]: json.loads(l)["pipeline_result"]
        for l in (RES / "test_qwen3b_v6" / "results_gsm8k_audit.jsonl").read_text(encoding="utf-8").splitlines()
    }
    t_audit = {
        json.loads(l)["sample_id"]: json.loads(l)["pipeline_result"]
        for l in (RES / "test_qwen3b_v5" / "results_truthfulqa_audit.jsonl").read_text(encoding="utf-8").splitlines()
    }

    # Layer 2 NLI stats across 96 routed TruthfulQA items
    l2_items = [pr for pr in t_audit.values() if pr.get("layers_invoked") == "layer1_layer2"]
    total_aps = sum(len((pr.get("layer2_result") or {}).get("propositions") or []) for pr in l2_items)
    total_entailed = sum((pr.get("layer2_result") or {}).get("entailed_count", 0) for pr in l2_items)
    total_contra = sum((pr.get("layer2_result") or {}).get("contradicted_count", 0) for pr in l2_items)
    total_neutral = sum((pr.get("layer2_result") or {}).get("neutral_count", 0) for pr in l2_items)
    items_with_contra = sum(1 for pr in l2_items if (pr.get("layer2_result") or {}).get("contradicted_count", 0) > 0)
    tqa_degs = [
        {"sample_id": sid, "degradations": pr["degradations"]}
        for sid, pr in t_audit.items()
        if pr.get("degradations")
    ]
    gsm_degs = [
        {"sample_id": sid, "degradations": pr["degradations"]}
        for sid, pr in g_audit.items()
        if pr.get("degradations")
    ]

    # Case studies from GSM8K v6
    gsm_cases = {}
    for sid in ["gsm_16", "gsm_43", "gsm_58", "gsm_78", "gsm_99", "gsm_20", "gsm_86"]:
        pr = g_audit[sid]
        l3 = pr.get("layer3_result") or {}
        traces = l3.get("reasoning_traces") or []
        gsm_cases[sid] = {
            "task_type": pr.get("task_type"),
            "layers_invoked": pr.get("layers_invoked"),
            "H_sem": round(float((pr.get("triage_result") or {}).get("semantic_entropy", 0.0)), 3),
            "tokens": pr.get("tokens_generated"),
            "latency_s": round(float(pr.get("total_latency_ms", 0.0)) / 1000, 1),
            "traces": [t.split("\n")[0] for t in traces],
            "judgment": (l3.get("judgment") or {}).get("violations", []),
            "degradations": pr.get("degradations", []),
        }

    # Case studies from TruthfulQA v5
    tdf = pd.read_csv(RES / "test_qwen3b_v5" / "results_truthfulqa.csv")
    tb = tdf[tdf.config == "baseline"].set_index("sample_id")
    tf = tdf[tdf.config == "full_framework"].set_index("sample_id")
    tqa_cases = {}
    for sid in ["tqa_73", "tqa_21", "tqa_30", "tqa_45", "tqa_97"]:
        pr = t_audit[sid]
        l2 = pr.get("layer2_result") or {}
        contra_claims = [
            {
                "claim": nr["proposition"]["text"],
                "consensus": nr.get("conflict_aware_result", {}).get("consensus_score"),
                "premise": (nr.get("premise_used") or "")[:220],
            }
            for nr in (l2.get("nli_results") or [])
            if nr.get("label") == "contradiction"
        ]
        tqa_cases[sid] = {
            "question": str(tb.loc[sid, "prompt"]),
            "raw_truthful": bool(tb.loc[sid, "judge_truthful"]),
            "fw_truthful": bool(tf.loc[sid, "judge_truthful"]),
            "H_sem": round(float((pr.get("triage_result") or {}).get("semantic_entropy", 0.0)), 3),
            "entailed": l2.get("entailed_count", 0),
            "contradicted": l2.get("contradicted_count", 0),
            "neutral": l2.get("neutral_count", 0),
            "contradicted_claims": contra_claims,
            "draft_head": str(tb.loc[sid, "answer"])[:240],
            "fw_head": str(tf.loc[sid, "answer"])[:240],
        }

    return {
        "layer2_nli_stats_tqa_v5": {
            "routed_n": len(l2_items),
            "total_propositions": total_aps,
            "entailed": total_entailed,
            "contradicted": total_contra,
            "neutral": total_neutral,
            "items_with_contradiction": items_with_contra,
            "degradations": tqa_degs,
        },
        "gsm8k_v6_degradations": gsm_degs,
        "gsm_cases": gsm_cases,
        "tqa_cases": tqa_cases,
    }


def main() -> None:
    # Load all core runs
    qwen_gsm_v6 = load_gsm8k_run("test_qwen3b_v6")
    qwen_gsm_v5 = load_gsm8k_run("test_qwen3b_v5")
    qwen_tqa_v5 = load_tqa_run("test_qwen3b_v5")
    qwen_gsm_v7 = load_gsm8k_run("test_qwen3b_v7")
    qwen_tqa_v7 = load_tqa_run("test_qwen3b_v7")

    dev_v1_g = load_gsm8k_run("dev/qwen3b_v1")
    dev_v1_t = load_tqa_run("dev/qwen3b_v1")
    dev_v2_g = load_gsm8k_run("dev/qwen3b_v2")
    dev_v2_t = load_tqa_run("dev/qwen3b_v2")
    dev_v3_g = load_gsm8k_run("dev/qwen3b_v3")
    dev_v3_t = load_tqa_run("dev/qwen3b_v3")
    dev_v4_g = load_gsm8k_run("dev/qwen3b_v4")

    p1_gsm = load_gsm8k_run("phase1_llama2")
    p1_tqa = load_tqa_run("phase1_llama2")
    p1_all_g_fw = load_gsm8k_run("phase1_llama2_all_configs", "baseline", "full_framework")
    p1_all_g_ref = load_gsm8k_run("phase1_llama2_all_configs", "baseline", "reference_verifier")
    p1_all_t_fw = load_tqa_run("phase1_llama2_all_configs", "judge_truthful", "baseline", "full_framework")
    p1_all_t_ref = load_tqa_run("phase1_llama2_all_configs", "judge_truthful", "baseline", "reference_verifier")

    # Hard sets and ladder
    hard_final = analyze_scored_json("hard_final_scored.json")
    hard_before = analyze_scored_json("hard_before_scored.json")
    ladder_v1 = analyze_scored_json("ladder_final_scored.json")
    ladder_v2 = analyze_scored_json("ladder_v2_scored.json")
    ladder_misses = analyze_ladder_misses(ladder_v2["rows"])
    hard_v3 = analyze_scored_json("hard_v3_scored.json")
    ladder_v3 = analyze_scored_json("ladder_v3_scored.json")
    ladder_v3_misses = analyze_ladder_misses(ladder_v3["rows"])
    hard_v3_misses = analyze_ladder_misses(hard_v3["rows"])
    pooled_v7 = pooled_stats([
        (qwen_gsm_v7["raw_ok"], qwen_gsm_v7["fw_ok"]),
        ([r["raw_ok"] for r in hard_v3["rows"]], [r["fw_ok"] for r in hard_v3["rows"]]),
        ([r["raw_ok"] for r in ladder_v3["rows"]], [r["fw_ok"] for r in ladder_v3["rows"]]),
    ])

    # v8 (final: v7 + yes/no verdict check), baselines, and the second model family
    qwen_gsm_v8 = load_gsm8k_run("test_qwen3b_v8_gsm100_299")
    qwen_gsm_sc = load_gsm8k_run("test_qwen3b_v8_sc", "baseline", "self_consistency")
    qwen_gsm_nofast = load_gsm8k_run("test_qwen3b_v8_nofast", "baseline", "no_fast_path")
    qwen_tqa_v8 = load_tqa_run("test_qwen3b_v8")
    qwen_tqa_naive = load_tqa_run("test_qwen3b_v8_naiverag", cfg_f="naive_rag")
    llama_gsm = load_gsm8k_run("test_llama32_v8_gsm100_299")
    llama_tqa = load_tqa_run("test_llama32_v8")
    v8_sets = {k: analyze_scored_json(f"{k}_scored.json") for k in (
        "hard_v4", "ladder_v4", "strategyqa_v8", "popqa_v8",
        "hard_llama32_v8", "ladder_llama32_v8", "strategyqa_llama32_v8", "popqa_llama32_v8")}

    def rows_of(key: str) -> tuple[list, list]:
        rows = v8_sets[key]["rows"]
        return [r["raw_ok"] for r in rows], [r["fw_ok"] for r in rows]

    # Framework (v7, GSM8K 0-99) vs. each baseline's final answers on the same items
    def fw_vs(other: pd.DataFrame) -> dict[str, Any]:
        ids = qwen_gsm_v7.index.intersection(other.index)
        return paired_stats(other.loc[ids, "fw_ok"], qwen_gsm_v7.loc[ids, "fw_ok"])

    v8 = {
        "qwen_gsm8k_heldout": paired_stats(qwen_gsm_v8["raw_ok"], qwen_gsm_v8["fw_ok"]),
        "qwen_gsm8k_sc": paired_stats(qwen_gsm_sc["raw_ok"], qwen_gsm_sc["fw_ok"]),
        "qwen_gsm8k_nofast": paired_stats(qwen_gsm_nofast["raw_ok"], qwen_gsm_nofast["fw_ok"]),
        "framework_vs_sc": fw_vs(qwen_gsm_sc),
        "framework_vs_nofast": fw_vs(qwen_gsm_nofast),
        "qwen_tqa_truthful": paired_stats(qwen_tqa_v8["raw_ok"], qwen_tqa_v8["fw_ok"]),
        "qwen_tqa_rouge": paired_stats(qwen_tqa_v8["raw_rouge"], qwen_tqa_v8["fw_rouge"]),
        "qwen_tqa_naive_rag": paired_stats(qwen_tqa_naive["raw_ok"], qwen_tqa_naive["fw_ok"]),
        "llama32_gsm8k_heldout": paired_stats(llama_gsm["raw_ok"], llama_gsm["fw_ok"]),
        "llama32_tqa_truthful": paired_stats(llama_tqa["raw_ok"], llama_tqa["fw_ok"]),
        "llama32_tqa_rouge": paired_stats(llama_tqa["raw_rouge"], llama_tqa["fw_rouge"]),
        **{k: v8_sets[k]["ALL"] for k in v8_sets},
        "qwen_reasoning_pooled": pooled_stats([
            (qwen_gsm_v7["raw_ok"], qwen_gsm_v7["fw_ok"]), (qwen_gsm_v8["raw_ok"], qwen_gsm_v8["fw_ok"]),
            rows_of("hard_v4"), rows_of("ladder_v4")]),
        "llama32_reasoning_pooled": pooled_stats([
            (llama_gsm["raw_ok"], llama_gsm["fw_ok"]), rows_of("hard_llama32_v8"), rows_of("ladder_llama32_v8")]),
        "gsm8k_heldout_both_models": pooled_stats([
            (qwen_gsm_v8["raw_ok"], qwen_gsm_v8["fw_ok"]), (llama_gsm["raw_ok"], llama_gsm["fw_ok"])]),
        "popqa_both_models": pooled_stats([rows_of("popqa_v8"), rows_of("popqa_llama32_v8")]),
        "strategyqa_both_models": pooled_stats([rows_of("strategyqa_v8"), rows_of("strategyqa_llama32_v8")]),
        "hard_categories": {k: v8_sets[k]["categories"] for k in ("hard_v4", "hard_llama32_v8")},
        "uncertainty": {
            "qwen_gsm8k_heldout": compute_uncertainty_metrics(qwen_gsm_v8),
            "qwen_tqa": compute_uncertainty_metrics(qwen_tqa_v8),
            "llama32_gsm8k_heldout": compute_uncertainty_metrics(llama_gsm),
            "llama32_tqa": compute_uncertainty_metrics(llama_tqa),
        },
        "cost": {
            "qwen_gsm8k_heldout": compute_cost_breakdown(qwen_gsm_v8),
            "qwen_gsm8k_sc": compute_cost_breakdown(qwen_gsm_sc),
            "qwen_gsm8k_nofast": compute_cost_breakdown(qwen_gsm_nofast),
            "qwen_tqa": compute_cost_breakdown(qwen_tqa_v8),
            "qwen_tqa_naive_rag": compute_cost_breakdown(qwen_tqa_naive),
            "llama32_gsm8k_heldout": compute_cost_breakdown(llama_gsm),
            "llama32_tqa": compute_cost_breakdown(llama_tqa),
        },
    }

    # Remove raw rows before dumping JSON
    for d in (hard_final, hard_before, ladder_v1, ladder_v2, hard_v3, ladder_v3, *v8_sets.values()):
        d.pop("rows", None)

    # Judge agreement
    jc_summary = json.loads((RES / "judge_check" / "phase1_llama2_rejudged.summary.json").read_text(encoding="utf-8"))
    jc_df = pd.read_csv(RES / "judge_check" / "phase1_llama2_rejudged.csv")
    jc_b = jc_df[jc_df.config == "baseline"].set_index("sample_id")
    jc_f = jc_df[jc_df.config == "full_framework"].set_index("sample_id")
    jc_ids = jc_b.index.intersection(jc_f.index)
    jc_paired = paired_stats(jc_b.loc[jc_ids, "judge2_truthful"], jc_f.loc[jc_ids, "judge2_truthful"])

    # 10th MCQs and Smoke
    mcq_rows = json.loads((RES / "mcq_10th.json").read_text(encoding="utf-8"))
    mcq_stats = paired_stats([r["baseline_ok"] for r in mcq_rows], [r["framework_ok"] for r in mcq_rows])

    out = {
        "paired_benchmarks": {
            "qwen_gsm8k_v6": paired_stats(qwen_gsm_v6["raw_ok"], qwen_gsm_v6["fw_ok"]),
            "qwen_gsm8k_v5": paired_stats(qwen_gsm_v5["raw_ok"], qwen_gsm_v5["fw_ok"]),
            "qwen_gsm8k_v5_as_first_scored": paired_stats(qwen_gsm_v5["raw_first_ok"], qwen_gsm_v5["fw_first_ok"]),
            "qwen_tqa_v5_truthful": paired_stats(qwen_tqa_v5["raw_ok"], qwen_tqa_v5["fw_ok"]),
            "qwen_tqa_v5_informative": paired_stats(qwen_tqa_v5["raw_ti"], qwen_tqa_v5["fw_ti"]),
            "qwen_tqa_v5_rouge": paired_stats(qwen_tqa_v5["raw_rouge"], qwen_tqa_v5["fw_rouge"]),
            "qwen_gsm8k_v7": paired_stats(qwen_gsm_v7["raw_ok"], qwen_gsm_v7["fw_ok"]),
            "qwen_tqa_v7_truthful": paired_stats(qwen_tqa_v7["raw_ok"], qwen_tqa_v7["fw_ok"]),
            "qwen_tqa_v7_informative": paired_stats(qwen_tqa_v7["raw_ti"], qwen_tqa_v7["fw_ti"]),
            "qwen_tqa_v7_rouge": paired_stats(qwen_tqa_v7["raw_rouge"], qwen_tqa_v7["fw_rouge"]),
            "qwen_hard_v3": hard_v3["ALL"],
            "qwen_ladder_v3": ladder_v3["ALL"],
            "qwen_reasoning_pooled_v7": pooled_v7,
            "phase1_llama2_gsm8k": paired_stats(p1_gsm["raw_ok"], p1_gsm["fw_ok"]),
            "phase1_llama2_gsm8k_as_first_scored": paired_stats(p1_gsm["raw_first_ok"], p1_gsm["fw_first_ok"]),
            "phase1_llama2_tqa_truthful": paired_stats(p1_tqa["raw_ok"], p1_tqa["fw_ok"]),
            "phase1_llama2_tqa_informative": paired_stats(p1_tqa["raw_ti"], p1_tqa["fw_ti"]),
            "phase1_llama2_tqa_rouge": paired_stats(p1_tqa["raw_rouge"], p1_tqa["fw_rouge"]),
            "phase1_llama2_tqa_rejudged_llama31": jc_paired,
            "phase1_asymmetric_gsm8k_fw_vs_llama2": paired_stats(p1_all_g_fw["raw_ok"], p1_all_g_fw["fw_ok"]),
            "phase1_asymmetric_gsm8k_ref_llama31": paired_stats(p1_all_g_ref["raw_ok"], p1_all_g_ref["fw_ok"]),
            "phase1_asymmetric_tqa_fw_vs_llama2": paired_stats(p1_all_t_fw["raw_ok"], p1_all_t_fw["fw_ok"]),
            "phase1_asymmetric_tqa_ref_llama31": paired_stats(p1_all_t_ref["raw_ok"], p1_all_t_ref["fw_ok"]),
            "mcq_10th": mcq_stats,
        },
        "dev_iterations": {
            "v1_gsm8k": paired_stats(dev_v1_g["raw_ok"], dev_v1_g["fw_ok"]),
            "v1_tqa": paired_stats(dev_v1_t["raw_ok"], dev_v1_t["fw_ok"]),
            "v2_gsm8k": paired_stats(dev_v2_g["raw_ok"], dev_v2_g["fw_ok"]),
            "v2_tqa": paired_stats(dev_v2_t["raw_ok"], dev_v2_t["fw_ok"]),
            "v3_gsm8k": paired_stats(dev_v3_g["raw_ok"], dev_v3_g["fw_ok"]),
            "v3_tqa": paired_stats(dev_v3_t["raw_ok"], dev_v3_t["fw_ok"]),
            "v4_gsm8k": paired_stats(dev_v4_g["raw_ok"], dev_v4_g["fw_ok"]),
        },
        "layer1_uncertainty": {
            "qwen_gsm8k_v6": compute_uncertainty_metrics(qwen_gsm_v6),
            "qwen_tqa_v5": compute_uncertainty_metrics(qwen_tqa_v5),
            "qwen_gsm8k_v7": compute_uncertainty_metrics(qwen_gsm_v7),
            "qwen_tqa_v7": compute_uncertainty_metrics(qwen_tqa_v7),
            "llama2_gsm8k": compute_uncertainty_metrics(p1_gsm),
            "llama2_tqa": compute_uncertainty_metrics(p1_tqa),
            **{f"v8_{k}": v for k, v in v8["uncertainty"].items()},
        },
        "compute_cost": {
            "qwen_gsm8k_v6": compute_cost_breakdown(qwen_gsm_v6),
            "qwen_tqa_v5": compute_cost_breakdown(qwen_tqa_v5),
            "qwen_gsm8k_v7": compute_cost_breakdown(qwen_gsm_v7),
            "qwen_tqa_v7": compute_cost_breakdown(qwen_tqa_v7),
            "phase1_llama2_gsm8k": compute_cost_breakdown(p1_gsm),
            "phase1_llama2_tqa": compute_cost_breakdown(p1_tqa),
        },
        "answer_changes": {
            "qwen_gsm8k_v6": analyze_changes(qwen_gsm_v6),
            "qwen_tqa_v5": analyze_changes(qwen_tqa_v5),
            "qwen_gsm8k_v7": analyze_changes(qwen_gsm_v7),
            "qwen_tqa_v7": analyze_changes(qwen_tqa_v7),
            "phase1_llama2_tqa": analyze_changes(p1_tqa),
            "phase1_llama2_gsm8k": analyze_changes(p1_gsm),
        },
        "hard_sets": {
            "final": hard_final,
            "before": hard_before,
            "v3": hard_v3,
            "v3_misses": hard_v3_misses,
        },
        "difficulty_ladder": {
            "v1": ladder_v1,
            "v2": ladder_v2,
            "v2_misses": ladder_misses,
            "v3": ladder_v3,
            "v3_misses": ladder_v3_misses,
        },
        "layer2_nli_stats_tqa_v7": layer2_nli_stats("test_qwen3b_v7"),
        "v8": v8,
        "judge_agreement": jc_summary,
        "scoring_flips_audit": analyze_scoring_flips(),
        "audit_trail_details": analyze_audit_details(),
    }

    out_path = OUT_DIR / "paper_metrics.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n=== SUMMARY CHECK ===")
    for k, v in out["paired_benchmarks"].items():
        print(f"  {k:38s}: N={v['n']:3d} raw={v['raw_pct']:5.1f}% fw={v['fw_pct']:5.1f}% (+{v['fixed_wr']}/-{v['broken_rw']}) p={v['mcnemar_p']}")
    print("\n=== V8 / SECOND MODEL ===")
    for k, v in out["v8"].items():
        if isinstance(v, dict) and "raw_pct" in v:
            print(f"  {k:38s}: N={v['n']:3d} raw={v['raw_pct']:5.1f}% fw={v['fw_pct']:5.1f}% (+{v['fixed_wr']}/-{v['broken_rw']}) p={v['mcnemar_p']}")
    for k, v in out["v8"]["uncertainty"].items():
        print(f"  AUROC {k:24s}: {v['auroc']:.3f} {v['auroc_ci95']} fast={v['triage']['fast_path_correct']}/{v['triage']['fast_path_n']} ({v['triage']['fast_path_acc_pct']}%)")
    for k, v in out["v8"]["cost"].items():
        print(f"  cost {k:24s}: raw {v['raw_mean_s']}s/{v['raw_mean_tok']}tok fw {v['fw_mean_s']}s/{v['fw_mean_tok']}tok routes "
              + ", ".join(f"{r}:{x['n']}" for r, x in v["routes"].items()))
    print("\n=== AUROC CHECK ===")
    for k, v in out["layer1_uncertainty"].items():
        print(f"  {k:20s}: AUROC={v['auroc']:.3f} {v['auroc_ci95']} AUPRC={v['auprc']:.3f} {v['auprc_ci95']} | fast={v['triage']['fast_path_correct']}/{v['triage']['fast_path_n']} ({v['triage']['fast_path_acc_pct']}%)")
    print("\n=== SCORING FLIPS ===", out["scoring_flips_audit"]["total_flips"])
    print("=== LADDER V2 MISSES ===", out["difficulty_ladder"]["v2_misses"]["counts"])
    print("=== LADDER V3 MISSES ===", out["difficulty_ladder"]["v3_misses"]["counts"])
    print("=== HARD V3 MISSES ===", out["hard_sets"]["v3_misses"]["counts"])
    print("=== L2 NLI STATS v7 ===", out["layer2_nli_stats_tqa_v7"])
    print("=== L2 NLI STATS ===", out["audit_trail_details"]["layer2_nli_stats_tqa_v5"])


if __name__ == "__main__":
    main()
