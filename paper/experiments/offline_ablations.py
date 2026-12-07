"""
Zero-GPU counterfactual replays over stored traces (IMPROVEMENT_ROADMAP.md, Step A).

Every number here is recomputed from files already in evaluation/results/; no model
is called. Writes paper/experiments/offline_ablations.json and prints a summary.

  A1  Program weight: samples-only self-consistency (w_prog = 0) vs the hybrid vote
      (w_prog = 0.5). GSM8K test v6 stores every program result, so the vote is
      replayed exactly (and checked against the logged final answer). The ladder and
      hard sets store only the samples line, so there the samples-only answer is
      compared with the answer the framework actually returned.
  A2  Layer 2 edit gate on TruthfulQA (dev v2, dev v3 = held-out check; test v5): sweep
      the NLI reject threshold and the minimum-contradicting-sources rule over the logged
      per-passage NLI scores.
  A3  Integer plausibility filter on GSM8K v6: which rejected program answers were
      actually right, what the vote would have been without the filter, and which items
      the average/rate/percentage exemption now lets through.
  A4  Strict fast-path threshold for multiple-choice / yes-no questions (ladder and
      hard sets): items that took the fast path with 0.2 <= H_sem < 0.35.
  A5  Low-margin votes: how often the right answer was in the top two when the
      winner had < 55% of the vote (the ceiling for a top-2 tie-break).

Approximation in A2: an item whose edit survives the stricter gate keeps its logged
outcome, although the edit prompt would list fewer claims. Items whose every
rejection is lifted return the draft, which is the baseline answer.

Usage (from repository root):
    .venv/Scripts/python.exe paper/experiments/offline_ablations.py
"""

from __future__ import annotations

import ast
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.answer_utils import (  # noqa: E402
    answers_equivalent,
    canonicalize,
    final_expression,
    numbers_match,
)
from app.layer3_halluclean.program_verifier import asks_fractional_quantity  # noqa: E402

RES = ROOT / "evaluation" / "results"
OUT = ROOT / "paper" / "experiments" / "offline_ablations.json"

_SAMPLES = re.compile(r"^\[Samples\] draft=(.*?) answers=(\[.*\])$", re.DOTALL)
_PROGRAM = re.compile(r"^\[Program (\d+) (\w+)\] result=(.*)$")
_OPTION_VOTES = re.compile(r"\((\w)\) (\d+)")


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts."""
    return round(float(binomtest(b, b + c, 0.5).pvalue), 4) if b + c else 1.0


def parse_samples(trace: str) -> tuple[str | None, list[str | None]] | None:
    m = _SAMPLES.match(trace.splitlines()[0] if "\n" in trace else trace)
    if not m:
        return None
    draft = None if m.group(1) == "None" else m.group(1)
    return draft, ast.literal_eval(m.group(2))


def vote(draft: str | None, nl: list[str | None], progs: list[str], w: float) -> str | None:
    """The sample-primary vote of ProgramVerifier.verify (tie: draft, then programs)."""
    nl_votes = Counter(a for a in nl if a is not None)
    prog_votes = Counter(progs)
    if not nl_votes:
        return draft
    scores = {a: nl_votes.get(a, 0) + w * prog_votes.get(a, 0) for a in set(nl_votes) | set(prog_votes)}
    final = max(scores.items(), key=lambda kv: (kv[1], kv[0] == draft, prog_votes.get(kv[0], 0)))[0]
    if final != draft and draft is not None and nl_votes.get(final, 0) == 0:
        final = draft  # basic-style programs alone never overturn the draft
    return final


def top_share(nl: list[str | None]) -> tuple[float, list[str]]:
    votes = Counter(a for a in nl if a is not None)
    if not votes:
        return 0.0, []
    ranked = votes.most_common()
    return ranked[0][1] / len(nl), [k for k, _ in ranked[:2]]


# ── A1 + A3: GSM8K test runs (v6, v7), full program traces ──────────────────────────────


def gsm8k_run(run: str = "test_qwen3b_v6") -> dict:
    gold, base_ok = {}, {}
    for r in csv.DictReader((RES / run / "results_gsm8k.csv").open(encoding="utf-8")):
        gold[r["sample_id"]] = r["numerical_answer"]
        if r["config"] == "baseline":
            base_ok[r["sample_id"]] = r["is_correct"] == "True"
    audit = [json.loads(l) for l in (RES / run / "results_gsm8k_audit.jsonl").open(encoding="utf-8")]

    items, replay_mismatch, nonint = [], [], []
    for row in audit:
        pr = row["pipeline_result"]
        l3 = pr.get("layer3_result")
        if not l3 or not l3["reasoning_traces"]:
            continue
        parsed = parse_samples(l3["reasoning_traces"][0])
        if parsed is None:
            continue  # exact-calculator path: nothing was voted on
        draft, nl = parsed
        query = pr["query"]
        progs_ok, progs_nonint = [], []
        for t in l3["reasoning_traces"][1:]:
            m = _PROGRAM.match(t.splitlines()[0])
            if not m:
                continue
            res = m.group(3).strip()
            if res.startswith("implausible non-integer answer "):
                progs_nonint.append(res.rsplit(" ", 1)[1])
                continue
            try:
                float(res)
            except ValueError:
                continue  # crashed, timed out or rejected program
            progs_ok.append(res)

        def canon(progs: list[str]) -> tuple[str | None, list[str], list[str | None]]:
            c = canonicalize([draft, *progs, *nl])
            return c[0], c[1:1 + len(progs)], c[1 + len(progs):]

        d, p_ok, n = canon(progs_ok)
        logged = vote(d, n, p_ok, 0.5)
        sid = row["sample_id"]
        actual_final = (l3["judgment"]["violations"][0].rsplit(" selected ", 1)[1]
                        if l3["judgment"]["violations"] else d)
        if not numbers_match(logged, actual_final):
            replay_mismatch.append(sid)
        sc = vote(d, n, [], 0.0)
        d2, p_all, n2 = canon(progs_ok + progs_nonint)
        no_filter = vote(d2, n2, p_all, 0.5)
        share, top2 = top_share(n)
        g = gold[sid]
        item = {
            "id": sid, "gold": g, "draft_ok": numbers_match(d, g),
            "hybrid": logged, "hybrid_ok": numbers_match(logged, g),
            "sc_only": sc, "sc_only_ok": numbers_match(sc, g),
            "no_int_filter": no_filter, "no_int_filter_ok": numbers_match(no_filter, g),
            "top_share": round(share, 3), "gold_in_top2": any(numbers_match(a, g) for a in top2),
        }
        items.append(item)
        if progs_nonint:
            nonint.append({
                "id": sid, "gold": g, "rejected": progs_nonint,
                "rejected_right": sum(numbers_match(a, g) for a in progs_nonint),
                "exempt_under_new_rule": asks_fractional_quantity(query),
                "hybrid_ok": item["hybrid_ok"], "no_filter_ok": item["no_int_filter_ok"],
            })

    def summary(key: str) -> dict:
        fixed = sum(1 for i in items if i[key] and not i["draft_ok"])
        broken = sum(1 for i in items if not i[key] and i["draft_ok"])
        return {"correct": sum(i[key] for i in items), "fixed_vs_draft": fixed,
                "broken_vs_draft": broken, "mcnemar_p_vs_draft": mcnemar(fixed, broken)}

    only_hybrid = [i["id"] for i in items if i["hybrid_ok"] and not i["sc_only_ok"]]
    only_sc = [i["id"] for i in items if i["sc_only_ok"] and not i["hybrid_ok"]]
    low = [i for i in items if i["top_share"] < 0.55]
    return {
        "layer3_voted_items": len(items),
        "replay_matches_logged_final": len(items) - len(replay_mismatch),
        "replay_mismatches": replay_mismatch,
        "draft_correct": sum(i["draft_ok"] for i in items),
        "hybrid_w0.5": summary("hybrid_ok"),
        "samples_only_w0": summary("sc_only_ok"),
        "right_only_with_programs": only_hybrid,
        "right_only_without_programs": only_sc,
        "baseline_correct_all_100": sum(base_ok.values()),
        "integer_filter": {
            "items_with_rejected_programs": len(nonint),
            "rejected_programs": sum(len(x["rejected"]) for x in nonint),
            "rejected_programs_that_were_right": sum(x["rejected_right"] for x in nonint),
            "without_filter": summary("no_int_filter_ok"),
            "items": nonint,
        },
        "low_margin_lt_0.55": {
            "items": len(low),
            "winner_wrong": sum(not i["hybrid_ok"] for i in low),
            "winner_wrong_gold_in_top2": sum(not i["hybrid_ok"] and i["gold_in_top2"] for i in low),
            "winner_right_wrong_alternative_in_top2": sum(i["hybrid_ok"] for i in low),
            "ids": [i["id"] for i in low],
        },
    }


# ── A1 (samples only) + A4 + A5: ladder and hard sets ────────────────────────


def hard_and_ladder(tag: str) -> dict:
    data = json.loads((RES / "hard_sets_and_ladder" / f"{tag}_scored.json").read_text(encoding="utf-8"))
    rows = data["rows"]

    voted, a5 = [], []
    for r in rows:
        if r["layers"] != "layer1_layer3" or not r["traces"]:
            continue
        trace = r["traces"][0]
        if r["kind"] in ("value", "expr"):
            parsed = parse_samples(trace)
            if parsed is None:
                continue
            draft, nl = parsed
            symbolic = r["kind"] == "expr"
            sc = vote(draft, nl, [], 0.0)
            sc_ok = sc is not None and answers_equivalent(sc, r["key"], symbolic=symbolic)
            voted.append({"id": r["id"], "fw_ok": r["fw_ok"], "sc_only_ok": sc_ok, "raw_ok": r["raw_ok"]})
            share, top2 = top_share(nl)
            in_top2 = any(answers_equivalent(a, r["key"], symbolic=symbolic) for a in top2)
            n = len(nl)
        elif r["kind"] == "choice":
            counts = [(k, int(v)) for k, v in _OPTION_VOTES.findall(trace)]
            n = int(re.search(r"over (\d+)", trace).group(1)) if "over" in trace else 0
            if not counts or not n:
                continue
            share = counts[0][1] / n
            in_top2 = r["key"] in [k for k, _ in counts[:2]]
        else:
            continue
        if share < 0.55:
            a5.append({"id": r["id"], "fw_ok": r["fw_ok"], "gold_in_top2": in_top2,
                       "top_share": round(share, 3)})

    fast_structured = [
        {"id": r["id"], "kind": r["kind"], "H_sem": round(r["H_sem"], 3), "draft_ok": r["raw_ok"]}
        for r in rows
        if r["layers"] == "layer1_only" and r["kind"] in ("choice", "yesno") and r["task_type"] != "math"
        and r["H_sem"] is not None and 0.2 <= r["H_sem"] < 0.35
    ]
    return {
        "items": len(rows),
        "raw_correct": sum(r["raw_ok"] for r in rows),
        "fw_correct": sum(r["fw_ok"] for r in rows),
        "A1_value_items_voted": len(voted),
        "A1_fw_correct": sum(v["fw_ok"] for v in voted),
        "A1_samples_only_correct": sum(v["sc_only_ok"] for v in voted),
        "A1_right_only_with_framework": [v["id"] for v in voted if v["fw_ok"] and not v["sc_only_ok"]],
        "A1_right_only_samples_only": [v["id"] for v in voted if v["sc_only_ok"] and not v["fw_ok"]],
        "A4_fast_path_structured_0.2_to_0.35": {
            "items": len(fast_structured),
            "draft_wrong": sum(not f["draft_ok"] for f in fast_structured),
            "draft_right": sum(f["draft_ok"] for f in fast_structured),
            "rows": fast_structured,
        },
        "A5_low_margin_lt_0.55": {
            "items": len(a5),
            "winner_wrong": sum(not x["fw_ok"] for x in a5),
            "winner_wrong_gold_in_top2": sum(not x["fw_ok"] and x["gold_in_top2"] for x in a5),
            "winner_right": sum(x["fw_ok"] for x in a5),
            "rows": a5,
        },
    }


# ── A2: TruthfulQA Layer 2 edit gate ─────────────────────────────────────────


def _rejects(ca: dict, threshold: float, min_sources: int, curated_weight: float = 0.85) -> bool:
    """Would this claim be REJECTED under the given gate?"""
    if ca["consensus_score"] > threshold:
        return False
    if min_sources <= 1:
        return True
    against = [p for p in ca["passage_scores"] if p["contradiction_prob"] > p["entailment_prob"]]
    if any(p["relevance_weight"] >= curated_weight for p in against):
        return True
    return len({urlparse(p["source_url"]).netloc for p in against}) >= min_sources


def truthfulqa_gate(run: Path) -> dict:
    ok = {}
    for r in csv.DictReader((run / "results_truthfulqa.csv").open(encoding="utf-8")):
        ok[(r["sample_id"], r["config"])] = r["is_correct"] == "True"
    audit = [json.loads(l) for l in (run / "results_truthfulqa_audit.jsonl").open(encoding="utf-8")]
    ids = sorted({sid for sid, _ in ok}, key=lambda s: int(s.split("_")[1]))
    by_id = {r["sample_id"]: r["pipeline_result"] for r in audit}

    def run(threshold: float, min_sources: int) -> dict:
        correct, fixed, broken, edited = 0, [], [], 0
        for sid in ids:
            base, fw = ok[(sid, "baseline")], ok[(sid, "full_framework")]
            pr = by_id.get(sid, {})
            l2 = pr.get("layer2_result")
            outcome = fw
            if l2 and pr.get("layer_answer_changed"):
                still = any(
                    n.get("conflict_aware_result") and n["label"] == "contradiction"
                    and _rejects(n["conflict_aware_result"], threshold, min_sources)
                    for n in l2["nli_results"]
                )
                outcome = fw if still else base  # no rejection left: the draft is returned
                edited += still
            correct += outcome
            if outcome and not base:
                fixed.append(sid)
            if base and not outcome:
                broken.append(sid)
        return {"threshold": threshold, "min_sources": min_sources, "correct": correct,
                "edited": edited, "fixed": fixed, "broken": broken,
                "mcnemar_p": mcnemar(len(fixed), len(broken))}

    sweep = [run(t, m) for m in (1, 2) for t in (-0.15, -0.20, -0.25, -0.30, -0.35, -0.50)]
    return {"n": len(ids), "baseline_correct": sum(ok[(s, "baseline")] for s in ids), "sweep": sweep}


def main() -> None:
    out = {
        "gsm8k_test_v6": gsm8k_run("test_qwen3b_v6"),
        "gsm8k_test_v7": gsm8k_run("test_qwen3b_v7"),
        "ladder_v2": hard_and_ladder("ladder_v2"),
        "hard_final": hard_and_ladder("hard_final"),
        "ladder_v3": hard_and_ladder("ladder_v3"),
        "hard_v3": hard_and_ladder("hard_v3"),
        "truthfulqa_test_v5_gate": truthfulqa_gate(RES / "test_qwen3b_v5"),
        "truthfulqa_dev_v2_gate": truthfulqa_gate(RES / "dev" / "qwen3b_v2"),
        "truthfulqa_dev_v3_gate": truthfulqa_gate(RES / "dev" / "qwen3b_v3"),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for gkey in ("gsm8k_test_v6", "gsm8k_test_v7"):
        g = out[gkey]
        print(f"A1 {gkey}: {g['layer3_voted_items']} voted items, replay matches log on "
              f"{g['replay_matches_logged_final']} (mismatch {g['replay_mismatches']})")
        print(f"   draft {g['draft_correct']} | hybrid {g['hybrid_w0.5']} | samples-only {g['samples_only_w0']}")
        print(f"   right only with programs {g['right_only_with_programs']}, "
              f"only without {g['right_only_without_programs']}")
        f = g["integer_filter"]
        print(f"A3 integer filter: {f['rejected_programs']} programs rejected on "
              f"{f['items_with_rejected_programs']} items, {f['rejected_programs_that_were_right']} were right; "
              f"without filter {f['without_filter']}")
        for x in f["items"]:
            print("   ", x)
        print(f"A5 {gkey} low margin: {g['low_margin_lt_0.55']}")
    for tag in ("ladder_v2", "hard_final", "ladder_v3", "hard_v3"):
        h = out[tag]
        print(f"{tag}: raw {h['raw_correct']} fw {h['fw_correct']} / {h['items']}")
        print(f"   A1 value items {h['A1_value_items_voted']}: fw {h['A1_fw_correct']} vs samples-only "
              f"{h['A1_samples_only_correct']} | fw-only {h['A1_right_only_with_framework']} | "
              f"sc-only {h['A1_right_only_samples_only']}")
        a4 = h["A4_fast_path_structured_0.2_to_0.35"]
        print(f"   A4 structured fast path 0.2<=H<0.35: {a4['items']} items, draft wrong {a4['draft_wrong']}: "
              f"{a4['rows']}")
        a5 = h["A5_low_margin_lt_0.55"]
        print(f"   A5 low margin: {a5['items']} items, wrong {a5['winner_wrong']} "
              f"(gold in top-2 {a5['winner_wrong_gold_in_top2']}), right {a5['winner_right']}")
    for key in ("truthfulqa_dev_v2_gate", "truthfulqa_dev_v3_gate", "truthfulqa_test_v5_gate"):
        t = out[key]
        print(f"A2 {key} (baseline {t['baseline_correct']}/{t['n']}):")
        for s in t["sweep"]:
            print(f"   T={s['threshold']:+.2f} min_src={s['min_sources']}: {s['correct']} correct, "
                  f"{s['edited']} edited, fixed {s['fixed']}, broken {s['broken']}, p={s['mcnemar_p']}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
