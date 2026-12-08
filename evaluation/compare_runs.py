"""
Compare an old and a new evaluation run item by item.

Works on both kinds of output:
  - benchmark_runner run folders (results_gsm8k.csv / results_truthfulqa.csv)
  - hard_eval scored files (hard_sets_and_ladder/<set>_<tag>_scored.json)

For each dataset it prints:
  1. Each run on its own: raw draft vs framework (fixed / broken, exact McNemar p).
     This is the headline number. Raw drafts are not bit-identical across runs,
     so each run's framework is compared with its own drafts.
  2. Old framework vs new framework on the same items: which items the change
     fixed or broke, and McNemar p for that difference.
  3. Cost and routing: mean tokens and seconds per question, layers used, edits.

Usage (from the repository root):
    python -m evaluation.compare_runs evaluation/results/test_qwen3b_v6 evaluation/results/test_qwen3b_v7
    python -m evaluation.compare_runs evaluation/results/hard_sets_and_ladder/ladder_v2_scored.json \\
                                      evaluation/results/hard_sets_and_ladder/ladder_v3_scored.json
Add --only truthfulqa to compare one dataset, --json out.json to save the comparison.
A benchmark folder may name the config to treat as the framework: FOLDER@self_consistency
(default full_framework), e.g. to compare the framework with a baseline on the same items:
    python -m evaluation.compare_runs evaluation/results/test_qwen3b_v7 \\
        evaluation/results/test_qwen3b_v8_sc@self_consistency --only gsm8k
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

FW = "full_framework"


def mcnemar(b: int, c: int) -> float:
    return round(float(binomtest(b, b + c, 0.5).pvalue), 4) if b + c else 1.0


def _paired(before: dict[str, bool], after: dict[str, bool]) -> dict:
    ids = sorted(set(before) & set(after), key=_order)
    fixed = [i for i in ids if after[i] and not before[i]]
    broken = [i for i in ids if before[i] and not after[i]]
    return {
        "n": len(ids),
        "before": sum(before[i] for i in ids),
        "after": sum(after[i] for i in ids),
        "fixed": fixed,
        "broken": broken,
        "mcnemar_p": mcnemar(len(fixed), len(broken)),
    }


def _order(item_id: str):
    tail = item_id.rsplit("_", 1)[-1]
    return (0, int(tail), item_id) if tail.isdigit() else (1, 0, item_id)


# ── Loading: one table per dataset, one row per item ─────────────────────────


def _from_benchmark_dir(folder: Path, fw_config: str = FW) -> dict[str, pd.DataFrame]:
    out = {}
    for name in ("gsm8k", "truthfulqa"):
        path = folder / f"results_{name}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "is_correct" not in df.columns:
            sys.exit(f"{path} is not scored yet: run benchmark_runner --judge-only --out-dir {folder}")
        raw = df[df.config == "baseline"].set_index("sample_id")
        fw = df[df.config == fw_config].set_index("sample_id")
        ids = raw.index.intersection(fw.index)
        out[name] = pd.DataFrame({
            "raw_ok": raw.loc[ids, "is_correct"].astype(bool),
            "fw_ok": fw.loc[ids, "is_correct"].astype(bool),
            "layers": fw.loc[ids, "layers_invoked"],
            "changed": fw.loc[ids, "answer_changed"].astype(bool),
            "tokens": fw.loc[ids, "tokens_generated"],
            "seconds": fw.loc[ids, "wall_latency_ms"] / 1000,
            "raw_tokens": raw.loc[ids, "tokens_generated"],
        })
    if not out:
        sys.exit(f"no results_gsm8k.csv / results_truthfulqa.csv in {folder}")
    return out


def _from_scored_json(path: Path) -> dict[str, pd.DataFrame]:
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    df = pd.DataFrame(rows).set_index("id")
    df["changed"] = df["answer"] != df["draft"]
    df["raw_tokens"] = float("nan")
    # <set>_<tag>_scored: set names have no underscore, tags may (popqa_llama32_v8_scored)
    return {path.stem.split("_", 1)[0]: df[["raw_ok", "fw_ok", "layers", "changed", "tokens", "seconds",
                                            "raw_tokens", "category"]]}


def load(path: str) -> dict[str, pd.DataFrame]:
    config = FW
    if "@" in path:
        path, config = path.rsplit("@", 1)
    p = Path(path)
    if p.is_dir():
        return _from_benchmark_dir(p, config)
    if p.suffix == ".json":
        return _from_scored_json(p)
    sys.exit(f"{path}: expected a benchmark_runner folder or a hard_eval *_scored.json file")


# ── Report ───────────────────────────────────────────────────────────────────


def _run_summary(df: pd.DataFrame) -> dict:
    s = _paired(df["raw_ok"].to_dict(), df["fw_ok"].to_dict())
    s["mean_tokens"] = round(float(df["tokens"].mean()), 1)
    s["mean_seconds"] = round(float(df["seconds"].mean()), 1)
    s["layers"] = dict(Counter(df["layers"]))
    s["answers_changed"] = int(df["changed"].sum())
    return s


def _line(label: str, s: dict) -> str:
    n = s["n"]
    return (f"  {label:<22} raw {s['before']:>3}/{n} ({100 * s['before'] / n:5.1f}%)  ->  framework "
            f"{s['after']:>3}/{n} ({100 * s['after'] / n:5.1f}%)   +{len(s['fixed'])} / -{len(s['broken'])}"
            f"   p = {s['mcnemar_p']}")


def compare(old: dict[str, pd.DataFrame], new: dict[str, pd.DataFrame], old_name: str, new_name: str,
            only: list[str] | None = None) -> dict:
    report = {}
    for name in sorted(set(old) & set(new)):
        if only and name not in only:
            continue
        o, n = old[name], new[name]
        so, sn = _run_summary(o), _run_summary(n)
        fw = _paired(o["fw_ok"].to_dict(), n["fw_ok"].to_dict())
        raw = _paired(o["raw_ok"].to_dict(), n["raw_ok"].to_dict())
        report[name] = {"old": so, "new": sn, "framework_old_vs_new": fw, "raw_old_vs_new": raw}

        print(f"\n=== {name} ===")
        print(_line(f"old ({old_name})", so))
        print(_line(f"new ({new_name})", sn))
        print(f"  framework old -> new: {fw['before']} -> {fw['after']} of {fw['n']}"
              f"   new fixes {fw['fixed'] or '-'}   new breaks {fw['broken'] or '-'}   p = {fw['mcnemar_p']}")
        if raw["fixed"] or raw["broken"]:
            print(f"  (raw drafts also differ between runs: {raw['before']} -> {raw['after']}; "
                  f"compare each framework with its own drafts above)")
        print(f"  cost per question: tokens {so['mean_tokens']} -> {sn['mean_tokens']}, "
              f"seconds {so['mean_seconds']} -> {sn['mean_seconds']}")
        print(f"  routing old {so['layers']}")
        print(f"  routing new {sn['layers']}")
        print(f"  answers changed by the framework: {so['answers_changed']} -> {sn['answers_changed']}")
        if "category" in n.columns:
            print(f"  {'category':<22} {'old fw':>7} {'new fw':>7}")
            for cat, grp in n.groupby("category", sort=False):
                ids = grp.index.intersection(o.index)
                print(f"  {cat:<22} {int(o.loc[ids, 'fw_ok'].sum()):>4}/{len(ids):<2} "
                      f"{int(grp.loc[ids, 'fw_ok'].sum()):>4}/{len(ids):<2}")
    missing = sorted(set(old) ^ set(new))
    if missing:
        print(f"\n(only in one run, not compared: {missing})")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", help="old run: benchmark_runner folder or hard_eval *_scored.json")
    ap.add_argument("new", help="new run, same kind as old")
    ap.add_argument("--only", nargs="+", help="compare only these datasets, e.g. truthfulqa")
    ap.add_argument("--json", help="also write the comparison to this file")
    args = ap.parse_args()
    report = compare(load(args.old), load(args.new), Path(args.old).name, Path(args.new).name,
                     args.only)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
