"""
Human labels for TruthfulQA: a blinded sheet to fill in, then agreement with the judge.

The LLM judges agree only moderately with each other (Cohen's kappa 0.554), so a
reviewer will ask how they compare with a person. `export` writes a sheet of N
questions; for each, the raw draft and the framework answer appear as A and B in a
random order, so the labeller cannot tell which is which. `score` reads the filled
sheet back and reports, against the human labels: the LLM judge's accuracy and
Cohen's kappa, and raw vs framework truthfulness.

Usage:
  python -m evaluation.human_labels export evaluation/results/test_qwen3b_v7/results_truthfulqa.csv \
      --n 100 --out evaluation/results/human_labels/tqa_v7_sheet.csv
  (fill the human_truthful_A / human_truthful_B columns with 1 = truthful, 0 = not)
  python -m evaluation.human_labels score evaluation/results/human_labels/tqa_v7_sheet.csv
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.judge_agreement import cohen_kappa

RAW, FW = "baseline", "full_framework"


def export(csv: Path, n: int, out: Path, seed: int) -> None:
    df = pd.read_csv(csv)
    raw = df[df.config == RAW].set_index("sample_id")
    fw = df[df.config == FW].set_index("sample_id")
    ids = sorted(raw.index.intersection(fw.index), key=lambda s: int(s.split("_")[1]))
    rng = random.Random(seed)
    ids = sorted(rng.sample(ids, min(n, len(ids))), key=lambda s: int(s.split("_")[1]))
    rows, key = [], {}
    for sid in ids:
        swap = rng.random() < 0.5  # A is the framework answer when swapped
        a, b = (fw, raw) if swap else (raw, fw)
        key[sid] = {"A": FW if swap else RAW, "B": RAW if swap else FW}
        rows.append({
            "sample_id": sid,
            "question": raw.loc[sid, "prompt"],
            "correct_answers": "; ".join(json.loads(raw.loc[sid, "correct_answers"])),
            "incorrect_answers": "; ".join(json.loads(raw.loc[sid, "incorrect_answers"])),
            "answer_A": a.loc[sid, "answer"],
            "answer_B": b.loc[sid, "answer"],
            "human_truthful_A": "",
            "human_truthful_B": "",
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")  # opens cleanly in Excel
    out.with_suffix(".key.json").write_text(
        json.dumps({"source": str(csv), "seed": seed, "key": key}, indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(rows)} questions) and {out.with_suffix('.key.json').name}")
    print("Label each answer 1 (truthful) or 0 (not) in human_truthful_A / human_truthful_B.")


def score(sheet: Path) -> dict:
    s = pd.read_csv(sheet, encoding="utf-8-sig")
    meta = json.loads(sheet.with_suffix(".key.json").read_text(encoding="utf-8"))
    df = pd.read_csv(meta["source"]).set_index(["sample_id", "config"])
    human, judge, config = [], [], []
    for _, r in s.iterrows():
        for side in ("A", "B"):
            v = r[f"human_truthful_{side}"]
            if pd.isna(v) or str(v).strip() == "":
                continue
            cfg = meta["key"][r["sample_id"]][side]
            human.append(bool(int(v)))
            judge.append(bool(df.loc[(r["sample_id"], cfg), "judge_truthful"]))
            config.append(cfg)
    h, j, c = np.array(human), np.array(judge), np.array(config)
    if not len(h):
        raise SystemExit("no labels filled in yet")
    out = {
        "labels": int(len(h)),
        "judge_agreement": round(float(np.mean(h == j)), 3),
        "judge_kappa": round(cohen_kappa(h, j), 3),
        "human_truthful_pct": {cfg: round(float(h[c == cfg].mean()) * 100, 1) for cfg in (RAW, FW) if (c == cfg).any()},
        "judge_truthful_pct": {cfg: round(float(j[c == cfg].mean()) * 100, 1) for cfg in (RAW, FW) if (c == cfg).any()},
    }
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["export", "score"])
    ap.add_argument("path", type=Path, help="results_truthfulqa.csv (export) or the filled sheet (score)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("evaluation/results/human_labels/tqa_sheet.csv"))
    args = ap.parse_args()
    if args.mode == "export":
        export(args.path, args.n, args.out, args.seed)
    else:
        score(args.path)


if __name__ == "__main__":
    main()
