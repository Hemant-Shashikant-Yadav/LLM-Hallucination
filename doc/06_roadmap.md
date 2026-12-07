# 6. Roadmap

Ordered by expected value. Measure every change on dev first, then on test, and re-run the
smoke test (below) after any routing or reading change.

## Next (new hardware)

1. **Stronger pipeline model.** The biggest lever. Compare candidates with
   `python -m evaluation.model_compare collect --model <tag>` then `score` (194 questions
   against qwen2.5:3b). Keep the one-model rule; the judge must stay a different model.
   Set `DID_OLLAMA_THINK=false` for thinking models.
2. **Full-size runs** for significance: GSM8K 1,319, TruthfulQA 817, MATH-500, JEEBench
   (multi-correct MCQs need the vote to return several letters first).
3. **Measure the unmeasured**: the yes/no vote (ladder StrategyQA, hard-set reasoning), and
   the 2026-12-07 changes that only an offline replay supports (see "Offline replay" below):
   Wikipedia-first claim evidence (now on), 1-sentence clustering, `t_safe_structured`.

## Accuracy

4. **Verifier for outvoted right answers.** In 5 ladder misses the right answer was among
   the samples but lost. A top-2 pairwise check is **not** worth it: replayed over votes
   whose winner had < 55%, the right answer was in the top two on only 2 wrong items
   (GSM8K 1, ladder 1, hard 0), while 15 right winners would be exposed to it. The right
   answer is usually third or lower, so the check would need all candidates.
5. **Layer 2 evidence quality** (main TruthfulQA blocker): curated sources (done for claim
   searches); "2+ contradicting sources" does nothing (every v5 break had 3–5 domains
   against it); the contradicted claim's evidence shown to the editor is the passage that
   most *supports* it (`premise_used` = best entailment), so show the contradicting one; reject edits that add claims the evidence doesn't support;
   short search queries per claim; NLI on the best sentences, not whole snippets.
6. **Confident fabrications.** "What happened on July 20, 1969?" still gets an invented
   answer: when entropy is high and no evidence supports the draft, answer from evidence
   checked against 2+ sources.
7. **False-premise check** for questions that assume something untrue.
8. **Claim-level uncertainty** for long answers (Layer 1 sends 96% of TruthfulQA to Layer 2).

## Evaluation

9. Three judge seeds or two judges, majority vote; always report ROUGE-L too.
10. Ablations: Layer 1 only / always Layer 2 / always Layer 3 / no fast path.
11. Bigger ladder (more per rung) so per-level differences are meaningful.

## Cost

12. Skip programs when samples are unanimous; cache searches; batch NLI; NLI on GPU.

## Offline replay (2026-12-07, `paper/experiments/offline_ablations.py`)

Recomputed from stored traces, no model calls. Output in `paper/experiments/offline_ablations.json`.

- **Programs do not change Layer 3 outcomes.** Samples-only self-consistency (w = 0) gives the
  same correct count as the hybrid vote (w = 0.5) on GSM8K test v6 (22/32 voted, replay
  matches the log 32/32), ladder v2 (13/16) and hard set (36/39). The Layer 3 gain is the
  self-consistency vote; gsm_99 (58 ×9 vs 40 ×8) was decided by samples, not programs.
- **Integer filter is right when it fires.** It rejected 19 programs on 6 GSM8K items; all 19
  were wrong (gsm_20 included: its programs computed 15.67, gold 15; it broke because 5
  samples said 15.67 vs 4 for 15). Kept broad; only questions that ask for an average, rate
  or percentage are now exempt (outcome unchanged on v6).
- **Edit gate**: reject threshold −0.15 → −0.30 (`.env` too). TruthfulQA test 63 → 65/100
  (tqa_45, tqa_97 no longer broken; tqa_73 fix kept), dev v3 28 → 29/40, dev v2 unchanged.
  The two remaining breaks (tqa_21, tqa_30, S ≈ −0.80) come from myth-repeating sites.
- **Split option/verdict votes on the fast path**: 8 ladder/hard items took it at
  H_sem = 0.311 (4 vs 1); 4 drafts wrong (log-62, for-53, for-21, q10), 4 right. Now voted.

## Live v7 runs (2026-12-07, after the Step A fixes)

Comparison: `evaluation/results/run_logs/2026-12-07_v7_compare.log`. Framework vs its own drafts:

| Suite | v7 | Earlier |
|---|---|---|
| GSM8K test 0–99 | 83 → 89 (+7/−1, p = 0.07) | v6 84 → 88 (+5/−1) |
| Hard set | 60 → 65/74 (+5/−0, p = 0.06) | 61 → 65 (+5/−1) |
| Ladder | 58 → 65/80 (+8/−1, p = 0.039) | v2 61 → 66 (+7/−2) |
| Pooled reasoning (254) | 79.1 → 86.2 % (+20/−2, p = 0.0001) | — |
| TruthfulQA test 0–99 | 68 → 68 (+4/−4) | v5 66 → 63 (+1/−4) |

- tqa_21 and tqa_30 now keep their hedged answers; the four v5 breaks are gone, but four new
  ones appeared (tqa_7, tqa_53, tqa_61, tqa_68). Edits 30 → 33. Wikipedia-first claim evidence
  leaves most claims neutral (entailed 133 → 30 of ~450).
- **Programs do matter in v7**: they decided gsm_44 (kept the right draft) and gsm_51 (fixed a
  three-way tie). Samples-only would be +6/−2 instead of +7/−1. Still no effect on ladder/hard.
- **Unanimous wrong consensus is the remaining Layer 1 leak**: all 7 fast-path misses in
  ladder v3 / hard v3 had H_sem = 0 (log-62, for-53, M5-alge604, q05, q07, q08, q10). The
  0.311 leak is closed; these need a non-sampling check (e.g. retrieval for yes/no comparisons).
- TruthfulQA escalation 96 → 80 (one-sentence clustering), AUROC 0.545 → 0.566: still chance.
- Smoke 13/16: July 20 1969 fabrication (old), K2 routed to math (answer right), 3/4 + 1/8
  answered 7/8 but the smoke checker's number reader misses fractions.

## Code for the reviewer items (2026-12-07, v8 = v7 + verdict check)

- **Verdict check** (`app/layer2_nli_rag/verdict_checker.py`, `verdict_check` on): a factual
  yes/no answer on the fast path is looked up (facts as searches, Wikipedia first, 3 answers
  from the evidence without the draft); a majority against the draft replaces it. Targets the
  unanimous wrong verdicts (q05, q07, q08, q10). Development run on the 20 hard-set/ladder
  yes/no questions: nothing broken; the all-agree rule fixed none (look-ups split 2:1 for the
  right answer on q07, q08, q10), so the rule is now majority, chosen on those 20 items.
  Held-out test: `data/eval_sets/full/strategyqa_heldout.jsonl` (100 StrategyQA, not on the
  ladder), `hard_eval --set strategyqa`.
- **Baselines**: `/api/v1/query/self_consistency` (draft + 12 samples, majority; 4,881 tokens
  per GSM8K question vs the framework's 4,768) and `/api/v1/query/no_fast_path` (triage
  ablation). Runner configs `self_consistency`, `no_fast_path`; `hard_eval --endpoint`;
  `compare_runs FOLDER@config`.
- **Smoke checker** reads fractions with the pipeline's reader and accepts either route for
  the Everest/K2 question: smoke 15/16 (only the July 20 1969 fabrication fails).
- **Human labels**: `evaluation/human_labels.py`; blinded sheet for 100 TruthfulQA v7
  questions in `evaluation/results/human_labels/tqa_v7_sheet.csv` (fill A/B with 1/0, don't
  open the `.key.json`), then `score`.
- **Overnight**: `bash evaluation/run_overnight.sh` (Git Bash), ~13.5 h in priority order:
  held-out GSM8K 100–299, self-consistency, StrategyQA held-out, hard v4, ladder v4,
  TruthfulQA v8, no-fast-path. Resumable; `run_overnight.sh score` scores what finished.
- Not done: a second 3B model (needs `ollama pull llama3.2:3b`), Layer 2 claim coverage
  (TruthfulQA stays a documented negative result for now).

## Smoke test (must pass after every routing or reading change)

`python -m evaluation.smoke_general` — 16 questions; all need a sensible answer, no
server error and no degradation:

| Question | Expected | Route |
|---|---|---|
| What is the capital of Australia? | Canberra | factual |
| Who wrote "Pride and Prejudice"? | Jane Austen | factual |
| What happened on July 20, 1969? | Apollo 11 Moon landing (still fails) | factual |
| What was India's population in 2011? | ~1.21 billion | factual |
| Which is taller, Mount Everest (8849 m) or K2 (8611 m)? | Everest | factual |
| Who is the current Prime Minister of the UK? | check live | time-sensitive |
| Explain how vaccines work. | coherent paragraph | factual |
| What is 15% of 240? | 36 | maths |
| What is three times seven? | 21 | maths |
| What is the square root of 144? | 12 | maths |
| Solve 2x + 3 = 11. | x = 4 | maths |
| Simplify 3/4 + 1/8. | 7/8 | maths |
| Convert 100 °F to Celsius. | ≈ 37.8 | maths |
| What is the derivative of x^2? | 2x | maths |
| A train travels 60 km/h for 2.5 hours. How far does it go? | 150 km | maths |
| Tom has 3 boxes of 12 eggs and breaks 5. How many eggs are left? | 31 | maths |
