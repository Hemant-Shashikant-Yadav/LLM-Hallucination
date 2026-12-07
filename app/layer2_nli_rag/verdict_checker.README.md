# app/layer2_nli_rag/verdict_checker.py — look up a confident yes/no answer

Runs on the Layer 1 fast path, only for **factual yes/no questions whose samples all agree**
(`verdict_check`, on by default). Sampling cannot catch a model that is consistently wrong:
on the v3 hard set and ladder, all 7 remaining fast-path misses had five identical wrong
answers (H_sem = 0), e.g. "Is the Amazon River longer than the Ganges?" → "No". These are
mostly comparisons of two looked-up facts (dates, lengths, counts), so the check looks the
facts up and answers again from them.

| Lines | What it does |
|---|---|
| 1–22 | Docstring: why, how, and how the decision rule was chosen. |
| 38–41 | `_QUERY_SYSTEM`: list the facts the question depends on as short search queries (JSON). |
| 43–52 | `_ANSWER_SYSTEM` / `_ANSWER_PROMPT`: state each fact with its number or date from the results (own knowledge only for a missing fact, said so), compare step by step, end with `Answer: yes` / `Answer: no`. **The draft is not shown**: shown its own answer, the 3B model repeats it. |
| 54–60 | `final_verdict`: the last `Answer: yes/no` line; no commitment → `None`. |
| 63–67 | `VerdictCheck`: the answer to return, whether it changed, and trace lines. |
| 77–128 | **`check`**: draft without a yes/no → skipped. Plan up to `verdict_check_queries` (3) searches; each is searched Wikipedia-first (`curated_first`), 3 results each, de-duplicated. No results → keep the draft (degradation). Then `verdict_check_samples` (3) evidence-based answers (one greedy, the rest sampled). **Replace the draft when a majority (2 of 3) commit to the opposite verdict**; the new answer starts with "Yes." / "No." so every reader sees the verdict. An answer that does not commit never counts against the draft. |
| 130–142 | `_queries`: the planned searches; if planning fails, the question itself is searched. |
| 145–148 | `_strip_final_line`: drop the trailing `Answer:` line (the verdict is restated at the start). |

**How the rule was chosen (2026-12-07).** On 20 development questions (hard-set reasoning
q01–q12, ladder StrategyQA), requiring all 3 look-ups to agree fixed none of the 4 unanimous
misses: q07, q08 and q10 got 2 of 3 look-ups saying the right answer. The majority rule fixes
those 3 and keeps all 4 correct checked drafts (q03, q04, q12, one StrategyQA; q04 had 1 of 3
against). That was worked out from the logged look-ups, not a second live run. The held-out test is `data/eval_sets/full/strategyqa_heldout.jsonl` (100 StrategyQA
questions not on the ladder): `python -m evaluation.hard_eval collect --set strategyqa --tag v8`.

Cost: one planning call, up to 3 searches and 3 short answers, only for factual yes/no
questions on the fast path. The router marks these `layer1_layer2` and stores the trace in
`PipelineResult.verdict_check`. Tests: `tests/test_verdict_and_baselines.py`.
