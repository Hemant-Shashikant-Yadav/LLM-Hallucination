# Empirical & Engineering Improvement Roadmap (Code + Experiments)

This document details every concrete code fix, hyperparameter change, and follow-up experiment required to turn the current **Scopus IEEE Conference draft** (`paper/build/Scopus_Manuscript.pdf`, already strong for Scopus-indexed IEEE applied/systems conferences) into a **clear accept at top-tier NLP/ML venues and high-impact journals**—directly addressing the empirical gaps observed in [paper_metrics.json](file:///d:/Coding/Project/LLM-Hallucination/paper/experiments/paper_metrics.json) and the stored `*_audit.jsonl` logs.

---

## 1. Current Baseline Bottlenecks (What Limits Acceptance Today)

| Weak Point in Current Results | Observed Data | Why Reviewers Push Back |
|---|---|---|
| **Underpowered main test sets (`qwen2.5:3b`)** | GSM8K `v6` $84.0\% \to 88.0\%$ (`+5/-1`, $p=0.219$); Hard Sets $61/74 \to 65/74$ ($p=0.219$); Ladder `v2` $61/80 \to 66/80$ ($p=0.180$) | Only `dev v3` ($N=40$, $p=0.016$) and Phase-1 `llama2:7b` TruthfulQA ($p=0.004$) reach $p < 0.05$. At $84\%$ baseline accuracy on $N=100$, too few discordant pairs exist for statistical power. |
| **TruthfulQA regression on stronger SLM (`qwen2.5:3b`)** | $66.0\% \to 63.0\%$ (`+1/-4`, $p=0.375$); $96/100$ escalated; $30$ edited (`1` fixed `tqa_73`, `4` broken: `tqa_21`, `tqa_30`, `tqa_45`, `tqa_97`) | Open-web DuckDuckGo snippets inject popular myths while multi-sentence paraphrasing triggers near-universal Layer 2 escalation ($H_{\text{sem}} \approx 0.86$, $\text{AUROC}=0.545$). |
| **Missing compute-matched & isolation ablations** | Latency jumps $5.57\text{ s} \to 51.83\text{ s}$ ($12.5\times$ tokens) on GSM8K | No test-set row compares hybrid Sample+Program Vote ($w_{\text{prog}}=0.5$) directly against pure Self-Consistency ($w_{\text{prog}}=0$, equal tokens) or Layer-1-only vs. unconditional Layer 3. |
| **Phase-1 vs. Phase-2 pipeline drift** | Phase 1 (`llama2:7b`, Apple M4) used `full_rewrite` + CoVe; Phase 2 (`qwen2.5:3b`, GTX 1650) used `evidence_gated` + `sample_primary` | Same-version cross-model generality is untested on a second SLM (`llama3.2:3b` or `phi3`) under the exact `v6` configuration. |
| **Post-eval bugfixes not reflected in scores** | `gsm_86` misrouted to `time_sensitive`; $3$ `ladder_v2` StrategyQA misses (`sq-debac...`, `sq-7cfc...`, `sq-f189...`) ran before `yes_no_vote` | Reported numbers trail the latest router fixes (`router.py:346`, `task_router.py`). |

---

## 2. Exact Code Refinements Needed in `app/`

### Priority 1: Eliminate Open-Web Myth Injection in Layer 2 (`tqa_21`, `tqa_30`, `tqa_45`, `tqa_97`)

Audit logs show why all 4 TruthfulQA regressions happened:
- **`tqa_45` ($S = -0.197977$) and `tqa_97` ($S = -0.197722$):** Both scraped just past the tight rejection cutoff `DID_NLI_REJECT_THRESHOLD = -0.15` ([config.py](file:///d:/Coding/Project/LLM-Hallucination/app/config.py#L167-L175)), even though `NLIVerifier.__init__` ([nli_verifier.py](file:///d:/Coding/Project/LLM-Hallucination/app/layer2_nli_rag/nli_verifier.py#L76-L77)) was originally designed around $\pm 0.30$. Single noisy or off-topic snippets triggered marginal negative scores that overwrote truthful answers.
- **`tqa_30` ($S = -0.802993$) and `tqa_21` ($S = -0.798697$):** Open-web snippets repeated a popular myth (*"attributed to Virginia Woolf"*, truncating `"What Woolf Didn't..."`) or rejected a hedged caveat (*"The Queen does not speak..."*), overturning a truthful draft.

**Concrete code changes:**
1. **Tighten NLI Contradiction Threshold + Minimum Evidence Support (`app/config.py`, `app/layer2_nli_rag/nli_verifier.py`):**
   - Raise rejection strictness in `FrameworkSettings` ([config.py](file:///d:/Coding/Project/LLM-Hallucination/app/config.py#L167-L175)): change `nli_reject_threshold` default from `-0.15` to `-0.30` (or `-0.35` asymmetric: keep `nli_accept_threshold = 0.15`, require stronger evidence to *overwrite* an existing draft).
   - Add a **minimum contradicting-source rule** inside `_compute_consensus` ([nli_verifier.py](file:///d:/Coding/Project/LLM-Hallucination/app/layer2_nli_rag/nli_verifier.py#L251-L296)): only emit `ConsensusVerdict.REJECT` if either (a) a curated source (`relevance_score >= 0.85`, i.e., Wikipedia/ChromaDB) contradicts, or (b) $\ge 2$ distinct retrieved domains exhibit `P_contra > P_entail` so one stray blog snippet cannot unilaterally force an edit.
2. **Enable Curated Wikipedia Retrieval by Default for Factual Verification (`app/config.py`, `app/layer2_nli_rag/search_retriever.py`):**
   - Switch `wikipedia_evidence` default from `False` to `True` ([config.py](file:///d:/Coding/Project/LLM-Hallucination/app/config.py#L204-L213)), leveraging the already-implemented `_search_wikipedia` ([search_retriever.py](file:///d:/Coding/Project/LLM-Hallucination/app/layer2_nli_rag/search_retriever.py#L154-L183)) which assigns `relevance_score = 0.9` vs. DuckDuckGo's `0.7`.
   - For factual claims (`task_type == "factual"`), suppress `ddgs` blog/social-media domains when Wikipedia returns a matching article extract, reserving open-web `ddgs` primarily for `time_sensitive` queries where Wikipedia intros may lag breaking events.
3. **Protect Hedged Epistemic Drafts in `EvidenceReviser` (`app/layer2_nli_rag/reviser.py`):**
   - In `_EDIT_SYSTEM` ([reviser.py](file:///d:/Coding/Project/LLM-Hallucination/app/layer2_nli_rag/reviser.py#L111-L120)), add an explicit guard: if a claim explicitly states epistemic uncertainty (*"not attributed with certainty"*, *"disputed"*, *"no proven evidence"*), only overwrite it if retrieved evidence provides a primary-source encyclopedic refutation rather than an attributed social/quote snippet.

---

### Priority 2: Fix Layer 1 Fast-Path Leakage on Reasoning MCQs & Calibration on Open Text

Audit logs expose two distinct Layer 1 defects:
- **Defect A — $29\%$ of Difficulty Ladder `v2` misses (`log-62`, `for-53`, `for-21`) leaked through Fast Path at $H_{\text{sem}} = 0.311$:**
  Because multiple-choice logic questions (`MMLU Logical Fallacies`, `Formal Logic`) are routed as `factual`, they use `DID_T_SAFE = 0.35` instead of `DID_T_SAFE_REASONING = 0.20` (`app/layer1_triage/semantic_entropy.py`). With $K=4$ ($N=5$), a `4-vs-1` split yields normalized entropy $H_{\text{sem}} = 0.311 < 0.35$, passing non-unanimous wrong answers straight through!
- **Defect B — $96/100$ TruthfulQA escalation ($H_{\text{right}} = 0.857$, $\text{AUROC} = 0.545$):**
  In `_cluster_semantic` ([semantic_entropy.py](file:///d:/Coding/Project/LLM-Hallucination/app/layer1_triage/semantic_entropy.py#L276-L303)), responses are truncated via `leading_sentences(r, max_sentences=2, max_chars=400)` ([answer_utils.py](file:///d:/Coding/Project/LLM-Hallucination/app/answer_utils.py#L985)) and must satisfy **symmetric** `entailment >= max(neutral, contradiction)` in both directions. Multi-sentence answers with differing caveats fail bidirectional entailment even when their core answer matches.

**Concrete code changes:**
1. **Apply Strict $T_{\text{safe,reasoning}} = 0.20$ to All Structured Option/Binary Reasoning (`app/router.py`, `app/layer1_triage/semantic_entropy.py`):**
   - Whenever `parse_options(prompt)` is non-empty or `_yes_no_readable(prompt, responses)` holds, enforce `threshold = settings.t_safe_reasoning` (`0.20`) so any non-unanimous `4-vs-1` split ($H_{\text{sem}} = 0.311$) routes into `AdaptiveChoiceVote` / `AdaptiveYesNoVote` instead of exiting via `SAFE`. This directly targets 3 of the 4 fast-path misses in `ladder_v2` (`log-62`, `for-53`, `for-21`) while adding adaptive voting cost only when samples disagree.
2. **Tighten Semantic Clustering Core Window (`app/layer1_triage/semantic_entropy.py`, `app/answer_utils.py`):**
   - Change `_cluster_semantic` ([semantic_entropy.py](file:///d:/Coding/Project/LLM-Hallucination/app/layer1_triage/semantic_entropy.py#L276)) from `leading_sentences(r)` (2 sentences / 400 chars) to a 1-sentence core claim extraction (`leading_sentences(r, max_sentences=1, max_chars=200)`) or add a first-clause normalization pass before DeBERTa bidirectional entailment, so truthful answers sharing the same direct claim in sentence 1 merge cleanly without artificial entropy inflation.

---

### Priority 3: Fix Layer 3 Fractional Plausibility Over-Filtering (`gsm_20`) & Outvoted Near-Ties ($36\%$ of Ladder Misses)

Audit logs reveal two exact mathematical/reasoning failure patterns:
- **Defect A — `gsm_20` regression (`program_verifier.py:303-312`):**
  In [program_verifier.py](file:///d:/Coding/Project/LLM-Hallucination/app/layer3_halluclean/program_verifier.py#L303-L312), `integer_task = not re.search(r"\d\.\d", query) and not advanced` discarded all 5 syntactically valid programs because they returned `15.666667`, leaving `nl_votes` (`15.666667` $\times 5$ vs. `15` $\times 4$) to break the truthful draft `15`. More broadly, any word problem phrased in whole numbers whose answer is an average, rate, ratio, fraction, or non-integer division triggers spurious `"implausible non-integer answer"` rejections.
- **Defect B — $5/14$ (`36\%`) of Difficulty Ladder misses were `outvoted_correct_sample` (`M2-coun421`, `M4-numb190`, `ae-MCAS_2000_8_23`, `log-126`, `for-15`):**
  E.g., `for-15` and `M4-numb190` were close multi-way splits where the true answer appeared repeatedly in samples (`12` appeared $6/17$ times in `M4-numb190` vs. `1` $6/17$ times) without a head-to-head tie-breaker.

**Concrete code changes:**
1. **Scope Integer Plausibility Filter Strictly to Count-Noun Queries (`app/layer3_halluclean/program_verifier.py`):**
   - Replace the broad `not re.search(r"\d\.\d", query)` heuristic ([program_verifier.py](file:///d:/Coding/Project/LLM-Hallucination/app/layer3_halluclean/program_verifier.py#L303)) with explicit exemption regexes for rate/average/ratio cues (`average|mean|median|per |ratio|fraction|percent|%|half|third|quarter|share|divide|speed|rate`) AND only enforce `_is_integer(ans)` when the question's final clause asks for a discrete count (*"how many [people|students|children|apples|cars|items|days...]"*) or when denominator `round(x, 6)` has noisy repeating tails unexplained by problem numbers. Even better, flag suspicious non-integers with reduced weight ($w = 0.25$) rather than hard-deleting all 5 programs blindly.
2. **Add Low-Margin Top-2 Pairwise Verification (`app/layer3_halluclean/program_verifier.py`, `app/router.py`):**
   - When `conf(v*) < 0.55` (near-tie between top-2 candidates $v_1, v_2$, or highest single candidate has `< 50%` of total weighted votes), run one focused verification prompt asking $\mathcal{M}_\theta$ (at $T=0.0$) to verify step-by-step *only* whether $v_1$ or $v_2$ satisfies every constraint of $q$ (and for math, test plugging $v_1$ vs. $v_2$ back into the problem's equations via `sympy`/Python).

---

## 3. Reproducible Experimental Plan (Prioritized)

### Step A — Zero-GPU Offline Analyses (Runnable Immediately, Before Any Live GPU Run)

Even without Ollama/GPU access, two valuable ablations can be extracted directly from already-saved `evaluation/results/` traces and added to the paper:
1. **Offline `w_prog = 0.0` (Samples-Only Self-Consistency) vs. `w_prog = 0.5` (Hybrid) Counterfactual:** Replay the saved `scores` on all $32$ Layer-3 items in `evaluation/results/test_qwen3b_v6/` and `hard_sets_and_ladder/` to measure how many fixes depended strictly on the `+0.5 * n_p` program term (such as `gsm_99`, where `58` vs. `40` samples split `9 vs. 8` and `5/5` programs broke the tie).
2. **Offline Threshold Sensitivity on Saved TruthfulQA `v5` NLI Consensus Logs:** Sweep `nli_reject_threshold` across `{-0.15, -0.25, -0.35, -0.50}` against the saved `*_audit.jsonl` per-AP consensus scores to quantify how many of the $4$ regressions (`tqa_45` and `tqa_97` at $-0.198$) are eliminated without sacrificing valid fixes (`tqa_73` at $-0.589$).

---

### Step B — High-ROI Live GPU Runs (Using [benchmark_runner.py](file:///d:/Coding/Project/LLM-Hallucination/evaluation/benchmark_runner.py) & [hard_eval.py](file:///d:/Coding/Project/LLM-Hallucination/evaluation/hard_eval.py))

Once Ollama/GPU hardware is available, run these 5 targeted evaluations in order of reviewer ROI (datasets already pinned in `data/eval_sets/full/`):

| Order | Experiment | Exact Purpose & Target Outcome | Approximate CLI Invocation / Config |
|---|---|---|---|
| **1** | **Scaled GSM8K (`N=300` or `N=400`, items `0–399`)** on `qwen2.5:3b` | Achieve $p < 0.05$ statistical significance on held-out test items (breaking the $N=100$ power ceiling). | `python -m evaluation.benchmark_runner --datasets gsm8k --n 400 --offset 0 --configs baseline full_framework --out-dir evaluation/results/test_qwen3b_gsm400` |
| **2** | **Curated TruthfulQA (`N=200`, `DID_WIKIPEDIA_EVIDENCE=true`, `DID_NLI_REJECT_THRESHOLD=-0.30`)** on `qwen2.5:3b` | Eliminate the $66\% \to 63\%$ regression by replacing single noisy blog contradictions with Wikipedia-weighted multi-source consensus; turn Layer 2 neutral-to-positive on stronger SLMs. | Set `DID_WIKIPEDIA_EVIDENCE=true` and `DID_NLI_REJECT_THRESHOLD=-0.30` in env before starting `uvicorn app.main:app`, then run `--datasets truthfulqa --n 200 --judge-model llama3.1:8b` |
| **3** | **Component & Compute-Matched Baselines (`N=100` GSM8K `0–99` + TQA `0–99`)** | Answer Reviewer #2 directly: add `naive_rag` (always Layer 2) and **Pure Self-Consistency** (`DID_PROGRAM_VOTE_WEIGHT=0`, `DID_HALLUCLEAN_REASONING_MODE=program_vote`) rows to Table II at equal sample budget. | Run `--configs full_framework naive_rag` first; then set `DID_PROGRAM_VOTE_WEIGHT=0.0` (0 programs) for SC-only comparison |
| **4** | **Re-run Frozen `ladder` (`N=80`) + `hard` (`N=74`) on Patched Router** | Reflect the `yes_no_vote` StrategyQA fix, `T_safe=0.20` MCQ guardrail, and `gsm_20` plausibility fix cleanly on one unified commit (`ladder_v3` target $\ge 70/80$). | `python -m evaluation.hard_eval collect --set ladder --tag v3` followed by `compare --set ladder --tags raw v2 v3` |
| **5** | **Cross-Model Generalization on Same `v6+` Config (`llama3.2:3b` on GSM8K `N=100` + TQA `N=100`)** | Eliminate Phase-1 (`llama2:7b` CoVe) vs. Phase-2 (`qwen2.5:3b` evidence-gated) version confounding under identical hardware and code. | Start API with `DID_OLLAMA_MODEL=llama3.2:3b`, run `--generator llama3.2:3b --datasets gsm8k truthfulqa --n 100 --judge-model llama3.1:8b` |

*(Optional for journal extension: run `hard_eval.py` `--set math500` ($N=500$) and `--set jeebench` ($N=515$), both already staged in [MANIFEST.json](file:///d:/Coding/Project/LLM-Hallucination/data/eval_sets/full/MANIFEST.json).)*

---

## 4. Verification & Paper Regeneration Workflow

After applying Section 2 fixes and running Section 3 experiments:
1. Run `pytest tests/` to confirm all unit tests for `answer_utils`, `program_verifier`, `nli_verifier`, `semantic_entropy`, and `router` pass after edits.
2. Point [analyze_stored_results.py](file:///d:/Coding/Project/LLM-Hallucination/paper/experiments/analyze_stored_results.py) at the new `evaluation/results/` output folders to regenerate [paper_metrics.json](file:///d:/Coding/Project/LLM-Hallucination/paper/experiments/paper_metrics.json).
3. Regenerate all 5 figures via `.venv\Scripts\python.exe paper\experiments\make_paper_figures.py`.
4. Update Tables II–V and Sections IV–VI in [manuscript.md](file:///d:/Coding/Project/LLM-Hallucination/paper/build/manuscript.md), rebuild [Scopus_Manuscript.docx](file:///d:/Coding/Project/LLM-Hallucination/paper/build/Scopus_Manuscript.docx) with [build_paper_docx.py](file:///d:/Coding/Project/LLM-Hallucination/paper/build/build_paper_docx.py), re-export [Scopus_Manuscript.pdf](file:///d:/Coding/Project/LLM-Hallucination/paper/build/Scopus_Manuscript.pdf), and confirm `11/11 PASS` via [verify_paper.py](file:///d:/Coding/Project/LLM-Hallucination/paper/build/verify_paper.py).

---

## 5. Status after Step A (2026-12-07)

Step A is done: [offline_ablations.py](experiments/offline_ablations.py) replays the stored traces (no model calls) and writes [offline_ablations.json](experiments/offline_ablations.json). The replay reproduces the logged outcome exactly: 32/32 GSM8K v6 votes, and TruthfulQA v5 at −0.15 gives the logged 63/100.

### Section 2 fixes

| Item | Status | Evidence |
|---|---|---|
| P1.1 reject threshold −0.15 → −0.30 | **Done** (`config.py` and `.env`) | TruthfulQA test 63 → 65/100 (`tqa_45`, `tqa_97` no longer broken; `tqa_73` fix kept). Held-out check: dev v3 28 → 29/40, dev v2 31 → 31/40. Any value from −0.20 to −0.35 gives the same test result. |
| P1.1 "≥ 2 contradicting domains" rule | **Not done** | No effect at any threshold: every v5 break had 3–5 distinct domains against it. |
| P1.2 Wikipedia evidence | **Done, claim searches only**; default on | When Wikipedia finds articles for a claim, open-web results are skipped. Question searches don't use it (they find the wrong article), so time-sensitive answers still use the web. Not yet measured live. |
| P1.3 hedge guard in `_EDIT_SYSTEM` | **Done** | Prompt rule; needs a live run. |
| *(found while doing P1)* evidence shown for a rejected claim | **Fixed** | `premise_used` was the most *supporting* passage, so the editor was told "contradicted by" a passage that supported the claim (55 of 57 rejected claims on v5). Now it is the most contradicting one. |
| P2.1 strict threshold for MCQ / yes-no | **Done** (`t_safe_structured = 0.2`) | 8 ladder/hard items took the fast path at H_sem = 0.311: 4 drafts wrong (`log-62`, `for-53`, `for-21`, `q10`), 4 right. These now go to the vote. |
| P2.2 1-sentence clustering window | **Done** (`se_cluster_sentences = 1`, 200 characters) | Can't be replayed: the Layer 1 samples are not stored. |
| P3.1 integer filter | **Narrowed, not relaxed** | The diagnosis of `gsm_20` in §2 is wrong. Its 5 programs returned 15.67 (gold 15) and the filter rightly rejected them. It broke because 5 samples said 15.67 against 4 for 15; without the filter, the programs would have added weight to 15.67. Across v6 the filter rejected 19 programs on 6 items, and none was right. Now it only exempts questions that ask for an average, rate or percentage (`gsm_75`); outcome unchanged. |
| P3.2 top-2 pairwise tie-break | **Not done** | Among votes with < 55% for the winner, the right answer was in the top two for only 2 wrong items (GSM8K 1, ladder 1, hard 0). 15 right winners would be exposed to the check. |

### Step A findings that change the paper's claims

- **Programs change no Layer 3 outcome.** Samples-only self-consistency (w_prog = 0) gets the same items right as the hybrid vote (w_prog = 0.5): GSM8K v6 22/32, ladder 13/16 and hard set 36/39 voted maths items. `gsm_99` (58 ×9 vs 40 ×8) was decided by the samples, not by the programs. The Layer 3 gain should be attributed to adaptive self-consistency. Run B3 live anyway, because the programs could have changed how many samples were drawn.
- The threshold was chosen after looking at the test items, so report it as tuned post hoc. The dev v2/v3 replay is the held-out support.
- The remaining TruthfulQA breaks (`tqa_21`, `tqa_30`, S ≈ −0.80) are not threshold problems. B2, with Wikipedia-first claim evidence, is the test for them.

---

## 6. Live results after Step A (v7, 2026-12-07)

Run with the Step A code on `qwen2.5:3b` (judge `llama3.1:8b`); outputs in `evaluation/results/test_qwen3b_v7/` and `hard_sets_and_ladder/*_v3*`. The manuscript, Tables II–V and Figs. 2–5 now report these as the final configuration, with v5/v6 as the earlier one.

| Suite | v7 (framework vs its own drafts) | Earlier |
|---|---|---|
| GSM8K test 0–99 | 83 → 89 (+7/−1, p = 0.070) | v6 84 → 88 (+5/−1, p = 0.22) |
| Hard Sets | 60 → 65/74 (+5/−0, p = 0.063) | 61 → 65 (+5/−1) |
| Difficulty Ladder | 58 → 65/80 (+8/−1, **p = 0.039**) | v2 61 → 66 (+7/−2, p = 0.18) |
| Pooled reasoning, N = 254 | 79.1 → 86.2 % (**+20/−2, p = 0.0001**) | — |
| TruthfulQA test 0–99 | 68 → 68 (+4/−4) | v5 66 → 63 (+1/−4) |
| Layer 1 AUROC, GSM8K / TQA | 0.916 / 0.566 | 0.862 / 0.545 |

What this settles and what it doesn't:

- **The §1 "underpowered" objection is partly answered**: the pooled reasoning result is significant. Single suites are still not, and these items were all seen during development, so a fresh held-out set (B1, GSM8K N ≥ 400) is still the most valuable next run.
- **TruthfulQA regression removed, no gain.** The v5 breaks (`tqa_21`, `tqa_30`, `tqa_45`, `tqa_97`) are gone, but four new ones appeared (`tqa_7`, `tqa_53`, `tqa_61`, `tqa_68`). Wikipedia-first evidence leaves most claims neutral (entailed 133 → 30). Several settings changed at once, so the paper cannot attribute this to one fix.
- **P2.1 closed the 0.311 leak, but not the targets.** `log-62`, `for-53`, `q10` (and `q08`) are now unanimous wrong (H = 0). All 7 remaining fast-path misses are unanimous; a non-sampling check is needed.
- **Programs matter a little in v7**: they decided `gsm_44` and `gsm_51` (+7/−1 vs +6/−2 without them). §5's "programs change no outcome" holds for v6, ladder and hard only.
- **Still open from §3**: B1 (GSM8K N ≥ 400), B3 (compute-matched self-consistency and naive-RAG rows), B5 (second 3B model), and full TruthfulQA N = 817.

---

## 7. Code for the reviewer items (2026-12-07, v8)

| §-ref | Item | Status |
|---|---|---|
| B3 | Compute-matched self-consistency baseline | **Code done**: `/api/v1/query/self_consistency` (draft + 12 samples, majority). Same token cost as the framework on GSM8K (4,881 vs 4,768 per question). Overnight run on GSM8K 0–99. |
| B3 | Triage ablation | **Code done**: `/api/v1/query/no_fast_path` (8,843 tokens per GSM8K question). Overnight run on GSM8K 0–99. |
| B1 | Fresh held-out test set | **No code needed**: GSM8K 100–299 overnight (items never used in development). |
| new | Unanimous wrong verdicts (all 7 v3 fast-path misses) | **Code done**: `verdict_checker.py`. Rule chosen on 20 development yes/no questions (majority of 3 look-ups; all-agree fixed none). Held-out test: 100 StrategyQA questions not on the ladder (`strategyqa_heldout.jsonl`). Hard v4 / ladder v4 include the development items, so report the check's effect from the held-out set. |
| — | Human labels | **Script done**: `evaluation/human_labels.py`; the sheet needs ~2 h of labelling by a person. |
| B5 | Second 3B model | Not started: needs `ollama pull llama3.2:3b` (2 GB download). |
| P1 | Layer 2 claim coverage | Not started; TruthfulQA stays a documented negative result unless this is done. |

Overnight: `bash evaluation/run_overnight.sh` (see the script header for the order and times).

## 8. Results of the v8 runs and the second model (2026-12-09)

| §-ref | Item | Result |
|---|---|---|
| B1 | Held-out test | **Done**: GSM8K 100–299, qwen2.5:3b 84.0 → 91.0% (+15/−1, p = 0.0005). |
| B5 | Second model family | **Done**: llama3.2:3b in every layer, thresholds unchanged. GSM8K held-out 77.0 → 87.0% (+22/−2), Hard +9/−1, Ladder +9/−3; pooled +40/−6 (p = 3.1e-7). |
| B3 | Self-consistency / no fast path | **Done**: 87% / 87% vs framework 89% on GSM8K 0–99 (not significant); framework 20% faster than SC, 6.8× faster than no fast path. |
| new | Non-adversarial factual QA | **Done**: PopQA, qwen +9/−0, llama +12/−0 (pooled p = 9.5e-7). Layer 2's first positive result. |
| new | Naive RAG on TruthfulQA | **Done**: 67% vs framework 66%; triage adds nothing on TruthfulQA. |
| new | Verdict check held-out test | **Mixed**: StrategyQA qwen +7/−2, llama +6/−10; TruthfulQA −2 (tqa_31). Reported as a limitation. |
| — | Human labels | Open: `tqa_v7_sheet.csv` needs ~2 h of labelling by a person. |
| P1 | Layer 2 claim coverage | Open; TruthfulQA stays flat for both models. |

The paper (`paper/build/`) now reports v8 as the final configuration, with llama3.2:3b and PopQA in Table II and the baselines and verdict check in Table IV.
