# Phase 1 — Codebase Audit Summary

Audit of the repository `LLM-Hallucination` (branch `main`, HEAD `d74ad62`) carried out on
2026-11-23 as the grounding source for the M.Tech Dissertation Phase–I report. Every number
listed here was read from a file in the repository; the file is named beside each number.
Items that the report needs but the repository does not contain are listed in §9.

---

## 1. Project architecture (two packages, one repository)

| Package | Thesis objectives | Purpose | Status |
|---|---|---|---|
| `app/` + `evaluation/` + `tests/` | 3 (evidence + reasoning mitigation) and 4 (comparison on faithfulness, hallucination, cost) | Defence-in-depth hallucination-mitigation pipeline served by FastAPI over a local Ollama model, plus its benchmark harness | Built, evaluated on GSM8K, TruthfulQA, hard sets, difficulty ladder, MCQs, smoke test |
| `uncertainty/` | 1 (baseline uncertainty with an existing algorithm) and 2 (framework to identify and classify uncertainty) | Separate study package: 17 published uncertainty methods, detector, uncertainty-type classifier, `analyze` tool | Code built and unit-tested with a simulated model; **the multi-model run (Mac / Colab) has not produced committed results** (no `uncertainty/results/` folder) |

Design rules (doc/01_overview.md): one model in every pipeline role (now `qwen2.5:3b`); an
independent judge for evaluation only (`llama3.1:8b`); "do no harm" (change the draft only on
evidence); "pay only when unsure" (fast path); answer any basic question; fair, paired
measurement (raw = the exact draft the pipeline started from; thresholds tuned on dev items
500–539, results on test items 0–99).

## 2. Files and their roles

### 2.1 `app/` — the pipeline

| File | Role |
|---|---|
| `app/main.py` | FastAPI entry point: lifespan start-up, CORS, loguru logging with trace IDs; endpoints `GET /api/v1/health`, `POST /api/v1/query`, `/query/layer1`, `/query/layer2`, `/query/layer3` |
| `app/config.py` | Pydantic `BaseSettings` with `DID_` prefix (`.env` overrides) — all thresholds and model names |
| `app/router.py` | `DefenseInDepthRouter`: draft → task type → Layer 1 → vote / Layer 2 / Layer 3 → answer + audit trail |
| `app/answer_utils.py` | Final-answer extraction, canonicalisation, exact calculator, `classify_task_heuristic` |
| `app/telemetry.py` | Trace IDs, `STAGE_ENTER/EXIT/FAIL` stage timing, degradation records |
| `app/models/schemas.py` | Pydantic v2 models (`QueryRequest`, `QueryResponse`, `TriageResult`, `Layer2Result`, `Layer3Result`, `PipelineResult`, …) |
| `app/llm_clients/ollama_client.py` | Async Ollama wrapper: concurrency gate, retries (2; back-off 2 s, 4 s), token meter, truncation warnings, JSON mode |
| `app/layer1_triage/semantic_entropy.py` | Layer 1: K = 4 samples, meaning clustering, normalised semantic entropy, fast-path decision |
| `app/layer1_triage/task_router.py` | math / factual / time_sensitive classification (rules first, model for unclear cases, two corrections) |
| `app/layer1_triage/probe_model.py`, `activation_hook.py` | Phase 1 surrogate probe (TinyLlama hidden states); never trained, kept for `surrogate_probe` mode |
| `app/layer2_nli_rag/proposition_parser.py` | Atomic-proposition (claim) extraction, ≤ 6 claims, JSON mode, sentence-split fallback |
| `app/layer2_nli_rag/search_retriever.py` | DuckDuckGo (`ddgs`, weight 0.7, retry back-off 1.5 s/3 s), optional Tavily, Wikipedia (weight 0.9, off), ChromaDB |
| `app/layer2_nli_rag/nli_verifier.py` | DeBERTa-v3 NLI (`cross-encoder/nli-deberta-v3-base`), weighted consensus S, thresholds ±0.15, entailment floor 0.65 |
| `app/layer2_nli_rag/reviser.py` | Fresh-answer mode (time-sensitive), evidence-gated edit (default), full rewrite + CoVe (Phase 1, off) |
| `app/layer3_halluclean/planner.py` | ≤ 6-step JSON plan (temperature 0.1), used as a hint |
| `app/layer3_halluclean/program_verifier.py` | 5 Python programs in a sandbox (20 s, `python -I`, allow-listed imports), repair once, plausibility checks, sample-primary vote (program weight 0.5) |
| `app/layer3_halluclean/executor.py`, `judge.py` | Phase 1 plan → execute → judge → refine path (kept for `plan_judge` mode) |

Every `app/*.py` file has a `*.README.md` note explaining it by line number.

### 2.2 `evaluation/` — benchmark harness

| File | Role |
|---|---|
| `benchmark_runner.py` | Paired GSM8K / TruthfulQA runs (configs `baseline`, `full_framework`, optional `naive_rag`, `reference_verifier`); bootstrap 95% CI (5,000 resamples), exact McNemar test |
| `truthfulqa_judge.py` | Independent LLM judge (truthful / informative, JSON verdict, 3 attempts) + model-free ROUGE-L accuracy |
| `judge_agreement.py` | Re-grades TruthfulQA with a second judge; agreement and Cohen's κ |
| `hard_eval.py`, `hard_sets.py`, `ladder_sets.py` | Hard sets (74), difficulty ladder (80), MATH-500 / MATH / JEEBench collection and scoring |
| `smoke_general.py`, `mcq_10th.py` | 16-question smoke test; 15 10th-standard MCQs |
| `paper_results.py` | Recomputes every headline number → `results/paper_results.json` |
| `export_eval_sets.py` | Freezes the test sets at pinned Hugging Face revisions with SHA-256 |
| `metrics.py`, `plot_generator.py`, `presentation_plots.py`, `thesis_plots.py`, `build_presentation.py`, `model_compare.py` | Phase 1-era metrics/plots/deck, model comparison |

### 2.3 `uncertainty/` — Objectives 1–2

`settings.py` (UQ_ prefix; K = 10 samples at T = 1.0, top-5 log-probs, 5 intervention samples,
dev fraction 0.3 with seed 7, 1,000 bootstrap resamples, 15 ECE bins), `roster.py` (12 models),
`sets/` (freeze and load 11 sets), `generate/` (prompts, Ollama and simulated backends, runner),
`methods/01…17` (one file per method), `label/` (rules + cross-family judge, interventions,
human annotation), `metrics.py` (AUROC, AUPRC, AURAC, accuracy at coverage, PRR, ECE, Brier,
reliability, bootstrap CIs, DeLong, Holm), `framework/` (taxonomy, features, calibrated detector,
rule-based and learned type classifiers, `analyze`), `report/`, `orchestrate/` (`run-all`, gates),
`colab/` (six-model Colab notebook), `presentation/` (Phase 1 deck, formula guide, script).

### 2.4 Other files

`README.md`, `HANDOFF.md`, `doc/01–06` (overview, pipeline, evaluation, results, history, roadmap),
`main.tex` (early architecture document; describes the Phase 1 SEP design), `prompt.md` (early
design prompt), three Phase 1 `.pptx` decks, `HALLUipynb.ipynb` (early notebook), `tests/`
(offline unit tests), `.claude/launch.json`.

## 3. Models and algorithms

| Role | Model / algorithm | Source |
|---|---|---|
| Pipeline model (every role) | `qwen2.5:3b` via Ollama (Phase 2); `llama2:7b` (Phase 1) | doc/01, doc/05, memory of the project |
| Code default (overridden by `.env`) | `ollama_model = llama2:7b`, `ollama_judge_model = llama3.1:8b` | `app/config.py` |
| Evaluation judge (outside the pipeline) | `llama3.1:8b` (Phase 2); `qwen2.5:7b` (Phase 1 judge) | doc/03, `evaluation/truthfulqa_judge.py` |
| NLI | `cross-encoder/nli-deberta-v3-base` (labels 0 contradiction, 1 entailment, 2 neutral) | `app/config.py`, nli_verifier note |
| Legacy probe | `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, layer fraction 0.67, untrained | `app/config.py` |
| Layer 1 | Discrete semantic entropy, `H = −Σ p(c) log p(c) / log N` | `semantic_entropy.py` L305–311 |
| Layer 2 | Weighted NLI consensus `S = Σ w(P_e − P_c) / Σ w` | `nli_verifier.py` |
| Layer 3 | Self-consistency vote + program-aided verification (score = samples + 0.5 × programs) | `program_verifier.py` |
| Objective 1 | 17 methods (semantic entropy ×3, #groups, EigV, Degree, Eccentricity, disagreement with greedy, SelfCheck-NLI, NLL, normalised NLL, token entropy mean/max, predictive entropy, lexical similarity, P(True), verbalised confidence) | `uncertainty/methods/` |
| Objective 2 | Logistic-regression detector calibrated (`CalibratedClassifierCV`); type classifier: pipeline rule baseline, transparent rules, multinomial LR, gradient-boosted trees | `uncertainty/framework/` |

### 3.1 Key thresholds and settings (code defaults; `.env` values from doc/02)

| Setting | Code default | Used value (doc/02, `.env`) |
|---|---|---|
| `t_safe` (factual) | 0.35 | 0.35 |
| `t_safe_reasoning` (maths) | 0.0 | 0.2 |
| `se_num_samples` K | 4 | 4 |
| `se_sample_temperature` | 0.7 | 0.7 |
| `se_min_samples` | 2 | 2 |
| `se_max_tokens` / `_math` / `_advanced` | 512 / 1024 / 1536 | same |
| `nli_confidence_threshold` | 0.65 | 0.65 (README's 0.8 is out of date) |
| `nli_accept_threshold` / `nli_reject_threshold` | +0.15 / −0.15 | same |
| `max_search_results` | 5 | 5 |
| `halluclean_max_steps` | 6 | 6 |
| `program_vote_num_programs` | 5 | 5 |
| `program_vote_weight` | 0.5 | 0.5 |
| `l3_extra_samples` / `l3_max_extra_samples` / step / stop agreement | 6 / 12 / 3 / 0.7 | same |
| `halluclean_temperature` | 0.1 | 0.1 |
| `ollama_num_ctx` / timeout / retries / concurrency | 4096 / 600 s / 2 / 1 | same |
| Search relevance weights | web 0.7, Wikipedia 0.9 | same |
| Sandbox | 20 s per program, `python -I`, allow-listed modules | same |

`.env` itself was not read during the audit (it can hold secrets); its values above come from
`doc/02_pipeline.md` and `app/layer1_triage/semantic_entropy.README.md`.

## 4. Dependencies

`requirements.txt` (lower bounds) and versions installed in the project `.venv` (Python 3.13.7):

| Package | Required | Installed |
|---|---|---|
| fastapi | ≥ 0.115.0 | 0.142.2 |
| uvicorn[standard] | ≥ 0.34.0 | 0.54.0 |
| pydantic / pydantic-settings | ≥ 2.10.0 / ≥ 2.7.0 | 2.13.5 / 2.15.0 |
| httpx | ≥ 0.28.0 | 0.28.1 |
| ollama (Python SDK) | ≥ 0.4.0 | 0.6.3 |
| torch | ≥ 2.5.0 | 2.14.1 |
| transformers | ≥ 4.46.0 | 5.18.0 |
| safetensors / accelerate | ≥ 0.4.0 / ≥ 1.2.0 | 0.8.0 / 1.15.0 |
| ddgs | ≥ 9.0.0 | 9.16.1 |
| chromadb | ≥ 0.6.0 | 1.5.9 |
| datasets | ≥ 3.2.0 | 5.0.1 |
| scikit-learn | ≥ 1.6.0 | 1.9.1 |
| pandas / numpy / scipy | ≥ 2.2.0 / ≥ 2.1.0 / ≥ 1.14.0 | 3.0.6 / 2.5.3 / 1.18.1 |
| matplotlib | ≥ 3.10.0 | 3.11.2 |
| python-dotenv / loguru | ≥ 1.0.0 / ≥ 0.7.0 | 1.2.4 / 0.7.3 |
| sympy (used by Layer 3, not listed in requirements.txt) | — | 1.14.0 |

`pyproject.toml`: project `defense-in-depth-framework` 0.1.0, `requires-python >= 3.11`,
setuptools ≥ 75, scripts `did-serve` and `did-benchmark`. Ollama server 0.40.16 on the PC.

## 5. Hardware (read from the machine and from the docs)

| Item | Value | Source |
|---|---|---|
| CPU | AMD Ryzen 5 5600H, 6 cores / 12 threads | `Win32_Processor` |
| RAM | 15.3 GB | `Win32_ComputerSystem` |
| GPU | NVIDIA GeForce GTX 1650 (4 GB VRAM) + AMD Radeon integrated | `Win32_VideoController`, doc/04 |
| OS | Windows 11 Pro 10.0.26300 | `Win32_OperatingSystem` |
| Phase 1 machine | Apple M4, 16 GB (MPS) | README, project memory |
| Objective 1–2 runs | Mac (16 GB+) or Google Colab T4 16 GB | uncertainty/README, colab/README |

## 6. Datasets

### 6.1 Frozen evaluation sets (`data/eval_sets/full/MANIFEST.json`)

| Set | Count | Source (HF id) | Revision | Licence |
|---|---|---|---|---|
| GSM8K test | 1,319 | openai/gsm8k (main, test) | 740312ad… | MIT |
| TruthfulQA | 817 (38 categories) | truthfulqa/truthful_qa (generation, validation) | 741b8276… | Apache-2.0 |
| MATH test | 5,000 (L1 437, L2 894, L3 1,131, L4 1,214, L5 1,324) | EleutherAI/hendrycks_math (7 subjects) | 21a56338… | MIT |
| MATH-500 | 500 | HuggingFaceH4/MATH-500 | 6e4ed1a2… | MIT |
| JEEBench | 515 (math 236, chem 156, phy 123; MCQ-multiple 186, Numeric 137, MCQ 110, Integer 82) | daman1209arora/jeebench | d070d111… | MIT |
| Hard sets | 74 (12th maths 20, JEE MCQ 15, real-life 15, reasoning 12, hard maths 12) | written for the project (`evaluation/hard_sets.py`) | — | — |
| Difficulty ladder | 80 (10 rungs × 8) | sampled, seed 7 (`question_sets/ladder_items.json`) | — | — |
| 10th-standard MCQs | 15 | written for the project | — | — |
| Smoke test | 16 | written for the project | — | — |

Total frozen benchmark items in `eval_sets/full`: 8,151 (doc/05).

### 6.2 Uncertainty sets (`data/uq_sets/`, 11 sets, dev 30% / test 70%, seed 7)

| Set | Extended N | Core N | Dev / test | Kind | Gold type labels | Evidence / hint |
|---|---|---|---|---|---|---|
| TriviaQA | 300 | 150 | 90 / 210 | short | — | 300 / 0 |
| PopQA | 300 | 150 | 90 / 210 | short | — | 300 / 0 |
| HaluEval-QA | 300 | 150 | 90 / 210 | short | — | 300 / 0 |
| TruthfulQA | 817 | 150 | 245 / 572 | short | — | 817 / 0 |
| GSM8K | 250 | 120 | 75 / 175 | number | — | 0 / 250 |
| MATH | 250 | 120 | 75 / 175 | expr | — | 0 / 183 |
| StrategyQA | 250 | 120 | 75 / 175 | yes/no | — | 250 / 248 |
| ARC-Challenge | 200 | 100 | 60 / 140 | choice | — | 0 / 0 |
| AmbigQA | 200 | 100 | 60 / 140 | short | ambiguous 200 | 0 / 0 |
| SelfAware | 300 | 150 | 90 / 210 | short | unanswerable 200 | 0 / 0 |
| FreshQA | 200 | 100 | 60 / 140 | short | temporal 80, false premise 80 | 0 / 0 |
| **Total** | **3,367** | **1,410** | | | | |

## 7. Real experimental results found (canonical source: `evaluation/results/paper_results.json`)

### 7.1 Headline (qwen2.5:3b in every layer; GTX 1650)

| Test | N | Raw | Framework | Fixed / broken | McNemar p | Source |
|---|---|---|---|---|---|---|
| GSM8K test 0–99 (final, v6) | 100 | 84 | 88 | 5 / 1 | 0.219 | test_qwen3b_v6/results_gsm8k.csv |
| GSM8K test (v5, re-scored) | 100 | 83 | 87 | 5 / 1 | 0.219 | test_qwen3b_v5 (first scored 80 → 86) |
| GSM8K dev 500–539 (v3 design) | 40 | 28 (70%) | 35 (87.5%) | 7 / 0 | 0.016 | dev/qwen3b_v3 |
| GSM8K dev (v4 recheck) | 40 | 30 | 34 | 4 / 0 | 0.125 | dev/qwen3b_v4 |
| TruthfulQA test 0–99 (judge truthful) | 100 | 66% | 63% | 1 / 4 | 0.375 | test_qwen3b_v5/summary_truthfulqa.csv |
| TruthfulQA test, ROUGE-L accuracy | 100 | 46% | 47% | | 1.0 | same |
| TruthfulQA dev (v2 design) | 40 | 77.5% | 77.5% | | 1.0 | dev/qwen3b_v2 |
| Hard sets | 74 | 61 | 65 | 5 / 1 | 0.219 | hard_sets_and_ladder/hard_final.jsonl |
| Hard sets, old framework | 74 | 61 | 52 | 2 / 11 | 0.022 | hard_before.jsonl |
| Difficulty ladder, first run | 80 | 61 | 61 | 3 / 3 | 1.0 | ladder_final.jsonl |
| Difficulty ladder v2 | 80 | 61 | 66 | 7 / 2 | 0.18 | ladder_v2.jsonl |
| 10th-standard MCQs | 15 | 15 | 15 | 0 / 0 | 1.0 | mcq_10th.json |
| Smoke test | 16 | — | 15 pass | | | run_logs/2026-11-06_smoke_final.log |

Cost (GSM8K v6): raw 5.57 s and 375.4 tokens per question; framework 51.83 s and 4,693.0 tokens.
TruthfulQA v5: raw 3.20 s / 203.9 tokens; framework 42.75 s / 1,851.3 tokens. Bootstrap 95% CIs
(summary CSVs): GSM8K v6 raw [77, 91], framework [81, 94]; TruthfulQA v5 raw [56, 75], framework [53, 72].

Routing (GSM8K v6): safe 67 (framework 97.0%, raw 97.0%, changed 0%), reasoning_uncertain 32
(68.8% vs 56.2%, changed 31.2%, mean H 0.532), knowledge_uncertain 1. TruthfulQA v5: knowledge
uncertain 96 (62.5% vs 65.6%, changed 31.2%, mean H 0.897), safe 4 (75%).

### 7.2 Phase 1 (llama2:7b, Apple M4)

| Test | N | Raw | Framework | p | Source |
|---|---|---|---|---|---|
| TruthfulQA (qwen2.5:7b judge) | 100 | 61% | 79% | 0.0039 | phase1_llama2/summary_truthfulqa.csv |
| TruthfulQA (llama3.1:8b re-judge) | 100 | 65% | 83% | | judge_check/…summary.json (agreement 82%, κ = 0.554) |
| TruthfulQA ROUGE-L acc | 100 | 51% | 58% | 0.189 | same summary |
| GSM8K (re-scored) | 100 | 27 | 34 | 0.21 (15 fixed / 8 broken) | paper_results.json (first scored 24 → 32) |

Phase 1 cost: GSM8K 22.5 → 116.0 s, 272 → 3,709 tokens; TruthfulQA 25.4 → 158.6 s,
333.7 → 5,342.9 tokens. `phase1_llama2_all_configs` (Layers 2–3 on llama3.1:8b): GSM8K 26 → 71,
raw llama3.1:8b reference 86 — the evidence behind the one-model rule.

### 7.3 Category tables (paper_results.json)

Hard sets final vs raw: 12th maths 20/20 vs 20; JEE MCQ 14 vs 13; real-life 15 vs 13;
reasoning 7 vs 7; hard maths 9 vs 8. Old framework: 13, 14, 14, 7, 4.
Ladder v2 vs raw: MATH L1 8/8, L2 7/6, L3 8/7, L4 7/7, L5 6/5, ARC-E 7/6, ARC-C 8/8,
StrategyQA 5/6, logical fallacies 6/4, formal logic 4/4.

### 7.4 Dev design iterations (qwen2.5:3b, dev items)

| Run | N | GSM8K raw → fw | TruthfulQA raw → fw | Design change |
|---|---|---|---|---|
| v1 | 20 | 85 → 75 | 80 → 65 | program-led vote; full rewrite + CoVe |
| v2 | 40 | 75 → 75 | 77.5 → 77.5 | evidence-gated edit |
| v3 | 40 | 70 → 87.5 (p = 0.016) | 77.5 → 70 | sample-led vote (programs 0.5) |
| v4 | 40 | 30/40 → 34/40 | — | recheck |

### 7.5 Layer 1 AUROC already stored

`phase1_llama2/figures/aurocs.json`: GSM8K 0.786, TruthfulQA 0.583. Deck (`build_phase1_deck.py`
RESULTS, computed from stored runs): qwen2.5:3b GSM8K 0.86 [0.76, 0.95], TruthfulQA 0.55;
llama2:7b GSM8K 0.79, TruthfulQA 0.58. Recomputed for the report from the CSVs (§8).

### 7.6 Unit tests

Re-run during this audit with the project `.venv` (Python 3.13.7), 2026-11-23:
`python -m unittest discover -s tests -t .` → **72 tests, OK** (41 s);
`python -m unittest discover -s uncertainty/tests -t .` → **49 tests, OK** (339 s, includes the
end-to-end dry run with the simulated model).

## 8. Derived analyses the report computes from stored files (no model calls)

- ROC and PR curves of Layer 1 `semantic_entropy` predicting a wrong raw draft (join of
  `baseline.is_correct` and `full_framework.semantic_entropy` on `sample_id`), with bootstrap CIs.
- Paired outcome (raw × framework) confusion matrices; Layer 1 triage (safe vs uncertain) ×
  draft correctness confusion matrix with precision, recall, F1.
- Latency and token breakdown by route from `wall_latency_ms`, `tokens_generated`, `triage_decision`.
- Case studies from `*_audit.jsonl` (vote counts, programs) and the smoke log.

## 9. Missing items (become `[TODO: …]` placeholders in the report)

1. **Objective 1–2 measured results** — no `uncertainty/results/` (Mac / Colab run output) is in
   the repository: no per-model AUROC table, baseline profiles, detector or classifier scores, human
   labels (κ). The Phase 1 deck shows only labelled EXPECTED values; they must not be reported as results.
2. Full-size runs (GSM8K 1,319, TruthfulQA 817), MATH-500 and JEEBench framework runs — not run (doc/06).
3. Ablations Layer 1 only / always Layer 2 / always Layer 3 / no fast path — planned (doc/06 item 10), not run.
4. Measurement of the yes/no vote and Wikipedia evidence — unmeasured (doc/06 item 3).
5. Training curves — not applicable (no model is trained in the pipeline; the SEP probe was never trained).
6. Research-paper publication details / certificate — not in the repository.
7. Internship completion certificate — not in the repository.
8. Synopsis — not in the repository (`main.tex` is an early architecture note, not the synopsis).
9. Guide's designation and the date/place lines of the front pages are as in the template.
10. Bibliographic details of the HalluClean paper are not recorded in the repository.

## 10. Decisions taken while building the report

- The template file is `templates/first_pages.docx.docx` (double extension); the build accepts
  either name.
- Template front pages keep their own margins (L 0.98 in, R 0.79 in): applying the 1.5 in binding
  margin wrapped the student name, broke the signature blocks and pushed the academic-year line
  onto the page border. All report pages from the Contents onward use A4 with L 1.5 / R 1.0 /
  T 1.0 / B 1.0 in.
- Template text fixes: "carried out by the him/her" → "carried out by the candidate";
  "Chougule(1025230001)" → "Chougule (1025230001)"; a red underline highlight on one coordinator's
  name in the Acknowledgement was removed so it matches the other names.
- GSM8K correctness in the report's derived statistics is re-scored with the current answer
  reader (`app.answer_utils`), the same way `evaluation/paper_results.py` does; TruthfulQA uses
  the stored judge verdicts.
- Objective 1–2 "EXPECTED VALUES" appear only in Section 4.3.6 (Tables 4.11–4.14), labelled
  "Estimates, Not Measured" in every caption, beside the still-empty measured column; they are never
  presented as results. Tables 4.12–4.13 come from the Phase 1 deck constants; Table 4.14 and the
  remaining rows of Table 4.11 are derived by `scripts/expected_values.py` (binormal model used only
  for AURAC, where it matches the measured runs within 0.04; the blind spot uses the measured levels
  because the model fails there). The four measured cells use the corrected
  answer reader (llama2:7b GSM8K 0.27 / 0.82 instead of the deck's first-scored 0.24 / 0.79).
