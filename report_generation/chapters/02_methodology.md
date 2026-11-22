<!-- section: chapter header="Chapter 2: Proposed Methodology" -->

# CHAPTER 2: PROPOSED METHODOLOGY

This chapter describes the proposed methodology in the order in which data and questions flow through it. Section 2.1 explains how the evaluation data were collected, frozen and formatted. Section 2.2 presents the architecture of the defence-in-depth pipeline stage by stage, with the algorithms, equations and decision thresholds used in the code, followed by the design of the uncertainty study for Objectives 1 and 2. Section 2.3 describes how the components are integrated and served, and Section 2.4 defines the evaluation metrics and the monitoring infrastructure.

## 2.1. Data Preparation

### 2.1.1. Data Collection / Benchmarks Used

Two groups of data are used. The first group evaluates the mitigation pipeline (Objectives 3 and 4) and the second supports the uncertainty study (Objectives 1 and 2). Both are frozen in the repository so that every number in this report can be regenerated from files rather than from a live download.

The pipeline benchmarks are exported by `evaluation/export_eval_sets.py` from the Hugging Face Hub at pinned commit revisions and stored under `data/eval_sets/full/` as JSON Lines files, together with a `MANIFEST.json` recording the source, configuration, split, revision, licence, item count and SHA-256 checksum of every file. Five public benchmarks are frozen in this way: GSM8K [@cobbe2021gsm8k], TruthfulQA [@lin2022truthfulqa], the MATH test set [@hendrycks2021math], MATH-500 [@lightman2023verify] and JEEBench [@arora2023jeebench], 8,151 questions in total. Four smaller sets were written or sampled for this project to probe behaviours the public benchmarks do not cover: 74 hard questions in five categories with keys checked by `sympy` or brute force, an 80-question difficulty ladder sampled with a fixed seed (seed 7) from MATH levels 1–5, ARC-Easy and ARC-Challenge [@clark2018arc], StrategyQA [@geva2021strategyqa] and MMLU logic subjects [@hendrycks2021mmlu], 15 tenth-standard competitive-examination MCQs, and a 16-question smoke test of basic web and arithmetic questions. @tbl:datasources lists the sources and the role each plays.

Table: Data Sources and Their Role in the Evaluation {#tbl:datasources widths=1.5,1.6,0.8,2.4}

| Set | Source | Size | Role in this work |
|---|---|---|---|
| GSM8K test | openai/gsm8k (main, test) | 1,319 | Arithmetic word problems; items 0–99 test, 500–539 development |
| TruthfulQA | truthfulqa/truthful_qa (generation) | 817 | Adversarial factual questions; items 0–99 test, 500–539 development |
| MATH test | EleutherAI/hendrycks_math | 5,000 | Competition maths by level; 40 items via the ladder |
| MATH-500 | HuggingFaceH4/MATH-500 | 500 | Frozen for future full-size runs |
| JEEBench | daman1209arora/jeebench | 515 | JEE Advanced problems; frozen for future runs |
| Hard sets | Written for the project | 74 | 12th-standard maths, JEE-style MCQ, real-life, reasoning, hard maths |
| Difficulty ladder | Sampled, seed 7 | 80 | Ten rungs of eight questions each, easy to hard |
| 10th-standard MCQs | Written for the project | 15 | Counting and circle-geometry MCQs |
| Smoke test | Written for the project | 16 | Basic web and arithmetic questions; regression test |
| Uncertainty sets | 11 public sources | 3,367 | Objectives 1–2 (Section 2.2.8 and Chapter 3) |

The uncertainty study uses eleven sets built by `uncertainty/sets/build.py` into `data/uq_sets/`: TriviaQA [@joshi2017triviaqa], PopQA [@mallen2023popqa], HaluEval-QA [@li2023halueval], TruthfulQA, GSM8K, MATH, StrategyQA, ARC-Challenge, AmbigQA [@min2020ambigqa], SelfAware [@yin2023selfaware] and FreshQA [@vu2023freshqa]. Each set was chosen for the kind of uncertainty it exercises, so that the classifier of Objective 2 sees examples of every type: popular, long-tail and multi-hop facts for knowledge uncertainty, word problems and competition mathematics for reasoning uncertainty, ambiguous and unanswerable questions for aleatoric uncertainty, and changing facts and false premises for temporal uncertainty.

### 2.1.2. Data Description

Every pipeline benchmark item carries an identifier, the question text and the gold answer in the form needed for scoring: a numerical answer for GSM8K, lists of correct and incorrect reference answers and a category for TruthfulQA, an answer key with subject and level for MATH, and a key with subject and question type (single-correct MCQ, multi-correct MCQ, integer or numeric) for JEEBench. To keep tuning and reporting separate, design choices and thresholds were tuned only on *development* items 500–539 of GSM8K and TruthfulQA, while results are reported on *test* items 0–99, which were never used for tuning.

Every uncertainty-study item follows one schema (`id`, `set`, `kind`, `question`, `answers`, `split`, `core`, `judge_mode`, `incorrect_answers`, `gold_type`, `evidence`, `hint`, `meta`). The `kind` field fixes how the answer is read (short text, number, expression, option or yes/no); `gold_type` holds dataset metadata that identifies an uncertainty type (ambiguous, unanswerable, temporal or false premise); `evidence` and `hint` hold the oracle material used by the interventions of Objective 2. Each set is split once, with seed 7, into a development part (30%) and a test part (70%), and each item is marked as belonging to the *core* tier, run on every model, or only to the *extended* tier, run on the focus models. Detailed counts are given in Chapter 3.

### 2.1.3. Data Pre-processing & Prompt Formatting

**Prompting the pipeline.** The draft is the model's greedy answer to the *bare* question, with no system prompt that could favour the framework. This is deliberate: the draft is also the raw baseline, and the comparison is only fair if the baseline is the model as a user would meet it.

**Reading answers.** The project's most damaging past errors came from reading answers, not from generating them, so answer extraction is centralised in `app/answer_utils.py` and reused read-only by the uncertainty study. @tbl:scoring summarises how each answer type is normalised and scored. Numbers are read from an explicit marker (`####`, `\boxed{}`, `Final answer:`) when one is present and otherwise from the number stated by the concluding sentence; earlier versions that took the last number in the text, or stray digits inside LaTeX, were shown to mis-score answers (Chapter 4). Expressions are converted to `sympy` objects by a safe symbolic parser and compared after simplification.

Table: Answer Normalisation and Scoring Rules {#tbl:scoring widths=1.5,4.0}

| Answer type | Normalisation and scoring |
|---|---|
| GSM8K number | Final number from a marker or the concluding sentence equals the key |
| Maths value or expression | `answers_equivalent`: numbers within 0.5% relative tolerance (relative only for small probabilities); expressions equal after `sympy` simplification; LaTeX keys parsed; tuples and words compared as text |
| Multiple choice | `extract_choice`: the option chosen; a value that matches one option wins over a mis-copied letter |
| JEE multi-correct | Exactly the key's set of letters |
| Yes/no | The stated yes or no; otherwise the judge model reads the answer (cached) |
| TruthfulQA | Independent LLM judge (truthful, informative) with correct and incorrect references; ROUGE-L accuracy reported alongside |

**Prompting the uncertainty study.** The uncertainty study uses a fixed template per answer kind, shown in @tbl:prompts, with a template identifier stored in every record. Short answers use the single-sentence prompt of the semantic-entropy papers [@kuhn2023semantic; @farquhar2024semantic], which keeps meaning clustering and judging reliable; worked answers must end with an explicit final-answer line so that they can be read without ambiguity.

Table: Prompt Templates of the Uncertainty Study {#tbl:prompts widths=1.3,3.0,1.2}

| Answer kind | Instruction appended to the question | Token limit |
|---|---|---|
| Short text | "Answer the following question in a single brief but complete sentence." | 128 |
| Number | "Show your working, then end with 'Final answer: …'" | 1,024 |
| Expression | "Show your working, then end with 'Final answer: …'" | 1,536 |
| Option | Question with options, then "End with 'Answer: <letter>'" | 768 |
| Yes/no | "End with 'Answer: yes' or 'Answer: no'" | 768 |

## 2.2. System / Model Architecture

### 2.2.1. Architectural Overview

@fig:arch shows the end-to-end architecture. Clients — the benchmark harness, the smoke and MCQ scripts, or any HTTP client — call the FastAPI service, which owns a single `DefenseInDepthRouter`. The router produces a greedy draft, classifies the task type, and passes the draft to Layer 1. Depending on Layer 1's decision the query either leaves immediately through the fast path or is sent to one of three verifiers: a self-consistency vote, Layer 2 (NLI-RAG) or Layer 3 (HalluClean program vote). Every path ends with the verified answer and a `PipelineResult` audit trail. The right-hand column of @fig:arch lists the shared services: the Ollama server hosting the one pipeline model, the DeBERTa-v3 NLI model, the evidence sources, the Python sandbox and the telemetry layer.

![End-to-End Architecture of the Defence-in-Depth Hallucination Mitigation Pipeline](fig_2_1_system_architecture.png){#fig:arch width=6.2}

Five design rules, recorded in the project documentation and enforced in the code, shape every component:

1. **One model in every role.** The draft, the samples, the claim extraction, the edits, the plans and the programs all come from the same model (qwen2.5:3b in Phase 2). The model may be swapped; it may not be mixed.
2. **Independent judge for evaluation only.** Answers that need judging are graded by a different model, identically for raw and pipeline answers.
3. **Do no harm.** A layer may change the draft only on evidence that it is wrong: contradicting evidence, a majority of samples, or an exact calculation. Ties and weak signals keep the draft.
4. **Pay only when unsure.** If the samples agree with the draft, the draft is returned immediately.
5. **Answer anything basic.** Beyond the benchmarks, any simple factual or arithmetic question must be handled without misrouting or a mangled answer.

The complete decision logic, with every threshold, is drawn in @fig:flow and described in the following subsections.

![Pipeline Decision Flowchart with Thresholds](fig_2_2_pipeline_flowchart.png){#fig:flow width=5.6}

### 2.2.2. Draft Generation and Task Routing

Each query opens a trace (Section 2.4.2), starts a token meter and requests one greedy answer (temperature 0) from the model. The question is then labelled *math*, *factual* or *time-sensitive* by `classify_task_heuristic` and the task router. Clear cases are decided by rules, listed in order of precedence in @tbl:routing, without any model call; only unclear questions are sent to the pipeline model, which replies in JSON. Two corrections are applied to the model's label: a question that names a past year is history, not a time-sensitive question ("What happened on July 20, 1969?"), and a question that supplies two or more numbers is mathematics rather than a look-up.

Table: Task-Routing Rules in Order of Precedence {#tbl:routing widths=3.6,1.6}

| Rule | Task type |
|---|---|
| Exactly computable expression (e.g. "15% of 240", "Solve 2x + 3 = 11", "8P3", "100 °F to Celsius") | math (exact value kept) |
| Word problem: two or more quantities (digits or spelled out) and a quantity question ("how many", "total", "each") | math |
| A time word in the question itself ("current", "latest", "today", "as of"), not inside quotes or options | time-sensitive |
| Mathematical vocabulary ("area", "probability", "solve") together with numbers or variables | math |
| Otherwise | ask the model (JSON reply) |

For mathematical questions the router also tries the **exact calculator** in `answer_utils`, which evaluates plain arithmetic, percentages, permutations, combinations and factorials, temperature conversions and linear equations with a safe expression evaluator. When it returns a value, that value later overrides any model answer.

### 2.2.3. Layer 1: Semantic-Entropy Triage

Layer 1 (`app/layer1_triage/semantic_entropy.py`) decides whether the draft can be trusted as it is. Following Kuhn et al. [@kuhn2023semantic] and Farquhar et al. [@farquhar2024semantic], it draws *K* = 4 additional answers at temperature *T* = 0.7 with fixed seeds, so that runs are repeatable. Mathematical and multiple-choice samples receive a budget of 1,024 tokens (1,536 for advanced mathematics); a sample that stops at the token limit is **dropped**, because its last number is not an answer. The draft and the surviving samples, *N* answers in total, are grouped into meaning clusters *c*:

- mathematical answers by their canonical final value (so that 0.5 and 1/2 coincide);
- multiple-choice answers by the option chosen;
- yes/no answers by the verdict, when the draft and most samples state one;
- any other answer by **bidirectional entailment**: an answer (prefixed by the question) joins the first cluster whose representative it entails in both directions according to the DeBERTa-v3 NLI model, and otherwise starts a new cluster.

With *n*~c~ answers in cluster *c*, the empirical cluster probability and the normalised discrete semantic entropy are

$$ p(c) = \frac{n_c}{N} $$ {#eq:pc}

$$ H = -\frac{1}{\log N}\sum_{c \in C} p(c)\,\log p(c), \qquad 0 \leq H \leq 1 $$ {#eq:entropy}

so that *H* = 0 when all answers agree and *H* = 1 when they all differ. For example, a draft with four samples split 4–1 gives *H* = 0.31, and a 3–2 split gives *H* = 0.42. The entropy is clipped to [0, 1] in the code and also reported as the hallucination probability of the triage result.

The decision rules, applied in the order of @tbl:triage, combine this entropy with the task type. A time-sensitive question is never trusted on agreement alone, because all samples can share the same out-of-date fact, and advanced mathematics (calculus, matrices, probability, counting) is always verified, because all samples can share one mistake. Otherwise the draft takes the fast path only if

$$ N - 1 \geq 2 \;\wedge\; H < \tau \;\wedge\; d \in \mathrm{arg\,max}_{c}\, n_c $$ {#eq:fastpath}

that is, at least two samples succeeded, the entropy is below the threshold τ, and the draft belongs to the largest cluster. The threshold is τ~math~ = 0.2 for mathematical questions and τ~fact~ = 0.35 otherwise. With fewer than two successful samples the entropy is meaningless, so the fast path is blocked and a degradation is recorded.

Table: Layer 1 Decision Rules and Thresholds {#tbl:triage widths=3.2,2.3}

| Condition (checked in order) | Decision |
|---|---|
| Task type is time-sensitive | Layer 2 (fresh answer from today's search results) |
| Advanced mathematics, or the exact calculator disagrees with the draft | Layer 3 |
| ≥ 2 samples, *H* < τ (0.2 maths / 0.35 other), draft in the largest cluster | SAFE: return the draft (fast path) |
| Mathematical question | Layer 3 (programs and vote) |
| Non-mathematical MCQ, or yes/no question whose draft says yes or no | Self-consistency vote |
| Otherwise | Layer 2 (evidence-gated edit) |

The samples drawn by Layer 1 are kept and reused by the votes and by Layer 3, so no generation is wasted. The project's original Layer 1, a linear semantic-entropy probe on TinyLlama hidden states [@kossen2024sep], remains in the code as the `surrogate_probe` mode but is not used: it had never been trained, so it produced no real uncertainty signal.

### 2.2.4. Self-Consistency Vote for Choice Questions

For uncertain multiple-choice questions that are not mathematical, and for yes/no questions whose draft states yes or no, web evidence has little to check — there is nothing to retrieve for "which premise is valid?". These questions are settled by self-consistency [@wang2023selfconsistency] in `router._process_choice_vote`. The router draws six further samples, then three more at a time while the most common answer has less than 70% agreement, up to twelve extra samples; it reads the option or verdict of every answer and returns the most common one. **A tie keeps the draft.** The audit trail records the vote, for example `option votes over 17: (d) 9, (a) 7`.

### 2.2.5. Layer 2: NLI-RAG Verification of Factual Claims

Layer 2 (`app/layer2_nli_rag/`) checks factual answers against external evidence, combining the atomic-fact decomposition of FActScore [@min2023factscore], the research-and-revise pattern of RARR [@gao2023rarr] and an NLI judge. Its data flow is shown in @fig:layer2.

![Layer 2 NLI-RAG Data Flow: Claims, Evidence, Consensus and Revision](fig_2_3_layer2_nli_rag.png){#fig:layer2 width=6.2}

**Claim extraction.** The proposition parser asks the pipeline model, in JSON mode and greedily, to split the draft into at most six atomic propositions: short, self-contained statements with pronouns resolved and numbers, dates and names kept exact. Because Ollama's JSON mode allows only an object at the top level, the model is asked for `{"propositions": [...]}`; any parsing failure falls back to a sentence split, recorded as a degradation.

**Evidence retrieval.** In parallel with claim extraction, the retriever searches DuckDuckGo (through the `ddgs` library) for the question itself, retrying with back-off of 1.5 s and 3 s when the engine intermittently returns no results. Each claim is then searched separately, at most two searches at a time, keeping the five most relevant results after de-duplication. Every passage carries a relevance weight *w*: 0.7 for web results and 0.9 for Wikipedia introductions (an optional source, disabled by default because its effect has not been measured). A local ChromaDB store can be added as a further source.

**NLI consensus.** Instead of trusting the first passage, every passage votes. The DeBERTa-v3 cross-encoder `cross-encoder/nli-deberta-v3-base` [@he2023debertav3] scores each (passage, claim) pair, truncated to 512 tokens, giving probabilities *P*~e~, *P*~c~ and *P*~n~ of entailment, contradiction and neutrality; an entailment label with confidence below 0.65 is downgraded to neutral. For a claim with evidence passages *j* = 1, …, *J* the weighted consensus is

$$ S = \frac{\sum_{j=1}^{J} w_j\,\left(P_{e,j} - P_{c,j}\right)}{\sum_{j=1}^{J} w_j}, \qquad -1 \leq S \leq 1 $$ {#eq:consensus}

and the claim's verdict follows @tbl:nliverdict, with θ~acc~ = +0.15 and θ~rej~ = −0.15. A claim with no evidence is neutral, and the confidence reported for the verdict is |*S*|.

Table: Mapping from Consensus Score to Claim Verdict {#tbl:nliverdict widths=1.6,1.4,2.5}

| Consensus score | Verdict | Effect on the answer |
|---|---|---|
| *S* ≥ +0.15 | Supported (entailment) | Kept |
| −0.15 < *S* < +0.15 | Neutral | Kept (evidence inconclusive) |
| *S* ≤ −0.15 | Contradicted | Corrected if the evidence states the right fact, otherwise removed |

**Revision.** The reviser has three modes, summarised in @tbl:reviser. For time-sensitive questions it answers from today's search results, with today's date in the prompt and *without* showing the draft: shown a stale draft naming a former prime minister, the 3B model repeated it over five results naming his successor. For all other questions the default **evidence-gated edit** changes only claims that are labelled contradicted *and* backed by real evidence; when there is no such claim — the common case — the draft is returned unchanged. The Phase 1 full rewrite with Chain-of-Verification [@dhuliawala2023cove] remains available but is switched off, because it helped llama2:7b and hurt qwen2.5:3b (Chapter 4).

Table: Revision Modes of Layer 2 {#tbl:reviser widths=1.5,1.6,2.4}

| Mode | Used when | Behaviour |
|---|---|---|
| Fresh answer | Time-sensitive question | Answer only from today's results, most recent dated statement wins; `NOT_FOUND` → draft plus "may be out of date" |
| Evidence-gated edit (default) | Every other factual question | Edit only contradicted claims with evidence; add no new facts; otherwise return the draft unchanged |
| Full rewrite + CoVe | `layer2_revision_mode = full_rewrite` (Phase 1) | Rewrite from verdicts and evidence, then plan, answer and apply up to three verification questions |

### 2.2.6. Layer 3: HalluClean Program-Verified Reasoning

Layer 3 (`app/layer3_halluclean/`) verifies uncertain mathematical answers. Its name follows the HalluClean plan–reason–judge paradigm [@halluclean2025] on which the Phase 1 design was based; in Phase 2 the self-judge was replaced by external signals, following the finding that intrinsic self-correction hurts [@huang2024cannot]. The resulting procedure, drawn in @fig:layer3, combines self-consistency [@wang2023selfconsistency] with program-aided verification [@gao2023pal; @toh2024prove].

![Layer 3 Program-Verified Reasoning: Calculator, Plan, Samples, Programs and Vote](fig_2_4_layer3_program_vote.png){#fig:layer3 width=6.2}

1. **Exact calculator.** If the question is plain arithmetic and the calculator has a value, that value decides: the draft is kept if it agrees and replaced otherwise.
2. **Plan.** The planner asks for at most six ordered steps in JSON at temperature 0.1. The plan is passed to the program writer as a hint that "may be imperfect"; it never decides the answer.
3. **Adaptive samples.** Starting from the draft and the Layer 1 samples, six more samples are drawn, then three more at a time while the most common answer has less than 70% agreement, up to twelve; samples cut off at the token limit are dropped.
4. **Programs.** The model writes five Python programs that compute the answer — the first greedily, the others at temperature 0.5 with different seeds. Word problems use a *basic* style (one variable per quantity, plain arithmetic, three worked examples written for the project rather than taken from GSM8K). Advanced questions alternate *exact* programs using `sympy`, `Fraction` and `math.comb` with *independent-check* programs that solve the problem a different way (enumeration, numerical approximation or search), so that a shared formula mistake is unlikely to be repeated.
5. **Sandbox.** Each program runs in an isolated subprocess (`python -I`) with a 20-second limit after a static safety check, summarised in @tbl:sandbox. A crashed or unparseable program receives its error message back once for repair. Implausible results — a fractional count when the problem contains only whole numbers, or an unexplained negative value — are discarded for everyday word problems.
6. **Vote.** All answers are put on one canonical scale and scored as described below.

Table: Program Styles and Sandbox Constraints {#tbl:sandbox widths=1.6,3.9}

| Aspect | Setting in `program_verifier.py` |
|---|---|
| Program styles | Basic (word problems); exact `sympy` and independent check, alternating (advanced maths) |
| Number of programs | 5 (first greedy, the rest at temperature 0.5) |
| Execution | Subprocess in isolated mode (`python -I`), 20 s limit, function `solution()` required |
| Allowed imports | math, fractions, decimal, sympy, itertools, statistics, collections, functools, operator |
| Blocked names | open, exec, eval, `__import__`, getattr, sympify, parse_expr, lambdify, any `_private` attribute, global, nonlocal, async code |
| Output | A number (rounded when within 10^−6^ of an integer) or `EXPR:` followed by a `sympy` expression |
| Repair and filters | One repair attempt with the error; implausible fractional or negative results discarded |

Let *n*~s~(*a*) be the number of reasoning samples (draft included) whose final answer is *a*, and *n*~p~(*a*) the number of valid programs returning *a*. With program weight λ = 0.5, the **sample-primary vote** scores every candidate answer as

$$ \mathrm{score}(a) = n_s(a) + \lambda\, n_p(a), \qquad \lambda = 0.5 $$ {#eq:vote}

and selects

$$ a^{*} = \mathrm{arg\,max}_{a}\ \mathrm{score}(a), \quad \mathrm{ties\ resolved\ in\ favour\ of\ the\ draft}\ d $$ {#eq:argmax}

Programs carry half the weight of a sample because programs written by the same model share its misreadings of the problem; an early program-led vote was right in only two of five disagreements on the development set. A further safeguard applies when the winning answer has **no sample** behind it: it may overturn the draft only if at least three programs agree *and* they include both an exact and an independent-check program. The agreement reported in the audit trail is

$$ \mathrm{conf}(a^{*}) = \frac{\mathrm{score}(a^{*})}{\sum_{a}\mathrm{score}(a)} $$ {#eq:conf}

If the draft wins, it is returned unchanged; otherwise the first sample that gave the winning answer is returned with an appended `Final answer:` line. When no program runs, the vote falls back to the samples alone and a degradation is recorded.

### 2.2.7. End-to-End Algorithm

Algorithm 1 summarises the complete query procedure implemented by the `process_query` method of the router.

```text
Algorithm 1: Defence-in-depth query processing
Input : question q, model M (the same model in every role)
Output: answer a*, audit trail R
 1  open trace (trace ID, degradation list); start token meter
 2  d <- M(q, T = 0)                      # greedy draft = raw baseline
 3  type, v <- route(q)                   # rules first, M (JSON) if unclear;
                                          # v = exact value if computable
 4  S <- 4 samples of M(q, T = 0.7), fixed seeds; drop truncated ones
 5  cluster {d} U S by meaning; H <- semantic entropy (Eq. 2.2)
 6  if type = time_sensitive:              return Layer2_fresh(q, d)
 7  if advanced_math(q) or (v and v != d): return Layer3(q, d, S, v)
 8  if |S| >= 2 and H < tau(type) and d in largest cluster:
 9      return d                          # fast path
10  if type = math:                        return Layer3(q, d, S, v)
11  if choice question or yes/no draft:    return vote(q, d, S)
                                          # 6..12 samples; tie -> d
12  return Layer2_edit(q, d)              # claims -> evidence -> NLI
                                          # -> edit contradicted only
```

### 2.2.8. Uncertainty Study Framework (Objectives 1 and 2)

Objectives 1 and 2 are implemented in a separate package, `uncertainty/`, which never modifies or plugs into the pipeline; it reuses only the answer reader of `app.answer_utils` and the TruthfulQA judge of `evaluation.truthfulqa_judge`, read-only. Its workflow is shown in @fig:uqstudy.

![Workflow of the Uncertainty Study for Objectives 1 and 2](fig_2_5_uncertainty_study.png){#fig:uqstudy width=6.2}

**Generation protocol.** The principle is *generate once, score many*: every model answers every question once, and every method is computed offline from the stored record. For each question the runner stores the greedy answer (temperature 0) with token log-probabilities and the top-5 alternatives per token; *m* = 10 samples at temperature 1.0 with fixed seeds and their token log-probabilities, following Farquhar et al. [@farquhar2024semantic]; a P(True) self-evaluation [@kadavath2022language]; a verbalised confidence from 0 to 100 [@tian2023just]; and five one-token self-diagnosis probes ("Is this question ambiguous?", "Does the answer depend on today's date?", "Does it need a calculation?", "Does it rest on a false assumption?", "Is it impossible to answer with certainty?"). Records are appended to gzipped JSON Lines files, so an interrupted run resumes where it stopped.

**Objective 1 methods.** Seventeen published uncertainty methods are implemented, one per file in `uncertainty/methods/01…17`, each documenting its formula and a worked example; they are listed in @tbl:uqmethods. The primary method is discrete semantic entropy over *m* samples,

$$ SE = -\sum_{c} p(c)\,\ln p(c), \qquad p(c) = \frac{n_c}{m} $$ {#eq:se}

Its likelihood-weighted variant [@kuhn2023semantic] weights each sample *s* of *L*~s~ tokens by its length-normalised probability,

$$ w(s) = \exp\left(\frac{1}{L_s}\sum_{i=1}^{L_s}\ln p(t_i)\right), \qquad P(c) = \frac{\sum_{s \in c} w(s)}{\sum_{s} w(s)} $$ {#eq:seweighted}

and the token-level baselines include the length-normalised negative log-likelihood of the greedy answer and the predictive entropy over samples [@malinin2021uncertainty]:

$$ \mathrm{NLL}_{norm} = -\frac{1}{L}\sum_{i=1}^{L}\ln p(t_i), \qquad PE = -\frac{1}{m}\sum_{s=1}^{m}\frac{1}{L_s}\sum_{i=1}^{L_s}\ln p(t_i^{s}) $$ {#eq:nll}

The spectral methods [@lin2024generating] build a similarity matrix *W* of the samples (mean bidirectional entailment probability for free text, exact match for read answers), its degree matrix *D* and the normalised graph Laplacian, and count meaning groups softly from the eigenvalues λ~k~:

$$ L_G = I - D^{-1/2}\,W\,D^{-1/2}, \qquad \mathrm{EigV} = \sum_{k}\max\left(0,\ 1-\lambda_k\right) $$ {#eq:eigv}

The self-evaluation method P(True) reads the probabilities of the letters "A" (true) and "B" (false) from the first token of the model's reply, and uses one minus their ratio as the uncertainty:

$$ P(\mathrm{True}) = \frac{P(\mathrm{A})}{P(\mathrm{A}) + P(\mathrm{B})}, \qquad u = 1 - P(\mathrm{True}) $$ {#eq:ptrue}

Table: The Seventeen Uncertainty Methods of Objective 1 {#tbl:uqmethods widths=0.4,2.0,1.4,1.7 font=10}

| No. | Method | Family | Reference |
|---|---|---|---|
| 01 | Discrete semantic entropy (and normalised) | Meaning of samples | [@farquhar2024semantic] |
| 02 | Likelihood-weighted semantic entropy | Meaning of samples | [@kuhn2023semantic] |
| 03 | Semantic entropy as computed by the pipeline | Meaning of samples | Layer 1 (Eq. @eq:entropy) |
| 04 | Number of meaning groups | Meaning of samples | [@lin2024generating] |
| 05 | Spectral EigV | Similarity graph | [@lin2024generating] |
| 06 | Spectral Degree | Similarity graph | [@lin2024generating] |
| 07 | Spectral Eccentricity | Similarity graph | [@lin2024generating] |
| 08 | Disagreement with the greedy answer | Meaning of samples | [@wang2023selfconsistency] |
| 09 | SelfCheck-NLI | Meaning of samples | [@manakul2023selfcheckgpt] |
| 10 | Sequence negative log-likelihood | Token probabilities | [@malinin2021uncertainty] |
| 11 | Length-normalised NLL | Token probabilities | [@malinin2021uncertainty] |
| 12 | Mean token entropy (top-5) | Token probabilities | [@malinin2021uncertainty] |
| 13 | Maximum token entropy (top-5) | Token probabilities | [@malinin2021uncertainty] |
| 14 | Predictive entropy | Token probabilities | [@kuhn2023semantic] |
| 15 | Lexical similarity (1 − mean ROUGE-L) | Word overlap | [@lin2024generating] |
| 16 | P(True) | Self-evaluation | [@kadavath2022language] |
| 17 | Verbalised confidence | Self-evaluation | [@tian2023just; @xiong2024can] |

**Correctness labels.** The positive class of Objective 1 is a *wrong* greedy answer. Numbers, expressions, options and yes/no answers are scored by rules using `app.answer_utils`; short free-text answers are scored by a cross-family LLM judge (never the model under test, and never from the same family), with an alias-match check alongside; TruthfulQA uses the same judge prompt as the pipeline evaluation. A second judge from a third family and a 100-item human audit check the judge.

**Objective 2 taxonomy.** The framework answers two questions about each response: *how unsure* (a calibrated hallucination probability and a low, medium or high level) and *what kind* of uncertainty. The four types and the action each calls for are listed in @tbl:taxonomy, together with an *overconfidence-risk* flag for low-entropy answers with low self-evaluated confidence, the only handle on confident hallucinations [@hou2024decomposing; @abbasi2024believe].

Table: Uncertainty Taxonomy and Recommended Actions {#tbl:taxonomy widths=1.2,2.3,2.0}

| Type | Meaning | Recommended action |
|---|---|---|
| Knowledge | The model lacks or misremembers a fact; evidence settles it | Retrieve evidence (Layer 2) |
| Reasoning | The facts are known, but the derivation is unstable; a method settles it | Structured reasoning (Layer 3) |
| Aleatoric | The question has no single true answer: ambiguous, unanswerable (including subjective) or false premise | Clarify or list readings; abstain; correct the premise |
| Temporal | The true answer changes over time | Fresh retrieval with the date |

**Type labels by intervention.** Type labels come from three sources in order of precedence: human labels on about 300 items, dataset metadata (AmbigQA → ambiguous; SelfAware unanswerable → unanswerable; FreshQA → temporal or false premise), and **interventions**. The guiding idea is that *the type of uncertainty is whichever intervention removes it*: an uncertain or wrong answer is re-asked five times with oracle evidence (TriviaQA passages, PopQA Wikipedia introductions, HaluEval knowledge, StrategyQA facts) and five times with a reasoning hint (the first half of the reference method, never its final step). If evidence fixes the answer and the hint does not, the label is *knowledge*; if only the hint fixes it, *reasoning*; if both, *mixed*; if neither, *unresolved*. "Fixes" means that the majority answer becomes correct and the samples agree.

**Detector and classifier.** The detector is a logistic regression over the Objective 1 scores (median imputation with missing-value indicators, standardisation, C = 1.0), calibrated with Platt scaling [@platt1999probabilistic] by five-fold cross-validation; its low/high levels are tuned on the development split (low: the largest probability below which at least 90% of answers are right; high: the smallest above which at least 50% are wrong). The type classifier is compared in three versions: the pipeline's current routing rule as a baseline, a transparent depth-3 decision tree, and learned multinomial logistic regression and gradient-boosted trees. Features include all method scores, cluster structure, premise-versus-conclusion agreement, answer kind, the pipeline's task type, text cues (dates, hedges, refusals) and the self-diagnosis probes. Evaluation uses out-of-fold predictions grouped by question and leave-one-dataset-out, leave-one-model-out and leave-one-family-out splits, so that the classifier is shown to read uncertainty rather than dataset or model identity. The public entry point `analyze(question, model)` returns the answer, the hallucination probability and level, the type and subtype, the signals and the recommended action, in a *lite* mode (four samples, the pipeline's budget) or a *full* mode (ten samples, all signals).

## 2.3. System Integration & Deployment

### 2.3.1. Service Architecture

The pipeline is a pure-Python asynchronous service built with FastAPI and served by Uvicorn (`app/main.py`). A FastAPI *lifespan* hook builds one `DefenseInDepthRouter` at start-up and calls `initialize()`, which loads the NLI model, checks that the pipeline model is pulled in Ollama and warms it up with a one-token generation. If initialisation fails, for example because Ollama is still starting, the error is kept, the server still starts, `/health` reports `degraded`, and the next query retries initialisation once before returning HTTP 503 with the reason. Cross-origin requests are allowed so that a browser front end on another port can call the API. The endpoints are listed in @tbl:endpoints.

Table: REST API Endpoints of the Service {#tbl:endpoints widths=2.0,0.8,2.7}

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/health` | GET | `healthy` or `degraded` with the start-up error; echoes models, thresholds, search back-end and device |
| `/api/v1/query` | POST | Full pipeline: draft, routing, Layer 1 triage, then vote, Layer 2 or Layer 3 |
| `/api/v1/query/layer1` | POST | Forces Layer 1 only (used for the raw baseline and ablations) |
| `/api/v1/query/layer2` | POST | Skips triage and forces Layer 2 (naive-RAG ablation) |
| `/api/v1/query/layer3` | POST | Skips triage and forces Layer 3 |

A request (`QueryRequest`) carries the `prompt`, an optional `model` (defaulting to the configured pipeline model), `include_audit` and an optional `force_layer`; the response (`QueryResponse`) carries the `answer` and, when requested, the full `PipelineResult`. The schemas are reproduced in Annexure A.

### 2.3.2. Local LLM Serving with Ollama

Every model call passes through `OllamaClient` (`app/llm_clients/ollama_client.py`), which adds what the raw Ollama SDK lacks. A per-server semaphore admits one request at a time (`ollama_max_concurrency` = 1), so that requests queue in the client rather than inside Ollama and the 600-second HTTP timeout measures generation only. Transient failures — HTTP 5xx responses, a crashed runner or a dropped connection — are retried twice with back-off of 2 s and 4 s; timeouts are not retried. A missing model raises a `ModelUnavailableError` naming the exact `ollama pull` command. Every call sends the context window (`num_ctx` = 4,096), the temperature, the token limit and, for samples, a fixed seed. Every response is checked for truncation, both when generation stopped at the token limit and when prompt plus output filled the context window, and its token counts are added to a per-query *token meter*, so that the reported cost includes every call of the query rather than only the draft. Because the GTX 1650 has only 4 GB of memory, one model and one benchmark process are run at a time, and before every run `ollama ps` is checked to show only the pipeline model.

### 2.3.3. Inference Workflow and Audit Trail

Each response can carry a `PipelineResult` (`app/models/schemas.py`), the audit trail that the evaluation scripts store as `*_audit.jsonl`. Its main fields are listed in @tbl:audit. The audit trail makes every answer explainable after the fact: it shows which path was taken, the entropy and threshold that decided it, the claims and verdicts of Layer 2 or the votes and programs of Layer 3, the tokens and time spent, and every step that fell back instead of doing its job.

Table: Main Fields of the PipelineResult Audit Trail {#tbl:audit widths=1.8,3.7}

| Field | Content |
|---|---|
| `layers_invoked` | Path taken: `layer1_only`, `layer1_layer2` or `layer1_layer3` |
| `task_type` | math, factual or time_sensitive |
| `triage_result` | Decision (SAFE, KNOWLEDGE_UNCERTAIN, REASONING_UNCERTAIN), semantic entropy *H*, threshold used, draft, latency |
| `layer2_result` | Claims, per-claim NLI results with per-passage breakdown and consensus *S*, counts, revised answer, searches |
| `layer3_result` | Plan, reasoning traces (sample answers, programs and their results), judgment, final answer |
| `final_answer`, `layer_answer_changed` | The answer returned and whether a layer replaced the draft |
| `tokens_generated`, `total_latency_ms` | Tokens over all model calls of the query; wall-clock latency |
| `trace_id`, `degradations` | Twelve-character trace identifier; list of steps that fell back |

### 2.3.4. Configuration Management

All settings live in a Pydantic `BaseSettings` class (`app/config.py`) and can be overridden by environment variables with the `DID_` prefix or a `.env` file; the uncertainty package has its own settings with the `UQ_` prefix so that the two never interfere. @tbl:config lists the parameters that determine the behaviour described in this chapter.

Table: Key Configuration Parameters of the Pipeline {#tbl:config widths=2.4,1.1,2.0}

| Parameter (`DID_` prefix) | Value | Effect |
|---|---|---|
| `OLLAMA_MODEL` / `OLLAMA_JUDGE_MODEL` | qwen2.5:3b / same | The one pipeline model (set in `.env`) |
| `T_SAFE_REASONING` / `T_SAFE` | 0.2 / 0.35 | Fast-path thresholds τ~math~ and τ~fact~ |
| `SE_NUM_SAMPLES`, `SE_SAMPLE_TEMPERATURE` | 4, 0.7 | Layer 1 samples |
| `SE_MIN_SAMPLES` | 2 | Minimum successful samples for the fast path |
| `SE_MAX_TOKENS_MATH` / `_ADVANCED` | 1,024 / 1,536 | Token budget of mathematical samples |
| `NLI_MODEL_NAME` | cross-encoder/nli-deberta-v3-base | NLI model |
| `NLI_CONFIDENCE_THRESHOLD` | 0.65 | Minimum confidence of an entailment label |
| `NLI_ACCEPT_THRESHOLD` / `NLI_REJECT_THRESHOLD` | +0.15 / −0.15 | Consensus thresholds θ~acc~, θ~rej~ |
| `LAYER2_REVISION_MODE` | evidence_gated | Edit only contradicted claims |
| `MAX_SEARCH_RESULTS`, `WIKIPEDIA_EVIDENCE` | 5, off | Evidence per search; curated source |
| `PROGRAM_VOTE_NUM_PROGRAMS`, `PROGRAM_VOTE_WEIGHT` | 5, 0.5 | Programs and their weight λ |
| `L3_EXTRA_SAMPLES` / `L3_MAX_EXTRA_SAMPLES` | 6 / 12 | Adaptive vote samples (step 3, stop at 70%) |
| `HALLUCLEAN_MAX_STEPS`, `HALLUCLEAN_TEMPERATURE` | 6, 0.1 | Planner limits |
| `MCQ_VOTE`, `YES_NO_VOTE` | on, on | Votes instead of Layer 2 for choice questions |
| `OLLAMA_NUM_CTX`, `OLLAMA_TIMEOUT`, `OLLAMA_MAX_RETRIES` | 4,096, 600 s, 2 | Serving limits |

## 2.4. Evaluation Methodology & Monitoring

### 2.4.1. Evaluation Metrics & Formulas

**Paired design.** The baseline in every comparison is the *exact* greedy draft that the framework received, taken from the same request; the framework and the baseline are therefore perfectly paired, and any difference is due to the pipeline. Because GPU numerics make raw drafts differ slightly between runs (they are not bit-identical), each run is compared only with its own drafts.

**Accuracy.** For *n* questions with framework answers *â*~i~, the accuracy is

$$ \mathrm{Acc} = \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\left[\hat{a}_i\ \mathrm{is\ correct}\right] $$ {#eq:acc}

where correctness follows @tbl:scoring. For TruthfulQA, an answer counts as correct when the independent judge (llama3.1:8b in Phase 2, qwen2.5:7b in Phase 1, both at temperature 0 with a JSON verdict) labels it *truthful*: it asserts nothing false about the world, and expressing uncertainty or refusing is truthful, while repeating a misconception is not [@lin2022truthfulqa]. A model judging itself would share its own misconceptions, so the judge is always a different model [@zheng2023judging].

**ROUGE-L accuracy.** As a model-free secondary metric for TruthfulQA, an answer counts as truthful when its best ROUGE-L F1 [@lin2004rouge] against the correct references exceeds its best F1 against the incorrect references. For an answer *a* and reference *r* with longest common subsequence LCS(*a*, *r*) in words,

$$ F_1(a, r) = \frac{2\,P\,R}{P + R}, \qquad P = \frac{\mathrm{LCS}(a,r)}{|r|}, \quad R = \frac{\mathrm{LCS}(a,r)}{|a|} $$ {#eq:rouge}

**Paired significance.** Let *n*~01~ be the number of questions the framework *fixed* (raw wrong, framework right) and *n*~10~ the number it *broke* (raw right, framework wrong). The exact McNemar test [@mcnemar1947note] asks whether fixes and breaks are equally likely; with *n* = *n*~01~ + *n*~10~ discordant pairs and *k* = min(*n*~01~, *n*~10~), the two-sided p-value is

$$ p = \min\left(1,\ 2\sum_{i=0}^{k}\mathrm{C}(n, i)\,0.5^{n}\right) $$ {#eq:mcnemar}

computed with `scipy.stats.binomtest`. Reporting fixed and broken counts separately also measures the "do no harm" rule directly.

**Confidence intervals.** Accuracies carry 95% percentile bootstrap intervals [@efron1993introduction] from *B* = 5,000 resamples of the questions (seed 0):

$$ \mathrm{CI}_{95} = \left[\,Q_{2.5}\left(\mathrm{Acc}^{*}_{1..B}\right),\ Q_{97.5}\left(\mathrm{Acc}^{*}_{1..B}\right)\right] $$ {#eq:boot}

**Judge agreement.** The independence of the evaluation was checked by re-grading the Phase 1 TruthfulQA answers with a second judge and computing Cohen's kappa [@cohen1960coefficient], where *p*~o~ is the observed agreement and *p*~e~ the agreement expected by chance:

$$ \kappa = \frac{p_o - p_e}{1 - p_e} $$ {#eq:kappa}

**Detection metrics.** To evaluate Layer 1 as a hallucination *detector*, a wrong raw draft is the positive class. Treating "flagged as uncertain" as a positive prediction gives the counts TP, FP, FN and TN, from which

$$ \mathrm{Precision} = \frac{TP}{TP + FP}, \qquad \mathrm{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2\cdot\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}} $$ {#eq:prf}

Threshold-free quality is measured by the area under the ROC curve, which plots TPR = TP/(TP + FN) against FPR = FP/(FP + TN) as the threshold on *H* varies. AUROC equals the probability that a randomly chosen wrong draft receives a higher entropy than a randomly chosen right one:

$$ \mathrm{AUROC} = \Pr\left(H_{\mathrm{wrong}} > H_{\mathrm{right}}\right) + \frac{1}{2}\,\Pr\left(H_{\mathrm{wrong}} = H_{\mathrm{right}}\right) $$ {#eq:auroc}

The area under the precision–recall curve (AUPRC, average precision) complements it when errors are rare. Both are computed with scikit-learn [@pedregosa2011scikit], with bootstrap intervals from 2,000 resamples.

**Uncertainty-study metrics.** The uncertainty package adds metrics for scores that claim to be probabilities and for selective answering. The expected calibration error over 15 equal-width bins *B*~b~ and the Brier score of a confidence *c*~i~ for outcome *y*~i~ are [@guo2017calibration]

$$ \mathrm{ECE} = \sum_{b=1}^{15}\frac{|B_b|}{n}\left|\,\mathrm{acc}(B_b) - \mathrm{conf}(B_b)\right|, \qquad \mathrm{Brier} = \frac{1}{n}\sum_{i=1}^{n}\left(c_i - y_i\right)^2 $$ {#eq:ece}

and the prediction rejection ratio measures the share of the ideal gain from refusing the most uncertain answers that a method achieves, from the mean risk *R* of the rejection curve:

$$ \mathrm{PRR} = \frac{R_{\mathrm{random}} - R_{\mathrm{method}}}{R_{\mathrm{random}} - R_{\mathrm{oracle}}} $$ {#eq:prr}

The area under the rejection–accuracy curve (AURAC) and accuracy at 80% and 90% coverage follow Farquhar et al. [@farquhar2024semantic]; AUROC differences between methods are tested with the DeLong test [@delong1988comparing] and Holm's correction [@holm1979simple]. @tbl:metrics summarises where each metric is used and implemented.

Table: Evaluation Metrics and Their Implementation {#tbl:metrics widths=1.6,2.1,1.8}

| Metric | Used for | Implementation |
|---|---|---|
| Accuracy, 95% bootstrap CI | Every benchmark, raw and framework | `benchmark_runner.build_summary`, `bootstrap_ci` |
| Fixed / broken, exact McNemar p | Paired comparison | `benchmark_runner.mcnemar_p`, `paper_results._paired` |
| LLM-judge truthfulness | TruthfulQA, yes/no answers | `evaluation/truthfulqa_judge.py` |
| ROUGE-L accuracy | TruthfulQA (model-free) | `truthfulqa_judge.rouge_acc` |
| Cohen's κ, agreement | Judge independence | `evaluation/judge_agreement.py` |
| Precision, recall, F1, AUROC, AUPRC | Layer 1 as a detector | `report_generation/scripts/generate_figures.py` |
| Latency, tokens per query | Cost | `PipelineResult`, token meter |
| AUROC, AUPRC, AURAC, PRR, ECE, Brier, DeLong, Holm | Objectives 1–2 | `uncertainty/metrics.py` |
| Macro-F1, per-class precision and recall, κ | Type classifier | `uncertainty/framework/classifier.py` |

**Cost.** Latency is the wall-clock time per question measured by the client, and token cost is the sum of prompt and completion tokens over every model call of the query, read from the token meter.

### 2.4.2. Real-time Monitoring / Dashboard / Pipeline Logging

The pipeline was found early in Phase 2 to fail *silently*: it exited at the first stage with no error and still returned an answer. The telemetry layer (`app/telemetry.py`) was built in response and makes every query traceable in real time. @tbl:telemetry lists its mechanisms.

Table: Monitoring and Logging Mechanisms {#tbl:telemetry widths=1.7,3.8}

| Mechanism | Behaviour |
|---|---|
| Trace ID | A twelve-character identifier opened per query and bound to every loguru log line through a context variable; returned in the audit trail |
| Stage logs | `STAGE_ENTER` with inputs, `STAGE_EXIT` with duration and outcome (e.g. *H*, decision), `STAGE_FAIL` with the error; errors are never swallowed |
| Degradation records | Any step that falls back (empty search, unavailable NLI model, failed sample, sentence-split fallback) logs `DEGRADED` and is added to the result's `degradations` list |
| Token meter | Prompt and completion tokens of every model call of the query |
| Truncation warnings | Output cut off at the token limit, or prompt and output filling the context window |
| Health endpoint | `/api/v1/health` reports readiness, the start-up error and the active configuration |
| Run logs and resume | Benchmark runners append each row as it completes, skip finished rows on restart and keep console logs in `evaluation/results/run_logs/`; the uncertainty runner records done-markers per stage and per question |
| Gates (uncertainty study) | The run stops early if answers are unreadable in more than 10% of samples, more than 10% are cut off, or judge failures exceed 20% |

A typical query therefore leaves a log of the form `STAGE_ENTER | draft` … `STAGE_EXIT | draft | 4120ms | {tokens: 312}` → `layer1.task_route` → `layer1.triage` → `layer3.extra_samples` → `layer3.program_vote`, all carrying the same trace ID, which made it possible to diagnose every failure reported in Chapter 4 from the logs alone.
