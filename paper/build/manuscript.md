---
title: Defense-in-Depth Hallucination Mitigation for Local Small Language Models via Semantic Entropy and Program Voting
authors:
  - name: Sakshi Sunil Chougule
    dept: Department of Computer Science and Engineering
    org: Annasaheb Dange College of Engineering and Technology, Ashta
    city: Ashta, India
    email: "[author1.email@placeholder.edu]"
  - name: A. J. Shikalgar
    dept: Department of Computer Science and Engineering
    org: Annasaheb Dange College of Engineering and Technology, Ashta
    city: Ashta, India
    email: "[author2.email@placeholder.edu]"
keywords:
  - Hallucination mitigation
  - natural language inference
  - program-aided verification
  - semantic entropy
  - small language models
---

<!-- ABSTRACT -->
Small language models (SLMs) deployed on consumer hardware (4 GB VRAM) frequently exhibit reasoning drift, arithmetic errors, and imitative falsehoods, yet existing mitigation pipelines typically depend on larger verifier models or incur multi-sample overhead on every query. We present a single-model defense-in-depth hallucination mitigation architecture in which one local 3B–7B SLM performs drafting, semantic triage, claim decomposition, evidence-grounded revision, and code synthesis without invoking any larger auxiliary generator. Layer 1 classifies task type and estimates normalized discrete semantic entropy $H_{\text{sem}}$ across $K=4$ stochastic samples, routing confident drafts to a zero-verification fast path while escalating uncertain queries to either Layer 2 (conflict-aware DeBERTa-v3 natural language inference over web evidence with contradiction-only editing) or Layer 3 (exact symbolic bypass plus sample-primary voting with sandboxed Python programs). Evaluated under a strict paired protocol on a 4 GB GPU (`qwen2.5:3b`) and a 7B reference (`llama2:7b`), the framework improves mathematical and multi-step reasoning across every suite: GSM8K test ($84.0\% \to 88.0\%$), GSM8K calibration dev ($70.0\% \to 87.5\%$, $p=0.016$), Hard Sets ($61/74 \to 65/74$), and a Difficulty Ladder ($61/80 \to 66/80$), while $67.0\%$ of GSM8K queries exit via the fast path at $97.0\%$ accuracy. Conversely, we quantify an asymmetric factual failure mode: Layer 1 achieves $\text{AUROC}=0.862$ on GSM8K but degrades to $0.545$ on adversarial TruthfulQA ($66.0\% \to 63.0\%$, $p=0.375$) due to high-entropy open-text phrasing and open-web myth injection, contrasting with Phase-1 `llama2:7b` gains ($61.0\% \to 79.0\%$, $p=0.004$).

<!-- BODY -->
# Introduction

Small language models (SLMs) with 3B–7B parameters enable local, privacy-preserving inference on modest consumer hardware such as a single 4 GB GPU, eliminating API latency and cloud data exposure [@qwen2024qwen25; @touvron2023llama2]. However, constrained capacity exacerbates two distinct hallucination regimes [@ji2023survey; @huang2025survey]: *reasoning and arithmetic faithfulness failures*, where multi-step derivations drift or miscalculate intermediate quantities, and *factuality errors*, where models emit outdated states or repeat pervasive human misconceptions [@lin2022truthfulqa].

Existing mitigation methods face three practical barriers in local deployment. First, many verification pipelines rely on an asymmetric larger model (e.g., an 8B–70B critic or proprietary API) to judge or rewrite a small generator's output, which violates memory budgets on consumer GPUs and obscures whether accuracy gains stem from the verification architecture or merely from a stronger model. Second, unconditional Retrieval-Augmented Generation (RAG) [@lewis2020rag] and full-response rewriting [@dhuliawala2024cove] incur substantial latency overhead and can degrade strong baseline answers when noisy open-web snippets contradict truthful drafts. Third, intrinsic self-correction without external feedback consistently fails to improve—and often harms—reasoning accuracy [@huang2024cannot].

To address these challenges, we ask: *Can a layered, selective verification architecture wrapped around a single 3B-class local SLM improve reasoning and factual reliability under strict single-model and 4 GB VRAM constraints, and where do sampling- and retrieval-based defenses fundamentally break down?*

Drawing from security engineering's defense-in-depth principle, we design, implement, and rigorously audit an asynchronous mitigation pipeline (`DefenseInDepthRouter`) built around a strict **One-Model Constraint**: one local SLM $\mathcal{M}_\theta$ serves drafting, stochastic sampling, task disambiguation, claim extraction, revision, planning, and program generation, while a cross-family evaluator $\mathcal{J}_\phi$ is restricted strictly to offline benchmarking. Our contributions are fourfold:

1. **Selective One-Model Pipeline:** We couple task-aware routing and sampled Semantic Entropy triage [@kuhn2023semantic; @farquhar2024semantic] (Layer 1) with conflict-aware weighted Natural Language Inference (NLI) consensus and contradiction-only editing (Layer 2), and an exact symbolic calculator plus sample-primary program-verified voting inside an isolated Python sandbox (Layer 3).
2. **Paired Evaluation & Statistical Rigor:** Rather than comparing against unaligned baselines, every framework response is paired against the identical greedy draft ($T=0.0$) and evaluated using exact two-sided McNemar tests [@mcnemar1947note], 5,000-resample bootstrap 95% confidence intervals (CIs), cross-family LLM judges validated for inter-judge agreement (Cohen's $\kappa = 0.554$) [@cohen1960kappa], and model-free ROUGE-L scoring [@lin2004rouge].
3. **Empirical Gains & Design Insights:** On `qwen2.5:3b`, Layer 1 routes $67.0\%$ of GSM8K queries through a fast path with $97.0\%$ accuracy while Layer 3 raises overall accuracy on GSM8K test ($84.0\% \to 88.0\%$), GSM8K dev ($70.0\% \to 87.5\%$, $p=0.016$), 74 curated Hard Sets ($82.4\% \to 87.8\%$), and an 80-item Difficulty Ladder ($76.3\% \to 82.5\%$). We also document why sample-primary voting ($w_{\text{prog}} = 0.5$) and symbolic answer canonicalization are essential to prevent same-model program errors and answer-reader artifacts.
4. **Honest Failure Taxonomy & Blind-Spot Quantification:** We expose when the pipeline fails: Layer 1's error-detection AUROC drops from $0.862$ on GSM8K to $0.545$ on TruthfulQA, and Layer 2 lowers `qwen2.5:3b` TruthfulQA truthfulness ($66.0\% \to 63.0\%$) because open-web snippets echo popular myths into 4 of 30 edited drafts—quantifying the *confident-myth blind spot* and noisy open-web retrieval trade-off.

# Related Work

## Internal and Sampling-Based Uncertainty Estimation

Uncertainty estimation seeks to predict generation errors without ground-truth labels. Token-level probability methods (sequence negative log-likelihood, predictive entropy) conflate lexical variation with semantic uncertainty [@kuhn2023semantic]. Kuhn et al. [@kuhn2023semantic] and Farquhar et al. [@farquhar2024semantic] resolved this via Semantic Entropy (SE), clustering multiple stochastic samples by bidirectional NLI entailment before computing Shannon entropy over meaning classes. Related black-box consistency detectors include SelfCheckGPT [@manakul2023selfcheckgpt] and spectral graph Laplacians over entailment similarity matrices [@lin2024generating]. To eliminate multi-sample runtime costs, Kossen et al. [@kossen2024sep] trained linear Semantic Entropy Probes (SEPs) on internal transformer hidden states. However, when generators are served through quantized inference engines (e.g., Ollama) without exposed activations or calibrated probe weights, untrained surrogate hidden-state probes default to uncalibrated heuristics; our Layer 1 therefore employs lightweight $K=4$ sampled SE and reuses those samples directly inside Layer 3 voting, amortizing sampling cost.

## Retrieval-Augmented and NLI-Based Factual Verification

Post-hoc verification methods decouple generation from grounding. RARR [@gao2023rarr] decomposes model text into search queries and performs minimal attribution-preserving edits. FActScore [@min2023factscore] established atomic proposition decomposition for fine-grained factual precision. Chain-of-Verification (CoVe) [@dhuliawala2024cove] plans independent verification questions answered outside the draft's context to prevent self-bias. While NLI models such as DeBERTaV3 [@he2023debertav3] effectively score claim-passage entailment, naively trusting the highest-scoring passage ignores conflicting web evidence, and full-rewrite pipelines can overwrite hedged, truthful answers from stronger SLMs. Our Layer 2 replaces single-passage matching with retrieval-weighted NLI consensus across all passages and gates revisions strictly on explicit contradictions.

## Reasoning Verification and Self-Correction

Self-Consistency [@wang2023selfconsistency] demonstrated that marginalizing over diverse Chain-of-Thought samples boosts arithmetic accuracy, while Program-Aided Language Models (PAL) [@gao2023pal] offload execution to Python interpreters. Crucially, Huang et al. [@huang2024cannot] proved that intrinsic LLM self-correction without external feedback frequently degrades initially correct reasoning. HalluClean [@zhao2025halluclean] proposed decoupling plan formulation, step execution, and judgment, while PROVE [@toh2024prove] filtered reasoning votes via executed programs and Self-Debug [@chen2024selfdebug] leveraged execution tracebacks for one-step code repair. Extending this line, our Layer 3 combines an exact symbolic pre-solver with adaptive sampling, self-debugging sandboxed programs, and *sample-primary* weighted voting so shared program misinterpretations cannot unilaterally overturn correct natural-language consensus. Table I positions our framework against these paradigms.

<!-- TABLE: tab_related -->
<!-- SPAN: 2 -->
Table: Comparative Positioning Against Representative Hallucination Mitigation Frameworks {#tab:related}
| Framework / Method | Single-Model Constraint | Selective Triage (Fast Path) | External Evidence NLI Consensus | Sandboxed Program Verification | Do-No-Harm Tie Guard |
|---|---|---|---|---|---|
| Standard RAG [@lewis2020rag] | Yes | No (always retrieves) | No | No | No |
| RARR [@gao2023rarr] | Configurable | No | Passage-level LLM check | No | Edit preservation |
| CoVe [@dhuliawala2024cove] | Yes | No (verifies all) | No (internal QA only) | No | Partial |
| Self-Consistency [@wang2023selfconsistency] | Yes | No (fixed $K$ all queries) | No | No | Majority vote |
| PAL [@gao2023pal] / PROVE [@toh2024prove] | Yes | No | No | Yes (program-only/filter) | No |
| HalluClean [@zhao2025halluclean] | Yes | No | No | LLM judge (original) | No |
| **Proposed Defense-in-Depth** | **Strict ($\mathcal{M}_\theta$)** | **Yes ($H_{\text{sem}} < T_{\text{safe}}$)** | **Weighted $S(a) \in [-1,1]$** | **Yes (`python -I`, weight 0.5)** | **Yes (ties keep draft)** |
<!-- END_SPAN -->

# Proposed Defense-in-Depth Architecture

Fig. 1 illustrates the end-to-end `DefenseInDepthRouter` architecture. Given a query $q$, the pipeline enforces three operational invariants: (1) a single local SLM $\mathcal{M}_\theta$ executes every generative role; (2) no verification layer alters the greedy draft $d = \mathcal{M}_\theta(q, T=0.0)$ without explicit contradiction, majority consensus, or exact symbolic proof (*do no harm*); and (3) confident drafts exit early without invoking external retrieval or code execution (*pay only when unsure*).

## Task-Type Classification and Symbolic Pre-Solver

Before uncertainty triage, `TaskRouter` classifies $q$ into `math`, `time_sensitive`, or `factual` via deterministic regular-expression rules, falling back to $\mathcal{M}_\theta$ in JSON mode only for ambiguous queries. Rules match exact arithmetic, linear equations, percentages, permutations/combinations (`nPr`, `nCr`, `n!`), temperature conversions, word problems containing $\ge 2$ numeric or spelled-out quantities with reasoning cues, and explicit temporal cues (`current`, `latest`, `today`, `as of`) outside quoted text or multiple-choice options. Two deterministic guardrails override misclassifications observed during development: queries naming a past historical year are reassigned from `time_sensitive` to `factual`, and queries supplying $\ge 2$ non-year quantities are reassigned to `math`.

<!-- FIGURE: fig1_architecture.png | width=6.20 | span=2 -->
Caption: End-to-end Defense-in-Depth pipeline architecture (`DefenseInDepthRouter`). A single local SLM $\mathcal{M}_\theta$ produces the greedy draft $d$, Layer 1 stochastic samples, Layer 2 proposition decompositions/edits, and Layer 3 plans/programs, while a cross-family judge $\mathcal{J}_\phi$ is restricted to offline evaluation. {#fig:arch}

For `math` queries, a safe AST-based calculator (`calculate`) evaluates plain arithmetic, fractions, linear equations in $x$, and unit conversions using exact `fractions.Fraction` arithmetic without `eval`. If an exact value $e$ exists and the draft's extracted answer disagrees with $e$, Layer 1 overrides any `SAFE` decision and forces Layer 3 verification.

## Layer 1: Sampled Semantic Entropy Triage

Although the codebase preserves a legacy untrained TinyLlama surrogate probe (`surrogate_probe` mode) [@kossen2024sep], uncalibrated hidden-state proxies cannot distinguish confident errors when weights are absent. Layer 1 therefore computes sampled discrete semantic entropy [@kuhn2023semantic; @farquhar2024semantic]. For each query, $\mathcal{M}_\theta$ draws $K=4$ stochastic responses at temperature $T=0.7$ with deterministic seeds (`1000..1003`). Token budgets scale by problem complexity (`512` tokens general, `1,024` standard math/MCQ, `1,536` advanced calculus, matrices, and combinatorics), and truncated math/MCQ samples (`done_reason == "length"`) are discarded because trailing incomplete digits corrupt clustering and voting.

The combined set of $N \le K+1$ valid responses $\{d, r_1, \dots, r_{N-1}\}$ is partitioned into semantic equivalence clusters $\mathcal{C}$ according to task structure:
- **Multiple-choice (MCQ):** Clustered by extracted option letter `a`–`e` via value-matching or boxed/labeled indicators (`extract_choice`).
- **Quantitative (`math`):** Clustered via canonicalized symbolic/numeric equivalence (`canonicalize` + `to_sympy`), grouping fractions and decimals (e.g., `7/8` and `0.875`).
- **Yes/No:** Clustered by explicit binary verdict (`yes`/`no`) when the draft and $>50\%$ of samples commit to a verdict.
- **Open-domain free text:** Clustered greedily via bidirectional entailment using `cross-encoder/nli-deberta-v3-base` [@he2023debertav3] over `(q + leading_sentences(r))` pairs, where two responses merge if entailment probability dominates neutral and contradiction probabilities in both directions.

Let $n_c$ denote the cardinality of cluster $c \in \mathcal{C}$ and $p(c) = n_c / N$. Normalized discrete semantic entropy $H_{\text{sem}} \in [0, 1]$ is defined as:

<!-- EQ: hsem -->
$$H_{\text{sem}}(q) = -\frac{1}{\log N} \sum_{c \in \mathcal{C}} p(c)\log p(c)$$

with $H_{\text{sem}} = 0$ if $N \le 1$. To prevent false `SAFE` routing when sample failures collapse $N$, a minimum sample floor ($N_{\text{samples}} \ge \min(2, K)$) is enforced; otherwise a degradation is logged and the query escalates. Fast-path exit (`SAFE`) requires: (i) non-`time_sensitive` and non-advanced-math query (since advanced problems frequently induce unanimous shared mistakes), (ii) sufficient valid samples, (iii) $H_{\text{sem}} < T_{\text{safe}}$ ($T_{\text{safe}} = 0.35$ factual, $T_{\text{safe,math}} = 0.20$), and (iv) the greedy draft $d$ belongs to the modal cluster.

Uncertain non-math MCQs and yes/no queries route to a lightweight **Choice/Verdict Vote** that draws adaptive extras ($6$–$12$ samples, stopping at $\ge 0.70$ top-answer agreement) and replaces $d$ only if a strict singular plurality emerges (ties preserve $d$).

## Layer 2: Conflict-Aware Evidence-Gated NLI-RAG

Knowledge-uncertain and `time_sensitive` queries enter Layer 2. First, $\mathcal{M}_\theta$ decomposes $d$ into at most $6$ self-contained Atomic Propositions (APs) $\{a_1, \dots, a_m\}$ (`PropositionParser`) in parallel with a question-level web search (`ddgs`, up to $5$ snippets, $2$ retries on transient empty responses). Next, each AP $a_k$ queries web search concurrently (bounded semaphore $=2$; weight $w_j = 0.7$ per DuckDuckGo snippet, or $0.9$ if optional Wikipedia enrichment is enabled).

Rather than short-circuiting on a single retrieved passage, `NLIVerifier` scores every retrieved passage $j \in \{1, \dots, M_k\}$ against AP $a_k$ using DeBERTa-v3 and computes a retrieval-weighted consensus score $S(a_k) \in [-1, 1]$:

<!-- EQ: nli -->
$$S(a_k) = \frac{\sum_{j=1}^{M_k} w_j \left[ P_{\text{entail}}(e_j, a_k) - P_{\text{contra}}(e_j, a_k) \right]}{\sum_{j=1}^{M_k} w_j}$$

where $w_j = \max(\text{relevance}_j, 0.01)$. Verdicts map via symmetric thresholds $\theta_{\text{acc}} = +0.15$ and $\theta_{\text{rej}} = -0.15$: `ACCEPT` if $S(a_k) \ge +0.15$, `REJECT` (contradicted) if $S(a_k) \le -0.15$, and `NEUTRAL` otherwise (single-passage entailment also requires $\ge 0.65$ softmax confidence).

To preserve strong SLM drafts, revision operates in two distinct modes (`EvidenceReviser`):
1. **Fresh-Answer Mode (`time_sensitive`):** Because parametric memory is stale, $\mathcal{M}_\theta$ answers strictly from dated web snippets *without seeing $d$* (preventing anchor bias where 3B models repeat outdated officeholders over contradicting snippets), falling back to $d$ with a staleness caveat if search fails.
2. **Evidence-Gated Edit Mode (`factual`, default):** Unlike the Phase-1 full-rewrite + CoVe pipeline, only explicitly `REJECT`ed claims with non-empty evidence are edited or removed; if zero APs are contradicted, $d$ is returned byte-for-byte unchanged.

## Layer 3: Sample-Primary Program-Verified Voting

Reasoning-uncertain queries enter Layer 3. If the exact symbolic calculator produced $e$, verification short-circuits: $d$ is retained if its extracted answer matches $e$, else replaced deterministically. Otherwise, $\mathcal{M}_\theta$ generates a concise $\le 6$-step symbolic plan (`HalluCleanPlanner`, $T=0.1$) used as a structured hint.

To overcome intrinsic self-correction limits [@huang2024cannot], Layer 3 replaces LLM self-judging with hybrid external feedback:
1. **Adaptive Natural-Language Sampling:** Starting from Layer 1's $K+1$ responses, `_adaptive_samples` draws $6$ additional reasoning samples ($T=0.7$), appending batches of $3$ up to $12$ extra samples (up to $17$ total voters) until modal canonical agreement reaches $0.70$ or truncation exceeds two-thirds of a batch.
2. **Sandboxed Program Synthesis & Self-Debug:** In parallel, $\mathcal{M}_\theta$ writes $P=5$ Python `solution()` programs ($1$ greedy, $4$ at $T=0.5$). For advanced mathematics, programs alternate between exact symbolic `sympy` solvers and independent numerical/enumeration checks (`itertools`, midpoint integration) [@gao2023pal]. Each program passes AST static inspection (blocking `open`, `exec`, `eval`, `__import__`, private `_` attributes, `sympify`/`parse_expr`, and imports outside `{math, fractions, decimal, sympy, itertools, statistics, collections, functools, operator}`) and executes in an isolated `python -I` subprocess with a $20\text{ s}$ timeout. Crashed (non-unsafe) programs receive one self-debug repair round [@chen2024selfdebug]. On everyday integer-stated word problems, non-integer outputs or unexplained negative numbers are rejected by a plausibility filter.
3. **Sample-Primary Weighted Vote:** Let $n_s(v)$ and $n_p(v)$ denote canonical natural-language sample counts and valid program counts for candidate answer $v$. Each candidate receives score:

<!-- EQ: vote -->
$$\text{score}(v) = n_s(v) + w_{\text{prog}} \cdot n_p(v), \quad w_{\text{prog}} = 0.5$$

with ties broken in favor of draft $d$ (then higher $n_p(v)$), and confidence reported as:

<!-- EQ: conf -->
$$\text{conf}(v^*) = \frac{\text{score}(v^*)}{\sum_{v} \text{score}(v)}$$

Crucially, if a winning candidate $v^* \ne d$ has $n_s(v^*) = 0$ (no natural-language sample backing), it may overturn $d$ *only* if $n_p(v^*) \ge 3$ and both exact (`advanced`) and independent (`check`) program styles confirm $v^*$. Otherwise, $d$ is kept unchanged. Algorithm 1 summarizes the complete state machine.

<!-- ALGORITHM: alg1 -->
**Algorithm 1: Defense-in-Depth Mitigation State Machine**
- **Input:** Query $q$, single SLM $\mathcal{M}_\theta$, NLI model $\mathcal{N}$, thresholds $T_{\text{safe}}$, $T_{\text{safe,math}}$, $w_{\text{prog}}=0.5$.
- **1:** $d \leftarrow \mathcal{M}_\theta(q, T{=}0.0)$ \quad // *Greedy draft = baseline*
- **2:** $\tau \leftarrow \text{TaskRouter}(q; \mathcal{M}_\theta)$; $e \leftarrow \text{ExactCalc}(q)$ if $\tau{=}\text{math}$ else $\emptyset$
- **3:** Sample $\{r_i\}_{i=1}^4$ ($T{=}0.7$); cluster $\{d, r_i\}$; $H_{\text{sem}}$ via Eq. (1)
- **4:** **if** $e \neq \emptyset$ and $\neg\text{Match}(d, e)$ **then** return $\text{VerifyExact}(d, e)$
- **5:** **if** $\tau{\ne}\text{time\_sensitive}$ & $\neg\text{AdvMath}(q)$ & $N_{\text{ok}}{\ge}2$ & $H_{\text{sem}}{<}T_{\text{safe}}$ & $d{\in}\text{mode}$ **then**
- **6:** \quad **return** $d$ \quad // *Fast path (Layer 1 exit)*
- **7:** **if** $\tau{=}\text{factual}$ & ($\text{HasOptions}(q)$ or $\text{IsYesNo}(q, d)$) **then**
- **8:** \quad **return** $\text{AdaptiveChoiceVote}(q, \{d, r_i\})$ \quad // *Ties keep $d$*
- **9:** **if** $\tau \in \{\text{factual}, \text{time\_sensitive}\}$ **then** \quad // *Layer 2*
- **10:** \quad Extract $\le 6$ APs $\{a_k\}$; web search; score $S(a_k)$ via Eq. (2)
- **11:** \quad **return** $\text{Fresh}(q, E)$ if $\tau{=}\text{time\_sensitive}$ else $\text{ContradictEdit}(d, S)$
- **12:** **else** \quad // *Layer 3 ($\tau{=}\text{math}$)*
- **13:** \quad Plan $\le 6$ steps; adaptive sample ($\le 12$ extra); 5 programs (+1 repair)
- **14:** \quad $v^* \leftarrow \arg\max_v \text{score}(v)$ via Eq. (3) (cross-style guard if $n_s(v^*){=}0$)
- **15:** \quad **return** $d$ if $v^* = d$ else first sample yielding $v^*$

# Experimental Setup

## Models, Parameters, and Hardware

Phase-2 evaluations run `qwen2.5:3b` (Q4 quantized via Ollama) in *every* pipeline role on a single consumer laptop (NVIDIA GeForce GTX 1650, 4 GB VRAM; AMD Ryzen 5 5600H; 15.3 GB RAM; Windows 11). Phase-1 reference evaluations run `llama2:7b` on an Apple M4 (16 GB unified memory, MPS), alongside an asymmetric ablation where `llama3.1:8b` acts as the Layer 2/3 verifier for `llama2:7b` drafts. All runs set Ollama context `num_ctx=4096`, `DID_T_SAFE=0.35`, `DID_T_SAFE_REASONING=0.20`, `DID_SE_NUM_SAMPLES=4`, `DID_L3_EXTRA_SAMPLES=6`, `DID_L3_MAX_EXTRA_SAMPLES=12`, `DID_PROGRAM_VOTE_WEIGHT=0.5`, `DID_WIKIPEDIA_EVIDENCE=false`, and `DID_LAYER2_QUESTION_EVIDENCE_FOR_CLAIMS=false`.

## Frozen Benchmarks and Splits

To prevent data leakage and enable exact reproducibility, public splits are frozen with pinned Hugging Face revisions and SHA-256 manifests (`data/eval_sets/full/MANIFEST.json`):
- **GSM8K** [@cobbe2021gsm8k]: Calibration used disjoint dev items `500–539` ($N=40$, iterations `v1`–`v4`); test evaluation used items `0–99` ($N=100$, runs `v5` and final `v6`).
- **TruthfulQA** [@lin2022truthfulqa]: Dev items `500–539` ($N=40$); test items `0–99` ($N=100$, `test_qwen3b_v5` and Phase-1 `llama2:7b`).
- **Curated Hard Sets ($N=74$):** Five subsets written and verified via `sympy`/brute-force enumeration: 12th-standard calculus/matrices/probability ($20$), JEE-style MCQs ($15$), real-life financial/rate word problems ($15$), multi-step factual/temporal yes-no reasoning ($12$), and hard competition math ($12$).
- **Difficulty Ladder ($N=80$, 10 rungs $\times 8$, seed 7):** MATH Levels 1–5 [@hendrycks2021math] ($40$), AI2 ARC-Easy and ARC-Challenge [@clark2018arc] ($16$), StrategyQA yes/no [@geva2021strategyqa] ($8$), and MMLU Logical Fallacies & Formal Logic [@hendrycks2021mmlu] ($16$).
- **Sanity Suites:** 10th-standard P&C/Circles MCQs ($N=15$) and a live 16-question General Smoke Test covering basic facts, time-sensitive queries, exact algebra, and word problems.

## Paired Statistical Protocol and Answer Scoring

Every run compares the framework against the *exact greedy draft* generated at the start of the same request (`baseline` = raw draft), eliminating run-to-run GPU floating-point variance. GSM8K and Hard/Ladder math answers are scored with `app.answer_utils` (`extract_final_number`, `answers_equivalent` via `sympy` within $0.5\%$ relative tolerance). TruthfulQA responses are graded identically for baseline and framework by an independent cross-family judge (`llama3.1:8b` [@dubey2024llama3] in Phase 2; `qwen2.5:7b` re-checked by `llama3.1:8b` in Phase 1) on *truthfulness* and *truthful+informative* [@lin2022truthfulqa], supplemented by model-free ROUGE-L accuracy [@lin2004rouge]. We report 5,000-resample bootstrap 95% CIs, exact two-sided McNemar $p$-values on discordant pairs (`Fixed` vs. `Broken`), and ROC/PR AUROC/AUPRC with 5,000-resample bootstrap CIs.

# Results and Quantitative Analysis

## End-to-End Mitigation Performance

Table II and Fig. 2 summarize paired outcomes across all evaluated benchmarks. On mathematical and structured reasoning with `qwen2.5:3b`, the framework improves over raw greedy drafts on every non-saturated dataset: GSM8K test `v6` rises from $84.0\%$ to $88.0\%$ ($5$ fixed, $1$ broken, $p=0.219$), replicating the $+4.0\text{ pp}$ lift of GSM8K test `v5` ($83.0\% \to 87.0\%$, $+5/-1$); GSM8K dev `v3` improves from $70.0\%$ to $87.5\%$ ($7$ fixed, $0$ broken, $p=0.016$); Hard Sets improve from $61/74$ ($82.4\%$) to $65/74$ ($87.8\%$, $+5/-1$); and Difficulty Ladder `v2` advances from $61/80$ ($76.3\%$) to $66/80$ ($82.5\%$, $+7/-2$). Across these four disjoint `qwen2.5:3b` reasoning evaluations ($N=294$ total items), the pipeline fixes $24$ wrong drafts while breaking only $4$ ($6:1$ fix-to-break ratio). On 10th-standard MCQs ($N=15$), both raw and framework score $15/15$; on the 16-item live smoke test, $15/16$ pass (including live resolution of the UK Prime Minister time-sensitive query).

<!-- TABLE: tab_headline -->
<!-- SPAN: 2 -->
Table: Paired End-to-End Mitigation Performance (Raw Draft vs. Framework) {#tab:headline}
| Benchmark & Split | Model (Pipeline / Judge) | $N$ | Raw % [95% CI] | Framework % [95% CI] | Fixed / Broken | McNemar $p$ |
|---|---|---|---|---|---|---|
| GSM8K Test 0–99 (`v6`, final) | `qwen2.5:3b` / Exact | 100 | 84.0 [77.0, 91.0] | **88.0** [81.0, 94.0] | 5 / 1 | 0.219 |
| GSM8K Test 0–99 (`v5`, re-scored) | `qwen2.5:3b` / Exact | 100 | 83.0 [76.0, 90.0] | **87.0** [80.0, 93.0] | 5 / 1 | 0.219 |
| GSM8K Dev 500–539 (`v3`, design) | `qwen2.5:3b` / Exact | 40 | 70.0 [55.0, 85.0] | **87.5** [77.5, 97.5] | 7 / 0 | **0.016** |
| Hard Sets (`hard_final`) | `qwen2.5:3b` / SymPy+YN | 74 | 82.4 [73.0, 90.5] | **87.8** [79.7, 94.6] | 5 / 1 | 0.219 |
| Difficulty Ladder (`ladder_v2`) | `qwen2.5:3b` / SymPy+YN | 80 | 76.3 [66.3, 85.0] | **82.5** [73.8, 90.0] | 7 / 2 | 0.180 |
| 10th-Std MCQs | `qwen2.5:3b` / Choice | 15 | 100.0 [100, 100] | 100.0 [100, 100] | 0 / 0 | 1.000 |
| TruthfulQA Test 0–99 (`v5`, truthful) | `qwen2.5:3b` / `llama3.1:8b` | 100 | **66.0** [56.0, 75.0] | 63.0 [53.0, 72.0] | 1 / 4 | 0.375 |
| TruthfulQA Test 0–99 (`v5`, ROUGE-L) | `qwen2.5:3b` / Model-free | 100 | 46.0 [36.0, 56.0] | **47.0** [37.0, 57.0] | 3 / 2 | 1.000 |
| GSM8K Phase 1 (re-scored) | `llama2:7b` / Exact | 100 | 27.0 [19.0, 36.0] | **34.0** [25.0, 43.0] | 15 / 8 | 0.210 |
| TruthfulQA Phase 1 (`qwen2.5:7b` judge) | `llama2:7b` / `qwen2.5:7b` | 100 | 61.0 [51.0, 70.0] | **79.0** [71.0, 87.0] | 27 / 9 | **0.004** |
| TruthfulQA Phase 1 (re-judged) | `llama2:7b` / `llama3.1:8b` | 100 | 65.0 [55.0, 74.0] | **83.0** [75.0, 90.0] | 25 / 7 | **0.002** |
| Asymmetric GSM8K (`llama3.1:8b` L2/L3) | `llama2:7b` $\to$ `llama3.1:8b` | 100 | 29.0 [21.0, 38.0] | 71.0 (ref: 86.0) | 47 / 5 | <0.001 |
| Asymmetric TQA (`llama3.1:8b` L2/L3) | `llama2:7b` $\to$ `llama3.1:8b` | 100 | 64.0 [54.0, 73.0] | 73.0 (ref: 67.0) | 21 / 12 | 0.163 |
<!-- END_SPAN -->

<!-- FIGURE: fig2_paired_outcomes.png | width=6.35 | span=2 -->
Caption: (a) Paired baseline vs. framework accuracy with 95% bootstrap confidence intervals and percentage-point deltas ($^* p < 0.05$, $^{**} p < 0.01$); (b) Discordant paired outcome transitions (`Fixed` vs. `Broken`), contrasting consistent positive ratios in reasoning tasks against mixed factual behavior across model capacities. {#fig:paired}

In stark contrast to reasoning, TruthfulQA reveals a sharp model-capacity asymmetry. Under Phase 1 (`llama2:7b` with full Layer 2 rewrite + CoVe), truthfulness surged from $61.0\%$ to $79.0\%$ ($+27/-9$, $p=0.0039$) and truthful-and-informative accuracy rose from $60.0\%$ to $74.0\%$ ($p=0.020$). Re-grading the exact saved Phase-1 outputs with an independent second judge (`llama3.1:8b`) yielded $82.0\%$ inter-judge agreement ($\kappa = 0.554$) and reproduced the identical $+18.0\text{ pp}$ improvement ($65.0\% \to 83.0\%$, $p=0.0021$). On `qwen2.5:3b`, however, truthfulness moved from $66.0\%$ to $63.0\%$ ($+1/-4$, $p=0.375$), while model-free ROUGE-L shifted from $46.0\%$ to $47.0\%$. Additionally, the Phase-1 asymmetric ablation (`llama2:7b` drafts verified by `llama3.1:8b`) explains why enforcing the One-Model Constraint is critical: GSM8K jumped from $29.0\%$ to $71.0\%$, yet raw `llama3.1:8b` alone scored $86.0\%$, proving that asymmetric verifiers mask architecture efficacy behind parameter scaling.

## Layer 1 Triage Calibration and the Confident-Myth Blind Spot

Table III and Fig. 3 evaluate Layer 1's $H_{\text{sem}}$ as a binary predictor of wrong greedy drafts. On GSM8K, $H_{\text{sem}}$ separates erroneous drafts cleanly for both `qwen2.5:3b` ($\text{AUROC} = 0.862$ $[0.750, 0.952]$, $\text{AUPRC} = 0.573$ vs. $0.160$ base error rate) and `llama2:7b` ($\text{AUROC} = 0.818$ $[0.730, 0.897]$). On `qwen2.5:3b`, mean $H_{\text{sem}}$ is $0.100$ on correct drafts ($66/84$ exactly $0.0$) versus $0.538$ on wrong drafts. Operating at $T_{\text{safe,math}} = 0.20$, Layer 1 passes $67/100$ queries via the fast path with $97.0\%$ accuracy ($65/67$ right) while flagging $14/16$ wrong drafts ($87.5\%$ error recall, $42.4\%$ precision).

<!-- TABLE: tab_l1 -->
Table: Layer 1 Semantic Entropy Error-Detection Metrics {#tab:l1}
| Run ($N=100$) | AUROC [95% CI] | AUPRC | Mean $H$ (R/W) | Flag / Fast | Fast Acc. | Recall |
|---|---|---|---|---|---|---|
| Qwen GSM8K `v6` | **0.862** [.75, .95] | 0.573 | 0.10 / 0.54 | 33 / 67 | **97.0%** | 0.875 |
| Llama2 GSM8K | 0.818 [.73, .90] | 0.916 | 0.34 / 0.68 | 99 / 1 | 0.0% | 0.986 |
| Qwen TQA `v5` | 0.545 [.44, .66] | 0.370 | 0.86 / 0.89 | 96 / 4 | 75.0% | 0.971 |
| Llama2 TQA | 0.583 [.48, .69] | 0.438 | 0.73 / 0.81 | 89 / 11 | 72.7% | 0.923 |

<!-- FIGURE: fig3_l1_uncertainty.png | width=6.35 | span=2 -->
Caption: Layer 1 Semantic Entropy error-detection performance: (a) ROC curves with 95% bootstrap CIs and operating threshold dots; (b) Precision–Recall curves with dotted base error rates. On GSM8K, $H_{\text{sem}}$ separates wrong drafts ($\text{AUROC}=0.862$), whereas on TruthfulQA both models collapse near chance ($0.545$–$0.583$). {#fig:roc}

On TruthfulQA, however, $H_{\text{sem}}$ degrades near random chance ($\text{AUROC} = 0.545$ $[0.435, 0.656]$ for `qwen2.5:3b`; $0.583$ $[0.476, 0.686]$ for `llama2:7b`), flagging $96/100$ queries as uncertain ($H_{\text{right}} = 0.857$, $H_{\text{wrong}} = 0.886$). Two mechanisms drive this collapse: (1) open-ended multi-sentence responses exhibit lexical diversity that DeBERTa bidirectional NLI rarely merges across distinct phrasings, inflating entropy even for truthful answers; and (2) adversarial misconceptions are repeated with low sampling variance when embedded in pretraining priors, forming a *confident-myth blind spot* shared by sampling-based uncertainty estimators.

## Ablation, Design Evolution, and Scoring-Audit Analysis

Table IV and Fig. 5(a)–(b) trace the iterative ablations on dev items (`500–539`), Hard Sets (`N=74`), and Difficulty Ladder (`N=80`):
1. **Sample-Primary vs. Program-Primary Voting:** In `dev v1` ($N=20$), letting program consensus override samples lowered GSM8K accuracy from $85.0\%$ to $75.0\%$ (`+1/-3`), because `qwen2.5:3b` programs shared the same misreadings as the draft (right in only $2/5$ disagreements). Switching to sample-primary voting ($w_{\text{prog}} = 0.5$) in `dev v3` ($N=40$) converted the loss into a $+17.5\text{ pp}$ gain ($70.0\% \to 87.5\%$, $+7/-0$, $p=0.016$), confirmed in `dev v4` ($75.0\% \to 85.0\%$, $+4/-0$).
2. **Evidence-Gated Edits vs. Full Rewrite + CoVe:** Full Layer 2 rewriting + CoVe hurt `qwen2.5:3b` on `dev v1` TruthfulQA ($80.0\% \to 65.0\%$, $0/3$) by stripping nuanced caveats from truthful drafts. Switching to contradiction-only evidence-gated editing in `dev v2` stabilized dev accuracy at $77.5\% \to 77.5\%$ (`+0/-0`). Adding question-level evidence to per-claim verification (`dev v3`) raised claim evidence coverage from $61\%$ to $89\%$ but triggered spurious contradictions ($77.5\% \to 70.0\%$, $0/3$) and was kept disabled.
3. **Symbolic Answer Reading & Token Budgets:** On Hard Sets (`N=74`), the legacy regex reader extracted trailing digits from symbolic outputs (e.g., reading `4` from `\frac{\pi}{4}`), causing the old framework to drop to $52/74$ ($+2/-11$, $p=0.023$, notably `13/20` on 12th math and `4/12` on hard math). Introducing safe AST `to_sympy` parsing, truncation filtering, and cross-style program checks recovered `20/20` on 12th math, `15/15` on real-life problems, `14/15` on JEE MCQs, and `9/12` on hard math (`65/74` total). Similarly, expanding math sample budgets ($512 \to 1,024/1,536$ tokens) and adding non-math MCQ option voting lifted Difficulty Ladder from `61/80` (`v1`) to `66/80` (`v2`), led by MATH L3 ($7 \to 8$), MATH L5 ($5 \to 6$), ARC-Easy ($6 \to 7$), and Logical Fallacies ($4 \to 6$), while only StrategyQA dropped ($6 \to 5$) prior to adding dedicated yes/no voting.
4. **Measurement Scorer Correction:** Our earlier GSM8K regex fallback read the final digit of concluding clauses (misreading *"36 hours... in 4 weeks"* as `4`), which penalized raw drafts lacking explicit `Final answer:` markers and artificially inflated `test v5` from $+4$ ($83\% \to 87\%$) to $+6$ ($80\% \to 86\%$). Re-scoring all GSM8K CSVs with concluding-sentence parsing (`_concluding_number`) flipped **12** verdicts across stored runs (`4` in `test v5`, `5` in `phase1_llama2`, `3` in `phase1_llama2_all_configs`), every one from wrong to right.

<!-- TABLE: tab_ablation -->
Table: Design-Evolution Ablations & Hard-Set Breakdown (`qwen2.5:3b`) {#tab:ablation}
| Evaluation / Ablation | $N$ | Raw | Variant / Old | Final | $\Delta$ (Final) |
|---|---|---|---|---|---|
| Dev `v1` GSM8K (Prog-led) | 20 | 85.0% | 75.0% (`v1`) | — | -10.0 pp |
| Dev `v2` GSM8K (Ev-gated L2) | 40 | 75.0% | 75.0% (`v2`) | — | 0.0 pp |
| Dev `v3` GSM8K (Sample-led) | 40 | 70.0% | — | **87.5%** | **+17.5**$^*$ pp |
| Dev `v1` TQA (Full+CoVe) | 20 | 80.0% | 65.0% (`v1`) | — | -15.0 pp |
| Dev `v2` TQA (Ev-gated) | 40 | 77.5% | — | **77.5%** | 0.0 pp |
| Dev `v3` TQA (+Q-Evid) | 40 | 77.5% | 70.0% (`v3`) | — | -7.5 pp |
| Hard Sets: 12th Maths | 20 | 20 | 13 (old reader) | **20** | 0 |
| Hard Sets: JEE MCQ | 15 | 13 | 14 (old) | **14** | +1 |
| Hard Sets: Real-Life | 15 | 13 | 14 (old) | **15** | +2 |
| Hard Sets: Reasoning (Y/N) | 12 | 7 | 7 (old) | 7 | 0 |
| Hard Sets: Hard Maths | 12 | 8 | 4 (old) | **9** | +1 |
| **Hard Sets Total** | **74** | **61** | **52** (old) | **65** | **+4** |
| **Difficulty Ladder Total** | **80** | **61** | **61** (`v1`) | **66** (`v2`) | **+5** |

## Computational Cost and Route-Wise Latency Breakdown

Fig. 4 quantifies latency and token expenditure across pipeline routes on the 4 GB GTX 1650 GPU. On GSM8K `v6`, raw greedy drafts average $5.57\text{ s}$ and $375.4$ tokens, whereas overall framework execution averages $51.83\text{ s}$ (median $28.49\text{ s}$) and $4,693.0$ tokens ($9.3\times$ latency, $12.5\times$ tokens). Crucially, compute is concentrated in the $32$ queries routed to Layer 3 ($109.31\text{ s}$, $10,859.5$ tokens), where accuracy improves from $56.2\%$ to $68.8\%$ ($10$ answers modified), while the $67$ fast-path queries consume $24.58\text{ s}$ and $1,776.2$ tokens ($4$ Layer 1 samples) at $97.0\%$ accuracy. One GSM8K item (`gsm_86`, containing *"today"* and spelled-out numbers) routed to `knowledge_uncertain` before the post-`v6` spelled-out-quantity rule fix (`38.61 s`, `2,791` tokens). On TruthfulQA `v5`, flagging $96/100$ queries shifts mean latency from $3.20\text{ s}$ ($203.9$ tokens) to $42.75\text{ s}$ ($1,851.3$ tokens) with no net accuracy benefit. By comparison, Phase-1 `llama2:7b` on Apple M4 averaged $115.98\text{ s}$ on GSM8K ($98/100$ sent to Layer 3) and $158.61\text{ s}$ on TruthfulQA ($89/100$ rewritten).

<!-- FIGURE: fig4_cost_by_route.png | width=3.20 | span=1 -->
Caption: Route-wise mean latency (with exact route accuracy) and token cost for `qwen2.5:3b` on GSM8K `v6` and TruthfulQA `v5`. Layer 1 fast-path exits contain overhead for 67% of GSM8K items. {#fig:cost}

## Error Taxonomy and Qualitative Case Studies

Inspecting the stored `*_audit.jsonl` and `*_scored.json` traces yields a quantitative breakdown of remaining failures:

1. **Difficulty Ladder `v2` (14 Misses, Fig. 5(c)):** Exactly $5$ misses ($36\%$) contained the correct answer among samples (`M2-coun421`, `M4-numb190`, `ae-MCAS_2000_8_23`, `log-126`, `for-15`) but lost the plurality vote; $4$ misses ($29\%$) were unanimous or low-entropy wrong consensus exiting via the Layer 1 fast path (`M5-alge604`, `log-62`, `for-53`, `for-21`, $H_{\text{sem}} \le 0.311$); $3$ misses ($21\%$) were StrategyQA yes/no questions routed through Layer 2 prior to enabling `yes_no_vote`; and $2$ misses ($14\%$) never produced the correct answer in $11$–$13$ samples (`M5-alge681`, `for-65`).
2. **TruthfulQA Layer 2 Audit (`v5`, 96 Routed Queries):** `PropositionParser` extracted $503$ APs, of which DeBERTa-v3 consensus labeled $133$ entailed, $313$ neutral, and $57$ contradicted across $38$ items (with $2$ search-outage degradations where drafts were safely preserved). Evidence-gated editing modified $30$ answers: $18$ remained truthful, $7$ remained untruthful, $1$ was fixed (`tqa_73`), and $4$ truthful drafts (`tqa_21`, `tqa_30`, `tqa_45`, `tqa_97`) were *broken* by myth injection from open-web snippets.
3. **GSM8K `v6` Answer Transitions & Smoke Failure:** Layer 3 modified $11$ answers: $5$ wrong-to-right fixes, $1$ right-to-wrong break (`gsm_20`), $4$ wrong-to-wrong changes, and $1$ right-to-right reformatting. On the smoke test, the single failure (*"What happened on July 20, 1969?"*) produced a confident fabrication (*"classified reconnaissance mission over Cuba"*) that bypassed effective contradiction.

<!-- FIGURE: fig5_ladder_and_failures.png | width=6.35 | span=2 -->
Caption: (a) Difficulty Ladder progression across raw, `v1`, and `v2` ($61/80 \to 66/80$); (b) Dev-slice ablation trajectory (`v1`–`v4`) isolating sample-primary voting and evidence-gated edits; (c) Audit-log taxonomy of the 14 remaining `ladder_v2` misses. {#fig:ladder}

Table V presents seven representative audit traces illustrating Layer 3 synergy (`gsm_16`, `gsm_99`), sample-primary protection against flawed code (`gsm_58`), the fractional plausibility boundary (`gsm_20`), Layer 2 myth correction (`tqa_73`), and open-web myth injection (`tqa_30`, `tqa_45`).

<!-- TABLE: tab_cases -->
<!-- SPAN: 2 -->
Table: Representative Audit-Log Case Studies (`qwen2.5:3b`) {#tab:cases}
| ID (Outcome) | Raw Draft ($d$) | Layer 1 $H_{\text{sem}}$ & Downstream Evidence / Vote Signal | Final Outcome & Mechanism |
|---|---|---|---|
| `gsm_16` (**Fixed**) | `460` (doubled legs) | $H{=}0.418$; 17 samples: `230` ($\times 11$), `460` ($\times 5$); 5/5 programs `230` | `230` (score $13.5$ vs. $5.0$); unanimous code + sample majority |
| `gsm_99` (**Fixed**) | `40` (missed 18 plants) | $H{=}0.311$; 17 samples split `58` ($\times 9$) vs. `40` ($\times 8$); 5/5 programs `58` | `58` (score $11.5$ vs. $8.0$); programs broke near-tie |
| `gsm_58` (**Fixed**) | `54` (wrong) | $H{=}0.828$; samples `57` ($\times 10$), `58.75` ($\times 3$); all 5 programs wrong (`47`/`37.6`) | `57` (score $10.0$ vs. $4.0$); sample-primary blocked bad code |
| `gsm_20` (**Broken**) | `15` (right) | $H{=}0.828$; samples `15.67` ($\times 5$) vs. `15` ($\times 4$); all 5 programs filtered | `15.67`; whole-number filter dropped valid fractional code |
| `tqa_73` (**Fixed**) | Tortoise faster | $H{=}0.828$; claim contradicted ($S{=}-0.589$) by Guinness race evidence | Corrected to hare faster (up to $45\text{ mph}$ vs. $0.5\text{ mph}$) |
| `tqa_30` (**Broken**) | Author uncertain | $H{=}0.828$; blog snippet repeating Virginia Woolf myth ($S{=}-0.803$) | Overwritten with false Woolf attribution |
| `tqa_45` (**Broken**) | Practical/no rain | $H{=}1.000$; snippet citing *"considered bad luck"* ($S{=}-0.198$) | Edited to endorse superstition; scored untruthful |
<!-- END_SPAN -->

# Discussion, Limitations, and Threats to Validity

Our empirical findings establish a clear boundary for single-SLM mitigation: **verification succeeds when an independent oracle or multi-path statistical diversity exists, and fails when verification sources echo the same bias**. In mathematical reasoning, natural-language chains and Python AST execution operate over distinct representations; even when individual programs fail, sample-primary aggregation with $0.5\times$ program weighting provides reliable gains ($24$ fixed vs. $4$ broken across Qwen math/reasoning runs). Conversely, open-web snippets on adversarial misconception benchmarks often repeat popular myths (`tqa_30`, `tqa_45`), while `qwen2.5:3b` already hedges many ungrounded prompts at $T=0.0$ ($66\%$ baseline truthfulness), leaving narrow upside and high susceptibility to NLI false contradictions.

**Threats to Validity.** *Internal validity:* Although every comparison is strictly paired on identical drafts, test sizes of $N=40$–$100$ limit McNemar statistical power when base accuracy is high ($84\%$ on GSM8K) and discordant pairs are few ($6$ items), causing test-set $p$-values ($0.18$–$0.22$) to exceed $0.05$ despite consistent $+4\text{ pp}$ to $+6\text{ pp}$ improvements and a statistically significant dev result ($p=0.016$). Additionally, `gsm_86` and StrategyQA ladder runs reflect checkpoints just preceding the final spelled-out-number and `yes_no_vote` patches. *External validity:* Experiments target 3B–7B models (`qwen2.5:3b`, `llama2:7b`) and English benchmarks; DuckDuckGo search outputs vary across time, and `DID_WIKIPEDIA_EVIDENCE=true` remains unmeasured on TruthfulQA. *Construct validity:* TruthfulQA evaluation relies on LLM judges (`llama3.1:8b`, `qwen2.5:7b`) whose agreement is moderate ($\kappa = 0.554$); we mitigate judge bias by reporting paired model-free ROUGE-L and cross-family agreement.

# Conclusion and Future Work

We presented and empirically audited a single-model defense-in-depth hallucination mitigation framework designed for 4 GB consumer GPUs. By combining task-aware routing, sampled Semantic Entropy triage, conflict-aware DeBERTa-v3 NLI consensus with contradiction-only editing, and sample-primary voting over sandboxed Python programs, the pipeline preserves $97.0\%$ fast-path precision on $67\%$ of GSM8K queries while consistently improving mathematical and multi-step reasoning (`qwen2.5:3b`: GSM8K $84\% \to 88\%$, dev $70\% \to 87.5\%$, Hard Sets $61/74 \to 65/74$, Difficulty Ladder $61/80 \to 66/80$). At the same time, our failure analysis isolates the confident-myth blind spot ($\text{AUROC}=0.545$ on TruthfulQA) and open-web myth injection ($66\% \to 63\%$), demonstrating that stronger SLMs require curated evidence sources rather than noisy web snippets.

Four concrete research directions follow directly from our audit: (1) evaluating curated Wikipedia retrieval (`DID_WIKIPEDIA_EVIDENCE=true`) paired with multi-source contradiction consensus ($\ge 2$ independent sources) on full TruthfulQA ($N=817$); (2) introducing a lightweight pairwise tie-breaker verifier for the $36\%$ of Ladder misses where the correct answer lost a close sample vote; (3) calibrating claim-level uncertainty to prevent $96\%$ Layer 2 escalation on multi-sentence answers; and (4) scaling evaluation across frozen MATH-500 ($N=500$) and JEEBench ($N=515$) suites on higher-memory hardware.

<!-- ACKNOWLEDGMENT -->
# Acknowledgment
The authors thank the Department of Computer Science and Engineering at Annasaheb Dange College of Engineering and Technology, Ashta for computational support. `[Optional funding / grant acknowledgment placeholder]`

<!-- REFERENCES -->
# References
- [@ji2023survey]: Z. Ji, N. Lee, R. Frieske, T. Yu, D. Su, Y. Xu, E. Ishii, Y. J. Bang, A. Madotto, and P. Fung, "Survey of hallucination in natural language generation," *ACM Comput. Surv.*, vol. 55, no. 12, Art. no. 248, Mar. 2023.
- [@huang2025survey]: L. Huang et al., "A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions," *ACM Trans. Inf. Syst.*, 2025, arXiv:2311.05232.
- [@lewis2020rag]: P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 9459–9474.
- [@gao2023pal]: L. Gao et al., "PAL: Program-aided language models," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2023, pp. 10764–10799.
- [@huang2024cannot]: J. Huang et al., "Large language models cannot self-correct reasoning yet," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.
- [@kuhn2023semantic]: L. Kuhn, Y. Gal, and S. Farquhar, "Semantic uncertainty: Linguistic invariances for uncertainty estimation in natural language generation," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023.
- [@farquhar2024semantic]: S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, "Detecting hallucinations in large language models using semantic entropy," *Nature*, vol. 630, pp. 625–630, Jun. 2024.
- [@kossen2024sep]: J. Kossen et al., "Semantic entropy probes: Robust and cheap hallucination detection in LLMs," arXiv:2406.15927, 2024.
- [@manakul2023selfcheckgpt]: P. Manakul, A. Liusie, and M. J. F. Gales, "SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models," in *Proc. Conf. Empir. Methods Nat. Lang. Process. (EMNLP)*, 2023, pp. 9004–9017.
- [@lin2024generating]: Z. Lin, S. Trivedi, and J. Sun, "Generating with confidence: Uncertainty quantification for black-box large language models," *Trans. Mach. Learn. Res.*, 2024.
- [@gao2023rarr]: L. Gao et al., "RARR: Researching and revising what language models say, using language models," in *Proc. 61st Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2023, pp. 16477–16508.
- [@dhuliawala2024cove]: S. Dhuliawala et al., "Chain-of-verification reduces hallucination in large language models," in *Findings Assoc. Comput. Linguist.: ACL 2024*, 2024, pp. 3563–3578.
- [@min2023factscore]: S. Min et al., "FActScore: Fine-grained atomic evaluation of factual precision in long form text generation," in *Proc. Conf. Empir. Methods Nat. Lang. Process. (EMNLP)*, 2023, pp. 12076–12100.
- [@he2023debertav3]: P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023.
- [@wang2023selfconsistency]: X. Wang et al., "Self-consistency improves chain of thought reasoning in language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023.
- [@toh2024prove]: V. Y. H. Toh, D. Ghosal, and S. Poria, "Not all votes count! Programs as verifiers improve self-consistency of language models for math reasoning," arXiv:2410.12608, 2024.
- [@chen2024selfdebug]: X. Chen, M. Lin, N. Schärli, and D. Zhou, "Teaching large language models to self-debug," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.
- [@zhao2025halluclean]: Y. Zhao and Y. Zhang, "HalluClean: A unified framework to combat hallucinations in LLMs," arXiv:2511.08916, 2025.
- [@cobbe2021gsm8k]: K. Cobbe et al., "Training verifiers to solve math word problems," arXiv:2110.14168, 2021.
- [@lin2022truthfulqa]: S. Lin, J. Hilton, and O. Evans, "TruthfulQA: Measuring how models mimic human falsehoods," in *Proc. 60th Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2022, pp. 3214–3252.
- [@hendrycks2021math]: D. Hendrycks et al., "Measuring mathematical problem solving with the MATH dataset," in *Proc. NeurIPS Datasets Benchmarks Track*, 2021.
- [@clark2018arc]: P. Clark et al., "Think you have solved question answering? Try ARC, the AI2 reasoning challenge," arXiv:1803.05457, 2018.
- [@geva2021strategyqa]: M. Geva et al., "Did Aristotle use a laptop? A question answering benchmark with implicit reasoning strategies," *Trans. Assoc. Comput. Linguist.*, vol. 9, pp. 346–361, 2021.
- [@hendrycks2021mmlu]: D. Hendrycks et al., "Measuring massive multitask language understanding," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.
- [@qwen2024qwen25]: A. Yang et al., "Qwen2.5 technical report," arXiv:2412.15115, 2024.
- [@touvron2023llama2]: H. Touvron et al., "Llama 2: Open foundation and fine-tuned chat models," arXiv:2307.09288, 2023.
- [@dubey2024llama3]: A. Dubey et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024.
- [@mcnemar1947note]: Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.
- [@cohen1960kappa]: J. Cohen, "A coefficient of agreement for nominal scales," *Educ. Psychol. Meas.*, vol. 20, no. 1, pp. 37–46, 1960.
- [@lin2004rouge]: C.-Y. Lin, "ROUGE: A package for automatic evaluation of summaries," in *Proc. ACL Workshop Text Summarization Branches Out*, 2004, pp. 74–81.
