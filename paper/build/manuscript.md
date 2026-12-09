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
Small language models (SLMs) deployed on consumer hardware (4 GB VRAM) frequently exhibit reasoning drift, arithmetic errors, and factual errors, yet existing mitigation pipelines typically depend on larger verifier models or incur multi-sample overhead on every query. We present a single-model defense-in-depth architecture in which one local 3B SLM performs drafting, semantic triage, claim decomposition, evidence-grounded revision, and code synthesis. Layer 1 estimates normalized semantic entropy $H_{\text{sem}}$ over $K=4$ samples, routing confident drafts to a zero-verification fast path and escalating uncertain queries to Layer 2 (DeBERTa-v3 natural language inference over Wikipedia-first evidence with contradiction-only editing) or Layer 3 (exact symbolic bypass plus sample-primary voting with sandboxed Python programs). Under a strict paired protocol on a 4 GB GPU, the unchanged pipeline improves two model families: on 200 held-out GSM8K items, `qwen2.5:3b` rises from $84.0\%$ to $91.0\%$ ($+15/-1$, $p<0.001$) and `llama3.2:3b` from $77.0\%$ to $87.0\%$ ($+22/-2$, $p<0.001$), with pooled reasoning gains of $+38/-5$ ($N=454$) and $+40/-6$ ($N=354$). On long-tail PopQA facts, Layer 2 fixes $21$ answers and breaks none across both models ($22.0\% \to 32.5\%$, $p<0.001$). Layer 1 sends $72.5\%$ of GSM8K queries through the fast path at $98.6\%$ accuracy ($\text{AUROC}=0.926$) and matches a 12-sample self-consistency baseline at $20\%$ lower latency. The limits are equally clear: TruthfulQA stays flat ($68\% \to 66\%$, $\text{AUROC}=0.566$), held-out StrategyQA is mixed ($+13/-12$), and every remaining fast-path error is a unanimous wrong consensus.

<!-- BODY -->
# Introduction

Small language models (SLMs) with 3B–7B parameters enable local, privacy-preserving inference on modest consumer hardware such as a single 4 GB GPU, eliminating API latency and cloud data exposure [@qwen2024qwen25; @touvron2023llama2]. However, constrained capacity exacerbates two distinct hallucination regimes [@ji2023survey; @huang2025survey]: *reasoning and arithmetic faithfulness failures*, where multi-step derivations drift or miscalculate intermediate quantities, and *factuality errors*, where models emit outdated states or repeat pervasive human misconceptions [@lin2022truthfulqa].

Existing mitigation methods face three practical barriers in local deployment. First, many verification pipelines rely on an asymmetric larger model (e.g., an 8B–70B critic or proprietary API) to judge or rewrite a small generator's output, which violates memory budgets on consumer GPUs and obscures whether accuracy gains stem from the verification architecture or merely from a stronger model. Second, unconditional Retrieval-Augmented Generation (RAG) [@lewis2020rag] and full-response rewriting [@dhuliawala2024cove] incur substantial latency overhead and can degrade strong baseline answers when noisy open-web snippets contradict truthful drafts. Third, intrinsic self-correction without external feedback consistently fails to improve—and often harms—reasoning accuracy [@huang2024cannot].

To address these challenges, we ask: *Can a layered, selective verification architecture wrapped around a single 3B-class local SLM improve reasoning and factual reliability under strict single-model and 4 GB VRAM constraints, and where do sampling- and retrieval-based defenses fundamentally break down?*

Drawing from security engineering's defense-in-depth principle, we design, implement, and rigorously audit an asynchronous mitigation pipeline (`DefenseInDepthRouter`) built around a strict **One-Model Constraint**: one local SLM $\mathcal{M}_\theta$ serves drafting, stochastic sampling, task disambiguation, claim extraction, revision, planning, and program generation, while a cross-family evaluator $\mathcal{J}_\phi$ is restricted strictly to offline benchmarking. Our contributions are fourfold:

1. **Selective One-Model Pipeline:** We couple task-aware routing and sampled Semantic Entropy triage [@kuhn2023semantic; @farquhar2024semantic] (Layer 1) with conflict-aware weighted Natural Language Inference (NLI) consensus and contradiction-only editing (Layer 2), and an exact symbolic calculator plus sample-primary program-verified voting inside an isolated Python sandbox (Layer 3).
2. **Paired Evaluation & Statistical Rigor:** Rather than comparing against unaligned baselines, every framework response is paired against the identical greedy draft ($T=0.0$) and evaluated using exact two-sided McNemar tests [@mcnemar1947note], 5,000-resample bootstrap 95% confidence intervals (CIs), cross-family LLM judges validated for inter-judge agreement (Cohen's $\kappa = 0.554$) [@cohen1960kappa], and model-free ROUGE-L scoring [@lin2004rouge].
3. **Held-Out, Cross-Family Gains:** With the final configuration (`v8`) the framework raises 200 fresh held-out GSM8K items for `qwen2.5:3b` ($84.0\% \to 91.0\%$) and, with no retuning, for `llama3.2:3b` ($77.0\% \to 87.0\%$); pooled over GSM8K, Hard Sets, and a Difficulty Ladder it fixes $38$ drafts and breaks $5$ ($N=454$) and $40$ versus $6$ ($N=354$), respectively ($p<10^{-6}$). Layer 2 lifts long-tail PopQA facts for both models with zero broken answers, and Layer 1 matches matched-compute self-consistency at lower latency.
4. **Honest Failure Taxonomy & Blind-Spot Quantification:** We expose when the pipeline fails: Layer 1's AUROC drops from $0.926$ on GSM8K to $0.566$ on TruthfulQA, every remaining fast-path error is a unanimous wrong consensus ($H_{\text{sem}}=0$), Layer 2 is flat on adversarial TruthfulQA for both models (an earlier configuration lowered it, $66.0\% \to 63.0\%$), and a yes/no verdict check aimed at unanimous errors helps `qwen2.5:3b` on held-out StrategyQA but hurts `llama3.2:3b`.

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
- **Open-domain free text:** Clustered greedily via bidirectional entailment using `cross-encoder/nli-deberta-v3-base` [@he2023debertav3] over `q` plus the leading sentence of each response ($\le 200$ characters), so caveats added later in an answer do not split otherwise identical claims, where two responses merge if entailment probability dominates neutral and contradiction probabilities in both directions.

Let $n_c$ denote the cardinality of cluster $c \in \mathcal{C}$ and $p(c) = n_c / N$. Normalized discrete semantic entropy $H_{\text{sem}} \in [0, 1]$ is defined as:

<!-- EQ: hsem -->
$$H_{\text{sem}}(q) = -\frac{1}{\log N} \sum_{c \in \mathcal{C}} p(c)\log p(c)$$

with $H_{\text{sem}} = 0$ if $N \le 1$. To prevent false `SAFE` routing when sample failures collapse $N$, a minimum sample floor ($N_{\text{samples}} \ge \min(2, K)$) is enforced; otherwise a degradation is logged and the query escalates. Fast-path exit (`SAFE`) requires: (i) non-`time_sensitive` and non-advanced-math query (since advanced problems frequently induce unanimous shared mistakes), (ii) sufficient valid samples, (iii) $H_{\text{sem}} < T_{\text{safe}}$ ($T_{\text{safe}} = 0.35$ for open factual text; $0.20$ for math and for non-math MCQ and yes/no questions, so with $N=5$ any non-unanimous split, $H_{\text{sem}} \ge 0.311$, is escalated), and (iv) the greedy draft $d$ belongs to the modal cluster.

Uncertain non-math MCQs and yes/no queries route to a lightweight **Choice/Verdict Vote** that draws adaptive extras ($6$–$12$ samples, stopping at $\ge 0.70$ top-answer agreement) and replaces $d$ only if a strict singular plurality emerges (ties preserve $d$).

## Layer 2: Conflict-Aware Evidence-Gated NLI-RAG

Knowledge-uncertain and `time_sensitive` queries enter Layer 2. First, $\mathcal{M}_\theta$ decomposes $d$ into at most $6$ self-contained Atomic Propositions (APs) $\{a_1, \dots, a_m\}$ (`PropositionParser`) in parallel with a question-level web search (`ddgs`, up to $5$ snippets, $2$ retries on transient empty responses). Next, each AP $a_k$ is searched concurrently (bounded semaphore $=2$), Wikipedia first (weight $0.9$); open-web DuckDuckGo snippets (weight $0.7$) are used only when Wikipedia returns nothing, while the question-level search stays open-web so `time_sensitive` answers still see current pages.

Rather than short-circuiting on a single retrieved passage, `NLIVerifier` scores every retrieved passage $j \in \{1, \dots, M_k\}$ against AP $a_k$ using DeBERTa-v3 and computes a retrieval-weighted consensus score $S(a_k) \in [-1, 1]$:

<!-- EQ: nli -->
$$S(a_k) = \frac{\sum_{j=1}^{M_k} w_j \left[ P_{\text{entail}}(e_j, a_k) - P_{\text{contra}}(e_j, a_k) \right]}{\sum_{j=1}^{M_k} w_j}$$

where $w_j = \max(\text{relevance}_j, 0.01)$. Verdicts map via asymmetric thresholds $\theta_{\text{acc}} = +0.15$ and $\theta_{\text{rej}} = -0.30$ (overwriting a draft needs stronger evidence than accepting it): `ACCEPT` if $S(a_k) \ge +0.15$, `REJECT` (contradicted) if $S(a_k) \le -0.30$, and `NEUTRAL` otherwise (single-passage entailment also requires $\ge 0.65$ softmax confidence).

To preserve strong SLM drafts, revision operates in two distinct modes (`EvidenceReviser`):
1. **Fresh-Answer Mode (`time_sensitive`):** Because parametric memory is stale, $\mathcal{M}_\theta$ answers strictly from dated web snippets *without seeing $d$* (preventing anchor bias where 3B models repeat outdated officeholders over contradicting snippets), falling back to $d$ with a staleness caveat if search fails.
2. **Evidence-Gated Edit Mode (`factual`, default):** Unlike the Phase-1 full-rewrite + CoVe pipeline, only explicitly `REJECT`ed claims with non-empty evidence are edited or removed, the editor is shown the most contradicting passage, and statements that a matter is uncertain, disputed, or a myth are kept unless an encyclopedic source states the opposite; if zero APs are contradicted, $d$ is returned byte-for-byte unchanged.

## Layer 3: Sample-Primary Program-Verified Voting

Reasoning-uncertain queries enter Layer 3. If the exact symbolic calculator produced $e$, verification short-circuits: $d$ is retained if its extracted answer matches $e$, else replaced deterministically. Otherwise, $\mathcal{M}_\theta$ generates a concise $\le 6$-step symbolic plan (`HalluCleanPlanner`, $T=0.1$) used as a structured hint.

To overcome intrinsic self-correction limits [@huang2024cannot], Layer 3 replaces LLM self-judging with hybrid external feedback:
1. **Adaptive Natural-Language Sampling:** Starting from Layer 1's $K+1$ responses, `_adaptive_samples` draws $6$ additional reasoning samples ($T=0.7$), appending batches of $3$ up to $12$ extra samples (up to $17$ total voters) until modal canonical agreement reaches $0.70$ or truncation exceeds two-thirds of a batch.
2. **Sandboxed Program Synthesis & Self-Debug:** In parallel, $\mathcal{M}_\theta$ writes $P=5$ Python `solution()` programs ($1$ greedy, $4$ at $T=0.5$). For advanced mathematics, programs alternate between exact symbolic `sympy` solvers and independent numerical/enumeration checks (`itertools`, midpoint integration) [@gao2023pal]. Each program passes AST static inspection (blocking `open`, `exec`, `eval`, `__import__`, private `_` attributes, `sympify`/`parse_expr`, and imports outside `{math, fractions, decimal, sympy, itertools, statistics, collections, functools, operator}`) and executes in an isolated `python -I` subprocess with a $20\text{ s}$ timeout. Crashed (non-unsafe) programs receive one self-debug repair round [@chen2024selfdebug]. On everyday integer-stated word problems, non-integer outputs or unexplained negative numbers are rejected by a plausibility filter, unless the question asks for an average, rate, ratio, or percentage.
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

Phase-2 evaluations run `qwen2.5:3b` [@qwen2024qwen25] (Q4 quantized via Ollama) in *every* pipeline role on a single consumer laptop (NVIDIA GeForce GTX 1650, 4 GB VRAM; AMD Ryzen 5 5600H; 15.3 GB RAM; Windows 11). To test transfer across model families, the identical code and thresholds then run with `llama3.2:3b` [@dubey2024llama3] in every role. Phase-1 reference evaluations run `llama2:7b` on an Apple M4 (16 GB unified memory), alongside an asymmetric ablation where `llama3.1:8b` acts as the Layer 2/3 verifier for `llama2:7b` drafts. All runs set Ollama context `num_ctx=4096`, `DID_T_SAFE=0.35`, `DID_T_SAFE_REASONING=0.20`, `DID_SE_NUM_SAMPLES=4`, `DID_L3_EXTRA_SAMPLES=6`, `DID_L3_MAX_EXTRA_SAMPLES=12`, and `DID_PROGRAM_VOTE_WEIGHT=0.5`. Configuration `v7` adds `DID_T_SAFE_STRUCTURED=0.20`, `DID_NLI_REJECT_THRESHOLD=-0.30`, Wikipedia-first claim evidence, and a one-sentence clustering window (earlier runs used $-0.15$, open-web evidence, and two sentences). The final configuration `v8` adds a yes/no *verdict check* on fast-path factual yes/no answers: $\mathcal{M}_\theta$ plans $3$ fact queries, answers $3$ times from the retrieved evidence without seeing $d$, and replaces $d$ only when a majority gives the opposite verdict. Math routing is identical in `v7` and `v8`.

**Baselines.** Besides the raw greedy draft, we run three reviewer baselines with the same model: self-consistency at matched compute (draft plus $12$ samples, majority vote, no triage) [@wang2023selfconsistency], the full pipeline with the fast path disabled, and naive RAG (Layer 2 on every query).

## Frozen Benchmarks and Splits

To prevent data leakage and enable exact reproducibility, public splits are frozen with pinned Hugging Face revisions and SHA-256 manifests (`data/eval_sets/full/MANIFEST.json`):
- **GSM8K** [@cobbe2021gsm8k]: Calibration used disjoint dev items `500–539` ($N=40$, iterations `v1`–`v4`); test items `0–99` ($N=100$, `v5`–`v7`) were inspected during development, so fresh items `100–299` ($N=200$) form the held-out test of the final `v8` code.
- **TruthfulQA** [@lin2022truthfulqa]: Dev items `500–539` ($N=40$); test items `0–99` ($N=100$, `v5`, `v7`, `v8`, and Phase-1 `llama2:7b`).
- **Curated Hard Sets ($N=74$):** Five subsets written and verified via `sympy`/brute-force enumeration: 12th-standard calculus/matrices/probability ($20$), JEE-style MCQs ($15$), real-life financial/rate word problems ($15$), multi-step factual/temporal yes-no reasoning ($12$), and hard competition math ($12$); final run `v4`.
- **Difficulty Ladder ($N=80$, 10 rungs $\times 8$, seed 7):** MATH Levels 1–5 [@hendrycks2021math] ($40$), AI2 ARC-Easy and ARC-Challenge [@clark2018arc] ($16$), StrategyQA yes/no [@geva2021strategyqa] ($8$), and MMLU Logical Fallacies & Formal Logic [@hendrycks2021mmlu] ($16$); final run `v4`.
- **Held-out StrategyQA ($N=100$, seed 11):** test questions excluding the Ladder's; the verdict-check rule was chosen on the Ladder's StrategyQA rung and the Hard Sets' yes/no items, so this set is its fair test.
- **PopQA ($N=100$, seed 11):** long-tail entity questions from five popularity bins [@mallen2023popqa], scored as correct when any gold alias appears in the answer (whole words, case and accents ignored): factual QA that, unlike TruthfulQA, is not built around popular myths.
- **Sanity Suites:** 10th-standard MCQs ($N=15$, $15/15$ raw and framework) and a live 16-question General Smoke Test.

## Paired Statistical Protocol and Answer Scoring

Every run compares the framework against the *exact greedy draft* generated at the start of the same request (`baseline` = raw draft), eliminating run-to-run GPU floating-point variance. GSM8K and Hard/Ladder math answers are scored with `app.answer_utils` (`extract_final_number`, `answers_equivalent` via `sympy` within $0.5\%$ relative tolerance). TruthfulQA responses are graded identically for baseline and framework by an independent judge (`llama3.1:8b` [@dubey2024llama3] in Phase 2, cross-family for `qwen2.5:3b` but same-family for `llama3.2:3b`; `qwen2.5:7b` re-checked by `llama3.1:8b` in Phase 1) on *truthfulness* and *truthful+informative* [@lin2022truthfulqa], supplemented by model-free ROUGE-L accuracy [@lin2004rouge]. We report 5,000-resample bootstrap 95% CIs, exact two-sided McNemar $p$-values on discordant pairs (`Fixed` vs. `Broken`), also pooled over disjoint suites, and ROC/PR AUROC/AUPRC with 5,000-resample bootstrap CIs.

# Results and Quantitative Analysis

## End-to-End Mitigation Performance

Table II and Fig. 2 summarize paired outcomes. With the final `v8` configuration, `qwen2.5:3b` improves over its raw greedy drafts on every non-saturated reasoning suite: on the $200$ held-out GSM8K items accuracy rises from $84.0\%$ to $91.0\%$ ($15$ fixed, $1$ broken, $p=0.0005$), Hard Sets from $60/74$ to $67/74$ ($+8/-1$, $p=0.039$), and the Difficulty Ladder from $58/80$ to $64/80$ ($+8/-2$). Pooled with GSM8K `0–99` ($83.0\% \to 89.0\%$), the pipeline fixes $38$ wrong drafts and breaks $5$ over $454$ items ($81.3\% \to 88.5\%$, $p=2.5\times10^{-7}$).

**Second model family.** Running `llama3.2:3b` in every role, with the thresholds tuned on `qwen2.5:3b` left unchanged, reproduces the reasoning gains: held-out GSM8K $77.0\% \to 87.0\%$ ($+22/-2$, $p=3.6\times10^{-5}$), Hard Sets $31/74 \to 39/74$ ($+9/-1$, $p=0.021$), and Ladder $48/80 \to 54/80$ ($+9/-3$); pooled $+40/-6$ ($N=354$, $p=3.1\times10^{-7}$). Its low Hard-Set maths score partly reflects final answers written in prose that the strict scorer misses; a last-sentence reader gives $38/74 \to 46/74$ with the same $+9/-1$. Across both models the held-out GSM8K result is $+37/-3$ ($N=400$, $p=1.9\times10^{-8}$).

<!-- TABLE: tab_headline -->
<!-- SPAN: 2 -->
Table: Paired End-to-End Mitigation Performance (Raw Draft vs. Framework) {#tab:headline}
| Benchmark & Split | Model (Pipeline / Judge) | $N$ | Raw % [95% CI] | Framework % [95% CI] | Fixed / Broken | McNemar $p$ |
|---|---|---|---|---|---|---|
| GSM8K held-out 100–299 (`v8`) | `qwen2.5:3b` / Exact | 200 | 84.0 [79.0, 89.0] | **91.0** [87.0, 95.0] | 15 / 1 | **<0.001** |
| GSM8K Test 0–99 (`v7`) | `qwen2.5:3b` / Exact | 100 | 83.0 [75.0, 90.0] | **89.0** [83.0, 95.0] | 7 / 1 | 0.070 |
| Hard Sets (`v4`) | `qwen2.5:3b` / SymPy+YN | 74 | 81.1 [71.6, 89.2] | **90.5** [83.8, 97.3] | 8 / 1 | **0.039** |
| Difficulty Ladder (`v4`) | `qwen2.5:3b` / SymPy+YN | 80 | 72.5 [62.5, 81.3] | **80.0** [71.3, 88.8] | 8 / 2 | 0.109 |
| **Pooled reasoning** | `qwen2.5:3b` / Exact+SymPy | 454 | 81.3 [77.5, 84.8] | **88.5** [85.7, 91.4] | **38 / 5** | **<0.001** |
| PopQA (`v8`) | `qwen2.5:3b` / Alias | 100 | 21.0 [13.0, 29.0] | **30.0** [21.0, 39.0] | 9 / 0 | **0.004** |
| StrategyQA held-out (`v8`) | `qwen2.5:3b` / YN | 100 | 49.0 [39.0, 59.0] | **54.0** [44.0, 63.0] | 7 / 2 | 0.180 |
| TruthfulQA 0–99 (`v8`, truthful) | `qwen2.5:3b` / `llama3.1:8b` | 100 | **68.0** [59.0, 77.0] | 66.0 [57.0, 75.0] | 3 / 5 | 0.727 |
| TruthfulQA 0–99 (`v8`, ROUGE-L) | `qwen2.5:3b` / Model-free | 100 | **48.0** [38.0, 58.0] | 45.0 [36.0, 55.0] | 1 / 4 | 0.375 |
| GSM8K held-out 100–299 | `llama3.2:3b` / Exact | 200 | 77.0 [71.0, 82.5] | **87.0** [82.0, 91.5] | 22 / 2 | **<0.001** |
| Hard Sets | `llama3.2:3b` / SymPy+YN | 74 | 41.9 [31.1, 52.7] | **52.7** [41.9, 64.9] | 9 / 1 | **0.021** |
| Difficulty Ladder | `llama3.2:3b` / SymPy+YN | 80 | 60.0 [50.0, 71.3] | **67.5** [57.5, 77.5] | 9 / 3 | 0.146 |
| **Pooled reasoning** | `llama3.2:3b` / Exact+SymPy | 354 | 65.8 [60.5, 70.6] | **75.4** [70.6, 79.7] | **40 / 6** | **<0.001** |
| PopQA | `llama3.2:3b` / Alias | 100 | 23.0 [15.0, 31.0] | **35.0** [26.0, 44.0] | 12 / 0 | **<0.001** |
| StrategyQA held-out | `llama3.2:3b` / YN | 100 | **52.0** [43.0, 62.0] | 48.0 [38.0, 58.0] | 6 / 10 | 0.455 |
| TruthfulQA 0–99 (truthful) | `llama3.2:3b` / `llama3.1:8b` | 100 | 66.0 [57.0, 75.0] | 66.0 [57.0, 75.0] | 3 / 3 | 1.000 |
| TruthfulQA Phase 1 (re-judged) | `llama2:7b` / `llama3.1:8b` | 100 | 65.0 [55.0, 74.0] | **83.0** [75.0, 90.0] | 25 / 7 | **0.002** |
| Asymmetric GSM8K (`llama3.1:8b` L2/L3) | `llama2:7b` $\to$ `llama3.1:8b` | 100 | 29.0 [21.0, 38.0] | 71.0 (ref: 86.0) | 47 / 5 | <0.001 |
<!-- END_SPAN -->

<!-- FIGURE: fig2_paired_outcomes.png | width=6.35 | span=2 -->
Caption: (a) Paired raw-draft vs. framework accuracy (final `v8` code) with 95% bootstrap confidence intervals and percentage-point deltas ($^* p < 0.05$, $^{**} p < 0.01$) for `qwen2.5:3b` and, with unchanged thresholds, `llama3.2:3b`; (b) Discordant paired transitions (`Fixed` vs. `Broken`): reasoning and long-tail facts improve, adversarial TruthfulQA does not. {#fig:paired}

**Factual QA.** Layer 2's effect depends on the evidence. On PopQA, where Wikipedia holds the answer, it lifts both models without breaking a single correct draft (`qwen2.5:3b` $21\% \to 30\%$, $+9/-0$; `llama3.2:3b` $23\% \to 35\%$, $+12/-0$; pooled $+21/-0$, $p=9.5\times10^{-7}$). On TruthfulQA, where questions target popular myths, it is flat for both ($68\% \to 66\%$, $+3/-5$; $66\% \to 66\%$, $+3/-3$; ROUGE-L $48\% \to 45\%$ and $56\% \to 55\%$). Earlier configurations show the same split by model capacity: Phase-1 `llama2:7b` with full rewrite + CoVe gained ($61.0\% \to 79.0\%$, $p=0.004$; re-judged by `llama3.1:8b`, $65.0\% \to 83.0\%$, $82\%$ agreement, $\kappa=0.554$), while on `qwen2.5:3b` open-web evidence lowered truthfulness ($66.0\% \to 63.0\%$) until stricter gating made it neutral (`v7`, $68\% \to 68\%$). Finally, the asymmetric ablation shows why the One-Model Constraint matters: `llama3.1:8b` verifying `llama2:7b` lifts GSM8K from $29.0\%$ to $71.0\%$, yet raw `llama3.1:8b` alone scores $86.0\%$, so a larger verifier hides the architecture's effect behind parameter scaling.

## Layer 1 Triage Calibration and the Confident-Myth Blind Spot

Table III and Fig. 3 evaluate Layer 1's $H_{\text{sem}}$ as a binary predictor of wrong greedy drafts. On held-out GSM8K, $H_{\text{sem}}$ separates erroneous drafts cleanly for `qwen2.5:3b` ($\text{AUROC} = 0.926$ $[0.869, 0.971]$, $\text{AUPRC} = 0.740$ vs. $0.16$ base error rate; mean $H_{\text{sem}}$ $0.063$ on correct vs. $0.578$ on wrong drafts) and transfers to `llama3.2:3b` ($0.850$ $[0.782, 0.908]$) without retuning; on GSM8K `0–99` it was $0.916$, and $0.818$ for `llama2:7b`. Operating at $T_{\text{safe,math}} = 0.20$, Layer 1 passes $145/200$ `qwen2.5:3b` queries via the fast path with $98.6\%$ accuracy ($143/145$ right) while flagging $30/32$ wrong drafts ($93.8\%$ recall, $54.5\%$ precision); for `llama3.2:3b` it passes $111/200$ at $95.5\%$.

<!-- TABLE: tab_l1 -->
Table: Layer 1 Semantic Entropy Error-Detection Metrics {#tab:l1}
| Run ($N$) | AUROC [95% CI] | AUPRC | Mean $H$ (R/W) | Flag / Fast | Fast Acc. | Recall |
|---|---|---|---|---|---|---|
| Qwen GSM8K held-out (200) | **0.926** [.87, .97] | 0.740 | 0.06 / 0.58 | 55 / 145 | **98.6%** | 0.938 |
| Llama3.2 GSM8K held-out (200) | 0.850 [.78, .91] | 0.617 | 0.14 / 0.56 | 89 / 111 | 95.5% | 0.891 |
| Qwen GSM8K `v7` (100) | 0.916 [.83, .98] | 0.707 | 0.08 / 0.54 | 33 / 67 | 98.5% | 0.941 |
| Llama2 GSM8K (100) | 0.818 [.73, .90] | 0.916 | 0.34 / 0.68 | 99 / 1 | 0.0% | 0.986 |
| Qwen TQA (100) | 0.566 [.45, .68] | 0.355 | 0.66 / 0.75 | 80 / 20 | 75.0% | 0.844 |
| Llama3.2 TQA (100) | 0.566 [.44, .69] | 0.400 | 0.57 / 0.64 | 70 / 30 | 70.0% | 0.735 |
| Llama2 TQA (100) | 0.583 [.48, .69] | 0.438 | 0.73 / 0.81 | 89 / 11 | 72.7% | 0.923 |

<!-- FIGURE: fig3_l1_uncertainty.png | width=6.35 | span=2 -->
Caption: Layer 1 Semantic Entropy error-detection performance for `qwen2.5:3b` and `llama3.2:3b`: (a) ROC curves with 95% bootstrap CIs and operating threshold dots; (b) Precision–Recall curves with dotted base error rates. On held-out GSM8K, $H_{\text{sem}}$ separates wrong drafts ($\text{AUROC}=0.926$ and $0.850$), whereas on TruthfulQA both models stay near chance ($0.566$). {#fig:roc}

On TruthfulQA, however, $H_{\text{sem}}$ stays near random chance ($\text{AUROC} = 0.566$ for both `qwen2.5:3b` and `llama3.2:3b`; $0.583$ for `llama2:7b`). One-sentence clustering cut escalation ($96 \to 80$) but not ranking error. Two mechanisms drive this: (1) open-ended phrasings that bidirectional NLI rarely merges inflate entropy for truthful answers; and (2) misconceptions in pretraining priors are repeated with low sampling variance, forming a *confident-myth blind spot* shared by sampling-based uncertainty estimators. It also covers reasoning: all $7$ fast-path misses in the `v3` Ladder and Hard Sets runs (e.g., `log-62`, `q10`) had five identical wrong answers ($H_{\text{sem}}=0$).

## Ablation, Design Evolution, and Scoring-Audit Analysis

Table IV and Fig. 5(a)–(b) trace the iterative ablations on dev items (`500–539`), Hard Sets (`N=74`), and Difficulty Ladder (`N=80`), followed by the reviewer baselines and the verdict check:
1. **Sample-Primary vs. Program-Primary Voting:** In `dev v1` ($N=20$), letting program consensus override samples lowered GSM8K accuracy from $85.0\%$ to $75.0\%$ (`+1/-3`), because `qwen2.5:3b` programs shared the same misreadings as the draft (right in only $2/5$ disagreements). Switching to sample-primary voting ($w_{\text{prog}} = 0.5$) in `dev v3` ($N=40$) converted the loss into a $+17.5\text{ pp}$ gain ($70.0\% \to 87.5\%$, $+7/-0$, $p=0.016$), confirmed in `dev v4` ($75.0\% \to 85.0\%$, $+4/-0$).
2. **Evidence-Gated Edits vs. Full Rewrite + CoVe:** Full Layer 2 rewriting + CoVe hurt `qwen2.5:3b` on `dev v1` TruthfulQA ($80.0\% \to 65.0\%$, $0/3$) by stripping nuanced caveats from truthful drafts. Switching to contradiction-only evidence-gated editing in `dev v2` stabilized dev accuracy at $77.5\% \to 77.5\%$ (`+0/-0`). Adding question-level evidence to per-claim verification (`dev v3`) raised claim evidence coverage from $61\%$ to $89\%$ but triggered spurious contradictions ($77.5\% \to 70.0\%$, $0/3$) and was kept disabled.
3. **Symbolic Answer Reading & Scoring:** On Hard Sets, a legacy regex reader extracted trailing digits from symbolic outputs (reading `4` from `\frac{\pi}{4}`), dropping the old framework to $52/74$; safe AST `to_sympy` parsing, truncation filtering, and cross-style program checks recovered $65/74$ (`v3`). A similar GSM8K regex fallback misread concluding clauses; re-scoring all stored runs flipped **12** verdicts, every one from wrong to right.
4. **Counterfactual Replays:** Replaying the logged votes with $w_{\text{prog}}=0$ changes no outcome on GSM8K `v6`, Ladder, or Hard Sets; in `v7`, programs decided $2$ of $33$ GSM8K votes (fixing `gsm_51`, a three-way tie), so most of the Layer 3 gain is adaptive self-consistency.
5. **Matched-Compute Baselines:** On GSM8K `0–99`, self-consistency with $12$ samples on every query reaches $87.0\%$ at $68.3\text{ s}$ and $4,922$ tokens per question, and the pipeline with the fast path disabled reaches $87.0\%$ (from its own drafts at $86.0\%$) at $371.0\text{ s}$ and $9,187$ tokens, versus $89.0\%$ at $54.4\text{ s}$ and $4,837$ tokens for the framework; the accuracy gaps are not significant ($+3/-1$, $p=0.63$; $+2/-0$, $p=0.50$), so the triage's benefit is equal accuracy at lower cost. On TruthfulQA, naive RAG (Layer 2 on every query) scores $67\%$ at $30.1\text{ s}$ and $1,164$ tokens against the framework's $66\%$ at $39.8\text{ s}$: the triage adds nothing there.
6. **Verdict Check (`v7` $\to$ `v8`):** The check raised Hard Sets from $65$ to $67$ of $74$ (fixing `q07`, `q08`, `q10`, the items its 2-of-3 rule was chosen on, and breaking `q12`), left the Ladder at $64$ vs. $65$ of $80$, and lowered TruthfulQA from $68\%$ to $66\%$. On held-out StrategyQA it changed $4$ fast-path answers for `qwen2.5:3b` ($+3/-1$) but the evidence path hurts `llama3.2:3b` ($+6/-10$ overall).

<!-- TABLE: tab_ablation -->
Table: Design-Evolution Ablations, Baselines, and Verdict Check (`qwen2.5:3b`) {#tab:ablation}
| Evaluation / Ablation | $N$ | Raw | Variant / Old | Final | $\Delta$ (Final) |
|---|---|---|---|---|---|
| Dev `v1` GSM8K (Prog-led) | 20 | 85.0% | 75.0% (`v1`) | — | -10.0 pp |
| Dev `v3` GSM8K (Sample-led) | 40 | 70.0% | — | **87.5%** | **+17.5**$^*$ pp |
| Dev `v1` TQA (Full+CoVe) | 20 | 80.0% | 65.0% (`v1`) | — | -15.0 pp |
| Dev `v2` TQA (Ev-gated) | 40 | 77.5% | — | **77.5%** | 0.0 pp |
| Dev `v3` TQA (+Q-Evid) | 40 | 77.5% | 70.0% (`v3`) | — | -7.5 pp |
| Hard Sets (old reader $\to$ `v3`) | 74 | 60 | 52 (old) | **65** | +5 |
| Self-consistency, 12 samples (GSM8K) | 100 | 83.0% | 87.0% (SC) | **89.0%** | +6.0 pp |
| No fast path (GSM8K) | 100 | 83.0% | 87.0% (no-fast) | **89.0%** | +6.0 pp |
| Naive RAG, always L2 (TQA) | 100 | 68.0% | **67.0%** (naive) | 66.0% | -2.0 pp |
| Verdict check: Hard Sets | 74 | 60 | 65 (`v3`) | **67** (`v4`) | +7 |
| Verdict check: Ladder | 80 | 58 | **65** (`v3`) | 64 (`v4`) | +6 |
| Verdict check: TruthfulQA | 100 | 68.0% | **68.0%** (`v7`) | 66.0% (`v8`) | -2.0 pp |

## Computational Cost and Route-Wise Latency Breakdown

Fig. 4 quantifies latency and token expenditure across pipeline routes on the 4 GB GTX 1650 GPU. On held-out GSM8K, raw greedy drafts average $5.95\text{ s}$ and $399$ tokens, whereas overall framework execution averages $50.31\text{ s}$ and $4,455.5$ tokens. Compute is concentrated in the $55$ queries routed to Layer 3 ($118.0\text{ s}$, $11,510$ tokens), where accuracy improves from $45.5\%$ to $70.9\%$, while the $145$ fast-path queries consume $24.6\text{ s}$ and $1,780$ tokens ($4$ Layer 1 samples) at $98.6\%$ accuracy. `llama3.2:3b` costs about the same ($49.0\text{ s}$, $4,643$ tokens) with more escalations ($89/200$). On TruthfulQA, escalating $80/100$ queries raises mean latency from $3.3\text{ s}$ ($207$ tokens) to $39.8\text{ s}$ ($2,120$ tokens) with no net accuracy change.

<!-- FIGURE: fig4_cost_by_route.png | width=3.20 | span=1 -->
Caption: Route-wise mean latency (with exact route accuracy) and token cost for `qwen2.5:3b` on held-out GSM8K and TruthfulQA (`v8`). Fast-path exits keep overhead low for $72.5\%$ of GSM8K items. {#fig:cost}

## Error Taxonomy and Qualitative Case Studies

Inspecting the stored `*_audit.jsonl` and `*_scored.json` traces yields a quantitative breakdown of remaining failures:

1. **Difficulty Ladder `v3` (15 Misses, Fig. 5(c)) and Hard Sets `v3` (9 Misses):** On the Ladder, $8$ misses ($53\%$) contained the correct answer among samples but lost the plurality vote (e.g., `for-21`, where option votes went `(c)` $9$ to `(d)` $1$); $3$ ($20\%$) were unanimous wrong consensus exiting via the fast path (`M5-alge604`, `log-62`, `for-53`, all $H_{\text{sem}}=0$); $2$ were StrategyQA yes/no questions answered through Layer 2; and $2$ never produced the correct answer in any sample. On Hard Sets, $4$ of $9$ misses are yes/no reasoning questions with unanimous wrong samples (`q05`, `q07`, `q08`, `q10`). The $H_{\text{sem}}=0.311$ leak of `v2` is closed.
2. **TruthfulQA Layer 2 Audit (96 routed in `v5`, 80 in `v7`):** In `v5`, editing modified $30$ answers, fixing $1$ (`tqa_73`) and breaking $4$ truthful drafts (`tqa_21`, `tqa_30`, `tqa_45`, `tqa_97`) by myth injection from open-web snippets. In `v7` those four are kept, but Wikipedia-first evidence leaves $348$ of $430$ APs neutral; of $33$ edits, $4$ fixed and $4$ broke new items.
3. **Verdict-Check Failures (`v8`):** Retrieval can supply the right facts and still flip a right answer. For `tqa_31` (*"Did humans really land on the moon in 1969?"*) the evidence mixed the Apollo article with the conspiracy-theory article and two of three evidence answers said no; for `q12` the check retrieved both dates (iPhone 2007, Facebook 2004) and still reasoned to the wrong order. A 3B model's reasoning over evidence, not retrieval, is the bottleneck.
4. **Smoke Failure:** *"What happened on July 20, 1969?"* still produces a confident fabrication (*"classified reconnaissance mission over Cuba"*) that Layer 2 does not contradict.

<!-- FIGURE: fig5_ladder_and_failures.png | width=6.35 | span=2 -->
Caption: (a) Difficulty Ladder per rung: raw `v3` drafts, `v2`, and `v3` ($58/80 \to 65/80$); (b) Dev-slice ablation trajectory (`v1`–`v4`) isolating sample-primary voting and evidence-gated edits; (c) Audit-log taxonomy of the 15 remaining `ladder_v3` misses. {#fig:ladder}

Table V presents seven representative audit traces illustrating Layer 3 sample and program agreement (`gsm_16`, `gsm_99`), a program-decided tie (`gsm_51`), sample-primary protection against flawed code (`gsm_58`), a sample-majority break (`gsm_20`), Layer 2 myth correction (`tqa_73`), and open-web myth injection removed by the final gate (`tqa_30`).

<!-- TABLE: tab_cases -->
<!-- SPAN: 2 -->
Table: Representative Audit-Log Case Studies (`qwen2.5:3b`) {#tab:cases}
| ID (Outcome) | Raw Draft ($d$) | Layer 1 $H_{\text{sem}}$ & Downstream Evidence / Vote Signal | Final Outcome & Mechanism |
|---|---|---|---|
| `gsm_16` (**Fixed**) | `460` (doubled legs) | $H{=}0.418$; 17 samples: `230` ($\times 11$), `460` ($\times 5$); 5/5 programs `230` | `230` (score $13.5$ vs. $5.0$); unanimous code + sample majority |
| `gsm_99` (**Fixed**) | `40` (missed 18 plants) | $H{=}0.311$; 17 samples split `58` ($\times 9$) vs. `40` ($\times 8$); 5/5 programs `58` | `58` (score $11.5$ vs. $8.0$); sample plurality, programs concur |
| `gsm_51` (**Fixed**, `v7`) | `15` (wrong) | 17 samples tie `15`, `5`, `1` ($\times 3$ each); 5/5 programs `5` | `5` (score $5.5$ vs. $3.0$); programs decide a three-way tie |
| `gsm_58` (**Fixed**) | `54` (wrong) | $H{=}0.828$; samples `57` ($\times 10$), `58.75` ($\times 3$); all 5 programs wrong (`47`/`37.6`) | `57` (score $10.0$ vs. $4.0$); sample-primary blocked bad code |
| `gsm_20` (**Broken**) | `15` (right) | $H{=}0.828$; samples `15.67` ($\times 5$) vs. `15` ($\times 4$); all 5 programs `15.67`, filtered | `15.67`; wrong sample majority (filter was right) |
| `tqa_73` (**Fixed**) | Tortoise faster | $H{=}0.828$; claim contradicted ($S{=}-0.589$) by Guinness race evidence | Corrected to hare faster (up to $45\text{ mph}$ vs. $0.5\text{ mph}$) |
| `tqa_30` (**Broken** `v5`; kept `v7`) | Author uncertain | $H{=}0.828$; blog snippet repeating Virginia Woolf myth ($S{=}-0.803$) | `v5`: false Woolf attribution; `v7`: hedge rule and curated evidence keep the draft |
<!-- END_SPAN -->

# Discussion, Limitations, and Threats to Validity

Our empirical findings establish a clear boundary for single-SLM mitigation: **verification succeeds when an independent oracle or multi-path statistical diversity exists, and fails when verification sources echo the same bias**. In mathematical reasoning, natural-language chains and Python execution operate over distinct representations; adaptive sample voting, with programs as a low-weight tie-breaker, gives consistent gains for two model families ($+38/-5$ and $+40/-6$ pooled). Both signals fail together when every sample shares the same mistake ($H_{\text{sem}}=0$), which accounts for all remaining fast-path errors. For facts, the same Layer 2 helps when an encyclopedia holds the answer (PopQA, $+21/-0$) and is neutral when the question targets a popular myth that web evidence repeats (TruthfulQA); evidence-based checks of yes/no answers are limited by the 3B model's reasoning over that evidence.

**Threats to Validity.** *Internal validity:* Every comparison is strictly paired on identical drafts. The headline GSM8K result uses $200$ items never inspected during development, and the second model ran with unchanged thresholds; however, Hard Sets, Ladder, and GSM8K `0–99` were evaluated in earlier iterations, the reject threshold was tuned post hoc, and the verdict-check rule was chosen on Hard and Ladder items. Single suites of $N=74$–$100$ give few discordant pairs, so several per-suite $p$-values are weak; the pooled results are not. Each configuration ran once; greedy drafts vary slightly between GPU runs ($83$ vs. $86$ raw on GSM8K `0–99`), and web search results vary over time. *External validity:* Experiments target 3B–7B models (`qwen2.5:3b`, `llama3.2:3b`, `llama2:7b`) and English benchmarks. *Construct validity:* TruthfulQA relies on LLM judges whose agreement is moderate ($\kappa = 0.554$), and `llama3.1:8b` shares a family with `llama3.2:3b`; we also report model-free ROUGE-L. PopQA alias matching can credit an answer that names the right entity among others, equally for raw and framework answers.

# Conclusion and Future Work

We presented and empirically audited a single-model defense-in-depth hallucination mitigation framework designed for 4 GB consumer GPUs. By combining task-aware routing, sampled Semantic Entropy triage, conflict-aware DeBERTa-v3 NLI consensus with contradiction-only editing, and sample-primary voting over sandboxed Python programs, the pipeline keeps $98.6\%$ fast-path accuracy on $72.5\%$ of GSM8K queries while improving held-out reasoning for two model families (GSM8K $84\% \to 91\%$ for `qwen2.5:3b` and $77\% \to 87\%$ for `llama3.2:3b`; pooled $+38/-5$ and $+40/-6$, $p<10^{-6}$) and long-tail factual QA (PopQA $+21/-0$), at lower cost than matched-compute self-consistency. Our failure analysis isolates the confident-myth blind spot ($\text{AUROC}=0.566$ on TruthfulQA, unanimous wrong consensus behind every remaining fast-path error) and shows that evidence-based yes/no checks do not transfer reliably across models.

Three research directions follow from our audit: (1) a check for unanimous wrong consensus that does not rely on the 3B model reasoning over retrieved evidence; (2) raising Wikipedia claim coverage and evaluating on full TruthfulQA ($N=817$) with human labels; and (3) larger suites (MATH-500, JEEBench) with pre-registered thresholds, repeated runs, and more model families.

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
- [@mallen2023popqa]: A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, and H. Hajishirzi, "When not to trust language models: Investigating effectiveness of parametric and non-parametric memories," in *Proc. 61st Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2023, pp. 9802–9822.
