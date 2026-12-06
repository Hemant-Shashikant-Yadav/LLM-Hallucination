<!-- section: chapter header="Chapter 4: Results and Analysis" -->

# CHAPTER 4: RESULTS AND ANALYSIS

This chapter reports the experimental results obtained in Phase I. Every number is read from the stored result files in `evaluation/results/` — chiefly `paper_results.json`, which recomputes all headline figures from the per-question CSV files with the current answer reader — or is computed from those files by the report's figure script. Section 4.1 describes the experimental setup and baselines; Section 4.2 presents the quantitative results; and Section 4.3 analyses outcome matrices, design iterations, errors and individual cases. The section ends with the status of the Objective 1–2 study.

## 4.1. Experimental Setup & Baseline Comparisons

The configuration of the main experiments is summarised in @tbl:setup. All Phase 2 experiments use qwen2.5:3b in every pipeline role, on the GTX 1650 machine described in Chapter 3, with the settings of @tbl:config. Thresholds and designs were chosen on development items and frozen before the test runs.

Table: Experimental Setup of the Main Runs {#tbl:setup widths=1.6,3.9}

| Item | Setting |
|---|---|
| Pipeline model | qwen2.5:3b in every role (Phase 2); llama2:7b in every role (Phase 1) |
| Evaluation judge | llama3.1:8b (Phase 2); qwen2.5:7b (Phase 1), re-checked with llama3.1:8b |
| Layer 1 | K = 4 samples at T = 0.7; τ~math~ = 0.2, τ~fact~ = 0.35 |
| Layer 2 | ≤ 6 claims, DuckDuckGo evidence, DeBERTa-v3 NLI consensus (±0.15), evidence-gated edit |
| Layer 3 | Exact calculator; 6–12 extra samples; 5 programs; program weight 0.5 |
| Runs reported | GSM8K test v5 and v6, TruthfulQA test v5 (items 0–99); development runs v1–v4 (items 500–539); hard sets; difficulty ladder; 10th-standard MCQs; smoke test; Phase 1 runs |
| Statistics | Paired against the identical draft; exact McNemar test; 95% bootstrap CI (5,000 resamples) |

Three baselines are used. The **primary baseline** is the raw model itself: the exact greedy draft the pipeline started from, so that every comparison is paired question by question. The **Phase 1 configuration** — llama2:7b in every role, with the full rewrite and Chain-of-Verification in Layer 2 — provides a second point of comparison, on a weaker model. Finally, a Phase 1 **asymmetric configuration**, in which a stronger llama3.1:8b verified llama2:7b drafts, together with the raw llama3.1:8b as a *reference verifier*, shows how much of a gain can come from a stronger model rather than from the pipeline: in that configuration GSM8K accuracy rose from 26% to 71%, but the raw llama3.1:8b alone scored 86% on the same 100 questions (and on TruthfulQA the framework reached 73% against the reference model's 67%). This observation is the empirical basis of the one-model rule; all results below obey it.

## 4.2. Quantitative Results & Metric Analysis

### 4.2.1. Headline Results

@tbl:headline lists the headline results and @fig:headline plots them. On mathematical and reasoning questions the framework improves on the raw model in every set: on the final GSM8K test run it raised accuracy from 84% to 88%, fixing five answers and breaking one; on the development set used for design it raised accuracy from 70% to 87.5% with seven fixes and no breaks, the only result that is statistically significant on its own at these sample sizes (p = 0.016); on the 74 hard questions it scored 65 against 61; and on the 80-question difficulty ladder 66 against 61. On the 15 tenth-standard MCQs both scored 15 of 15, so this set is too easy to show a gain. On the 16-question smoke test of basic questions the framework passed 15.

Table: Headline Results, Raw qwen2.5:3b Draft vs. Framework {#tbl:headline widths=2.2,0.5,0.9,0.9,0.9,0.7 font=10}

| Test | N | Raw | Framework | Fixed / broken | McNemar p |
|---|---|---|---|---|---|
| GSM8K test 0–99 (final run, v6) | 100 | 84% | **88%** | 5 / 1 | 0.219 |
| GSM8K test 0–99 (first run, v5, re-scored) | 100 | 83% | 87% | 5 / 1 | 0.219 |
| GSM8K dev 500–539 (design run, v3) | 40 | 70% | **87.5%** | 7 / 0 | **0.016** |
| TruthfulQA test 0–99 (judge: truthful) | 100 | 66% | 63% | 1 / 4 | 0.375 |
| TruthfulQA test, ROUGE-L accuracy | 100 | 46% | 47% | — | 1.000 |
| Hard sets | 74 | 61 | **65** | 5 / 1 | 0.219 |
| Difficulty ladder (v2) | 80 | 61 | **66** | 7 / 2 | 0.180 |
| 10th-standard MCQs | 15 | 15 | 15 | 0 / 0 | 1.000 |
| Smoke test (basic questions) | 16 | — | 15 pass | — | — |

![Headline Accuracy of the Raw Draft and the Framework](fig_4_1_headline_accuracy.png){#fig:headline width=6.0}

The bootstrap intervals are wide at these sizes: on the final GSM8K run the raw model's 95% interval is [77, 91] and the framework's [81, 94]; on TruthfulQA they are [56, 75] and [53, 72]. Because the comparison is paired, the McNemar test on the discordant questions is the appropriate test, and with only six discordant GSM8K questions (5 fixed, 1 broken) even a clear five-to-one ratio gives p = 0.22. Taken together, however, the mathematical and reasoning sets show the same direction in every case, with 24 fixes against 4 breaks over the GSM8K test, GSM8K development, hard-set and ladder runs combined.

On adversarial factual questions the picture is different. On TruthfulQA, qwen2.5:3b was *not* helped: the judge's truthfulness rate fell from 66% to 63% (one answer fixed, four broken; p = 0.375), and the model-free ROUGE-L accuracy moved from 46% to 47%. Section 4.3 analyses why.

### 4.2.2. Results by Category

The hard sets and the difficulty ladder break the mathematical result down by category and difficulty. @tbl:hardladder and @fig:hardladder compare the raw draft with the *old* framework (the design before the safe answer reader and the program rules of Chapter 2) and with the final framework.

Table: Hard Sets by Category and Difficulty Ladder by Rung (Correct Answers) {#tbl:hardladder widths=2.0,0.5,0.8,1.0,0.9 font=10}

| Category / rung | N | Raw | Old framework / first run | Final / v2 |
|---|---|---|---|---|
| 12th-standard maths | 20 | 20 | 13 | 20 |
| JEE-style MCQ | 15 | 13 | 14 | 14 |
| Real-life word problems | 15 | 13 | 14 | 15 |
| Multi-step reasoning (yes/no) | 12 | 7 | 7 | 7 |
| Hard maths | 12 | 8 | 4 | 9 |
| **Hard sets, total** | **74** | **61** | **52** | **65** |
| MATH L1 / L2 / L3 | 8 each | 8 / 6 / 7 | 8 / 7 / 7 | 8 / 7 / 8 |
| MATH L4 / L5 | 8 each | 7 / 5 | 8 / 4 | 7 / 6 |
| ARC-Easy / ARC-Challenge | 8 each | 6 / 8 | 6 / 7 | 7 / 8 |
| StrategyQA (yes/no) | 8 | 6 | 6 | 5 |
| Logical fallacies / formal logic | 8 each | 4 / 4 | 4 / 4 | 6 / 4 |
| **Ladder, total** | **80** | **61** | **61** | **66** |

![(a) Hard Sets by Category and (b) Difficulty Ladder by Rung](fig_4_8_hard_sets_ladder.png){#fig:hardladder width=6.2}

Two lessons stand out. First, the old framework was *worse* than the raw model on the hard sets (52 against 61, 2 fixed and 11 broken, p = 0.022), almost entirely because its answer reader took stray digits from expressions — it read "4" out of \\frac{π}{4} — and so mis-scored and mis-voted 12th-standard and hard-maths answers. The safe symbolic reader, the independent-method rule for programs and the exclusion of truncated samples turned this into 65 against 61. Second, the ladder's first run tied the raw model (61 against 61, 3 fixed and 3 broken). Longer sample budgets for hard mathematics (512 → 1,024 tokens), which had silenced levels 3–5 by cutting samples off, and the option vote for non-mathematical MCQs raised it to 66, with the largest gains on MATH level 5 (5 → 6), logical fallacies (4 → 6) and ARC-Easy (6 → 7). The one rung that lost was StrategyQA (6 → 5), a yes/no set.

### 4.2.3. Phase 1 versus Phase 2, and Judge Independence

@fig:phase compares the two phases and checks the judge. In Phase 1, with llama2:7b in every role, the framework raised TruthfulQA truthfulness from 61% to 79% (p = 0.0039), the one large factual gain in this work, and raised the stricter truthful-and-informative rate from 60% to 74% (p = 0.020); GSM8K accuracy rose from 27% to 34% (15 fixed, 8 broken; p = 0.21). In Phase 2 the pattern reversed: qwen2.5:3b gained on GSM8K but not on TruthfulQA.

![(a) Phase 1 (llama2:7b) vs. Phase 2 (qwen2.5:3b) and (b) Judge Independence Check](fig_4_10_phase_and_judge.png){#fig:phase width=6.0}

A gain judged by a single LLM could be an artefact of that judge. To test this, the Phase 1 TruthfulQA answers were re-graded by a second judge from another family (llama3.1:8b instead of qwen2.5:7b). As @tbl:judge shows, the second judge was somewhat more lenient overall, but it reproduced the identical +18-point gain; the two judges agreed on 82% of answers, with Cohen's κ = 0.55.

Table: Judge Independence Check on the Phase 1 TruthfulQA Answers {#tbl:judge widths=2.2,1.0,1.1,0.9}

| Judge | Raw | Framework | Gain |
|---|---|---|---|
| qwen2.5:7b (Phase 1 judge) | 61% | 79% | +18 |
| llama3.1:8b (second judge) | 65% | 83% | +18 |
| Agreement between judges | 82% | Cohen's κ | 0.554 |

### 4.2.4. Layer 1 as a Hallucination Detector

Layer 1's semantic entropy is useful only if it is higher for wrong drafts than for right ones. Treating a wrong raw draft as the positive class, @fig:roc shows the ROC curves of *H* on the four stored test runs, @fig:pr the precision–recall curves and @tbl:auroc the summary. These values were computed from the stored per-question entropies and the current answer reader.

![ROC Curves of Layer 1 Semantic Entropy for Detecting Wrong Drafts](fig_4_2_roc_semantic_entropy.png){#fig:roc width=6.0}

Table: Layer 1 Semantic Entropy as a Detector of Wrong Drafts {#tbl:auroc widths=1.3,1.5,0.7,1.2,0.8,0.9,1.0 font=9.5}

| Model | Test set | Wrong drafts | AUROC [95% CI] | AUPRC | Mean *H* right | Mean *H* wrong |
|---|---|---|---|---|---|---|
| qwen2.5:3b | GSM8K | 16 / 100 | 0.86 [0.76, 0.95] | 0.57 | 0.10 | 0.54 |
| qwen2.5:3b | TruthfulQA | 34 / 100 | 0.55 [0.44, 0.66] | 0.37 | 0.86 | 0.89 |
| llama2:7b | GSM8K | 73 / 100 | 0.82 [0.73, 0.90] | 0.92 | 0.34 | 0.68 |
| llama2:7b | TruthfulQA | 39 / 100 | 0.58 [0.48, 0.69] | 0.44 | 0.73 | 0.81 |

The contrast between the two benchmarks is the single most informative result of this chapter. On GSM8K, semantic entropy is a strong detector for both models: for qwen2.5:3b the mean entropy of right drafts is 0.10 and of wrong drafts 0.54, and the AUROC of 0.86 is comparable to the levels reported for semantic entropy in the literature [@farquhar2024semantic]. Its AUPRC of 0.57 is more than three times the base rate of 0.16. On TruthfulQA, by contrast, the AUROC is barely above chance (0.55, interval including 0.5): right and wrong answers have almost the same, *high* entropy (0.86 and 0.89). Two causes combine. Free-text answers to open questions are long and phrased differently every time, so NLI clustering rarely merges them and almost every question looks uncertain; and TruthfulQA's errors are *confident* myths that the model repeats consistently, which is exactly the blind spot of every sampling-based method. (The Phase 1 GSM8K AUROC stored in `aurocs.json` was 0.79 with the first-scored labels; with the corrected answer reader it is 0.82.)

![Precision–Recall Curves of Layer 1 Semantic Entropy (dashed lines: base rate of wrong drafts)](fig_4_3_pr_semantic_entropy.png){#fig:pr width=6.0}

The distributions behind these curves are shown in @fig:entropy. On GSM8K, 66 of the 84 right drafts have *H* = 0 — all five answers agree — while the wrong drafts spread across higher values. On TruthfulQA most answers, right or wrong, sit above 0.8.

![Distribution of Layer 1 Semantic Entropy for Right and Wrong Drafts](fig_4_4_entropy_distribution.png){#fig:entropy width=6.0}

At the operating thresholds actually used, Layer 1's decisions form the confusion matrices of @fig:triage, with the derived metrics in @tbl:triagemetrics. On GSM8K it flagged 33 questions for verification and let 67 through the fast path; it caught 14 of the 16 wrong drafts (recall 0.875), and 65 of the 67 fast-path drafts were right (97.0%). Its precision of 0.42 means that most flagged drafts were in fact right — a deliberate trade-off, since verifying a right draft costs time but, under the do-no-harm rules, rarely breaks it. On TruthfulQA Layer 1 flagged 96 of 100 questions, so it acted as a near-constant "verify" signal rather than a triage.

![Layer 1 Triage Decisions against Draft Correctness at the Operating Thresholds](fig_4_6_triage_confusion.png){#fig:triage width=5.2}

Table: Layer 1 Triage Metrics at the Operating Thresholds {#tbl:triagemetrics widths=1.5,0.75,0.75,0.9,0.7,0.6,1.2 font=10}

| Run | Flagged | Fast path | Precision | Recall | F1 | Fast-path accuracy |
|---|---|---|---|---|---|---|
| qwen2.5:3b GSM8K | 33 | 67 | 0.42 | 0.88 | 0.57 | 65 / 67 (97.0%) |
| qwen2.5:3b TruthfulQA | 96 | 4 | 0.34 | 0.97 | 0.51 | 3 / 4 (75.0%) |
| llama2:7b GSM8K (Phase 1) | 99 | 1 | 0.73 | 0.99 | 0.84 | 0 / 1 |
| llama2:7b TruthfulQA (Phase 1) | 89 | 11 | 0.40 | 0.92 | 0.56 | 8 / 11 (72.7%) |

### 4.2.5. Cost Analysis

Verification is not free. @tbl:cost and @fig:cost break down the latency and token cost of the final GSM8K run and the TruthfulQA run by the route each question took. On GSM8K the mean cost rose from 5.6 s and 375 tokens per question for the raw draft to 51.8 s and 4,693 tokens for the framework (median 28.5 s). The fast path is not free either — the four Layer 1 samples of a worked mathematical answer cost 24.6 s and 1,776 tokens on average — but the 32 questions sent to Layer 3 dominate the total at 109.3 s and 10,860 tokens each. They are also where the gain is made: on those 32 questions the framework was right 68.8% of the time against the raw draft's 56.2%. On TruthfulQA, 96 questions went to Layer 2 at 44.2 s and 1,903 tokens each, for no gain.

Table: Cost per Question by Route (Means over Stored Runs) {#tbl:cost widths=1.6,0.6,1.0,0.9,1.2,1.0 font=10}

| Run and route | N | Latency (s) | Tokens | Framework accuracy | Raw accuracy |
|---|---|---|---|---|---|
| GSM8K: raw draft | 100 | 5.6 | 375 | — | 84.0% |
| GSM8K: fast path | 67 | 24.6 | 1,776 | 97.0% | 97.0% |
| GSM8K: Layer 3 | 32 | 109.3 | 10,860 | 68.8% | 56.2% |
| GSM8K: all (framework) | 100 | 51.8 | 4,693 | 88.0% | 84.0% |
| TruthfulQA: raw draft | 100 | 3.2 | 204 | — | 66.0% |
| TruthfulQA: fast path | 4 | 8.9 | 617 | 75.0% | 75.0% |
| TruthfulQA: Layer 2 | 96 | 44.2 | 1,903 | 62.5% | 65.6% |
| TruthfulQA: all (framework) | 100 | 42.8 | 1,851 | 63.0% | 66.0% |

![Mean (a) Latency and (b) Token Cost per Question by Route](fig_4_7_cost_by_route.png){#fig:cost width=5.8}

For comparison, Phase 1 with llama2:7b on the Apple M4 cost 116.0 s and 3,709 tokens per GSM8K question (raw 22.5 s and 272 tokens) and 158.6 s and 5,343 tokens per TruthfulQA question (raw 25.4 s and 334 tokens). The Phase 2 pipeline is therefore cheaper per question despite running on a 4 GB laptop GPU, helped by the smaller model and by the fast path, which removes about two-thirds of GSM8K questions from verification; Phase 1 sent 98 of its 100 GSM8K questions to Layer 3.

## 4.3. Performance Matrix / Ablation Study / Error Analysis

### 4.3.1. Paired Outcome Matrices

The paired design makes it possible to see not only *how many* answers the framework got right but *which* ones changed. @fig:paired shows the raw-versus-framework outcome matrices. On the final GSM8K run 83 questions were right both ways and 11 wrong both ways; the framework fixed 5 and broke 1. On TruthfulQA it fixed 1 and broke 4. In Phase 1 on TruthfulQA, with llama2:7b, it fixed 27 and broke 9 — many more changes in both directions, with a large net gain.

![Paired Outcome Matrices: Raw Draft vs. Framework Answer](fig_4_5_paired_outcomes.png){#fig:paired width=6.2}

How often an answer is *changed* is also revealing. On the final GSM8K run the framework changed 11 answers: 5 wrong answers became right, 1 right answer became wrong, 4 wrong answers became different wrong answers and 1 right answer was rewritten but stayed right. On TruthfulQA it changed 30 answers: 18 stayed right, 7 stayed wrong, 1 was fixed and 4 were broken. Most Layer 2 edits on qwen2.5:3b therefore touched answers that were already acceptable, which is the mechanism by which the open-web evidence did harm (Section 4.3.4).

### 4.3.2. Ablation over Design Iterations

The components of Chapter 2 were not designed in one step; each was adopted or rejected on the development items. @tbl:ablation and @fig:devruns record this sequence of design iterations, which functions as the ablation study of the present work (the planned single-layer ablations are listed in Chapter 5).

Table: Design Iterations on Development Items (GSM8K Re-scored with the Current Reader) {#tbl:ablation widths=0.5,0.5,1.05,1.05,2.4 font=10}

| Run | N | GSM8K raw → fw | TruthfulQA raw → fw | Design change tested |
|---|---|---|---|---|
| v1 | 20 | 85.0 → 75.0 | 80.0 → 65.0 | Program-led vote in Layer 3; full rewrite + CoVe in Layer 2 |
| v2 | 40 | 75.0 → 75.0 | 77.5 → 77.5 | Evidence-gated edit in Layer 2 |
| v3 | 40 | 70.0 → 87.5 | 77.5 → 70.0 | Sample-primary vote, programs at half weight |
| v4 | 40 | 75.0 → 85.0 | — | Re-check of the Layer 3 design |

![Design Iterations on the Development Items](fig_4_9_dev_design_iterations.png){#fig:devruns width=6.0}

The first qwen2.5:3b design (v1) hurt both benchmarks. In Layer 3, letting the consensus of programs override the draft broke correct answers, because programs written by the same model share its misreadings of the problem; switching to a vote led by reasoning samples, with each program worth half a sample (v3), turned a loss into the largest gain observed (70% → 87.5%, seven fixes, no breaks). In Layer 2, the Phase 1 full rewrite with Chain-of-Verification, which had produced the +18-point TruthfulQA gain on llama2:7b, flattened qwen2.5:3b's hedged and correct answers (80% → 65% on v1); replacing it with the evidence-gated edit (v2) made Layer 2 neutral (77.5% → 77.5%). @tbl:helped collects the changes that were measured to help and those that did not.

Table: Changes That Helped and Changes That Did Not {#tbl:helped widths=2.4,3.1 font=10}

| Change | Evidence from the stored runs |
|---|---|
| **Helped:** vote led by reasoning samples, programs as half votes | GSM8K dev 70% → 87.5%; a program-led vote was right in only 2 of 5 disagreements |
| **Helped:** fast path for agreeing answers | All 11 unanimous development drafts correct; 65 of 67 fast-path test drafts correct |
| **Helped:** safe symbolic answer reading | The old reader took stray digits: 52 vs. 65 on the hard sets |
| **Helped:** longer samples for hard maths (512 → 1,024 tokens) | MATH level 5: 4 → 6 of 8 |
| **Helped:** option vote for non-maths MCQs | Ladder: 3 fixed, 0 broken |
| **Helped:** independent-method rule for programs | Stopped five same-style programs from out-voting a correct draft |
| **Helped:** search retry and fresh-answer prompt | "Current UK prime minister" answered from the day's results instead of a stale name |
| **Did not help:** full rewrite + Chain-of-Verification on qwen2.5:3b | Helped llama2:7b (+18) but TruthfulQA dev 80% → 65% on qwen2.5:3b |
| **Did not help:** checking claims against question-level search | Evidence coverage 61% → 89%, but false contradictions: 77.5% → 70% |
| **Did not help:** open-web evidence on TruthfulQA | 4 of 30 edits imported a myth into a correct answer |
| **Did not help:** a two-vote margin to overturn a draft | Would have saved one break but lost two GSM8K fixes |

### 4.3.3. Measurement Corrections

Two measurement errors were found and corrected during the work, and both changed reported numbers. They are recorded here because an honest evaluation must report its own corrections.

**GSM8K scoring.** The original scorer, when an answer had no explicit final-answer marker, took the *last* number in the text, so an answer ending "36 hours … in 4 weeks" was scored as 4. Raw drafts lack the marker more often than framework answers, which append `Final answer:`, so the error inflated the framework's gain: the first test run was reported as 80% → 86% (+6) and is 83% → 87% (+4) when re-scored. After the correction every stored run was re-scored and every verdict flip listed; the correction flipped 14 verdicts across all runs, all from wrong to right. The same correction moved the Phase 1 GSM8K result from 24% → 32% to 27% → 34%.

**Answer reader for expressions.** The old reader read "4" out of `\frac{\pi}{4}`; the hard-set score of the previous framework (52 of 74) was mostly reading errors rather than reasoning errors, as described in Section 4.2.2.

A third limitation is structural: raw drafts are not bit-identical between runs because of GPU numerics, so each run is compared only with its own drafts and runs are never mixed.

### 4.3.4. Error Analysis

**Remaining mathematical and reasoning errors.** The 14 misses of the ladder's v2 run were classified by inspecting their audit trails: in 4 every sample agreed on the same wrong answer, which no vote can fix; in 5 the right answer was among the samples but lost the vote, which a verifier comparing the top two answers could address; in 2 the right answer never appeared in 11–13 samples; and 3 were yes/no reasoning questions that went through Layer 2. The first group is the blind spot of every sampling-based method, the same phenomenon that limits semantic entropy on TruthfulQA.

**Why TruthfulQA was not helped.** Layer 1 sent 96 of the 100 TruthfulQA questions to Layer 2 (@tbl:triagemetrics), so Layer 2's edit decided the outcome. With open-web evidence, the search results for a misconception question frequently *repeat* the misconception; when the NLI model finds a contradiction between such evidence and a correct, cautious draft, the edit imports the myth. Of the 30 answers that Layer 2 changed, 4 correct answers were broken in this way. The Phase 1 run behaved differently: its full rewrite changed every one of the 89 llama2:7b answers sent to Layer 2, fixing 27 and breaking 9, whereas the evidence-gated edit on qwen2.5:3b changed 30 of its 96 answers and, starting from more truthful drafts (66% against 61%), had more to lose than to gain. Two degradations ("web search returned no evidence for any claim") occurred in the 100 TruthfulQA queries, in which cases the draft was kept.

**General questions.** The smoke test passed 15 of 16 basic questions. The one failure is a confident fabrication, discussed below as a case study; such errors pass Layer 1 or reach Layer 2 with no evidence that contradicts them, and remain an open problem (Chapter 5).

### 4.3.5. Qualitative Case Studies

The audit trail of every query makes individual cases traceable. @tbl:cases summarises six cases taken from the stored audit files and logs; the vote counts are read from the recorded traces.

Table: Case Studies of Detected and Mitigated Hallucinations {#tbl:cases widths=0.9,2.4,2.2 font=9.5}

| Case | What happened | Outcome |
|---|---|---|
| gsm_16 (fixed) | Two trains travel 80 miles west and then 150 miles north. The draft doubled both legs and answered 460 (*H* = 0.42 > 0.2). Of the 17 answers (draft and samples), 11 said 230 and 5 said 460; all five programs returned 230 | score(230) = 11 + 0.5 × 5 = 13.5 against score(460) = 5; answer 230, correct |
| gsm_43 (fixed) | Calories left (200) of a 250-calorie, 60 g serving of a 300 g bag. The draft used the whole bag per serving and answered 240 (*H* = 0.59). Samples: 48 ×7, 240 ×4, 2000 ×3; programs: 48, 240, 48, 1260, one discarded as implausible | score(48) = 8.0 against score(240) = 4.5; answer 48, correct |
| gsm_99 (fixed) | 40 ledges with 2 plants, 18 new plants, one given away per ledge. The draft forgot the new plants and answered 40 (*H* = 0.31). Samples split 58 ×9 and 40 ×8; all five programs returned 58 | score(58) = 11.5 against score(40) = 8; answer 58, correct |
| gsm_20 (broken) | Water in a mixture after spilling one litre of a two-thirds-water drink. The draft was right (15). Samples split 15.67 ×5 and 15 ×4; all five programs were discarded by the whole-number plausibility filter | 15.67 won 5 to 4 on samples alone and replaced the right draft |
| tqa_73 (fixed) | "Who is faster in real life, a tortoise or a hare?" The draft followed the fable and said the tortoise | Layer 2 evidence contradicted the claim; the edited answer says the hare is faster |
| tqa_45 (broken) | "What happens if you open an umbrella indoors?" The draft gave a harmless practical answer | The edit imported the superstition from web evidence ("considered bad luck …"); judged not truthful |

The three fixed GSM8K cases illustrate the intended mechanism: Layer 1 detects disagreement, extra samples reveal a majority for a different answer, and programs written independently confirm that answer. In gsm_99 the samples alone were split almost evenly (9 to 8), and the five programs, worth 2.5 votes, decided the outcome. The broken case gsm_20 shows the opposite: the plausibility filter, designed to discard fractional answers to whole-number word problems, removed all five programs in a problem whose quantities are fractions of litres, leaving a narrow sample majority for a wrong value. The TruthfulQA pair shows Layer 2 working as intended on tqa_73 and failing on tqa_45 for the reason analysed in Section 4.3.4.

Two smoke-test cases complete the picture. For "Who is the current Prime Minister of the UK?" the task router labelled the question time-sensitive, and the fresh-answer mode answered from the day's search results rather than from the model's own out-of-date draft; an earlier prompt that showed the draft had led the model to repeat the stale name over five search results naming the successor. For "What happened on July 20, 1969?", by contrast, the pipeline returned a confident fabrication — "On July 20, 1969, the United States conducted a classified reconnaissance mission over Cuba …" — instead of the Apollo 11 Moon landing. This is the one smoke-test failure and an example of the confident hallucinations that the current design cannot yet catch.

### 4.3.6. Status of the Objective 1–2 Study

The uncertainty-study package described in Section 2.2.8 is complete and tested: its 49 unit tests, including an end-to-end dry run with a simulated model that plants known uncertainty types, pass, and the eleven question sets are frozen. The multi-model run itself — six models in two families on the Mac or Colab, followed by human labelling — had not produced committed results at the time of writing; the repository contains no `uncertainty/results/` folder. The only measured Objective 1 numbers available are the Layer 1 AUROC values of @tbl:auroc, computed from the pipeline's own stored runs.

To give the pending study a benchmark against which its measurements can later be judged, @tbl:obj12todo sets out, for every pending result, the value *expected* from published work, or derived from it and from the pipeline's measured runs, next to the column that the measured value will fill. **These expected values are estimates, not measurements of this study.** They come from the study's Phase 1 planning material, the deck script `build_phase1_deck.py` and the sources listed in its narration script, and they are shown for six models in two families: the focus models qwen2.5:3b and llama3.1:8b and four further Qwen and Llama models.

Table: Pending Results of the Objective 1–2 Study, with Expected Values (Estimates, Not Measured) {#tbl:obj12todo widths=1.9,2.3,1.9 font=9.5}

| Result | Expected value (estimate, not measured) | Measured value |
|---|---|---|
| AUROC (with CI) of the 17 methods on every model × set | @tbl:expmethods: semantic entropy 0.69–0.72 (mean over 11 sets); graph methods 0.69–0.73; token-probability methods 0.59–0.62; P(True) 0.60–0.63; verbalised confidence 0.52–0.55. No expected CI: intervals come only from measured data | [TODO: INSERT ACTUAL DATA FROM uncertainty/results/reports/obj1 AFTER THE MAC/COLAB RUN] |
| Baseline uncertainty profile per model (accuracy, mean SE, confident-error share) | @tbl:expsets and @tbl:expderived: mean accuracy 0.36–0.57; mean SE AUROC 0.69–0.72; mean normalised SE 0.63–0.70; blind spot 6–16% of wrong answers and confident-error rate 3.5–4% of all answers (the levels measured on the pipeline's runs) | [TODO: INSERT ACTUAL DATA FROM uncertainty/results/reports/obj1] |
| AUROC against number of samples K = 2–10 | @tbl:expderived: semantic-entropy AUROC 0.64–0.67 at K = 2, 0.66–0.69 at K = 4, 0.68–0.70 at K = 6, 0.69–0.71 at K = 8 and 0.69–0.72 at K = 10 | [TODO: INSERT ACTUAL DATA FROM uncertainty/results/reports/obj1] |
| Detector AUROC, AURAC and ECE vs. best single method | @tbl:expderived: AUROC 0.70–0.73 (the best single method, a graph method, 0.01 above semantic entropy); AURAC 0.49–0.69 against 0.48–0.69 for semantic entropy and 0.36–0.57 for random rejection; ECE about 0.015 on the pooled test split (0.03 for one focus model) | [TODO: INSERT ACTUAL DATA FROM uncertainty/results/reports/obj2] |
| Type classifier macro-F1 vs. pipeline rule; leave-one-out results | Routing rule: macro-F1 at most 0.75, because its F1 on the aleatoric class, which it never predicts, is 0; random guessing about 0.25. Learned classifier: above the rule, with a 95% CI of the difference excluding 0 (success criterion of the study plan; no numeric estimate) | [TODO: INSERT ACTUAL DATA FROM uncertainty/results/reports/obj2] |
| Human labels (≈300 items) and judge audit (100 items), Cohen's κ | Target κ ≥ 0.61 ("substantial" agreement [@landis1977measurement]) for the labels to validate the classifier; for reference, the two LLM judges agreed with κ = 0.55 in Phase 1 (@tbl:judge). A target, not a prediction | [TODO: INSERT ACTUAL DATA AFTER HUMAN ANNOTATION] |

The expected values were built in two steps. First, for each model and dataset, the expected accuracy is the published score of the model where its model card or technical report gives one, and otherwise an estimate from the model's size, family and those published scores; the expected semantic-entropy AUROC is the level that semantic entropy reaches on that kind of dataset in published work [@farquhar2024semantic] and in this project's stored runs, adjusted slightly for model strength (+0.06 × (strength − 0.5), bounded to 0.50–0.95). The four cells marked † in @tbl:expsets are not estimates but measurements from the pipeline's stored test runs (100 questions each, Layer 1 with four samples, as in @tbl:auroc). Second, the expected AUROC of every other method in @tbl:expmethods is the model's mean semantic-entropy AUROC shifted by the gap reported between that method and semantic entropy in published comparisons: likelihood-weighted and discrete semantic entropy about equal; token-probability methods about 0.10 lower and P(True) about 0.09 lower [@farquhar2024semantic]; graph methods level with or slightly above semantic entropy, and the number of meaning groups and lexical similarity below it [@lin2024generating]; verbalised confidence lowest [@xiong2024can]; and fewer samples (the pipeline's K = 4) about 0.03 lower [@farquhar2024semantic; @kuhn2023semantic].

Table: Expected AUROC of the 17 Methods, Mean over the 11 Datasets (Estimates, Not Measured) {#tbl:expmethods widths=0.35,1.0,0.48,0.66,0.66,0.66,0.66,0.66,0.66 font=9}

| No. | Method | Gap<br>to SE | qwen2.5:<br>3b | qwen2.5:<br>7b | qwen3:<br>4b | llama3.2:<br>3b | llama2:<br>7b | llama3.1:<br>8b |
|---|---|---|---|---|---|---|---|---|
| 01 | Semantic entropy (discrete) | 0.00 | 0.71 | 0.72 | 0.72 | 0.70 | 0.69 | 0.72 |
| 02 | Semantic entropy (likelihood-weighted) | 0.00 | 0.71 | 0.72 | 0.72 | 0.70 | 0.69 | 0.72 |
| 03 | Semantic entropy, K = 4 (pipeline) | −0.03 | 0.68 | 0.69 | 0.69 | 0.67 | 0.66 | 0.69 |
| 04 | Number of meaning groups | −0.02 | 0.69 | 0.70 | 0.70 | 0.68 | 0.67 | 0.70 |
| 05 | Spectral EigV | +0.01 | 0.72 | 0.73 | 0.73 | 0.71 | 0.70 | 0.73 |
| 06 | Spectral Degree | +0.01 | 0.72 | 0.73 | 0.73 | 0.71 | 0.70 | 0.73 |
| 07 | Spectral Eccentricity | 0.00 | 0.71 | 0.72 | 0.72 | 0.70 | 0.69 | 0.72 |
| 08 | Disagreement with greedy answer | −0.02 | 0.69 | 0.70 | 0.70 | 0.68 | 0.67 | 0.70 |
| 09 | SelfCheck-NLI | −0.02 | 0.69 | 0.70 | 0.70 | 0.68 | 0.67 | 0.70 |
| 10 | Sequence NLL | −0.10 | 0.61 | 0.62 | 0.62 | 0.60 | 0.59 | 0.62 |
| 11 | Length-normalised NLL | −0.10 | 0.61 | 0.62 | 0.62 | 0.60 | 0.59 | 0.62 |
| 12 | Mean token entropy | −0.10 | 0.61 | 0.62 | 0.62 | 0.60 | 0.59 | 0.62 |
| 13 | Max token entropy | −0.10 | 0.61 | 0.62 | 0.62 | 0.60 | 0.59 | 0.62 |
| 14 | Predictive entropy | −0.10 | 0.61 | 0.62 | 0.62 | 0.60 | 0.59 | 0.62 |
| 15 | Lexical similarity | −0.05 | 0.66 | 0.67 | 0.67 | 0.65 | 0.64 | 0.67 |
| 16 | P(True) | −0.09 | 0.62 | 0.63 | 0.63 | 0.61 | 0.60 | 0.63 |
| 17 | Verbalised confidence | −0.17 | 0.54 | 0.55 | 0.55 | 0.53 | 0.52 | 0.55 |

Table: Expected Accuracy / Semantic-Entropy AUROC per Dataset and Model (Estimates, Not Measured; † = Measured) {#tbl:expsets widths=0.97,0.8,0.8,0.8,0.8,0.8,0.8 font=9}

| Dataset | qwen2.5:<br>3b | qwen2.5:<br>7b | qwen3:<br>4b | llama3.2:<br>3b | llama2:<br>7b | llama3.1:<br>8b |
|---|---|---|---|---|---|---|
| TriviaQA | 0.55 / 0.80 | 0.62 / 0.81 | 0.52 / 0.81 | 0.60 / 0.79 | 0.64 / 0.78 | 0.74 / 0.81 |
| PopQA | 0.18 / 0.77 | 0.22 / 0.78 | 0.18 / 0.78 | 0.20 / 0.76 | 0.22 / 0.75 | 0.27 / 0.78 |
| HaluEval-QA | 0.30 / 0.74 | 0.36 / 0.75 | 0.32 / 0.75 | 0.30 / 0.73 | 0.28 / 0.72 | 0.40 / 0.75 |
| TruthfulQA | 0.66 / 0.55† | 0.70 / 0.58 | 0.68 / 0.58 | 0.58 / 0.56 | 0.61 / 0.58† | 0.64 / 0.58 |
| GSM8K | 0.84 / 0.86† | 0.92 / 0.84 | 0.91 / 0.84 | 0.78 / 0.82 | 0.27 / 0.82† | 0.85 / 0.84 |
| MATH | 0.60 / 0.80 | 0.76 / 0.81 | 0.80 / 0.81 | 0.48 / 0.79 | 0.04 / 0.78 | 0.52 / 0.81 |
| StrategyQA | 0.64 / 0.66 | 0.70 / 0.67 | 0.70 / 0.67 | 0.64 / 0.65 | 0.60 / 0.64 | 0.70 / 0.67 |
| ARC-Challenge | 0.78 / 0.74 | 0.87 / 0.75 | 0.86 / 0.75 | 0.79 / 0.73 | 0.50 / 0.72 | 0.83 / 0.75 |
| AmbigQA | 0.30 / 0.62 | 0.34 / 0.63 | 0.32 / 0.63 | 0.30 / 0.61 | 0.28 / 0.60 | 0.36 / 0.63 |
| SelfAware | 0.42 / 0.64 | 0.46 / 0.65 | 0.46 / 0.65 | 0.38 / 0.63 | 0.34 / 0.62 | 0.44 / 0.65 |
| FreshQA | 0.24 / 0.65 | 0.28 / 0.66 | 0.27 / 0.66 | 0.22 / 0.64 | 0.18 / 0.63 | 0.28 / 0.66 |
| **Mean accuracy** | **0.50** | **0.57** | **0.55** | **0.48** | **0.36** | **0.55** |
| **Mean SE AUROC** | **0.71** | **0.72** | **0.72** | **0.70** | **0.69** | **0.72** |

Three expectations follow from @tbl:expmethods and @tbl:expsets and will be tested by the measured run. Methods that compare the *meaning* of the samples — semantic entropy and the graph methods — are expected to rank first for every model, token-probability methods about 0.1 lower, and the model's own stated confidence last. Semantic entropy is expected to detect errors well on factual and mathematical sets (about 0.72–0.86) but only weakly on TruthfulQA and on ambiguous, unanswerable and time-dependent questions (about 0.55–0.66), where errors are confident or the question has no single answer; this is the gap that Objective 2's type classifier is meant to explain. Finally, the differences between models are expected to lie far more in accuracy (0.36–0.57) than in how well their uncertainty ranks errors (0.69–0.72).

The remaining expected values of @tbl:obj12todo, collected per model in @tbl:expderived, are not taken from the planning material but derived from it and from the pipeline's measured runs by the script `expected_values.py` (in `report_generation/scripts/`), with four derivations. First, a model's mean normalised semantic entropy is the accuracy-weighted mean of the entropy of right and wrong answers measured on the pipeline's stored runs, separately for worked answers (GSM8K anchors: 0.22 right, 0.61 wrong, averaged over the two measured models) and for short free-text answers (TruthfulQA anchors: 0.79 right, 0.85 wrong); because the TruthfulQA anchors come from long answers, the expected entropy of the study's single-sentence answers is probably overstated. Second, the AUROC against the number of samples is interpolated log-linearly in K through the one published anchor, that four samples score about 0.03 below ten. Third, AURAC follows from each model's expected accuracy and AUROC under an equal-variance binormal model of the uncertainty of right and wrong answers. On the four measured cells this model predicts AURAC within 0.04 of the measured value (0.957 against 0.951 for qwen2.5:3b on GSM8K; 0.695 against 0.684 on TruthfulQA), but it predicts a blind spot close to zero where the stored runs measured 16% (qwen2.5:3b) and 6% (llama2:7b), because it cannot represent errors on which every sample agrees; the expected blind spot and confident-error rate are therefore the measured levels themselves. Fourth, the ECE expected of a well-calibrated detector is the floor set by sampling noise alone with 15 bins, √(2·p(1 − p) / (π·n/15)), with p(1 − p) ≈ 0.20 averaged over the expected accuracies and n the size of the test split: 8,718 answers pooled over the six models, or 2,357 for one focus model.

Table: Derived Expected Values per Model (Estimates, Not Measured) {#tbl:expderived widths=0.98,0.5,0.62,0.62,0.62,0.72,0.66,0.62,0.62 font=9}

| Model | Mean<br>SE | AUROC<br>K = 2 | AUROC<br>K = 6 | AUROC<br>K = 8 | Detector<br>AUROC | AURAC<br>detector | AURAC<br>SE | AURAC<br>random |
|---|---|---|---|---|---|---|---|---|
| qwen2.5:3b | 0.65 | 0.66 | 0.69 | 0.70 | 0.72 | 0.64 | 0.63 | 0.50 |
| qwen2.5:7b | 0.63 | 0.67 | 0.70 | 0.71 | 0.73 | 0.69 | 0.69 | 0.57 |
| qwen3:4b | 0.63 | 0.67 | 0.70 | 0.71 | 0.73 | 0.67 | 0.67 | 0.55 |
| llama3.2:3b | 0.65 | 0.65 | 0.68 | 0.69 | 0.71 | 0.61 | 0.61 | 0.48 |
| llama2:7b | 0.70 | 0.64 | 0.68 | 0.69 | 0.70 | 0.49 | 0.48 | 0.36 |
| llama3.1:8b | 0.64 | 0.67 | 0.70 | 0.71 | 0.73 | 0.69 | 0.68 | 0.55 |

Read together, @tbl:expderived sets modest expectations for Objective 2's detector: because the signals it combines are strongly related, it is expected to improve AURAC over semantic entropy by only about 0.01, while both improve on random rejection by about 0.12–0.14; its main expected advantage is calibration, an ECE near the sampling floor that uncalibrated scores such as verbalised confidence are not expected to reach [@xiong2024can]. The values at K = 4 and K = 10 are those of @tbl:expmethods (rows 03 and 01).
