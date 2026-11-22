<!--
Front matter that follows the pages imported from templates/first_pages.docx.docx
(Title page, Certificate, Dissertation Approval Sheet, Declaration, Acknowledgement).
Markdown conventions used by scripts/build_docx.py are listed in report_generation/README.md.
-->

<!-- section: front -->

<!-- toc -->

<!-- pagebreak -->

# ABSTRACT {.front}

Large language models (LLMs) write fluent answers but also produce *hallucinations*: confident statements that are unsupported or false. Small models that run on commodity hardware are especially prone to them: they miscalculate word problems, repeat misconceptions and give out-of-date facts. This dissertation asks whether a verification pipeline wrapped around one small local model can make it more accurate without using a larger model anywhere.

The proposed defence-in-depth framework is an asynchronous Python service (FastAPI over a local Ollama server) in which one model, qwen2.5:3b, plays every role. A greedy draft is routed by task type and triaged by Layer 1, which draws four further samples and measures their semantic entropy. Confident drafts return at once through a fast path. Uncertain choice questions are settled by a self-consistency vote; uncertain factual answers go to Layer 2, which extracts atomic claims, retrieves web evidence and weighs it with a DeBERTa-v3 inference consensus before editing only contradicted claims; uncertain mathematical answers go to Layer 3, which votes over reasoning samples and sandboxed Python programs. A draft changes only on evidence. Evaluation is paired against the identical draft, with an independent judge, bootstrap intervals and exact McNemar tests.

On 100 GSM8K test questions the framework raised accuracy from 84% to 88% (5 fixed, 1 broken); on 40 development questions from 70% to 87.5% (p = 0.016); on 74 hard mathematics and reasoning questions from 61 to 65 correct; and on an 80-question difficulty ladder from 61 to 66. On adversarial TruthfulQA questions it did not help qwen2.5:3b (66% to 63% truthful), whereas the Phase 1 design raised llama2:7b from 61% to 79% (p = 0.004). Semantic entropy separated wrong from right drafts with an AUROC of 0.86 on GSM8K but only 0.55 on TruthfulQA, and the mean cost per GSM8K question rose from 5.6 s to 51.8 s. The work contributes an audited, reproducible mitigation pipeline, a frozen evaluation suite and a framework for measuring and classifying uncertainty whose multi-model study is the next phase.

**Keywords:** hallucination mitigation, large language models, semantic entropy, natural language inference, retrieval-augmented verification, self-consistency, program-aided reasoning, uncertainty quantification.

<!-- pagebreak -->

# LIST OF FIGURES {.front}

<!-- lof -->

<!-- pagebreak -->

# LIST OF TABLES {.front}

<!-- lot -->

<!-- pagebreak -->

# LIST OF ABBREVIATIONS {.front}

Table: List of Abbreviations {#tbl:abbrev widths=1.3,4.2 nonumber}

| Abbreviation | Expansion |
|---|---|
| AI | Artificial Intelligence |
| AP | Atomic Proposition |
| API | Application Programming Interface |
| ARC | AI2 Reasoning Challenge |
| AUPRC | Area Under the Precision–Recall Curve |
| AURAC | Area Under the Rejection–Accuracy Curve |
| AUROC | Area Under the Receiver Operating Characteristic Curve |
| CI | Confidence Interval |
| CoT | Chain-of-Thought |
| CoVe | Chain-of-Verification |
| CPU | Central Processing Unit |
| CSV | Comma-Separated Values |
| DeBERTa | Decoding-enhanced BERT with disentangled Attention |
| ECE | Expected Calibration Error |
| EigV | Eigenvalue-based (spectral) uncertainty |
| FN / FP | False Negative / False Positive |
| GPU | Graphics Processing Unit |
| GSM8K | Grade School Math 8K benchmark |
| HTTP | Hypertext Transfer Protocol |
| JEE | Joint Entrance Examination |
| JSON | JavaScript Object Notation |
| LCS | Longest Common Subsequence |
| LLM | Large Language Model |
| LR | Logistic Regression |
| MATH | Competition Mathematics benchmark (Hendrycks et al.) |
| MCQ | Multiple-Choice Question |
| MPS | Metal Performance Shaders (Apple GPU back-end) |
| NLI | Natural Language Inference |
| NLL | Negative Log-Likelihood |
| PAL | Program-Aided Language model |
| PE | Predictive Entropy |
| PR | Precision–Recall |
| PRR | Prediction Rejection Ratio |
| QA | Question Answering |
| RAG | Retrieval-Augmented Generation |
| RAM | Random-Access Memory |
| RARR | Retrofit Attribution using Research and Revision |
| ROC | Receiver Operating Characteristic |
| ROUGE-L | Recall-Oriented Understudy for Gisting Evaluation (Longest common subsequence) |
| SE | Semantic Entropy |
| SEP | Semantic Entropy Probe |
| SDK | Software Development Kit |
| TN / TP | True Negative / True Positive |
| UQ | Uncertainty Quantification |
| VRAM | Video Random-Access Memory |

<!-- pagebreak -->

# LIST OF SYMBOLS {.front}

Table: List of Symbols {#tbl:symbols widths=1.2,4.3 nonumber}

| Symbol | Meaning |
|---|---|
| *q* | User question (prompt) |
| *d* | Greedy draft answer (temperature 0); also the raw-model baseline |
| *K* | Number of additional Layer 1 samples (K = 4 in the pipeline; K = 10 in the uncertainty study) |
| *N* | Number of answers clustered in Layer 1 (the draft plus the samples that were not cut off) |
| *T* | Sampling temperature (0.7 for Layer 1 samples; 1.0 in the uncertainty study) |
| *c*, *C* | A meaning cluster and the set of clusters |
| *n*~c~ | Number of answers in cluster *c* |
| *p*(*c*) | Empirical probability of cluster *c*, *n*~c~ / *N* |
| *H* | Normalised discrete semantic entropy, 0 ≤ *H* ≤ 1 |
| τ | Fast-path threshold (τ~math~ = 0.2, τ~fact~ = 0.35) |
| *S* | Weighted NLI consensus score of a claim, −1 ≤ *S* ≤ 1 |
| *w*~j~ | Relevance weight of evidence passage *j* (web 0.7, Wikipedia 0.9) |
| *P*~e~, *P*~c~, *P*~n~ | NLI probabilities of entailment, contradiction and neutrality |
| θ~acc~, θ~rej~ | Consensus thresholds for supported (+0.15) and contradicted (−0.15) claims |
| *n*~s~(*a*), *n*~p~(*a*) | Number of samples and of valid programs giving answer *a* |
| λ | Vote weight of one program relative to one sample (0.5) |
| score(*a*) | Layer 3 vote score of answer *a* |
| *a*\* | Winning answer of a vote |
| *m* | Number of stochastic samples in the uncertainty study |
| *L* | Number of tokens in an answer |
| *p*(*t*~i~) | Model probability of token *t*~i~ |
| *W*, *D*, *L*~G~ | Similarity matrix, degree matrix and normalised graph Laplacian of the samples |
| λ~k~ | *k*-th eigenvalue of *L*~G~ |
| TPR, FPR | True-positive and false-positive rates |
| *n*~10~, *n*~01~ | Paired counts: raw right and framework wrong (broken); raw wrong and framework right (fixed) |
| κ | Cohen's kappa (inter-judge agreement) |
| *B* | Number of bootstrap resamples |
