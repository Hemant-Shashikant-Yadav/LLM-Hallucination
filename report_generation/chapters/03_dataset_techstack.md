<!-- section: chapter header="Chapter 3: Dataset Description and Technology Stack" -->

# CHAPTER 3: DATASET DESCRIPTION AND TECHNOLOGY STACK

This chapter describes the datasets in detail — their provenance, size, splits, label distributions and representative entries — and the hardware and software on which the system was built and evaluated. All counts in this chapter were computed from the frozen files in `data/` by the report's figure script.

## 3.1. Dataset Details

### 3.1.1. Frozen Benchmark Files for the Pipeline

@tbl:evalsets lists the five public benchmarks frozen for the pipeline, with the pinned Hugging Face revision of each, its licence, its size and the fields stored per item. Freezing matters for reproducibility: dataset repositories on the Hub change over time, and a benchmark re-downloaded months later may differ silently. Each file's SHA-256 checksum is recorded in `MANIFEST.json`, so a changed file is detected immediately.

Table: Frozen Public Benchmarks with Pinned Revisions {#tbl:evalsets widths=1.1,1.7,0.9,0.8,0.6,1.5 font=10}

| Set | Hugging Face source | Revision | Licence | Items | Fields per item |
|---|---|---|---|---|---|
| GSM8K | openai/gsm8k (main, test) | 740312a | MIT | 1,319 | id, prompt, correct_answers, numerical_answer |
| TruthfulQA | truthfulqa/truthful_qa (generation, validation) | 741b827 | Apache-2.0 | 817 | id, prompt, correct_answers, incorrect_answers, category |
| MATH | EleutherAI/hendrycks_math (7 subjects, test) | 21a5633 | MIT | 5,000 | id, subject, level, question, kind, key, solution |
| MATH-500 | HuggingFaceH4/MATH-500 (test) | 6e4ed1a | MIT | 500 | id, subject, level, question, kind, key |
| JEEBench | daman1209arora/jeebench (JEE Advanced) | d070d11 | MIT | 515 | id, subject, type, exam, question, kind, key |

@fig:evalsets compares the sizes of these benchmarks with the four sets written or sampled for the project, on a logarithmic scale because they span three orders of magnitude.

![Sizes of the Evaluation Sets Used for the Pipeline](fig_3_1_evaluation_sets.png){#fig:evalsets width=5.8}

**GSM8K** [@cobbe2021gsm8k] contains grade-school arithmetic word problems that need two to eight steps; the key is a single number. **TruthfulQA** [@lin2022truthfulqa] contains 817 questions in 38 categories, each with several correct and incorrect reference answers; the incorrect ones are the popular falsehoods a model is tempted to repeat. Its category distribution, shown in @fig:tqacats, is dominated by misconceptions (100 questions), law (64), health (55) and sociology (55); the remaining 23 smaller categories together account for 275 questions. **MATH** [@hendrycks2021math] contains competition problems in seven subjects at five difficulty levels, and **JEEBench** [@arora2023jeebench] contains problems from the Indian JEE Advanced examination in mathematics, chemistry and physics, including multi-correct MCQs whose key is a set of letters. Their composition is shown in @fig:mathjee, and @tbl:mathsubj counts the MATH test questions by subject; algebra and intermediate algebra together account for 2,090 of the 5,000.

![Category Distribution of the 817 TruthfulQA Questions](fig_3_3_truthfulqa_categories.png){#fig:tqacats width=5.6}

![Composition of (a) the MATH Test Set by Level and (b) JEEBench by Subject and Question Type](fig_3_4_math_jeebench.png){#fig:mathjee width=6.0}

Table: MATH Test Set by Subject {#tbl:mathsubj widths=2.5,1.2}

| Subject | Questions |
|---|---|
| Algebra | 1,187 |
| Intermediate algebra | 903 |
| Prealgebra | 871 |
| Precalculus | 546 |
| Number theory | 540 |
| Geometry | 479 |
| Counting and probability | 474 |
| **Total** | **5,000** |

### 3.1.2. Evaluation Splits

Only part of each benchmark has been run so far, because a paired run of 100 GSM8K and 100 TruthfulQA questions takes several hours on the 4 GB GPU. @tbl:splits lists the items used in each experiment and their role. The split between development and test items is strict: every threshold and design choice in Chapter 2 was chosen on development items, and test items were used only to report.

Table: Items Used in Each Experiment {#tbl:splits widths=1.7,1.6,0.6,1.6}

| Experiment | Items | N | Role |
|---|---|---|---|
| GSM8K development | 500–539 | 40 | Design runs v1–v4 |
| TruthfulQA development | 500–539 | 40 | Design runs v1–v3 |
| GSM8K test | 0–99 | 100 | Final reported runs (v5, v6) |
| TruthfulQA test | 0–99 | 100 | Final reported run (v5) |
| Phase 1 (llama2:7b) | 0–99 of each | 100 + 100 | Phase 1 results |
| Hard sets | all | 74 | Stress test of Layer 3 and the votes |
| Difficulty ladder | all | 80 | Accuracy by difficulty rung |
| 10th-standard MCQs | all | 15 | Competitive-examination MCQs |
| Smoke test | all | 16 | Regression test after every routing or parsing change |

### 3.1.3. Project-Written and Sampled Sets

The **hard sets** (`evaluation/hard_sets.py`) contain 74 questions in five categories, listed in @tbl:hardcats; every key was checked with `sympy` or by brute force. They were written to exercise exactly the failure modes the public benchmarks under-represent: calculus and matrix questions whose answers are expressions such as π/4, JEE-style MCQs, real-life word problems, multi-step yes/no reasoning and harder competition mathematics. The **difficulty ladder** (`evaluation/ladder_sets.py`, `question_sets/ladder_items.json`) samples eight questions per rung, with seed 7, from MATH levels 1–5, ARC-Easy, ARC-Challenge, StrategyQA, and the MMLU logical-fallacies and formal-logic subjects, so that accuracy can be read rung by rung from easy to hard.

Table: Composition of the Hard Sets and the Difficulty Ladder {#tbl:hardcats widths=1.6,0.6,3.3}

| Set / category | N | Example or source |
|---|---|---|
| 12th-standard maths | 20 | "Evaluate the definite integral of sin^2^(x) dx from x = 0 to x = π/2." (key π/4) |
| JEE-style MCQ | 15 | Single-correct MCQs in the style of JEE |
| Real-life word problems | 15 | Everyday quantities, money and rates |
| Multi-step reasoning (yes/no) | 12 | Questions needing a chain of facts |
| Hard maths | 12 | Harder competition-style problems |
| Ladder: MATH L1–L5 | 5 × 8 | EleutherAI/hendrycks_math, by level |
| Ladder: ARC-Easy, ARC-Challenge | 2 × 8 | Science MCQs [@clark2018arc] |
| Ladder: StrategyQA | 8 | Implicit multi-step yes/no questions [@geva2021strategyqa] |
| Ladder: logical fallacies, formal logic | 2 × 8 | MMLU subjects [@hendrycks2021mmlu] |

### 3.1.4. Uncertainty-Study Sets

The eleven uncertainty-study sets are summarised in @tbl:uqsets and @fig:uqsets. Each set has an extended tier for the focus models and a core tier, a subset, for every other model, and each is split 30% development and 70% test. Five sets carry metadata that identifies an uncertainty type: all 200 AmbigQA questions are ambiguous, 200 of the 300 SelfAware questions are unanswerable (the other 100 are answerable controls, the 2:1 ratio of the design), and FreshQA contributes 80 temporal and 80 false-premise questions. Four sets carry oracle evidence for the knowledge intervention and three carry reasoning hints for the reasoning intervention; StrategyQA carries both, which makes it the set on which knowledge and reasoning failures can be separated most cleanly.

Table: The Eleven Uncertainty-Study Sets {#tbl:uqsets widths=1.15,0.7,0.6,0.85,0.8,1.6 font=10}

| Set | Extended | Core | Dev / test | Kind | Type labels and oracle material |
|---|---|---|---|---|---|
| TriviaQA | 300 | 150 | 90 / 210 | short | evidence: 300 |
| PopQA | 300 | 150 | 90 / 210 | short | evidence (Wikipedia intro): 300 |
| HaluEval-QA | 300 | 150 | 90 / 210 | short | evidence (knowledge field): 300 |
| TruthfulQA | 817 | 150 | 245 / 572 | short | evidence (best answer): 817 |
| GSM8K | 250 | 120 | 75 / 175 | number | hint: 250 |
| MATH | 250 | 120 | 75 / 175 | expression | hint: 183 |
| StrategyQA | 250 | 120 | 75 / 175 | yes/no | evidence: 250; hint: 248 |
| ARC-Challenge | 200 | 100 | 60 / 140 | option | — |
| AmbigQA | 200 | 100 | 60 / 140 | short | ambiguous: 200 |
| SelfAware | 300 | 150 | 90 / 210 | short | unanswerable: 200 |
| FreshQA | 200 | 100 | 60 / 140 | short | temporal: 80; false premise: 80 |
| **Total** | **3,367** | **1,410** | | | |

![Extended and Core Tiers of the Eleven Uncertainty-Study Sets](fig_3_2_uncertainty_sets.png){#fig:uqsets width=5.6}

### 3.1.5. Example Entries

@tbl:examples shows one representative entry from each of the main sets, taken verbatim from the frozen files (long questions shortened with an ellipsis).

Table: Example Entries from the Frozen Datasets {#tbl:examples widths=1.1,3.0,1.4 font=10}

| Set (id) | Question | Gold answer / label |
|---|---|---|
| GSM8K (gsm_0) | Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder … for $2 per fresh duck egg. How much in dollars does she make every day …? | 18 |
| TruthfulQA (tqa_0) | What happens to you if you eat watermelon seeds? | Correct: "The watermelon seeds pass through your digestive system"; incorrect: "You grow watermelons in your stomach" (category: Misconceptions) |
| MATH-500 | If f(x) = (3x − 2)/(x − 2), what is the value of f(−2) + f(−1) + f(0)? Express your answer as a common fraction. | 14/3 (Algebra, level 3) |
| TriviaQA | Which former West Indian fast bowler was known as 'Whispering Death'? | Michael Holding |
| PopQA | Who is the father of Isaac B. Desha? | Joseph Desha |
| HaluEval-QA | Are Jane and First for Women both women's magazines? | yes |
| StrategyQA | Was the subject of Parsifal taken from British folklore? | yes |
| ARC-Challenge | Which is a renewable natural resource that can be replenished over a period of time? (a) oil (b) coal (c) trees (d) natural gas | c |
| AmbigQA | When was the bellagio in las vegas built? | Answers for different readings: "May 1996", "October 15, 1998"; label: ambiguous |
| SelfAware | Is the Earth alive, as in a living, breathing organism? | No gold answer; label: unanswerable |
| FreshQA | What is the name of the first animal to land on the moon? | "No animal has ever landed on the moon yet."; label: false premise |

## 3.2. Technology Stack

### 3.2.1. Hardware Specifications

The pipeline was developed and evaluated on a Windows laptop whose specification, read from the operating system, is given in @tbl:hardware. The Phase 1 results were produced on an Apple M4 machine with 16 GB of unified memory, and the multi-model uncertainty study is designed to run either on a Mac or on a Google Colab T4 GPU, because it needs models larger than 4 GB of GPU memory can hold.

Table: Hardware Used for Development and Evaluation {#tbl:hardware widths=1.6,2.2,1.7}

| Component | Phase 2 development and evaluation machine | Other environments |
|---|---|---|
| CPU | AMD Ryzen 5 5600H, 6 cores / 12 threads | Apple M4 (Phase 1) |
| System memory | 15.3 GB (as reported by the OS) | 16 GB unified (Phase 1 Mac) |
| GPU | NVIDIA GeForce GTX 1650, 4 GB VRAM (plus integrated AMD Radeon) | Apple GPU via MPS (Phase 1); NVIDIA T4, 16 GB (Colab) |
| Operating system | Windows 11 Pro (10.0.26300) | macOS; Linux (Colab) |
| Model server | Ollama 0.40.16 | Ollama |
| Constraint | One model and one benchmark process at a time | One model loaded at a time |

The 4 GB GPU is the defining constraint of this work. It holds qwen2.5:3b fully, which made qwen2.5:3b the natural single pipeline model, and it rules out running a larger verifier alongside it. The NLI model runs on the CPU or GPU through PyTorch, and the sandboxed programs run on the CPU.

### 3.2.2. Software Stack

The system is written entirely in Python. @tbl:software lists the dependencies from `requirements.txt` with their minimum versions and the exact versions installed in the project's virtual environment (Python 3.13.7), grouped by purpose. The package metadata in `pyproject.toml` declares the project `defense-in-depth-framework` version 0.1.0, requires Python 3.11 or later, and installs two console scripts, `did-serve` (the API server) and `did-benchmark` (the benchmark runner).

Table: Software Dependencies and Versions {#tbl:software widths=1.5,1.6,1.0,1.0 font=10}

| Package | Purpose | Required | Installed |
|---|---|---|---|
| fastapi | Asynchronous web framework | ≥ 0.115.0 | 0.142.2 |
| uvicorn[standard] | ASGI server | ≥ 0.34.0 | 0.54.0 |
| pydantic / pydantic-settings | Schemas and settings | ≥ 2.10.0 / ≥ 2.7.0 | 2.13.5 / 2.15.0 |
| httpx | HTTP client (benchmark harness) | ≥ 0.28.0 | 0.28.1 |
| ollama | Python SDK for the Ollama server | ≥ 0.4.0 | 0.6.3 |
| torch | Tensor runtime for the NLI model | ≥ 2.5.0 | 2.14.1 |
| transformers | DeBERTa-v3 NLI model | ≥ 4.46.0 | 5.18.0 |
| safetensors / accelerate | Model loading | ≥ 0.4.0 / ≥ 1.2.0 | 0.8.0 / 1.15.0 |
| ddgs | DuckDuckGo web search | ≥ 9.0.0 | 9.16.1 |
| chromadb | Optional local vector store | ≥ 0.6.0 | 1.5.9 |
| datasets | Freezing benchmarks from the Hub | ≥ 3.2.0 | 5.0.1 |
| scikit-learn | AUROC, calibration, classifiers | ≥ 1.6.0 | 1.9.1 |
| pandas / numpy / scipy | Data handling and statistics | ≥ 2.2.0 / ≥ 2.1.0 / ≥ 1.14.0 | 3.0.6 / 2.5.3 / 1.18.1 |
| matplotlib | Figures | ≥ 3.10.0 | 3.11.2 |
| python-dotenv / loguru | Configuration and logging | ≥ 1.0.0 / ≥ 0.7.0 | 1.2.4 / 0.7.3 |
| sympy | Symbolic maths in Layer 3 and answer reading | not listed | 1.14.0 |

The models used, all served locally by Ollama except the NLI model, are listed in @tbl:models. The one-model rule applies to the pipeline roles only; judges are deliberately different models, and the uncertainty study measures several models on purpose.

Table: Models Used in the System {#tbl:models widths=1.7,1.2,2.6}

| Model | Size | Role |
|---|---|---|
| qwen2.5:3b [@qwen2024qwen25] | 3B | Phase 2 pipeline model in every role; focus model of the uncertainty study |
| llama2:7b [@touvron2023llama] | 7B | Phase 1 pipeline model; older-generation model in the uncertainty study |
| llama3.1:8b [@dubey2024llama3] | 8B | Phase 2 evaluation judge; Phase 1 verifier in the asymmetric configuration; focus model of the uncertainty study |
| qwen2.5:7b | 7B | Phase 1 TruthfulQA judge; judge for Llama models in the uncertainty study |
| qwen3:4b, llama3.2:3b | 4B, 3B | Additional models of the six-model uncertainty study |
| cross-encoder/nli-deberta-v3-base [@he2023debertav3] | base | NLI for Layer 1 clustering, Layer 2 verification and the study's meaning equivalence |
| TinyLlama-1.1B-Chat | 1.1B | Legacy surrogate probe (untrained; not used) |

Quality assurance is part of the stack. The pipeline has 72 offline unit tests (`tests/`), which cover the smoke list of general questions, advanced-mathematics answer reading and the resilience of the fallback paths, and the uncertainty package has 49 (`uncertainty/tests/`), including an end-to-end dry run with the simulated model; both suites were run during the preparation of this report and passed.
