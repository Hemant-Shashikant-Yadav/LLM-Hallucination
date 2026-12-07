"""
Central configuration for the Defense-in-Depth Framework.

All tunable thresholds, model identifiers, API endpoints, and paths
are managed here via Pydantic BaseSettings with .env file support.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Resolve project root relative to this file
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _default_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "cpu"


class FrameworkSettings(BaseSettings):
    """
    Global configuration for the Defense-in-Depth pipeline.

    Values can be overridden via environment variables or a `.env` file
    placed in the project root directory.
    """

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_prefix="DID_",
        case_sensitive=False,
        extra="ignore",
    )

    # -------------------------------------------------------------------------
    # Compute Hardware Configuration
    # -------------------------------------------------------------------------
    device: str = Field(
        default_factory=_default_device,
        description="Compute device ('cuda' or 'cpu'). Auto-detects GPU if available.",
    )
    use_fp16: bool = Field(
        default=True,
        description="Use FP16 precision on CUDA for significant VRAM reduction and speedup.",
    )

    # -------------------------------------------------------------------------
    # Layer 1: Semantic Entropy Probe
    # -------------------------------------------------------------------------
    t_safe: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description=(
            "Safety threshold T_safe for semantic entropy. "
            "Queries with H_sem < T_safe bypass external verification."
        ),
    )
    t_safe_reasoning: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "T_safe for quantitative (reasoning) queries. Calibrated on the GSM8K dev "
            "slice: llama2:7b drafts were mostly wrong even at H_sem = 0, so 0.0 sends "
            "every quantitative query to Layer 3."
        ),
    )
    triage_mode: Literal["semantic_entropy", "surrogate_probe"] = Field(
        default="semantic_entropy",
        description=(
            "Layer 1 uncertainty signal. 'semantic_entropy' samples the generator "
            "and clusters answers by meaning (Farquhar et al., 2024). "
            "'surrogate_probe' uses the TinyLlama dual-head probe (needs trained weights)."
        ),
    )
    t_safe_structured: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description=(
            "T_safe for multiple-choice and yes/no questions that are not maths. With K=4 a "
            "4-vs-1 split gives H_sem = 0.311, under the open-domain 0.35, so a draft that one "
            "sample disputes took the fast path: 4 of the 8 such ladder/hard-set drafts were "
            "wrong. 0.2 sends any split to the option/verdict vote."
        ),
    )
    task_router_mode: Literal["llm", "heuristic"] = Field(
        default="llm",
        description=(
            "'llm': rules decide clear-cut questions, the pipeline model decides ambiguous "
            "ones. 'heuristic': rules only (no extra LLM call)."
        ),
    )
    se_num_samples: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Extra stochastic samples drawn from the generator for semantic entropy.",
    )
    se_sample_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for the semantic entropy samples.",
    )
    se_max_tokens: int = Field(
        default=512,
        ge=32,
        description="Max tokens per semantic entropy sample.",
    )
    se_cluster_sentences: int = Field(
        default=1,
        ge=1,
        le=5,
        description=(
            "Leading sentences of each answer compared when clustering open-domain answers "
            "by bidirectional entailment. Two sentences let differing caveats split answers "
            "with the same core claim (96/100 TruthfulQA test questions escalated)."
        ),
    )
    se_cluster_chars: int = Field(default=200, ge=50, le=2000)
    se_min_samples: int = Field(
        default=2,
        ge=1,
        description=(
            "Minimum successful samples needed to trust H_sem. With fewer, entropy "
            "over (draft + samples) collapses towards 0 and would wrongly mark the "
            "query SAFE, so triage escalates instead."
        ),
    )
    probe_model_name: str = Field(
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        description=(
            "HuggingFace model used for hidden-state extraction. "
            "Must be small enough for CPU inference."
        ),
    )
    probe_layer_fraction: float = Field(
        default=0.67,
        ge=0.0,
        le=1.0,
        description=(
            "Extract activations from the final (1 - fraction) of layers. "
            "0.67 means probe the last third of layers."
        ),
    )
    probe_weights_path: Path | None = Field(
        default=None,
        description="Path to pretrained SEP probe weights (.pt file). None = use logprob proxy.",
    )

    # -------------------------------------------------------------------------
    # Layer 2: NLI-RAG Verification
    # -------------------------------------------------------------------------
    nli_model_name: str = Field(
        default="cross-encoder/nli-deberta-v3-base",
        description="HuggingFace NLI model for claim verification.",
    )
    nli_confidence_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Minimum softmax confidence to accept an Entailment label.",
    )
    nli_accept_threshold: float = Field(
        default=0.15,
        ge=-1.0,
        le=1.0,
        description=(
            "Consensus score S ≥ this → ACCEPT the claim. "
            "Used by the conflict-aware weighted NLI verifier."
        ),
    )
    nli_reject_threshold: float = Field(
        default=-0.30,
        ge=-1.0,
        le=1.0,
        description=(
            "Consensus score S ≤ this → REJECT the claim (which triggers an edit). Stricter "
            "than accept: with 5 equally weighted snippets, one contradicting snippet gives "
            "S ≈ -0.2, and at -0.15 that alone overwrote correct answers. Replayed on the "
            "stored NLI scores, -0.30 gives TruthfulQA test 63 → 65/100 and dev v3 28 → 29/40 "
            "(paper/experiments/offline_ablations.py)."
        ),
    )
    layer2_revision_mode: Literal["evidence_gated", "full_rewrite"] = Field(
        default="evidence_gated",
        description=(
            "'evidence_gated' edits only claims that evidence contradicts and keeps the "
            "draft otherwise (do-no-harm). 'full_rewrite' is the Phase 1 rewrite + CoVe, "
            "which helped llama2:7b but over-corrected the stronger qwen2.5:3b drafts."
        ),
    )
    layer2_question_evidence_for_claims: bool = Field(
        default=False,
        description=(
            "Also verify each claim against the question-level search results. Raises "
            "evidence coverage but, on the qwen2.5:3b dev slice, added spurious "
            "contradictions (truthful 77.5% → 70.0% vs 77.5% → 77.5% without)."
        ),
    )
    search_backend: Literal["duckduckgo", "tavily", "both"] = Field(
        default="duckduckgo",
        description="Web search backend for evidence retrieval.",
    )
    tavily_api_key: str = Field(
        default="",
        description="Tavily API key (required only if search_backend includes 'tavily').",
    )
    chromadb_path: str = Field(
        default=str(_PROJECT_ROOT / "data" / "chromadb"),
        description="Directory path for ChromaDB persistent storage.",
    )
    wikipedia_evidence: bool = Field(
        default=True,
        description=(
            "Check claims against the intros of the best-matching English Wikipedia articles, "
            "weighted above open-web snippets (which repeat common myths: 2 TruthfulQA test "
            "breaks came from quote/fan sites). When Wikipedia finds articles for a claim, the "
            "open-web results for it are dropped. Claim searches only: question-style searches "
            "often find the wrong article ('What happened on July 20, 1969?' returns film "
            "titles), and time-sensitive questions need current web results. Not yet measured "
            "live on TruthfulQA."
        ),
    )
    wikipedia_results: int = Field(default=2, ge=1, le=5)
    max_search_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of search results to retrieve per AP.",
    )

    # -------------------------------------------------------------------------
    # Layer 3: HalluClean Structured Reasoning
    # -------------------------------------------------------------------------
    halluclean_max_steps: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Maximum number of plan steps in the execution graph.",
    )
    halluclean_reasoning_mode: Literal["program_vote", "plan_judge"] = Field(
        default="program_vote",
        description=(
            "Layer 3 for quantitative queries. 'program_vote' = program-verified "
            "self-consistency (PAL + PROVE); 'plan_judge' = LLM judge + refiner."
        ),
    )
    program_vote_num_programs: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Independent programs written per quantitative query in program_vote mode.",
    )
    program_vote_weighting: Literal["sample_primary", "program_primary"] = Field(
        default="sample_primary",
        description=(
            "'sample_primary': majority over reasoning samples, programs add "
            "program_vote_weight each. 'program_primary' (Phase 1): only "
            "program-confirmed answers can win."
        ),
    )
    program_vote_weight: float = Field(
        default=0.5,
        ge=0.0,
        description="Vote weight of one program relative to one reasoning sample.",
    )
    l3_extra_samples: int = Field(
        default=6,
        ge=0,
        le=20,
        description=(
            "Extra reasoning samples always drawn in Layer 3, added to the draft and the "
            "Layer 1 samples for the self-consistency vote."
        ),
    )
    l3_max_extra_samples: int = Field(
        default=12,
        ge=0,
        le=30,
        description=(
            "Adaptive sampling ceiling: while the vote is close (top answer below "
            "l3_stop_agreement of the samples), draw l3_sample_step more, up to this many."
        ),
    )
    l3_sample_step: int = Field(default=3, ge=1, le=10)
    l3_stop_agreement: float = Field(default=0.7, ge=0.5, le=1.0)
    se_max_tokens_math: int = Field(
        default=1024,
        ge=128,
        description=(
            "Max tokens per sample for other maths questions. At 512, MATH level 3-5 "
            "solutions were cut off and dropped, leaving 1-2 voters on the hardest items."
        ),
    )
    se_max_tokens_advanced: int = Field(
        default=1536,
        ge=128,
        description=(
            "Max tokens per sample for advanced maths. qwen writes verbose LaTeX: vector and "
            "calculus solutions were cut off at 1024, and a cut-off sample cannot vote."
        ),
    )
    question_search_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description=(
            "Extra attempts for the question-level web search when it returns nothing. "
            "DuckDuckGo intermittently answers 'No results found'; time-sensitive "
            "questions then fell back to the model's stale memory. Claim searches are not "
            "retried: long claim sentences often have no results for real."
        ),
    )
    mcq_vote: bool = Field(
        default=True,
        description=(
            "Uncertain multiple-choice questions that are not maths (science, logic, "
            "fallacies) are settled by a self-consistency vote over the options instead of "
            "Layer 2's web-evidence edit, which on the ARC/logic ladder fixed none and broke one."
        ),
    )
    yes_no_vote: bool = Field(
        default=True,
        description=(
            "Yes/no questions whose draft says yes or no outright: Layer 1 clusters answers by "
            "verdict, and an uncertain one is settled by a vote over the samples' verdicts "
            "instead of Layer 2's web edit, which rewrote a correct 'no' on the ladder."
        ),
    )
    verdict_check: bool = Field(
        default=True,
        description=(
            "A factual yes/no answer on the fast path (all samples agree) is looked up before "
            "it is returned: the facts it depends on are searched and the model re-answers "
            "from them. All 7 remaining fast-path misses on the hard set and ladder (v3) were "
            "unanimous wrong verdicts that no entropy threshold can catch."
        ),
    )
    verdict_check_samples: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Evidence-based answers drawn; a majority against the draft replaces it.",
    )
    verdict_check_queries: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Fact searches planned per yes/no question in the verdict check.",
    )
    sc_baseline_samples: int = Field(
        default=12,
        ge=1,
        le=40,
        description=(
            "Samples for the self-consistency baseline (/api/v1/query/self_consistency): "
            "majority vote over the draft plus this many samples, no triage. 12 matches the "
            "framework's mean token cost on GSM8K (~12.5x a draft)."
        ),
    )
    verify_advanced_math: bool = Field(
        default=True,
        description=(
            "Advanced maths (calculus, matrices, probability, counting) never takes the "
            "fast path: on hard problems all samples can agree on one wrong answer."
        ),
    )
    halluclean_executor_mode: Literal["single_pass", "per_step"] = Field(
        default="single_pass",
        description=(
            "'single_pass' executes the whole plan in one plan-guided call; "
            "'per_step' runs one LLM call per plan node."
        ),
    )
    halluclean_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Temperature for HalluClean planning/reasoning prompts.",
    )

    # -------------------------------------------------------------------------
    # Ollama Configuration
    # -------------------------------------------------------------------------
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for the local Ollama server.",
    )
    ollama_model: str = Field(
        default="llama2:7b",
        description="Default Ollama model for text generation.",
    )
    ollama_judge_model: str = Field(
        default="llama3.1:8b",
        description="Stronger model used exclusively for Layer 2 NLI parsing and Layer 3 HalluClean reasoning.",
    )
    ollama_timeout: float = Field(
        default=600.0,
        ge=5.0,
        description=(
            "Timeout in seconds for one Ollama call. Measured from when the request "
            "is sent, after the client-side concurrency gate (queue time excluded)."
        ),
    )
    ollama_num_ctx: int = Field(
        default=4096,
        ge=512,
        description=(
            "Context window (prompt + completion) sent as num_ctx on every call. "
            "Ollama silently drops the start of prompts that exceed it. "
            "llama2:7b supports at most 4096."
        ),
    )
    ollama_max_concurrency: int = Field(
        default=1,
        ge=1,
        description=(
            "Max in-flight Ollama requests from this process. Match the server's "
            "OLLAMA_NUM_PARALLEL; extra requests otherwise queue on the server and "
            "burn their HTTP timeout while waiting."
        ),
    )
    ollama_max_retries: int = Field(
        default=2,
        ge=0,
        description="Retries for transient Ollama failures (5xx, runner crash, connection reset).",
    )
    ollama_keep_alive: str = Field(
        default="10m",
        description="How long Ollama keeps a model loaded after a call.",
    )
    ollama_think: bool | None = Field(
        default=None,
        description=(
            "Sent as Ollama's `think` on every call when set: false for thinking models "
            "(qwen3.5) so samples stay short; None for models without a thinking mode."
        ),
    )

    # -------------------------------------------------------------------------
    # Server Configuration
    # -------------------------------------------------------------------------
    host: str = Field(default="0.0.0.0", description="FastAPI server bind host.")
    port: int = Field(default=8000, ge=1, le=65535, description="FastAPI server bind port.")
    debug: bool = Field(default=False, description="Enable debug mode with auto-reload.")
    log_level: str = Field(default="INFO", description="Logging level.")

    # -------------------------------------------------------------------------
    # Evaluation
    # -------------------------------------------------------------------------
    eval_output_dir: str = Field(
        default=str(_PROJECT_ROOT / "evaluation" / "results"),
        description="Directory for benchmark output files.",
    )


# Singleton settings instance — import this from anywhere
settings = FrameworkSettings()
