"""
Evidence check for confident yes/no answers.

Layer 1 sends a factual yes/no answer down the fast path when every sample agrees.
On the hard set and the ladder, every remaining fast-path error was such a case: all
five responses gave the same wrong verdict (H_sem = 0), e.g. "Is the Amazon River
longer than the Ganges?" → "No". Sampling agreement cannot catch these, so this check
looks the facts up instead:

1. the model lists the facts the question depends on, as short search queries;
2. each query is searched (Wikipedia first, open web only when Wikipedia has nothing);
3. the model answers again from those results, stating the facts before comparing,
   without seeing its draft (shown its own answer, a 3B model repeats it);
4. the draft is replaced when a majority of the evidence-based answers commit to the
   opposite verdict (2 of 3). Anything less keeps the draft.

The rule was chosen on 20 development questions (hard-set reasoning, ladder StrategyQA):
requiring all 3 to agree fixed none of the 4 unanimous misses, because one sampled look-up
answer often drifted; the majority rule fixes 3 of them and keeps the 4 correct drafts
that were checked (applied to the logged look-ups, not a live run). Its
held-out test is data/eval_sets/full/strategyqa_heldout.jsonl (hard_eval --set strategyqa).
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field

from loguru import logger

from app.answer_utils import extract_yes_no
from app.config import settings
from app.llm_clients.ollama_client import OllamaClient
from app.telemetry import record_degradation

_QUERY_SYSTEM = """You plan fact look-ups for a yes/no question.
List the separate facts needed to answer it, each as a short web search query
(e.g. "Taj Mahal completion year", "length of the Amazon River").
Reply with JSON only: {"queries": ["...", "..."]}"""

_ANSWER_SYSTEM = """You answer a yes/no question using search results.
1. State each fact the question depends on, with its number or date, taken from the
   search results. Only if the results lack a fact, state what you know and say so.
2. Compare the facts step by step.
3. End with a final line that is exactly "Answer: yes" or "Answer: no"."""

_ANSWER_PROMPT = """QUESTION: {question}

SEARCH RESULTS:
{evidence}"""

_FINAL_VERDICT = re.compile(r"answer\s*:\s*\**\s*(yes|no)\b", re.IGNORECASE)


def final_verdict(text: str) -> str | None:
    """The last 'Answer: yes/no' line; an answer that never commits gives None."""
    found = _FINAL_VERDICT.findall(text or "")
    return found[-1].lower() if found else None


@dataclass
class VerdictCheck:
    answer: str                      # the answer to return (the draft unless replaced)
    changed: bool
    traces: list[str] = field(default_factory=list)


class VerdictChecker:
    """Look-up check for a yes/no draft that the samples agreed on."""

    def __init__(self, ollama_client: OllamaClient, retriever) -> None:
        self._client = ollama_client
        self._retriever = retriever

    async def check(self, question: str, draft: str, model: str | None = None) -> VerdictCheck:
        draft_verdict = extract_yes_no(draft)
        if draft_verdict is None:
            return VerdictCheck(draft, False, ["[Verdict check] draft gives no yes/no; skipped"])

        queries = await self._queries(question, model)
        results = await asyncio.gather(
            *(self._retriever.search(q, max_results=3, curated_first=True) for q in queries),
            return_exceptions=True,
        )
        evidence, seen = [], set()
        for res in results:
            if isinstance(res, BaseException):
                continue
            for e in res:
                if e.url not in seen:
                    seen.add(e.url)
                    evidence.append(e)
        traces = [f"[Verdict check] queries={queries} evidence={len(evidence)}"]
        if not evidence:
            record_degradation("verdict_check", "no search results; keeping the draft")
            return VerdictCheck(draft, False, traces)

        evidence_text = "\n".join(f"- {e.title}: {e.snippet[:400]}" for e in evidence[:6])
        prompt = _ANSWER_PROMPT.format(question=question, evidence=evidence_text)
        n = max(1, settings.verdict_check_samples)

        async def _answer(i: int) -> str:
            try:
                res = await self._client.generate(
                    prompt=prompt, model=model, system=_ANSWER_SYSTEM,
                    temperature=0.0 if i == 0 else settings.se_sample_temperature,
                    max_tokens=400, seed=3000 + i,
                )
                return res.text
            except Exception as exc:
                record_degradation("verdict_check", f"answer {i} failed: {type(exc).__name__}: {exc}")
                return ""

        answers = await asyncio.gather(*(_answer(i) for i in range(n)))
        verdicts = [final_verdict(a) for a in answers]
        traces.append(f"[Verdict check] draft={draft_verdict} evidence_verdicts={verdicts}")

        opposite = "yes" if draft_verdict == "no" else "no"
        against = [i for i, v in enumerate(verdicts) if v == opposite]
        if len(against) * 2 > n:
            # Most look-up answers commit to the other verdict: answer from the evidence
            replaced = _strip_final_line(answers[against[0]])
            traces.append(f"[Verdict check] replaced draft verdict {draft_verdict} with {opposite}")
            logger.info("Verdict check: draft {} overturned by {}/{} look-ups", draft_verdict, len(against), n)
            return VerdictCheck(f"{opposite.capitalize()}. {replaced}", True, traces)
        return VerdictCheck(draft, False, traces)

    async def _queries(self, question: str, model: str | None) -> list[str]:
        limit = max(1, settings.verdict_check_queries)
        try:
            res = await self._client.generate_json(
                prompt=f"QUESTION: {question}", model=model, system=_QUERY_SYSTEM,
                temperature=0.0, max_tokens=150,
            )
            queries = [q.strip() for q in json.loads(res.text).get("queries", []) if isinstance(q, str)]
        except Exception as exc:
            logger.info("Verdict check: query planning failed ({}); searching the question", exc)
            queries = []
        queries = [q for q in dict.fromkeys(queries) if q][:limit]
        return queries or [question]


def _strip_final_line(text: str) -> str:
    """Drop the trailing 'Answer: yes' line: the verdict is restated at the start."""
    lines = [l for l in text.strip().splitlines() if not _FINAL_VERDICT.fullmatch(l.strip(" *"))]
    return "\n".join(lines).strip()
