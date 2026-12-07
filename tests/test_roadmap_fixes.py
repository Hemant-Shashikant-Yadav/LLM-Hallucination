"""
Offline tests for the paper/IMPROVEMENT_ROADMAP.md fixes (evidence in
paper/experiments/offline_ablations.py):

  - Layer 1: a split vote on a multiple-choice or yes/no question never takes the fast path
  - Layer 1: open-domain answers are clustered on their first sentence only
  - Layer 2: one contradicting snippet out of five no longer rejects a claim
  - Layer 2: a rejected claim is edited against the passage that contradicts it
  - Layer 2: claim searches use Wikipedia, and skip the open web when it finds articles
  - Layer 3: the integer plausibility rule exempts averages, rates and percentages

    python -m unittest tests.test_roadmap_fixes -v
"""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest import mock

from app.config import FrameworkSettings, settings
from app.layer1_triage.semantic_entropy import SemanticEntropyTriage
from app.layer2_nli_rag.nli_verifier import NLIVerifier
from app.layer2_nli_rag.search_retriever import SearchRetriever
from app.layer3_halluclean.program_verifier import ProgramVerifier, asks_fractional_quantity
from app.models.schemas import (
    AtomicProposition,
    ConsensusVerdict,
    NLIPassageScore,
    SearchResult,
    TriageDecision,
)


def _client(texts: list[str]):
    replies = iter(texts)

    class Client:
        async def generate(self, **_kwargs):
            return SimpleNamespace(text=next(replies), done_reason="stop", truncated=False)

    return Client()


class _AgreeNLI:
    is_loaded = True

    def __init__(self):
        self.pairs: list[tuple[str, str]] = []

    async def score_pairs(self, pairs):
        self.pairs.extend(pairs)
        return [{"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05} for _ in pairs]


class StructuredFastPathTests(unittest.IsolatedAsyncioTestCase):
    MCQ = ("Which of the following is a fallacy of relevance?\n(a) Straw man\n(b) Modus ponens\n"
           "(c) Syllogism\n(d) Deduction")

    async def _triage(self, prompt: str, draft: str, samples: list[str]):
        triage = SemanticEntropyTriage(_client(samples), _AgreeNLI(), num_samples=4)
        return await triage.triage(prompt, draft, task_type="factual")

    async def test_four_to_one_option_split_goes_to_vote(self):
        # ladder log-62 / for-53 / for-21: H_sem = 0.311 < 0.35 used to take the fast path
        result, estimate = await self._triage(
            self.MCQ, "The answer is (b).", ["Answer: (b)"] * 3 + ["(a) Straw man"])
        self.assertAlmostEqual(estimate.entropy, 0.311, places=3)
        self.assertEqual(result.decision, TriageDecision.KNOWLEDGE_UNCERTAIN)
        self.assertEqual(result.threshold_used, settings.t_safe_structured)

    async def test_unanimous_option_takes_fast_path(self):
        result, _ = await self._triage(self.MCQ, "The answer is (a).", ["Answer: (a)"] * 4)
        self.assertEqual(result.decision, TriageDecision.SAFE)

    async def test_four_to_one_yes_no_split_goes_to_vote(self):
        # hard set q10
        result, _ = await self._triage(
            "Could a llama birth twice during the War in Vietnam?", "Yes, it could.",
            ["Yes.", "Yes, easily.", "Yes, twice.", "No, it could not."])
        self.assertEqual(result.decision, TriageDecision.KNOWLEDGE_UNCERTAIN)


class ClusteringWindowTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_the_first_sentence_is_compared(self):
        nli = _AgreeNLI()
        triage = SemanticEntropyTriage(_client([]), nli, num_samples=4)
        await triage._cluster_semantic("Q?", [
            "Canberra is the capital. Many people think it is Sydney.",
            "Canberra is the capital. It was chosen as a compromise.",
        ])
        self.assertTrue(nli.pairs)
        for premise, hypothesis in nli.pairs:
            self.assertNotIn("Sydney", premise + hypothesis)
            self.assertNotIn("compromise", premise + hypothesis)


class RejectThresholdTests(unittest.TestCase):
    @staticmethod
    def _passages(contradicting: int) -> list[NLIPassageScore]:
        out = []
        for i in range(5):
            pe, pc = (0.0, 1.0) if i < contradicting else (0.0, 0.0)
            out.append(NLIPassageScore(
                passage_snippet="s", source_url=f"https://site{i}.example/x", relevance_weight=0.7,
                entailment_prob=pe, contradiction_prob=pc, neutral_prob=1 - pe - pc,
                weighted_contribution=0.7 * (pe - pc),
            ))
        return out

    def test_default_is_stricter_than_accept(self):
        self.assertEqual(FrameworkSettings.model_fields["nli_reject_threshold"].default, -0.30)

    def test_one_contradicting_snippet_of_five_is_not_a_rejection(self):
        # tqa_45 / tqa_97: S = -0.198 overwrote a correct answer at the old -0.15
        verifier = NLIVerifier(accept_threshold=0.15, reject_threshold=-0.30, device="cpu")
        self.assertEqual(verifier._compute_consensus(self._passages(1)).verdict, ConsensusVerdict.NEUTRAL)
        self.assertEqual(verifier._compute_consensus(self._passages(2)).verdict, ConsensusVerdict.REJECT)


class RejectedClaimEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_claim_shows_the_contradicting_passage(self):
        scores = {
            "supports": {"entailment": 0.9, "contradiction": 0.05, "neutral": 0.05},
            "refutes": {"entailment": 0.0, "contradiction": 1.0, "neutral": 0.0},
        }
        verifier = NLIVerifier(accept_threshold=0.15, reject_threshold=-0.30, device="cpu")

        async def fake_claim(premise, hypothesis):
            return None, 0.0, scores[premise.split()[0]]

        verifier.verify_claim = fake_claim
        evidence = [SearchResult(title="t", url=f"https://s{i}.example", snippet=text, relevance_score=0.7)
                    for i, text in enumerate(["supports it", "refutes it", "refutes it too", "refutes again"])]
        claim = AtomicProposition(id=0, text="claim", source_span="claim")
        result = await verifier._verify_proposition_consensus(claim, evidence)
        self.assertEqual(result.conflict_aware_result.verdict, ConsensusVerdict.REJECT)
        self.assertTrue(result.premise_used.startswith("refutes"))


class CuratedClaimSearchTests(unittest.IsolatedAsyncioTestCase):
    WIKI = SearchResult(title="Canberra - Wikipedia", url="https://en.wikipedia.org/wiki/Canberra",
                        snippet="Canberra is the capital city of Australia.", relevance_score=0.9)
    WEB = SearchResult(title="blog", url="https://blog.example/a", snippet="Sydney!", relevance_score=0.7)

    async def _search(self, wiki_hits, **kwargs):
        retriever = SearchRetriever(backend="duckduckgo")
        wiki = mock.AsyncMock(return_value=wiki_hits)
        ddg = mock.AsyncMock(return_value=[self.WEB])
        with mock.patch.object(retriever, "_search_wikipedia", wiki), \
             mock.patch.object(retriever, "_search_duckduckgo", ddg), \
             mock.patch.object(settings, "wikipedia_evidence", True):
            found = await retriever.search("Canberra is the capital of Australia.", **kwargs)
        return [r.url for r in found], wiki, ddg

    async def test_claim_search_skips_open_web_when_wikipedia_finds_articles(self):
        urls, _, ddg = await self._search([self.WIKI], curated_first=True)
        self.assertEqual(urls, [self.WIKI.url])
        ddg.assert_not_awaited()

    async def test_claim_search_falls_back_to_open_web(self):
        urls, _, _ = await self._search([], curated_first=True)
        self.assertEqual(urls, [self.WEB.url])

    async def test_question_search_never_uses_wikipedia(self):
        # Question-style searches find the wrong article; time-sensitive ones need the web
        urls, wiki, _ = await self._search([self.WIKI])
        self.assertEqual(urls, [self.WEB.url])
        wiki.assert_not_awaited()

    async def test_claim_searches_ask_for_curated_evidence(self):
        retriever = SearchRetriever(backend="duckduckgo")
        search = mock.AsyncMock(return_value=[])
        with mock.patch.object(retriever, "search", search):
            await retriever.search_for_propositions([SimpleNamespace(id=0, text="A claim.")])
        search.assert_awaited_once_with("A claim.", curated_first=True)


class IntegerPlausibilityTests(unittest.TestCase):
    def test_asked_sentence_decides(self):
        cases = [
            ("He builds 4 levels. What is the average square footage of a level?", True),  # gsm_75
            ("What percentage of the students passed?", True),
            ("How fast does the car go, in miles per hour?", True),
            # gsm_20: the fractions are in the set-up, not the question
            ("10 liters are two-thirds water and 15 liters are three-fifths water. "
             "How much water is in the remaining 24 liters?", False),
            ("Tom has 3 boxes of 12 eggs and breaks 5. How many eggs are left?", False),
        ]
        for query, want in cases:
            with self.subTest(query=query):
                self.assertEqual(asks_fractional_quantity(query), want)

    @staticmethod
    def _traces(query: str) -> list[str]:
        verifier = ProgramVerifier(None, num_programs=2)

        async def fake_write(*_a, **_k):
            return "def solution():\n    return 7.5\n"

        verifier._write_program = fake_write
        _, traces, _ = asyncio.run(verifier.verify(query, "plan", ["Final answer: 7"], "Final answer: 7"))
        return traces

    def test_fractional_program_kept_for_an_average(self):
        traces = self._traces("A team scores 7 and 8 points. What is the average score per game?")
        self.assertTrue(any("result=7.5" in t for t in traces))

    def test_fractional_program_rejected_for_a_count(self):
        traces = self._traces("Sam has 15 apples and gives half to Ann. How many apples does Sam keep?")
        self.assertTrue(any("implausible non-integer answer 7.5" in t for t in traces))


if __name__ == "__main__":
    unittest.main()
