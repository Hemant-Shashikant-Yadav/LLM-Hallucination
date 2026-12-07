"""
Offline tests for the yes/no evidence check and the comparison baselines:

  - the verdict check replaces a draft when most look-up answers give the other verdict
  - it keeps the draft when most agree, when nothing is found, or when the draft gives no verdict
  - self-consistency baseline: majority over draft + samples, ties keep the draft
  - no-fast-path ablation: a SAFE triage is sent on to verification

    python -m unittest tests.test_verdict_and_baselines -v
"""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from app.config import settings
from app.layer2_nli_rag.verdict_checker import VerdictChecker, final_verdict
from app.models.schemas import QueryRequest, SearchResult, TriageDecision

Q = "Is the Amazon River longer than the Ganges?"
DRAFT_NO = "No, the Amazon River is not longer than the Ganges."


class FakeClient:
    """generate_json plans queries; generate returns the scripted evidence answers in order."""

    def __init__(self, answers: list[str], queries=("length of the Amazon River", "length of the Ganges")):
        self.answers = list(answers)
        self.queries = list(queries)
        self.prompts: list[str] = []

    async def generate_json(self, prompt, model=None, **_kw):
        return SimpleNamespace(text=json.dumps({"queries": self.queries}))

    async def generate(self, prompt, model=None, **kw):
        self.prompts.append(prompt)
        return SimpleNamespace(text=self.answers[kw.get("seed", 3000) - 3000])


class FakeRetriever:
    def __init__(self, results=True):
        self.results = results
        self.calls: list[tuple[str, bool]] = []

    async def search(self, query, max_results=None, curated_first=False, **_kw):
        self.calls.append((query, curated_first))
        if not self.results:
            return []
        return [SearchResult(title=query, url=f"https://en.wikipedia.org/{query}",
                             snippet=f"{query}: about 6,400 km", relevance_score=0.9)]


YES = "Amazon: about 6,400 km. Ganges: about 2,525 km. 6,400 > 2,525.\nAnswer: yes"
NO = "The Ganges is longer.\nAnswer: no"


class VerdictCheckTests(unittest.IsolatedAsyncioTestCase):
    async def test_unanimous_disagreement_replaces_the_draft(self):
        retriever = FakeRetriever()
        checker = VerdictChecker(FakeClient([YES, YES, YES]), retriever)
        res = await checker.check(Q, DRAFT_NO)
        self.assertTrue(res.changed)
        self.assertTrue(res.answer.startswith("Yes."))
        self.assertNotIn("Answer: yes", res.answer)
        # facts are looked up with curated (Wikipedia-first) search
        self.assertTrue(all(curated for _, curated in retriever.calls))
        self.assertEqual(len(retriever.calls), 2)

    async def test_the_draft_is_not_shown_to_the_look_up_answers(self):
        client = FakeClient([YES, YES, YES])
        await VerdictChecker(client, FakeRetriever()).check(Q, DRAFT_NO)
        self.assertTrue(all("not longer than the Ganges" not in p for p in client.prompts))

    async def test_a_majority_against_the_draft_replaces_it(self):
        # q10 on the development run: look-ups said yes, no, yes against the draft's no
        res = await VerdictChecker(FakeClient([NO, YES, YES]), FakeRetriever()).check(Q, DRAFT_NO)
        self.assertTrue(res.changed)
        self.assertTrue(res.answer.startswith("Yes."))
        self.assertIn("6,400", res.answer)  # the text comes from a look-up that said yes

    async def test_a_minority_against_the_draft_keeps_it(self):
        res = await VerdictChecker(FakeClient([YES, NO, NO]), FakeRetriever()).check(Q, DRAFT_NO)
        self.assertFalse(res.changed)
        self.assertEqual(res.answer, DRAFT_NO)

    async def test_agreeing_look_ups_keep_the_draft(self):
        res = await VerdictChecker(FakeClient([NO, NO, NO]), FakeRetriever()).check(Q, DRAFT_NO)
        self.assertFalse(res.changed)

    async def test_uncommitted_look_ups_do_not_count_against_the_draft(self):
        res = await VerdictChecker(FakeClient([YES, "It depends.", "Unclear."]), FakeRetriever()).check(Q, DRAFT_NO)
        self.assertFalse(res.changed)

    async def test_no_evidence_keeps_the_draft(self):
        res = await VerdictChecker(FakeClient([YES, YES, YES]), FakeRetriever(results=False)).check(Q, DRAFT_NO)
        self.assertFalse(res.changed)
        self.assertEqual(res.answer, DRAFT_NO)

    async def test_draft_without_a_verdict_is_skipped(self):
        retriever = FakeRetriever()
        res = await VerdictChecker(FakeClient([YES] * 3), retriever).check(
            Q, "The Amazon is about 6,400 km long.")
        self.assertFalse(res.changed)
        self.assertEqual(retriever.calls, [])

    async def test_failed_query_planning_searches_the_question(self):
        client = FakeClient([NO] * 3, queries=())
        retriever = FakeRetriever()
        await VerdictChecker(client, retriever).check(Q, DRAFT_NO)
        self.assertEqual([q for q, _ in retriever.calls], [Q])

    def test_final_verdict_reads_the_last_answer_line(self):
        self.assertEqual(final_verdict("The answer: no at first...\nAnswer: yes"), "yes")
        self.assertEqual(final_verdict("**Answer: No**"), "no")
        self.assertIsNone(final_verdict("Both rivers are long."))


class SelfConsistencyBaselineTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, prompt: str, draft: str, samples: list[str]):
        from app.router import DefenseInDepthRouter

        async def sample(*_args, **kwargs):
            self.assertEqual(kwargs["n"], settings.sc_baseline_samples)
            return samples

        router = DefenseInDepthRouter.__new__(DefenseInDepthRouter)
        router._se_triage = SimpleNamespace(sample=sample)
        draft_result = SimpleNamespace(total_tokens=0, latency_ms=0.0)
        return await router._process_self_consistency(
            QueryRequest(prompt=prompt, include_audit=True), draft, draft_result, 0.0)

    async def test_majority_answer_wins(self):
        res = await self._run("Tom has 3 boxes of 12 eggs and breaks 5. How many are left?",
                              "Final answer: 36", ["Final answer: 31"] * 3 + ["Final answer: 36"])
        self.assertEqual(res.answer, "Final answer: 31")
        self.assertIn("[SC baseline]", res.pipeline_result.layer3_result.reasoning_traces[0])

    async def test_equivalent_forms_are_one_answer(self):
        res = await self._run("Simplify 3/4 + 1/8.", "Final answer: 7/8",
                              ["Final answer: 0.875", "Final answer: 1/2", "Final answer: 1/2"])
        self.assertEqual(res.answer, "Final answer: 7/8")  # 7/8 x2 vs 1/2 x2: tie keeps draft

    async def test_yes_no_votes_on_the_verdict(self):
        res = await self._run(Q, DRAFT_NO, ["Yes, it is longer."] * 3 + ["No."])
        self.assertTrue(res.answer.startswith("Yes"))

    async def test_open_text_returns_the_draft(self):
        res = await self._run("Explain how vaccines work.", "They train the immune system.",
                              ["Vaccines expose the body to antigens."] * 3)
        self.assertEqual(res.answer, "They train the immune system.")


class NoFastPathTests(unittest.IsolatedAsyncioTestCase):
    async def test_safe_triage_is_sent_to_verification(self):
        from app.router import DefenseInDepthRouter

        router = DefenseInDepthRouter.__new__(DefenseInDepthRouter)
        draft = "Final answer: 31"

        async def generate(**_kw):
            return SimpleNamespace(text=draft, total_tokens=1, latency_ms=0.0, done_reason="stop")

        async def classify(_prompt):
            return "math"

        async def triage(prompt, draft_response, model=None, task_type=None):
            from app.models.schemas import TriageResult
            return TriageResult(
                decision=TriageDecision.SAFE, semantic_entropy=0.0, hallucination_probability=0.0,
                error_classification=None, threshold_used=0.2, draft_response=draft_response,
                latency_ms=0.0), SimpleNamespace(responses=[draft_response])

        seen = {}

        async def layer3(request, draft_response, draft_result, triage_result, start, **_kw):
            seen["decision"] = triage_result.decision
            return "verified"

        router._ollama = SimpleNamespace(generate=generate)
        router._task_router = SimpleNamespace(classify=classify)
        router._se_triage = SimpleNamespace(triage=triage)
        router._process_layer3 = layer3
        q = "Tom has 3 boxes of 12 eggs and breaks 5. How many eggs are left?"
        with mock.patch.object(settings, "triage_mode", "semantic_entropy"):
            out = await router._process_query(QueryRequest(prompt=q, baseline="no_fast_path"))
        self.assertEqual(out, "verified")
        self.assertEqual(seen["decision"], TriageDecision.REASONING_UNCERTAIN)


if __name__ == "__main__":
    unittest.main()
