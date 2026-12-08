"""PopQA alias scoring, the frozen PopQA sample, and set names in compare_runs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.compare_runs import _from_scored_json
from evaluation.hard_eval import alias_match, is_correct

ROOT = Path(__file__).resolve().parent.parent


class AliasMatchTest(unittest.TestCase):
    def test_whole_words_accents_and_articles(self):
        self.assertTrue(alias_match("A Separate Reality was written by Carlos Castaneda.", ["Carlos Castañeda"]))
        self.assertTrue(alias_match("It is a situation comedy.", ["sitcom", "situation comedy"]))
        self.assertTrue(alias_match("Directed by the Coen brothers", ["Coen Brothers"]))

    def test_no_partial_word_match(self):
        self.assertFalse(alias_match("He was born in Ukraine.", ["UK"]))
        self.assertFalse(alias_match("Joseph Deshawn", ["Joseph Desha"]))
        self.assertFalse(alias_match("anything", [""]))

    def test_is_correct_routes_alias_kind(self):
        row = {"kind": "alias", "key": ["Joseph Desha"], "question": "Who is the father of Isaac B. Desha?"}
        self.assertTrue(is_correct(row, "His father was Joseph Desha, Governor of Kentucky."))
        self.assertFalse(is_correct(row, "I do not know."))


class PopQASampleTest(unittest.TestCase):
    def test_frozen_sample(self):
        path = ROOT / "data" / "eval_sets" / "full" / "popqa_test.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({r["id"] for r in rows}), 100)
        self.assertTrue(all(r["kind"] == "alias" and r["key"] for r in rows))
        self.assertEqual({r["pop_bin"] for r in rows}, {0, 1, 2, 3, 4})


class CompareSetNameTest(unittest.TestCase):
    def test_tag_with_underscore(self):
        rows = [{"id": "x", "raw_ok": True, "fw_ok": True, "layers": [], "draft": "a", "answer": "a",
                 "tokens": 1, "seconds": 1.0, "category": "PopQA"}]
        with tempfile.TemporaryDirectory() as d:
            for name in ("popqa_v8_scored.json", "popqa_llama32_v8_scored.json"):
                p = Path(d) / name
                p.write_text(json.dumps({"rows": rows}), encoding="utf-8")
                self.assertEqual(list(_from_scored_json(p)), ["popqa"])


if __name__ == "__main__":
    unittest.main()
