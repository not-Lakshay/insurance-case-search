"""Run: python -m unittest"""
import io
import json
import sqlite3
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import app
import explain
import search
from build import clean
from search import by_keyword, fuse


class Clean(unittest.TestCase):
    def test_splits_request_and_drops_verdict(self):
        request, reasoning = clean(
            "Findings: The physician reviewer found that Nature of Statutory Criteria/Case Summary: "
            "The patient&#8217;s parent has requested <b>weekly</b> Zepbound.The patient has sleep apnea."
            "Final Result: The denial should be overturned.Credentials/Qualifications: Board-certified."
        )
        self.assertEqual(request, "The patient’s parent has requested weekly Zepbound.")
        self.assertTrue(reasoning.endswith("sleep apnea."))

    def test_removes_reviewer_prefix_from_request(self):
        request, _ = clean("Findings: The physician reviewer found that a patient has requested an MRI. It helps.")
        self.assertEqual(request, "A patient has requested an MRI.")


class Search(unittest.TestCase):
    def test_agreement_between_lists_wins(self):
        self.assertEqual(fuse([1, 2, 3], [4, 2, 5])[0], 2)

    def test_keyword_search_survives_query_syntax_and_respects_cutoff(self):
        db = sqlite3.connect(":memory:")
        db.execute("CREATE VIRTUAL TABLE cases_fts USING fts5(reasoning)")
        db.executemany("INSERT INTO cases_fts(rowid, reasoning) VALUES (?, ?)", [(0, "knee mri"), (1, "knee mri")])
        self.assertEqual(by_keyword(db, 'knee" AND (NOT mri*', 5, 1), [0])

    def test_wall_has_one_bit_per_case(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.db"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE cases (id INTEGER PRIMARY KEY, won)")
            db.executemany("INSERT INTO cases VALUES (?, ?)", [(0, 1), (1, 0), (2, 1)])
            db.commit()
            db.close()
            search.wall.cache_clear()
            with patch.object(search, "DB", path):
                self.assertEqual(search.wall(), {"count": 3, "won": "oA=="})
            search.wall.cache_clear()

    def test_unrelated_cases_are_dropped(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.db"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE cases (id INTEGER PRIMARY KEY, reasoning)")
            db.executemany("INSERT INTO cases VALUES (?, ?)", [(0, "pizza"), (1, "knee mri"), (2, "knee brace")])
            db.commit()
            db.close()
            scores = {"pizza": search.MIN_SCORE - 1, "knee mri": 1.0, "knee brace": 2.0}
            with (
                patch.object(search, "DB", path),
                patch.object(search, "embed", return_value=[None]),
                patch.object(search, "vectors", return_value=[None] * 3),
                patch.object(search, "candidates", return_value=[0, 1, 2]),
                patch.object(search, "reranker") as reranker,
            ):
                reranker.return_value.rerank = lambda query, texts, batch_size: [scores[t] for t in texts]
                self.assertEqual([c["id"] for c in search.search("knee")], [2, 1])


class Explain(unittest.TestCase):
    CASES = [
        {"ref": "MN1", "won": 1, "reasoning": "An MRI helps."},
        {"ref": "MN2", "won": 0, "reasoning": "A patient asked.There were no records."},
    ]

    def ask(self, lost, done_reason="stop"):
        content = json.dumps({"won": [{"sentences": ["1.1"], "text": "It helps."}], "lost": lost})
        reply = io.BytesIO(json.dumps({"message": {"content": content}, "done_reason": done_reason}).encode())
        with patch("urllib.request.urlopen", return_value=reply):
            return explain.explain("knee mri", self.CASES)

    def test_each_quote_comes_from_its_case(self):
        self.assertEqual(self.ask([{"sentences": ["2.2", "2.2"], "text": "Records were missing."}]), [
            {"won": True, "text": "It helps.", "sources": [{"ref": "MN1", "quote": "An MRI helps."}]},
            {"won": False, "text": "Records were missing.", "sources": [{"ref": "MN2", "quote": "There were no records."}]},
        ])

    def test_unfinished_or_wrongly_sourced_answers_are_not_shown(self):
        for sentences, done_reason in [(["2.2"], "length"), (["9.9"], "stop"), (["1.1"], "stop")]:
            with self.subTest(sentences), self.assertRaises(explain.NoSummary):
                self.ask([{"sentences": sentences, "text": "You will win"}], done_reason)

    def test_groq_replies_are_read_the_same_way(self):
        content = json.dumps({"won": [{"sentences": ["1.1"], "text": "It helps."}]})
        reply = io.BytesIO(json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}).encode())
        with patch.object(explain, "GROQ_KEY", "test"), patch("urllib.request.urlopen", return_value=reply) as urlopen:
            points = explain.explain("knee mri", self.CASES[:1])
        self.assertEqual(points[0]["sources"], [{"ref": "MN1", "quote": "An MRI helps."}])
        self.assertEqual(urlopen.call_args[0][0].full_url, explain.GROQ_URL)

    def test_long_groq_replies_are_trimmed_not_refused(self):
        case = {"ref": "MN1", "won": 1, "reasoning": "An MRI helps.The knee hurts.The brace failed."}
        content = json.dumps({"won": [{"sentences": ["1.1", "1.2", "1.3"], "text": "It helps."}] * 5})
        reply = io.BytesIO(json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}).encode())
        with patch.object(explain, "GROQ_KEY", "test"), patch("urllib.request.urlopen", return_value=reply) as urlopen:
            points = explain.explain("knee mri", [case])
        self.assertEqual([len(p["sources"]) for p in points], [2, 2, 2])
        self.assertNotIn(b"maxItems", urlopen.call_args[0][0].data)

    def test_the_reason_for_a_refused_request_is_kept(self):
        body = io.BytesIO(b'{"error": {"message": "limit reached"}}')
        error = urllib.error.HTTPError("url", 429, "Too Many Requests", {}, body)
        with patch("urllib.request.urlopen", side_effect=error), self.assertRaisesRegex(OSError, "429: limit reached"):
            explain.explain("knee mri", self.CASES)


class RateLimit(unittest.TestCase):
    def test_each_person_has_an_hourly_limit(self):
        with patch.object(app, "recent", app.defaultdict(list)):
            self.assertEqual([app.allow("a", 0) for _ in range(11)], [True] * 10 + [False])
            self.assertTrue(app.allow("b", 0))
            self.assertTrue(app.allow("a", 3600))

    def test_a_faked_address_does_not_reset_the_limit(self):
        def seen(**headers):
            raw = [(k.replace("_", "-").encode(), v.encode()) for k, v in headers.items()]
            return app.address(app.Request({"type": "http", "client": ("10.0.0.1", 1), "headers": raw}))

        self.assertEqual(seen(cf_connecting_ip="198.51.100.7", x_forwarded_for="203.0.113.1"), "198.51.100.7")
        self.assertEqual(seen(x_forwarded_for="203.0.113.1"), "10.0.0.1")
        self.assertEqual(seen(cf_connecting_ip="2001:db8::1"), seen(cf_connecting_ip="2001:db8::2"))


if __name__ == "__main__":
    unittest.main()
