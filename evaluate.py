"""Measure search quality two ways. Run: python evaluate.py (about 3 minutes)

Clinical wording: each 2025+ case plays a new user. Its opening request sentence is the query, minus the
official "has requested authorization and coverage for" that no user would type. Only cases from before
2025 can be found. A result is relevant when California's staff filed both cases under the same
diagnosis and treatment. Those labels are never part of the searched text.

Everyday wording: hand-written questions in everyday_questions.csv, each with the treatment labels that
count as relevant. Questions with no labels are unrelated to health care and should find nothing.
"""
import csv
import random
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from search import DB, MIN_SCORE, by_keyword, by_meaning, candidates, embed, rerank

SAMPLE, K = 600, 5
METHODS = ("keyword", "meaning", "both", "reranked")
OFFICIAL_PHRASE = re.compile(
    r"^.*?\brequest(ed|s|ing)?\b\s*((prospective|authorization|reimbursement|coverage|and|for|of|the)\s+)*", re.I
)


def as_user_would_type(request):
    return OFFICIAL_PHRASE.sub("", request) or request


def run(texts, before_id):
    """For each text, the case ids each method finds, and the reranker's best score."""
    def one(job):
        text, vector = job
        db = sqlite3.connect(DB)
        both = candidates(db, text, vector, before_id)
        scored = rerank(db, text, both)
        found = {
            "keyword": by_keyword(db, text, K, before_id),
            "meaning": by_meaning(vector, K, before_id),
            "both": both[:K],
            "reranked": [i for _, i in scored[:K]],
        }
        db.close()
        return found, scored[0][0]

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, zip(texts, embed(texts))))


def report(title, results, relevant):
    print(f"\n{title}\n{'search':<10}{'relevant in top 5':>19}{'at least one':>14}")
    for method in METHODS:
        counts = [sum(relevant(n, i) for i in found[method]) for n, (found, _) in enumerate(results)]
        print(f"{method:<10}{sum(counts) / K / len(counts):>19.1%}{sum(c > 0 for c in counts) / len(counts):>14.1%}")


def clinical(rows):
    cutoff = next(r[0] for r in rows if r[1] >= 2025)
    label = {r[0]: (r[2], r[3]) for r in rows}
    won = {r[0]: r[4] for r in rows}
    earlier = Counter(label[i] for i in range(cutoff))
    queries = [
        r for r in rows[cutoff:]
        if r[3] != "Other" and earlier[label[r[0]]] >= K and "necessary" not in r[5].lower()
    ]
    queries = random.Random(0).sample(queries, min(SAMPLE, len(queries)))
    results = run([as_user_would_type(q[5]) for q in queries], cutoff)
    report(f"Clinical wording: {len(queries)} new cases, searching {cutoff} older ones", results,
           lambda n, i: label[i] == label[queries[n][0]])
    guessed = sum((sum(won[i] for i in found["reranked"]) > K / 2) == bool(q[4])
                  for q, (found, _) in zip(queries, results)) / len(queries)
    wins = sum(q[4] for q in queries) / len(queries)
    print(f"Outcome guessed from the reranked top 5: {guessed:.1%} right."
          f" Always guessing the more common outcome: {max(wins, 1 - wins):.1%}.")


def everyday(rows):
    with open(Path(__file__).parent / "everyday_questions.csv", encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))
    related = [q for q in questions if q["treatments"]]
    unrelated = [q for q in questions if not q["treatments"]]
    accepted = [tuple(q["treatments"].split("|")) for q in related]
    results = run([q["question"] for q in related], len(rows))
    report(f"Everyday wording: {len(related)} hand-written questions", results,
           lambda n, i: rows[i][3].startswith(accepted[n]))
    rejected = [q["question"] for q, (_, best) in zip(related, results) if best < MIN_SCORE]
    noise = run([q["question"] for q in unrelated], len(rows))
    passed = [q["question"] for q, (_, best) in zip(unrelated, noise) if best >= MIN_SCORE]
    print(f"Real questions wrongly given no results: {len(rejected)}/{len(related)} {rejected}")
    print(f"Unrelated questions wrongly given results: {len(passed)}/{len(unrelated)} {passed}")


if __name__ == "__main__":
    db = sqlite3.connect(DB)
    rows = db.execute("SELECT id, year, diagnosis, treatment_sub, won, request FROM cases ORDER BY id").fetchall()
    db.close()
    everyday(rows)
    clinical(rows)
