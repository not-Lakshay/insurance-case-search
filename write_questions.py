"""Rewrite 2,000 training requests as a patient would type them, using Ollama. Run: python write_questions.py

train.py needs this: trained on clinical wording alone, the model got worse at everyday wording. Safe to stop and rerun.
"""
import json
import random
import sqlite3
import time
import urllib.request
from collections import defaultdict

from evaluate import as_user_would_type
from explain import OLLAMA_MODEL, OLLAMA_URL
from search import DATA, DB

OUTPUT = DATA / "everyday_training.json"
TOTAL, AT_ONCE = 2000, 10
PROMPT = """You get numbered requests for medical care, in clinical wording. Rewrite each one as one short sentence an \
ordinary patient with no medical training would type into a search box. Use everyday words, describe drugs and \
procedures by what they do instead of naming them where you can, and use no medical jargon. Reply in JSON with the \
rewritten sentences in the same order."""


def choose(rows):
    """Case ids spread over as many different diagnoses and treatments as possible."""
    found, rng = defaultdict(list), random.Random(0)
    for i, *label in rows:
        found[tuple(label)].append(i)
    piles = [rng.sample(ids, len(ids)) for _, ids in sorted(found.items()) if len(ids) > 1]
    rng.shuffle(piles)
    return [pile[depth] for depth in range(max(map(len, piles))) for pile in piles if len(pile) > depth][:TOTAL]


def rewrite(requests):
    body = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": "\n".join(f"{n}. {r[:300]}" for n, r in enumerate(requests, 1))},
        ],
        "format": {"type": "array", "items": {"type": "string"}, "minItems": len(requests), "maxItems": len(requests)},
        "stream": False,
        "think": False,
        "options": {"num_ctx": 4096, "num_predict": 900, "temperature": 0.7, "seed": 0},
    }
    request = urllib.request.Request(OLLAMA_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(json.load(response)["message"]["content"])


def main():
    db = sqlite3.connect(DB)
    rows = db.execute(
        "SELECT id, diagnosis, treatment_sub FROM cases WHERE year < 2025 AND treatment_sub != 'Other'"
    ).fetchall()
    requests = dict(db.execute("SELECT id, request FROM cases"))
    db.close()
    done = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {}
    todo = [i for i in choose(rows) if str(i) not in done]
    start = time.time()
    for at in range(0, len(todo), AT_ONCE):
        ids = todo[at:at + AT_ONCE]
        try:
            written = rewrite([as_user_would_type(requests[i]) for i in ids])
        except (OSError, ValueError) as e:
            print(f"skipped {AT_ONCE}: {e}", flush=True)
            continue
        if len(written) == len(ids):
            done.update({str(i): text for i, text in zip(ids, written)})
            OUTPUT.write_text(json.dumps(done), encoding="utf-8")
        if at % 200 == 0:
            print(f"{len(done)}/{TOTAL}, {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
