"""Turn California's public review data into a searchable index. Run once: python build.py"""
import csv
import html
import re
import sqlite3
import urllib.request

import numpy as np

from search import DATA, DB, VECTORS, embed

SOURCE = (
    "https://data.chhs.ca.gov/dataset/b79b3447-4c10-4ae6-84e2-1076f83bb24e/resource/"
    "3340c5d7-4054-4d03-90e0-5f44290ed095/download/independent-medical-review-imr-determinations-trends.csv"
)
LABEL = re.compile(
    r"^(Findings\s*:|Nature of Statutory Criteria/\s*Case Summary\s*:"
    r"|The physician reviewer found that(?=\s*Nature of Statutory))\s*",
    re.I,
)

# Many reports have no space between sentences ("an MRI.The patient"); two characters before the dot spares "U.S."
SENTENCE_END = re.compile(r"(?<=[A-Za-z0-9)%][A-Za-z0-9)%]\.)\s*(?=[A-Z])")


def clean(text):
    """Return (request, reasoning): what was asked for, and the review without its verdict boilerplate."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = re.sub(r"\s+", " ", text).strip()
    text = re.split(r"\s*(?:Final Result|Credentials/\s*Qualifications)\s*:", text, flags=re.I)[0]
    while LABEL.match(text):
        text = LABEL.sub("", text, count=1)
    sentences = SENTENCE_END.split(text)
    request = next((s for s in sentences[:3] if re.search(r"\brequest", s, re.I)), sentences[0])
    request = re.sub(r"^The physician reviewer found that\s+", "", request, flags=re.I)
    return request[:1].upper() + request[1:], text


def load_cases(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    # Oldest first, so "cases before year X" is just "ids below N" (evaluate.py relies on this).
    rows.sort(key=lambda r: int(r["ReportYear"]))
    cases, seen = [], set()
    for r in rows:
        request, reasoning = clean(r["Findings"])
        if len(reasoning) < 80 or reasoning in seen:
            continue
        seen.add(reasoning)
        cases.append((
            len(cases), r["ReferenceID"], int(r["ReportYear"]),
            r["DiagnosisCategory"], r["TreatmentCategory"], r["TreatmentSubCategory"],
            r["Determination"].startswith("Overturned"), request, reasoning,
        ))
    print(f"{len(cases)} cases kept, {len(rows) - len(cases)} empty or duplicate dropped")
    return cases


def main():
    DATA.mkdir(exist_ok=True)
    source = DATA / "imr.csv"
    if not source.exists():
        print("Downloading 85 MB of case data...")
        partial = source.with_suffix(".part")
        urllib.request.urlretrieve(SOURCE, partial)
        partial.rename(source)
    cases = load_cases(source)

    DB.unlink(missing_ok=True)
    db = sqlite3.connect(DB)
    db.execute(
        "CREATE TABLE cases (id INTEGER PRIMARY KEY, ref, year, diagnosis, treatment, treatment_sub,"
        " won, request, reasoning)"
    )
    db.executemany("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?)", cases)
    db.execute(
        "CREATE VIRTUAL TABLE cases_fts USING"
        " fts5(reasoning, content=cases, content_rowid=id, tokenize='porter')"
    )
    db.execute("INSERT INTO cases_fts(cases_fts) VALUES ('rebuild')")
    db.commit()
    db.close()

    # shortcut: embeds only the first 500 characters (request + early reasoning) to keep the build short on a laptop;
    # embed the full text in chunks if evaluate.py shows meaning search lagging
    np.save(VECTORS, embed([c[-1][:500] for c in cases], progress=True))


if __name__ == "__main__":
    main()
