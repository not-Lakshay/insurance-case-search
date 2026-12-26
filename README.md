# Has anyone won a case like mine?

**Try it: https://insurance-case-search.onrender.com** (free hosting, so the first visit can take a minute to wake up)

![Results for "breathing machine for sleeping": an AI summary of why patients won and lost, beside a wall of all 42,573 decisions with the five closest marked](screenshot.png)

Describe a denied health insurance claim and see the five most similar real cases, who won, and why. An AI model can then
explain in plain English why patients won or lost, with a real quote behind each point. Everything runs free, on your own
computer or online.
It searches about 42,600 decisions by independent doctors, published by California's Department of Managed Health Care.

## Run it

```powershell
python -m venv $HOME\.venvs\insurance-cases
& $HOME\.venvs\insurance-cases\Scripts\Activate.ps1
pip install -r requirements.txt
python build.py              # once: downloads the data and model, builds the index
python -m uvicorn app:app --port 8001    # then open http://localhost:8001
```

For the AI summaries, install [Ollama](https://ollama.com/download) and run `ollama pull qwen3.5:4b` once (3.3 GB). It is
free and needs no account or key. Without it, search still works and the page says the AI isn't available.

### Put it online for free

`render.yaml` sets up free hosting on [Render](https://render.com), with the AI summaries written by
[Groq](https://console.groq.com)'s free service instead of Ollama. Neither needs a card. In Render, choose New > Blueprint,
pick this repository and paste a Groq key when asked for `GROQ_API_KEY`. If a later push doesn't update the site, use
Manual Deploy.

Tested under the free plan's limits (512 MB of memory, a tenth of a processor): a search takes 6-7 seconds, or about 19 for
the first. Four at once took about 33 seconds. Render also puts the site to sleep after 15 quiet minutes and takes about a
minute to wake it.

`python -m unittest` runs the tests. `python evaluate.py` measures search quality.

## How it works

1. `build.py` cleans each report, separates the request from the reasoning, and drops the verdict boilerplate.
2. `search.py` searches two ways: by keyword (SQLite full-text search, BM25) and by meaning (embeddings and cosine
   similarity). It merges the two lists with reciprocal rank fusion, then a cross-encoder rereads the top 10 against the
   question and picks the best five.
3. `explain.py` sends the five cases, with every sentence numbered, to a small AI model (Ollama, or Groq online), only when the
   user clicks "Explain these cases with AI". The model must reply with sentence numbers, and the app looks up the quotes,
   so quotes can't be invented. Points about won cases can only use sentences from won cases, and the same for lost ones.
4. `app.py` serves the page and the API.

## Results

`python evaluate.py` takes about 3 minutes and runs two tests. "Relevant" is judged by the treatment (and, for clinical
wording, diagnosis) that California's staff filed each case under, which the search never sees.

| Share of top 5 that is relevant | Clinical wording (600 cases) | Everyday wording (50 questions) |
|---|---|---|
| Keyword | 56.1% | 40.4% |
| Meaning | 53.7% | 55.6% |
| Both | 53.3% | 55.6% |
| **Both, then reranked (used in the app)** | **54.9%** | **58.0%** |

- **One test wasn't enough.** Clinical wording alone made keyword search look best. Everyday wording, which is how real
  users write, shows it is the weakest.
- **Reranking's gain is small and not yet certain:** about 2 points on each test, too few to be sure with 50 questions.
- **Reranking 10 cases is enough.** Reranking 50 scored 56.0% and 58.8%, within the noise, for five times the work. That
  saving is what makes free hosting possible.
- **Reranking also spots unrelated questions**, so the app can say it found nothing. It turned away 8 of 10 unrelated
  questions, but also 1 of 50 real ones ("camera down my throat to look at my stomach"). The cutoff was adjusted using these
  same questions, so expect slightly worse on new ones.
- **Similar cases don't predict who wins.** Guessing from the top 5 is right 77.0% of the time; always guessing the more
  common outcome is right 76.8% of the time.
- **Boilerplate matters.** On 500 separate cases, removing "has requested authorization and coverage for" from the query
  raised meaning search from 41.3% to 55.5%.

### Fine-tuning the embedding model

`write_questions.py` and `train.py` teach the embedding model that a request and a *different* case with the same diagnosis
and treatment belong together. Training used 30,000 cases from before 2025, about 11 minutes on a laptop GPU (RTX 4060).
The live site doesn't use this model yet.

| Whole search, share of top 5 that is relevant | Original | Fine-tuned | Change (± standard error) |
|---|---|---|---|
| Clinical wording, 600 new cases | 54.9% | **60.8%** | **+5.9 ± 0.8 points** |
| Everyday wording, 50 hand-written questions | 58.0% | 61.2% | +3.2 ± 3.1 points |
| Everyday wording, 200 AI-written practice questions | **34.5%** | 31.8% | -2.7 ± 1.4 points |

- **The clinical gain is clear. The everyday result is not:** the two sets of questions disagree.
- **The first attempt failed in an instructive way.** Trained on clinical wording only, the model gained on clinical wording
  but its meaning search fell from 33.1% to 24.3% on everyday questions. Adding 2,000 training requests rewritten in a
  patient's words, by a local AI model, recovered part of that (29.1%), and combined search no longer lost ground.
- One more real question wrongly gets no results (2 of 50 instead of 1).
- The tuned model is a 34 MB file. Rebuilding the whole index with it took 3.5 minutes on the laptop's processor.

### Choosing the AI model

On the same four questions, `qwen3.5:4b` took 6-7 seconds and compared wins with losses. The bigger `qwen3:8b` took 9 or
more and mostly listed facts. The first summary after a break takes 20-25 seconds while the model loads (RTX 4060, 8 GB).

## Limits

- Only denials that reached independent review in California are included, so win rates don't apply to denials in general.
- The everyday questions and their expected answers were written by hand, by the same author as the search.
- **Real quotes don't guarantee a right summary.** In 8 test summaries (29 points), read by hand once, 2 points weren't
  backed by their quotes. One had it backwards: it listed a stress fracture as a reason for a knee MRI when the quote says
  the opposite.
- Online, each person gets 10 summaries an hour, and Groq's free plan allows about 100 a day for everyone together. The
  person limit goes by network address, which can be faked.
- Online, descriptions go to Groq. It says it doesn't keep them by default but may log some for up to 30 days to investigate
  faults or abuse.
- The check above used the local model. In 6 summaries from Groq's (26 points), 1 point overstated its quotes and about 5
  added details the quotes didn't show.
- Similar cases are not a prediction, and this is not legal or medical advice.

Data: [Independent Medical Review Determinations](https://data.chhs.ca.gov/dataset/independent-medical-review-imr-determinations-trend),
California Department of Managed Health Care, listed on data.ca.gov as CC BY.
