"""Web page and API. Run: uvicorn app:app"""
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from explain import NoSummary, explain
from search import search

app = FastAPI()
log = logging.getLogger("uvicorn.error")


class Query(BaseModel):
    text: str = Field(min_length=10, max_length=2000, pattern=r"\w")


@app.get("/")
def page():
    return FileResponse(Path(__file__).parent / "index.html")


# POST, not GET: people type health details, which must not end up in URLs and server logs.
@app.post("/api/search")
def api_search(query: Query):
    return search(query.text)


# shortcut: one summary keeps the graphics card busy for seconds, add a rate limit before putting this online.
@app.post("/api/explain")
def api_explain(query: Query):
    cases = search(query.text)
    if not cases:
        raise HTTPException(404, "No similar cases to explain.")
    try:
        return explain(query.text, cases)
    except OSError as e:  # Ollama isn't running, the model isn't downloaded, or it took too long.
        log.error("Can't get a reply from Ollama: %s", e)
        raise HTTPException(503, "The AI isn't available right now. The cases below still work.")
    except NoSummary as e:
        log.error("No summary: %s", e)
        raise HTTPException(502, "The AI couldn't write a summary this time. You can try again, or read the cases below.")
