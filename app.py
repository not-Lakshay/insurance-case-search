"""Web page and API. Run: uvicorn app:app"""
import ipaddress
import logging
import time
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from explain import NOTICE, NoSummary, explain
from search import search, wall

app = FastAPI()
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"))
log = logging.getLogger("uvicorn.error")
SUMMARIES_PER_HOUR = 10
# shortcut: counts live in memory, use a login or CAPTCHA if people abuse it.
recent = defaultdict(list)


@app.middleware("http")
async def protect(request: Request, call_next):
    """No other site may show this one in a frame, and browsers must not guess file types."""
    response = await call_next(request)
    response.headers.update({
        "Content-Security-Policy": "frame-ancestors 'none'",
        "X-Frame-Options": "DENY",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "strict-origin-when-cross-origin",
    })
    return response


def address(request):
    """The visitor's network address, only from a header that a visitor cannot fake."""
    # Cloudflare, in front of Render, sets this one itself and refuses requests that bring their own.
    found = request.headers.get("cf-connecting-ip") or request.client.host
    try:
        ip = ipaddress.ip_address(found)
    except ValueError:
        return found
    # One home connection gets a whole /64 of IPv6 addresses, so that counts as one person.
    return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else found


def allow(person, now):
    """True if this person has summaries left this hour, and counts this one."""
    recent[person] = [t for t in recent[person] if now - t < 3600]
    if len(recent[person]) >= SUMMARIES_PER_HOUR:
        return False
    recent[person].append(now)
    return True


class Query(BaseModel):
    text: str = Field(min_length=10, max_length=2000, pattern=r"\w")


@app.get("/")
def page():
    html = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("{{AI_NOTICE}}", NOTICE))


@app.get("/api/wall")
def api_wall():
    return wall()


# POST, not GET: people type health details, which must not end up in URLs and server logs.
@app.post("/api/search")
def api_search(query: Query):
    return search(query.text)


@app.post("/api/explain")
def api_explain(query: Query, request: Request):
    cases = search(query.text)
    if not cases:
        raise HTTPException(404, "No similar cases to explain.")
    if not allow(address(request), time.time()):
        raise HTTPException(429, "You've reached the limit of AI summaries for now. Please try again in an hour.")
    try:
        return explain(query.text, cases)
    except OSError as e:  # Ollama isn't running, Groq's daily limit is used up, or it took too long.
        log.error("Can't get a reply from the AI: %s", e)
        raise HTTPException(503, "The AI isn't available right now. The cases below still work.")
    except NoSummary as e:
        log.error("No summary: %s", e)
        raise HTTPException(502, "The AI couldn't write a summary this time. You can try again, or read the cases below.")
