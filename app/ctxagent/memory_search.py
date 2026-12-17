"""Search over the memory files: by keywords, and by meaning when vectors are available.

The unit is a section (memory.chunks): its path, its description and its own details.

* Keywords: BM25 over the words of each section; the title counts three times, the
  description twice. Always available, nothing leaves the machine.
* Vectors: each section and the query are embedded through OpenRouter's embeddings
  endpoint (POST /api/v1/embeddings, the same key as the chats) and compared by cosine.
  A section's vector is cached in `<data>/memory/vectors.db` under the hash of its text,
  so a section is embedded once per change. Without an OpenRouter key, with vectors
  switched off, or when the request fails, the search says so and uses keywords alone.

Both rankings are merged by reciprocal rank fusion, so a section found by both comes first.
"""
from __future__ import annotations

import array
import hashlib
import math
import re
import sqlite3
import time
from operator import mul

from . import config, memory, store

DEFAULT_MODEL = "openai/text-embedding-3-small"
DIMENSIONS = 512          # asked for; a model that does not take the parameter gives its own size
SETTING = "memory_search"
BATCH = 64
MAX_CHARS = 8000          # of one section sent for embedding
VECTOR_FLOOR = 0.3        # cosine below this is not a match
VECTOR_BAND = 0.15        # nor is one this far below the best section
RRF_K = 60

_no_dimensions: set[str] = set()   # models that rejected `dimensions`, for this process


class Unavailable(Exception):
    """Vectors cannot be used right now; the text is the reason shown to the caller."""


def settings() -> dict:
    saved = store.get_setting(SETTING) or {}
    model = str(saved.get("embedding_model") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return {"vectors": bool(saved.get("vectors", True)), "embedding_model": model}


def save_settings(patch: dict) -> dict:
    current = settings()
    if "vectors" in patch:
        current["vectors"] = bool(patch["vectors"])
    if "embedding_model" in patch:
        model = str(patch["embedding_model"] or "").strip() or DEFAULT_MODEL
        if len(model) > 200 or not re.fullmatch(r"[\w.:/-]+", model):
            raise ValueError("embedding_model must be a model id such as openai/text-embedding-3-small")
        current["embedding_model"] = model
    store.set_setting(SETTING, current)
    return current


# ------------------------------------------------------------------------ keywords

def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", (text or "").casefold())


#: Words of a question that say nothing about its subject (English and German).
STOPWORDS = frozenset("""a an and are as at be by do does for from has have how i in is it its of on or
that the this to was we what when where which who why with you your
der die das den dem des ein eine einen einem einer und oder ist sind war wie was wo wer warum
wann welche welcher welches mit von zu zum zur im in auf an fuer für ich wir du sie es nicht""".split())


def query_terms(query: str) -> set[str]:
    """The words of a query that are searched for: all of them unless some carry meaning."""
    found = set(words(query))
    return (found - STOPWORDS) or found


def _weighted(chunk: dict) -> list[str]:
    return (words(chunk["title"]) * 3 + words(chunk["path"]) + words(chunk["description"]) * 2
            + words(chunk["details"]))


def keyword_scores(chunks: list[dict], query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """BM25 of every chunk for the query (0 = no query word occurs in it)."""
    terms = query_terms(query)
    docs = [_weighted(c) for c in chunks]
    if not terms or not docs:
        return [0.0] * len(chunks)
    mean = sum(len(d) for d in docs) / len(docs) or 1.0
    scores = [0.0] * len(docs)
    for term in terms:
        counts = [d.count(term) for d in docs]
        n = sum(1 for c in counts if c)
        if not n:
            continue
        idf = math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
        for i, tf in enumerate(counts):
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(docs[i]) / mean))
    return scores


def snippet(chunk: dict, query: str, lines: int = 2, width: int = 220) -> str:
    """The lines of the details that carry query words (the description is shown anyway)."""
    terms = query_terms(query)
    found = []
    for line in chunk["details"].split("\n"):
        text = " ".join(line.split())
        if text and terms & set(words(text)):
            found.append(text if len(text) <= width else text[:width - 1] + "…")
            if len(found) == lines:
                break
    return "\n".join(found)


# ------------------------------------------------------------------------- vectors

def _url() -> str:
    return config.OPENROUTER_URL.rsplit("/chat/completions", 1)[0] + "/embeddings"


def _db() -> sqlite3.Connection:
    memory.root().mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(memory.root() / "vectors.db", timeout=30.0)
    c.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, model TEXT NOT NULL, "
              "data BLOB NOT NULL, used REAL NOT NULL)")
    return c


def _key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{DIMENSIONS}\n{text}".encode("utf-8")).hexdigest()


def _unit(vector) -> array.array:
    v = array.array("f", vector)
    norm = math.sqrt(sum(map(mul, v, v))) or 1.0
    return array.array("f", (x / norm for x in v))


def _cached(keys: list[str]) -> dict[str, array.array]:
    out: dict[str, array.array] = {}
    if not keys:
        return out
    c = _db()
    try:
        with c:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                marks = ",".join("?" * len(part))
                for key, data in c.execute(f"SELECT key,data FROM vectors WHERE key IN ({marks})", part):
                    v = array.array("f")
                    v.frombytes(data)
                    out[key] = v
                c.execute(f"UPDATE vectors SET used=? WHERE key IN ({marks})", [time.time(), *part])
            # Sections that changed or went away leave their old vectors behind.
            c.execute("DELETE FROM vectors WHERE used < ?", (time.time() - 90 * 86400,))
    finally:
        c.close()
    return out


def _remember(model: str, rows: dict[str, array.array]) -> None:
    if not rows:
        return
    c = _db()
    try:
        with c:
            c.executemany("INSERT OR REPLACE INTO vectors (key,model,data,used) VALUES (?,?,?,?)",
                          [(k, model, v.tobytes(), time.time()) for k, v in rows.items()])
    finally:
        c.close()


async def embed(texts: list[str], model: str, policy: str = "eu_us") -> tuple[list[array.array], dict]:
    """Unit vectors for the texts, and the usage the provider reported (tokens, cost)."""
    import httpx
    from . import llm, providers
    if not config.api_key():
        raise Unavailable("no OpenRouter key is saved")
    headers = llm._headers()
    routing = None
    try:
        routing = providers.routing_payload(await providers.allowed_slugs(policy))
    except Exception:  # the provider list could not be loaded: the request says what is allowed
        routing = None
    vectors: list[array.array] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0)) as client:
        for start in range(0, len(texts), BATCH):
            batch = [t[:MAX_CHARS] or " " for t in texts[start:start + BATCH]]
            data = None
            for with_dimensions in ((True, False) if model not in _no_dimensions else (False,)):
                payload = {"model": model, "input": batch, "encoding_format": "float"}
                if with_dimensions:
                    payload["dimensions"] = DIMENSIONS
                if routing:
                    payload["provider"] = routing
                try:
                    r = await client.post(_url(), headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    raise Unavailable(f"the embeddings request failed ({type(exc).__name__})")
                try:
                    data = r.json()
                except ValueError:
                    data = {}
                error = data.get("error") if isinstance(data, dict) else None
                if r.status_code == 200 and not error and isinstance(data.get("data"), list):
                    break
                message = str((error or {}).get("message") or f"HTTP {r.status_code}")[:200]
                if with_dimensions and r.status_code in (400, 404, 422):
                    _no_dimensions.add(model)     # try once more with the model's own size
                    data = None
                    continue
                raise Unavailable(f"the embeddings request for {model} failed: {message}")
            if data is None:
                raise Unavailable(f"the embeddings request for {model} failed")
            rows = sorted(data["data"], key=lambda d: d.get("index", 0))
            if len(rows) != len(batch):
                raise Unavailable("the embeddings answer does not match the request")
            vectors.extend(_unit(row["embedding"]) for row in rows)
            reported = data.get("usage") or {}
            usage["prompt_tokens"] += int(reported.get("prompt_tokens") or 0)
            usage["cost"] += float(reported.get("cost") or 0)
    return vectors, usage


def _chunk_text(chunk: dict) -> str:
    head = chunk["file"] + (memory.SEP + chunk["path"] if chunk["path"] else "")
    return "\n".join(x for x in (head, chunk["description"], chunk["details"]) if x)


async def vector_scores(chunks: list[dict], query: str, model: str, policy: str = "eu_us",
                        account=None, embedder=None) -> list[float]:
    """Cosine of every chunk with the query. `embedder` replaces the request (tests)."""
    embedder = embedder or embed
    texts = [_chunk_text(c) for c in chunks]
    keys = [_key(model, t) for t in texts]
    have = _cached(keys)
    missing = [i for i, k in enumerate(keys) if k not in have]
    wanted = [texts[i] for i in missing] + [query]
    vectors, usage = await embedder(wanted, model, policy)
    if account is not None and (usage.get("prompt_tokens") or usage.get("cost")):
        try:
            await account(usage, model)
        except Exception:
            pass
    fresh = {keys[i]: vectors[n] for n, i in enumerate(missing)}
    _remember(model, fresh)
    have.update(fresh)
    q = vectors[-1]
    out = []
    for k in keys:
        v = have[k]
        out.append(sum(map(mul, q, v)) if len(v) == len(q) else 0.0)
    return out


# -------------------------------------------------------------------------- search

async def search(query: str, scopes: list[str], limit: int = 6, *, policy: str = "eu_us",
                 account=None, embedder=None) -> dict:
    """The sections that fit the query best. Returns the hits, how the search ran
    ('keywords + vectors' or 'keywords') and, when vectors were left out, why."""
    query = " ".join(str(query or "").split())
    if not query:
        raise ValueError("the query is empty")
    limit = max(1, min(20, int(limit or 6)))
    chunks = memory.chunks(scopes)
    st = settings()
    result = {"hits": [], "mode": "keywords", "model": None, "why": "", "sections": len(chunks)}
    if not chunks:
        return result
    kw = keyword_scores(chunks, query)
    vec = None
    if not st["vectors"]:
        result["why"] = "vector search is switched off"
    else:
        try:
            vec = await vector_scores(chunks, query, st["embedding_model"], policy, account, embedder)
            result.update(mode="keywords + vectors", model=st["embedding_model"])
        except Unavailable as exc:
            result["why"] = str(exc)
    fused: dict[int, float] = {}
    by_kw = sorted((i for i, s in enumerate(kw) if s > 0), key=lambda i: -kw[i])
    for rank, i in enumerate(by_kw):
        fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
    if vec is not None:
        floor = max(VECTOR_FLOOR, max(vec) - VECTOR_BAND)
        by_vec = sorted((i for i, s in enumerate(vec) if s >= floor), key=lambda i: -vec[i])[:30]
        for rank, i in enumerate(by_vec):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
    for i in sorted(fused, key=lambda i: -fused[i])[:limit]:
        c = chunks[i]
        result["hits"].append({
            "scope": c["scope"], "file": c["file"], "section": c["path"], "title": c["title"],
            "description": c["description"], "snippet": snippet(c, query),
            "tokens": c["tokens"], "subsections": c["subsections"],
            "keywords": kw[i] > 0,
            "similarity": round(vec[i], 3) if vec is not None else None,
        })
    return result


def render(result: dict, query: str) -> str:
    """The result as the agent reads it."""
    how = result["mode"] + (f" ({result['model']})" if result.get("model") else "")
    if result.get("why"):
        how += f"; vectors not used: {result['why']}"
    if not result["hits"]:
        return (f"No section matches {query!r} in {result['sections']} sections. Searched by {how}.")
    out = [f"{len(result['hits'])} of {result['sections']} sections for {query!r}, best first. "
           f"Searched by {how}."]
    for h in result["hits"]:
        where = h["file"] + (": " + h["section"] if h["section"] else " (top of the file)")
        size = f"{h['tokens']} tok" + (f", {h['subsections']} subsection{'s' if h['subsections'] != 1 else ''}" if h["subsections"] else "")
        found = "+".join(x for x in ("keywords" if h["keywords"] else "",
                                     f"similarity {h['similarity']}" if h["similarity"] is not None
                                     else "") if x)
        out.append(f"\n- {where}  [{size}; {found}]")
        if h["description"]:
            out.append(f"  {h['description']}")
        for line in h["snippet"].split("\n"):
            if line:
                out.append(f"  > {line}")
    out.append("\nmemory_read with a file and section returns the full text.")
    return "\n".join(out)
