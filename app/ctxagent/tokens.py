"""Token counting.

We use cl100k_base as a provider-agnostic approximation. It is within a few
percent for Llama/Claude/GPT-family text, and the compaction engine only needs
*relative* accuracy to make good decisions.
"""

from __future__ import annotations

import functools
from typing import Any

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - fallback path
    _ENC = None

# Per-message framing overhead charged by chat APIs (role, delimiters).
MESSAGE_OVERHEAD = 4
# Tool-call plumbing is heavier (id, type, function wrapper).
TOOLCALL_OVERHEAD = 12


@functools.lru_cache(maxsize=8192)
def _count_cached(text: str) -> int:
    if _ENC is None:
        return max(1, len(text) // 4)
    return len(_ENC.encode(text, disallowed_special=()))


def count(text: str | None) -> int:
    if not text:
        return 0
    # Long strings blow out the LRU; count those uncached.
    if len(text) > 20_000:
        if _ENC is None:
            return max(1, len(text) // 4)
        return len(_ENC.encode(text, disallowed_special=()))
    return _count_cached(text)


#: Opaque reasoning blocks of OpenAI models (`reasoning_details` entries of type
#: `reasoning.encrypted` with format `openai-responses-v1` and a `data` blob). The provider
#: counts a block it gets back at the reasoning tokens it reported for that response plus a
#: little framing, not at the length of the blob. Measured on GPT-6.2 Sol over 102 responses
#: (bench/BENCH_V2_FINDINGS.md, 6.4 P1): provider count = 1.00 x reported reasoning tokens
#: + 10 to 17 per response; a blob has about 4,500 characters of envelope and 11.7 characters
#: per reasoning token. Counting len/4 was 7 times too high. Blocks of other formats were not
#: measured and keep len/4.
OPAQUE_FORMATS = ("openai-responses-v1",)
OPAQUE_BLOCK_OVERHEAD = 12
OPAQUE_ENVELOPE_CHARS = 4500
OPAQUE_CHARS_PER_TOKEN = 11.7
#: Version of the local estimate. Requests record it with their prompt estimate, so that the
#: calibration does not mix ratios taken with different estimators (agent.token_calibration).
ESTIMATOR = 2
_OPAQUE_KNOWN: dict[tuple, int] = {}   # block key -> provider tokens (note_reasoning)
_OPAQUE_KNOWN_MAX = 50_000


def _opaque_key(data: str) -> tuple:
    return (len(data), data[:24], data[-24:])


def fitted_opaque(block: dict[str, Any]) -> bool:
    """An opaque block of a format whose provider-side count is known (OPAQUE_FORMATS)."""
    return (isinstance(block, dict) and block.get("format") in OPAQUE_FORMATS
            and isinstance(block.get("data"), str) and bool(block["data"]))


def has_fitted_opaque(blocks: list[dict[str, Any]] | None) -> bool:
    return any(fitted_opaque(b) for b in blocks or [])


def reported_reasoning(usage: dict[str, Any] | None) -> int:
    """Reasoning tokens of a response as the provider's usage reports them, 0 if it does not."""
    for key in ("completion_tokens_details", "output_tokens_details"):
        detail = (usage or {}).get(key)
        if isinstance(detail, dict):
            try:
                n = int(detail.get("reasoning_tokens") or 0)
            except (TypeError, ValueError):
                n = 0
            if n > 0:
                return n
    return 0


def note_reasoning(blocks: list[dict[str, Any]] | None, reasoning_tokens: int | None) -> None:
    """Remember what the provider counts for the opaque blocks of one response (formats of
    OPAQUE_FORMATS only): its reported reasoning tokens, shared among the blocks by length.
    count_message then uses that figure instead of the estimate by length. Segments call
    this when they are created or loaded."""
    opaque = [b["data"] for b in blocks or [] if fitted_opaque(b)]
    if not opaque or not reasoning_tokens or reasoning_tokens <= 0:
        return
    total = sum(len(d) for d in opaque)
    for d in opaque:
        key = _opaque_key(d)
        _OPAQUE_KNOWN.pop(key, None)   # a block noted again counts as new
        _OPAQUE_KNOWN[key] = round(reasoning_tokens * len(d) / total) + OPAQUE_BLOCK_OVERHEAD
    while len(_OPAQUE_KNOWN) > _OPAQUE_KNOWN_MAX:   # oldest first; those fall back to the length estimate
        del _OPAQUE_KNOWN[next(iter(_OPAQUE_KNOWN))]


def count_opaque(data: str) -> int:
    """Tokens of one opaque block of a fitted format: the provider's figure when known
    (note_reasoning), else an estimate from its length."""
    known = _OPAQUE_KNOWN.get(_opaque_key(data))
    if known is not None:
        return known
    return OPAQUE_BLOCK_OVERHEAD + max(0, round((len(data) - OPAQUE_ENVELOPE_CHARS) / OPAQUE_CHARS_PER_TOKEN))


def count_message(msg: dict[str, Any]) -> int:
    """Token cost of one OpenAI-format chat message."""
    total = MESSAGE_OVERHEAD
    content = msg.get("content")
    if isinstance(content, str):
        total += count(content)
    elif isinstance(content, list):
        for block in content:
            if block.get("type") == "image_ref":
                total += int(block["image"].get("estimated_tokens", 4096))
            elif block.get("type") == "image_url":
                total += 4096  # estimates only; never count base64 as text
            elif block.get("type") == "text":
                total += count(block.get("text", ""))
    for block in msg.get("reasoning_details") or []:
        # Opaque reasoning contributes context too. This is an estimate, never billing.
        total += count(block.get('text') or block.get('summary') or '')
        if fitted_opaque(block):
            total += count_opaque(block['data'])
        elif block.get('data'):
            total += max(1, len(block['data']) // 4)
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        total += TOOLCALL_OVERHEAD
        total += count(fn.get("name") or "")
        total += count(fn.get("arguments") or "")
    if msg.get("name"):
        total += count(msg["name"])
    return total


def count_messages(msgs: list[dict[str, Any]]) -> int:
    return sum(count_message(m) for m in msgs) + 3


def count_tools(tool_specs: list[dict[str, Any]]) -> int:
    """Tool definitions are part of every request's prefix."""
    import json

    if not tool_specs:
        return 0
    return count(json.dumps(tool_specs, ensure_ascii=False)) + 8


def truncate_to_tokens(text: str, budget: int, *, head_ratio: float = 0.6) -> str:
    """Keep the head and tail of `text`, dropping the middle.

    Head-and-tail beats head-only for tool output: the head has the command and
    the schema, the tail usually has the result and the error.

    The result is *guaranteed* to fit the budget. That matters because callers
    treat it as a hard cap: a character-count estimate of "4 chars per token"
    overshoots badly on token-dense text (long identifiers, CJK, base64), which
    is exactly the content most likely to need truncating.
    """
    if budget <= 0:
        return ""
    if count(text) <= budget:
        return text

    lines = text.splitlines()
    if len(lines) <= 4:
        # No line structure to exploit - cut characters, then verify. Binary
        # search on the character count converges in a handful of encodes.
        lo, hi = 0, len(text)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            head_n = int(mid * head_ratio)
            tail_n = max(0, mid - head_n)
            omitted = max(0, len(text) - head_n - tail_n)
            cand = (f"{text[:head_n]}\n… [{omitted} characters omitted] …\n"
                    f"{text[len(text) - tail_n:]}" if tail_n else
                    f"{text[:head_n]}\n… [{omitted} characters omitted] …")
            if count(cand) <= budget:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        return best or f"… [{len(text)} characters omitted] …"

    head_budget = int(budget * head_ratio)
    tail_budget = budget - head_budget

    head: list[str] = []
    used = 0
    for ln in lines:
        c = count(ln) + 1
        if used + c > head_budget:
            break
        head.append(ln)
        used += c

    tail: list[str] = []
    used = 0
    for ln in reversed(lines):
        c = count(ln) + 1
        if used + c > tail_budget:
            break
        tail.append(ln)
        used += c
    tail.reverse()

    omitted = len(lines) - len(head) - len(tail)
    if omitted <= 0:
        return text
    marker = f"… [{omitted} lines omitted for brevity] …"
    out = "\n".join(head + [marker] + tail)
    # The per-line accounting above ignores the marker and can land a token or
    # two over. Shave from the head until it genuinely fits.
    while head and count(out) > budget:
        head.pop()
        omitted += 1
        marker = f"… [{omitted} lines omitted for brevity] …"
        out = "\n".join(head + [marker] + tail)
    return out
