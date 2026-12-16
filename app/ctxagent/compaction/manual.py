"""Agent-directed deep compaction (the `compact_context` tool).

The automatic deep compaction decides by pressure. It cannot know that a task is
DONE: when the conversation moves to a new topic, the whole earlier work (file
reads, logs, test output) is dead weight that every later request pays to read
from the cache (~0.1x input price per token per request). The agent is the one
party that knows where the topic boundary is and what of the old work still
matters, so this tool lets it say so:

    compact_context(summary="...", until=7)

* `until` counts back like a curate_context reference (curate.items: 1 is the newest tool
  result, tool call or answer before the call); everything up to and including that item is
  replaced. A tool batch is not split: a cut inside one moves before it. Without `until` the
  cut is the newest user message, which stays.
* Everything between the system prompt and the cut is ARCHIVED (losslessly:
  `recall(segment_id)` still returns any of it) and replaced by ONE summary
  segment whose text the agent wrote itself. No summariser call, no cost, and the
  author is the party that knows which facts are load-bearing.
* Manual pins stay verbatim, together with their whole tool group (a call never loses
  its results or vice versa).
* An index of the archived tool results (id, tool, first line) is appended to the
  summary (capped), so a later recall knows its handle.
* The cut never reaches into the tool batch that is running this call.

Cache economics (reported): after the rewrite the retained prefix is written to
the cache once (~1.25x input price) instead of read (~0.1x); every later request
then reads `before - after` fewer tokens. Break-even after
    n = 1.15 * after / (0.1 * (before - after))
requests - typically a handful when a large finished topic goes.
"""
from __future__ import annotations

import time

from ..segments import (Conversation, Segment, K_SYSTEM, K_USER, K_SUMMARY, K_TOOL_CALL,
                        K_TOOL_RESULT, K_MEDIA)
from .deep_plan import groups
from . import curate, economics
from .. import compacted, tokens

INDEX_MAX_ENTRIES = 60


def _cut_index(conv: Conversation, until=None) -> tuple[int, str]:
    """(index of the first segment that stays, the cut in words)."""
    segs = conv.segments
    last_call = max((i for i, s in enumerate(segs) if s.kind == K_TOOL_CALL), default=len(segs))
    if until is not None and str(until).strip() != "":
        try:
            n = int(str(until).strip().lstrip('#'))
        except (TypeError, ValueError):
            raise ValueError(f"until: {until!r} is not a reference (1 = the newest item, 2 the one before, ...)")
        found = curate.items(conv)
        if not 1 <= n <= len(found):
            raise ValueError(f"until={n}: there are {len(found)} items (1 = the newest)")
        last = found[-n].seg
        idx = next(i for i, s in enumerate(segs) if s is last) + 1
        how = f"item {n}"
        stop = idx
        while stop < len(segs) and segs[stop].kind in (K_TOOL_RESULT, K_MEDIA):
            stop += 1
        if stop > idx and all(s.kind == K_MEDIA for s in segs[idx:stop]):
            idx = stop      # only the images of the last replaced result follow: they go with it
        elif stop > idx:    # inside a tool batch: the snap below moves the cut before the batch
            how = f"the tool batch of item {n}, which is not split"
    else:
        idx = max((i for i, s in enumerate(segs[:last_call]) if s.kind == K_USER), default=None)
        if idx is None:
            raise ValueError("no user message before the current batch to keep from")
        how = "the last user message"
    # Never into the running batch; snap back to the start of the tool group it falls in.
    idx = min(idx, last_call)
    while 0 < idx < len(segs) and segs[idx].kind in (K_TOOL_RESULT, K_MEDIA):
        idx -= 1
    return idx, how


def _index_line(s: Segment) -> str:
    first = (s.original_body or s.body or "").strip().split("\n", 1)[0]
    first = first.replace("\r", "")[:110]
    return f"- {s.id}  {s.tool_name or s.kind}  ({s.original_tokens or s.tokens()} tok)  {first}"


def compact(conv: Conversation, session_id: str, *, summary: str, until=None,
            tool_overhead: int = 0, cfg=None, price: dict | None = None,
            calibration: float = 1.0) -> dict:
    """With `cfg` (a CompactionConfig) the break-even uses this chat's prices and expected
    remaining requests (economics.verdict); without it, a fixed estimate."""
    summary = (summary or "").strip()
    if not summary:
        raise ValueError("summary is empty: it is all that remains of the replaced part")
    segs = conv.segments
    head = 0
    while head < len(segs) and segs[head].kind == K_SYSTEM:
        head += 1
    cut, how = _cut_index(conv, until)
    where = f"up to and including {how}" if how.startswith("item ") else f"before {how}"
    if cut <= head:
        raise ValueError("nothing to compact before the cut")

    kept_groups, victims = [], []
    for g in groups(segs[head:cut]):
        pinned = any(s.pinned and s.pin_scope == "manual" and s.kind != K_SUMMARY for s in g)
        (kept_groups if pinned else victims).append(g)
    victim_segs = [s for g in victims for s in g]
    kept_segs = [s for g in kept_groups for s in g]
    if not victim_segs:
        raise ValueError("every segment before the cut is pinned: nothing to compact")

    before = conv.total_tokens() + tool_overhead
    removed = sum(s.tokens() for s in victim_segs)
    body = summary
    results = [s for s in victim_segs if s.kind == K_TOOL_RESULT]
    lines = [_index_line(s) for s in results[-INDEX_MAX_ENTRIES:]]
    if lines:
        more = len(results) - len(lines)
        body += ("\n\nArchived tool results (recall(segment_id) restores any of them exactly"
                 + (f"; {more} older ones not listed" if more > 0 else "") + "):\n" + "\n".join(lines))
    wrapped = (f"[Context compacted by the agent at its own request: {len(victim_segs)} segments "
               f"(~{removed} tokens) {where} archived and replaced by this handoff. "
               "Any archived segment id is still recallable.]\n\n" + body)
    summary_seg = Segment(seq=victim_segs[0].seq, role="user", kind=K_SUMMARY, body=wrapped, pinned=True)
    after = before - removed + summary_seg.tokens()
    saved = before - after
    breakeven = (1.15 * after / (0.1 * saved)) if saved > 0 else None
    verdict = None
    if cfg is not None:
        # Everything after the system prompt is new: the summary and every kept segment are
        # written to the cache again; each later request reads `saved` fewer tokens.
        head_tokens = tool_overhead + sum(s.tokens() for s in segs[:head])
        verdict = economics.verdict(max(0, saved), max(0, after - head_tokens),
                                    price or economics.rates(None, cfg.rewrite_cache_cost_ratio),
                                    economics.horizon(conv, cfg), calibration)
        breakeven = verdict["breakeven_requests"]
    report = {
        "cut": how, "compacted_segments": len(victim_segs),
        "compacted_tokens": removed, "kept_verbatim_before_cut": len(kept_segs),
        "summary_tokens": summary_seg.tokens(), "before_tokens": before, "after_tokens": after,
        "saved_tokens": saved,
        "cache_breakeven_requests": round(breakeven, 1) if breakeven is not None else None,
    }
    if saved <= 0:
        raise ValueError(f"the summary ({summary_seg.tokens()} tok) is not smaller than what it "
                         f"replaces ({removed} tok): nothing gained")
    conv.archive_segments(victim_segs, session_id)
    compacted.record(conv, summary_seg, victim_segs, removed)          # the chat view unfolds them
    conv.segments = segs[:head] + [summary_seg] + kept_segs + segs[cut:]
    st = conv.compaction_state
    st["turns_since_deep"] = 0
    # A compaction is a review too: like a curate_context that replaced something it restarts the review
    # counter, so the next hint (and the overdue safety net) counts from here.
    st["batches"] = 0
    st.pop("new_tokens", None)
    st.pop("review_due", None)
    st.setdefault("manual_compactions", []).append({"ts": time.time(), "saved": saved,
                                                   "segments": len(victim_segs)})
    report["summary_id"] = summary_seg.id
    return report
