"""What a compaction replaced: the original messages behind a summary, for the chat view.

A deep compaction (compaction/engine.py) and the agent's compact_context
(compaction/manual.py) archive the segments they replace and put one summary segment in
their place. The chat view shows that summary as one folded line; unfolding it loads the
originals from here. Nothing here changes the conversation: the model's context stays as
compacted (recall and pin are the tools that bring an original back into it).

* `record` notes, at the moment of the compaction, which segments the summary replaced
  (conv.compaction_state["replaced"][summary id] = {"ids", "tokens", "ts"}).
* A later compaction replaces the earlier summary too. That summary is then one of the
  originals and can be unfolded in turn.
* Chats compacted before this record existed have only the archive. Their originals are
  matched by position (`exact` is False): every archived segment no record names goes to
  the summary that starts at or before it, in the order of the conversation, and earlier
  summaries inside are left out because their originals are listed directly.
* A segment comes back as it was first written: a tool result the incremental tiers or
  curate_context had shortened is read from its blob.
"""
from __future__ import annotations

import time
from typing import Any

from .blobs import get_blob
from .segments import Conversation, Segment, K_SUMMARY, K_TOOL_CALL, S_ORIGINAL

KEY = "replaced"


def record(conv: Conversation, summary: Segment, victims: list[Segment], tokens: int) -> None:
    conv.compaction_state.setdefault(KEY, {})[summary.id] = {
        "ids": [s.id for s in victims], "tokens": int(tokens), "ts": time.time()}


def info(conv: Conversation, summary_id: str) -> dict[str, Any]:
    """What the folded line says without reading the archive; {} for an unrecorded compaction."""
    entry = (conv.compaction_state.get(KEY) or {}).get(summary_id)
    if not entry:
        return {}
    return {"count": len(entry["ids"]), "tokens": entry.get("tokens") or 0, "ts": entry.get("ts")}


def chat_segments(conv: Conversation) -> list[dict[str, Any]]:
    """The live segments for the chat view; a summary carries what `info` knows of it."""
    out = []
    for seg in conv.segments:
        d = seg.to_dict()
        if seg.kind == K_SUMMARY:
            d["compaction"] = info(conv, seg.id)
        out.append(d)
    return out


def _load(conv: Conversation, sid: str) -> Segment | None:
    try:
        return conv.archived_by_id(sid)
    except (RuntimeError, ValueError, OSError):
        return None                       # the blob is gone or unreadable


def _as_written(conv: Conversation, seg: Segment) -> dict[str, Any]:
    body = seg.body
    if seg.state != S_ORIGINAL:
        # A call's blob is its rendering for recall, not its body.
        full = get_blob(seg.blob_id) if seg.blob_id and seg.kind != K_TOOL_CALL else None
        if full is None:
            full = seg.original_body
        if full is not None:
            body = full
    calls = (seg.observation or {}).get("original_tool_calls")      # arguments curate replaced
    d = {"id": seg.id, "seq": seg.seq, "role": seg.role, "kind": seg.kind, "body": body,
         "created_at": seg.created_at, "tool_calls": calls if calls is not None else seg.tool_calls,
         "tool_call_id": seg.tool_call_id, "tool_name": seg.tool_name, "images": seg.images,
         "original_tokens": seg.original_tokens, "state": seg.state}
    if seg.kind == K_SUMMARY:
        d["compaction"] = info(conv, seg.id)
    return d


def _by_position(conv: Conversation, summary_id: str, replaced: dict) -> list[Segment]:
    """Originals of a compaction no record names (see the module text)."""
    recorded = {sid for entry in replaced.values() for sid in entry.get("ids") or []}
    archived = [seg for sid in conv.archive if (seg := _load(conv, sid)) is not None]
    order = lambda s: (s.seq, s.created_at)
    pool = sorted((s for s in conv.segments if s.kind == K_SUMMARY and s.id not in replaced), key=order)
    if not pool:
        pool = sorted((s for s in archived if s.kind == K_SUMMARY and s.id not in replaced), key=order)
    if summary_id not in {s.id for s in pool}:
        return []
    mine = []
    for seg in sorted((s for s in archived if s.id not in recorded and s.kind != K_SUMMARY), key=order):
        owner = next((p for p in reversed(pool) if p.seq <= seg.seq), pool[0])
        if owner.id == summary_id:
            mine.append(seg)
    return mine


def originals(conv: Conversation, summary_id: str) -> dict[str, Any]:
    """The segments the summary `summary_id` replaced, as they were written.

    KeyError when the conversation has no such summary, live or archived.
    """
    live = next((s for s in conv.segments if s.id == summary_id and s.kind == K_SUMMARY), None)
    if live is None:
        old = _load(conv, summary_id) if summary_id in conv.archive else None
        if old is None or old.kind != K_SUMMARY:
            raise KeyError(summary_id)
    replaced = conv.compaction_state.get(KEY) or {}
    entry = replaced.get(summary_id)
    missing = 0
    if entry:
        segs = []
        for sid in entry.get("ids") or []:
            seg = _load(conv, sid)
            if seg is None:
                missing += 1
            else:
                segs.append(seg)
    else:
        segs = _by_position(conv, summary_id, replaced)
    return {"summary_id": summary_id, "exact": bool(entry), "missing": missing, "count": len(segs),
            "tokens": sum(s.original_tokens for s in segs),
            "segments": [_as_written(conv, s) for s in segs]}
