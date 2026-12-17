"""Opaque reasoning blocks are counted at what the provider counts for them.

Measured on GPT-6.2 Sol (bench/BENCH_V2_FINDINGS.md, 6.4 P1): a block that is sent back costs
the reasoning tokens reported for its response plus a few tokens, not a quarter of its length.
With len/4 the app's estimate was 7 times too high for these blocks, the calibration hit its
lower bound of 0.8 and a 200k threshold cut at 103k to 179k provider tokens."""
import asyncio
from unittest.mock import patch

import pytest

from ctxagent import accounting, tokens
from ctxagent.segments import Conversation, K_TOOL_CALL, Segment
from tests.test_productivity import make_session


@pytest.fixture(autouse=True)
def _fresh_registry():
    tokens._OPAQUE_KNOWN.clear()
    yield
    tokens._OPAQUE_KNOWN.clear()


def blob(n: int, seed: str = "a") -> str:
    return (seed * 40 + "0123456789abcdef" * (n // 16 + 1))[:n]


def block(n: int, seed: str = "a") -> dict:
    return {"type": "reasoning.encrypted", "data": blob(n, seed), "format": "openai-responses-v1", "index": 0}


def test_reported_reasoning_reads_both_usage_shapes():
    assert tokens.reported_reasoning({"completion_tokens_details": {"reasoning_tokens": 245}}) == 245
    assert tokens.reported_reasoning({"output_tokens_details": {"reasoning_tokens": 31}}) == 31
    assert tokens.reported_reasoning({"completion_tokens_details": {"reasoning_tokens": 0}}) == 0
    assert tokens.reported_reasoning({"completion_tokens_details": None}) == 0
    assert tokens.reported_reasoning(None) == 0


def test_a_block_without_a_figure_is_estimated_from_its_length():
    # pilot: a block of 7,681 characters stood for 245 reported reasoning tokens
    n = tokens.count_opaque(blob(7681))
    assert 250 <= n <= 330
    assert n < 7681 // 4 / 5
    # the envelope alone is a few tokens, never negative
    assert tokens.count_opaque(blob(3000)) == tokens.OPAQUE_BLOCK_OVERHEAD


def test_the_providers_figure_replaces_the_estimate():
    b = block(7681)
    tokens.note_reasoning([b], 245)
    assert tokens.count_opaque(b["data"]) == 245 + tokens.OPAQUE_BLOCK_OVERHEAD
    msg = {"role": "assistant", "content": None, "tool_calls": [], "reasoning_details": [b]}
    assert tokens.count_message(msg) == tokens.MESSAGE_OVERHEAD + 245 + tokens.OPAQUE_BLOCK_OVERHEAD


def test_several_blocks_share_the_figure_by_length():
    a, b = block(6000, "a"), block(12000, "b")
    tokens.note_reasoning([a, b, {"type": "reasoning.summary", "summary": "visible"}], 900)
    assert tokens.count_opaque(a["data"]) == 300 + tokens.OPAQUE_BLOCK_OVERHEAD
    assert tokens.count_opaque(b["data"]) == 600 + tokens.OPAQUE_BLOCK_OVERHEAD


def test_no_figure_and_no_blocks_change_nothing():
    tokens.note_reasoning([block(8000)], 0)
    tokens.note_reasoning([], 500)
    tokens.note_reasoning([{"type": "reasoning.text", "text": "plain"}], 500)
    assert not tokens._OPAQUE_KNOWN


def test_a_segment_counts_its_blocks_by_the_reported_figure_and_keeps_it():
    b = block(10177)
    seg = Segment(seq=1, role="assistant", kind=K_TOOL_CALL, tool_calls=[], reasoning_details=[b], reasoning_tokens=368)
    assert seg.tokens() == tokens.MESSAGE_OVERHEAD + 368 + tokens.OPAQUE_BLOCK_OVERHEAD
    assert seg.original_tokens == seg.tokens()
    d = seg.to_dict()
    assert d["reasoning_tokens"] == 368
    tokens._OPAQUE_KNOWN.clear()                      # a new process
    again = Segment.from_dict(d)
    assert again.reasoning_tokens == 368
    assert again.tokens() == seg.tokens()


def test_a_stored_segment_without_the_figure_still_loads():
    b = block(10177)
    d = Segment(seq=1, role="assistant", kind=K_TOOL_CALL, tool_calls=[], reasoning_details=[b]).to_dict()
    d.pop("reasoning_tokens")                          # as stored before this field existed
    old = Segment.from_dict(d)
    assert old.reasoning_tokens == 0
    assert old.tokens() == tokens.MESSAGE_OVERHEAD + tokens.count_opaque(b["data"]) < 700


def test_conversation_total_follows_the_figure():
    conv = Conversation()
    conv.new("user", "user", "hello")
    before = conv.total_tokens()
    conv.new("assistant", K_TOOL_CALL, "", tool_calls=[], reasoning_details=[block(21034)], reasoning_tokens=952)
    assert conv.total_tokens() - before == tokens.MESSAGE_OVERHEAD + 952 + tokens.OPAQUE_BLOCK_OVERHEAD


def test_blocks_of_other_formats_keep_the_old_count():
    """Only OpenAI's format was measured. A Gemini or Anthropic block with `data` is neither
    given the response's reasoning figure nor the length fit."""
    other = {"type": "reasoning.encrypted", "data": blob(8000, "g"), "format": "google-gemini-v1", "index": 0}
    bare = {"type": "reasoning.encrypted", "data": blob(8000, "x"), "index": 0}
    tokens.note_reasoning([other, bare], 5000)
    assert not tokens._OPAQUE_KNOWN
    for b in (other, bare):
        msg = {"role": "assistant", "content": "x", "reasoning_details": [b]}
        assert tokens.count_message(msg) == tokens.MESSAGE_OVERHEAD + tokens.count("x") + 2000
    # next to an OpenAI block, the figure goes to the OpenAI block alone
    mine = block(6000, "o")
    tokens.note_reasoning([other, mine], 300)
    assert tokens.count_opaque(mine["data"]) == 300 + tokens.OPAQUE_BLOCK_OVERHEAD
    assert len(tokens._OPAQUE_KNOWN) == 1


def test_the_registry_drops_its_oldest_entries_not_everything(monkeypatch):
    monkeypatch.setattr(tokens, "_OPAQUE_KNOWN_MAX", 3)
    blocks = [block(5000 + i, "abcdefgh"[i]) for i in range(5)]
    for i, b in enumerate(blocks):
        tokens.note_reasoning([b], 100 + i)
    assert len(tokens._OPAQUE_KNOWN) == 3
    assert tokens.count_opaque(blocks[4]["data"]) == 104 + tokens.OPAQUE_BLOCK_OVERHEAD
    assert tokens.count_opaque(blocks[0]["data"]) == tokens.OPAQUE_BLOCK_OVERHEAD + round(500 / tokens.OPAQUE_CHARS_PER_TOKEN)


def test_a_record_from_before_the_change_gets_its_original_size_recounted():
    b = block(10177)
    d = Segment(seq=1, role="assistant", kind=K_TOOL_CALL, tool_calls=[], reasoning_details=[b]).to_dict()
    d.pop("reasoning_tokens")
    d["original_tokens"] = tokens.MESSAGE_OVERHEAD + 10177 // 4      # what the old count stored
    old = Segment.from_dict(d)
    assert old.original_tokens == old.tokens() < 700
    assert old.saved_tokens() == 0
    # a compacted record keeps what it stored
    d["state"] = "summarized"
    assert Segment.from_dict(d).original_tokens == tokens.MESSAGE_OVERHEAD + 10177 // 4


def _request(est, act, marked):
    diag = {"prompt_tokens_estimate": est, **({"estimator": tokens.ESTIMATOR} if marked else {})}
    return {"source": "agent", "cache_diagnostic": diag, "usage": {"prompt_tokens": act}}


def test_calibration_ignores_ratios_of_the_old_estimate_where_they_differ():
    session = make_session()
    session.usage["recent_requests"] = [_request(100_000, 67_000, False) for _ in range(5)]
    # no opaque OpenAI blocks in the chat: the old ratios are as good as new ones (floor 0.8)
    assert session.token_calibration() == 0.8
    session.conv.new("assistant", K_TOOL_CALL, "", tool_calls=[], reasoning_details=[block(8000)], reasoning_tokens=250)
    assert session.token_calibration() == 1.0                      # all five skipped
    session.usage["recent_requests"].append(_request(100_000, 101_000, True))
    assert session.token_calibration() == pytest.approx(1.01)


def test_the_agent_loop_stores_the_reported_figure_with_the_segment():
    from ctxagent.tools import ToolResult
    session = make_session()
    b = block(9000, "z")
    calls = []

    async def stream(**kw):
        calls.append(kw["messages"])
        if len(calls) == 1:
            yield {"type": "reasoning_details", "reasoning_details": [b]}
            yield {"type": "tool_calls", "tool_calls": [{"id": "x", "type": "function",
                                                          "function": {"name": "read_file", "arguments": "{}"}}]}
            yield {"type": "usage", "usage": {"prompt_tokens": 5000, "completion_tokens": 400,
                                              "completion_tokens_details": {"reasoning_tokens": 333}}}
        else:
            yield {"type": "text", "text": "finished"}
            yield {"type": "usage", "usage": {"prompt_tokens": 5600, "completion_tokens": 5,
                                              "completion_tokens_details": {"reasoning_tokens": 0}}}
        yield {"type": "done", "finish_reason": "stop"}

    async def execute(*a):
        return ToolResult("tool output")

    async def price(*args, **kwargs):
        return {"rates": {}}

    async def run():
        return [e async for e in session.run_turn("test")]

    session._exec_tool = execute
    with patch("ctxagent.agent.llm.stream_chat", stream), patch.object(accounting, "pricing", price), \
            patch.object(accounting, "append_ledger"):
        asyncio.run(run())
    call = next(s for s in session.conv.segments if s.kind == K_TOOL_CALL)
    assert call.reasoning_tokens == 333
    assert call.tokens() <= tokens.MESSAGE_OVERHEAD + 333 + tokens.OPAQUE_BLOCK_OVERHEAD + 40   # plus the call itself
    answer = session.conv.segments[-1]
    assert answer.body == "finished" and answer.reasoning_tokens == 0
    assert all((r.get("cache_diagnostic") or {}).get("estimator") == tokens.ESTIMATOR
               for r in session.usage["recent_requests"] if r["source"] == "agent")
