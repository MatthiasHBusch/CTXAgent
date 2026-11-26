"""What does a model do with the review hint? Replays recorded chats at their hint moments (paid).

    python -m tests.hint_replay_live --db PATH --dry            # snapshots, sizes, cost estimate
    python -m tests.hint_replay_live --db PATH --samples 2 --out report.json
    python -m tests.hint_replay_live --db PATH --model anthropic/claude-opus-5.5 --variant current --variant action

A snapshot is a recorded chat cut right after a tool result that carried the review hint
('[harness: context review due ...]'): exactly what the model saw when it had to react. The
request is rebuilt as the app builds it today (current system prompt, the chat's tools and
reasoning effort) and sent with the hint line replaced by each variant in `VARIANTS`. Only the
model's next response is read; no tool runs.

Per variant and model the report counts the responses that call curate_context or
compact_context, the ones that mention the review in their text, and the ones that go on with
the work. A curate call is applied to a copy of the chat to see whether its references are
valid and how many tokens it frees.

The chat database is read-only and stays on this computer; the chat content goes to the
provider of the model under test, as it did when the chat ran. Not part of run_all.
"""
import argparse
import asyncio
import copy
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctxagent import config, llm, tokens
from ctxagent.agent import AgentSession
from ctxagent.compaction import curate
from ctxagent.config import SessionConfig
from ctxagent.segments import Conversation

MARK = "[harness: context review due"

#: name -> text of the hint line. `{tail}` is what the recorded hint said after "context review
#: due" (the cache breakpoints, where the provider has them), without the closing bracket.
VARIANTS = {
    "none": "",
    "plain": "[harness: context review due]",
    "current": "[harness: context review due{tail}]",
    "check": "[harness: context review due: check whether a context compaction or curation makes sense now{tail}]",
    "action": ("[harness: context review due. Before the next step, decide: curate_context replaces "
               "output you have already acted on by a short note, compact_context replaces finished "
               "work by a summary; if all of it is still needed, go on{tail}]"),
    "directive": ("[harness: context review due. Make your next call curate_context or compact_context, "
                  "unless everything in the context is still needed for the work ahead{tail}]"),
    # The same texts as a message of their own (role system) behind the tool results,
    # instead of a line at the end of the newest tool result.
    "check_sys": ("system", "[harness: context review due: check whether a context compaction or curation "
                            "makes sense now{tail}]"),
    "action_sys": ("system", "[harness: context review due. Before the next step, decide: curate_context "
                             "replaces output you have already acted on by a short note, compact_context "
                             "replaces finished work by a summary; if all of it is still needed, go on{tail}]"),
}


def snapshots(db: Path, only_models=None) -> list[dict]:
    """Every hint moment in the database: chat config, the conversation up to and including the
    tool result with the hint, that result's text without the hint line, and the hint's tail."""
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    out = []
    for row in con.execute("SELECT id, config, conversation FROM chats ORDER BY updated_at"):
        try:
            cfg, conv = json.loads(row["config"] or "{}"), json.loads(row["conversation"] or "{}")
        except ValueError:
            continue
        if only_models and cfg.get("model") not in only_models:
            continue
        segs = conv.get("segments") or []
        for i, seg in enumerate(segs):
            body = seg.get("body") or ""
            if seg.get("kind") != "tool_result" or MARK not in body:
                continue
            at = body.rfind(MARK)
            line = body[at:].splitlines()[0]
            tail = line[len(MARK):].rstrip()
            tail = tail[:-1] if tail.endswith("]") else tail
            cut = dict(conv, segments=copy.deepcopy(segs[:i + 1]))
            cut["segments"][-1]["body"] = body[:at].rstrip()
            followed = None
            for later in segs[i + 1:i + 8]:
                if later.get("kind") == "user":
                    break
                names = [(tc.get("function") or {}).get("name") for tc in later.get("tool_calls") or []]
                if "curate_context" in names or "compact_context" in names:
                    followed = "curate" if "curate_context" in names else "compact"
                    break
            out.append({"chat": row["id"], "index": i, "config": cfg, "conversation": cut,
                        "tail": tail, "recorded_model": cfg.get("model"), "recorded": followed})
    con.close()
    return out


def request(snap: dict, variant: str, model: str | None):
    """(session, messages, schema) for one snapshot with one hint variant."""
    cfg = SessionConfig.from_dict(snap["config"])
    if model:
        cfg.model = model
    conv = Conversation.from_dict(copy.deepcopy(snap["conversation"]))
    spec = VARIANTS[variant]
    role, hint = spec if isinstance(spec, tuple) else ("", spec)
    hint = hint.format(tail=snap["tail"])
    if hint and not role:
        last = conv.segments[-1]
        last.body = (last.body or "") + "\n\n" + hint
        last.invalidate()
    session = AgentSession(f"hint-replay-{snap['chat']}", cfg, conv, repair_pairs=True)
    messages = conv.to_messages()
    if hint and role:
        messages.append({"role": role, "content": hint})
    if model and model != snap["recorded_model"]:
        for m in messages:            # another model cannot take this one's reasoning blocks
            m.pop("reasoning_details", None)
            m.pop("reasoning", None)
    return session, messages, session.tool_schema()


def classify(text: str, calls: list[dict]) -> str:
    names = [(c.get("function") or {}).get("name") for c in calls]
    if "curate_context" in names:
        return "curate"
    if "compact_context" in names:
        return "compact"
    return "works on" if names else "answers"


def curate_effect(session: AgentSession, calls: list[dict]) -> dict | None:
    """Apply the response's curate call to the snapshot's copy: valid references, tokens freed."""
    for c in calls:
        fn = c.get("function") or {}
        if fn.get("name") != "curate_context":
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}", strict=False)
        except ValueError:
            return {"valid": False, "problem": "arguments are not JSON"}
        pairs = args.get("pairs")
        if pairs is None:
            pairs = {k: v for k, v in args.items() if str(k).strip().lstrip("#").isdigit()} or None
        before = session.conv.total_tokens()
        rep = curate.curate(session.conv, session.chat_id, pairs, tool_overhead=0)
        return {"valid": bool(rep["replaced"]), "replaced": len(rep["replaced"]),
                "problems": rep["problems"][:3], "freed": before - session.conv.total_tokens(),
                "share": round((before - session.conv.total_tokens()) / max(1, before), 3)}
    return None


async def run_one(snap: dict, variant: str, model: str | None, max_tokens: int) -> dict:
    session, messages, schema = request(snap, variant, model)
    cfg = session.cfg
    text, calls, usage, error, finish = [], [], {}, None, None
    started = time.monotonic()
    # A breakpoint before the last message: the variants differ only there, so they share
    # the cached prefix where the provider caches at explicit breakpoints.
    last_result = len(messages) - (2 if isinstance(VARIANTS[variant], tuple) else 1)
    anchors = [last_result - 1] if last_result > 1 else []
    async for ev in llm.stream_chat(
            model=cfg.model, messages=messages, tools=schema or None, max_tokens=max_tokens,
            temperature=cfg.temperature, cache_anchors=anchors, provider_policy=cfg.provider_policy,
            reasoning_effort=cfg.reasoning_effort, session_id="ctxagent-hint-replay",
            pricing_mode="standard"):
        kind = ev.get("type")
        if kind == "text":
            text.append(ev["text"])
        elif kind == "tool_calls":
            calls = ev["tool_calls"]
        elif kind == "usage":
            usage = ev["usage"]
        elif kind == "error":
            error = ev.get("error")
        elif kind == "done":
            finish = ev.get("finish_reason")
    body = "".join(text)
    details = usage.get("prompt_tokens_details") or {}
    return {"chat": snap["chat"], "index": snap["index"], "variant": variant, "model": cfg.model,
            "outcome": "error" if error else classify(body, calls),
            "mentions": bool(re.search(r"context review|curat|compact", body, re.I)),
            "tools": [(c.get("function") or {}).get("name") for c in calls],
            "curate": curate_effect(session, calls), "finish": finish, "error": error,
            "text": body[:600], "seconds": round(time.monotonic() - started, 1),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cached_tokens": int(details.get("cached_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "cost": float(usage.get("cost") or 0.0)}


def summarise(results: list[dict]) -> None:
    table = defaultdict(Counter)
    for r in results:
        key = (r["model"], r["variant"])
        table[key][r["outcome"]] += 1
        table[key]["n"] += 1
        if r["mentions"]:
            table[key]["mentions"] += 1
        if r["curate"]:
            table[key]["curate valid"] += int(bool(r["curate"]["valid"]))
            table[key]["freed"] += r["curate"].get("freed", 0)
    print(f"\n{'model':30s} {'variant':8s}   n  curate compact works-on answers error  mentions  valid  mean freed")
    for (model, variant), c in sorted(table.items()):
        freed = c["freed"] // max(1, c["curate valid"])
        print(f"{model:30s} {variant:8s} {c['n']:3d}  {c['curate']:6d} {c['compact']:7d} {c['works on']:8d} "
              f"{c['answers']:7d} {c['error']:5d}  {c['mentions']:8d}  {c['curate valid']:5d}  {freed:10d}")
    print(f"\ntotal ${sum(r['cost'] for r in results):.2f}, {sum(r['prompt_tokens'] for r in results):,} prompt tokens "
          f"({sum(r['cached_tokens'] for r in results):,} cached), "
          f"{sum(r['completion_tokens'] for r in results):,} completion tokens")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--dry", action="store_true", help="list the snapshots, send nothing")
    ap.add_argument("--recorded-model", action="append", help="only chats recorded with this model")
    ap.add_argument("--model", action="append", help="model to test (default: the chat's own)")
    ap.add_argument("--variant", action="append", choices=sorted(VARIANTS))
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-snapshots", type=int, default=0)
    ap.add_argument("--snapshot", action="append", help="CHAT:INDEX as the listing prints them")
    ap.add_argument("--max-prompt-tokens", type=int, default=0, help="skip larger snapshots (local tokens)")
    ap.add_argument("--max-tokens", type=int, default=6000, help="output cap of each response")
    ap.add_argument("--budget", type=float, default=5.0, help="stop when this many dollars are spent")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    config.load_env()

    snaps = snapshots(Path(args.db), args.recorded_model)
    sized = []
    for snap in snaps:
        session, messages, schema = request(snap, "current", None)
        snap["local_tokens"] = tokens.count_messages(messages) + tokens.count_tools(schema)
        if args.max_prompt_tokens and snap["local_tokens"] > args.max_prompt_tokens:
            continue
        sized.append(snap)
        print(f"{snap['chat']} seg {snap['index']:4d}  {snap['recorded_model']:28s} effort={session.cfg.reasoning_effort:6s} "
              f"{snap['local_tokens']:8,d} local tokens, {len(schema)} tools, recorded: "
              f"{snap['recorded'] or 'no curate/compact'}; hint tail: {snap['tail'][:70]!r}")
    if args.snapshot:
        sized = [s for s in sized if f"{s['chat']}:{s['index']}" in args.snapshot]
    if args.max_snapshots:
        sized = sized[:args.max_snapshots]
    if args.dry:
        return 0

    variants = args.variant or list(VARIANTS)
    results, spent = [], 0.0
    for model in args.model or [None]:
        problem = config.key_problem(model or sized[0]["recorded_model"]) if sized else None
        if problem:
            print(problem)
            return 2
        for snap in sized:
            # The first request of a snapshot writes the provider's cache; the rest read it.
            first = await run_one(snap, variants[0], model, args.max_tokens)
            batch = [first]
            todo = [(v, s) for s in range(args.samples) for v in variants][1:]
            if todo and not first["error"]:
                # One request alone first: if it does not read the cache, the rest would each
                # pay for the whole prompt.
                batch.append(await run_one(snap, todo[0][0], model, args.max_tokens))
                todo = todo[1:]
                if batch[-1]["cached_tokens"] < 0.5 * batch[-1]["prompt_tokens"]:
                    print(f"{snap['chat']} seg {snap['index']}: the second request read "
                          f"{batch[-1]['cached_tokens']:,} of {batch[-1]['prompt_tokens']:,} tokens from cache; snapshot stopped")
                    todo = []
            for start in range(0, len(todo), 4):
                batch += await asyncio.gather(*(run_one(snap, v, model, args.max_tokens) for v, _ in todo[start:start + 4]))
                if spent + sum(r["cost"] for r in batch) > args.budget:
                    break
            results += batch
            spent += sum(r["cost"] for r in batch)
            line = Counter((r["variant"], r["outcome"]) for r in batch)
            print(f"{snap['chat']} seg {snap['index']} on {batch[0]['model']}: ${sum(r['cost'] for r in batch):.3f}  "
                  + ", ".join(f"{v}:{o}x{n}" for (v, o), n in sorted(line.items())))
            if args.out:
                Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")
            if spent > args.budget:
                print(f"budget of ${args.budget} reached")
                break
        if spent > args.budget:
            break
    summarise(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
