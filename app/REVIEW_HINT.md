# The review hint: which models act on it

In a chat with self-steered context management the engine appends one line to the newest tool
result every 20 tool batches:

    [harness: context review due; cache breakpoints after item 42 = ... and after item 66 = ...]

What a review is, and how `curate_context` and `compact_context` work, the system prompt says.
This note records a test of whether models act on the hint, and whether another wording makes
them. Result in short: **the hint stays as it is, and self-steered context management currently
works best with Claude Opus 5.5 and Claude Fable 5.2.** Sonnet 5.5 and the GPT 6.x models
mostly ignore it; a wording strong enough to move them makes them compact in the middle of a
task.

Test script: `tests/hint_replay_live.py` (paid, not part of `run_all`). Run on 2026-11-26
through OpenRouter, $18.75 in total.

## Starting point

Four chats recorded with `openai/gpt-6.2-astra` in the installed app contained 8 hints. Astra
called neither `curate_context` nor `compact_context` after any of them. An older chat with
Claude Opus 5.5 had 8 hints (in an earlier format), 5 of them followed by a curate within three
responses.

## Method

A snapshot is a recorded chat cut right after the tool result that carried the hint: what the
model saw when it had to react. The script rebuilds the request as the app sends it today
(current system prompt, the chat's tools, reasoning effort `high`), replaces the hint line by
one of the variants below and reads the model's next response. No tool runs. A curate call in
the response is applied to a copy of the chat to see how many tokens it frees.

Four snapshots of 100k to 170k tokens, all from the Astra chats. Astra ran on all four; Opus,
Sonnet, Sol and Terra on two; Fable on one (its cache write is the most expensive). Other
models than Astra got the history without Astra's reasoning blocks. 172 responses.

| Variant | Text of the hint (each followed by the cache breakpoints) |
|---|---|
| current | `[harness: context review due ...]` |
| check | `[harness: context review due: check whether a context compaction or curation makes sense now ...]` |
| explain | `[harness: context review due. Before the next step, decide: curate_context replaces output you have already acted on by a short note, compact_context replaces finished work by a summary; if all of it is still needed, go on ...]` |
| imperative | `[harness: context review due. Make your next call curate_context or compact_context, unless everything in the context is still needed for the work ahead ...]` |
| explain, as a message | the explain text as a message of its own (role `system`) behind the tool results; GPT models only |

In the script the variants are called `current`, `check`, `action`, `directive` and
`action_sys`.

## Results

Responses that call `curate_context` or `compact_context`, of the responses sampled:

| Variant | Astra 6.2 | Sol 6.2 | Terra 6.1 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|---|---|
| current | 0 of 11 | 0 of 6 | 0 of 6 | 0 of 5 | 3 of 6 | 2 of 2 |
| check | 0 of 11 | 0 of 6 | 0 of 6 | 0 of 5 | 1 of 6 | 2 of 2 |
| explain | 1 of 11 | 0 of 6 | 1 of 6 | 1 of 4 | 3 of 6 | 1 of 1 |
| imperative | 9 of 9 | 6 of 6 | 1 of 6 | 3 of 4 | 3 of 6 | 0 of 1 |
| explain, as a message | 2 of 9 | 1 of 6 | 2 of 6 | | | |

Which call, and what a curate freed:

| Model | With the current hint | With the imperative |
|---|---|---|
| Astra 6.2 | goes on with the work | 9 compacts, no curate |
| Sol 6.2 | goes on with the work | 3 compacts; 3 curates that freed -229 to +607 tokens |
| Terra 6.1 | goes on with the work | 1 curate (1,464 tokens) |
| Sonnet 5.5 | goes on with the work, or writes the final answer | 2 compacts, 1 curate (1,871 tokens) |
| Opus 5.5 | 1 curate (23,304 tokens), 2 compacts | 3 compacts, no curate |
| Fable 5.2 | 2 curates (1,606 and 1,844 tokens) | response cut off at the output cap |

What this shows:

- A hint that leaves the decision to the model does nothing on the GPT models and on Sonnet 5.5,
  whatever its wording. The "check whether ..." wording brought no gain on any model.
- The imperative moves Astra and Sol in every sample, but mechanically: Astra replaces the whole
  history by a summary in the middle of the task, and Sol's curates free nothing.
- Opus 5.5 and Fable 5.2 act on the current hint. With the imperative Opus only compacts.
- A useful curate was possible at these moments: the best ones freed 21k to 23k of about 150k
  tokens (Opus and Fable once each, Terra once with the explain text as a message). Most freed
  under 2,000 tokens.
- In one of the two shared snapshots the task was finished: the Claude models often wrote the
  final answer instead of a context call. That counts as no action here and is a reasonable
  response.

## Limits

- Few samples per cell: tendencies, not rates. Fable has 6 responses, 3 of them cut off at the
  script's output cap of 6,000 tokens.
- Every snapshot comes from a chat recorded with Astra. The other models reacted to Astra's
  history, not to one of their own.
- Only the next response is read. A model that curates one step later counts as no action.
- An imperative for `curate_context` alone was not tested. A curate call without pairs changes
  nothing, which would give the model a cheap way to say that everything is still needed.

## Running it again

    python -m tests.hint_replay_live --db PATH_TO/ctxagent.db --dry
    python -m tests.hint_replay_live --db PATH_TO/ctxagent.db --snapshot CHAT:INDEX --variant current --variant check --samples 3 --budget 3

`--dry` lists the hint moments of a chat database with their sizes and sends nothing. The
database is opened read-only. The chat content goes to the provider of the model under test.
The first request of a snapshot writes the provider's cache and the rest read it; the script
stops a snapshot when the second request does not read the cache, and stops at `--budget`.
Cost of the run above per model: Astra $9.43 (4 snapshots), Opus $3.49, Fable $2.64 (1
snapshot), Sonnet $1.71, Sol $1.01, Terra $0.46.
