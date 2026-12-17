"""Session notes: the per-session memory.

The notes are the text of `SessionConfig.system_prompt`, one note per line. They are the
last part of the system prompt (agent.build_system_prompt), so every request carries them
and no compaction removes them. Two parties write them:

* the agent, with `compact_context(add_notes=[...], drop_notes=[...])`. A note it adds is
  a line starting with "- "; it drops a line by quoting it or its first words.
* the user, in the Memory tab, as free text. Saving is explicit there, because a change
  of the system prompt makes the provider write the whole history to its cache again.

A change to the notes costs what a compaction costs for the cache, which is why the
compaction command carries it: both then pay for one re-write.
"""
from __future__ import annotations

from . import tokens

LABEL = "Session notes"
MAX_NOTE_CHARS = 600
MAX_NOTES_TOKENS = 4000


def lines(text: str) -> list[str]:
    return [line for line in (text or "").replace("\r\n", "\n").split("\n") if line.strip()]


def _bare(line: str) -> str:
    """A line without its list mark, spacing and case, for comparing."""
    line = " ".join(line.split())
    for mark in ("- ", "* ", "• "):
        if line.startswith(mark):
            line = line[len(mark):]
            break
    return line.casefold()


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    return [str(v) for v in value if str(v).strip()]


def _find(have: list[str], wanted: str) -> list[int]:
    """The lines a quote names: the whole line, else its beginning, else any part of it."""
    want = _bare(wanted)
    for test in (lambda b: b == want, lambda b: b.startswith(want), lambda b: want in b):
        hits = [i for i, line in enumerate(have) if test(_bare(line))]
        if hits:
            return hits
    return []


def change(text: str, add=None, drop=None, strict: bool = True) -> tuple[str, dict]:
    """The notes after dropping and adding lines, and a report. With `strict`, a line to
    drop that is missing or not unique is a problem and nothing changes; without it, such
    a line is skipped (the same change applied to settings that wait for the next request)."""
    add, drop = _as_list(add), _as_list(drop)
    have = (text or "").replace("\r\n", "\n").split("\n")
    report = {"added": [], "dropped": [], "already_there": [], "problems": []}
    for wanted in drop:
        hits = _find(have, wanted)
        hits = [i for i in hits if have[i].strip()]
        if len(hits) == 1:
            report["dropped"].append(have.pop(hits[0]).strip())
        elif not hits:
            report["problems"].append(f"no note starts with or contains {wanted!r}")
        else:
            report["problems"].append(f"{wanted!r} fits {len(hits)} notes; quote more of the one meant")
    for note in add:
        note = " ".join(note.split())
        for mark in ("- ", "* ", "• "):
            if note.startswith(mark):
                note = note[len(mark):].strip()
        if len(note) > MAX_NOTE_CHARS:
            report["problems"].append(f"a note has {len(note)} characters (limit {MAX_NOTE_CHARS}): "
                                      f"{note[:60]!r}…")
            continue
        if not note:
            continue
        if any(_bare(line) == note.casefold() for line in have):
            report["already_there"].append(note)
            continue
        while have and not have[-1].strip():
            have.pop()
        have.append("- " + note)
        report["added"].append(note)
    new = "\n".join(have).strip("\n")
    size = tokens.count(new)
    if size > MAX_NOTES_TOKENS and report["added"]:
        report["problems"].append(f"the notes would have {size} tokens (limit {MAX_NOTES_TOKENS}); "
                                  "drop notes that no longer matter")
    if report["problems"] and strict:
        return text or "", {**report, "added": [], "dropped": [], "changed": False,
                            "notes": len(lines(text)), "tokens": tokens.count(text or "")}
    report.update(changed=new != (text or "").strip("\n"), notes=len(lines(new)), tokens=size)
    return new, report


def section(text: str) -> str:
    """The notes as the system prompt carries them ('' when there are none)."""
    text = (text or "").strip()
    return f"\n\n{LABEL}:\n{text}" if text else ""
