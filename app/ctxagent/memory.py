"""Memory outside the chats: one Markdown file per project and one global file.

Stored centrally in `<data>/memory`, never inside a working folder:

    global.md             one file about the user (preferences, contacts, ...)
    projects/<id>.md      one file per project. A project IS its memory file: it can have
                          many chats (SessionConfig.project) and any number of folders.
    projects.json         name and folders of each project
    history/<file>/...    the version before each change (the last HISTORY_KEEP)
    trash/                the files of deleted projects

Nothing of these files is in a chat's prompt. The agent reads them on request
(memory_tools.py) and keeps what a session needs as session notes, which are part of the
system prompt (session_notes.py).

A file has levels of detail. Every section starts with a description (its first
paragraph) and then either splits into subsections or holds the details:

    # Project name
    One paragraph: what the project is.
    ## Part
    What this part covers.
    ### Smaller part
    What it covers.
    The details.

Sections are addressed by their titles from the top, joined by " > " ("Part > Smaller
part"); "" is the file itself. Changes are made on the lines of one section, so the rest
of the file keeps the user's formatting.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config, tokens

GLOBAL = "global"
GLOBAL_TITLE = "Global memory"
HISTORY_KEEP = 30
MAX_FILE_CHARS = 600_000
MAX_DESCRIPTION_CHARS = 1500
MAX_TITLE_CHARS = 120
SEP = " > "

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")


class MemoryProblem(ValueError):
    """A request the memory cannot carry out; the text says why and what exists."""


# --------------------------------------------------------------------------- files

def root() -> Path:
    return Path(config.DATA_DIR) / "memory"


def _index_path() -> Path:
    return root() / "projects.json"


def valid_id(pid: str) -> bool:
    return bool(_ID.match(pid or "")) and pid != GLOBAL


def path_of(scope: str) -> Path:
    if scope == GLOBAL:
        return root() / "global.md"
    if not valid_id(scope):
        raise MemoryProblem(f"{scope!r} is not a memory file")
    return root() / "projects" / f"{scope}.md"


def read_text(scope: str) -> str:
    try:
        return path_of(scope).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def _snapshot(scope: str, by: str) -> None:
    """Keep the version that is about to be replaced."""
    src = path_of(scope)
    if not src.exists():
        return
    folder = root() / "history" / scope
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    shutil.copyfile(src, folder / f"{stamp}-{re.sub(r'[^a-z]', '', by.lower()) or 'app'}.md")
    old = sorted(folder.glob("*.md"))
    for p in old[:-HISTORY_KEEP]:
        try:
            p.unlink()
        except OSError:
            pass


def write_text(scope: str, text: str, by: str = "user") -> dict:
    """Replace a file's text (the user's editor, and every change the agent makes)."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > MAX_FILE_CHARS:
        raise MemoryProblem(f"the file would have {len(text)} characters (limit {MAX_FILE_CHARS})")
    if scope != GLOBAL and scope not in _load_index() and not path_of(scope).exists():
        raise MemoryProblem(f"no project {scope!r}")
    text = text.rstrip() + "\n" if text.strip() else ""
    dest = path_of(scope)
    if dest.exists() and dest.read_text(encoding="utf-8") == text:
        return info(scope)
    _snapshot(scope, by)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".md.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, dest)
    return info(scope)


def info(scope: str) -> dict:
    """What the UI lists about a file: size, age, description, outline."""
    p = path_of(scope)
    text = read_text(scope)
    lines, top = parse(text)
    return {
        "scope": scope,
        "exists": p.exists(),
        "tokens": tokens.count(text),
        "chars": len(text),
        "updated": p.stat().st_mtime if p.exists() else None,
        "title": top.title,
        "description": top.description(lines),
        "sections": sum(1 for _ in walk(top)) - 1,
        "outline": tree(lines, top),
    }


# ------------------------------------------------------------------------ projects

def _load_index() -> dict:
    try:
        data = json.loads(_index_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def _save_index(data: dict) -> None:
    root().mkdir(parents=True, exist_ok=True)
    tmp = _index_path().with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, _index_path())


def _clean_name(name: str) -> str:
    name = " ".join(str(name or "").split())
    if not name:
        raise MemoryProblem("a project needs a name")
    if len(name) > MAX_TITLE_CHARS:
        raise MemoryProblem(f"the project name is longer than {MAX_TITLE_CHARS} characters")
    if ">" in name or name.startswith("#"):
        raise MemoryProblem("a project name cannot contain '>' or start with '#'")
    return name


def _clean_folders(folders) -> list[str]:
    out = []
    for f in folders or []:
        f = str(f or "").strip()
        if f and f not in out:
            out.append(f)
    return out


def _slug(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40].strip("-") or "project"
    if base == GLOBAL:
        base = "project-global"
    pid, n = base, 2
    while pid in taken:
        pid, n = f"{base[:36]}-{n}", n + 1
    return pid


def project_ids() -> list[str]:
    ids = set(_load_index())
    folder = root() / "projects"
    if folder.is_dir():
        ids.update(p.stem for p in folder.glob("*.md") if valid_id(p.stem))
    return sorted(ids)


def project(pid: str) -> dict | None:
    if not valid_id(pid) or pid not in project_ids():
        return None
    entry = _load_index().get(pid) or {}
    meta = info(pid)
    return {
        "id": pid,
        "name": entry.get("name") or meta["title"] or pid,
        "folders": list(entry.get("folders") or []),
        "created": entry.get("created"),
        "updated": meta["updated"],
        "tokens": meta["tokens"],
        "sections": meta["sections"],
        "description": meta["description"],
    }


def project_name(pid: str) -> str | None:
    """Name of a project, None when it does not exist (cheap: the index, not the file)."""
    if not valid_id(pid):
        return None
    entry = _load_index().get(pid)
    if entry is not None:
        return entry.get("name") or pid
    return project(pid)["name"] if path_of(pid).exists() else None


def project_folders(pid: str) -> list[str] | None:
    """The folders the chats of a project work in, None when the project does not exist."""
    if project_name(pid) is None:
        return None
    return list((_load_index().get(pid) or {}).get("folders") or [])


def blank_folder(name: str) -> str:
    """A new empty folder in `<data>/workspaces`, for a chat or project that has none."""
    base = re.sub(r"[^A-Za-z0-9]+", "-", name or "").strip("-")[:40].strip("-") or "chat"
    parent = Path(config.DATA_DIR) / "workspaces"
    parent.mkdir(parents=True, exist_ok=True)
    stem = f"{time.strftime('%Y-%m-%d')}-{base}"
    path, n = parent / stem, 2
    while path.exists():
        path, n = parent / f"{stem}-{n}", n + 1
    path.mkdir()
    return str(path)


def projects() -> list[dict]:
    return [p for p in (project(pid) for pid in project_ids()) if p]


def find_project(ref: str) -> str | None:
    """A project by its id or its name (case and spacing do not matter)."""
    ref = str(ref or "").strip()
    if not ref:
        return None
    ids = project_ids()
    if ref in ids:
        return ref
    want = _norm(ref)
    hits = [p["id"] for p in projects() if _norm(p["name"]) == want]
    return hits[0] if len(hits) == 1 else None


def create_project(name: str, description: str = "", folders=None, by: str = "user") -> dict:
    name = _clean_name(name)
    if any(_norm(p["name"]) == _norm(name) for p in projects()):
        raise MemoryProblem(f"there is already a project named {name!r}")
    description = _clean_description(description) if (description or "").strip() else ""
    index = _load_index()
    pid = _slug(name, set(project_ids()))
    index[pid] = {"name": name, "folders": _clean_folders(folders), "created": time.time()}
    _save_index(index)
    write_text(pid, f"# {name}\n" + (f"\n{description}\n" if description else ""), by=by)
    return project(pid)


def update_project(pid: str, *, name: str | None = None, folders=None) -> dict:
    if project(pid) is None:
        raise MemoryProblem(f"no project {pid!r}")
    index = _load_index()
    entry = index.setdefault(pid, {"name": project(pid)["name"], "folders": [], "created": None})
    if name is not None:
        name = _clean_name(name)
        if any(p["id"] != pid and _norm(p["name"]) == _norm(name) for p in projects()):
            raise MemoryProblem(f"there is already a project named {name!r}")
        entry["name"] = name
        lines, top = parse(read_text(pid))
        if top.start >= 0:                       # the file's own title follows the name
            lines[top.start] = "#" * top.level + " " + name
            write_text(pid, "\n".join(lines), by="user")
    if folders is not None:
        entry["folders"] = _clean_folders(folders)
    _save_index(index)
    return project(pid)


def delete_project(pid: str) -> None:
    """The file moves to memory/trash; its chats stay and become chats without a project."""
    if project(pid) is None:
        raise MemoryProblem(f"no project {pid!r}")
    src = path_of(pid)
    if src.exists():
        trash = root() / "trash"
        trash.mkdir(parents=True, exist_ok=True)
        os.replace(src, trash / f"{pid}-{time.strftime('%Y%m%d-%H%M%S')}.md")
    index = _load_index()
    index.pop(pid, None)
    _save_index(index)


def label(scope: str) -> str:
    if scope == GLOBAL:
        return "global memory"
    p = project(scope)
    return f'project "{p["name"]}"' if p else f"project {scope!r}"


# ------------------------------------------------------------------------- sections

@dataclass
class Section:
    """One heading with its lines: [start] is the heading, [start+1, own_end) its own text,
    [start, end) the whole subtree. The top of a file without a title has start -1."""
    level: int
    title: str
    start: int
    own_end: int = 0
    end: int = 0
    parent: "Section | None" = None
    children: list["Section"] = field(default_factory=list)

    def own(self, lines: list[str]) -> list[str]:
        return lines[self.start + 1:self.own_end]

    def description(self, lines: list[str]) -> str:
        return _split_own(self.own(lines))[0]

    def details(self, lines: list[str]) -> str:
        return _split_own(self.own(lines))[1]

    def path(self) -> str:
        parts, node = [], self
        while node.parent is not None:
            parts.append(node.title)
            node = node.parent
        return SEP.join(reversed(parts))


def _split_own(own: list[str]) -> tuple[str, str]:
    """(description, details): the first paragraph, and what follows it."""
    i = 0
    while i < len(own) and not own[i].strip():
        i += 1
    j = i
    while j < len(own) and own[j].strip() and not _FENCE.match(own[j]):
        j += 1
    description = " ".join(line.strip() for line in own[i:j])
    return description, "\n".join(own[j:]).strip("\n")


def _headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """(line, level, title) of every heading outside code fences."""
    out, fence = [], None
    for i, line in enumerate(lines):
        m = _FENCE.match(line)
        if m:
            mark = m.group(1)[0]
            if fence is None:
                fence = mark
            elif fence == mark:
                fence = None
            continue
        if fence is None:
            h = _HEADING.match(line)
            if h:
                out.append((i, len(h.group(1)), h.group(2).strip()))
    return out


def parse(text: str) -> tuple[list[str], Section]:
    """The lines and the top section. A file that starts with its single `# Title` has
    that heading as its top; any other file gets a top without a heading."""
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    top = Section(level=0, title="", start=-1, end=len(lines))
    stack = [top]
    for i, level, title in _headings(lines):
        while len(stack) > 1 and stack[-1].level >= level:
            stack.pop()
        sec = Section(level=level, title=title, start=i, end=len(lines), parent=stack[-1])
        stack[-1].children.append(sec)
        stack.append(sec)

    def close(sec: Section, end: int) -> None:
        sec.end = end
        sec.own_end = sec.children[0].start if sec.children else end
        for k, child in enumerate(sec.children):
            close(child, sec.children[k + 1].start if k + 1 < len(sec.children) else end)

    close(top, len(lines))
    if len(top.children) == 1 and top.children[0].level == 1 and not any(l.strip() for l in top.own(lines)):
        top = top.children[0]
        top.parent = None
    return lines, top


def walk(sec: Section):
    yield sec
    for child in sec.children:
        yield from walk(child)


def _norm(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


def _parts(ref: str) -> list[str]:
    return [p for p in (" ".join(x.split()) for x in str(ref or "").split(">")) if p]


def locate(top: Section, ref: str) -> Section:
    """The section a reference names. A single title that is not at the top level is
    looked for in the whole file and accepted when it is unique."""
    parts = _parts(ref)
    node = top
    for i, part in enumerate(parts):
        hits = [c for c in node.children if _norm(c.title) == _norm(part)]
        if not hits and len(parts) == 1:
            hits = [s for s in walk(top) if s is not top and _norm(s.title) == _norm(part)]
            if len(hits) > 1:
                raise MemoryProblem(f"{part!r} names {len(hits)} sections: "
                                    + "; ".join(h.path() for h in hits))
        if not hits:
            here = SEP.join(parts[:i]) or "the top level"
            have = ", ".join(c.title for c in node.children) or "none"
            raise MemoryProblem(f"no section {part!r} in {here} (sections there: {have})")
        node = hits[0]
    return node


def _first_sentence(text: str, limit: int = 170) -> str:
    text = " ".join((text or "").split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    short = m.group(1) if m and len(m.group(1)) >= 20 else text
    return short if len(short) <= limit else short[:limit - 1].rstrip() + "…"


def _tok(lines: list[str], sec: Section) -> int:
    return tokens.count("\n".join(lines[max(sec.start, 0):sec.end]))


def tree(lines: list[str], sec: Section) -> list[dict]:
    """The sections below `sec`, for the UI."""
    return [{"title": c.title, "path": c.path(), "description": c.description(lines),
             "tokens": _tok(lines, c), "details": c.details(lines),
             "children": tree(lines, c)} for c in sec.children]


def outline(lines: list[str], sec: Section, depth: int = 2, _d: int = 0) -> list[str]:
    """The subsections of `sec` as text: title, first sentence of the description, size."""
    out = []
    for c in sec.children:
        size = (f"{len(c.children)} subsection{'s' if len(c.children) != 1 else ''}, "
                if c.children else "") + f"{_tok(lines, c)} tok"
        text = _first_sentence(c.description(lines)) or "(no description)"
        out.append(f"{'  ' * _d}- {c.title}: {text} [{size}]")
        if c.children and _d + 1 < depth:
            out.extend(outline(lines, c, depth, _d + 1))
    return out


def read(scope: str, section: str = "", depth: int = 2, full: bool = False) -> str:
    """A file, or one section of it, at a chosen level of detail: its description, its
    own details and the outline of what is below it. `full` returns everything below."""
    text = read_text(scope)
    name = label(scope)
    if not text.strip():
        return f"The {name} is empty." if scope == GLOBAL else f"The memory of {name} is empty."
    lines, top = parse(text)
    sec = locate(top, section)
    depth = max(1, min(6, int(depth or 2)))
    count = sum(1 for _ in walk(top)) - 1
    head = f"Memory file: {name} ({tokens.count(text)} tok, {count} section{'s' if count != 1 else ''})"
    if sec is not top:
        head += f"\nSection: {sec.path()}"
    if full:
        body = "\n".join(lines[max(sec.start, 0):sec.end]).strip("\n")
        return head + "\n\n" + body
    out = [head, ""]
    description, details = sec.description(lines), sec.details(lines)
    out.append(description or "(no description)")
    if details:
        out += ["", details]
    if sec.children:
        out += ["", "Subsections (title: description [size]):"] + outline(lines, sec, depth)
        out.append("The details of a section and the levels below it: memory_read with that section.")
    return "\n".join(out)


# -------------------------------------------------------------------------- changes

def _clean_description(text: str) -> str:
    text = " ".join(str(text or "").split())
    if not text:
        raise MemoryProblem("a section needs a description: one paragraph that says what it holds")
    if len(text) > MAX_DESCRIPTION_CHARS:
        raise MemoryProblem(f"the description has {len(text)} characters (limit {MAX_DESCRIPTION_CHARS}); "
                            "the rest belongs in the details or in subsections")
    if text.startswith("#"):
        raise MemoryProblem("a description cannot start with '#'")
    return text


def _clean_details(text: str) -> list[str]:
    lines = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n").split("\n")
    if lines == [""]:
        return []
    heads = _headings(lines)
    if heads:
        raise MemoryProblem(f"the details contain a heading ({lines[heads[0][0]].strip()!r}); "
                            "a subsection is written as its own section, with its description")
    fence = None
    for line in lines:
        m = _FENCE.match(line)
        if m:
            fence = m.group(1)[0] if fence is None else (None if fence == m.group(1)[0] else fence)
    if fence is not None:
        raise MemoryProblem("the details open a code fence and do not close it")
    return lines


def _clean_title(title: str) -> str:
    title = " ".join(str(title or "").split())
    if not title or len(title) > MAX_TITLE_CHARS:
        raise MemoryProblem(f"a section title has 1 to {MAX_TITLE_CHARS} characters")
    if ">" in title or title.startswith("#"):
        raise MemoryProblem("a section title cannot contain '>' or start with '#'")
    return title


def _own_block(description: str, details: list[str]) -> list[str]:
    block = [""] + ([description] if description else [])
    if details:
        block += ([""] if description else []) + details
    return block + [""]


def _tidy(lines: list[str]) -> str:
    """One blank line at most between blocks, outside code fences."""
    out, fence, blank = [], None, True
    for line in lines:
        m = _FENCE.match(line)
        if m:
            fence = m.group(1)[0] if fence is None else (None if fence == m.group(1)[0] else fence)
        if fence is None and not m and not line.strip():
            if blank:
                continue
            blank = True
            out.append("")
            continue
        blank = False
        out.append(line.rstrip() if fence is None else line)
    return "\n".join(out).strip("\n") + "\n"


def write(scope: str, section: str = "", *, description: str | None = None,
          details: str | None = None, append: bool = False, new_title: str | None = None,
          by: str = "agent") -> dict:
    """Create a section or change one. A new section needs its description and an
    existing parent. Of an existing one, what is not passed stays as it is; `append`
    adds `details` to what the section holds instead of replacing it."""
    text = read_text(scope)
    if not text.strip():
        if scope != GLOBAL and project(scope) is None:
            raise MemoryProblem(f"no project {scope!r}")
        title = GLOBAL_TITLE if scope == GLOBAL else project(scope)["name"]
        text = f"# {title}\n"
    lines, top = parse(text)
    parts = _parts(section)
    notes: list[str] = []
    try:
        sec = locate(top, section)
    except MemoryProblem:
        sec = None
        if len(parts) > 1:
            locate(top, SEP.join(parts[:-1]))        # a missing parent is the error to report
    if sec is None:
        parent = locate(top, SEP.join(parts[:-1]))
        title = _clean_title(new_title or parts[-1])
        if description is None or not str(description).strip():
            raise MemoryProblem(f"{parts[-1]!r} is a new section: it needs a description "
                                "(one paragraph that says what it holds)")
        level = max(parent.level, 1) + 1 if parent.start >= 0 else 1
        if level > 6:
            raise MemoryProblem("six levels is the deepest a file goes")
        block = ["", "#" * level + " " + title] + _own_block(_clean_description(description),
                                                             _clean_details(details or ""))
        lines[parent.end:parent.end] = block
        action, path = "created", (parent.path() + SEP if parent.path() else "") + title
        if parent is not top and parent.details(lines):
            notes.append(f"{parent.path()!r} now has details of its own and subsections")
    else:
        if description is None and details is None and not new_title:
            raise MemoryProblem("nothing to change: pass description, details or new_title")
        old_description, old_details = sec.description(lines), sec.details(lines)
        new_description = old_description if description is None else _clean_description(description)
        if details is None:
            new_details = old_details.split("\n") if old_details else []
        elif append:
            new_details = (old_details.split("\n") + [""] if old_details else []) + _clean_details(details)
        else:
            new_details = _clean_details(details)
        if not new_description and sec is not top:
            raise MemoryProblem("a section needs a description")
        block = _own_block(new_description, new_details)
        lines[sec.start + 1:sec.own_end] = block if sec.start >= 0 else block[1:]
        if new_title and sec is not top:
            title = _clean_title(new_title)
            if any(c is not sec and _norm(c.title) == _norm(title) for c in sec.parent.children):
                raise MemoryProblem(f"there is already a section {title!r} at that level")
            lines[sec.start] = "#" * sec.level + " " + title
        elif new_title:
            raise MemoryProblem("the file's own title is the project name; rename the project instead")
        action = "updated"
        path = sec.path() if not (new_title and sec is not top) else (
            (sec.parent.path() + SEP if sec.parent.path() else "") + _clean_title(new_title))
        if sec.children and new_details and sec is not top:
            notes.append(f"{path!r} has details of its own and subsections")
    meta = write_text(scope, _tidy(lines), by=by)
    return {"action": action, "section": path, "file": label(scope),
            "file_tokens": meta["tokens"], "notes": notes}


def delete(scope: str, section: str, by: str = "agent") -> dict:
    """Remove a section with everything below it."""
    lines, top = parse(read_text(scope))
    sec = locate(top, section)
    if sec is top:
        raise MemoryProblem("that is the whole file; name a section")
    removed = _tok(lines, sec)
    count = sum(1 for _ in walk(sec))
    path = sec.path()
    del lines[sec.start:sec.end]
    meta = write_text(scope, _tidy(lines), by=by)
    return {"action": "deleted", "section": path, "sections_removed": count,
            "tokens_removed": removed, "file": label(scope), "file_tokens": meta["tokens"]}


def chunks(scopes: list[str]) -> list[dict]:
    """Every section of the given files as one search unit: its path, description and
    own details (not the text of its subsections)."""
    out = []
    for scope in scopes:
        text = read_text(scope)
        if not text.strip():
            continue
        lines, top = parse(text)
        name = label(scope)
        for sec in walk(top):
            description, details = sec.description(lines), sec.details(lines)
            if sec is top and not description and not details:
                continue
            path = sec.path()
            out.append({"scope": scope, "file": name, "path": path, "title": sec.title or name,
                        "description": description, "details": details,
                        "tokens": tokens.count(description + "\n" + details),
                        "subsections": len(sec.children)})
    return out
