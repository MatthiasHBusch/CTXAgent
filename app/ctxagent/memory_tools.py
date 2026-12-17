"""The agent's tools for the memory files (memory.py), projects and the chat's folder.

`file` names a memory file: "project" (the project of this chat), "global", or a project
by name. The agent reads and searches every file; it changes the global file and the file
of its own chat's project.
"""
from __future__ import annotations

import json
from dataclasses import replace

MEMORY_TOOLS = ["memory_read", "memory_search", "memory_write", "memory_delete",
                "memory_projects", "project_assign", "workspace_folder"]
READ_ONLY = ("memory_read", "memory_search", "memory_projects")


def introduce() -> None:
    """Once: the saved new-chat settings get the memory tools. They hold a list of tools
    from the day they were saved, and a new chat would otherwise start without these."""
    from . import defaults, store
    done = store.get_setting("tools_introduced") or []
    new = [n for n in MEMORY_TOOLS if n not in done]
    if not new:
        return
    template = store.get_setting(defaults.KEY)
    if isinstance(template, dict) and isinstance(template.get("enabled_tools"), list):
        template["enabled_tools"] += [n for n in new if n not in template["enabled_tools"]]
        store.set_setting(defaults.KEY, template)
    store.set_setting("tools_introduced", done + new)


def register(registry, ToolSpec, ToolResult, ToolError, params):
    from . import memory
    from . import memory_search as searching

    def session_of(ctx):
        if not ctx or not ctx.get("session"):
            raise ToolError("This tool requires a chat session")
        return ctx["session"]

    def own_project(s) -> str | None:
        pid = s.cfg.project
        return pid if pid and memory.project_name(pid) is not None else None

    def names() -> str:
        found = [p["name"] for p in memory.projects()]
        return ", ".join(found) if found else "none yet"

    def scope_of(s, file, write=False) -> str:
        key = str(file or "project").strip()
        if key.casefold() == memory.GLOBAL:
            return memory.GLOBAL
        if key.casefold() in ("project", "this"):
            pid = own_project(s)
            if not pid:
                raise ToolError("This chat is in no project, so it has no project memory. "
                                f"file='global' is the global memory. Projects: {names()}.")
            return pid
        pid = memory.find_project(key)
        if not pid:
            raise ToolError(f"No project named {key!r}. Projects: {names()}.")
        if write and pid != own_project(s):
            raise ToolError(f"This chat can read and search the memory of {memory.label(pid)}, not "
                            "change it: a chat changes the global memory and the memory of its own project.")
        return pid

    async def memory_read(sb, file="project", section="", depth=2, full=False, ctx=None):
        s = session_of(ctx)
        try:
            return ToolResult(text=memory.read(scope_of(s, file), section or "", depth, bool(full)))
        except memory.MemoryProblem as exc:
            return ToolResult(text=f"memory_read: {exc}", error=True)

    async def memory_search(sb, query="", file="all", limit=6, ctx=None):
        s = session_of(ctx)
        key = str(file or "all").strip()
        scopes = ([memory.GLOBAL] + memory.project_ids() if key.casefold() == "all"
                  else [scope_of(s, key)])

        async def account(usage, model):
            await s._account_usage(usage, model=model, source="memory")

        try:
            result = await searching.search(query, scopes, limit, policy=s.cfg.provider_policy,
                                                account=account)
        except ValueError as exc:
            return ToolResult(text=f"memory_search: {exc}", error=True)
        return ToolResult(text=searching.render(result, " ".join(str(query).split())))

    async def memory_write(sb, section="", description=None, details=None, file="project",
                           append=False, new_title=None, ctx=None):
        s = session_of(ctx)
        try:
            rep = memory.write(scope_of(s, file, write=True), section or "", description=description,
                               details=details, append=bool(append), new_title=new_title or None)
        except memory.MemoryProblem as exc:
            return ToolResult(text=f"memory_write: {exc}. Nothing changed.", error=True)
        return ToolResult(text="memory_write " + json.dumps(rep, ensure_ascii=False))

    async def memory_delete(sb, section="", file="project", ctx=None):
        s = session_of(ctx)
        try:
            rep = memory.delete(scope_of(s, file, write=True), section or "")
        except memory.MemoryProblem as exc:
            return ToolResult(text=f"memory_delete: {exc}. Nothing changed.", error=True)
        return ToolResult(text="memory_delete " + json.dumps(rep, ensure_ascii=False)
                          + "\nThe version before this change is kept in the memory folder's history.")

    async def memory_projects(sb, ctx=None):
        s = session_of(ctx)
        mine = own_project(s)
        rows = []
        for p in memory.projects():
            first = memory._first_sentence(p["description"]) or "(no description yet)"
            rows.append(f"- {p['name']}{' (this chat)' if p['id'] == mine else ''}: {first} "
                        f"[{p['sections']} sections, {p['tokens']} tok; "
                        f"{len(p['folders'])} folder{'s' if len(p['folders']) != 1 else ''}]")
        g = memory.info(memory.GLOBAL)
        head = (f"This chat is in {memory.label(mine)}." if mine else "This chat is in no project.")
        return ToolResult(text="\n".join(
            [head, f"Global memory: {g['sections']} sections, {g['tokens']} tok.",
             f"Projects ({len(rows)}):"] + (rows or ["(none)"])))

    async def project_assign(sb, name="", description="", ctx=None):
        s = session_of(ctx)
        name = " ".join(str(name or "").split())
        if not name or name.casefold() == "none":
            had = own_project(s)
            if not had:
                return ToolResult(text="This chat is in no project.")
            s.change_own_config(lambda c: replace(c, project=""))
            return ToolResult(text=f"This chat left {memory.label(had)} and keeps its folders: "
                              + (", ".join(s.cfg.workdirs) or "none") + ".")
        pid = memory.find_project(name)
        created = False
        try:
            if pid is None:
                if not str(description or "").strip():
                    return ToolResult(text=f"project_assign: there is no project {name!r} (projects: "
                                      f"{names()}). A new project needs a description: one paragraph "
                                      "that says what the project is.", error=True)
                # A new project starts with the folders this chat works in.
                pid = memory.create_project(name, description, s.cfg.workdirs, by="agent")["id"]
                created = True
        except memory.MemoryProblem as exc:
            return ToolResult(text=f"project_assign: {exc}", error=True)
        s.change_own_config(lambda c: replace(c, project=pid))
        p = memory.project(pid)
        state = (f"its memory has {p['sections']} sections ({p['tokens']} tok)" if p["sections"] or p["description"]
                 else "its memory is empty")
        return ToolResult(text=(f"Created {memory.label(pid)} and put this chat into it. "
                                if created else f"This chat is now in {memory.label(pid)}; {state}. ")
                          + "Its folders are this chat's working directories: "
                          + (", ".join(p["folders"]) or "none") + ".")

    async def workspace_folder(sb, ctx=None):
        s = session_of(ctx)
        pid = own_project(s)
        if s.cfg.workdirs:
            where = f"{memory.label(pid)}, whose folders are" if pid else "a chat whose folders are"
            return ToolResult(text=f"Nothing created: this is {where} {', '.join(s.cfg.workdirs)}.")
        try:
            if pid:
                path = memory.blank_folder(memory.project_name(pid))
                memory.update_project(pid, folders=[path])
            else:
                path = memory.blank_folder("chat-" + s.chat_id[:6])
        except (OSError, memory.MemoryProblem) as exc:
            return ToolResult(text=f"workspace_folder: {exc}", error=True)
        s.change_own_config(lambda c: replace(c, workdirs=[path]))
        return ToolResult(text=f"Created the empty folder {path}. It is now "
                          + (f"the folder of {memory.label(pid)}." if pid else "this chat's working directory."))

    file_param = {"type": "string",
                  "description": "'project' (this chat's project, the default), 'global', or a project's name."}
    section_param = {"type": "string",
                     "description": "Section titles from the top, joined by ' > ', e.g. 'Benchmark > Harnesses'. "
                                    "Empty: the file itself."}
    registry["memory_read"] = ToolSpec(
        "memory_read",
        "Read a memory file at a chosen level of detail. Without a section: the file's description "
        "and the outline of its sections, each with its description and size. With a section: its "
        "description, its details and the outline below it. `depth` is how many levels the outline "
        "shows; full=true returns everything below the section as it is written.",
        params({"file": file_param, "section": section_param,
                "depth": {"type": "integer", "minimum": 1, "maximum": 6},
                "full": {"type": "boolean"}}, []),
        memory_read, "memory", needs_ctx=True)
    registry["memory_search"] = ToolSpec(
        "memory_search",
        "Find the sections of the memory files that fit a query, by keywords and, with an OpenRouter "
        "key, by meaning. Returns each section's file, path, description and matching lines. "
        "file: 'all' (the default: the global file and every project), 'project', 'global' or a "
        "project's name.",
        params({"query": {"type": "string"},
                "file": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, ["query"]),
        memory_search, "memory", needs_ctx=True)
    registry["memory_write"] = ToolSpec(
        "memory_write",
        "Create or change one section of a memory file. A section is its description (one paragraph "
        "that says what it holds, shown in every outline) followed either by subsections or by the "
        "details. A new section needs its description and an existing parent; of an existing "
        "section, what you do not pass stays as it is. append=true adds the details to the ones "
        "there. An empty section path is the file itself: its description is the one-paragraph "
        "description of the project.",
        params({"section": section_param,
                "description": {"type": "string"},
                "details": {"type": "string",
                            "description": "The section's own text, Markdown without headings."},
                "file": file_param,
                "append": {"type": "boolean"},
                "new_title": {"type": "string", "description": "Renames an existing section."}},
               ["section"]),
        memory_write, "memory", needs_ctx=True)
    registry["memory_delete"] = ToolSpec(
        "memory_delete",
        "Remove a section of a memory file together with everything below it.",
        params({"section": section_param, "file": file_param}, ["section"]),
        memory_delete, "memory", needs_ctx=True)
    registry["memory_projects"] = ToolSpec(
        "memory_projects",
        "List the projects with their descriptions and the size of their memory, and say which one "
        "this chat is in.",
        params({}, []), memory_projects, "memory", needs_ctx=True)
    registry["project_assign"] = ToolSpec(
        "project_assign",
        "Put this chat into a project, for when the user asks for it. An existing project is named; "
        "a new one is created from a name and a one-paragraph description and starts with this "
        "chat's folders. The chat then works in the project's folders. name='none' takes the chat "
        "out of its project.",
        params({"name": {"type": "string"}, "description": {"type": "string"}}, ["name"]),
        project_assign, "memory", needs_ctx=True)
    registry["workspace_folder"] = ToolSpec(
        "workspace_folder",
        "Give this chat an empty working folder when it has none: the app creates one in its data "
        "folder and makes it the chat's working directory (for a project without folders, the "
        "project's). With folders already there it creates nothing and names them.",
        params({}, []), workspace_folder, "memory", needs_ctx=True)
