"""HTTP routes for the memory files and projects (memory.py has the rules).

    GET    /api/memory                    projects, the global file, search settings
    GET    /api/memory/files/{scope}      a file's text and outline ('global' or a project id)
    PUT    /api/memory/files/{scope}      the user saves a file's text
    GET    /api/memory/search             the search the agent's memory_search runs
    PATCH  /api/memory/search             vectors on/off, embedding model
    POST   /api/memory/projects           new project (optionally with a chat to put into it)
    PATCH  /api/memory/projects/{id}      name, folders
    DELETE /api/memory/projects/{id}      the file goes to memory/trash, its chats stay
    POST   /api/chats/{cid}/project       put a chat into a project, or take it out ("")
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import config, memory, memory_search, store

router = APIRouter()

GUIDE = (
    "A memory file has levels of detail. The file starts with its title and one paragraph that "
    "says what the project is. Every section (## Title, ### Title, ...) starts with a description, "
    "one paragraph that says what the section holds, and then either splits into subsections or "
    "holds the details. Outlines show the descriptions, so they decide what is found."
)


class FileText(BaseModel):
    text: str


class NewProject(BaseModel):
    name: str
    description: str = ""
    folders: list[str] | None = None
    #: A chat to put into the new project; without `folders` the project starts with its folders.
    chat: str | None = None


class ProjectPatch(BaseModel):
    name: str | None = None
    folders: list[str] | None = None


class ChatProject(BaseModel):
    project: str = ""


class SearchPatch(BaseModel):
    vectors: bool | None = None
    embedding_model: str | None = None


def _scope(scope: str) -> str:
    if scope != memory.GLOBAL and memory.project_name(scope) is None:
        raise HTTPException(404, "no such memory file")
    return scope


def sync_sessions(pid: str) -> None:
    """Open chats of a project take over its name and folders now; a chat in a running
    turn does at its next turn, and a closed one when it is opened."""
    from . import agent
    for s in list(agent._SESSIONS.values()):
        if s.cfg.project == pid and not s.turn_running:
            s._sync_system()
            s.persist()


def state() -> dict[str, Any]:
    counts: dict[str, int] = {}
    for chat in store.list_chats():
        if chat.get("project") and not chat.get("agent_parent"):
            counts[chat["project"]] = counts.get(chat["project"], 0) + 1
    projects = [{**p, "chats": counts.get(p["id"], 0)} for p in memory.projects()]
    g = memory.info(memory.GLOBAL)
    return {"projects": projects,
            "global": {k: g[k] for k in ("exists", "tokens", "updated", "sections", "description")},
            "search": {**memory_search.settings(), "key": bool(config.api_key())},
            "folder": str(memory.root()), "guide": GUIDE}


@router.get("/api/memory")
async def get_memory() -> dict:
    return state()


@router.get("/api/memory/files/{scope}")
async def get_file(scope: str) -> dict:
    scope = _scope(scope)
    return {**memory.info(scope), "text": memory.read_text(scope), "label": memory.label(scope)}


@router.put("/api/memory/files/{scope}")
async def put_file(scope: str, body: FileText) -> dict:
    scope = _scope(scope)
    try:
        memory.write_text(scope, body.text, by="user")
    except memory.MemoryProblem as exc:
        raise HTTPException(422, str(exc))
    return {**memory.info(scope), "text": memory.read_text(scope), "label": memory.label(scope)}


@router.get("/api/memory/search")
async def search(q: str, scope: str = "all", limit: int = 8) -> dict:
    scopes = [memory.GLOBAL] + memory.project_ids() if scope == "all" else [_scope(scope)]
    try:
        return await memory_search.search(q, scopes, limit)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.patch("/api/memory/search")
async def patch_search(body: SearchPatch) -> dict:
    try:
        memory_search.save_settings(body.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return state()


def _assign(cid: str, pid: str) -> dict:
    from . import agent, delegation
    if delegation.for_chat(cid):
        raise HTTPException(409, "a delegated agent chat follows its main chat")
    s = agent.get_session(cid)
    if not s:
        raise HTTPException(404, "no such chat")
    if pid and memory.project_name(pid) is None:
        raise HTTPException(404, "no such project")
    cfg = replace(s.pending_config or s.cfg, project=pid)
    pending = s.set_config(cfg)
    current = s.pending_config or s.cfg
    return {"config": current.to_dict(), "pending": pending, "stats": s.stats(), "system": s.system_text()}


@router.post("/api/memory/projects")
async def new_project(body: NewProject) -> dict:
    from . import agent
    folders = body.folders
    if folders is None and body.chat:
        s = agent.get_session(body.chat)
        folders = list((s.pending_config or s.cfg).workdirs) if s else []
    try:
        p = memory.create_project(body.name, body.description, folders, by="user")
    except memory.MemoryProblem as exc:
        raise HTTPException(422, str(exc))
    out = {"project": p, **state()}
    if body.chat:
        out["chat"] = _assign(body.chat, p["id"])
    return out


@router.patch("/api/memory/projects/{pid}")
async def patch_project(pid: str, body: ProjectPatch) -> dict:
    if memory.project_name(pid) is None:
        raise HTTPException(404, "no such project")
    try:
        p = memory.update_project(pid, name=body.name, folders=body.folders)
    except memory.MemoryProblem as exc:
        raise HTTPException(422, str(exc))
    sync_sessions(pid)
    return {"project": p, **state()}


@router.delete("/api/memory/projects/{pid}")
async def remove_project(pid: str) -> dict:
    if memory.project_name(pid) is None:
        raise HTTPException(404, "no such project")
    memory.delete_project(pid)
    sync_sessions(pid)
    store.clear_project(pid)
    return state()


@router.post("/api/chats/{cid}/project")
async def chat_project(cid: str, body: ChatProject) -> dict:
    return _assign(cid, body.project.strip())
