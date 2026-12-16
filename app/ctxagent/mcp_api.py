"""HTTP routes for MCP servers: what the Tools tab does with them (mcp_client has the rules).

    GET    /api/mcp                  servers and the full tool catalogue
    POST   /api/mcp                  the user adds a server (saved, not started)
    POST   /api/mcp/{name}/connect   the user's approval: start it, read its tools; also refresh
    DELETE /api/mcp/{name}           remove it and stop its program

Connecting is what starts a program the agent may have chosen, so it only ever happens
through this route, on the user's click.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import mcp_client

router = APIRouter()


class NewServer(BaseModel):
    name: str
    #: A command line as typed ("npx -y @some/server C:\\data"), or a URL.
    target: str = ""
    command: str = ""
    args: list[str] = []
    env: dict[str, str] = {}
    #: The folder a command starts in.
    cwd: str = ""
    url: str = ""
    headers: dict[str, str] = {}


def state() -> dict[str, Any]:
    from . import tools
    return {"servers": [mcp_client.public(s) for s in mcp_client.servers()],
            "tools": tools.catalogue(include_external=True)}


@router.get("/api/mcp")
async def list_servers() -> dict:
    return state()


@router.post("/api/mcp")
async def add_server(body: NewServer) -> dict:
    try:
        command, args, url = body.command, list(body.args), body.url
        target = body.target.strip()
        if target and not command and not url:
            if target.lower().startswith(("http://", "https://")):
                url = target
            else:
                command, args = mcp_client.split_command(target)
        mcp_client.add(body.name, command=command, args=args, env=body.env, cwd=body.cwd, url=url,
                       headers=body.headers, by="user")
    except mcp_client.McpError as exc:
        raise HTTPException(422, str(exc))
    return state()


@router.post("/api/mcp/{name}/connect")
async def connect_server(name: str) -> dict:
    try:
        server = await mcp_client.connect(name)
    except mcp_client.McpError as exc:
        raise HTTPException(404, str(exc))
    return {**state(), "error": server.get("error")}


@router.delete("/api/mcp/{name}")
async def remove_server(name: str) -> dict:
    try:
        await mcp_client.remove(name)
    except mcp_client.McpError as exc:
        raise HTTPException(404, str(exc))
    return state()
