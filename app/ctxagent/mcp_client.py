"""MCP client: the tools of external MCP servers, for the agent.

A server is a command the app starts and talks to over stdin/stdout, or a URL (streamable
HTTP). Its definition lives in `<data>/mcp_servers.json`, for all chats.

Who may do what
- The agent can add a server (`mcp_add_server`) and list them (`mcp_list_servers`). Adding
  only saves the definition: nothing is started, no tool appears.
- The user connects a server in the Tools tab. That is the approval: only then the app
  starts the command (or calls the URL) and asks for the tool list.
- Every tool of a server is off in every chat until the user ticks it there. New chats do
  not get them either: `tools.catalogue()` leaves them out of "every tool on".
- A name is used once. The agent cannot add a server under a name that exists or existed:
  a chat that has `mcp__files__read` ticked must not get another server's tool that way.
- Tool names, descriptions and schemas change only when the user connects or refreshes a
  server, not when a connection is re-opened for a call.

A tool is registered as `mcp__<server>__<tool>` in group `mcp:<server>`.

Connections. One per server, opened on the first call and kept. Each lives in a task of
its own, because the MCP client's context managers must be entered and left in the same
task; calls reach it through a queue and run one after another.
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import json
import re
import shlex
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from . import config
from .version import APP_NAME, __version__

PREFIX = "mcp__"
GROUP_PREFIX = "mcp:"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,23}$")
CONNECT_TIMEOUT = 90          # seconds; a first `npx ...` downloads the package
CALL_TIMEOUT = 300
MAX_TOOL_NAME = 64            # what the model providers accept
MAX_DESCRIPTION = 2000


class McpError(Exception):
    pass


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------

def store_path() -> Path:
    return config.DATA_DIR / "mcp_servers.json"


def _load() -> dict:
    try:
        data = json.loads(store_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data.setdefault("servers", {})
    data.setdefault("retired", [])
    return data


def _save(data: dict) -> None:
    from .jobs import atomic_json
    store_path().parent.mkdir(parents=True, exist_ok=True)
    atomic_json(store_path(), data)


def servers() -> list[dict]:
    return [copy.deepcopy(s) for s in _load()["servers"].values()]


def get(name: str) -> dict | None:
    return copy.deepcopy(_load()["servers"].get(name))


def split_command(line: str) -> tuple[str, list[str]]:
    """A command line as typed -> (command, arguments). Quotes group; backslashes stay."""
    parts = [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in "\"'" else p
             for p in shlex.split(line or "", posix=False)]
    if not parts:
        raise McpError("The command is empty.")
    return parts[0], parts[1:]


def _strings(value, what: str) -> dict[str, str]:
    if value in (None, ""):
        return {}
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise McpError(f"{what} must be an object of name: value pairs.")
    return {k: str(v) for k, v in value.items()}


def add(name: str, *, command: str = "", args=None, env=None, cwd: str = "", url: str = "", headers=None,
        by: str = "user") -> dict:
    """Save a server definition. It is not started and has no tools until `connect`."""
    name = str(name or "").strip()
    if not NAME_RE.match(name):
        raise McpError("name must be 1 to 24 characters: lower-case letters, digits, '-' or '_', "
                       "starting with a letter or digit.")
    command, url = str(command or "").strip(), str(url or "").strip()
    if bool(command) == bool(url):
        raise McpError("Give either command (a program the app starts) or url (a server reached over HTTP).")
    if url and not re.match(r"^https?://", url):
        raise McpError("url must start with http:// or https://.")
    if args is None:
        args = []
    if isinstance(args, str) or not isinstance(args, (list, tuple)):
        raise McpError("args must be a list of strings.")
    cwd = str(cwd or "").strip().strip('"')
    if cwd and url:
        raise McpError("cwd (the working folder) belongs to a command, not to a url.")
    if cwd and not Path(cwd).is_dir():
        raise McpError(f"The working folder does not exist: {cwd}")
    data = _load()
    if name in data["servers"]:
        raise McpError(f"An MCP server named {name!r} exists. Choose another name; only the user can "
                       "remove or replace a server.")
    if by != "user" and name in data["retired"]:
        raise McpError(f"The name {name!r} was used by a server the user removed. Choose another name.")
    server = {"name": name, "transport": "http" if url else "stdio", "command": command,
              "args": [str(a) for a in args], "env": _strings(env, "env"), "cwd": cwd, "url": url,
              "headers": _strings(headers, "headers"), "added_by": by, "added_at": time.time(),
              "approved": False, "tools": [], "listed_at": None, "error": None}
    data["servers"][name] = server
    if name in data["retired"]:
        data["retired"].remove(name)
    _save(data)
    return copy.deepcopy(server)


def _update(name: str, **fields) -> dict:
    data = _load()
    if name not in data["servers"]:
        raise McpError(f"No MCP server named {name!r}.")
    data["servers"][name].update(fields)
    _save(data)
    return copy.deepcopy(data["servers"][name])


async def remove(name: str) -> None:
    data = _load()
    if name not in data["servers"]:
        raise McpError(f"No MCP server named {name!r}.")
    del data["servers"][name]
    if name not in data["retired"]:
        data["retired"].append(name)
    _save(data)
    await _close(name)
    sync_registry()


def tool_name(server: str, tool: str) -> str:
    """The registered name of a server's tool: `mcp__<server>__<tool>`, in the characters and
    the length the model providers accept."""
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", tool)
    name = f"{PREFIX}{server}__{clean}"
    if len(name) > MAX_TOOL_NAME or clean != tool:
        # Two tools must not share a name after cleaning or cutting: a few characters of a hash.
        digest = hashlib.sha1(tool.encode("utf-8")).hexdigest()[:6]
        name = f"{name[:MAX_TOOL_NAME - 7]}_{digest}"
    return name


def command_line(server: dict) -> str:
    if server["transport"] == "http":
        return server["url"]
    return " ".join([server["command"], *(f'"{a}"' if " " in a else a for a in server["args"])])


def public(server: dict) -> dict:
    """A server as the GUI and the agent see it: values of env and headers are not shown."""
    conn = _connections.get(server["name"])
    state = ("waiting for approval" if not server["approved"] else
             "error" if server.get("error") else
             "connected" if conn is not None and not conn.closed and conn.ready.done() else "ready")
    return {"name": server["name"], "transport": server["transport"], "target": command_line(server),
            "env": sorted(server.get("env") or {}), "cwd": server.get("cwd") or "",
            "headers": sorted(server.get("headers") or {}),
            "added_by": server.get("added_by"), "added_at": server.get("added_at"),
            "approved": bool(server["approved"]), "state": state, "error": server.get("error"),
            "listed_at": server.get("listed_at"), "group": GROUP_PREFIX + server["name"],
            "tools": [{"name": tool_name(server["name"], t["name"]), "tool": t["name"],
                       "description": t.get("description") or "", "read_only": bool(t.get("read_only"))}
                      for t in server.get("tools") or []]}


# ---------------------------------------------------------------------------
# connections
# ---------------------------------------------------------------------------

_connections: dict[str, "Connection"] = {}


def _describe(exc: BaseException) -> str:
    """One line for an error, also for the exception groups anyio raises."""
    inner = getattr(exc, "exceptions", None)
    if inner:
        return "; ".join(dict.fromkeys(_describe(e) for e in inner))
    if isinstance(exc, FileNotFoundError):
        return f"program not found: {exc.filename or exc}"
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "no answer in time"
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _signature(server: dict) -> str:
    return json.dumps([server.get(k) for k in ("transport", "command", "args", "env", "cwd", "url", "headers")],
                      sort_keys=True)


class Connection:
    """One live session with a server, owned by one task."""

    def __init__(self, server: dict):
        self.server = server
        self.signature = _signature(server)
        self.loop = asyncio.get_running_loop()
        self.jobs: asyncio.Queue = asyncio.Queue()
        self.ready: asyncio.Future = self.loop.create_future()
        self.closed = False
        #: stdio servers: where their stderr goes, and how long that file was before the start.
        self.log_path = config.DATA_DIR / "logs" / f"mcp-{server['name']}.log"
        self.log_start = 0
        self.task = self.loop.create_task(self._run(), name=f"mcp:{server['name']}")

    def _stderr_tail(self) -> str:
        """What the server wrote to stderr since this start: usually why it did not come up."""
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(self.log_start)
                text = fh.read().decode("utf-8", errors="replace").strip()
        except OSError:
            return ""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return " | ".join(lines[-3:])[-500:]

    async def _run(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.client.streamable_http import streamablehttp_client
        from mcp.shared.exceptions import McpError as ProtocolError
        from mcp.types import Implementation

        server = self.server
        try:
            async with contextlib.AsyncExitStack() as stack:
                if server["transport"] == "stdio":
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    # What the server writes to stderr. A file, because a windowed app has no stderr.
                    log = stack.enter_context(open(self.log_path, "a", encoding="utf-8", errors="replace"))
                    self.log_start = self.log_path.stat().st_size
                    params = StdioServerParameters(command=server["command"], args=list(server["args"]),
                                                   env=dict(server["env"]) or None,
                                                   cwd=server.get("cwd") or None)
                    read, write = await stack.enter_async_context(stdio_client(params, errlog=log))
                else:
                    read, write, _ = await stack.enter_async_context(
                        streamablehttp_client(server["url"], headers=dict(server["headers"]) or None))
                session = await stack.enter_async_context(ClientSession(
                    read, write, client_info=Implementation(name=APP_NAME, version=__version__)))
                await session.initialize()
                self.ready.set_result(True)
                while True:
                    job = await self.jobs.get()
                    if job is None:
                        return
                    fn, future = job
                    if future.done():
                        continue
                    try:
                        result = await fn(session)
                    except ProtocolError as exc:      # the server answered with an error: it lives
                        if not future.done():
                            future.set_exception(McpError(_describe(exc)))
                    except Exception as exc:          # transport gone: this connection is over
                        if not future.done():
                            future.set_exception(McpError(_describe(exc)))
                        return
                    else:
                        if not future.done():
                            future.set_result(result)
        except BaseException as exc:
            if not self.ready.done():
                said = self._stderr_tail() if server["transport"] == "stdio" else ""
                self.ready.set_exception(McpError(_describe(exc) + (f". The program wrote: {said}" if said else "")))
                self.ready.exception()                # retrieved: no "never retrieved" warning
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            self.closed = True
            if not self.ready.done():
                self.ready.set_exception(McpError("connection closed"))
                self.ready.exception()
            while not self.jobs.empty():
                job = self.jobs.get_nowait()
                if job and not job[1].done():
                    job[1].set_exception(McpError("connection closed"))

    async def run(self, fn, timeout: float):
        try:
            await asyncio.wait_for(asyncio.shield(self.ready), CONNECT_TIMEOUT)
        except (asyncio.TimeoutError, TimeoutError):
            await self.close()
            raise McpError(f"the server did not start within {CONNECT_TIMEOUT} s") from None
        if self.closed:
            raise McpError("connection closed")
        future = self.loop.create_future()
        self.jobs.put_nowait((fn, future))
        try:
            return await asyncio.wait_for(future, timeout)
        except (asyncio.TimeoutError, TimeoutError):
            await self.close()                        # the task is stuck in the call
            raise McpError(f"no answer within {int(timeout)} s; the connection was closed") from None

    async def close(self) -> None:
        if self.task.done():
            return
        self.jobs.put_nowait(None)
        try:
            await asyncio.wait_for(asyncio.shield(self.task), 5)
        except Exception:  # noqa: BLE001  (not in time, or the task ended with an error)
            self.task.cancel()
            with contextlib.suppress(BaseException):
                await self.task


async def _close(name: str) -> None:
    conn = _connections.pop(name, None)
    if conn is not None and conn.loop is asyncio.get_running_loop():
        await conn.close()


async def close_all() -> None:
    for name in list(_connections):
        await _close(name)


def _connection(server: dict) -> Connection:
    conn = _connections.get(server["name"])
    if conn is not None and (conn.closed or conn.loop is not asyncio.get_running_loop()
                             or conn.signature != _signature(server)):
        _connections.pop(server["name"], None)
        conn = None
    if conn is None:
        conn = _connections[server["name"]] = Connection(server)
    return conn


async def connect(name: str) -> dict:
    """The user's approval: start the server, read its tool list and register the tools
    (all off until ticked in a chat). Also the refresh of a server that is connected."""
    server = get(name)
    if server is None:
        raise McpError(f"No MCP server named {name!r}.")
    await _close(name)
    server = _update(name, approved=True)

    async def list_tools(session):
        found, cursor = [], None
        while True:
            page = await session.list_tools(cursor)
            found += page.tools
            cursor = page.nextCursor
            if not cursor:
                return found

    try:
        listed = await _connection(server).run(list_tools, CONNECT_TIMEOUT)
    except McpError as exc:
        _connections.pop(name, None)
        server = _update(name, error=str(exc))
        sync_registry()
        return server
    tools = []
    for tool in listed:
        schema = tool.inputSchema if isinstance(tool.inputSchema, dict) else {}
        if schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        hints = tool.annotations
        tools.append({"name": tool.name, "description": (tool.description or tool.title or "").strip(),
                      "input_schema": schema, "read_only": bool(hints and hints.readOnlyHint)})
    server = _update(name, tools=tools, listed_at=time.time(), error=None)
    sync_registry()
    return server


async def call(name: str, tool: str, arguments: dict, timeout: float = CALL_TIMEOUT):
    server = get(name)
    if server is None or not server["approved"]:
        raise McpError(f"MCP server {name!r} is not connected. The user connects it in the Tools tab.")

    async def run(session):
        return await session.call_tool(tool, arguments or {},
                                       read_timeout_seconds=timedelta(seconds=timeout))

    try:
        return await _connection(server).run(run, timeout + 5)
    except McpError:
        if (conn := _connections.get(name)) is not None and conn.closed:
            _connections.pop(name, None)
        raise


def result_text(result) -> tuple[str, bool]:
    """(text, is_error) of a tool result. Content that is not text is named, not shown."""
    parts = []
    for block in result.content or []:
        kind = getattr(block, "type", "")
        if kind == "text":
            parts.append(block.text)
        elif kind in ("image", "audio"):
            parts.append(f"[{kind} {getattr(block, 'mimeType', '')}, {len(getattr(block, 'data', '') or ''):,} "
                         "base64 characters, not shown]")
        elif kind == "resource":
            inner = block.resource
            parts.append(getattr(inner, "text", None) or f"[resource {inner.uri}]")
        elif kind == "resource_link":
            parts.append(f"[resource {block.uri}]")
        else:
            parts.append(f"[{kind or 'content'} not shown]")
    if not parts and result.structuredContent is not None:
        parts.append(json.dumps(result.structuredContent, ensure_ascii=False, indent=2))
    return "\n".join(parts), bool(result.isError)


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------

_reg: dict[str, Any] = {}


def is_external(spec_or_group) -> bool:
    group = spec_or_group if isinstance(spec_or_group, str) else getattr(spec_or_group, "group", "")
    return str(group).startswith(GROUP_PREFIX)


def sync_registry() -> None:
    """Make the tool registry hold exactly the tools of the approved servers."""
    registry, ToolSpec, ToolResult = _reg["registry"], _reg["ToolSpec"], _reg["ToolResult"]
    from .tools import MAX_TOOL_CHARS
    for key in [k for k, spec in registry.items() if is_external(spec)]:
        del registry[key]
    for server in servers():
        if not server["approved"]:
            continue
        for tool in server.get("tools") or []:
            def make(server_name=server["name"], original=tool["name"]):
                async def call_tool(_sandbox, /, **arguments):
                    arguments.pop("ctx", None)
                    try:
                        result = await call(server_name, original, arguments)
                    except McpError as exc:
                        return ToolResult(text=f"MCP server {server_name!r}: {exc}", error=True)
                    text, failed = result_text(result)
                    return ToolResult(text=text[:MAX_TOOL_CHARS], error=failed,
                                      meta={"mcp_server": server_name, "mcp_tool": original})
                return call_tool
            registered = tool_name(server["name"], tool["name"])
            registry[registered] = ToolSpec(
                registered, (tool.get("description") or f"Tool {tool['name']} of MCP server {server['name']}.")[:MAX_DESCRIPTION],
                tool.get("input_schema") or {"type": "object", "properties": {}}, make(),
                GROUP_PREFIX + server["name"], dangerous=not tool.get("read_only"))


def register(registry, ToolSpec, ToolResult, ToolError, params) -> None:
    """The agent's two tools, and the tools of the servers the user has connected."""
    _reg.update(registry=registry, ToolSpec=ToolSpec, ToolResult=ToolResult)

    async def mcp_add_server(sb, name, command="", args=None, env=None, cwd="", url="", headers=None):
        try:
            server = add(name, command=command, args=args, env=env, cwd=cwd, url=url, headers=headers, by="agent")
        except McpError as exc:
            raise ToolError(str(exc))
        return ToolResult(text=(
            f"MCP server {server['name']!r} is saved ({command_line(server)}). It is not started and you have "
            "none of its tools yet. The user connects it in the Tools tab (that starts it and lists its "
            "tools) and switches on the tools this chat may use. Tell the user what the server is for and "
            "which tools you need; mcp_list_servers shows what is on."))

    async def mcp_list_servers(sb, ctx=None):
        session = (ctx or {}).get("session")
        enabled = set(getattr(getattr(session, "cfg", None), "enabled_tools", None) or [])
        found = [public(s) for s in servers()]
        if not found:
            return ToolResult(text="No MCP servers. mcp_add_server saves one; the user then connects it "
                                   "in the Tools tab.")
        lines = []
        for s in found:
            lines.append(f"{s['name']}  [{s['state']}]  {s['target']}"
                         + (f"  (error: {s['error']})" if s["error"] else ""))
            for t in s["tools"]:
                mark = "on " if t["name"] in enabled else "off"
                lines.append(f"  {mark}  {t['name']}  {' '.join(t['description'].split())[:100]}")
            if s["approved"] and not s["tools"] and not s["error"]:
                lines.append("  (no tools)")
        lines.append("\n'on' = usable in this chat. The user switches tools on and off in the Tools tab.")
        return ToolResult(text="\n".join(lines))

    strings = {"type": "object", "additionalProperties": {"type": "string"}}
    for spec in (
        ToolSpec("mcp_add_server",
                 "Save an MCP server so the user can give you its tools. Either `command` with `args` (a "
                 "program the app starts, for example command \"npx\", args [\"-y\", \"@some/mcp-server\"]) "
                 "or `url` (a server reached over HTTP). Nothing starts and no tool appears until the user "
                 "connects the server in the Tools tab and switches its tools on for this chat.",
                 params({"name": {"type": "string", "description": "Short name, lower-case letters, digits, - or _. "
                                                                   "Its tools are called mcp__<name>__<tool>."},
                         "command": {"type": "string"},
                         "args": {"type": "array", "items": {"type": "string"}},
                         "env": {**strings, "description": "Environment variables for the program. Without "
                                                           "them it gets PATH and a few system variables, not "
                                                           "the rest of the user's environment."},
                         "cwd": {"type": "string",
                                 "description": "Folder the program starts in (absolute path). For a Python "
                                                "server run from its sources with -m: the folder that holds "
                                                "the package, so no PYTHONPATH is needed."},
                         "url": {"type": "string"},
                         "headers": {**strings, "description": "HTTP headers for a url server."}}, ["name"]),
                 mcp_add_server, "mcp"),
        ToolSpec("mcp_list_servers",
                 "The MCP servers of this app with their state and tools, and which tools are on in this chat.",
                 params({}, []), mcp_list_servers, "mcp", needs_ctx=True),
    ):
        registry[spec.name] = spec
    sync_registry()
