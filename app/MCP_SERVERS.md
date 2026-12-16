# MCP servers: tools from outside the app

The agent can use the tools of MCP servers: programs the app starts and talks to over
stdin/stdout, or services reached over HTTP (streamable HTTP). The app is the MCP client.
(The other direction exists too: `ctxagent/mcp_server.py` offers the app's readers to other
agents.)

Code: `ctxagent/mcp_client.py` (store, connections, tool registration, the agent's two tools),
`ctxagent/mcp_api.py` (routes for the Tools tab), the Tools tab in `web/app.js`.
Tests: `tests/test_mcp_client.py`, against the repository's own MCP server.

## Who may do what

| Step | Who | What happens |
|---|---|---|
| Add a server | the agent (`mcp_add_server`) or the user (Tools tab) | The definition is saved. Nothing starts, no tool appears. |
| Connect | the user, in the Tools tab | The app starts the command (or calls the address), reads the tool list and shows the tools. This is the approval. |
| Switch a tool on | the user, per chat | Only then the model gets the tool. |

- Every tool of a server is off in every chat until ticked. New chats, profiles and "every
  tool on" mean the app's own tools (`tools.catalogue()` leaves MCP tools out).
- A name is used once. The agent cannot add a server under a name that exists, or that a
  removed server had: a chat that has `mcp__files__read` ticked cannot get another server's
  tool under that name.
- Names, descriptions and schemas of a server's tools change only when the user connects
  it or clicks *Refresh tools*, not when the app re-opens the connection for a call.
- The agent has `mcp_list_servers` to see the servers, their state and which tools are on
  in its chat. It cannot connect, remove or switch on.

This is a rule of the app's interface, not a sandbox. An agent with `run_command` can run
any program anyway; the point is that a server the agent proposes gives it no tools, and
runs nothing, until the user has looked at it.

## In the Tools tab

Tool groups fold; the app's own groups start folded, with a count of the tools that are on.
Below them, *MCP servers* lists each server as a group with a dashed frame, a coloured edge
and an `MCP` badge: its command or address, who added it, its state (*waiting for approval*,
*connected*, *ready*, *error*), *Connect* / *Refresh tools* and *Remove*. A tool row says
`reads` when the server marks the tool read-only, `acts outside` otherwise.

## Details

- Store: `<data>/mcp_servers.json`, for all chats. Values of `env` and `headers` are saved
  there in plain text (they may hold API keys); the GUI and the agent see only their names.
- A tool is registered as `mcp__<server>__<tool>` in group `mcp:<server>`.
- One connection per server, opened at *Connect* or on the first call and kept; calls to one
  server run one after another. A call waits at most 300 s, a start at most 90 s.
- A stdio server's stderr goes to `<data>/logs/mcp-<name>.log`. When a server does not come
  up, the error shows its last lines.
- A stdio server gets a reduced environment (the MCP SDK's default: `PATH` and a few system
  variables) plus `env`, and starts in `cwd` (the working folder) when one is given. Both are
  fields of the add form in the Tools tab and arguments of `mcp_add_server`. A Python server
  run from its sources with `-m` finds its package when the working folder is the folder that
  holds it; `PYTHONPATH` in `env` does the same.
- Results: text is passed on; images, audio and binary resources are named, not shown.
- Sub-agents load the same tool list and open their own connections; a read-only sub-agent
  gets no MCP tools.

## Tried with

A local data workbench's MCP server (stdio, MCP SDK 2.x on its side, 1.25 here): 8 tools
listed in 4 s, `dataset_overview` and `search_compounds` answered. In a test instance of
the app: the server added through `mcp_add_server` appeared as *waiting for approval*,
*Connect* listed its tools unticked, a ticked tool was saved to the chat, and a new chat had
none of them.

Not tried: a server over HTTP, a server that needs OAuth (not supported), a model calling an
MCP tool in a real chat, the installed (frozen) app.
