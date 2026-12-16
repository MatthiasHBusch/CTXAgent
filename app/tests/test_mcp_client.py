"""MCP client: external servers' tools for the agent, switched on by the user.

* mcp_add_server (the agent) only saves a definition: nothing starts, no tool appears.
* Connecting (the user, Tools tab) starts the server, reads its tools and registers them as
  mcp__<server>__<tool> in group mcp:<server>.
* The tools are off: not in a new chat's tools, not in "every tool on", not in a session's
  tool list until their names are in the chat's enabled_tools.
* A name is used once: the agent cannot add a server under an existing or a removed name.
* A server that does not start leaves an error and no tools.

The server under test is the repository's own ctxagent/mcp_server.py, started over stdio.

Run:  python -m tests.test_mcp_client
"""
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctxagent import config, mcp_api, mcp_client, profiles, tools
from ctxagent.agent import AgentSession
from ctxagent.config import CompactionConfig, SessionConfig
from ctxagent.segments import Conversation

ROOT = Path(__file__).resolve().parent.parent
SERVER = str(ROOT / "ctxagent" / "mcp_server.py")


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = patch.object(config, "DATA_DIR", Path(self.tmp.name) / "data")
        self.data.start()
        (Path(self.tmp.name) / "data").mkdir()
        mcp_client.sync_registry()

    async def asyncTearDown(self):
        await mcp_client.close_all()

    def tearDown(self):
        self.data.stop()
        mcp_client.sync_registry()               # back to the real store's tools
        self.tmp.cleanup()

    def add(self, name="ctxread", by="agent", **kw):
        kw.setdefault("command", sys.executable)
        kw.setdefault("args", [SERVER])
        return mcp_client.add(name, by=by, **kw)


class Adding(Base):
    async def test_the_agent_saves_a_server_and_nothing_starts(self):
        sb = tools.Sandbox([self.tmp.name])
        result = await tools.REGISTRY["mcp_add_server"].fn(sb, name="ctxread", command=sys.executable, args=[SERVER])
        self.assertIn("not started", result.text)
        self.assertIn("Tools tab", result.text)
        server = mcp_client.get("ctxread")
        self.assertFalse(server["approved"])
        self.assertEqual(server["added_by"], "agent")
        self.assertEqual(mcp_client._connections, {})
        self.assertFalse([n for n in tools.REGISTRY if n.startswith("mcp__")])
        self.assertEqual(mcp_client.public(server)["state"], "waiting for approval")
        with self.assertRaises(mcp_client.McpError):                 # not usable before the approval
            await mcp_client.call("ctxread", "folder_overview", {"path": "."})

    async def test_a_name_is_used_once(self):
        self.add()
        sb = tools.Sandbox([self.tmp.name])
        with self.assertRaises(tools.ToolError) as caught:
            await tools.REGISTRY["mcp_add_server"].fn(sb, name="ctxread", command="other-program")
        self.assertIn("exists", str(caught.exception))
        await mcp_client.remove("ctxread")
        with self.assertRaises(mcp_client.McpError) as caught:
            self.add(command="other-program", args=[])
        self.assertIn("was used by a server the user removed", str(caught.exception))
        self.add(by="user")                                         # the user may reuse it

    async def test_definitions_are_checked(self):
        for kw in ({"name": "Bad Name"}, {"name": ""}, {"name": "x" * 30},
                   {"name": "a", "command": "", "args": []},                       # neither
                   {"name": "a", "command": "x", "url": "https://example.org/mcp"},  # both
                   {"name": "a", "command": "", "args": [], "url": "ftp://example.org"},
                   {"name": "a", "args": "one two"}, {"name": "a", "env": ["A=1"]}):
            with self.assertRaises(mcp_client.McpError, msg=kw):
                self.add(**kw)
        http = self.add("remote", command="", args=[], url="https://example.org/mcp", headers={"Authorization": "Bearer secret"})
        self.assertEqual(http["transport"], "http")
        view = mcp_client.public(http)
        self.assertEqual(view["headers"], ["Authorization"])          # names only
        self.assertNotIn("secret", str(view))
        self.assertEqual(mcp_client.split_command('npx -y "@a/b c" C:\\data\\x'), ("npx", ["-y", "@a/b c", "C:\\data\\x"]))


class Connecting(Base):
    async def test_connect_lists_the_tools_and_they_are_off(self):
        self.add()
        server = await mcp_client.connect("ctxread")
        self.assertIsNone(server["error"])
        self.assertTrue(server["approved"])
        names = sorted(n for n in tools.REGISTRY if n.startswith("mcp__"))
        self.assertIn("mcp__ctxread__folder_overview", names)
        self.assertIn("mcp__ctxread__focus_file", names)
        spec = tools.REGISTRY["mcp__ctxread__folder_overview"]
        self.assertEqual(spec.group, "mcp:ctxread")
        self.assertEqual(spec.parameters["type"], "object")
        self.assertIn("path", spec.parameters["properties"])
        self.assertEqual(mcp_client.public(mcp_client.get("ctxread"))["state"], "connected")

        # Off everywhere until ticked.
        self.assertFalse([t for t in tools.catalogue() if t["name"].startswith("mcp__")])
        listed = {t["name"]: t for t in tools.catalogue(include_external=True)}
        self.assertTrue(listed["mcp__ctxread__folder_overview"]["external"])
        self.assertFalse(listed["read_file"]["external"])
        self.assertFalse([n for n in profiles._all_tools() if n.startswith("mcp__")])
        self.assertFalse([n for n in config.default_tools() if n.startswith("mcp__")])
        cfg = SessionConfig(workdirs=[self.tmp.name], compaction=CompactionConfig(enabled=False))
        session = AgentSession("chat", cfg, Conversation())
        self.assertFalse([n for n in session.tool_names() if n.startswith("mcp__")])
        self.assertIn("mcp_add_server", session.tool_names())

        # Ticked in this chat: callable, and in the schema the model gets.
        cfg.enabled_tools = cfg.enabled_tools + ["mcp__ctxread__folder_overview"]
        self.assertIn("mcp__ctxread__folder_overview", session.tool_names())
        self.assertNotIn("mcp__ctxread__focus_file", session.tool_names())
        schema = {t["function"]["name"] for t in session.tool_schema()}
        self.assertIn("mcp__ctxread__folder_overview", schema)

        (Path(self.tmp.name) / "notes.md").write_text("# Title\n\nText.\n", encoding="utf-8")
        result = await session._exec_tool("mcp__ctxread__folder_overview", {"path": self.tmp.name, "level": 1})
        self.assertFalse(result.error, result.text)
        self.assertIn("notes.md", result.text)
        self.assertEqual(result.meta["mcp_server"], "ctxread")
        refused = await session._exec_tool("mcp__ctxread__focus_file", {"path": "x", "select": "y"})
        self.assertTrue(refused.error)                                # registered, but off in this chat

        listing = await tools.REGISTRY["mcp_list_servers"].fn(tools.Sandbox([self.tmp.name]), ctx={"session": session})
        self.assertIn("ctxread  [connected]", listing.text)
        self.assertRegex(listing.text, r"on\s+mcp__ctxread__folder_overview")
        self.assertRegex(listing.text, r"off\s+mcp__ctxread__focus_file")

    async def test_a_server_error_comes_back_as_a_tool_error(self):
        self.add()
        await mcp_client.connect("ctxread")
        result = await tools.REGISTRY["mcp__ctxread__document_outline"].fn(None)       # required argument missing
        self.assertTrue(result.error)
        again = await tools.REGISTRY["mcp__ctxread__folder_overview"].fn(None, path=self.tmp.name)
        self.assertFalse(again.error, again.text)                     # the connection is still good

    async def test_the_working_folder_is_where_the_program_starts(self):
        folder = Path(self.tmp.name) / "server folder"
        folder.mkdir()
        (folder / "start.py").write_text(
            f"import runpy, sys\nsys.argv = [{SERVER!r}]\nrunpy.run_path({SERVER!r}, run_name='__main__')\n",
            encoding="utf-8")
        self.add("elsewhere", by="user", args=["start.py"])            # relative: not found from here
        self.assertIn("start.py", (await mcp_client.connect("elsewhere"))["error"])
        self.add("there", by="user", args=["start.py"], cwd=str(folder))
        server = await mcp_client.connect("there")
        self.assertIsNone(server["error"])
        self.assertTrue(server["tools"])
        self.assertEqual(mcp_client.public(server)["cwd"], str(folder))
        with self.assertRaises(mcp_client.McpError):
            self.add("nowhere", cwd=str(folder / "missing"))
        with self.assertRaises(mcp_client.McpError):
            mcp_client.add("remote", url="https://example.org/mcp", cwd=str(folder))

    async def test_a_server_that_does_not_start_leaves_an_error_and_no_tools(self):
        self.add("broken", command="no-such-program-xyz", args=[])
        server = await mcp_client.connect("broken")
        self.assertTrue(server["error"])
        self.assertEqual(mcp_client.public(server)["state"], "error")
        self.assertFalse([n for n in tools.REGISTRY if n.startswith("mcp__broken")])
        self.add("exits", command=sys.executable, args=["-c", "print('not an MCP server')"])
        self.assertTrue((await mcp_client.connect("exits"))["error"])

    async def test_removing_takes_the_tools_away_and_a_lost_connection_is_reopened(self):
        self.add()
        await mcp_client.connect("ctxread")
        await mcp_client._close("ctxread")                            # as after an app restart
        self.assertEqual(mcp_client.public(mcp_client.get("ctxread"))["state"], "ready")
        result = await tools.REGISTRY["mcp__ctxread__folder_overview"].fn(None, path=self.tmp.name)
        self.assertFalse(result.error, result.text)
        await mcp_client.remove("ctxread")
        self.assertFalse([n for n in tools.REGISTRY if n.startswith("mcp__")])
        self.assertEqual(mcp_client._connections, {})


class Routes(Base):
    async def test_the_tools_tab_routes(self):
        state = await mcp_api.add_server(mcp_api.NewServer(name="ctxread", target=f'"{sys.executable}" "{SERVER}"'))
        self.assertEqual([s["state"] for s in state["servers"]], ["waiting for approval"])
        self.assertEqual(state["servers"][0]["added_by"], "user")
        state = await mcp_api.connect_server("ctxread")
        self.assertIsNone(state["error"])
        self.assertEqual(state["servers"][0]["group"], "mcp:ctxread")
        self.assertTrue(any(t["name"] == "mcp__ctxread__focus_file" and t["external"] for t in state["tools"]))
        state = await mcp_api.remove_server("ctxread")
        self.assertEqual(state["servers"], [])
        from fastapi import HTTPException
        with self.assertRaises(HTTPException):
            await mcp_api.add_server(mcp_api.NewServer(name="Bad Name", target="x"))
        url = await mcp_api.add_server(mcp_api.NewServer(name="remote", target="https://example.org/mcp"))
        self.assertEqual(url["servers"][0]["transport"], "http")


class ToolsTab(unittest.TestCase):
    def test_groups_fold_and_mcp_servers_are_marked(self):
        web = ROOT / "web"
        js = (web / "app.js").read_text(encoding="utf-8")
        css = (web / "styles.css").read_text(encoding="utf-8")
        self.assertIn("const box = el('details', 'toolgroup' + (external ? ' mcp' : ''));", js)
        self.assertIn("const own = S.tools.filter(t => !t.external), outside = S.tools.filter(t => t.external);", js)
        self.assertIn("api(`/api/mcp/${encodeURIComponent(s.name)}/connect`, { method: 'POST' })", js)
        self.assertIn("if (ev.name === 'mcp_add_server' && ev.ok) {", js)
        self.assertIn("cwd: cwd.value.trim(), env: vars } });", js)
        self.assertIn(".toolgroup.mcp {", css)
        self.assertIn(".badge-mcp {", css)


if __name__ == "__main__":
    unittest.main(verbosity=1)
