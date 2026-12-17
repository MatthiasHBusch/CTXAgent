# CTXAgent desktop app

CTXAgent is a local LLM agent with a GUI (chats, file and shell tools, document readers,
browsing, sub-agents) whose **context is managed by the model itself**: it compacts finished
work into hand-off summaries it writes and drops tool output it has already used, with
`recall` to get anything back. This folder holds the desktop app built on that agent: the
source, the installer builds and their documentation.

The app is developed further than the version the paper evaluated. That version stays frozen
in the repository root (`../ctxagent`, `../bench`, `../web`); the results in the paper refer to
it, not to this folder.

## Download and install

Installers are attached to the GitHub release
[**app-v0.5.1**](https://github.com/MatthiasHBusch/CTXAgent/releases/tag/app-v0.5.1), together
with `SHA256SUMS.txt`.

**Windows 10/11 (x64):** `CTXAgent-Setup-0.5.1.exe`

- Installs for the current user, no administrator rights needed
  (`%LOCALAPPDATA%\Programs\CTXAgent`, Start-menu entry, optional desktop icon). Uninstall in
  *Settings > Apps*.
- The installer is not code-signed, so SmartScreen may warn: *More info > Run anyway*.
- The window uses Microsoft Edge WebView2, which Windows 11 includes. Without it the app opens
  in your web browser instead.

**Linux (x86_64, glibc 2.35+: Ubuntu 22.04, Debian 12, Fedora 36, Mint 21 or newer):**
`CTXAgent-0.5.1-linux-x86_64.tar.gz`

```bash
tar xzf CTXAgent-0.5.1-linux-x86_64.tar.gz
cd CTXAgent-0.5.1-linux-x86_64
./install.sh                  # no root; add --desktop-icon for a launcher on the desktop
```

Start CTXAgent from the app menu or run `ctxagent`. The window needs NSS
(`sudo apt install libnss3` on Ubuntu/Debian); `install.sh` names anything missing, and
`ctxagent --browser` opens the same app in your web browser.
[`packaging/linux/README.txt`](packaging/linux/README.txt) has the details and the uninstaller.

Check a download: `sha256sum -c SHA256SUMS.txt --ignore-missing` (Linux) or
`Get-FileHash CTXAgent-Setup-0.5.1.exe` (PowerShell) against `SHA256SUMS.txt`.

## First steps

1. **API key.** The first start asks for one (*Settings > API keys*): an
   [OpenRouter](https://openrouter.ai/keys) key for models of every provider, or an
   [Anthropic](https://platform.claude.com/settings/keys) key for Claude through the direct
   API. Keys are kept in the system's credential store (Windows Credential Manager, the
   GNOME Keyring or KWallet on Linux). You pay the provider for what the agent uses; the cost
   of each request is shown in the chat.
2. **Working directory.** Add a folder in the **Tools** tab before asking the agent to touch
   your files. File tools are confined to the folders you list. A chat without a folder
   works too; the agent can then ask for an empty folder of its own.
3. **Chat settings.** A new chat starts with Claude Opus 5.5 at reasoning effort xhigh, a
   700k context window, unlimited output, self-managed context with deep compaction as a
   safety net at 90 % of the window, and every tool on. Settings save as you change them;
   while the agent works they apply at its next model request.
4. **MCP servers (optional).** The **Tools** tab can add external MCP servers. A server starts
   only when you connect it there, and each of its tools is off until you tick it for a chat.
   [MCP_SERVERS.md](MCP_SERVERS.md) has the details.
5. **Memory and projects (optional).** The **Memory** tab holds the session notes of a chat,
   which the agent keeps when it compacts and which you can edit, the memory file of the
   chat's project and a global file. A project is one Markdown memory file that several
   chats share; it also owns the folders its chats work in. The chat list groups chats by
   project. Nothing of a memory file is sent unless the agent reads it.
   [MEMORY_AND_PROJECTS.md](MEMORY_AND_PROJECTS.md) has the details.

**Which model.** The self-managed context currently works best with **Claude Opus 5.5** and
**Claude Fable 5.2**. In a replay test of the review hint on six models (November 2026) these
two acted on it; Claude Sonnet 5.5 and the GPT 6.x models (Astra 6.2, Sol 6.2, Terra 6.1) mostly
ignored it, so with them the context is in practice managed by the automatic deep compaction.
Details and numbers: [REVIEW_HINT.md](REVIEW_HINT.md).

Chats, settings and logs stay on your computer: `%LOCALAPPDATA%\CTXAgent` on Windows,
`~/.local/share/ctxagent` on Linux (`logs/ctxagent.log` there if something goes wrong).
[DESKTOP_APP.md](DESKTOP_APP.md) describes the app, its command-line options, data locations
and known limits; [SETTINGS.md](SETTINGS.md) the settings.

## Run or build from source

Python 3.11 or newer:

```bash
cd app
python -m venv .venv
. .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ctxagent                   # server and GUI at http://127.0.0.1:8765 in your browser
python -m ctxagent.desktop           # native window (needs pywebview on Windows, PyQt6 on Linux)
```

Instead of the key dialog you can put `OPENROUTER_API_KEY=...` or `ANTHROPIC_API_KEY=...` in
`app/.env` (see [`.env.example`](.env.example)). From a source checkout, chats and settings
live in `app/.ctxagent/`.

Installers:

- Windows: `powershell -ExecutionPolicy Bypass -File packaging\build.ps1` (PyInstaller bundle,
  self-test, then [Inno Setup 6](https://jrsoftware.org/isinfo.php)).
- Linux: `bash packaging/build_linux.sh` (bundle, self-test, tarball; build on the oldest
  distribution you want to support).

Versions are pinned in `packaging/constraints.txt` and `packaging/constraints-linux.txt`.
Tests: `python -m tests.run_all`.

## Documentation

- [DEVELOPMENT.md](DEVELOPMENT.md): how the agent and its compaction engine work, the tools,
  document readers and the MCP server for other agents, the layout of the code.
- [DESKTOP_APP.md](DESKTOP_APP.md), [SETTINGS.md](SETTINGS.md),
  [INSIGHTS.md](INSIGHTS.md) (usage insights and the report),
  [DOCUMENT_WORKSPACE.md](DOCUMENT_WORKSPACE.md),
  [CANVAS_AND_SCRATCHPAD.md](CANVAS_AND_SCRATCHPAD.md),
  [AGENTS_AND_BROWSING.md](AGENTS_AND_BROWSING.md), [FLEX_PRICING.md](FLEX_PRICING.md),
  [SMART_SEARCH.md](SMART_SEARCH.md), [MCP_SERVERS.md](MCP_SERVERS.md) (tools of external MCP
  servers), [MEMORY_AND_PROJECTS.md](MEMORY_AND_PROJECTS.md) (session notes, project memory,
  projects and their folders), [REVIEW_HINT.md](REVIEW_HINT.md) (which models act on the
  context review hint).
- Design notes: [RESEARCH.md](RESEARCH.md), [MODELS.md](MODELS.md),
  [FREEZE_REVIEW.md](FREEZE_REVIEW.md), [COMPACTION_CADENCE.md](COMPACTION_CADENCE.md),
  [CACHE_AUDIT.md](CACHE_AUDIT.md), [EFFICIENCY_AUDIT.md](EFFICIENCY_AUDIT.md).

## License

The app in this folder is released under the
[GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-only). Copyright (C) 2026
Matthias Busch. The rest of the repository (the paper's agent version, the benchmark and the
results) stays under CC BY 4.0, see [`../LICENSE`](../LICENSE).

The installers bundle a Python runtime and third-party packages under their own licenses,
among them PyMuPDF (AGPL-3.0) and, in the Linux build, PyQt6 (GPL-3.0) and Qt (LGPL-3.0);
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) lists them. The vendored JavaScript in
`web/vendor/` has its license next to it.

If you use CTXAgent in research, please cite the paper (see [`../CITATION.cff`](../CITATION.cff)).
