# Memory and projects

The app keeps three kinds of memory. They differ in how long they live and in whether
they are sent with a request.

| Memory | Lives | Sent with every request | Written by |
|---|---|---|---|
| Session notes | one chat | yes, as the end of the system prompt | the agent (`compact_context`), you (Memory tab) |
| Project memory | one project, across its chats | no, the agent reads it on request | the agent (`memory_write`), you (Memory tab) |
| Global memory | every chat | no, the agent reads it on request | the agent, you |

Nothing of a project's file or of the global file is in a chat's prompt. The prompt names
the project of the chat and its folders, nothing more. The agent reads the files when a
task calls for it and keeps what the session needs as session notes.

## Session notes

The notes are lines of text under `Session notes:` at the end of the chat's system prompt.
Every request carries them and no compaction removes them, so they suit short facts that
matter for the whole session rather than for one task.

- The agent writes them with the compaction command:
  `compact_context(summary=..., add_notes=[...], drop_notes=[...])`. A note it adds is a line
  starting with `- `. It drops a line by quoting it or its first words; a quote that fits
  no line, or more than one, is refused and nothing changes. With notes and no summary,
  only the notes change.
- You edit them in the **Memory** tab under *Session notes*. The field is the former
  *System prompt additions* of the Model tab. It is saved with **Save notes** (or Ctrl+S),
  not on every keystroke. While the agent works, a saved change applies to the running
  turn's next request.
- A change to the notes changes the system prompt. The provider's cache holds everything
  after the changed place, so the next request writes the whole conversation to the cache
  again (about 1.25 times the input price instead of 0.1 times for a cached read). A
  compaction re-writes the cache anyway, which is why the compaction command carries the
  notes. At the start of a chat there is little to re-write.
- Limits: 600 characters per note, 4,000 tokens for all notes.
- A new chat does not take over the notes of the chat that was open. A profile can carry
  notes a new chat starts with (Settings, *Session notes a new chat starts with*).

## Memory files

A memory file is Markdown with levels of detail. The rule is the same at every level:

```markdown
# Project name

One paragraph: what the project is.

## Part

The description: one paragraph that says what this part holds.

### Smaller part

Its description.

The details: text, lists, tables, code blocks.
```

Every section starts with its description and then either splits into subsections or
holds the details. An outline shows the titles with their descriptions and sizes, so a
reader, the agent included, decides from the descriptions which part to open. This is why
a section cannot be created without a description, and why a subsection cannot be created
under a parent that does not exist.

A section is addressed by its titles from the top, joined by ` > `, for example
`Architecture > Compaction engine`. A title that is unique in the file is enough.

The files are stored centrally, in the app's data folder, not in a working folder:

```
<data>/memory/
  global.md             the global file
  projects/<id>.md      one file per project
  projects.json         name and folders of each project
  history/<file>/       the version before each change (the last 30)
  trash/                the files of deleted projects
  vectors.db            the search vectors (see below)
```

## The agent's tools

| Tool | What it does |
|---|---|
| `memory_read(file, section, depth, full)` | A file or one section at a chosen level of detail: its description, its details and the outline below it. `full` returns everything below as written. |
| `memory_search(query, file, limit)` | The sections that fit a query, across all files by default. |
| `memory_write(section, description, details, file, append, new_title)` | Creates one section or changes one. What is not passed stays as it is. |
| `memory_delete(section, file)` | Removes a section with everything below it. |
| `memory_projects()` | The projects with their descriptions, and which one the chat is in. |
| `project_assign(name, description)` | Puts the chat into a project, or creates one from a name and a description. For when you ask for it. |
| `workspace_folder()` | Gives a chat without a folder an empty one. |

`file` is `project` (the project of the chat, the default), `global`, or a project's name.
The agent reads and searches every file. It changes the global file and the file of its
own chat's project; another project's file it cannot change.

A change touches the lines of one section. The rest of the file keeps its text and
formatting, also what you wrote by hand. The version before each change is kept in
`history`.

A chat started before this version does not have the tools switched on. The Memory tab
says so and offers to switch them on; they are also in the Tools tab under *Memory,
projects, folder*.

## Search

The unit of the search is a section: its path, its description and its own details.

- **Keywords** (BM25). Always used. Nothing leaves the computer.
- **Vectors**. With an OpenRouter key, each section and the query are embedded through
  OpenRouter's embeddings endpoint (default model `openai/text-embedding-3-small`, asked
  for 512 dimensions) and compared by cosine similarity. A section is sent once per change
  of its text; its vector is cached in `vectors.db`. A search by the agent follows the
  chat's provider region setting, and its cost is booked to the chat under the source
  `memory`.

Both rankings are merged, so a section found by both comes first. Without a key, with
vectors switched off (Memory tab, *Search the memory*), or when the request fails, the
search uses keywords and says why.

What is sent for vectors is the text of your memory files. If the global file holds
personal data you do not want to send to an embedding provider, switch vectors off.

## Projects and folders

A project is its memory file. It is not tied to a folder: it can have several folders, or
none.

- The chat list groups chats by project. Chats without a project follow below.
- The folder button beside **New chat** creates a project. The `+` on a project starts a
  chat in it. A chat moves between projects by dragging it onto a project, or with
  *Project of this chat* in the Memory tab, where *New project from this chat* also is.
- Folders belong to the project. Every chat of a project works in the project's folders,
  and a folder added or removed in the Tools tab of one of its chats is added or removed
  for all of them. A chat in a running turn takes the change over at its next turn.
- A chat without a project can have no folder. The agent then asks for an empty one with
  `workspace_folder`; the app creates it under `<data>/workspaces`. The same call gives a
  project without folders its first one.
- Deleting a project moves its file to `trash`. Its chats stay, as chats without a
  project, and keep the folders they had.
- Moving a chat, renaming a project or changing its folders changes the system prompt of
  the chats concerned, so their next request writes the conversation to the cache again.

## Not in this version

- The global file is a plain file with the same structure as a project file. A structure
  for contacts, mail and calendar is not designed yet.
- Memory files are not synced between computers. The folder can be copied by hand.
- There is no automatic writing of memory: the agent writes when the task or you ask for
  it. Nothing is written at the end of a chat by itself.
- The automatic deep compaction of the engine does not touch the notes.
