'use strict';
/* Memory tab and projects.

   Session notes   the chat's system prompt addition (config.system_prompt). The agent
                   writes lines with compact_context; the user edits the text here and
                   saves it with a button, because a change invalidates the cache.
   Project memory  one Markdown file per project, kept centrally by the app. A project is
                   its memory file; chats are grouped by it in the sidebar, and its
                   folders are the working directories of its chats.
   Global memory   one file for every chat.

   This file only defines functions; app.js (loaded after it) calls them. */

const MEMORY_TOOLS = ['memory_read', 'memory_search', 'memory_write', 'memory_delete',
  'memory_projects', 'project_assign', 'workspace_folder'];

const M = {
  state: null,            // GET /api/memory
  files: new Map(),       // scope -> {text, outline, tokens, ...}
  editing: new Set(),     // scopes shown as an editor
  drafts: new Map(),      // scope -> unsaved editor text
  notesFor: null,         // chat whose notes the field shows
  notesDirty: false,
  notesBase: '',          // the saved notes the field was filled from
  notesTheirs: false,     // the agent changed the notes while the user was editing
  seq: 0,
};

/* ------------------------------------------------------------ session notes */
function savedNotes() { return S.cfg?.system_prompt || ''; }

function notesState(text, kind = '') {
  const node = $('#notes-state');
  node.textContent = text; node.className = 'save-state manual' + (kind ? ' ' + kind : '');
}

function notesButtons() {
  const usable = !!S.chatId && !!S.cfg && !S.delegated;
  $('#f-sys').disabled = !usable;
  $('#btn-notes-save').disabled = !usable || !M.notesDirty;
  $('#btn-notes-discard').disabled = !usable || !M.notesDirty;
  const lines = $('#f-sys').value.split('\n').filter(l => l.trim()).length;
  $('#notes-count').textContent = lines ? `${lines} line${lines === 1 ? '' : 's'}` : '';
}

// The saved notes into the field. Text the user has not saved stays, unless forced.
function fillNotes(force = false) {
  const box = $('#f-sys'); if (!box) return;
  const switched = M.notesFor !== S.chatId;
  if (switched) { M.notesFor = S.chatId; M.notesDirty = false; M.notesTheirs = false; }
  if (M.notesDirty && !force && !switched) { notesButtons(); return; }
  box.value = M.notesBase = savedNotes();
  M.notesDirty = false; M.notesTheirs = false;
  if (switched || force) notesState('');
  notesButtons();
}

async function saveNotes() {
  if (!S.chatId || !M.notesDirty) return;
  const id = S.chatId, text = $('#f-sys').value;
  notesState('Saving…');
  let r = null;
  try { r = await patchCfg({ system_prompt: text }); }
  catch (_) { if (S.chatId === id) notesState('Not saved', 'bad'); return; }   // patchCfg showed why
  if (!r || S.chatId !== id) return;
  M.notesDirty = false; M.notesTheirs = false;
  fillNotes(true);
  notesState(r.pending ? 'Saved · the running turn uses them from its next request' : 'Saved', r.pending ? 'pending' : 'good');
}

// A turn applied settings: the user's saved ones, or a change one of the agent's tools made
// (session notes, project, folders).
function memoryConfigApplied(ev) {
  if (ev.by === 'agent' && S.cfg && ev.config) {
    for (const key of ['system_prompt', 'project', 'workdirs']) S.cfg[key] = ev.config[key];
    if (M.notesDirty && savedNotes() !== M.notesBase) {
      M.notesTheirs = true;
      notesState('The agent changed the notes. Discard shows its version; Save replaces it with yours.', 'pending');
    }
    renderWorkdirs(); loadChats();
  }
  fillNotes();
  if ($('#notes-state').classList.contains('pending') && !M.notesDirty) notesState('Saved · in effect', 'good');
  if (activePanelTab() === 'memory') renderProjectMemory();
}

function memoryToolRan(chatId, name) {
  if (name === 'memory_read' || name === 'memory_search' || name === 'memory_projects') return;
  M.files.clear();
  loadChats();
  if (S.chatId === chatId && activePanelTab() === 'memory') refreshMemory();
  else $('#tab-memory')?.classList.add('has-news');
}

/* --------------------------------------------------------------- projects */
function memoryState(state) {
  M.state = state;
  S.projects = state.projects || [];
}

function projectOf(id) { return S.projects.find(p => p.id === id) || null; }

async function moveChatToProject(chatId, projectId) {
  const chat = S.chats.find(c => c.id === chatId);
  if (!chat || (chat.project || '') === (projectId || '')) return;
  try {
    const r = await api(`/api/chats/${encodeURIComponent(chatId)}/project`, { method: 'POST', body: { project: projectId || '' } });
    if (S.chatId === chatId) {
      S.cfg = r.config; applyStats(r.stats);
      if (!r.pending) showSystemPrompt(r.system);
      fillNotes(); renderWorkdirs(); refreshEmptyChat();
    }
  } catch (error) { toast(`Could not move the chat: ${errorText(error)}`, 'err'); }
  await loadChats();
  if (activePanelTab() === 'memory') refreshMemory();
}

function projectDialog({ title, name = '', description = null, action, run }) {
  modal(title, bd => {
    const f1 = el('div', 'field'), l1 = el('label', '', 'Name'), i1 = el('input');
    l1.htmlFor = 'project-name'; i1.type = 'text'; i1.id = 'project-name'; i1.value = name; i1.maxLength = 120;
    i1.spellcheck = false; f1.append(l1, i1); bd.appendChild(f1);
    if (description !== null) {
      const f2 = el('div', 'field'), l2 = el('label', '', 'Description'), i2 = el('textarea');
      l2.htmlFor = 'project-description'; i2.id = 'project-description'; i2.rows = 3; i2.value = description;
      i2.placeholder = 'One paragraph: what the project is. The agent can write it later.';
      f2.append(l2, i2); bd.appendChild(f2);
    }
    i1.addEventListener('keydown', ev => {
      if (ev.key === 'Enter') { ev.preventDefault(); i1.closest('.modal')?.querySelector('.ft .btn.primary')?.click(); }
    });
    requestAnimationFrame(() => i1.select());
  }, [{ label: action, primary: true, fn: async () => {
    const value = $('#project-name').value.trim();
    if (!value) { $('#project-name').focus(); return false; }
    try { await run(value, $('#project-description')?.value.trim() || ''); }
    catch (error) { toast(errorText(error), 'err'); return false; }
  } }], { size: 'small', cancelLabel: 'Cancel' });
}

// A new project; with `chatId` that chat moves into it and its folders become the project's.
function newProject(chatId = null) {
  projectDialog({
    title: 'New project', description: '', action: 'Create project',
    run: async (name, description) => {
      const r = await api('/api/memory/projects', { method: 'POST', body: { name, description, chat: chatId || undefined } });
      memoryState(r);
      if (chatId && chatId === S.chatId && r.chat) {
        S.cfg = r.chat.config; applyStats(r.chat.stats);
        if (!r.chat.pending) showSystemPrompt(r.chat.system);
        renderWorkdirs();
      }
      S.foldedProjects.delete(r.project.id);
      await loadChats();
      if (activePanelTab() === 'memory') refreshMemory();
      toast(`Project “${r.project.name}” created.`);
    },
  });
}

function renameProject(p) {
  projectDialog({
    title: 'Rename project', name: p.name, action: 'Rename',
    run: async name => {
      memoryState(await api(`/api/memory/projects/${encodeURIComponent(p.id)}`, { method: 'PATCH', body: { name } }));
      M.files.delete(p.id);
      await loadChats();
      if (S.cfg?.project === p.id) reloadChatConfig(S.chatId);
      if (activePanelTab() === 'memory') refreshMemory();
    },
  });
}

async function deleteProject(p) {
  const n = S.chats.filter(c => c.project === p.id && !c.agent_parent).length;
  const ok = await confirmModal({
    title: `Delete project “${p.name}”?`,
    message: `Its memory file moves to the trash folder of the memory (${M.state?.folder || 'memory'}). `
      + (n ? `Its ${n} chat${n === 1 ? '' : 's'} stay${n === 1 ? 's' : ''}, as chat${n === 1 ? '' : 's'} without a project.` : 'It has no chats.'),
    confirmLabel: 'Delete project', danger: true,
  });
  if (!ok) return;
  try {
    memoryState(await api(`/api/memory/projects/${encodeURIComponent(p.id)}`, { method: 'DELETE' }));
    M.files.delete(p.id);
  } catch (error) { toast(`Could not delete the project: ${errorText(error)}`, 'err'); return; }
  await loadChats();
  if (S.cfg?.project === p.id) reloadChatConfig(S.chatId);
  if (activePanelTab() === 'memory') refreshMemory();
}

/* ------------------------------------------------ sidebar: chats by project */
function saveProjectFolds() { store.set('ctx.projectfolds', JSON.stringify([...S.foldedProjects])); }

function chatDraggable(row, chatId) {
  row.draggable = true;
  row.addEventListener('dragstart', ev => {
    ev.dataTransfer.setData('text/x-ctx-chat', chatId); ev.dataTransfer.effectAllowed = 'move';
  });
}

function chatDropTarget(node, projectId) {
  const mine = ev => [...ev.dataTransfer.types].includes('text/x-ctx-chat');
  node.addEventListener('dragover', ev => { if (mine(ev)) { ev.preventDefault(); node.classList.add('drop'); } });
  node.addEventListener('dragleave', () => node.classList.remove('drop'));
  node.addEventListener('drop', ev => {
    node.classList.remove('drop');
    const id = ev.dataTransfer.getData('text/x-ctx-chat');
    if (id) { ev.preventDefault(); moveChatToProject(id, projectId); }
  });
}

// One project in the chat list: a foldable head and the body the chat rows go into.
function projectGroup(list, p, chats, { searching = false, active = false } = {}) {
  const folded = !searching && S.foldedProjects.has(p.id);
  const group = el('div', 'proj-group'); group.dataset.projectId = p.id;
  const head = el('div', 'proj-head' + (active ? ' contains-active' : ''));
  const toggle = el('button', 'proj-toggle'); toggle.type = 'button';
  toggle.setAttribute('aria-expanded', String(!folded));
  toggle.title = p.description ? `${p.name}\n${p.description}` : p.name;
  const caret = el('span', 'chat-caret', folded ? '▸' : '▾'); caret.setAttribute('aria-hidden', 'true');
  toggle.appendChild(caret);
  toggle.insertAdjacentHTML('beforeend', icon('folder'));
  toggle.append(el('span', 't', p.name), el('span', 'chat-agent-count', String(chats.length)));
  toggle.onclick = () => {
    if (S.foldedProjects.has(p.id)) S.foldedProjects.delete(p.id); else S.foldedProjects.add(p.id);
    saveProjectFolds(); renderChats();
  };
  const add = iconButton('row-act', 'plus', `New chat in ${p.name}`);
  add.onclick = ev => { ev.stopPropagation(); S.foldedProjects.delete(p.id); saveProjectFolds(); newChat(p.id); };
  const rename = iconButton('row-act ren', 'pencil', `Rename project ${p.name}`);
  rename.onclick = ev => { ev.stopPropagation(); renameProject(p); };
  const remove = iconButton('row-act x', 'trash', `Delete project ${p.name}`);
  remove.onclick = ev => { ev.stopPropagation(); deleteProject(p); };
  const actions = el('span', 'row-actions'); actions.append(add, rename, remove);
  head.append(toggle, actions);
  const body = el('div', 'proj-chats'); body.hidden = folded;
  group.append(head, body);
  chatDropTarget(group, p.id);
  list.appendChild(group);
  return body;
}

function looseChatsHeader() {
  const head = el('div', 'proj-loose', 'Chats without a project');
  chatDropTarget(head, '');
  return head;
}

/* ----------------------------------------------------------- memory files */
function memWhen(ts) {
  if (!ts) return '';
  const d = new Date(ts * 1000), today = new Date();
  return d.toDateString() === today.toDateString()
    ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    : d.toLocaleDateString([], { year: 'numeric', month: 'short', day: 'numeric' });
}

async function loadMemoryFile(scope, force = false) {
  if (!force && M.files.has(scope)) return M.files.get(scope);
  const file = await api(`/api/memory/files/${encodeURIComponent(scope)}`);
  M.files.set(scope, file);
  return file;
}

function outlineNode(node) {
  const d = el('details', 'mem-node'), s = el('summary', 'mem-node-title');
  s.append(el('span', 'lbl', node.title), el('span', 'count', `${fmt(node.tokens)} tok`));
  d.appendChild(s);
  d.appendChild(el('p', 'mem-desc' + (node.description ? '' : ' missing'), node.description || 'No description yet.'));
  if (node.details) {
    const body = el('div', 'mem-details bubble'); body.innerHTML = md(node.details); d.appendChild(body);
  }
  for (const child of node.children || []) d.appendChild(outlineNode(child));
  return d;
}

// A memory file: its description and outline to read, or its text to edit.
function memoryFileBox(host, scope, file, emptyText) {
  host.replaceChildren();
  const meta = el('p', 'hint mem-meta', file.exists
    ? `${fmt(file.tokens)} tok · ${file.sections} section${file.sections === 1 ? '' : 's'}${file.updated ? ' · changed ' + memWhen(file.updated) : ''}`
    : '');
  if (M.editing.has(scope)) {
    const box = el('textarea', 'mem-editor'); box.rows = 16; box.spellcheck = false;
    box.value = M.drafts.has(scope) ? M.drafts.get(scope) : file.text;
    box.setAttribute('aria-label', `Text of the ${file.label}`);
    box.oninput = () => M.drafts.set(scope, box.value);
    const guide = el('p', 'help', M.state?.guide || '');
    const row = el('div', 'mem-actions'), state = el('span', 'save-state manual');
    const cancel = el('button', 'btn sm', 'Cancel'); cancel.type = 'button';
    cancel.onclick = () => { M.editing.delete(scope); M.drafts.delete(scope); renderMemoryFiles(); };
    const save = el('button', 'btn sm primary', 'Save file'); save.type = 'button';
    save.onclick = async () => {
      save.disabled = true; state.textContent = 'Saving…';
      try {
        M.files.set(scope, await api(`/api/memory/files/${encodeURIComponent(scope)}`, { method: 'PUT', body: { text: box.value } }));
        M.editing.delete(scope); M.drafts.delete(scope);
        await loadChats(); renderMemoryFiles();
      } catch (error) { save.disabled = false; state.textContent = ''; toast(`Not saved: ${errorText(error)}`, 'err'); }
    };
    row.append(state, cancel, save);
    host.append(meta, box, guide, row);
    return;
  }
  host.appendChild(meta);
  if (file.description) host.appendChild(el('p', 'mem-desc top', file.description));
  if (!file.text.trim()) host.appendChild(el('p', 'usage-note', emptyText));
  const tree = el('div', 'mem-tree');
  for (const node of file.outline || []) tree.appendChild(outlineNode(node));
  if (tree.children.length) host.appendChild(tree);
  const row = el('div', 'btnrow'), edit = el('button', 'btn sm', file.text.trim() ? 'Edit file' : 'Write it here');
  edit.type = 'button'; edit.onclick = () => { M.editing.add(scope); renderMemoryFiles(); };
  row.appendChild(edit);
  if ((file.outline || []).length) {
    const open = el('button', 'btn sm ghost', 'Unfold all'); open.type = 'button';
    open.onclick = () => {
      const nodes = $$('.mem-node', tree), all = nodes.every(n => n.open);
      nodes.forEach(n => { n.open = !all; }); open.textContent = all ? 'Unfold all' : 'Fold all';
    };
    row.appendChild(open);
  }
  host.appendChild(row);
}

function projectPicker() {
  const wrap = el('div', 'field mem-pick'), label = el('label', '', 'Project of this chat'), sel = el('select');
  label.htmlFor = 'mem-project-select'; sel.id = 'mem-project-select';
  const add = (value, text) => { const o = el('option', '', text); o.value = value; sel.appendChild(o); };
  add('', 'No project');
  for (const p of S.projects) add(p.id, p.name);
  add('+', 'New project from this chat…');
  const current = projectOf(S.cfg?.project)?.id || '';
  sel.value = current; sel.disabled = !S.chatId || S.delegated;
  sel.onchange = () => {
    const value = sel.value; sel.value = current;
    if (value === '+') newProject(S.chatId); else moveChatToProject(S.chatId, value);
  };
  const help = el('small', 'help', 'A chat in a project works in the project’s folders. Moving a chat changes its system prompt, so its next request sends the conversation to the cache again.');
  wrap.append(label, sel, help);
  return wrap;
}

function memoryToolsHint() {
  const on = new Set(S.cfg?.enabled_tools || []), missing = MEMORY_TOOLS.filter(n => !on.has(n) && S.tools.some(t => t.name === n));
  if (!S.cfg || !missing.length || S.delegated) return null;
  const box = el('div', 'mem-toolhint'), btn = el('button', 'btn sm', 'Switch them on'); btn.type = 'button';
  box.append(el('span', '', `${missing.length} of the agent’s memory tools are off in this chat (it was started before they existed, or they were switched off).`), btn);
  btn.onclick = async () => {
    try {
      await patchCfg({ enabled_tools: [...(S.cfg.enabled_tools || []), ...missing] });
      renderTools(); renderProjectMemory();
    } catch (_) { /* patchCfg showed why */ }
  };
  return box;
}

async function renderProjectMemory() {
  const host = $('#mem-project'); if (!host) return;
  const seq = ++M.seq, p = projectOf(S.cfg?.project);
  $('#mem-project-count').textContent = p ? p.name : '';
  const head = document.createDocumentFragment();
  const hint = memoryToolsHint(); if (hint) head.appendChild(hint);
  if (!S.chatId || !S.cfg) { host.replaceChildren(el('p', 'usage-note', 'No chat selected.')); return; }
  head.appendChild(projectPicker());
  if (!p) {
    head.appendChild(el('p', 'usage-note', S.projects.length
      ? 'This chat is in no project, so it has no project memory. Pick a project above, or drag the chat onto one in the chat list.'
      : 'A project is its memory file: one Markdown file, kept by the app, that all chats of the project share. Create one from this chat above, or ask the agent to.'));
    host.replaceChildren(head); return;
  }
  const folders = el('div', 'mem-folders');
  folders.appendChild(el('span', 'field-label', `Folders (${p.folders.length})`));
  for (const f of p.folders) { const row = el('div', 'wd'); row.insertAdjacentHTML('beforeend', icon('folder')); const path = el('span', 'p', f); path.title = f; row.appendChild(path); folders.appendChild(row); }
  const edit = el('button', 'btn sm ghost', p.folders.length ? 'Change in the Tools tab' : 'Add a folder in the Tools tab'); edit.type = 'button';
  edit.onclick = () => showPanelTab('tools');
  folders.appendChild(edit);
  head.appendChild(folders);
  const box = el('div', 'mem-file');
  host.replaceChildren(head, box);
  try {
    const file = await loadMemoryFile(p.id);
    if (seq !== M.seq) return;
    memoryFileBox(box, p.id, file, 'The memory of this project is empty. The agent fills it with memory_write when it is asked to, or when it finds something a later chat would need.');
  } catch (error) { if (seq === M.seq) box.replaceChildren(el('p', 'usage-note err', errorText(error))); }
}

async function renderGlobalMemory() {
  const host = $('#mem-global'); if (!host) return;
  try {
    const file = await loadMemoryFile('global');
    $('#mem-global-count').textContent = file.exists ? `${fmt(file.tokens)} tok` : '';
    memoryFileBox(host, 'global', file, 'One file for every chat: preferences, contacts, things about you that hold across projects. Nothing of it is sent unless the agent reads it.');
  } catch (error) { host.replaceChildren(el('p', 'usage-note err', errorText(error))); }
}

function renderMemoryFiles() { renderProjectMemory(); renderGlobalMemory(); }

/* ------------------------------------------------------------------ search */
function renderSearchSettings() {
  const host = $('#mem-search-settings'); if (!host || !M.state) return;
  const s = M.state.search;
  host.replaceChildren();
  const row = el('label', 'mem-vectors'), box = el('input'); box.type = 'checkbox'; box.checked = !!s.vectors;
  row.append(box, el('span', '', 'Search by meaning too (embeddings through OpenRouter)'));
  const model = el('input'); model.type = 'text'; model.value = s.embedding_model; model.spellcheck = false;
  model.setAttribute('aria-label', 'Embedding model'); model.className = 'mem-model'; model.disabled = !s.vectors;
  const save = async patch => {
    try { memoryState(await api('/api/memory/search', { method: 'PATCH', body: patch })); renderSearchSettings(); }
    catch (error) { toast(errorText(error), 'err'); renderSearchSettings(); }
  };
  box.onchange = () => save({ vectors: box.checked });
  model.onchange = () => save({ embedding_model: model.value.trim() });
  host.append(row, model);
  host.appendChild(el('p', 'help', !s.vectors ? 'Keywords only: nothing leaves this computer when the memory is searched.'
    : s.key ? 'Each section is sent once to the embedding model when it changes; the vectors are kept on this computer. Keywords are always used as well.'
    : 'No OpenRouter key is saved, so the search uses keywords only.'));
}

async function searchMemory() {
  const q = $('#mem-search').value.trim(), host = $('#mem-results');
  if (!q) { host.replaceChildren(); return; }
  host.replaceChildren(el('p', 'usage-note', 'Searching…'));
  try {
    const r = await api(`/api/memory/search?q=${encodeURIComponent(q)}`);
    host.replaceChildren();
    host.appendChild(el('p', 'hint', `${r.hits.length} of ${r.sections} sections · ${r.mode}${r.why ? ' (' + r.why + ')' : ''}`));
    for (const h of r.hits) {
      const item = el('div', 'mem-hit');
      item.appendChild(el('div', 'mem-hit-title', `${h.file}${h.section ? ': ' + h.section : ''}`));
      if (h.description) item.appendChild(el('p', 'mem-desc', h.description));
      if (h.snippet) item.appendChild(el('pre', 'mem-snippet', h.snippet));
      host.appendChild(item);
    }
  } catch (error) { host.replaceChildren(el('p', 'usage-note err', errorText(error))); }
}

/* -------------------------------------------------------------------- tab */
async function refreshMemory() {
  fillNotes();
  try { memoryState(await api('/api/memory')); }
  catch (error) { toast(`Could not load the memory: ${errorText(error)}`, 'err'); return; }
  M.files.clear();
  renderChats(); renderMemoryFiles(); renderSearchSettings();
}

function initMemory() {
  try { S.foldedProjects = new Set(JSON.parse(store.get('ctx.projectfolds') || '[]')); } catch (_) { S.foldedProjects = new Set(); }
  const box = $('#f-sys');
  box.addEventListener('input', () => {
    M.notesDirty = box.value !== savedNotes();
    notesState(M.notesDirty ? (M.notesTheirs ? 'The agent changed the notes. Discard shows its version; Save replaces it with yours.' : 'Not saved yet') : '', M.notesDirty ? 'pending' : '');
    notesButtons();
  });
  box.addEventListener('keydown', ev => { if (ev.key === 's' && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); saveNotes(); } });
  $('#btn-newproject').onclick = () => newProject();
  $('#btn-notes-save').onclick = saveNotes;
  $('#btn-notes-discard').onclick = () => fillNotes(true);
  $('#mem-search').addEventListener('keydown', ev => { if (ev.key === 'Enter') { ev.preventDefault(); searchMemory(); } });
  $('#mem-search').addEventListener('search', () => { if (!$('#mem-search').value) $('#mem-results').replaceChildren(); });
  // The chat (and its settings) loaded or switched.
  window.addEventListener('pi:chat-loaded', () => {
    fillNotes();
    if (activePanelTab() === 'memory') { M.files.clear(); renderMemoryFiles(); }
  });
  notesButtons();
}
