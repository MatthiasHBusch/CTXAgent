"""Memory: session notes, project memory files, the global file, projects and their folders.

* A memory file has levels of detail: every section starts with a description and then
  splits into subsections or holds the details. The agent changes one section at a time;
  the rest of the file keeps its text. The version before each change is kept.
* Search runs by keywords and, when embeddings are available, by vectors; a section's
  vector is requested once per change of its text. Without a key it says so and uses keywords.
* Nothing of a memory file is in the system prompt: only the project's name, the folders
  and the session notes.
* Session notes are the chat's system prompt addition, written by compact_context
  (add_notes, drop_notes) and by the user; a call that cannot be carried out changes nothing.
* A project owns its folders: its chats work in them, and a folder change made in one chat
  is the project's. A chat without a project can have no folder and get an empty one.

Run:  python -m tests.test_memory
"""
import asyncio
import json
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctxagent import agent, config, defaults, memory, memory_search, session_notes, store, tools
from ctxagent.agent import AgentSession, build_system_prompt
from ctxagent.config import CompactionConfig, SessionConfig
from ctxagent.segments import Conversation, K_ASSISTANT, K_TOOL_CALL, K_TOOL_RESULT, K_USER
from tests.test_settings import Isolated

ROOT = Path(__file__).resolve().parent.parent
DESCRIPTION = 'A local agent whose context is managed by the model itself.'


def run(coro):
    return asyncio.run(coro)


async def fake_embedder(texts, model, policy='eu_us'):
    """Bag-of-words vectors: texts that share words are similar. Counts what was asked."""
    fake_embedder.calls.append(list(texts))
    vocabulary = ['compaction', 'summary', 'installer', 'release', 'folder', 'answers', 'short']
    out = []
    for text in texts:
        v = [float(memory_search.words(text).count(w)) for w in vocabulary]
        if text.startswith('how does the history shrink'):
            v = [1.0, 1.0, 0, 0, 0, 0, 0]              # meaning without a shared word
        out.append(memory_search._unit(v or [0.0]))
    return out, {'prompt_tokens': 7 * len(texts), 'completion_tokens': 0, 'cost': 0.0001}


class Case(Isolated):
    def setUp(self):
        super().setUp()
        fake_embedder.calls = []

    def project(self, name='CTXAgent', folders=None):
        p = memory.create_project(name, DESCRIPTION, folders or [])
        memory.write(p['id'], 'Architecture', description='How the parts fit together.')
        memory.write(p['id'], 'Architecture > Compaction engine',
                     description='Tiers that shrink the history. It runs after every turn.',
                     details='- deep compaction at 90 %\n- the summary is written by the model')
        memory.write(p['id'], 'Releases', description='Which versions exist and where the installers are.',
                     details='0.4.1 was published on 2026-12-16.')
        return p['id']

    def session(self, **cfg):
        cfg.setdefault('compaction', CompactionConfig(rewrite_policy='agent', deep_enabled=False,
                                                      cache_keepalive=False))
        cid = store.create_chat('chat', SessionConfig(**cfg).to_dict())
        s = agent.get_session(cid)
        self.addCleanup(agent.drop_session, cid)
        return s

    def tool(self, s, tool_name, **args):
        return run(s._exec_known_tool(tool_name, args))


class MemoryFiles(Case):
    def test_a_file_has_levels_of_detail(self):
        pid = self.project()
        text = memory.read_text(pid)
        self.assertTrue(text.startswith('# CTXAgent\n\n' + DESCRIPTION + '\n\n## Architecture\n'))
        self.assertIn('### Compaction engine\n\nTiers that shrink the history.', text)
        top = memory.read(pid)
        self.assertIn(DESCRIPTION, top)
        self.assertIn('- Architecture: How the parts fit together. [1 subsection,', top)
        self.assertIn('  - Compaction engine: Tiers that shrink the history. [', top)
        self.assertNotIn('deep compaction at 90', top)               # details come with the section
        self.assertNotIn('  - Compaction engine', memory.read(pid, depth=1))
        part = memory.read(pid, 'architecture > compaction engine')
        self.assertIn('Section: Architecture > Compaction engine', part)
        self.assertIn('- deep compaction at 90 %', part)
        self.assertEqual(memory.read(pid, 'Compaction engine'), part)   # a unique title is enough
        self.assertIn('### Compaction engine', memory.read(pid, 'Architecture', full=True))
        info = memory.info(pid)
        self.assertEqual((info['sections'], info['description']), (3, DESCRIPTION))
        self.assertEqual([n['title'] for n in info['outline']], ['Architecture', 'Releases'])

    def test_a_section_needs_a_description_and_a_parent(self):
        pid = self.project()
        before = memory.read_text(pid)
        for args, word in ((dict(section='Benchmark'), 'needs a description'),
                           (dict(section='Missing > Child', description='x'), "no section 'Missing'"),
                           (dict(section='Releases', details='# A heading'), 'contain a heading'),
                           (dict(section='Releases', details='```\nopen'), 'code fence'),
                           (dict(section='Releases'), 'nothing to change'),
                           (dict(section='A > B', description='x' * 2000), "no section 'A'")):
            with self.assertRaises(memory.MemoryProblem) as raised:
                memory.write(pid, **args)
            self.assertIn(word, str(raised.exception))
        self.assertEqual(memory.read_text(pid), before)
        with self.assertRaises(memory.MemoryProblem):
            memory.delete(pid, '')

    def test_a_change_touches_one_section(self):
        pid = self.project()
        # The user formats a part in their own way; a code block holds a line that looks like a heading.
        mine = memory.read_text(pid).replace(
            '0.4.1 was published on 2026-12-16.',
            '| version | date |\n|---|---|\n| 0.4.1 | 2026-12-16 |\n\n```sh\n# not a heading\nbuild.ps1\n```')
        memory.write_text(pid, mine, by='user')
        rep = memory.write(pid, 'Compaction engine', details='- the curate hint comes every 20 answers', append=True)
        self.assertEqual((rep['action'], rep['section']), ('updated', 'Architecture > Compaction engine'))
        text = memory.read_text(pid)
        self.assertIn('| 0.4.1 | 2026-12-16 |\n\n```sh\n# not a heading\nbuild.ps1\n```', text)
        self.assertIn('- the summary is written by the model\n\n- the curate hint comes every 20 answers', text)
        self.assertEqual(memory.info(pid)['sections'], 3)             # the fenced line is no section
        memory.write(pid, 'Releases', description='Versions and installers.', new_title='Versions')
        self.assertIn('## Versions\n\nVersions and installers.\n\n| version', memory.read_text(pid))
        gone = memory.delete(pid, 'Architecture')
        self.assertEqual(gone['sections_removed'], 2)
        self.assertNotIn('Compaction engine', memory.read_text(pid))
        self.assertIn('## Versions', memory.read_text(pid))
        history = sorted((memory.root() / 'history' / pid).glob('*.md'))
        self.assertGreaterEqual(len(history), 6)
        self.assertTrue(any(p.name.endswith('-user.md') for p in history))
        self.assertIn('Compaction engine', history[-1].read_text(encoding='utf-8'))   # before the delete

    def test_the_global_file_and_projects(self):
        self.assertEqual(memory.read(memory.GLOBAL), 'The global memory is empty.')
        memory.write(memory.GLOBAL, 'Preferences', description='How the user likes answers.', details='Short.')
        self.assertTrue(memory.read_text(memory.GLOBAL).startswith('# Global memory\n\n## Preferences\n'))
        pid = self.project('My Project: v2', ['C:/a', 'C:/a', 'C:/b'])
        self.assertEqual(pid, 'my-project-v2')
        self.assertEqual(memory.project_folders(pid), ['C:/a', 'C:/b'])
        self.assertEqual(memory.find_project('  my project:  V2 '), pid)
        with self.assertRaises(memory.MemoryProblem):
            memory.create_project('my project: v2')
        memory.update_project(pid, name='Renamed', folders=['C:/c'])
        self.assertTrue(memory.read_text(pid).startswith('# Renamed\n'))
        self.assertEqual((memory.project_name(pid), memory.project_folders(pid)), ('Renamed', ['C:/c']))
        memory.delete_project(pid)
        self.assertIsNone(memory.project_folders(pid))
        self.assertEqual(len(list((memory.root() / 'trash').glob('my-project-v2-*.md'))), 1)
        for bad in ('Global', '../x', 'a' * 60):
            with self.assertRaises(memory.MemoryProblem):
                memory.path_of(bad)


class Search(Case):
    def test_keywords_alone_without_a_key(self):
        pid = self.project()
        result = run(memory_search.search('installers', [memory.GLOBAL, pid]))
        self.assertEqual((result['mode'], result['why']), ('keywords', 'no OpenRouter key is saved'))
        self.assertEqual([h['section'] for h in result['hits']], ['Releases'])
        text = memory_search.render(result, 'installers')
        self.assertIn('project "CTXAgent": Releases', text)
        self.assertIn('vectors not used: no OpenRouter key is saved', text)
        # Words like "how" and "are" are not what a question is about.
        asked = run(memory_search.search('how are the installers made', [memory.GLOBAL, pid]))
        self.assertEqual([h['section'] for h in asked['hits']], ['Releases'])
        self.assertEqual(memory_search.query_terms('how is it'), {'how', 'is', 'it'})
        self.assertIn('No section matches', memory_search.render(
            run(memory_search.search('zebra', [pid])), 'zebra'))
        with self.assertRaises(ValueError):
            run(memory_search.search('  ', [pid]))

    def test_vectors_find_meaning_and_are_requested_once(self):
        pid = self.project()
        booked = []

        async def account(usage, model):
            booked.append((usage['prompt_tokens'], model))

        first = run(memory_search.search('how does the history shrink ', [pid], embedder=fake_embedder,
                                         account=account))
        self.assertEqual((first['mode'], first['model']), ('keywords + vectors', memory_search.DEFAULT_MODEL))
        self.assertEqual(first['hits'][0]['section'], 'Architecture > Compaction engine')
        self.assertEqual(len(fake_embedder.calls[0]), 4 + 1)            # four sections and the query
        self.assertEqual(booked, [(35, memory_search.DEFAULT_MODEL)])
        run(memory_search.search('installer release', [pid], embedder=fake_embedder))
        self.assertEqual(fake_embedder.calls[1], ['installer release'])  # the sections come from the cache
        memory.write(pid, 'Releases', details='The installer is built by build.ps1.')
        run(memory_search.search('installer release', [pid], embedder=fake_embedder))
        self.assertEqual(len(fake_embedder.calls[2]), 2)                 # the changed section and the query
        memory_search.save_settings({'vectors': False})
        off = run(memory_search.search('installer', [pid], embedder=fake_embedder))
        self.assertEqual((off['mode'], off['why']), ('keywords', 'vector search is switched off'))
        self.assertEqual(len(fake_embedder.calls), 3)

    def test_a_failed_request_falls_back_to_keywords(self):
        pid = self.project()

        async def broken(texts, model, policy='eu_us'):
            raise memory_search.Unavailable('the embeddings request for m failed: HTTP 402')

        result = run(memory_search.search('installers', [pid], embedder=broken))
        self.assertEqual(result['mode'], 'keywords')
        self.assertIn('HTTP 402', result['why'])
        self.assertEqual([h['section'] for h in result['hits']], ['Releases'])


class SessionNotes(Case):
    def test_adding_and_dropping_lines(self):
        text, rep = session_notes.change('House style: British English', ['  Tests run with\n pytest -q ', '- uses uv'])
        self.assertEqual(text, 'House style: British English\n- Tests run with pytest -q\n- uses uv')
        self.assertEqual((rep['added'], rep['notes'], rep['changed']), (['Tests run with pytest -q', 'uses uv'], 3, True))
        text, rep = session_notes.change(text, ['uses uv'], ['house style', 'Tests run'])
        self.assertEqual(text, '- uses uv')
        self.assertEqual(rep['already_there'], ['uses uv'])
        for drop, word in ((['nothing like it'], 'no note'), (['note'], 'fits 2 notes')):
            same, rep = session_notes.change('- note one\n- note two', ['new'], drop)
            self.assertEqual(same, '- note one\n- note two')
            self.assertIn(word, rep['problems'][0])
            self.assertEqual((rep['added'], rep['changed']), ([], False))
        same, rep = session_notes.change('', ['x' * 700])
        self.assertIn('limit 600', rep['problems'][0])

    def test_the_prompt_carries_notes_and_the_project_name_but_no_memory(self):
        pid = self.project(folders=['C:/work'])
        cfg = SessionConfig(workdirs=['C:/work'], project=pid, system_prompt='- answers in German')
        prompt = build_system_prompt(cfg)
        tail = prompt.split('## Session\n', 1)[1]
        self.assertEqual(tail, 'Working directories for this chat:\n  - C:/work\n'
                               'Project of this chat: CTXAgent\n\nSession notes:\n- answers in German')
        self.assertNotIn(DESCRIPTION, prompt)
        self.assertNotIn('Compaction engine', prompt)
        self.assertTrue(build_system_prompt(SessionConfig()).endswith('Working directories for this chat:\n  (none)'))
        self.assertIn('memory_read shows a file', prompt)
        self.assertIn('compact_context\nwrites them (add_notes, drop_notes)', prompt)

    def session_with_history(self):
        s = self.session(workdirs=[str(self.root)], system_prompt='House style: short')
        c = s.conv
        c.new('user', K_USER, 'build it')
        c.new('assistant', K_TOOL_CALL, 'Building.', tool_calls=[{'id': 'c1', 'type': 'function', 'function': {
            'name': 'run_command', 'arguments': '{}'}}])
        c.new('tool', K_TOOL_RESULT, 'log line\n' * 3000, tool_call_id='c1', tool_name='run_command')
        c.new('assistant', K_ASSISTANT, 'Built.')
        c.new('user', K_USER, 'next topic')
        c.new('assistant', K_TOOL_CALL, '', tool_calls=[{'id': 'c2', 'type': 'function', 'function': {
            'name': 'compact_context', 'arguments': '{}'}}])
        return s

    def test_compact_context_keeps_the_notes(self):
        s = self.session_with_history()
        before = len(s.conv.segments)
        # Notes alone: the history stays, the result names the cache cost.
        r = s._compact_context_tool(add_notes=['The build runs with make'])
        self.assertFalse(r.error)
        self.assertEqual(len(s.conv.segments), before)
        self.assertEqual(s.cfg.system_prompt, 'House style: short\n- The build runs with make')
        self.assertTrue(s.system_text().endswith('Session notes:\nHouse style: short\n- The build runs with make'))
        self.assertIn('writes the whole history to the cache again', r.text)
        self.assertTrue(s.__dict__.pop('_config_changed'))
        self.assertEqual(store.get_chat(s.chat_id)['config']['system_prompt'], s.cfg.system_prompt)
        # A summary and notes in one call.
        r = s._compact_context_tool(summary='Built the thing with make.', add_notes=['Docs are next'],
                                    drop_notes=['The build runs'])
        self.assertFalse(r.error, r.text)
        self.assertLess(len(s.conv.segments), before)
        self.assertEqual(s.cfg.system_prompt, 'House style: short\n- Docs are next')
        self.assertIn('"dropped": [\n  "- The build runs with make"', r.text)
        self.assertNotIn('"cache"', r.text)

    def test_a_call_that_cannot_be_carried_out_changes_nothing(self):
        s = self.session_with_history()
        before = len(s.conv.segments)
        r = s._compact_context_tool(summary='Built it.', drop_notes=['no such note'])
        self.assertTrue(r.error)
        self.assertIn('nothing changed', r.text)
        r = s._compact_context_tool(summary='x' * 200_000, add_notes=['a note'])
        self.assertTrue(r.error)
        self.assertIn('the session notes were not changed either', r.text)
        self.assertEqual((len(s.conv.segments), s.cfg.system_prompt), (before, 'House style: short'))
        self.assertTrue(s._compact_context_tool().error)                 # no summary, no notes

    def test_a_note_also_reaches_settings_that_wait_for_the_next_request(self):
        s = self.session_with_history()
        s.turn_running = True
        s.set_config(replace(s.cfg, system_prompt='House style: long', temperature=0.2))
        s._compact_context_tool(add_notes=['Docs are next'])
        self.assertEqual(s.cfg.system_prompt, 'House style: short\n- Docs are next')
        self.assertEqual(s.pending_config.system_prompt, 'House style: long\n- Docs are next')
        self.assertEqual(s.pending_config.temperature, 0.2)

    def test_the_tool_definition(self):
        spec = tools.REGISTRY['compact_context']
        self.assertEqual(spec.parameters['required'], [])
        self.assertEqual(set(spec.parameters['properties']), {'summary', 'until', 'add_notes', 'drop_notes'})


class AgentTools(Case):
    def test_reading_searching_and_writing(self):
        pid = self.project()
        other = memory.create_project('Other', 'Another project.')['id']
        s = self.session(project=pid)
        self.assertIn('- Releases: Which versions exist', self.tool(s, 'memory_read').text)
        self.assertIn('Another project.', self.tool(s, 'memory_read', file='other').text)
        found = self.tool(s, 'memory_search', query='installers')
        self.assertIn('project "CTXAgent": Releases', found.text)
        r = self.tool(s, 'memory_write', section='Benchmark', description='How the harnesses are compared.')
        self.assertFalse(r.error, r.text)
        self.assertIn('"action": "created"', r.text)
        r = self.tool(s, 'memory_write', section='Prefs', description='x', file='Other')
        self.assertTrue(r.error)
        self.assertIn('not change it', r.text)
        self.assertEqual(memory.info(other)['sections'], 0)
        self.assertFalse(self.tool(s, 'memory_write', section='Contacts', description='People.', file='global').error)
        self.assertFalse(self.tool(s, 'memory_delete', section='Benchmark').error)
        self.assertTrue(self.tool(s, 'memory_delete', section='Benchmark').error)
        listing = self.tool(s, 'memory_projects').text
        self.assertIn('This chat is in project "CTXAgent".', listing)
        self.assertIn('- CTXAgent (this chat): ' + DESCRIPTION, listing)
        self.assertIn('- Other: Another project.', listing)

    def test_a_chat_without_a_project(self):
        s = self.session()
        r = self.tool(s, 'memory_read')
        self.assertTrue(r.error)
        self.assertIn('This chat is in no project', r.text)
        self.assertFalse(self.tool(s, 'memory_read', file='global').error)
        self.assertIn('This chat is in no project.', self.tool(s, 'memory_projects').text)

    def test_the_agent_puts_its_chat_into_a_project(self):
        work = str(self.root / 'work'); os.mkdir(work)
        s = self.session(workdirs=[work])
        r = self.tool(s, 'project_assign', name='Thesis')
        self.assertTrue(r.error)
        self.assertIn('needs a description', r.text)
        r = self.tool(s, 'project_assign', name='Thesis', description='The doctoral thesis.')
        self.assertIn('Created project "Thesis"', r.text)
        pid = memory.find_project('thesis')
        self.assertEqual((s.cfg.project, memory.project_folders(pid)), (pid, [work]))
        self.assertIn('Project of this chat: Thesis', s.system_text())
        self.assertTrue(s.__dict__.get('_config_changed'))
        # Another chat joins the project and works in its folders.
        t = self.session(workdirs=['C:/elsewhere'])
        self.assertIn('This chat is now in project "Thesis"', self.tool(t, 'project_assign', name='thesis').text)
        self.assertEqual(t.cfg.workdirs, [work])
        self.assertIn('left project "Thesis"', self.tool(t, 'project_assign', name='none').text)
        self.assertEqual((t.cfg.project, t.cfg.workdirs), ('', [work]))

    def test_an_empty_folder_on_request(self):
        s = self.session()
        self.assertEqual(s.cfg.workdirs, [])
        r = self.tool(s, 'workspace_folder')
        self.assertFalse(r.error, r.text)
        folder = Path(s.cfg.workdirs[0])
        self.assertTrue(folder.is_dir() and not any(folder.iterdir()))
        self.assertEqual(folder.parent, self.root / 'workspaces')
        self.assertIn(str(folder), s.system_text())
        self.assertIn('Nothing created', self.tool(s, 'workspace_folder').text)
        self.assertEqual(len(list((self.root / 'workspaces').iterdir())), 1)
        # A project without folders gets the folder itself.
        pid = memory.create_project('Empty', 'No folders yet.')['id']
        t = self.session(project=pid)
        self.tool(t, 'workspace_folder')
        self.assertEqual(memory.project_folders(pid), t.cfg.workdirs)
        self.assertEqual(len(t.cfg.workdirs), 1)

    def test_the_tools_are_on_in_a_new_chat_and_readable_for_a_read_only_child(self):
        from ctxagent import delegation
        from ctxagent.memory_tools import MEMORY_TOOLS
        self.assertTrue(set(MEMORY_TOOLS) <= set(tools.DEFAULT_TOOLS))
        self.assertEqual({t['group'] for t in tools.catalogue() if t['name'] in MEMORY_TOOLS}, {'memory'})
        self.assertEqual([n for n in MEMORY_TOOLS if delegation.read_only_name(n)],
                         ['memory_read', 'memory_search', 'memory_projects'])


class ProjectsAndFolders(Case):
    def test_a_chat_works_in_its_projects_folders(self):
        pid = self.project(folders=['C:/one'])
        s = self.session(project=pid, workdirs=['C:/old'])
        self.assertEqual(s.cfg.workdirs, ['C:/one'])
        memory.update_project(pid, folders=['C:/one', 'C:/two'])
        s._sync_system()
        self.assertIn('  - C:/one\n  - C:/two\nProject of this chat: CTXAgent', s.system_text())
        memory.delete_project(pid)
        s._sync_system()
        self.assertEqual((s.cfg.project, s.cfg.workdirs), ('', ['C:/one', 'C:/two']))
        self.assertNotIn('Project of this chat', s.system_text())

    def test_the_routes(self):
        api = self.client()
        made = api.post('/api/memory/projects', json={'name': 'Paper', 'description': 'The arXiv paper.',
                                                      'folders': ['C:/paper']}).json()
        pid = made['project']['id']
        self.assertEqual(api.post('/api/memory/projects', json={'name': 'paper'}).status_code, 422)
        # A chat started in the project works in its folders; one started beside it does not.
        inside = api.post('/api/chats', json={'project': pid}).json()['id']
        self.addCleanup(agent.drop_session, inside)
        cfg = api.get(f'/api/chats/{inside}').json()['config']
        self.assertEqual((cfg['project'], cfg['workdirs']), (pid, ['C:/paper']))
        self.assertEqual(api.post('/api/chats', json={'project': 'nope'}).status_code, 404)
        api.patch(f'/api/chats/{inside}/config', json={'config': {'system_prompt': '- a note'}})
        beside = api.post('/api/chats', json={'source_chat': inside}).json()['id']
        self.addCleanup(agent.drop_session, beside)
        cfg = api.get(f'/api/chats/{beside}').json()['config']
        self.assertEqual((cfg['project'], cfg['workdirs'], cfg['system_prompt']), ('', [], ''))
        rows = {c['id']: c['project'] for c in api.get('/api/chats').json()}
        self.assertEqual((rows[inside], rows[beside]), (pid, ''))
        state = api.get('/api/memory').json()
        self.assertEqual([(p['name'], p['chats']) for p in state['projects']], [('Paper', 1)])
        self.assertEqual(state['search'], {'vectors': True, 'embedding_model': memory_search.DEFAULT_MODEL, 'key': False})
        # A folder change in a chat of the project is the project's.
        r = api.patch(f'/api/chats/{inside}/config', json={'config': {'workdirs': ['C:/paper', 'C:/figures']}}).json()
        self.assertEqual(r['config']['workdirs'], ['C:/paper', 'C:/figures'])
        self.assertEqual(memory.project_folders(pid), ['C:/paper', 'C:/figures'])
        # Moving a chat in and out.
        r = api.post(f'/api/chats/{beside}/project', json={'project': pid}).json()
        self.assertEqual((r['config']['project'], r['config']['workdirs']), (pid, ['C:/paper', 'C:/figures']))
        self.assertIn('Project of this chat: Paper', r['system'])
        r = api.post(f'/api/chats/{beside}/project', json={'project': ''}).json()
        self.assertEqual((r['config']['project'], r['config']['workdirs']), ('', ['C:/paper', 'C:/figures']))
        self.assertEqual(api.post(f'/api/chats/{beside}/project', json={'project': 'nope'}).status_code, 404)
        # The file: read, saved by the user, searched.
        doc = api.get(f'/api/memory/files/{pid}').json()
        self.assertTrue(doc['text'].startswith('# Paper\n\nThe arXiv paper.'))
        saved = api.put(f'/api/memory/files/{pid}', json={'text': doc['text'] + '\n## Figures\n\nWhere they come from.\n'}).json()
        self.assertEqual([n['title'] for n in saved['outline']], ['Figures'])
        self.assertEqual(api.get('/api/memory/files/nope').status_code, 404)
        hits = api.get('/api/memory/search', params={'q': 'figures'}).json()
        self.assertEqual((hits['mode'], hits['hits'][0]['section']), ('keywords', 'Figures'))
        self.assertFalse(api.patch('/api/memory/search', json={'vectors': False}).json()['search']['vectors'])
        # A new project from a chat takes the chat's folders; deleting one frees its chats.
        made = api.post('/api/memory/projects', json={'name': 'Second', 'chat': beside}).json()
        self.assertEqual(made['project']['folders'], ['C:/paper', 'C:/figures'])
        self.assertEqual(made['chat']['config']['project'], made['project']['id'])
        api.patch(f"/api/memory/projects/{pid}", json={'name': 'Paper v2'})
        self.assertIn('Project of this chat: Paper v2', agent.get_session(inside).system_text())
        self.assertEqual(api.delete(f'/api/memory/projects/{pid}').status_code, 200)
        self.assertEqual(agent.get_session(inside).cfg.project, '')
        self.assertEqual({c['id']: c['project'] for c in api.get('/api/chats').json()}[inside], '')

    def test_defaults_do_not_take_a_chats_notes_or_project(self):
        pid = self.project(folders=['C:/one'])
        store.set_setting(defaults.KEY, SessionConfig(system_prompt='House style', workdirs=['C:/home']).to_dict())
        saved = defaults.save(SessionConfig(system_prompt='- a session note', project=pid, workdirs=['C:/one'],
                                            temperature=0.3).to_dict())
        self.assertEqual((saved['system_prompt'], saved['project'], saved['workdirs'], saved['temperature']),
                         ('House style', '', ['C:/home'], 0.3))


class SavedDefaults(Case):
    def test_saved_new_chat_settings_get_the_memory_tools_once(self):
        from ctxagent import memory_tools
        old = SessionConfig(enabled_tools=['read_file', 'run_command']).to_dict()
        store.set_setting(defaults.KEY, old)
        memory_tools.introduce()
        tools_now = store.get_setting(defaults.KEY)['enabled_tools']
        self.assertEqual(tools_now, ['read_file', 'run_command'] + memory_tools.MEMORY_TOOLS)
        # The user switches one off again: it stays off.
        store.set_setting(defaults.KEY, {**old, 'enabled_tools': ['read_file']})
        memory_tools.introduce()
        self.assertEqual(store.get_setting(defaults.KEY)['enabled_tools'], ['read_file'])


class MemoryTab(unittest.TestCase):
    def test_the_tab_the_notes_field_and_the_project_groups(self):
        html = (ROOT / 'web' / 'index.html').read_text(encoding='utf-8')
        app = (ROOT / 'web' / 'app.js').read_text(encoding='utf-8')
        mem = (ROOT / 'web' / 'memory.js').read_text(encoding='utf-8')
        css = (ROOT / 'web' / 'styles.css').read_text(encoding='utf-8')
        self.assertIn('data-tab="memory" id="tab-memory"', html)
        self.assertNotIn('System prompt additions', html)
        pane = html.split('id="pane-memory"', 1)[1].split('<!-- MODEL & CHAT SETTINGS -->', 1)[0]
        for part in ('Session notes', 'id="f-sys"', 'id="btn-notes-save"', 'invalidates the provider',
                     'Project memory', 'Global memory', 'id="mem-search"'):
            self.assertIn(part, pane)
        self.assertLess(pane.index('Session notes'), pane.index('Project memory'))
        self.assertLess(pane.index('Project memory'), pane.index('Global memory'))
        # memory.js only defines functions, so it loads before the script that calls them.
        self.assertLess(html.index('/static/memory.js'), html.index('/static/app.js'))
        # The notes are saved by their button, not with the settings that save on change.
        self.assertNotIn("'#f-sys'", app)
        self.assertNotIn('system_prompt: $', app)
        self.assertIn("r = await patchCfg({ system_prompt: text });", mem)
        self.assertIn("else if (name === 'memory') refreshMemory();", app)
        self.assertIn('memoryConfigApplied(ev);', app)
        # Chats are grouped by project; a chat can be dragged onto one.
        self.assertIn('for (const c of roots) (grouped.get(c.project) || loose).push(c);', app)
        self.assertIn("if (typeof project === 'string' && project) body.project = project;", app)
        self.assertIn("function projectGroup(list, p, chats,", mem)
        self.assertIn("chatDropTarget(group, p.id);", mem)
        self.assertIn('.proj-head {', css)
        self.assertIn('.mem-node {', css)


if __name__ == '__main__':
    unittest.main()
