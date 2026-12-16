"""The chat view can unfold a compaction: the original messages behind a summary.

* A compaction records which segments its summary replaced; `originals` returns them in
  order, as they were first written (a shortened tool result comes back whole).
* A later compaction replaces the earlier summary; that one is then among the originals and
  unfolds in turn.
* A chat compacted before the record existed gets its originals by position (exact False).
* Nothing changes the conversation.

Run:  python -m tests.test_compacted
"""
import asyncio
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctxagent import agent, compacted, config, server
from ctxagent.compaction import manual
from ctxagent.segments import (Conversation, K_ASSISTANT, K_SUMMARY, K_SYSTEM, K_TOOL_CALL, K_TOOL_RESULT,
                               K_USER, S_MASKED)

ROOT = Path(__file__).resolve().parent.parent
LOG = 'BUILD LOG\n' + 'line\n' * 2000


def batch(c, calls, results, text=''):
    c.new('assistant', K_TOOL_CALL, text, tool_calls=[
        {'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}
        for cid, name, args in calls])
    for (cid, name, _), body in zip(calls, results):
        c.new('tool', K_TOOL_RESULT, body, tool_call_id=cid, tool_name=name)


def chat() -> Conversation:
    c = Conversation()
    c.new('system', K_SYSTEM, 'system prompt')
    c.new('user', K_USER, 'build the thing')
    batch(c, [('c1', 'run_command', {'command': 'make'})], [LOG], 'Building.')
    c.new('assistant', K_ASSISTANT, 'Built it.')
    c.new('user', K_USER, 'now clean up')
    batch(c, [('c2', 'compact_context', {})], [])
    return c


def more(c: Conversation) -> None:
    c.new('assistant', K_ASSISTANT, 'Cleaned up.')
    c.new('user', K_USER, 'and the docs')
    batch(c, [('c3', 'write_file', {'path': 'README.md', 'content': 'docs\n' * 600})], ['wrote README.md'])
    c.new('assistant', K_ASSISTANT, 'Docs written.')
    c.new('user', K_USER, 'thanks, next topic')
    batch(c, [('c4', 'compact_context', {})], [])


def summary_of(c: Conversation):
    return next(s for s in c.segments if s.kind == K_SUMMARY)


class Originals(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = patch.object(config, 'DATA_DIR', Path(tmp.name))
        p.start()
        self.addCleanup(p.stop)

    def test_a_summary_unfolds_to_what_it_replaced(self):
        c = chat()
        before = [s.id for s in c.segments]
        log = next(s for s in c.segments if s.kind == K_TOOL_RESULT)
        log.rewrite(LOG[:4000] + '[cut]', S_MASKED, 'old output')   # an incremental tier shortened it earlier
        manual.compact(c, 't', summary='Handoff: it builds.')
        s = summary_of(c)
        gone = [i for i in before if c.by_id(i) is None]
        self.assertEqual(compacted.info(c, s.id)['count'], len(gone))
        self.assertEqual(compacted.chat_segments(c)[1]['compaction']['count'], len(gone))
        live = [x.to_dict() for x in c.segments]
        data = compacted.originals(c, s.id)
        self.assertTrue(data['exact'])
        self.assertEqual([x['id'] for x in data['segments']], gone)
        self.assertEqual(data['segments'][0]['body'], 'build the thing')
        self.assertEqual(next(x for x in data['segments'] if x['id'] == log.id)['body'], LOG)
        self.assertEqual([x.to_dict() for x in c.segments], live)    # reading changes nothing

    def test_an_earlier_compaction_is_inside_the_later_one(self):
        c = chat()
        manual.compact(c, 't', summary='Handoff one.')
        first = summary_of(c).id
        more(c)
        manual.compact(c, 't', summary='Handoff two.')
        second = summary_of(c).id
        self.assertNotEqual(first, second)
        outer = compacted.originals(c, second)['segments']
        inner = next(x for x in outer if x['kind'] == K_SUMMARY)
        self.assertEqual(inner['id'], first)
        self.assertGreater(inner['compaction']['count'], 0)
        self.assertIn('and the docs', [x['body'] for x in outer])
        self.assertEqual(compacted.originals(c, first)['segments'][0]['body'], 'build the thing')

    def test_an_unrecorded_compaction_gets_its_originals_by_position(self):
        c = chat()
        manual.compact(c, 't', summary='Handoff one.')
        more(c)
        manual.compact(c, 't', summary='Handoff two.')
        del c.compaction_state[compacted.KEY]                    # as a chat from an older version
        s = summary_of(c)
        self.assertEqual(compacted.info(c, s.id), {})
        data = compacted.originals(c, s.id)
        self.assertFalse(data['exact'])
        bodies = [x['body'] for x in data['segments']]
        self.assertEqual(bodies[0], 'build the thing')
        self.assertLess(bodies.index('now clean up'), bodies.index('and the docs'))
        self.assertNotIn(K_SUMMARY, [x['kind'] for x in data['segments']])
        self.assertEqual(data['count'], len([i for i in c.archive]) - 1)       # all but the first summary

    def test_an_unknown_summary(self):
        c = chat()
        manual.compact(c, 't', summary='Handoff.')
        with self.assertRaises(KeyError):
            compacted.originals(c, 'nope')
        with self.assertRaises(KeyError):                         # an archived message is not a compaction
            compacted.originals(c, next(iter(c.archive)))

    def test_the_route(self):
        c = chat()
        manual.compact(c, 't', summary='Handoff.')
        session = types.SimpleNamespace(conv=c)
        from fastapi import HTTPException
        with patch.object(agent, 'get_session', return_value=session):
            data = asyncio.run(server.read_compacted('chat', summary_of(c).id))
            self.assertEqual(data['segments'][0]['body'], 'build the thing')
            with self.assertRaises(HTTPException):
                asyncio.run(server.read_compacted('chat', 'nope'))
        with patch.object(agent, 'get_session', return_value=None):
            with self.assertRaises(HTTPException):
                asyncio.run(server.read_compacted('chat', 'x'))


class ChatView(unittest.TestCase):
    def test_a_compaction_is_a_folded_line_that_loads_its_originals(self):
        js = (ROOT / 'web' / 'app.js').read_text(encoding='utf-8')
        css = (ROOT / 'web' / 'styles.css').read_text(encoding='utf-8')
        self.assertIn("const d = el('details', 'compaction');", js)
        self.assertIn("await api(`/api/chats/${encodeURIComponent(chat)}/compacted/${encodeURIComponent(s.id)}`)", js)
        self.assertIn("renderInto(originals, chat, () => renderSegments(data.segments || []));", js)
        self.assertIn("if (s.kind === 'summary') { pendingCards.clear(); addSummary(s); continue; }", js)
        self.assertIn(".compaction > summary {", css)


if __name__ == '__main__':
    unittest.main()
