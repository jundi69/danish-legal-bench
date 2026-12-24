"""The verifiers wrapper, as far as it can be checked without running the library: do the classes build against the
installed version, do tasks load, and do the scoring methods return what the plain scoring does.

verifiers imports Unix-only modules, so on Windows these are stood in for by empty ones. That is enough to define
classes and call scoring; it is not a run of the library. Skipped where verifiers is not installed.
"""
import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

pytest.importorskip('verifiers')
if sys.platform == 'win32':
    for name in ('fcntl', 'termios', 'pty', 'tty', 'pwd', 'grp', 'resource'):
        sys.modules.setdefault(name, types.ModuleType(name))

from danish_tax_rulings.vf_taskset import RulingData, RulingsConfig, RulingsTaskset, RulingTask  # noqa: E402
from danish_tax_rulings.vf_tools import LawToolset, LookupState  # noqa: E402


def task(answer='ja'):
    return RulingTask(RulingData(id='x-1', prompt='Spørgsmål', system_prompt='Du er jurist.', answer=answer,
                                 decided='2021-06-01', listed=[['momsloven', '13'], ['momsloven', '37']]))


def test_toolset_is_offered_in_the_lookup_track_only():
    assert [type(t) for t in RulingsTaskset.toolsets(RulingsConfig(track='lookup'))] == [LawToolset]
    assert RulingsTaskset.toolsets(RulingsConfig(track='rules')) == []


def test_reward_and_metrics_match_the_plain_scoring(col, monkeypatch):
    monkeypatch.setattr('danish_tax_rulings.vf_taskset._collection', lambda: col)  # the test collection, so no statutes need fetching
    trace = SimpleNamespace(last_reply='Efter momslovens § 13 er svaret klart.\nSvar: Ja',
                            state=LookupState(date='2021-06-01', shown=[['momsloven', '13']], read=[['momsloven', '13']], calls=3, failed=1))
    t = task()
    assert asyncio.run(t.correct(trace)) == 1.0
    assert asyncio.run(t.lookup(trace)) == {'answered': 1.0, 'found': 0.5, 'all_found': 0.0, 'read': 0.5, 'cited_recall': 0.5,
                                            'cited_precision': 1.0, 'cited': 1, 'tool_calls': 3.0, 'failed_calls': 1.0}
    assert asyncio.run(task('nej').correct(trace)) == 0.0


def test_gold_check_and_date_setup():
    t, trace = task(), SimpleNamespace(state=LookupState())
    assert asyncio.run(t.validate(None)) is True
    asyncio.run(t.setup(trace))
    assert trace.state.date == '2021-06-01'


def test_the_model_reads_the_same_tool_descriptions_as_under_run_py():
    from mcp.server.mcpserver import MCPServer

    from danish_tax_rulings.task import TOOLS
    mcp = MCPServer('test')
    RulingsTaskset.toolsets(RulingsConfig(track='lookup'))[0].register(mcp)
    sent = {f'law_{t.name}': t for t in asyncio.run(mcp.list_tools())}
    for tool in (t['function'] for t in TOOLS):
        ours, theirs = tool['parameters'], sent[tool['name']].input_schema
        assert sent[tool['name']].description == tool['description'] and theirs['required'] == ours['required']
        assert {k: (v['type'], v['description']) for k, v in theirs['properties'].items()} == {k: (v['type'], v['description']) for k, v in ours['properties'].items()}
