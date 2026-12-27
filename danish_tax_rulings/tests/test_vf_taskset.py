"""The verifiers wrapper, as far as it can be checked without running the library: do the classes build against the
installed version, do tasks load, and do the scoring methods return what the plain scoring does.

verifiers imports Unix-only modules, so on Windows these are stood in for by empty ones. That is enough to define
classes and call scoring; it is not a run of the library. Skipped where verifiers is not installed.

The last call is checked further: the harness's program runs in this process against the library's own interception
server and a stand-in model server, and must send that server what run.py sends it. Not covered: the program as a
separate process, and the tool server.
"""
import asyncio
import json
import sys
import types
from types import SimpleNamespace

import pytest

pytest.importorskip('verifiers')
if sys.platform == 'win32':
    for name in ('fcntl', 'termios', 'pty', 'tty', 'pwd', 'grp', 'resource'):
        sys.modules.setdefault(name, types.ModuleType(name))

from danish_tax_rulings import run  # noqa: E402
from danish_tax_rulings.task import LAST_CALL, MAX_TURNS, TOOLS, messages  # noqa: E402
from danish_tax_rulings.vf_taskset import PROGRAM, RulingData, RulingsConfig, RulingsTaskset, RulingTask  # noqa: E402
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


ITEM = {'id': 'x-1', 'authority': 'Skatterådet', 'context': 'Sagen.', 'question': 'Er det fritaget?', 'case_decided': '2021-06-01',
        'outcome_class': 'ja', 'rules': ''}


async def model_server(asked, answers_at=None, obeys=True):
    """A stand-in model: two tool calls per turn until turn `answers_at`, or until calls are barred if it `obeys` that."""
    from aiohttp import web

    async def reply(request):
        body = await request.json()
        asked.append(body)
        n = len(asked)
        if n == answers_at or (obeys and body.get('tool_choice') == 'none'):
            message, finish = {'role': 'assistant', 'content': 'Svar: Ja'}, 'stop'
        else:
            calls = [{'index': i, 'id': f'c{n}-{i}', 'type': 'function', 'function': {'name': 'law_search', 'arguments': '{"query": "moms"}'}} for i in (0, 1)]
            message, finish = {'role': 'assistant', 'content': 'Jeg søger.', 'tool_calls': calls}, 'tool_calls'
        out = {'id': f'r{n}', 'created': 1, 'model': 'm', 'usage': {'prompt_tokens': 5, 'completion_tokens': 5, 'total_tokens': 10}}
        if not body.get('stream'):
            return web.json_response({**out, 'object': 'chat.completion', 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}]})
        chunk = {**out, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': message, 'finish_reason': finish}]}
        return web.Response(text=f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n', content_type='text/event-stream')

    app = web.Application()
    app.router.add_post('/v1/chat/completions', reply)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    return runner, f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1'


async def rollout(monkeypatch, tmp_path, max_turns=MAX_TURNS + 1, **model):
    """Run the harness's program on ITEM. Returns the requests the model server got and the finished trace."""
    from verifiers.v1.clients import ModelContext, ModelRoute
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.interception.server import InterceptionServer
    from verifiers.v1.session import RolloutLimits, RolloutSession
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask
    from verifiers.v1.configs.agent import WireAgentConfig

    asked = []
    runner, url = await model_server(asked, **model)
    monkeypatch.setenv('LOCAL_KEY', 'none')
    t = task()
    trace = Trace(task=TraceTask(type='RulingTask', data=t.data), agent=AgentInfo(config=WireAgentConfig()), state=LookupState())
    session = RolloutSession(route=ModelRoute(ModelContext('m', EvalClientConfig(base_url=url, api_key_var='LOCAL_KEY'))),
                             trace=trace, limits=RolloutLimits(max_turns=max_turns), gates_tools=True)
    program = {'__name__': 'program'}
    exec(compile(PROGRAM, 'program', 'exec'), program)

    async def connect(config, stack, reserved):
        return TOOLS, {f['function']['name']: ('law', '') for f in TOOLS}, {}

    async def call(servers, dispatch, name, args):
        return 'Et opslag.'

    program.update(connect_mcp=connect, call_mcp=call)
    system, user = messages(ITEM, 'lookup')
    (tmp_path / 'system').write_text(system['content'], encoding='utf-8')
    (tmp_path / 'first').write_text(json.dumps([user]), encoding='utf-8')
    try:
        async with InterceptionServer() as server, server.acquire(session) as (base, secret, _):
            monkeypatch.setattr(sys, 'argv', ['program', f'--base-url={base}/v1', f'--api-key={secret}', '--model=m', '--mcp-config={"mcpServers": {"law": {}}}',
                                              f'--system-prompt-file={tmp_path / "system"}', f'--initial-messages-file={tmp_path / "first"}',
                                              f'--tool-interception-url={base}/tool'])
            try:
                await program['main']()
            except Exception:
                if trace.stop_condition is None:  # the library, too, accepts a program that dies on a stop
                    raise
    finally:
        await runner.cleanup()
    await t.finalize(trace)
    return asked, trace


def test_the_last_call_is_the_one_run_py_makes(col, monkeypatch, tmp_path):
    async def by_run_py():
        asked = []
        runner, url = await model_server(asked)
        row = await asyncio.to_thread(run.attempt, ITEM, 'lookup', col, url, 'm', {})
        await runner.cleanup()
        return asked, row

    theirs, row = asyncio.run(by_run_py())
    ours, trace = asyncio.run(rollout(monkeypatch, tmp_path))
    assert row['forced'] and len(ours) == len(theirs) == MAX_TURNS + 1
    assert [m['role'] for m in ours[-1]['messages']] == [m['role'] for m in theirs[-1]['messages']]
    assert ours[-1]['messages'][-1] == theirs[-1]['messages'][-1] == {'role': 'user', 'content': LAST_CALL}
    assert ours[-1]['tools'] == theirs[-1]['tools'] == TOOLS
    assert [r.get('tool_choice', 'auto') for r in ours] == [r['tool_choice'] for r in theirs] == ['auto'] * MAX_TURNS + ['none']
    assert trace.last_reply == row['reply'] == 'Svar: Ja'
    assert trace.stop_condition is None and not trace.is_truncated and trace.state.forced
    assert asyncio.run(task().forced(trace)) == 1.0


def test_a_call_in_the_last_reply_is_not_run(monkeypatch, tmp_path):
    """The training client does not pass tool_choice on, so there the model can still ask for a tool."""
    asked, trace = asyncio.run(rollout(monkeypatch, tmp_path, obeys=False))
    assert len(asked) == trace.num_turns == MAX_TURNS + 1
    assert trace.last_reply == 'Jeg søger.' and trace.state.forced and trace.stop_condition is None


def test_no_last_call_after_an_answer_or_under_a_lower_turn_limit(monkeypatch, tmp_path):
    asked, trace = asyncio.run(rollout(monkeypatch, tmp_path, answers_at=MAX_TURNS))
    assert len(asked) == MAX_TURNS and trace.last_reply == 'Svar: Ja' and not trace.state.forced
    asked, trace = asyncio.run(rollout(monkeypatch, tmp_path, max_turns=MAX_TURNS))  # why max-turns must be one higher
    assert len(asked) == MAX_TURNS and trace.stop_condition == 'max_turns' and not trace.state.forced
