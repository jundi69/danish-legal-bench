"""Which attempts become training examples for the warm start, and what such an example holds."""
import json

from danish_tax_rulings.exchanges import example, why_not
from danish_tax_rulings.run import attempt, settings
from danish_tax_rulings.task import TOOLS, messages
from danish_tax_rulings.tests.test_task import ITEM, call, serve


def run(col, script, **kw):
    server, seen = serve(script)
    try:
        return attempt(ITEM, 'lookup', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', settings(seed=2), **kw), seen
    finally:
        server.shutdown()


SEARCH = {'role': 'assistant', 'content': 'Jeg søger først.', 'tool_calls': [call('law_search', query='udlejning fast ejendom')]}
READ = {'role': 'assistant', 'content': '', 'tool_calls': [call('law_read_section', law='momsloven', section='13')]}
YES = {'role': 'assistant', 'content': 'Udlejning er fritaget efter momslovens § 13.\nSvar: Ja'}


def test_a_clean_attempt_is_kept_and_holds_what_the_model_was_sent(col):
    row, seen = run(col, [SEARCH, READ, YES])
    assert why_not(row) is None
    ex = example({**row, 'seed': 2}, ITEM)  # the seed is added where the rows are written
    assert (ex['id'], ex['key'], ex['seed'], ex['tools']) == ('x-1', 'ja', 2, TOOLS)
    assert [m['role'] for m in ex['messages']] == ['system', 'user', 'assistant', 'tool', 'assistant', 'tool', 'assistant']
    assert ex['messages'][:2] == messages(ITEM, 'lookup') == seen[0]['messages']
    # What the model saw before its last turn is the example up to that turn, apart from the arguments' form.
    assert [m.get('content') for m in ex['messages'][:-1]] == [m.get('content') for m in seen[-1]['messages']]
    assert ex['messages'][2]['tool_calls'][0]['function'] == {'name': 'law_search', 'arguments': {'query': 'udlejning fast ejendom'}}
    assert ex['messages'][-1]['content'] == row['reply'] and 'campingpladser' in ex['messages'][5]['content']
    assert isinstance(row['transcript'][0]['tool_calls'][0]['function']['arguments'], str)  # the stored row is left as the server sent it
    json.dumps(ex)


def test_attempts_that_are_not_kept_and_why(col):
    no = {'role': 'assistant', 'content': 'Svar: Nej'}
    assert why_not(run(col, [SEARCH, READ, no])[0]) == 'wrong or no answer'
    assert why_not(run(col, [YES])[0]) == 'no tool call'
    assert why_not(run(col, [SEARCH, YES])[0]) == 'no listed provision opened'  # found in a search, never opened
    assert why_not(run(col, [SEARCH, SEARCH, READ, YES])[0]) == 'a repeated call'
    bad = {'role': 'assistant', 'content': '', 'tool_calls': [call('law_read_section', law='selskabsloven', section='1')]}
    assert why_not(run(col, [bad, READ, YES])[0]) == 'a failed call'
    assert why_not(run(col, [SEARCH, READ, YES], max_turns=2)[0]) == 'did not stop by itself'
    other = {'role': 'assistant', 'content': '', 'tool_calls': [call('law_read_section', law='momsloven', section='37')]}
    assert why_not(run(col, [other, YES])[0]) == 'no listed provision opened'  # a provision the agency does not list
    leaked = {'role': 'assistant', 'content': 'Svar: Ja\n<tool_call>\n<function=law_search>'}
    assert why_not(run(col, [READ, leaked])[0]) == 'call text left in the answer'
    assert why_not({'error': 'HTTP 400'}) == 'refused by the server'
    kept = run(col, [SEARCH, READ, YES])[0]
    assert kept['finish'] is None and why_not({**kept, 'finish': 'stop'}) is None  # the scripted server names no reason
    assert why_not({**kept, 'finish': 'length'}) == 'did not stop by itself'  # an answer line followed by text that ran to the limit


def test_the_command_line_writes_kept_examples_or_every_exchange(col, tmp_path, capsys, monkeypatch):
    import sys

    from danish_tax_rulings import exchanges
    good, lost = run(col, [SEARCH, READ, YES])[0], run(col, [SEARCH, READ, {'role': 'assistant', 'content': 'Svar: Nej'}])[0]
    (tmp_path / 'items.jsonl').write_text(json.dumps(ITEM), encoding='utf-8')
    (tmp_path / 'rows.jsonl').write_text('\n'.join(json.dumps({**r, 'seed': 1}) for r in (good, lost, {**lost, 'error': 'HTTP 400'})), encoding='utf-8')
    paths = [str(tmp_path / n) for n in ('items.jsonl', 'out.jsonl', 'rows.jsonl')]
    monkeypatch.setattr(sys, 'argv', ['exchanges'] + paths)
    exchanges.main()
    said = capsys.readouterr().out
    assert '1 examples kept of 3 attempts, from 1 questions: Ja 1, Nej 0' in said and 'does not name: 1' in said  # the facts and the question do not name momsloven § 13; only the withheld rules do
    assert len((tmp_path / 'out.jsonl').read_text(encoding='utf-8').splitlines()) == 1
    monkeypatch.setattr(sys, 'argv', ['exchanges', '--all'] + paths)
    exchanges.main()
    assert '2 exchanges written for checking, of 3 attempts' in capsys.readouterr().out


def test_the_cap_per_question_and_the_guard_against_validation_questions(col, tmp_path, capsys, monkeypatch):
    import sys

    import pytest

    from danish_tax_rulings import exchanges
    good = run(col, [SEARCH, READ, YES])[0]
    (tmp_path / 'items.jsonl').write_text(json.dumps(ITEM), encoding='utf-8')
    (tmp_path / 'other.jsonl').write_text(json.dumps({**ITEM, 'id': 'y-1'}), encoding='utf-8')
    (tmp_path / 'rows.jsonl').write_text('\n'.join(json.dumps({**good, 'seed': n}) for n in (1, 2, 3)), encoding='utf-8')
    paths = [str(tmp_path / n) for n in ('items.jsonl', 'out.jsonl', 'rows.jsonl')]
    monkeypatch.setattr(sys, 'argv', ['exchanges', '--cap', '2', '--not-in', str(tmp_path / 'other.jsonl')] + paths)
    exchanges.main()
    assert '2 examples kept of 3 attempts, from 1 questions' in capsys.readouterr().out
    assert [json.loads(l)['seed'] for l in (tmp_path / 'out.jsonl').read_text(encoding='utf-8').splitlines()] == [1, 2]
    # A question on the banned list, or one that is not in the items file, stops the run.
    monkeypatch.setattr(sys, 'argv', ['exchanges', '--not-in', str(tmp_path / 'items.jsonl')] + paths)
    with pytest.raises(SystemExit, match='not an allowed question'):
        exchanges.main()
    monkeypatch.setattr(sys, 'argv', ['exchanges', str(tmp_path / 'other.jsonl'), paths[1], paths[2]])
    with pytest.raises(SystemExit, match='not an allowed question'):
        exchanges.main()
    # So does an attempt made with another version of the look-up prompt: its example would hold today's prompt.
    (tmp_path / 'old.jsonl').write_text(json.dumps({**good, 'lookup_version': 1}), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['exchanges', paths[0], paths[1], str(tmp_path / 'old.jsonl')])
    with pytest.raises(SystemExit, match='prompt version 1'):
        exchanges.main()


def test_a_right_answer_without_tools_becomes_a_plain_row(col):
    server, seen = serve([YES, {'role': 'assistant', 'content': 'Svar: Nej'}])
    try:
        url = f'http://127.0.0.1:{server.server_port}/v1'
        right, wrong = (attempt(ITEM, 'closed', col, url, 'scripted', settings()) for _ in range(2))
    finally:
        server.shutdown()
    assert why_not(right) is None and why_not(wrong) == 'wrong or no answer' and why_not({**right, 'finish': 'length'}) == 'did not stop by itself'
    ex = example(right, ITEM)
    assert 'tools' not in ex and [m['role'] for m in ex['messages']] == ['system', 'user', 'assistant']
    assert ex['messages'][:2] == messages(ITEM, 'closed') == seen[0]['messages'] and ex['messages'][2]['content'] == right['reply']


def test_letters_from_another_script_drop_the_attempt(col):
    chinese = {'role': 'assistant', 'content': 'Udlejning 租赁 er fritaget efter momslovens § 13.\nSvar: Ja'}
    escaped = {'role': 'assistant', 'content': '', 'tool_calls': [call('law_search', query='\u0434\u0435 udlejning')]}  # Cyrillic, sent as \u escapes
    assert why_not(run(col, [SEARCH, READ, chinese])[0]) == 'letters from another script'
    assert why_not(run(col, [escaped, READ, YES])[0]) == 'letters from another script'
    assert why_not(run(col, [SEARCH, chinese])[0]) == 'no listed provision opened'  # the earlier reasons keep their order
    danish = {'role': 'assistant', 'content': 'Æ, ø, å og é i § 13, stk. 1, nr. 8: 25 % af 1.000 kr.\nSvar: Ja'}
    assert why_not(run(col, [SEARCH, READ, danish])[0]) is None
    server, _ = serve([chinese])
    try:
        plain = attempt(ITEM, 'closed', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', settings())
    finally:
        server.shutdown()
    assert plain['reward'] == 1 and why_not(plain) == 'letters from another script'
