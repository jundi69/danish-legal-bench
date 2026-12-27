"""The task and the exchange with a model, tested without a model: a small local server plays a scripted one."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from danish_tax_rulings.run import attempt, settings
from danish_tax_rulings.task import LAST_CALL, listed, messages, parse_answer, score

ITEM = {'id': 'x-1', 'authority': 'Skatterådet', 'case_decided': '2021-06-01', 'outcome_class': 'ja',
        'context': 'Spørger udlejer en campingplads.', 'question': 'Er udlejningen momsfri?',
        'rules': 'Momslovens § 13, stk. 1\n"§ 13. Følgende varer er fritaget, jf. spillelovens § 5."\nFærdselslovens § 3'}
ROOT = Path(__file__).resolve().parents[2]


def test_rules_track_is_prompt_p2_word_for_word():
    """Against the prompts the scored validation runs were sent, where that file is on disk (it is not in git)."""
    dumped, items = ROOT / '.pod/smoke/score/prompts_val.jsonl', ROOT / 'items/auto_skat_v4_sft_val.jsonl'
    if not dumped.exists():
        pytest.skip('no dumped prompts on this machine')
    sent = {r['id']: r for r in map(json.loads, open(dumped, encoding='utf-8'))}
    rows = [json.loads(l) for l in open(items, encoding='utf-8') if l.strip()]
    assert len(rows) == len(sent) == 58
    for item in rows:
        system, user = messages(item, 'rules')
        assert (system['content'], user['content']) == (sent[item['id']]['system'], sent[item['id']]['user'])


def test_lookup_track_withholds_the_rules():
    system, user = messages(ITEM, 'lookup')
    assert 'Momslovens § 13' not in user['content'] and 'fritaget' not in user['content']
    assert 'Afgørelsesdato: 2021-06-01' in user['content'] and 'campingplads' in user['content']


def test_lookup_must_adds_one_sentence_and_keeps_the_tools(col):
    plain, must = messages(ITEM, 'lookup')[1]['content'], messages(ITEM, 'lookup_must')[1]['content']
    assert 'mindst én bestemmelse med law_read_section' in must and 'mindst én bestemmelse med law_read_section' not in plain and len(must) - len(plain) < 130
    server, seen = serve([{'role': 'assistant', 'content': 'Svar: Ja'}])
    try:
        attempt(ITEM, 'lookup_must', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', {})
    finally:
        server.shutdown()
    assert seen[0]['tools'] and seen[0]['tool_choice'] == 'auto'


def test_parse_answer():
    assert parse_answer('Først ja.\nSvar: Nej\nEller dog:\n**Svar:** Ja') == 'ja'
    assert parse_answer('Nej.') == 'nej'
    assert parse_answer('Det afhænger af forholdene.') is None and parse_answer(None) is None


def test_listed_keeps_headings_in_the_collection_only(col):
    assert listed(ITEM, col) == [['momsloven', '13']]  # not the onward reference, not a law outside the collection


def test_score():
    gold = [['momsloven', '13'], ['momsloven', '37']]
    s = score('Efter momslovens § 13 og ligningslovens § 7 er svaret klart.\nSvar: Ja', 'ja', gold, [['momsloven', '13'], ['momsloven', '37']], [['momsloven', '13']])
    assert s == {'reward': 1.0, 'answered': 1.0, 'found': 1.0, 'all_found': 1.0, 'read': 0.5, 'cited_recall': 0.5, 'cited_precision': 0.5, 'cited': 2}
    assert score('', 'ja', gold)['reward'] == 0.0 and score('', 'ja', gold)['answered'] == 0.0
    assert score('Svar: Nej', 'ja') == {'reward': 0.0, 'answered': 1.0}
    held = {'momsloven': {'13', '37'}}  # with the collection's table, a provision of a law outside it is left out
    assert score('Efter momslovens § 13 og ligningslovens § 7.\nSvar: Ja', 'ja', gold, [], [], held)['cited_precision'] == 1.0


def test_default_settings_are_the_ones_every_scored_run_used():
    assert settings() == {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'max_tokens': 4000, 'seed': 1,
                          'presence_penalty': 0.0, 'chat_template_kwargs': {'enable_thinking': False}}


def test_a_hosted_model_gets_the_key_a_second_try_and_a_cost(col, monkeypatch):
    assert settings(hosted=True) == {'max_tokens': 4000}
    seen = []

    class Busy(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.headers['Authorization'], json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            self.send_response(503 if len(seen) == 1 else 200)
            self.end_headers()
            self.wfile.write(json.dumps({'choices': [{'message': {'role': 'assistant', 'content': 'Svar: Ja'}}],
                                         'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'cost': 0.25}}).encode())

        def log_message(self, *a):
            pass

    monkeypatch.setattr('danish_tax_rulings.run.RETRY_WAIT', 0)
    server = HTTPServer(('127.0.0.1', 0), Busy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_port}/v1'
    try:
        row = attempt(ITEM, 'closed', col, url, 'teacher', settings(hosted=True), key='k', tries=4)
        ours = attempt(ITEM, 'closed', col, url, 'ours', settings())
    finally:
        server.shutdown()
    assert [k for k, _ in seen] == ['Bearer k', 'Bearer k', 'Bearer none'] and 'top_k' not in seen[1][1]
    assert row['cost'] == 0.25 and row['reward'] == 1.0 and row['error'] is None and seen[2][1]['top_k'] == 20


def call(name, **args):
    return {'id': f'c{name}', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}


def serve(script):
    """A chat server on a free local port that answers with the scripted messages in order and keeps the requests."""
    seen, replies = [], iter(script)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            body = json.dumps({'choices': [{'message': next(replies)}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def test_exchange_runs_every_tool_and_counts_a_bad_call(col):
    script = [
        {'role': 'assistant', 'content': '', 'tool_calls': [call('law_search', query='udlejning fast ejendom')]},
        {'role': 'assistant', 'content': '', 'tool_calls': [call('law_list_sections', law='momsloven'), call('law_read_section', law='momsloven', section='13')]},
        {'role': 'assistant', 'content': '', 'tool_calls': [call('law_read_section', law='momsloven'), call('law_delete', law='momsloven'),
                                                            {'id': 'bad', 'type': 'function', 'function': {'name': 'law_search', 'arguments': '{not json'}}]},
        {'role': 'assistant', 'content': 'Udlejning er fritaget efter momslovens § 13.\nSvar: Ja'},
    ]
    server, seen = serve(script)
    try:
        row = attempt(ITEM, 'lookup', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', settings(seed=3))
    finally:
        server.shutdown()
    assert row['reward'] == 1.0 and row['turns'] == 4 and row['tokens'] == {'prompt': 40, 'completion': 20, 'first_prompt': 10, 'by_turn': [10, 10, 10, 10]}
    assert [c['name'] for c in row['calls']] == ['law_search', 'law_list_sections', 'law_read_section', 'law_read_section', 'law_delete', 'law_search']
    assert [c['failed'] for c in row['calls']] == [False, False, False, True, True, True]
    assert ['momsloven', '13'] in row['shown'] and row['found'] == 1.0 and row['cited_recall'] == 1.0 and row['cited_precision'] == 1.0
    assert row['opened'] == [['momsloven', '13']] and row['read'] == 1.0 and not row['forced'] and not row['markup'] and row['error'] is None
    assert [c['turn'] for c in row['calls']] == [1, 2, 2, 3, 3, 3] and not any(c['repeat'] for c in row['calls'])
    assert [m['role'] for m in row['transcript']] == ['assistant', 'tool', 'assistant', 'tool', 'tool', 'assistant', 'tool', 'tool', 'tool', 'assistant']
    assert row['transcript'][-1]['content'] == row['reply'] and row['transcript'][0]['tool_calls'][0]['function']['name'] == 'law_search'
    tool_results = [m['content'] for m in seen[-1]['messages'] if m['role'] == 'tool']
    assert len(tool_results) == 6 and 'campingpladser' in tool_results[2]  # the wording in force on the decision date
    assert all(r['tools'] and r['tool_choice'] == 'auto' for r in seen)
    assert all((r['top_k'], r['seed'], r['chat_template_kwargs']) == (20, 3, {'enable_thinking': False}) for r in seen)


def test_exchange_ends_at_the_turn_limit_with_tools_switched_off(col):
    asking = {'role': 'assistant', 'content': '', 'tool_calls': [call('law_search', query='moms')]}
    server, seen = serve([asking, asking, {'role': 'assistant', 'content': 'Svar: Nej'}])
    try:
        row = attempt(ITEM, 'lookup', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', {}, max_turns=2)
    finally:
        server.shutdown()
    assert [r['tool_choice'] for r in seen] == ['auto', 'auto', 'none']
    assert seen[-1]['messages'][-1] == {'role': 'user', 'content': LAST_CALL} and all(m['content'] != LAST_CALL for m in seen[1]['messages'])
    assert 'højst 10 runder' in seen[0]['messages'][1]['content'] and 'højst fem bestemmelser' in seen[0]['messages'][1]['content']
    assert row['turns'] == 3 and row['reward'] == 0.0 and row['answered'] == 1.0 and len(row['calls']) == 2
    assert row['forced'] and [c['repeat'] for c in row['calls']] == [False, True]


def test_closed_and_paste_tracks(col):
    closed = messages(ITEM, 'closed')[1]['content']
    assert 'Anvendte regler' not in closed and 'fritaget' not in closed and 'campingplads' in closed
    system, user = messages(ITEM, 'paste', col)
    assert 'automatisk ordsøgning' in system['content'] and 'Bestemmelser fundet ved ordsøgning:' in user['content']
    assert 'momsloven § 13' in user['content'] and 'campingpladser' in user['content'] and 'Momslovens § 13, stk. 1' not in user['content']
    server, seen = serve([{'role': 'assistant', 'content': 'Svar: Ja'}])
    try:
        row = attempt(ITEM, 'paste', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', {})
    finally:
        server.shutdown()
    assert 'tools' not in seen[0] and row['found'] == 1.0 and row['read'] == 1.0 and row['calls'] == []


def test_a_refused_request_is_an_error_not_an_answer(col):
    class Refuse(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": "maximum context length exceeded"}')

        def log_message(self, *a):
            pass

    server = HTTPServer(('127.0.0.1', 0), Refuse)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        row = attempt(ITEM, 'lookup', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', {})
    finally:
        server.shutdown()
    assert 'maximum context' in row['error'] and row['reward'] == 0.0 and row['answered'] == 0.0


def test_rules_track_sends_no_tools(col):
    server, seen = serve([{'role': 'assistant', 'content': 'Svar: Ja'}])
    try:
        row = attempt(ITEM, 'rules', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', {})
    finally:
        server.shutdown()
    assert 'tools' not in seen[0] and row['reward'] == 1.0 and row['calls'] == [] and 'Anvendte regler:' in seen[0]['messages'][1]['content']


def test_a_hosted_server_out_of_order_is_not_a_wrong_answer(col, monkeypatch):
    from danish_tax_rulings.run import Unavailable

    class NoCredit(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(402)
            self.end_headers()
            self.wfile.write(b'{"error": "insufficient credit"}')

        def log_message(self, *a):
            pass

    monkeypatch.setattr('danish_tax_rulings.run.RETRY_WAIT', 0)
    server = HTTPServer(('127.0.0.1', 0), NoCredit)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_port}/v1'
    try:
        with pytest.raises(Unavailable, match='insufficient credit'):  # no row: the question is asked again on resume
            attempt(ITEM, 'closed', col, url, 'teacher', settings(hosted=True), key='k', tries=2)
        assert 'HTTP 402' in attempt(ITEM, 'closed', col, url, 'ours', settings())['error']  # our own server: a counted error, as before
    finally:
        server.shutdown()
    import socket
    with socket.socket() as free:  # a port nothing listens on: a lost line ends a hosted run the same way
        free.bind(('127.0.0.1', 0))
        gone = f'http://127.0.0.1:{free.getsockname()[1]}/v1'
    with pytest.raises(Unavailable, match='no connection'):
        attempt(ITEM, 'closed', col, gone, 'teacher', settings(hosted=True), key='k', tries=2)


def test_an_unknown_track_is_refused():
    with pytest.raises(ValueError, match='unknown track'):
        messages(ITEM, 'lookup_new')


def test_several_attempts_per_question_share_the_id_and_are_drawn_without_a_seed(col, monkeypatch, tmp_path):
    from danish_tax_rulings import run
    items, out = tmp_path / 'items.jsonl', tmp_path / 'out.jsonl'
    items.write_text(''.join(json.dumps({**ITEM, 'id': i}, ensure_ascii=False) + '\n' for i in ('a', 'b')), encoding='utf-8')
    monkeypatch.setattr('danish_tax_rulings.collection.Collection', lambda: col)

    def ask(*more):
        server, seen = serve([{'role': 'assistant', 'content': 'Svar: Ja'}] * 6)
        monkeypatch.setattr('sys.argv', ['run', '--items', str(items), '--track', 'lookup_must', '--model', 'scripted', '--out', str(out),
                                         '--base-url', f'http://127.0.0.1:{server.server_port}/v1', *more])
        try:
            run.main()
        finally:
            server.shutdown()
        return seen, [json.loads(l) for l in open(out, encoding='utf-8')]

    wide = ['--attempts', '3', '--temperature', '1', '--top-p', '1', '--top-k', '-1']
    seen, rows = ask(*wide)
    assert [(r['id'], r['attempt']) for r in rows] == [(i, n) for i in 'ab' for n in (1, 2, 3)]
    assert len(seen) == 6 and all((r['temperature'], r['top_p'], r['top_k'], r['max_tokens']) == (1.0, 1.0, -1, 4000) and 'seed' not in r for r in seen)
    assert all(r['seed'] is None and r['sampling']['top_k'] == -1 for r in rows)
    out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows if (r['id'], r['attempt']) != ('a', 2)), encoding='utf-8')
    seen, rows = ask(*wide)  # a run that is started again asks only what is missing
    assert len(seen) == 1 and sorted((r['id'], r['attempt']) for r in rows) == [(i, n) for i in 'ab' for n in (1, 2, 3)]

    out.unlink()
    seen, rows = ask('--seed', '5')  # without --attempts: one row per question, as before
    assert [r['id'] for r in rows] == ['a', 'b'] and all(r['seed'] == 5 and 'attempt' not in r and 'sampling' not in r for r in rows)
    assert all((r['seed'], r['top_k']) == (5, 20) for r in seen) and len(ask('--seed', '5')[0]) == 0
