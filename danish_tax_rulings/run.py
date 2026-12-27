"""Ask a model the benchmark's questions in any track and score the attempts.

Talks to any server with the OpenAI chat API (vLLM in our runs), with nothing but the standard library. In the
look-up track it runs the exchange itself: the model asks for a tool, this script runs it against the statute
collection and hands the result back, until the model answers or the turn limit is reached. The prompt states the
limit. At the limit the model is told so and asked once more with the tools switched off, so every attempt ends in an
answer or in a counted failure to give one.

    python -m danish_tax_rulings.run --items items/auto_skat_v4_sft_val.jsonl --track lookup --model qwen3.5-9b \
        --base-url http://127.0.0.1:8000/v1 --out results/lookup-val/untuned.jsonl

One JSON line per question: the scores, the final reply, every tool call with its result length, and token counts.
Things that would make a wrong score look like a wrong answer are counted apart: `forced` (the answer came from the
call with tools off), `markup` (tool-call text left in the reply), `error` (the server refused the request, for
example a conversation longer than its limit; a server that cannot be reached stops the run instead), and per call
`failed` and `repeat`.

Track "lookup_rulings" adds five fields: `r_listed` (the rulings the council's reasoning cites that the collection
holds and the time rule lets through), `r_shown` and `r_opened` (what the tools showed and what the model read, as SKM
numbers), `r_listed_opened` (whether one of the listed was read; null when none is listed), and `rulings_version`
(which ruling search was used; rows without it are from version 1).

A model behind a paid API (the teacher) is asked the same way with `--hosted <key file>`: the key is sent, sampling is
left to the provider, a busy or failing server is asked again, each row records what the provider charged, and
`--max-usd` stops new questions once the output file has cost that much.

For reinforcement learning (train/rl.py) `--attempts 8` asks every question eight times in one run, with sampling left
wide open: `--temperature 1 --top-p 1 --top-k -1`. The rows of a question share its `id` and carry their number in
`attempt` and what was sent in `sampling`. No seed is sent: with one, the attempts at a question would be copies of each
other, and every turn of an attempt would draw from the same row of random numbers.
"""
import argparse
import http.client
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from danish_tax_rulings.provisions import cited
from danish_tax_rulings.task import LAST_CALL, LOOKUP_TRACKS, LOOKUP_VERSION, MAX_TURNS, RULING_TRACKS, TRACKS, UPPER_BOUND_TRACKS, call_ruling_tool, call_tool, is_failure, listed, messages, pasted, score, tools_for

RETRY_WAIT = 10  # seconds before a busy hosted server is asked again, times the number of tries so far
REFUSED = (400, 413, 422)  # the server read the request and will not answer this conversation, for example because it is too long


class Unavailable(Exception):
    """A hosted server that cannot be used right now: no credit, a bad key, or still failing after every try."""


def settings(temperature=0.7, top_p=0.8, top_k=20, max_tokens=4000, seed=1, thinking=False, hosted=False):
    """The sampling part of a request. The defaults are the settings every scored run has used ("settings C").
    `top_k` and `chat_template_kwargs` are vLLM's additions to the OpenAI chat API; the second switches Qwen's
    thinking off in the chat template, which the earlier runs did by building the prompt text themselves.
    A hosted model gets the token limit only: its provider's defaults do the sampling, as in the earlier teacher runs."""
    if hosted:
        return {'max_tokens': max_tokens}
    return {'temperature': temperature, 'top_p': top_p, 'top_k': top_k, 'max_tokens': max_tokens, 'seed': seed,
            'presence_penalty': 0.0, 'chat_template_kwargs': {'enable_thinking': thinking}}


def chat(base_url, payload, timeout=1800, key='none', tries=1):
    """One request. With `tries` above 1, a busy or failing server (429, 5xx, no connection) is asked again after a
    wait; our own vLLM server is asked once, because its 500 means a tool call it could not parse, which is a result."""
    req = urllib.request.Request(base_url.rstrip('/') + '/chat/completions', json.dumps(payload).encode(),
                                 {'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if i == tries - 1 or (e.code != 429 and e.code < 500):
                raise
        except (OSError, http.client.HTTPException):  # no connection, a dropped one, or a reply that never came
            if i == tries - 1:
                raise
        time.sleep(RETRY_WAIT * (i + 1))


def attempt(item, track, collection, base_url, model, sampling, max_turns=MAX_TURNS, key='none', tries=1, rulings=None):
    """One attempt at one question. Returns the row that is written to the results file."""
    msgs = messages(item, track, collection)
    shown, read, calls, tokens, cost = [], [], [], {'prompt': 0, 'completion': 0, 'first_prompt': 0, 'by_turn': []}, None
    start = len(msgs)  # what follows the system and user message is kept as the attempt's transcript
    if track == 'paste':
        shown = pasted(item, collection)[1]
        read = list(shown)
    reply, error, forced, asked, finish = '', None, False, set(), None
    looks_up = track in LOOKUP_TRACKS
    with_rulings, r_shown, r_opened = track in RULING_TRACKS, [], []
    first = set(rulings.listed(item)) if track in UPPER_BOUND_TRACKS else ()
    for turn in range(max_turns + 1):
        payload = {'model': model, 'messages': msgs, **sampling}
        if looks_up:
            payload['tools'] = tools_for(track)
            forced = turn == max_turns
            if forced:  # say so in words: barring calls alone leaves a model that is mid-search with nothing to say
                msgs.append({'role': 'user', 'content': LAST_CALL})
            payload['tool_choice'] = 'none' if forced else 'auto'
        try:
            out = chat(base_url, payload, key=key, tries=tries)
        except urllib.error.HTTPError as e:
            if tries > 1 and e.code not in REFUSED:  # a hosted server out of credit or out of order: not an answer to this question
                raise Unavailable(f'HTTP {e.code}: {e.read().decode("utf-8", "replace")[:300]}') from e
            # the server answered and refused: a conversation over its limit (400), or on our own server a tool call it could not parse (500)
            error, reply = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}", ''
            break
        except (OSError, http.client.HTTPException) as e:  # no connection left after every try
            if tries > 1:
                raise Unavailable(f'no connection: {e!r}'[:300]) from e
            raise  # our own server gone: the run stops
        usage = out.get('usage') or {}
        tokens['prompt'] += usage.get('prompt_tokens', 0)
        tokens['completion'] += usage.get('completion_tokens', 0)
        tokens['first_prompt'] = tokens['first_prompt'] or usage.get('prompt_tokens', 0)
        tokens['by_turn'].append(usage.get('prompt_tokens', 0))
        if usage.get('cost') is not None:  # what the provider says this call cost, in dollars; our own server reports none
            cost = (cost or 0) + usage['cost']
        msg = out['choices'][0]['message']
        finish = out['choices'][0].get('finish_reason')  # 'length' = cut off at the token limit, not the model's own stop
        reply = msg.get('content') or ''
        wanted = msg.get('tool_calls') or []
        if not wanted or not looks_up or forced:
            break
        # The server hands back the text before a call with the blank lines that stood before the call's tags; the
        # chat template adds those itself, so they are cut here or the next prompt would hold them twice.
        msgs.append({'role': 'assistant', 'content': reply.rstrip(), 'tool_calls': wanted})
        for call in wanted:
            name, raw = call['function']['name'], call['function']['arguments'] or '{}'
            try:
                args = json.loads(raw)
                if not isinstance(args, dict):
                    result = 'Fejl: argumenterne skal være et JSON-objekt.'
                elif with_rulings and not name.startswith('law_'):
                    result = call_ruling_tool(rulings, item, name, args, r_shown, r_opened, first)
                else:
                    result = call_tool(collection, item['case_decided'], name, args, shown, read)
            except json.JSONDecodeError:
                args, result = raw, 'Fejl: argumenterne er ikke gyldig JSON.'
            calls.append({'name': name, 'args': args, 'chars': len(result), 'turn': turn + 1,
                          'failed': is_failure(result), 'repeat': (name, raw) in asked})
            asked.add((name, raw))
            msgs.append({'role': 'tool', 'tool_call_id': call['id'], 'content': result})
    gold = listed(item, collection)
    named = cited(item['context'] + ' ' + item['question'], collection.known)
    extra = {}
    if with_rulings:  # the rulings the council's reasoning cites that the tools could have shown, and what the model saw
        r_listed = rulings.listed(item)
        extra = {'rulings_version': rulings.version, 'r_listed': r_listed, 'r_shown': r_shown, 'r_opened': r_opened,
                 'r_listed_opened': any(s in r_opened for s in r_listed) if r_listed else None}
    return {'id': item['id'], 'track': track, 'lookup_version': LOOKUP_VERSION, 'model': model, 'key': item['outcome_class'],
            **score(reply, item['outcome_class'], gold, shown, read, collection.known),
            'listed': gold,
            'named_in_question': [p for p in gold if tuple(p) in named],
            'shown': shown,
            'opened': read,
            **extra,
            'transcript': msgs[start:] + [{'role': 'assistant', 'content': reply}],
            'calls': calls,
            'turns': turn + 1,
            'forced': forced,
            'finish': finish,
            'markup': '<tool_call' in reply or '<function=' in reply,
            'error': error,
            'tokens': tokens,
            'cost': cost,
            'reply': reply}


def summary(rows):
    def mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return sum(v) / len(v) if v else float('nan')
    out = f"{len(rows)} questions: right {mean('reward'):.3f}, answered {mean('answered'):.3f}, errors {sum(bool(r['error']) for r in rows)}"
    if rows and rows[0]['track'] != 'rules' and rows[0]['track'] != 'closed':
        calls = [c for r in rows for c in r['calls']]
        out += (f", found {mean('found'):.3f}, read {mean('read'):.3f}, all found {mean('all_found'):.3f}, cited recall {mean('cited_recall'):.3f}, "
                f"precision {mean('cited_precision'):.3f}, tool calls {len(calls) / len(rows):.1f} (failed {sum(c['failed'] for c in calls)}, "
                f"repeats {sum(c['repeat'] for c in calls)}), no tool call {sum(not r['calls'] for r in rows)}, "
                f"forced {sum(r['forced'] for r in rows)}, markup {sum(r['markup'] for r in rows)}")
    if rows and rows[0]['track'] in RULING_TRACKS:
        with_list = [r for r in rows if r['r_listed']]
        out += (f", read a ruling {sum(bool(r['r_opened']) for r in rows)}, read a ruling the council cites "
                f"{sum(r['r_listed_opened'] for r in with_list)} of {len(with_list)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--track', choices=TRACKS, required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--top-p', type=float, default=0.8)
    ap.add_argument('--top-k', type=int, default=20)
    ap.add_argument('--thinking', action='store_true', help='leave the model\'s thinking on (off in every run so far)')
    ap.add_argument('--max-tokens', type=int, default=4000)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8, help='questions asked at the same time')
    ap.add_argument('--ids-file', help='ask only the questions whose ids stand in this file, in its order')
    ap.add_argument('--attempts', type=int, default=0, help='ask each question this many times, without a seed; see the top of this file')
    ap.add_argument('--hosted', metavar='KEY_FILE', help='the model is behind a paid API: send the key in this file, leave sampling to the provider, ask a busy server again')
    ap.add_argument('--max-usd', type=float, default=0, help='with --hosted: start no new question once the output file has cost this much (questions already started finish)')
    a = ap.parse_args()

    from danish_tax_rulings.collection import Collection
    collection, rulings = Collection(), None
    if a.track in RULING_TRACKS:
        from danish_tax_rulings.rulings import Rulings
        rulings = Rulings()
    items = [json.loads(l) for l in open(a.items, encoding='utf-8') if l.strip()]
    if a.ids_file:
        wanted = Path(a.ids_file).read_text(encoding='utf-8').split()
        items = sorted((item for item in items if item['id'] in wanted), key=lambda item: wanted.index(item['id']))  # in the file's order
    items = items[:a.limit or None]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    earlier = [json.loads(l) for l in open(out, encoding='utf-8')] if out.exists() else []
    done = {(r['id'], r.get('attempt')) for r in earlier}
    sampling = settings(a.temperature, a.top_p, a.top_k, a.max_tokens, a.seed, a.thinking, bool(a.hosted))
    label = {'seed': a.seed}
    if a.attempts:
        sampling.pop('seed', None)
        label = {'seed': None, 'sampling': sampling}
    key, tries = (Path(a.hosted).read_text(encoding='utf-8').strip(), 4) if a.hosted else ('none', 1)
    spent = [sum(r.get('cost') or 0 for r in earlier)]  # the cap covers the whole file, so a resumed run cannot pass it
    stopped = []

    def one(ask):
        item, number = ask
        if stopped or (a.max_usd and spent[0] >= a.max_usd):
            return None
        try:
            row = attempt(item, a.track, collection, a.base_url, a.model, sampling, key=key, tries=tries, rulings=rulings)
        except Unavailable as e:  # no row is written, so the question is asked again when the run is resumed
            stopped.append(str(e))
            return None
        spent[0] += row['cost'] or 0
        return {**row, 'attempt': number} if a.attempts else row

    numbers = range(1, a.attempts + 1) if a.attempts else [None]
    todo = [(item, n) for item in items for n in numbers if (item['id'], n) not in done]
    with open(out, 'a', encoding='utf-8') as f, ThreadPoolExecutor(a.workers) as pool:
        for row in pool.map(one, todo):
            if row:
                f.write(json.dumps({**row, **label}, ensure_ascii=False) + '\n')
                f.flush()
    if a.max_usd:
        print(f'cost of this file so far: ${spent[0]:.3f} (cap ${a.max_usd})')
    if stopped:
        raise SystemExit(f'stopped, the server cannot be used: {stopped[0]}. Finished questions are saved; run the same command again to go on.')
    print(summary([json.loads(l) for l in open(out, encoding='utf-8')]))


if __name__ == '__main__':
    main()
