"""Turn look-up attempts into training examples for the supervised warm start.

An attempt (one row written by danish_tax_rulings/run.py) is kept as an example only if it shows the behaviour worth
copying, all of it checkable without a judge:

- the answer is the agency's;
- the model stopped by itself, inside its limit, and left no call text in the answer;
- every tool call was valid and none was a repeat;
- at least one provision the agency lists was opened in full;
- what the model wrote holds no letter from another script than the Latin one (a larger model used as teacher
  sometimes drops Chinese or Cyrillic words into its Danish; added 2026-12-25).

The last rule is what ties the example to looking up: a right answer after opening nothing relevant is a guess and
teaches guessing. It is our addition; the first three follow published recipes that train on filtered rollouts.

Attempts from a track without tools (for example "closed") can be given too. They are kept when the answer is the
agency's and the model stopped by itself, and become plain question-and-answer rows. Mixed into the training file they
rehearse answering without tools: a model trained on tool exchanges alone lost about 10 points of it (2026-12-24).

An example is the whole exchange in the chat format the model's own template reads: system, user, then the model's
turns (text and tool calls) and the tool results in order. train/sft.py trains on the model's turns only.

    python -m danish_tax_rulings.exchanges <items .jsonl> <out .jsonl> <results .jsonl> [more results ...]

With --all as the first argument every attempt the server did not refuse is written, kept or not. That file is not
for training: it is for checking, on many exchanges, that the trainer builds the prompts the server was sent.

Two guards for a training file, both before the items file:
    --cap N         at most N examples per question, the first N in the order the results are given, so a question
                    the model finds easy cannot fill the file with near copies;
    --not-in FILE   stop with an error if any attempt belongs to a question in FILE (the validation questions).
A question that is not in the items file stops the run as well, so the items file is the list of allowed questions.
So does an attempt made with another version of the look-up prompt: the example's prompt is built by today's code, and
it has to be the prompt the model was sent.
"""
import argparse
import json
import unicodedata
from collections import Counter

from danish_tax_rulings.task import LOOKUP_TRACKS, LOOKUP_VERSION, UPPER_BOUND_TRACKS, messages, tools_for


def foreign_letters(row):
    """True if what the model wrote (its text and its call arguments) holds a letter whose Unicode name does not start with LATIN."""
    text = ''
    for m in row.get('transcript') or [{'role': 'assistant', 'content': row['reply']}]:
        if m['role'] == 'assistant':
            text += m.get('content') or ''
            for c in m.get('tool_calls') or []:
                raw = c['function']['arguments'] or ''
                try:
                    text += json.dumps(json.loads(raw), ensure_ascii=False)  # written out, so an escaped letter is seen too
                except ValueError:
                    text += raw
    return any(c.isalpha() and not unicodedata.name(c, '').startswith('LATIN') for c in text)


def why_not(row):
    """None if the attempt is kept, else the first reason it is not."""
    if row.get('error'):
        return 'refused by the server'
    if row['reward'] != 1:
        return 'wrong or no answer'
    if row['forced'] or row.get('finish') == 'length':
        return 'did not stop by itself'
    if row['markup']:
        return 'call text left in the answer'
    if row['track'] not in LOOKUP_TRACKS:  # a plain row: nothing to look up, so the rules about calls do not apply
        return 'letters from another script' if foreign_letters(row) else None
    if not row['calls']:
        return 'no tool call'
    if any(c['failed'] for c in row['calls']):
        return 'a failed call'
    if any(c['repeat'] for c in row['calls']):
        return 'a repeated call'
    if not any(p in row['opened'] for p in row['listed']):
        return 'no listed provision opened'
    if foreign_letters(row):
        return 'letters from another script'
    return None


def example(row, item):
    """The exchange as chat messages. Call arguments become JSON objects: the template cannot read them as text.
    A row from a track without tools holds no tool descriptions, which is how train/sft.py tells the two kinds apart."""
    out = messages(item, row['track'])
    for m in row.get('transcript') or [{'role': 'assistant', 'content': row['reply']}]:  # rows from before 2026-12-24 hold the reply only
        if m.get('tool_calls'):
            m = {**m, 'tool_calls': [{**c, 'function': {'name': c['function']['name'], 'arguments': json.loads(c['function']['arguments'] or '{}')}}
                                     for c in m['tool_calls']]}
        out.append(m)
    tools = {'tools': tools_for(row['track'])} if row['track'] in LOOKUP_TRACKS else {}
    return {'id': row['id'], 'key': row['key'], 'seed': row.get('seed'), **tools, 'messages': out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true', help='write every attempt the server did not refuse, for checking, not for training')
    ap.add_argument('--cap', type=int, default=0, help='at most this many examples per question')
    ap.add_argument('--not-in', help='stop if any attempt belongs to a question in this file')
    ap.add_argument('items')
    ap.add_argument('out')
    ap.add_argument('results', nargs='+')
    a = ap.parse_args()
    everything, cap = a.all, a.cap
    banned = {json.loads(l)['id'] for l in open(a.not_in, encoding='utf-8')} if a.not_in else set()
    items = {r['id']: r for r in map(json.loads, open(a.items, encoding='utf-8'))}
    for path in a.results:  # checked before anything is written, so a refused run leaves no file behind
        for row in map(json.loads, open(path, encoding='utf-8')):
            if row['id'] in banned or row['id'] not in items:
                raise SystemExit(f"{row['id']} in {path} is not an allowed question: nothing was written")
            if row['track'] in UPPER_BOUND_TRACKS:
                raise SystemExit(f"{row['id']} in {path} is from the upper-bound track {row['track']}, which was shown the council's cited rulings: nothing was written")
            if row['track'] in LOOKUP_TRACKS and row.get('lookup_version', 1) != LOOKUP_VERSION:
                raise SystemExit(f"{row['id']} in {path} was asked with look-up prompt version {row.get('lookup_version', 1)}, not {LOOKUP_VERSION}: nothing was written")
    reasons, kept, written, per_question = Counter(), [], 0, Counter()
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        for path in a.results:
            for row in map(json.loads, open(path, encoding='utf-8')):
                reason = why_not(row)
                if not reason and cap and per_question[row['id']] >= cap:
                    reason = 'over the cap for its question'
                reasons[reason or 'kept'] += 1
                if not reason:
                    kept.append(row)
                    per_question[row['id']] += 1
                if not reason or (everything and not row.get('error')):
                    f.write(json.dumps(example(row, items[row['id']]), ensure_ascii=False) + '\n')
                    written += 1
    if everything:
        print(f'{written} exchanges written for checking, of {sum(reasons.values())} attempts')
        return
    # What the kept examples would teach: the answer split, and whether a provision was found that the question did not name.
    unnamed = sum(any(p in r['opened'] and p not in r['named_in_question'] for p in r['listed']) for r in kept)
    plain = sum(r['track'] not in LOOKUP_TRACKS for r in kept)
    if plain:
        print(f"of the kept, {plain} are plain rows without tools (Ja {sum(r['key'] == 'ja' for r in kept if r['track'] not in LOOKUP_TRACKS)})")
    print(f"{len(kept)} examples kept of {sum(reasons.values())} attempts, from {len({r['id'] for r in kept})} questions: Ja {sum(r['key'] == 'ja' for r in kept)}, Nej {sum(r['key'] == 'nej' for r in kept)}; "
          f"opened a listed provision the question does not name: {unnamed}; reasons {dict(reasons.most_common())}")


if __name__ == '__main__':
    main()
