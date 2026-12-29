"""Does vLLM run this model the way Transformers does? Exit 1 if not.

    python vllm_parity.py <read-out file> <prompts file> <model folder> [endpoint]

For 20 prompts spread over the file, asks vLLM for the first token of the answer with its 20 likeliest tokens and compares
the log-probabilities of the five likeliest in Transformers (`first_top` of readout.py). The same five are also known
for the wrong reading, the prompt read left to right only (`one_way`). Passes when vLLM's likeliest token is the same
wherever Transformers puts it at least 0.5 (natural log) ahead, and vLLM lies at least three times nearer to the right
reading than to the wrong one. The likeliest token alone would not do: a sure model gives it about 100% either way."""
import json, statistics, sys
from urllib.request import Request, urlopen
sys.path.insert(0, 'train')
from common import prompt_ids, read_jsonl  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ref = {r['id']: r for r in read_jsonl(sys.argv[1])}
rows = read_jsonl(sys.argv[2])
tok = AutoTokenizer.from_pretrained(sys.argv[3])
url = (sys.argv[4] if len(sys.argv) > 4 else 'http://127.0.0.1:8000/v1') + '/completions'
rows = sorted(rows, key=lambda r: len(r['user']))[::max(1, len(rows) // 20)][:20]
right, one_way, wrong = [], [], []
for r in rows:
    ids = prompt_ids(tok, r['system'], r['user'])
    body = {'model': 'model', 'prompt': ids, 'max_tokens': 1, 'temperature': 0, 'logprobs': 20, 'return_tokens_as_token_ids': True}
    c = json.load(urlopen(Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=600))['choices'][0]
    got = {int(k.split(':')[1]): v for k, v in c['logprobs']['top_logprobs'][0].items()}
    top, other = ref[r['id']]['first_top'], ref[r['id']]['one_way']
    seen = [(got[i], a, b) for (i, a), b in zip(top, other) if i in got]
    right.append(statistics.mean(abs(g - a) for g, a, _ in seen) if seen else 99.0)
    one_way.append(statistics.mean(abs(g - b) for g, _, b in seen) if seen else 0.0)
    if top[0][1] - top[1][1] >= 0.5 and max(got, key=got.get) != top[0][0]:
        wrong.append(r['id'])
near, far = statistics.median(right), statistics.median(one_way)
ok = not wrong and near * 3 <= far
print(f"PARITY {'ok' if ok else 'FAILED'}: {len(rows)} prompts, likeliest token differs in {len(wrong)}, median distance to the right reading {near:.3f}, to the wrong one {far:.3f}")
sys.exit(0 if ok else 1)
