"""Prompt files for the two cause tests (planned 2026-12-27; read rule in the claims ledger, entry "next GPU session").
Run from the repo root. Untuned model, no tools, the 358 scoring questions; no test question is read. Writes, in
.pod/smoke/score/, files in the prompt format train/generate.py reads (id, key, prompt, system, user):
  cause_base.jsonl       the law-handed-over prompt as scored before (the 59.9% setting), for a same-session baseline
  cause_reasoning.jsonl  the same, plus the agency's own reasoning for the question, sentences that state the answer cut
  cause_practice.jsonl   the same as base, plus only the paragraphs of that reasoning that state law or practice: a paragraph
                         that speaks of the asker or the case at hand, or draws a conclusion, is left out (added 2026-12-28,
                         because the full reasoning often ends by stating the outcome in other words)
  cause_rulings.jsonl    the same as base, plus the summaries of the earlier rulings the agency cites and we hold
                         (only the questions that have one; cause_rulings_base.jsonl holds the same questions without)
Test A is an upper bound, not a fair setting: the reasoning usually ends by restating the question as the agency's view."""
import hashlib, json, re, sys
sys.path.insert(0, '.')
from danish_tax_rulings.task import messages  # noqa: E402
from danish_tax_rulings.rulings import Rulings  # noqa: E402
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
score = L('.pod/smoke/score/rulings_items.jsonl'); assert len(score) == 358 and all(r['case_decided'] < '2025' for r in score)
# A sentence that states the answer outright ("... besvares med ja", "SKAT indstiller ...", "kan (ikke) bekræftes").
STATES = re.compile(r'[^.\n]*\b(besvares|indstiller|indstilles|indstilling|bekræftes|bekræfte[rs]?|afvises|svaret er|svar\s*:)\b[^.\n]*(?:\.|\n|$)', re.I)
def cut(t):
    return re.sub(r'\n{3,}', '\n\n', STATES.sub('', t or '')).strip()
LAW = re.compile(r'§|SKM\s?\d{4}|vejledning|praksis|forarbejder|bemærkninger', re.I)
CASE = re.compile(r'spørger|spørgsmål|\b(derfor|herefter|således|dermed|konkret\w*|foreliggende|nærværende|påtænkt\w*|beskrevne|oplyst\w*|ønskes?|opfattelse|vurder\w*|finder|baggrund|selskabet|ejendommen)\b', re.I)
PARTY = re.compile(r'(?<!§ )(?<!\d )(?<!litra )\b(A|B|C|H1|G1)\b(?!-)')  # a party's letter, not the letter of "§ 16 A" or "litra A"
def practice(t):
    return '\n'.join(p for p in cut(t).split('\n') if LAW.search(p) and not CASE.search(p) and not PARTY.search(p)).strip()
def prompt(r, extra_title=None, extra=None):
    m = messages(r, 'rules'); user = m[1]['content']
    if extra:
        i = user.rindex('\nSpørgsmål: ')   # the extra text goes in before the question
        user = user[:i] + f'\n{extra_title}\n{extra}\n' + user[i:]
    return {'id': r['id'], 'key': r['outcome_class'].capitalize(), 'prompt': 'cause', 'system': m[0]['content'], 'user': user}
R = Rulings(); S = '.pod/smoke/score/'
def write(name, rows):
    with open(S + name, 'w', encoding='utf-8', newline='\n') as f:
        for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    n = sorted(len(x['user']) for x in rows)
    print('%-26s %4d prompts | characters median %6d, max %6d | sha %s' % (name, len(rows), n[len(n) // 2], n[-1], hashlib.sha256(open(S + name, 'rb').read()).hexdigest()[:16]))
write('cause_base.jsonl', [prompt(r) for r in score])
write('cause_practice.jsonl', [prompt(r, 'Regler og praksis, som myndigheden henviser til i sin begrundelse:', practice(r['reasoning'])) if practice(r['reasoning']) else prompt(r) for r in score])
kept = [len(practice(r['reasoning'])) for r in score]
print('   law-and-practice paragraphs: none left in %d of 358, median %d characters' % (sum(k == 0 for k in kept), sorted(kept)[179]))
removed = [len(STATES.findall(r['reasoning'])) for r in score]
write('cause_reasoning.jsonl', [prompt(r, 'Myndighedens begrundelse (uden den afsluttende indstilling):', cut(r['reasoning'])) for r in score])
print('   sentences cut from the reasoning: total %d, in %d of 358 questions; reasoning left under 300 characters in %d' % (sum(removed), sum(x > 0 for x in removed), sum(len(cut(r['reasoning'])) < 300 for r in score)))
with_r, base_r, per = [], [], []
by = {row['skm']: row for row in R.rows}
for r in score:
    skms = R.listed(r)[:5]
    if not skms: continue
    block = '\n\n'.join('%s (%s, %s): %s\n%s' % (s, by[s].get('authority') or '', by[s].get('year') or '', (by[s].get('title') or '').strip(), (by[s].get('summary') or '').strip()[:1500]) for s in skms)
    with_r.append(prompt(r, 'Tidligere afgørelser, som myndigheden henviser til (resuméer):', block)); base_r.append(prompt(r)); per.append(len(skms))
write('cause_rulings.jsonl', with_r); write('cause_rulings_base.jsonl', base_r)
print('   questions with a cited ruling we hold: %d (Ja %d, Nej %d) | rulings pasted per question: median %d' % (len(with_r), sum(x['key'] == 'Ja' for x in with_r), sum(x['key'] == 'Nej' for x in with_r), sorted(per)[len(per) // 2]))
