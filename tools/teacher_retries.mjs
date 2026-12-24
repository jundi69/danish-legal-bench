// More blind tries for the questions a teacher has not yet got right, up to --tries tries per question in all.
// Ported from eXTC (arXiv 2605.29076, sec. 3.3): up to four candidate texts per question, the first with the right
// answer is kept, and a question wrong every time is a hard case for the reward step.
//
//   node tools/teacher_retries.mjs --run teacher-blind-v1 --model openai/gpt-6.1-sol --budget 7.5 \
//        [--also teacher-pilot-2026-12-23] [--tries 4] [--concurrency 4] [--dry]
//
// Try k goes to every question that has fewer than k tries on record and none of them right. Each try is written
// to its own file, results/<run>/blind-try<k>__<model>.jsonl, by tools/teacher_targets.mjs. --budget is the most
// this call may spend over all tries together; each stage gets what is left. --dry prints the counts only.
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { loadTries, modelTail, readRows } from './teacher_tries.mjs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const RUN = opt('--run', ''), MODEL = opt('--model', '');
const ALSO = (opt('--also', '') || '').split(',').filter(Boolean);
const TRIES = Number(opt('--tries', 4)), CONC = opt('--concurrency', '4');
const DRY = args.includes('--dry');
let left = Number(opt('--budget', 0));
if (!RUN || !MODEL || (!DRY && !(left > 0))) { console.error('give --run, --model and --budget'); process.exit(2); }

const rd = (f) => (fs.existsSync(f) ? readRows(f) : []);
const tail = modelTail(MODEL);
const dir = path.join(ROOT, 'results', RUN);
const cost = (f) => rd(f).reduce((t, r) => t + (r.cost || 0), 0);
const inRun = new Set(rd(path.join(dir, `blind${tail}`)).filter((r) => !r.error).map((r) => r.id));
console.log(`${MODEL}, run ${RUN}: ${inRun.size} questions with a first try`);
for (let k = 2; k <= TRIES; k++) {
  const ids = [...loadTries(ROOT, [RUN, ...ALSO], MODEL).tries].filter(([id, t]) => inRun.has(id) && !t.some((r) => r.correct) && t.length < k).map(([id]) => id).sort();
  console.log(`try ${k}: ${ids.length} questions not yet right and with fewer than ${k} tries; budget left $${left.toFixed(2)}`);
  if (DRY) continue;
  if (!ids.length) break;
  if (left <= 0.01) { console.log('budget used up; stopping before this try'); break; }
  const idsFile = path.join(dir, `try${k}_ids.txt`);
  fs.writeFileSync(idsFile, ids.join('\n') + '\n');
  const file = path.join(dir, `blind-try${k}${tail}`), before = cost(file);
  spawnSync('node', ['tools/teacher_targets.mjs', '--style', 'blind', '--model', MODEL, '--sample', 'all', '--max-tokens', '3000', '--run', RUN,
    '--ids-file', idsFile, '--tag', `try${k}`, '--concurrency', CONC, '--max-usd', (before + left).toFixed(3)], { cwd: ROOT, stdio: 'inherit' });
  const spent = cost(file) - before, rows = rd(file).filter((r) => !r.error && ids.includes(r.id));
  left -= spent;
  console.log(`try ${k} done: ${rows.length} of ${ids.length} answered, ${rows.filter((r) => r.correct).length} right, $${spent.toFixed(3)}`);
}
