// What counts as one blind try by a teacher, in one place for teacher_compare, teacher_retries and teacher_to_sft.
import fs from 'node:fs';
import path from 'node:path';

export const readRows = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
export const modelTail = (model) => `__${model.replaceAll('/', '__')}.jsonl`;

// Every try on record for `model` in the given results folders: the files blind*__<model>.jsonl, rows with an error
// left out, and a row copied between folders (same id and time) counted once. Returns `tries`, a Map from question
// id to its tries in time order, and `sources`, the files read. A folder that does not exist is skipped, or stops
// the run with `strict` (a mistyped folder must not pass silently where a training file is built).
export function loadTries(root, folders, model, { strict = false } = {}) {
  const seen = new Set(), tries = new Map(), sources = [];
  for (const folder of folders) {
    const dir = path.join(root, 'results', folder);
    if (!strict && !fs.existsSync(dir)) continue;
    for (const f of fs.readdirSync(dir).filter((x) => x.startsWith('blind') && x.endsWith(modelTail(model)))) {
      sources.push(`results/${folder}/${f}`);
      for (const r of readRows(path.join(dir, f))) {
        if (r.error || seen.has(r.id + r.at)) continue;
        seen.add(r.id + r.at);
        if (!tries.has(r.id)) tries.set(r.id, []);
        tries.get(r.id).push(r);
      }
    }
  }
  for (const t of tries.values()) t.sort((a, b) => (a.at < b.at ? -1 : 1));
  return { tries, sources };
}
