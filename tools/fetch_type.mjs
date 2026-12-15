// Fetch and keep the XML of already-indexed documents of one type that the first harvest did not keep.
// Usage: node tools/fetch_type.mjs AFG 2025-07-01   (type prefix, earliest publication date)
// Keys on `kept`, not on index membership, and marks fetched records kept in data/index.jsonl.
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const INDEX = `${ROOT}data/index.jsonl`;
const [type, since] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const recs = fs.readFileSync(INDEX, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const todo = recs.filter((r) => r.type.startsWith(type) && r.published >= since && !r.kept);
console.log(`${todo.length} ${type} documents to fetch`);
for (const [i, r] of todo.entries()) {
  const res = await fetch(`https://www.retsinformation.dk/${r.eli}/xml`, { headers: { 'User-Agent': 'danish-legal-bench research harvester' } }).catch(() => null);
  await sleep(1000);
  if (!res || !res.ok) { console.error(`failed ${r.eli}`); continue; }
  fs.writeFileSync(`${ROOT}data/raw/${r.eli.replace(/^eli\//, '').replaceAll('/', '_')}.xml`, await res.text());
  r.kept = true;
  if (i % 50 === 0) console.log(`${i}/${todo.length}`);
}
fs.writeFileSync(INDEX, recs.map((r) => JSON.stringify(r)).join('\n') + '\n');
console.log('done');
