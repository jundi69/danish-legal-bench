// Harvest recent decisions from Retsinformation's open data (ELI sitemap + per-document XML).
// Writes data/index.jsonl (metadata for every 2025-2026 retsinfo/fob document) and keeps the full
// XML of decisions (DocumentType KEN, and Folketingets Ombudsmand statements under eli/fob) in data/raw/.
// Polite: one request per second. Resumable: documents already in the index are skipped.
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const INDEX = `${ROOT}data/index.jsonl`;
const RAW = `${ROOT}data/raw/`;
const YEARS = /eli\/(retsinfo|fob)\/(2025|2026)\/\d+$/;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const get = async (url) => {
  for (let i = 0; i < 3; i++) {
    try {
      const r = await fetch(url, { headers: { 'User-Agent': 'danish-legal-bench research harvester' } });
      if (r.ok) return await r.text();
      console.error(`HTTP ${r.status} ${url}`);
    } catch (e) { console.error(`ERR ${url} ${e.message}`); }
    await sleep(5000);
  }
  return null;
};
const tag = (x, t) => (x.match(new RegExp(`<${t}[^>]*>([^<]*)</${t}>`)) || [])[1] || '';

const done = new Set(fs.existsSync(INDEX)
  ? fs.readFileSync(INDEX, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l).eli) : []);

const idx = await get('https://www.retsinformation.dk/eli/sitemap.xml');
const pages = [...idx.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1]);
const urls = [];
for (const p of pages) {
  const t = await get(p);
  for (const m of t.matchAll(/<loc>([^<]+)<\/loc>/g)) if (YEARS.test(m[1])) urls.push(m[1]);
  await sleep(1000);
}
const todo = urls.filter((u) => !done.has(u.replace(/^https?:\/\/(www\.)?retsinformation\.dk\//, '')));
console.log(`sitemap: ${urls.length} documents from 2025-2026, ${todo.length} still to fetch`);

let kept = 0;
for (const [i, u] of todo.entries()) {
  const eli = u.replace(/^https?:\/\/(www\.)?retsinformation\.dk\//, '');
  const x = await get(`https://www.retsinformation.dk/${eli}/xml`);
  await sleep(1000);
  if (!x) continue;
  const rec = {
    eli,
    type: tag(x, 'DocumentType'),
    authority: tag(x, 'AdministrativeAuthority'),
    ministry: tag(x, 'Ministry'),
    title: tag(x, 'DocumentTitle'),
    signed: tag(x, 'DiesSigni'),
    published: tag(x, 'DiesEdicti') || tag(x, 'StartDate'),
    status: tag(x, 'Status'),
    bytes: x.length,
  };
  if (rec.type.startsWith('KEN') || eli.startsWith('eli/fob/')) {
    fs.writeFileSync(`${RAW}${eli.replace(/^eli\//, '').replaceAll('/', '_')}.xml`, x);
    rec.kept = true; kept++;
  }
  fs.appendFileSync(INDEX, JSON.stringify(rec) + '\n');
  if (i % 100 === 0) console.log(`${i}/${todo.length} fetched, ${kept} decisions kept`);
}
console.log(`done: ${kept} decisions kept this run`);
