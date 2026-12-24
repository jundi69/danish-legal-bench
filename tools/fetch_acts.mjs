// Fetch the statutes for the look-up track: every act (LOV) and consolidated act (LBK) of the tax ministry, in all
// versions Retsinformation holds, as XML. Nothing is chosen by what the benchmark's decisions cite: the list is
// "all main acts and consolidations whose ministry name holds 'skat'", so the collection has the acts no question
// needs as well as the ones some question does.
//
// Acts from before about 2007 come without their text in the XML feed. For the few of those that decisions still
// rely on, step 3 takes the text from the Retsinformation part of Danish Dynaword (Hugging Face,
// danish-foundation-models/danish-dynaword, config retsinformationdk), where a row's id is the act's DocumentId.
//
// Step 1 lists all main acts (dt=10, LOVH) and consolidations (dt=30, LBKH) of every ministry through the site's own
// document search and writes data/acts/list.jsonl. Step 2 fetches the XML of the tax ministry's rows into
// data/acts/xml/. Polite: one request per second. Resumable: listed pages and fetched files are skipped.
//
//   node tools/fetch_acts.mjs            list, then fetch
//   node tools/fetch_acts.mjs --list     list only
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const DIR = `${ROOT}data/acts/`;
const LIST = `${DIR}list.jsonl`;
const XML = `${DIR}xml/`;
const UA = { headers: { 'User-Agent': 'danish-legal-bench research harvester', Accept: 'application/json' } };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
fs.mkdirSync(XML, { recursive: true });

async function get(url, json) {
  for (let i = 0; i < 3; i++) {
    await sleep(1000);
    try {
      const r = await fetch(url, UA);
      if (r.ok) return json ? await r.json() : await r.text();
      console.error(`HTTP ${r.status} ${url}`);
    } catch (e) { console.error(`ERR ${url} ${e.message}`); }
    await sleep(5000);
  }
  return null;
}

if (!fs.existsSync(LIST)) {
  const rows = [];
  for (const dt of [10, 30]) {
    const first = await get(`https://www.retsinformation.dk/api/documentsearch?dt=${dt}&ps=100`, true);
    for (let page = 0; page < first.pageCount; page++) {
      const j = page === 0 ? first : await get(`https://www.retsinformation.dk/api/documentsearch?dt=${dt}&ps=100&page=${page}`, true);
      if (!j) throw new Error(`listing failed at dt=${dt} page=${page}`);
      for (const d of j.documents) rows.push({ eli: d.retsinfoLink.replace(/^\//, ''), short: d.shortName, title: d.title, popular: d.popularTitle, ministry: d.ressortName, historic: d.isHistoryFlag, type: d.documentTypeEliCode });
    }
    console.log(`dt=${dt}: listed ${first.resultCount}, have ${rows.length} rows so far`);
  }
  const seen = new Set();
  const out = rows.filter((r) => !seen.has(r.eli) && seen.add(r.eli));
  fs.writeFileSync(LIST, out.map((r) => JSON.stringify(r)).join('\n') + '\n');
  console.log(`${out.length} distinct documents listed`);
}

const all = fs.readFileSync(LIST, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const tax = all.filter((r) => /skat/i.test(r.ministry) && /^eli\/lta\/\d{4}\/\d+$/.test(r.eli));
console.log(`${all.length} listed; ${tax.length} belong to the tax ministry (${tax.filter((r) => r.type === 'LBKH').length} consolidations, ${tax.filter((r) => r.type === 'LOVH').length} acts)`);
if (process.argv.includes('--list')) process.exit(0);

let got = 0, failed = 0;
for (const [i, r] of tax.entries()) {
  const file = `${XML}${r.eli.replace(/^eli\//, '').replaceAll('/', '_')}.xml`;
  if (fs.existsSync(file)) continue;
  const x = await get(`https://www.retsinformation.dk/${r.eli}/xml`, false);
  if (!x || !x.includes('<Dokument')) { failed++; console.error(`failed ${r.eli}`); continue; }
  fs.writeFileSync(file, x);
  got++;
  if (got % 100 === 0) console.log(`${i + 1}/${tax.length}`);
}
console.log(`fetched ${got}, failed ${failed}, on disk ${fs.readdirSync(XML).length}`);

const FROM_DYNAWORD = ['CM022323']; // statsskatteloven, LOV nr 149 af 10/04/1922
fs.mkdirSync(`${DIR}dynaword/`, { recursive: true });
for (const id of FROM_DYNAWORD) {
  const file = `${DIR}dynaword/${id}.json`;
  if (fs.existsSync(file)) continue;
  const where = encodeURIComponent(`"id"='${id}'`);
  const j = await get(`https://datasets-server.huggingface.co/filter?dataset=danish-foundation-models/danish-dynaword&config=retsinformationdk&split=train&length=1&where=${where}`, true);
  if (!j || !j.rows || j.rows.length !== 1) { console.error(`Dynaword has no single row for ${id}`); continue; }
  fs.writeFileSync(file, JSON.stringify(j.rows[0].row));
  console.log(`${id} from Dynaword: ${j.rows[0].row.text.length} characters`);
}
