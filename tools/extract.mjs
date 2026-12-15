// Turn each kept Retsinformation XML in data/raw/ into plain text in data/text/.
// Bold one-line paragraphs become "## " headings so the sections (holding, rules, concrete cases) stay visible.
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const RAW = `${ROOT}data/raw/`;
const OUT = `${ROOT}data/text/`;
fs.mkdirSync(OUT, { recursive: true });

const unescape = (s) => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"')
  .replace(/&apos;/g, "'").replace(/&#(\d+);/g, (_, n) => String.fromCharCode(+n)).replace(/&amp;/g, '&');

export function toText(xml) {
  const body = xml.slice(xml.indexOf('<DokumentIndhold'));
  const paras = [];
  // A paragraph is an <Exitus>/<Explicatus>/<Titel> block; collect its <Char> runs.
  for (const m of body.matchAll(/<(Exitus|Explicatus|Titel|Linea)\b[^>]*>([\s\S]*?)<\/\1>/g)) {
    if (m[1] === 'Linea' && /<(Exitus|Explicatus)/.test(m[2])) continue;
    const chars = [...m[2].replace(/<\/Linea>/g, '<Char> </Char>').matchAll(/<Char([^>]*)>([^<]*)<\/Char>/g)];
    if (!chars.length) continue;
    const text = unescape(chars.map((c) => c[2]).join('')).replace(/\s+/g, ' ').trim();
    if (!text) continue;
    const allBold = chars.every((c) => /Bold/.test(c[1]) || !c[2].trim());
    paras.push(allBold && text.length < 140 ? `\n## ${text}` : text);
  }
  // Exitus blocks can contain several Linea; dedupe consecutive repeats from nested matches.
  return paras.filter((p, i) => p !== paras[i - 1]).join('\n').trim() + '\n';
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replaceAll('\\', '/').split('/').pop())) {
  let n = 0;
  for (const f of fs.readdirSync(RAW).filter((f) => f.endsWith('.xml'))) {
    const xml = fs.readFileSync(RAW + f, 'utf8');
    const title = (xml.match(/<DocumentTitle>([^<]*)<\/DocumentTitle>/) || [])[1] || '';
    fs.writeFileSync(OUT + f.replace(/\.xml$/, '.txt'), `# ${unescape(title)}\n\n${toText(xml)}`);
    n++;
  }
  console.log(`${n} documents written to data/text/`);
}
