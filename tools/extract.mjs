// Turn each kept Retsinformation XML in data/raw/ into plain text in data/text/.
// Bold one-line paragraphs become "## " headings so the sections (holding, rules, concrete cases) stay visible.
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const RAW = `${ROOT}data/raw/`;
const OUT = `${ROOT}data/text/`;
fs.mkdirSync(OUT, { recursive: true });

const unescape = (s) => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"')
  .replace(/&apos;/g, "'").replace(/&#(\d+);/g, (_, n) => String.fromCharCode(+n)).replace(/&amp;/g, '&');

// Walk the tags in order. A paragraph is the innermost <Exitus> or <Titel> holding <Char> runs; nested paragraphs
// stay separate, and a numbered list item's <Explicatus> ("1.", "2.") is kept as a prefix of the paragraph after it.
// (The first version matched blocks with a regex, which cut nested blocks short and then dropped repeated list items
// such as three consecutive "Ja" answers as duplicates.)
export function toText(xml) {
  const body = xml.slice(xml.indexOf('<DokumentIndhold'));
  const paras = [], stack = [];
  let inChar = null, inExplicatus = false, explicatus = '', pending = '';
  for (const m of body.matchAll(/<(\/?)(Exitus|Titel|Explicatus|Char|Linea)\b([^>]*?)(\/?)>|([^<]+)/g)) {
    const [, close, tag, attrs, selfClose, text] = m;
    if (text !== undefined) {
      if (inChar !== null && stack.length && !inExplicatus) stack[stack.length - 1].chars.push([inChar, unescape(text)]);
      else if (inExplicatus) explicatus += unescape(text);
      continue;
    }
    if (selfClose) continue;
    if (tag === 'Char') { inChar = close ? null : attrs; continue; }
    if (tag === 'Linea') { if (close && stack.length) stack[stack.length - 1].chars.push(['', ' ']); continue; }
    if (tag === 'Explicatus') {
      if (!close) { inExplicatus = true; explicatus = ''; } else { inExplicatus = false; pending = explicatus.replace(/\s+/g, ' ').trim(); }
      continue;
    }
    if (!close) { stack.push({ chars: [], prefix: pending }); pending = ''; continue; }
    const p = stack.pop();
    if (!p) continue;
    const t = p.chars.map((c) => c[1]).join('').replace(/\s+/g, ' ').trim();
    if (!t) { if (p.prefix && !pending) pending = p.prefix; continue; }
    const allBold = p.chars.every((c) => /Bold/.test(c[0]) || !c[1].trim());
    const line = p.prefix && /^\d+[.)]?$/.test(p.prefix) ? `${p.prefix} ${t}` : t;
    paras.push(allBold && line.length < 140 ? `\n## ${line}` : line);
  }
  return paras.join('\n').trim() + '\n';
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
