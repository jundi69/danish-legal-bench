// Rules that several tools must apply in the same way.

// The answer in a reply: the last "Svar: Ja/Nej" line, else null.
export function answerLine(text) {
  const last = [...(text || '').matchAll(/svar\**\s*:\s*\**\s*(ja|nej)\b/giu)].at(-1);
  return last ? (last[1].toLowerCase() === 'ja' ? 'Ja' : 'Nej') : null;
}
// The scoring rule: as above, and a bare Ja or Nej as the whole reply counts too. In Python: parse_answer in
// danish_tax_rulings/task.py.
export function parseAnswer(text) {
  const bare = (text || '').trim().replace(/[.!*"]/g, '').toLowerCase();
  return answerLine(text) ?? (bare === 'ja' ? 'Ja' : bare === 'nej' ? 'Nej' : null);
}

// Overlap between questions (word sets) and between facts or reasoning (sets of word runs). The two kinds of run
// split words differently: runs5 takes letters and numbers, runs8 keeps "§" and joins what stands without a space.
export const words = (s) => new Set(s.toLowerCase().match(/\p{L}{3,}/gu) || []);
export const jaccard = (a, b) => { let n = 0; for (const w of a) if (b.has(w)) n++; return n / (a.size + b.size - n || 1); };
const runsOf = (w, n) => { const r = new Set(); for (let i = 0; i + n <= w.length; i++) r.add(w.slice(i, i + n).join(' ')); return r; };
export const runs5 = (s) => runsOf(s.toLowerCase().match(/\p{L}+|\d+/gu) || [], 5);
export const runs8 = (s) => runsOf(s.toLowerCase().replace(/[^a-zæøå0-9§ ]+/g, ' ').split(/\s+/).filter(Boolean), 8);

// Block headings in a binding answer are bold ("## Spørgsmål 2") in newer decisions and plain lines ("Spørgsmål 1 - 5")
// in older ones; a plain line counts only when it is nothing but question numbers, so question text is not taken for a heading.
export const HEAD = /^(?:## (Spørgsmål[^\n]*)|(Spørgsmål\s+\d+[a-z]?(?:\s*(?:,\s*og|[-–,+&]|og|samt)\s*(?:[Ss]pørgsmål\s+)?\d+[a-z]?)*\s*[.:]?))$/gm;
// Question numbers a block heading covers: "Spørgsmål 2", "Spørgsmål 1 og 2", "Spørgsmål 1, 2 og 3", "Spørgsmål 1-3",
// "Spørgsmål 1 + 2", "Spørgsmål 1 og spørgsmål 2", "Spørgsmål 1-6, og 11", "Spørgsmål 1-5 samt spørgsmål 7".
export function covers(heading) {
  const m = heading.match(/^Spørgsmål\s+(.+)$/i);
  if (!m) return [];
  const nums = new Set();
  for (const part of m[1].replace(/spørgsmål/gi, ' ').split(/,|\bog\b|\bsamt\b|\+|&/)) {
    const r = part.trim().match(/^(\d+)\s*[-–]\s*(\d+)$/);
    if (r) for (let k = +r[1]; k <= +r[2]; k++) nums.add(k);
    else { const n = part.trim().match(/^(\d+)/); if (n) nums.add(+n[1]); }
  }
  return [...nums];
}

// Two-sided exact binomial (McNemar) p-value for b against c discordant pairs.
export function mcnemar(b, c) {
  const n = b + c; if (!n) return 1;
  const k = Math.min(b, c);
  let lnC = 0, tail = 0;
  for (let i = 0; i <= k; i++) { if (i > 0) lnC += Math.log(n - i + 1) - Math.log(i); tail += Math.exp(lnC - n * Math.LN2); }
  return Math.min(1, 2 * tail);
}
