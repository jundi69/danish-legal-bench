// Draw results/<run>/scores.json (from tools/score_models.mjs) as an SVG: accuracy per model with its 95% interval,
// and the 50% chance line. No dependencies.
//
//   node tools/plot_scores.mjs results/v0-2026-12-17 [--title "..."]
import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
const dir = args.find((a) => !a.startsWith('--'));
const title = args.includes('--title') ? args[args.indexOf('--title') + 1] : 'Danish Legal Bench, pilot v0';
const s = JSON.parse(fs.readFileSync(path.join(dir, 'scores.json'), 'utf8'));
const rows = s.models;
const esc = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;');
const name = (m) => m.replace(/@[0-9a-f]+$/, '');

const W = 760, left = 300, right = 70, top = 64, rowH = 24, bottom = 54;
const H = top + rows.length * rowH + bottom;
const LO = 0.3;
const x = (v) => left + ((v - LO) / (1 - LO)) * (W - left - right);
const ink = '#1a1a1a', sub = '#666666', grid = '#e7e7e7', bar = '#257de0', other = '#888780';
const out = [];
out.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="Helvetica, Arial, sans-serif" font-size="12">`);
out.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);
out.push(`<text x="16" y="24" font-size="15" fill="${ink}">${esc(title)}: share of ${s.items} items answered as the authority decided</text>`);
out.push(`<text x="16" y="44" fill="${sub}">One run per model. Dot: score; line: 95% interval. Dashed line: 50%, the score of always answering Ja (or Nej).</text>`);
for (const v of [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]) {
  out.push(`<line x1="${x(v)}" y1="${top - 6}" x2="${x(v)}" y2="${H - bottom + 4}" stroke="${grid}"/>`);
  out.push(`<text x="${x(v)}" y="${H - bottom + 20}" text-anchor="middle" fill="${sub}">${Math.round(v * 100)}%</text>`);
}
rows.forEach((r, i) => {
  const y = top + i * rowH + rowH / 2;
  const isLocal = /danish-foundation-models/.test(r.model);
  const col = isLocal ? other : bar;
  out.push(`<text x="${left - 10}" y="${y + 4}" text-anchor="end" fill="${ink}">${esc(name(r.model))}</text>`);
  out.push(`<line x1="${x(Math.max(r.ci95[0], LO))}" y1="${y}" x2="${x(r.ci95[1])}" y2="${y}" stroke="${col}" stroke-width="2" stroke-linecap="round"/>`);
  out.push(`<circle cx="${x(r.acc)}" cy="${y}" r="5" fill="${col}" stroke="#ffffff" stroke-width="2"/>`);
  const noAns = r.unparsed ? `, ${r.unparsed} no answer` : '';
  out.push(`<text x="${x(r.ci95[1]) + 6}" y="${y + 4}" fill="${sub}">${r.right}/${r.n}${noAns}</text>`);
});
out.push(`<line x1="${x(0.5)}" y1="${top - 6}" x2="${x(0.5)}" y2="${H - bottom + 4}" stroke="${sub}" stroke-width="1.5" stroke-dasharray="6 4"/>`);
out.push(`<text x="16" y="${H - 12}" fill="${sub}">"No answer": no final Ja/Nej, counted as wrong (all but one hit the 16,000-token output limit). Grey: run locally on one GPU.</text>`);
out.push('</svg>');
fs.writeFileSync(path.join(dir, 'scores.svg'), out.join('\n') + '\n');
console.log(`wrote ${path.join(dir, 'scores.svg')}`);
