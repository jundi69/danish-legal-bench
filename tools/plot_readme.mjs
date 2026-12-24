// Draw the README's two training charts, each in a light and a dark version. No dependencies.
//
//   node tools/plot_readme.mjs
//
// results/figures/test_tuned_{light,dark}.svg    test set, read from results/v4-test-c-s1..3/scores.json and
//                                                checks/shortcut_baseline_auto_skat_v4.json
// results/figures/warm_start_{light,dark}.svg    validation set, read from tools/plot_readme.warm_start.json
import fs from 'node:fs';

const read = (f) => JSON.parse(fs.readFileSync(new URL(`../${f}`, import.meta.url), 'utf8'));
const OUT = new URL('../results/figures/', import.meta.url);
const THEMES = {
  light: { bg: '#ffffff', ink: '#1a1a1a', sub: '#5c5c5c', grid: '#e7e7e7', ref: '#77766f', accent: '#1f6fcf' },
  dark: { bg: '#0d1117', ink: '#e6edf3', sub: '#9da7b3', grid: '#2a313a', ref: '#a3a29a', accent: '#58a6ff' },
};
const W = 760;
const signed = (v) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(1);

function svg(H, c, title, subtitle, body) {
  return [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="Helvetica, Arial, sans-serif" font-size="13" role="img">`,
    `<title>${title}</title>`,
    `<rect width="${W}" height="${H}" fill="${c.bg}"/>`,
    `<text x="16" y="28" font-size="17" font-weight="bold" fill="${c.ink}">${title}</text>`,
    ...subtitle.map((t, i) => `<text x="16" y="${50 + i * 18}" fill="${c.sub}">${t}</text>`),
    ...body, '</svg>', ''].join('\n');
}
const text = (x, y, fill, t, more = '') => `<text x="${x}" y="${y}" fill="${fill}" ${more}>${t}</text>`;
const line = (x1, y1, x2, y2, stroke, more = '') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" ${more}/>`;

function testChart(c) {
  const runs = [1, 2, 3].map((s) => read(`results/v4-test-c-s${s}/scores.json`));
  const words = read('checks/shortcut_baseline_auto_skat_v4.json').sets.all.balancedPct;
  const groups = [
    ['qwen3.5-9b-untuned', 'Untuned', 'as downloaded', c.ref],
    ['qwen3.5-9b-sft-d', 'Fine-tuned: answer only', 'learns "Svar: Ja" or "Svar: Nej"', c.accent],
    ['qwen3.5-9b-sft-c', 'Fine-tuned: reasoning first', 'learns the agency\'s text, then the answer', c.accent],
  ];
  const left = 280, right = 40, top = 122, rowH = 21, gap = 20;
  const x = (v) => left + ((v - 30) / 40) * (W - left - right);
  const bottom = top + groups.length * (3 * rowH + gap) - gap + 8;
  const out = [];
  for (const v of [30, 40, 50, 60, 70]) {
    out.push(line(x(v), top - 8, x(v), bottom, c.grid), text(x(v), bottom + 18, c.sub, `${v}%`, 'text-anchor="middle"'));
  }
  out.push(line(x(50), top - 14, x(50), bottom, c.sub, 'stroke-width="1.5" stroke-dasharray="5 4"'));
  out.push(line(x(words), top - 14, x(words), bottom, c.sub, 'stroke-width="1.5"'));
  out.push(text(x(50), top - 34, c.sub, 'always the', 'text-anchor="middle"'), text(x(50), top - 20, c.sub, 'same answer', 'text-anchor="middle"'));
  out.push(text(x(words), top - 34, c.sub, 'word-count', 'text-anchor="middle"'), text(x(words), top - 20, c.sub, `classifier ${words}%`, 'text-anchor="middle"'));
  groups.forEach(([id, name, note, col], g) => {
    const y0 = top + g * (3 * rowH + gap);
    out.push(text(16, y0 + 27, c.ink, name, 'font-size="14" font-weight="bold"'), text(16, y0 + 45, c.sub, note, 'font-size="12"'));
    runs.forEach((run, s) => {
      const m = run.models.find((r) => r.model === id);
      const y = y0 + s * rowH + rowH / 2, [lo, hi] = m.balancedCi95.map((v) => v * 100);
      out.push(line(x(lo), y, x(hi), y, col, 'stroke-width="2" stroke-linecap="round"'));
      out.push(`<circle cx="${x(m.balanced * 100)}" cy="${y}" r="5" fill="${col}" stroke="${c.bg}" stroke-width="2"/>`);
      out.push(text(x(hi) + 8, y + 4, c.ink, (m.balanced * 100).toFixed(1), `stroke="${c.bg}" stroke-width="4" paint-order="stroke"`));
    });
  });
  return svg(bottom + 32, c, 'Fine-tuning has not beaten the untuned model', [
    'Balanced accuracy on the 278 test questions, Qwen3.5 9B. Each dot is one of three samples; each line is its 95% range.'], out);
}

function warmChart(c) {
  const { rows } = read('tools/plot_readme.warm_start.json');
  const left = 230, right = 175, top = 104, rowH = 32;
  const x = (v) => left + ((v + 20) / 70) * (W - left - right);
  const bottom = top + rows.length * rowH;
  const out = [];
  for (const v of [-20, 0, 20, 40]) {
    out.push(line(x(v), top - 4, x(v), bottom, v ? c.grid : c.ref, v ? '' : 'stroke-width="1.5"'));
    out.push(text(x(v), bottom + 18, c.sub, v ? signed(v).replace('.0', '') : '0 = untuned', 'text-anchor="middle"'));
  }
  out.push(text(W - 16, top - 10, c.sub, 'difference [95% range]', 'text-anchor="end"'));
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2, [lo, hi] = r.range, shown = lo > 0 || hi < 0;
    out.push(text(16, y + 4, c.ink, r.label));
    out.push(line(x(lo), y, x(hi), y, c.accent, 'stroke-width="2" stroke-linecap="round"'));
    out.push(`<circle cx="${x(r.diff)}" cy="${y}" r="5" fill="${shown ? c.accent : c.bg}" stroke="${c.accent}" stroke-width="2"/>`);
    out.push(text(W - 16, y + 4, c.ink, `${signed(r.diff)} [${signed(lo)}, ${signed(hi)}]`, 'text-anchor="end"'));
  });
  out.push(text(16, bottom + 42, c.sub, '* This comparison was made after the run, not planned before it.', 'font-size="12"'));
  return svg(bottom + 56, c, 'The warm start taught stopping and answering, with no gain in deciding shown', [
    'Warm-started minus untuned, percentage points. Validation, 58 questions, 3 samples each.',
    'Filled dot: the range leaves out zero. Open dot: no difference shown.'], out);
}

fs.mkdirSync(OUT, { recursive: true });
for (const [theme, c] of Object.entries(THEMES)) {
  fs.writeFileSync(new URL(`test_tuned_${theme}.svg`, OUT), testChart(c));
  fs.writeFileSync(new URL(`warm_start_${theme}.svg`, OUT), warmChart(c));
}
console.log('wrote 4 files to results/figures/');
