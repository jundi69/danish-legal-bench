// Run tools/pod_mimir.sh in a Prime Intellect GPU sandbox and bring the results back, with no SSH and no secrets on
// the machine: the sandbox clones this public repository, runs the script once, prints the results into its log, and
// stops. A hard time limit (--minutes) ends it even if something hangs, and this script deletes it when done.
//
//   node tools/prime_sandbox_mimir.mjs [--gpu A100_80GB] [--minutes 90] [--ref main] [--run v0-2026-12-17]
//
// The Prime key (Sandbox permission) is read from PRIME_API_KEY or ~/.config/danish-legal-bench/prime.key.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const GPU = opt('--gpu', 'A100_80GB');
const MINUTES = Number(opt('--minutes', 90));
const REF = opt('--ref', 'main');
const RUN = opt('--run', 'v0-2026-12-17');
const LOG = opt('--log', path.join(os.tmpdir(), `prime_sandbox_${Date.now()}.log`));
const API = 'https://api.primeintellect.ai/api/v1/sandbox';
const keyFile = path.join(os.homedir(), '.config', 'danish-legal-bench', 'prime.key');
const KEY = process.env.PRIME_API_KEY || fs.readFileSync(keyFile, 'utf8').trim();
const H = { Authorization: `Bearer ${KEY}`, 'Content-Type': 'application/json' };
const call = async (method, url, body) => {
  const r = await fetch(url, { method, headers: H, body: body ? JSON.stringify(body) : undefined });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(`${method} ${url} -> ${r.status} ${JSON.stringify(j).slice(0, 300)}`);
  return j;
};

// The results are gzipped and base64-encoded into the log between markers, so long answers survive log transport.
const SCRIPT = `set -euo pipefail
export HF_HUB_DISABLE_PROGRESS_BARS=1
git clone -q https://github.com/jundi69/danish-legal-bench.git /w && cd /w && git checkout -q ${REF}
echo "repo commit $(git rev-parse --short HEAD)"
RUN=${RUN} bash tools/pod_mimir.sh || echo "POD SCRIPT FAILED $?"
for f in results/${RUN}/*Mimir*.jsonl; do echo "===FILE $(basename "$f")"; gzip -c "$f" | base64 -w 76 | sed 's/^/B64 /'; done
echo "===DONE"`;

const created = await call('POST', API, {
  name: 'dlb-mimir-micro', docker_image: 'python:3.13-bookworm',
  start_command: { executable: 'bash', args: ['-lc', SCRIPT] },
  cpu_cores: 8, memory_gb: 32, disk_size_gb: 60, gpu_count: 1, gpu_type: GPU, spot: true,
  timeout_minutes: MINUTES, labels: ['danish-legal-bench'],
});
const id = created.id;
console.log(`sandbox ${id} created (${GPU}, spot, limit ${MINUTES} min); log -> ${LOG}`);
const t0 = Date.now();
let status = created.status, logs = '';
try {
  while (true) {
    await new Promise((s) => setTimeout(s, 30000));
    const sb = await call('GET', `${API}/${id}`);
    status = sb.status;
    try { logs = (await call('GET', `${API}/${id}/logs`)).logs || logs; fs.writeFileSync(LOG, logs); } catch {}
    const last = logs.trim().split('\n').filter((l) => !l.startsWith('B64 ')).slice(-1)[0] || '';
    console.log(`${((Date.now() - t0) / 60000).toFixed(1)} min  ${status}  ${last.slice(0, 110)}`);
    if (logs.includes('===DONE') || ['TERMINATED', 'ERROR', 'TIMEOUT'].includes(status)) {
      if (sb.errorMessage || sb.terminationReason) console.log(`ended: ${sb.terminationReason || ''} ${sb.errorMessage || ''} exit ${sb.exitCode}`);
      break;
    }
  }
} finally {
  try { await call('DELETE', `${API}/${id}`); console.log(`sandbox ${id} deleted`); } catch (e) { console.log(`DELETE FAILED, delete it in the dashboard: ${e.message}`); }
}

// Decode every result file from the log into results/<run>/.
const out = path.join(ROOT, 'results', RUN);
fs.mkdirSync(out, { recursive: true });
let name = null, chunks = [], files = 0;
const flush = () => {
  if (!name || !chunks.length) return;
  fs.writeFileSync(path.join(out, name), zlib.gunzipSync(Buffer.from(chunks.join(''), 'base64')));
  console.log(`wrote results/${RUN}/${name}`); files++;
};
for (const l of logs.split('\n')) {
  if (l.startsWith('===FILE ')) { flush(); name = path.basename(l.slice(8).trim()); chunks = []; }
  else if (l.startsWith('B64 ')) chunks.push(l.slice(4).trim());
}
flush();
console.log(`${files} result files; ${((Date.now() - t0) / 60000).toFixed(1)} min of sandbox time; full log ${LOG}`);
