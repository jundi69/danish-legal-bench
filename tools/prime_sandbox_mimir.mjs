// Run tools/pod_mimir.sh in a Prime Intellect GPU sandbox and bring the results back, with no SSH and no secrets on
// the machine: the sandbox clones this public repository and runs the script once; this launcher watches its progress,
// downloads the result files through Prime's sandbox gateway, and deletes the sandbox. A hard time limit (--minutes)
// ends the sandbox even if this launcher dies. (Prime keeps no logs for VM sandboxes, so everything goes through files.)
//
//   node tools/prime_sandbox_mimir.mjs [--gpu A100_80GB] [--minutes 90] [--ref main] [--run v0-2026-12-17]
//
// The Prime key (Sandbox permission) is read from PRIME_API_KEY or ~/.config/danish-legal-bench/prime.key.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const GPU = opt('--gpu', 'A100_80GB');
const MINUTES = Number(opt('--minutes', 90));
const REF = opt('--ref', 'main');
const RUN = opt('--run', 'v0-2026-12-17');
const LOGDIR = opt('--log-dir', os.tmpdir());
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

const SCRIPT = `set -uo pipefail
mkdir -p /w/out
echo cloning > /w/STATUS
git clone -q https://github.com/jundi69/danish-legal-bench.git /w/repo && cd /w/repo && git checkout -q ${REF}
echo "running pod script at $(git rev-parse --short HEAD)" > /w/STATUS
HF_HUB_DISABLE_PROGRESS_BARS=1 RUN=${RUN} bash tools/pod_mimir.sh > /w/pod.log 2>&1; echo $? > /w/pod.exit
cp results/${RUN}/*Mimir*.jsonl /w/out/ 2>/dev/null; ls /w/out > /w/out.list
echo "done, exit $(cat /w/pod.exit)" > /w/STATUS
sleep 3600`;

let auth = null;
async function download(id, p) {
  if (!auth || Date.parse(auth.expires_at) - Date.now() < 120000) auth = await call('POST', `${API}/${id}/auth`);
  const base = `${auth.gateway_url.replace(/\/$/, '')}/${auth.user_ns}/${auth.job_id}`;
  const r = await fetch(`${base}/download?path=${encodeURIComponent(p)}&sandbox_id=${id}`, { headers: { Authorization: `Bearer ${auth.token}` } });
  return r.ok ? Buffer.from(await r.arrayBuffer()) : null;
}

const created = await call('POST', API, {
  name: 'dlb-mimir-micro', docker_image: 'python:3.13-bookworm',
  start_command: { executable: 'bash', args: ['-lc', SCRIPT] },
  cpu_cores: 8, memory_gb: 32, disk_size_gb: 60, gpu_count: 1, gpu_type: GPU, spot: true,
  timeout_minutes: MINUTES, labels: ['danish-legal-bench'],
});
const id = created.id;
console.log(`sandbox ${id} created (${GPU}, spot, limit ${MINUTES} min)`);
const t0 = Date.now();
const out = path.join(ROOT, 'results', RUN);
let files = 0;
try {
  while (true) {
    await new Promise((s) => setTimeout(s, 30000));
    const sb = await call('GET', `${API}/${id}`);
    const mins = ((Date.now() - t0) / 60000).toFixed(1);
    if (sb.status !== 'RUNNING') {
      console.log(`${mins} min  ${sb.status}`);
      if (['TERMINATED', 'ERROR', 'TIMEOUT'].includes(sb.status)) { console.log(`ended: ${sb.terminationReason || ''} ${sb.errorMessage || ''}`); break; }
      continue;
    }
    const status = (await download(id, '/w/STATUS'))?.toString().trim() || '';
    const podLog = await download(id, '/w/pod.log');
    if (podLog) fs.writeFileSync(path.join(LOGDIR, `sandbox_${id}_pod.log`), podLog);
    const last = podLog ? podLog.toString().trim().split('\n').slice(-1)[0] : '';
    console.log(`${mins} min  ${status}  | ${last.slice(0, 100)}`);
    if (status.startsWith('done')) {
      const list = (await download(id, '/w/out.list'))?.toString().split('\n').filter(Boolean) || [];
      fs.mkdirSync(out, { recursive: true });
      for (const f of list) {
        const buf = await download(id, `/w/out/${f}`);
        if (buf) { fs.writeFileSync(path.join(out, f), buf); files++; console.log(`wrote results/${RUN}/${f}`); }
      }
      break;
    }
  }
} finally {
  try { await call('DELETE', `${API}/${id}`); console.log(`sandbox ${id} deleted`); } catch (e) { console.log(`DELETE FAILED, delete it in the dashboard: ${e.message}`); }
}
console.log(`${files} result files; ${((Date.now() - t0) / 60000).toFixed(1)} min of sandbox time; pod log in ${LOGDIR}`);
