"""Frozen-model probe (2026-12-27): one spot H100 in a Prime sandbox, always deleted at the end.

    python .pod/smoke/probe_driver.py <machine minutes> [GPU type, default A100_80GB]

Reads the untuned model's inner states on the prompts in score/probe_prompts.jsonl (score/probe_states.py) and brings
them home to score/result_probe/. The helpers are those of driver.py. The API key is read from the key file and
never printed or sent to the sandbox. No test question is uploaded.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

from prime_sandboxes import APIClient, CreateSandboxRequest, SandboxClient

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
IMAGE = "nvidia/cuda:13.2.1-devel-ubuntu24.04"
MINUTES = int(sys.argv[1])
res = HERE / "score" / "result_probe"
if res.exists():
    raise SystemExit("score/result_probe is there already: rename it first, nothing is overwritten")
FILES = ("score/lib.sh", "score/probe_states.sh", "score/probe_states.py", "score/probe_prompts.jsonl")
gone = [n for n in FILES + ("repo.bundle", "setup.sh", "wheels.tgz") if not (HERE / n).exists()]
if gone:
    raise SystemExit(f"missing: {gone}")
decided = [json.loads(line)["decided"] for line in open(HERE / "score/probe_prompts.jsonl", encoding="utf-8")]
if max(decided) >= "2025":  # the test set is every decision from 2025 on
    raise SystemExit("the prompts file holds a question decided in 2025 or later: the test set stays off the machine")
client = SandboxClient(APIClient(api_key=(Path.home() / ".config/danish-legal-bench/prime.key").read_text().strip()))


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def again(call, what, tries=5):
    """Run `call`; when the connection to the API never opened, wait and ask again (the request did not arrive, so it is safe)."""
    for i in range(tries):
        try:
            return call()
        except Exception as e:
            if i == tries - 1 or "onnect" not in repr(e):
                raise
            say(f"no connection for {what}, trying again:", repr(e)[:120])
            time.sleep(20)


def sh(sid, cmd, timeout=120):
    r = again(lambda: client.execute_command(sid, cmd, timeout=timeout), "a command")
    return (r.stdout or "") + (r.stderr or "")


def upload(sid, name, dest):
    data = (HERE / name).read_bytes()
    if name.endswith((".sh", ".py")):
        data = data.replace(b"\r\n", b"\n")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / Path(name).name
        p.write_bytes(data)
        again(lambda: client.upload_file(sid, dest, str(p), timeout=600), "an upload")


def background(sid, script, log, done, limit_s):
    """Run `sh script` detached, print the log's last lines when they change, return True when `done` is in the log."""
    job = client.start_background_job(sid, f"sh {script} > {log} 2>&1")
    t0, last, failed = time.time(), "", 0
    while time.time() - t0 < limit_s:
        time.sleep(30)
        if failed >= 6:  # three minutes without an answer: is the machine still there? (a spot machine can be taken away)
            try:
                status = str(client.get(sid).status)
            except Exception as e:
                status = "not readable: " + repr(e)[:100]
            if "RUNNING" not in status:
                say("the machine is gone, status:", status)
                return False
            failed = 0
        try:  # a poll that fails changes nothing on the machine: the job runs on, the next poll asks again
            tail = sh(sid, f"tail -n 2 {log} | cut -c 1-300").strip()
            if tail != last:
                say(tail.replace("\n", " | "))
                last = tail
            if client.get_background_job(sid, job).completed:
                return done in sh(sid, f"tail -n 5 {log}")
            failed = 0
        except Exception as e:
            failed += 1
            say("poll failed, the job runs on:", repr(e)[:150])
    return False


# A start needs one hour of the machine's price in the wallet. With $2.18 there, an H100 with 8 cores and 64 GB ($3.125 an hour) is refused;
# an A100 with 4 cores and 32 GB is under it. The model is 18 GB in memory and on disk, so 32 GB and 60 GB are enough.
GPU_TYPE = sys.argv[2] if len(sys.argv) > 2 else "A100_80GB"
req = CreateSandboxRequest(name="probe-states", docker_image=IMAGE, labels=["smoke"], cpu_cores=4, memory_gb=32, disk_size_gb=60,
                           timeout_minutes=MINUTES, gpu_count=1, gpu_type=GPU_TYPE, spot=True)
sandbox = client.create(req)
created = time.time()
sid = sandbox.id
(HERE / "sandbox_id_probe.txt").write_text(sid)
say("created", sid, "status", sandbox.status)
try:
    client.wait_for_creation(sid, max_attempts=240)
    say("running:", {k: v for k, v in client.get(sid).model_dump().items() if k in ("status", "gpu_type", "gpu_count", "timeout_minutes")})
    say(sh(sid, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader").strip())
    cuda = sh(sid, "nvidia-smi | grep -o 'CUDA Version: [0-9.]*'").strip()
    if not cuda or float(cuda.split()[-1]) < 13.2:
        raise SystemExit("the host driver is older than the CUDA 13.2 that torch 2.15.0 is built for; stopping before the install")
    for name, dest in (("repo.bundle", "/workspace/repo.bundle"), ("setup.sh", "/workspace/setup.sh"), ("wheels.tgz", "/workspace/wheels.tgz")):
        upload(sid, name, dest)
    ok = background(sid, "/workspace/setup.sh", "/workspace/setup.log", "SETUP_OK", 900)
    say("setup ok:", ok, "| at", round(time.time() - created), "s")
    if ok:
        sh(sid, "mkdir -p /workspace/score")
        for name in FILES:
            upload(sid, name, "/workspace/" + name)
        res.mkdir()
        # what is left of the machine's time, less six minutes for bringing the states home (about 370 MB)
        limit = int(MINUTES * 60 - (time.time() - created) - 360)
        say("reading may take", limit - 60, "s")
        done = limit > 240 and background(sid, f"/workspace/score/probe_states.sh {limit - 60}", "/workspace/session.log", "SESSION_END", limit + 30)
        say("session finished:", done, "| at", round(time.time() - created), "s")
        try:
            print(sh(sid, "cat /workspace/out/stages.txt; ls -la /workspace/out/probe | cut -c 20-100"))
            client.download_file(sid, "/workspace/session.log", str(res / "session.log"), timeout=300)
        except Exception as e:
            say("stages not read:", repr(e)[:150])
        for name in ("meta.json", "rows.jsonl", "states.npy"):  # small ones first
            try:
                client.download_file(sid, "/workspace/out/probe/" + name, str(res / name), timeout=1500)
                say("at home:", name, (res / name).stat().st_size, "bytes; on the machine:", sh(sid, f"stat -c %s /workspace/out/probe/{name}").strip())
            except Exception as e:
                say("NOT DOWNLOADED", name, repr(e)[:300])
    else:
        print(sh(sid, "tail -n 25 /workspace/setup.log | cut -c 1-400"))
finally:
    for attempt in range(8):  # the machine costs money until this succeeds
        try:
            say("deleting", sid, client.delete(sid))
            break
        except Exception as e:
            say("DELETE FAILED, trying again:", repr(e)[:150])
            time.sleep(20)
    time.sleep(5)
    left = [s.id for s in again(lambda: client.list(exclude_terminated=True), "the list").sandboxes]
    say("sandboxes still active:", left, "| machine time", round((time.time() - created) / 60, 1), "minutes")
