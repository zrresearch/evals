#!/usr/bin/env python3
"""Rerun the errored samples of one summarized test (e.g. request timeouts) and fold them into its results.

  retry.py --label bolt-74b-lsb-v1-pc --test aime2025 --base-url http://<head>:8888/v1 [--conc 4] [--timeout 7200]

`inspect eval-retry` reruns exactly the samples of the test's last log that errored (same task, model name,
sampling, seed and epochs; completed samples are kept as they are) into a new log in the same folder. That log is
summarized as run.py does it, results/<label>/<test>.jsonl is rewritten from it, and the manifest's entry for the
test points at the new log, with a `retried` record (the log it came from, errored samples before and after).
The served model must be the same build as the one the test ran against. The endpoint is never written to results.
"""
import argparse, datetime, json, sys
from pathlib import Path

from run import EVAL_HOME, EVAL_USER, REPO, as_user


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True); p.add_argument("--test", required=True)
    p.add_argument("--base-url", required=True); p.add_argument("--conc", type=int, default=4)
    p.add_argument("--timeout", type=int, default=7200, help="seconds per request")
    a = p.parse_args()
    if not EVAL_USER:
        sys.exit("set EVAL_USER (the unprivileged account that owns the Inspect venv)")
    out = REPO / "results" / a.label
    mf, dst = out / "manifest.json", out / f"{a.test}.jsonl"
    man = json.loads(mf.read_text())
    if a.test not in man["tests"] or not dst.exists():
        sys.exit(f"{a.label} has no summarized {a.test}")
    before = sum(1 for l in dst.read_text().splitlines() if json.loads(l).get("error"))
    if not before:
        sys.exit(f"{a.label}/{a.test}: no errored samples")
    logdir = EVAL_HOME / "logs" / a.label / a.test
    old = logdir / man["tests"][a.test]["log"]
    env = {"SPARK_BASE_URL": a.base_url, "SPARK_API_KEY": "none", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
           "INSPECT_LOG_FORMAT": "eval"}
    start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    print(f"{a.test}: retrying {before} errored samples of {old.name} ({start})", flush=True)
    r = as_user(f".venv/bin/inspect eval-retry {old} --log-dir {logdir} --display none --no-fail-on-error "
                f"--max-connections {a.conc} --timeout {a.timeout}", env)
    logs = sorted(logdir.glob("*.eval"), key=lambda f: f.stat().st_mtime)
    if r.returncode != 0 or logs[-1] == old:
        sys.exit(f"{a.test}: retry FAILED\n{(r.stderr or r.stdout)[-2000:]}")
    s = as_user(f".venv/bin/python summarize.py {logs[-1]}", {})
    if s.returncode != 0:
        sys.exit(f"{a.test}: could not read the new log\n{s.stderr[-2000:]}")
    lines = s.stdout.strip().splitlines()
    run = json.loads(lines[-1])["_run"]
    rows = [json.loads(l) for l in lines[:-1]]
    old_n = len(dst.read_text().splitlines())
    if len(rows) != old_n:
        sys.exit(f"{a.test}: the new log has {len(rows)} samples, the old one {old_n}; results left unchanged")
    after = sum(1 for x in rows if x.get("error"))
    dst.write_text("\n".join(lines[:-1]) + "\n")
    t = man["tests"][a.test]
    t.update(status=run["status"], metrics=run["metrics"], completed=run["completed"], log=logs[-1].name,
             retried={"from_log": old.name, "errored_before": before, "errored_after": after, "started": start})
    mf.write_text(json.dumps(man, indent=1))
    sc = [x["score"] for x in rows if x["score"] is not None]
    print(f"{a.test}: {run['status']}, {len(rows)} samples, errored {before} -> {after}, "
          f"mean {sum(sc) / max(len(sc), 1):.3f}", flush=True)


if __name__ == "__main__":
    main()
