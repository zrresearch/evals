#!/usr/bin/env python3
"""Terminal-Bench 2 through Harbor, with its reference agent (Terminus 2), against one served model.

  run_tb.py --label ripple-65b-4x --model Ripple-65B-Preview --base-url http://<head>:8888/v1 [--conc 4] [--quick]

Each task runs in its own Docker container on this host; --memory limit keeps a runaway task from taking the
host (the CTF lesson). Harbor's job folder stays in the eval account's home (EVAL_HOME/tb-jobs/<label>); one line
per task goes to results/<label>/terminal_bench.jsonl. --quick: 3 tasks, a wiring check.
"""
import argparse, json, os, shlex, subprocess
from pathlib import Path

from run import EVAL_HOME, EVAL_USER, REPO, as_user

DATASET = "terminal-bench/terminal-bench-2-1"  # pinned 2026-12-19, with agent time limits x6
# Per-call kwargs for Terminus 2's model calls. Harbor sets neither by default: litellm then cuts any call longer than
# 600 s (the agent retries it from scratch), and an engine with a small default reply cap truncates long replies.
LLM_KWARGS = '{"max_tokens": 32768, "timeout": 10800}'



def rows(job):
    for f in sorted(job.rglob("result.json")):
        if f.parent == job:
            continue  # the job's own summary
        r = json.loads(f.read_text())
        vr = r.get("verifier_result") or {}
        reward = (vr.get("rewards") or {}).get("reward", vr.get("reward"))
        ar = r.get("agent_result") or {}
        yield {"id": r.get("task_name") or f.parent.name.rsplit("__", 1)[0], "epoch": 1,
               "score": float(reward) if reward is not None else None,
               "error": bool(r.get("exception_info")),
               "output_tokens": ar.get("n_output_tokens"), "input_tokens": ar.get("n_input_tokens"),
               "seconds": None, "limit": (r.get("exception_info") or {}).get("exception_type")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--conc", type=int, default=4)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--agent", default="terminus-2", help="Harbor agent, e.g. terminus-2 or opencode")
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--provider", default="openai", help="provider prefix of the model name (OpenCode: a custom name, "
                   "so it writes an openai-compatible provider instead of its built-in Responses-API one)")
    p.add_argument("--timeout-multiplier", type=float, default=6.0, help="agent time limit multiplier (suite: 6)")
    p.add_argument("--llm-kwargs", default=LLM_KWARGS, help="JSON for Terminus 2's llm_call_kwargs (suite: 32K reply "
                   "cap, 3 h per call); '' to send none")
    p.add_argument("--task-order", help="JobConfig JSON with datasets: [] and an ordered tasks list (e.g. "
                   "sets/tb21-order.json, longest tasks first); replaces --dataset, harbor runs tasks in list order")
    p.add_argument("--extra", default="", help="extra harbor run arguments, shell-quoted")
    a = p.parse_args()
    if not EVAL_USER:
        raise SystemExit("set EVAL_USER (the unprivileged account that owns the Harbor venv)")
    label = f"quick-{a.label}" if a.quick else a.label
    out = REPO / "results" / label
    out.mkdir(parents=True, exist_ok=True)
    src = ["-d", a.dataset]
    if a.task_order:  # harbor runs as EVAL_USER, who may not read this repo: hand it a copy in EVAL_HOME
        cfg = EVAL_HOME / f"tb-order-{label}.json"
        cfg.write_text(Path(a.task_order).read_text())
        cfg.chmod(0o644)
        src = ["-c", str(cfg)]
    cmd = [".venv-tb/bin/harbor", "run", *src, "-a", a.agent, "-m", f"{a.provider}/{a.model}",
           "--base-url", a.base_url, "--api-format", "openai_chat_completions", "--api-key-name", "SPARK_API_KEY",
           "-n", str(a.conc), "-o", str(EVAL_HOME / "tb-jobs"), "--job-name", label, "--memory", "limit", "-y", "-q"]
    cmd += ["--agent-timeout-multiplier", str(a.timeout_multiplier)]
    if a.llm_kwargs:
        cmd += ["--ak", "llm_call_kwargs=" + json.dumps(json.loads(a.llm_kwargs), separators=(",", ":"))]
    if a.quick:
        cmd += ["-l", "3"]
    cmd += shlex.split(a.extra)
    r = as_user(" ".join(shlex.quote(c) for c in cmd), {"SPARK_API_KEY": os.environ.get("SPARK_API_KEY", "none")})
    if r.returncode != 0:
        print((r.stderr or r.stdout)[-3000:])
    rs = list(rows(EVAL_HOME / "tb-jobs" / label))
    (out / "terminal_bench.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rs))
    sc = [x["score"] for x in rs if x["score"] is not None]
    print(f"terminal_bench: {len(rs)} tasks, {sum(sc):.0f} solved, {sum(x['error'] for x in rs)} errors")


if __name__ == "__main__":
    main()
