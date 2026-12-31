#!/usr/bin/env python3
"""Accounting before score for one result label (Tables 15 and 16 of the DeepSeek V4.1 Flash paper).

  account.py <label> [test ...]

Per test: expected, scored, errored, timed out (limit AgentTimeoutError; Terminal-Bench only), cap-hit (an output of
CAP tokens or more; Terminal-Bench: replies that hit the cap, from the row's cap_hit flag), mean output tokens, score
over scored samples with its standard error. Terminal-Bench reads results/<label>-tb21x6/terminal_bench.jsonl. A task
stopped at the agent time limit is scored as its tests find it (the row carries error: true for that stop; it is
counted under timed out, not errored). Reads results/ of this repo only (RESULTS=<dir> overrides).
"""
import json, math, os, statistics as st, sys

R = os.environ.get("RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results"))
CAP = 32768
EXPECTED = {"gpqa": 198, "mmlu_pro": 700, "aime2025": 120, "ifeval": 541, "livebench_coding": 128,
            "bfcl_multi_turn": 100, "bfcl_live": 200, "ruler": 80, "terminal_bench": 89}


def path(lab, t):
    return f"{R}/{lab}-tb21x6/terminal_bench.jsonl" if t == "terminal_bench" else f"{R}/{lab}/{t}.jsonl"


lab = sys.argv[1]
tests = sys.argv[2:] or [t for t in EXPECTED if os.path.exists(path(lab, t))]
for t in tests:
    p = path(lab, t)
    if not os.path.exists(p):
        print(f"{t}: no jsonl"); continue
    rows = [json.loads(l) for l in open(p) if l.strip()]
    tb = t == "terminal_bench"
    to = sum(1 for r in rows if r.get("limit") == "AgentTimeoutError")
    err = sum(1 for r in rows if r.get("error") and not (tb and r.get("limit") == "AgentTimeoutError"))
    cap = sum(1 if r.get("cap_hit") else 0 for r in rows) if tb else sum(1 for r in rows if (r.get("output_tokens") or 0) >= CAP)
    capw = "tasks with a capped reply" if tb else "samples"
    sc = [float(r["score"]) for r in rows if r.get("score") is not None]
    out = [r.get("output_tokens") or 0 for r in rows]
    se = st.stdev(sc) / math.sqrt(len(sc)) if len(sc) > 1 else 0.0
    print(f"{t}: expected {EXPECTED.get(t, '?')}, scored {len(sc)}, errored {err}, timed out {to}, cap-hit {cap} {capw}; "
          f"mean output {st.mean(out):,.0f} tokens; score {100 * st.mean(sc):.1f}% (± {100 * se:.1f}; {sum(sc):g} of {len(sc)})")
