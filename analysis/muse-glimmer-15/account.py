#!/usr/bin/env python3
"""Accounting before score for one result label (Tables 8 to 10 of the Muse Glimmer 1.5 paper).

  account.py <label> [test ...]

Per test: expected, scored, errored, limit (any non-null `limit`, by kind), cap-hit (output_tokens >= CAP-16),
score over scored samples, mean output tokens. Reads results/<label>/<test>.jsonl of this repo only (RESULTS=<dir>
overrides).
"""
import json, sys, collections, os

R = os.environ.get("RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results"))
CAP = 65536
EXPECTED = {"gpqa": 198, "mmlu_pro": 700, "aime2025": 120, "ifeval": 541, "livebench_coding": 128,
            "bfcl_multi_turn": 100, "bfcl_live": 200, "ruler": 80, "terminal_bench": 89 * 6}

lab = sys.argv[1]
tests = sys.argv[2:] or [t for t in EXPECTED if os.path.exists(f"{R}/{lab}/{t}.jsonl")]
for t in tests:
    p = f"{R}/{lab}/{t}.jsonl"
    if not os.path.exists(p):
        print(f"{t}: no jsonl"); continue
    rows = [json.loads(l) for l in open(p) if l.strip()]
    err = sum(1 for r in rows if r.get("error"))
    lim = collections.Counter(r["limit"] for r in rows if r.get("limit"))
    cap = sum(1 for r in rows if (r.get("output_tokens") or 0) >= CAP - 16)
    sc = [r["score"] for r in rows if not r.get("error") and r.get("score") is not None]
    out = [r.get("output_tokens") or 0 for r in rows]
    exp = EXPECTED.get(t, "?")
    bad = err + sum(lim.values())
    flag = " HOLD(>2% errored/limit)" if rows and bad / len(rows) > 0.02 else ""
    print(f"{t}: expected {exp}, rows {len(rows)}, scored {len(sc)}, errored {err}, limit {sum(lim.values())}"
          f" {dict(lim) if lim else ''}, cap-hit {cap}/{len(rows)}; score {100*sum(sc)/max(1,len(sc)):.1f}%"
          f" ({sum(sc):g}/{len(sc)}); mean out {sum(out)/max(1,len(out)):,.0f} tok{flag}")
