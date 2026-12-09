#!/usr/bin/env python3
"""Merge one test that was split by sample ids across identical replicas into one label.

  mergesamples.py --into <label> --test <test> <part label> [<part label> ...]

Each part ran the same test (run.py --only <test> --sample-ids <its share>) against its own copy of the same
build (same checkpoint, engine and flags, one server each, same request seed). The merged label holds every
part's rows for that test. Refused: a part without the test, different suite/tier/model/seed/sampling between
parts, the same sample id (and epoch) in two parts, or an existing <label>/<test>.jsonl. If <label> exists
(e.g. a whole run that was stopped), only its manifest entry for <test> is replaced.
"""
import argparse, json, sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--into", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("parts", nargs="+")
    a = p.parse_args()
    mans = [json.loads((RESULTS / x / "manifest.json").read_text()) for x in a.parts]
    first = mans[0]
    for x, m in zip(a.parts, mans):
        for k in ("suite", "tier", "model", "seed", "sampling"):
            if m[k] != first[k]:
                sys.exit(f"{x}: {k} {m[k]!r} differs from {a.parts[0]}'s {first[k]!r}")
        if a.test not in m["tests"] or not (RESULTS / x / f"{a.test}.jsonl").exists():
            sys.exit(f"{x} has no finished {a.test}")
    rows, seen = [], {}
    for x in a.parts:
        for line in (RESULTS / x / f"{a.test}.jsonl").read_text().splitlines():
            r = json.loads(line)
            key = (r["id"], r.get("epoch", 1))
            if key in seen:
                sys.exit(f"sample {key} is in {seen[key]} and {x}")
            seen[key] = x
            rows.append(r)
    out = RESULTS / a.into
    dst = out / f"{a.test}.jsonl"
    if dst.exists():
        sys.exit(f"{dst} exists already")
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else dict(
        {k: first[k] for k in ("model", "suite", "tier", "seed", "sampling")}, label=a.into, note=first["note"],
        concurrency=first["concurrency"], tests={})
    sc = [r["score"] for r in rows if r["score"] is not None]
    pt = [m["tests"][a.test] for m in mans]
    man["tests"][a.test] = dict(
        status="success" if all(t["status"] == "success" for t in pt) else "partial",
        task=pt[0]["task"], task_args=pt[0]["task_args"], request_seed=pt[0].get("request_seed"),
        started=min(t["started"] for t in pt), completed=max(t["completed"] for t in pt), inspect=pt[0]["inspect"],
        mean=sum(sc) / max(len(sc), 1), samples=len(rows),
        split_by_samples=[dict(part=x, log=t["log"], samples=sum(1 for v in seen.values() if v == x),
                               metrics=t["metrics"], concurrency=m["concurrency"], note=m["note"])
                          for x, t, m in zip(a.parts, pt, mans)])
    dst.write_text("".join(json.dumps(r) + "\n" for r in rows))
    mf.write_text(json.dumps(man, indent=1))
    print(f"{a.into}/{a.test}: {len(rows)} rows from {len(a.parts)} parts, mean {man['tests'][a.test]['mean']:.4f}")


if __name__ == "__main__":
    main()
