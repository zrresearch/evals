#!/usr/bin/env python3
"""Merge runs of one model whose tests were split across identical replicas into one label.

  merge.py --into <label> <part label> [<part label> ...]

Each part ran a disjoint set of tests (run.py --only) against its own copy of the same build (same checkpoint
and engine, one server each). The merged label holds every part's per-item results and a manifest whose tests
come from the parts; each test keeps the part it came from and that part's concurrency. A test in two parts, a
different suite version, model or sampling between parts is refused.
"""
import json, shutil, sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    a = sys.argv[1:]
    if len(a) < 3 or a[0] != "--into":
        sys.exit(__doc__)
    into, parts = a[1], a[2:]
    out = RESULTS / into
    if out.exists():
        sys.exit(f"{into} exists already")
    mans = [json.loads((RESULTS / p / "manifest.json").read_text()) for p in parts]
    first = mans[0]
    for p, m in zip(parts, mans):
        for k in ("suite", "tier", "model", "seed", "sampling"):
            if m[k] != first[k]:
                sys.exit(f"{p}: {k} {m[k]!r} differs from {parts[0]}'s {first[k]!r}")
    merged = {k: first[k] for k in ("model", "suite", "tier", "seed", "sampling")}
    merged.update(label=into, note=first["note"], concurrency=sorted({m["concurrency"] for m in mans}),
                  parts=parts, tests={})
    out.mkdir(parents=True)
    for p, m in zip(parts, mans):
        for name, t in m["tests"].items():
            if name in merged["tests"]:
                shutil.rmtree(out)
                sys.exit(f"{name} is in {merged['tests'][name]['part']} and {p}")
            merged["tests"][name] = dict(t, part=p, concurrency=m["concurrency"])
            src = RESULTS / p / f"{name}.jsonl"
            if src.exists():
                shutil.copy(src, out / src.name)
    (out / "manifest.json").write_text(json.dumps(merged, indent=1))
    print(f"{into}: {len(merged['tests'])} tests from {len(parts)} parts")


if __name__ == "__main__":
    main()
