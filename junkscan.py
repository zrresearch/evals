#!/usr/bin/env python3
"""Scan every answer of a run for junk, not just its score.

  junkscan.py LABEL [LABEL ...] [--json OUT.json]

Reads the newest Inspect log of every test of each label (EVAL_HOME/logs/<label>/<test>/*.eval; finished or still
running) and flags, per sample, from the reasoning and the answer text together:
  loop    the text ends in a unit of 3-3000 characters repeated at least 4 times back to back, and the repeated
          region is at least 400 characters long (a model stuck repeating itself)
  run     a single non-alphanumeric character repeated 50+ times anywhere (e.g. "!!!!!!", stray padding)
  bad     NUL or U+FFFD characters (bytes that were not text)
  capped  output tokens reached the request's max_tokens (honest long reasoning also lands here: read loops, not caps)
  empty   no answer text after the reasoning
Prints one row per test with counts, and with --json the flagged samples (id, epoch, flags, loop onset and unit).
Scoring stays the test's own; this only says which answers are not answers.
"""
import glob, json, os, re, sys, zipfile

EVAL_HOME = os.environ.get("EVAL_HOME", f"/home/{os.environ.get('EVAL_USER', '')}/evals")


def loop(text):
    """(onset char, period, unit) of a repeating tail, or None."""
    for L in range(3, 3001):
        if len(text) < 4 * L:
            break
        if text[-L:] == text[-2 * L:-L] == text[-3 * L:-2 * L] == text[-4 * L:-3 * L]:
            k = len(text) - L
            while k - L >= 0 and text[k - L:k] == text[k:k + L]:
                k -= L
            if len(text) - k >= 400:
                return k, L, text[-L:][:80]
            return None
    return None


def texts(sample):
    ch = (sample.get("output") or {}).get("choices") or [{}]   # an errored sample has no choices
    m = ch[0].get("message") or {}
    c = m.get("content")
    calls = json.dumps(m.get("tool_calls")) if m.get("tool_calls") else ""   # a tool call is an answer
    if isinstance(c, str):
        return "", c + calls
    reasoning = "".join((p.get("reasoning") or "") for p in (c or []) if isinstance(p, dict))
    answer = "".join((p.get("text") or "") for p in (c or []) if isinstance(p, dict) and p.get("type") == "text")
    return reasoning, answer + calls


def scan(label):
    rows, flagged = [], []
    for tdir in sorted(glob.glob(os.path.join(EVAL_HOME, "logs", label, "*"))):
        logs = sorted(glob.glob(os.path.join(tdir, "*.eval")), key=os.path.getmtime)
        if not logs:
            continue
        z = zipfile.ZipFile(logs[-1])
        try:
            head = json.loads(z.read("_journal/start.json"))["eval"]
            max_tokens = (head.get("model_generate_config") or head.get("config") or {}).get("max_tokens")
        except Exception:
            max_tokens = None
        c = {"n": 0, "loop": 0, "run": 0, "bad": 0, "capped": 0, "empty": 0, "unreadable": 0}
        for n in z.namelist():
            if not n.startswith("samples/"):
                continue
            try:
                s = json.loads(z.read(n))
            except Exception:   # an entry mid-write in a running log, or a damaged one: counted, not scanned
                c["unreadable"] += 1; continue
            c["n"] += 1
            reasoning, answer = texts(s)
            full = reasoning + answer
            u = list((s.get("model_usage") or {}).values())
            out = u[0].get("output_tokens", 0) if u else 0
            f, info = [], {}
            lp = loop(full)
            if lp:
                f.append("loop"); info.update(onset=lp[0], chars=len(full), period=lp[1], unit=lp[2])
            if re.search(r"([^\w\s])\1{49,}", full):
                f.append("run")
            if "\x00" in full or "�" in full:
                f.append("bad")
            if max_tokens and out >= max_tokens:
                f.append("capped")
            if not answer.strip() and not s.get("error"):
                f.append("empty")
            for k in f:
                c[k] += 1
            if f:
                flagged.append({"label": label, "test": os.path.basename(tdir), "id": s.get("id"), "epoch": s.get("epoch"),
                                "flags": f, "output_tokens": out, **info})
        rows.append((os.path.basename(tdir), c, os.path.basename(logs[-1])))
    return rows, flagged


def main():
    args = sys.argv[1:]
    out = None
    if "--json" in args:
        i = args.index("--json"); out = args[i + 1]; del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    allf = []
    print(f"{'label':40s} {'test':18s} {'n':>5s} {'loop':>5s} {'run':>4s} {'bad':>4s} {'capped':>6s} {'empty':>5s} {'unread':>6s}")
    for label in args:
        rows, flagged = scan(label)
        allf += flagged
        for t, c, _ in rows:
            print(f"{label:40s} {t:18s} {c['n']:5d} {c['loop']:5d} {c['run']:4d} {c['bad']:4d} {c['capped']:6d} {c['empty']:5d} {c['unreadable']:6d}")
    if out:
        json.dump(allf, open(out, "w"), indent=1)
        print(f"{len(allf)} flagged samples -> {out}")


if __name__ == "__main__":
    main()
