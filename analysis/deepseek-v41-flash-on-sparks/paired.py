#!/usr/bin/env python3
"""Table 17 of the DeepSeek V4.1 Flash paper: our EXL3 mix on two Sparks against the release weights on four, per test.

  paired.py [--json OUT]      (reads results/ of this repo; RESULTS=<dir> overrides)

Items are paired by (id, epoch), so AIME 2025 pairs its 30 problems x 4 samples one sample at a time. An item is right
when its recorded score is 1 (Terminal-Bench: a task stopped at the agent time limit counts as its tests found it, as in
Tables 15 and 16; every row is kept). Reported: the score of each build over all paired items, the items right on only
one build, and the exact two-sided McNemar p (binomial test on the discordant items).
"""
import json, math, os, sys

R = os.environ.get('RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results'))
MIX, REL = 'dsv41-1214-own-exl3-m2-2x', 'dsv41-1214-native-4x'
TESTS = ['gpqa', 'mmlu_pro', 'aime2025', 'ifeval', 'livebench_coding', 'bfcl_multi_turn', 'bfcl_live', 'ruler', 'terminal_bench']


def load(label, test):
    p = f'{R}/{label}-tb21x6/terminal_bench.jsonl' if test == 'terminal_bench' else f'{R}/{label}/{test}.jsonl'
    out = {}
    for l in open(p):
        r = json.loads(l)
        out[(str(r['id']), r.get('epoch', 1))] = 0.0 if r['score'] is None else float(r['score'])
    return out


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


res = {}
print(f"{'test':17} {'items':>5} {'mix':>6} {'release':>8}  only mix / only release      p")
for t in TESTS:
    a, b = load(MIX, t), load(REL, t)
    assert set(a) == set(b), f'{t}: item sets differ'
    ks = sorted(a)
    assert all(a[k] in (0.0, 1.0) and b[k] in (0.0, 1.0) for k in ks), f'{t}: non-binary score'
    om = sum(1 for k in ks if a[k] == 1 and b[k] == 0); orl = sum(1 for k in ks if a[k] == 0 and b[k] == 1)
    p = mcnemar(om, orl)
    res[t] = {'items': len(ks), 'mix': sum(a.values()) / len(ks), 'release': sum(b.values()) / len(ks),
              'only_mix': om, 'only_release': orl, 'p_mcnemar': p}
    print(f"{t:17} {len(ks):5} {100 * res[t]['mix']:5.1f}% {100 * res[t]['release']:7.1f}%  {om:8} / {orl:<12} {p:6.4f}")
if '--json' in sys.argv:
    with open(sys.argv[sys.argv.index('--json') + 1], 'w') as f:
        json.dump(res, f, indent=1); f.write('\n')
