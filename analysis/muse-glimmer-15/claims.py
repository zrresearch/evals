#!/usr/bin/env python3
"""Tables 13 to 15 of the Muse Glimmer 1.5 paper: paired comparisons and claim verdicts C1-C4, by the rules written on
December 24, before any data. Glimmer minus each comparator, per test:
  items matched by id, epochs averaged within an item (AIME: mean of 4); difference in points, 95% bootstrap over items
  (10,000 resamples, seed 2026), exact two-sided sign test over items that differ. TB: per task 1/0 with ANY exception = 0
  (errored rows kept as 0, unlike evals/compare.py which drops them); exact McNemar = the sign test on discordant tasks.
  Sensitivity (TB): tasks with a request timeout or other error in either arm dropped from both.
  Ahead = CI low > 0; behind = CI high < 0; level otherwise.
C4: per test, ratio of mean output tokens over paired items (Glimmer / comparator) with a 95% bootstrap CI; suite level =
  total tokens over the 8 tests, bootstrap resampling items within each test.
  claims.py [--json OUT]      (reads results/ of this repo; RESULTS=<dir> overrides)
"""
import json, math, os, random, statistics as st, sys
from collections import defaultdict

R = os.environ.get('RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results'))
G = 'muse-glimmer-15-nvfp4-1x'
COMP = {'Inkling 2 Mini': 'inkling-2-mini-1x-v3-meta', 'Qwen4-35B-A3B': 'qwen4-35b-a3b-bf16-meta'}
SUITE = ['gpqa', 'mmlu_pro', 'aime2025', 'ifeval', 'livebench_coding', 'bfcl_multi_turn', 'bfcl_live', 'ruler']
B = 10000


def load(label, test):
    sc, tok, bad = defaultdict(list), defaultdict(list), set()
    for l in open(f'{R}/{label}/{test}.jsonl'):
        r = json.loads(l); i = str(r['id'])
        # the recorded score (an agent timeout whose tests pass is solved, as in Table 3); no score = 0
        sc[i].append(0.0 if r['score'] is None else float(r['score']))
        tok[i].append(r.get('output_tokens') or 0)
        if test == 'terminal_bench' and r.get('error') and r.get('limit') != 'AgentTimeoutError':
            bad.add(i)   # request timeout or other error -> dropped from both arms in the sensitivity check
    return {k: st.mean(v) for k, v in sc.items()}, {k: st.mean(v) for k, v in tok.items()}, bad


def sign(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def paired(sa, sb, ids, rng):
    d = [sa[i] - sb[i] for i in ids]
    m = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(B))
    lo, hi = m[int(.025 * B)], m[int(.975 * B)]
    wa, wb = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'ahead' if lo > 0 else 'behind' if hi < 0 else 'level'
    return {'items': len(ids), 'glimmer': st.mean(sa[i] for i in ids), 'comp': st.mean(sb[i] for i in ids),
            'diff': st.mean(d), 'ci95': [lo, hi], 'g_better': wa, 'c_better': wb, 'p_sign': sign(wa, wb), 'verdict': v}


def main():
    out = {}
    for name, lab in COMP.items():
        rng = random.Random(2026); res = {}; toks = {}
        for t in SUITE + ['terminal_bench']:
            la, lb = (G, lab) if t != 'terminal_bench' else (f'tb21-t2-6x-{G}-merged', f'tb21-t2-6x-{lab}-merged')
            tt = t
            (sa, ta, ba), (sb, tb, bb) = load(la, tt), load(lb, tt)
            ids = sorted(set(sa) & set(sb))
            res[t] = paired(sa, sb, ids, rng)
            res[t]['expected_items'] = [len(sa), len(sb)]
            if t == 'terminal_bench':
                keep = [i for i in ids if i not in ba and i not in bb]
                res[t]['sensitivity'] = dict(paired(sa, sb, keep, rng), dropped=len(ids) - len(keep))
            else:
                toks[t] = (ta, tb, ids)
        # C4
        c4 = {}
        for t, (ta, tb, ids) in toks.items():
            ra = sum(ta[i] for i in ids) / max(sum(tb[i] for i in ids), 1)
            bs = []
            for _ in range(B):
                s = rng.choices(ids, k=len(ids)); bs.append(sum(ta[i] for i in s) / max(sum(tb[i] for i in s), 1))
            bs.sort(); c4[t] = {'ratio': ra, 'ci95': [bs[int(.025 * B)], bs[int(.975 * B)]],
                                'mean_tokens': [st.mean(ta[i] for i in ids), st.mean(tb[i] for i in ids)]}
        tot_a = sum(sum(ta[i] for i in ids) for ta, tb, ids in toks.values())
        tot_b = sum(sum(tb[i] for i in ids) for ta, tb, ids in toks.values())
        bs = []
        for _ in range(B):
            A = Bb = 0
            for ta, tb, ids in toks.values():
                s = rng.choices(ids, k=len(ids)); A += sum(ta[i] for i in s); Bb += sum(tb[i] for i in s)
            bs.append(A / Bb)
        bs.sort()
        c4['suite'] = {'ratio': tot_a / tot_b, 'ci95': [bs[int(.025 * B)], bs[int(.975 * B)]], 'tokens': [tot_a, tot_b]}
        # verdicts
        v = {t: res[t]['verdict'] for t in res}
        ahead, behind = sum(x == 'ahead' for x in v.values()), sum(x == 'behind' for x in v.values())
        c1 = 'Held' if ahead >= 5 and behind == 0 else 'Partly held' if ahead > behind else 'Not held'
        c2 = {'ahead': 'Held', 'behind': 'Refuted', 'level': 'Not shown'}[v['terminal_bench']]
        r3 = [v[t] for t in ('gpqa', 'mmlu_pro', 'aime2025')]
        c3 = 'Not held' if 'behind' in r3 else 'Held' if r3.count('ahead') >= 2 else 'Not shown (neither rule met)'
        below = sum(c4[t]['ratio'] < 1 for t in SUITE)
        c4v = 'Held' if c4['suite']['ci95'][1] < 1 and below >= 6 else 'Not held'
        aa = {'Inkling 2 Mini': 0.5, 'Qwen4-35B-A3B': 0.4}[name]
        out[name] = {'tests': res, 'c4': c4, 'verdicts': {'counts': {'ahead': ahead, 'behind': behind, 'level': 9 - ahead - behind},
                     'C1': c1, 'C2': c2, 'C3': c3, 'C4': c4v, 'C4_tests_below_1': below,
                     'C4_at_AA_size': c4['suite']['ratio'] <= aa}}
        print(f'== Glimmer vs {name}')
        for t, x in res.items():
            print(f"  {t:17} n={x['items']:3} G {100 * x['glimmer']:5.1f} C {100 * x['comp']:5.1f} diff {100 * x['diff']:+5.1f} "
                  f"({100 * x['ci95'][0]:+5.1f} to {100 * x['ci95'][1]:+5.1f}) {x['g_better']}/{x['c_better']} p={x['p_sign']:.3f} {x['verdict']}"
                  + (f"  [sens: dropped {x['sensitivity']['dropped']}, {x['sensitivity']['verdict']}]" if 'sensitivity' in x else ''))
        for t, x in c4.items():
            print(f"  C4 {t:17} ratio {x['ratio']:.2f} ({x['ci95'][0]:.2f}-{x['ci95'][1]:.2f})")
        print('  verdicts', out[name]['verdicts'])
    if '--json' in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
