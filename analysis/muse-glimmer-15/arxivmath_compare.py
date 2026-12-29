#!/usr/bin/env python3
"""Table 9 of the Muse Glimmer 1.5 paper: the post-cutoff math check (MathArena arXivMath, 2026-03..06, 152 problems x 2
attempts). Rule fixed on December 26, before the runs: Glimmer minus the best AIME 2025 comparator (Qwen4-35B-A3B),
paired bootstrap over problems with the two attempts averaged (10,000 resamples, seed 2026); the AIME lead is supported
if the interval's upper bound is 0 or above. Inkling 2 Mini is reported the same way. Uses claims.py's load and paired.

  arxivmath_compare.py [--json OUT]      (reads results/ of this repo; RESULTS=<dir> overrides)
"""
import importlib.util, json, os, random, sys

spec = importlib.util.spec_from_file_location('claims', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'claims.py'))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
G = 'muse-glimmer-15-nvfp4-1x-arxivmath'
COMP = {'Qwen4-35B-A3B': 'qwen4-35b-a3b-bf16-meta-arxivmath', 'Inkling 2 Mini': 'inkling-2-mini-1x-v3-meta-arxivmath'}
RULE = ("PLAN line 11b decision rule (12-26 07:53): Glimmer minus best AIME comparator (Qwen4), paired bootstrap over "
        "problems (epochs averaged), 10,000, seed 2026; SUPPORTED if CI upper >= 0")


def main():
    out = {'rule': RULE, 'results': {}}
    sa, _, _ = C.load(G, 'arxivmath')
    for name, lab in COMP.items():
        sb, _, _ = C.load(lab, 'arxivmath')
        ids = sorted(set(sa) & set(sb))
        r = C.paired(sa, sb, ids, random.Random(2026))
        out['results'][name] = r
        print(f"Glimmer minus {name}: n={r['items']} G {100 * r['glimmer']:.1f} C {100 * r['comp']:.1f} "
              f"diff {100 * r['diff']:+.1f} ({100 * r['ci95'][0]:+.1f} to {100 * r['ci95'][1]:+.1f}) "
              f"{r['g_better']}/{r['c_better']} p={r['p_sign']:.3g} {r['verdict']}")
    q = out['results']['Qwen4-35B-A3B']
    print('AIME lead', 'SUPPORTED' if q['ci95'][1] >= 0 else 'NOT SUPPORTED')
    if '--json' in sys.argv:
        f = sys.argv[sys.argv.index('--json') + 1]; assert not os.path.exists(f), f'{f} exists'
        json.dump(out, open(f, 'w'), indent=1)


if __name__ == '__main__':
    main()
