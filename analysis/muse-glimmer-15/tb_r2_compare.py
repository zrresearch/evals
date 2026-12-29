#!/usr/bin/env python3
"""Tables 11 and 12 of the Muse Glimmer 1.5 paper: the Terminal-Bench repeat, by the rule written on December 27,
before any run-2 data.
Per model: run 1, run 2, pooled (per-task mean of the two runs). Scores = recorded TB score per task (as Table 6 and
claims.py: agent timeout with passing tests = solved; no score = 0).
 (a) each run: score + Wilson 95% CI   (b) paired agreement: both / run 1 only / run 2 only / neither, Cohen's kappa
 (c) run 2 - run 1: paired bootstrap 95% CI (10,000, seed 2026) + exact McNemar p; runs differ = p < 0.05
 (d) pooled score with task bootstrap 95% CI
 (e) C2 per comparator (claims.py 'paired': Glimmer minus comparator, ahead/behind/level) for run 1, run 2, pooled;
     verdict = pooled; 'not stable across runs' if the three differ.
  tb_r2_compare.py [--json OUT]   (R2FMT=<format> overrides the run-2 label; RESULTS=<dir> the results folder)
"""
import importlib.util, json, math, random, statistics as st, sys, os
spec = importlib.util.spec_from_file_location('claims', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'claims.py'))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
B = 10000
M = {'Muse Glimmer 1.5 NVFP4': 'muse-glimmer-15-nvfp4-1x', 'Inkling 2 Mini': 'inkling-2-mini-1x-v3-meta', 'Qwen4-35B-A3B': 'qwen4-35b-a3b-bf16-meta'}
R2 = os.environ.get('R2FMT', 'tb21-t2-6x-r2-{}-p1-merged')
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]
def runs(lab):
    a, _, _ = C.load(f'tb21-t2-6x-{lab}-merged', 'terminal_bench'); b, _, _ = C.load(R2.format(lab), 'terminal_bench')
    assert sorted(a) == sorted(b) and len(a) == 89, (len(a), len(b))
    return a, b, {i: (a[i] + b[i]) / 2 for i in a}
def main():
    out = {'rule': 'PLAN line 9r, written 12-27 11:02 before run-2 data', 'models': {}, 'C2': {}}
    S = {}
    for name, lab in M.items():
        rng = random.Random(2026); a, b, p = runs(lab); S[name] = (a, b, p); ids = sorted(a); n = len(ids)
        s1 = [a[i] >= 1 for i in ids]; s2 = [b[i] >= 1 for i in ids]
        both = sum(x and y for x, y in zip(s1, s2)); o1 = sum(x and not y for x, y in zip(s1, s2)); o2 = sum(y and not x for x, y in zip(s1, s2)); nei = n - both - o1 - o2
        po = (both + nei) / n; pe = ((both + o1) * (both + o2) + (nei + o1) * (nei + o2)) / n / n
        d = [b[i] - a[i] for i in ids]; bs = sorted(st.mean(rng.choices(d, k=n)) for _ in range(B))
        pm = [p[i] for i in ids]; pb = sorted(st.mean(rng.choices(pm, k=n)) for _ in range(B))
        k1, k2 = sum(s1), sum(s2); mp = C.sign(o1, o2)
        out['models'][name] = {'run1': {'score': st.mean(a.values()), 'solved': k1, 'wilson95': wilson(k1, n)},
            'run2': {'score': st.mean(b.values()), 'solved': k2, 'wilson95': wilson(k2, n)},
            'agreement': {'both': both, 'run1_only': o1, 'run2_only': o2, 'neither': nei, 'kappa': (po - pe) / (1 - pe) if pe < 1 else 1.0},
            'diff_run2_minus_run1': {'diff': st.mean(d), 'ci95': [bs[int(.025 * B)], bs[int(.975 * B)]], 'mcnemar_p': mp, 'runs_differ': mp < 0.05},
            'pooled': {'score': st.mean(pm), 'ci95': [pb[int(.025 * B)], pb[int(.975 * B)]]}}
    g = S['Muse Glimmer 1.5 NVFP4']
    for name in ('Inkling 2 Mini', 'Qwen4-35B-A3B'):
        c = S[name]; v = {}
        for k, j in (('run1', 0), ('run2', 1), ('pooled', 2)):
            rng = random.Random(2026); ids = sorted(g[j]); v[k] = C.paired(g[j], c[j], ids, rng)
        vs = {v[k]['verdict'] for k in v}
        word = {'ahead': 'Held', 'behind': 'Refuted', 'level': 'Not shown'}
        v['C2_verdict'] = word[v['pooled']['verdict']] + ('' if len(vs) == 1 else ' (not stable across runs)')
        out['C2'][name] = v
    for name, r in out['models'].items():
        print(f"{name}: run1 {100*r['run1']['score']:.1f} run2 {100*r['run2']['score']:.1f} pooled {100*r['pooled']['score']:.1f} "
              f"({100*r['pooled']['ci95'][0]:.1f}-{100*r['pooled']['ci95'][1]:.1f}); agree both {r['agreement']['both']} r1only {r['agreement']['run1_only']} "
              f"r2only {r['agreement']['run2_only']} neither {r['agreement']['neither']} kappa {r['agreement']['kappa']:.2f}; diff {100*r['diff_run2_minus_run1']['diff']:+.1f} McNemar p {r['diff_run2_minus_run1']['mcnemar_p']:.3f}")
    for name, v in out['C2'].items():
        print(f"C2 vs {name}: " + ', '.join(f"{k} {100*v[k]['diff']:+.1f} ({100*v[k]['ci95'][0]:+.1f} to {100*v[k]['ci95'][1]:+.1f}) {v[k]['verdict']}" for k in ('run1', 'run2', 'pooled')) + f" -> {v['C2_verdict']}")
    if '--json' in sys.argv:
        f = sys.argv[sys.argv.index('--json') + 1]; assert not os.path.exists(f), f'{f} exists'; json.dump(out, open(f, 'w'), indent=1); print('WROTE', f)
if __name__ == '__main__': main()
