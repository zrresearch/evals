#!/usr/bin/env python3
"""Table 18 of the DeepSeek V4.1 Flash paper: the length check, release weights (reference) against our EXL3 mix.

  length_check.py [--json OUT]      (reads results/ of this repo; RESULTS=<dir> overrides)

Rules, written before the reference data existed. Per test, mean output tokens over the same (id, epoch) items on both
builds; every row scored; errored plus timed out at most 2% (Terminal-Bench's agent-time-limit stops are scored
outcomes and do not count here). Verdict from a paired bootstrap over items (10,000 resamples, seed 2026):
  reference mean >= 1,000 tokens: the 95% interval of the ratio (mix / reference) wholly outside 0.95..1.05 = fail,
    wholly inside = pass, otherwise inconclusive;
  reference mean < 1,000 tokens: the same rule on the interval of the mean difference against -50..+50 tokens.
The point estimate's position (inside or outside the band) is reported beside the verdict, with the cap-hit counts of
both builds (Inspect tests: an output of 32,768 tokens or more; Terminal-Bench: tasks with a reply at the cap).
The check as a whole fails if any test fails.

Planted negative controls (in the JSON under "negatives"): a copy of the mix's own rows scaled by 1.06 (GPQA and
Terminal-Bench), shifted by +51 tokens (BFCL live multiple), with one row removed (IFEval), and the mix's MMLU-Pro scaled
to 1.5 times the reference mean must not pass; a copy scaled by 1.03 (GPQA) must pass.
"""
import json, os, random, statistics as st, sys

R = os.environ.get('RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results'))
REF, CAND = 'dsv41-1214-native-4x', 'dsv41-1214-own-exl3-m2-2x'
TESTS = ['gpqa', 'mmlu_pro', 'aime2025', 'ifeval', 'livebench_coding', 'bfcl_multi_turn', 'bfcl_live', 'ruler', 'terminal_bench']
CAP = 32768


def load(label, t):
    p = f'{R}/{label}-tb21x6/terminal_bench.jsonl' if t == 'terminal_bench' else f'{R}/{label}/{t}.jsonl'
    rows = {}
    for l in open(p):
        r = json.loads(l)
        r['_cap'] = bool(r.get('cap_hit')) if t == 'terminal_bench' else (r.get('output_tokens') or 0) >= CAP
        rows[(str(r['id']), r.get('epoch', 1))] = r
    return rows


def boot_ci(x, y, n=10000, seed=2026):
    rng = random.Random(seed); m = len(x); rr = []; dd = []
    for _ in range(n):
        idx = rng.choices(range(m), k=m); sx = sum(x[i] for i in idx); sy = sum(y[i] for i in idx)
        rr.append(sy / sx); dd.append((sy - sx) / m)
    rr.sort(); dd.sort(); lo, hi = int(0.025 * n), int(0.975 * n) - 1
    return (rr[lo], rr[hi]), (dd[lo], dd[hi])


def three_way(lo, hi, a, b):
    lo, hi = round(lo, 6), round(hi, 6)
    if hi < a or lo > b:
        return 'fail'
    if lo >= a and hi <= b:
        return 'pass'
    return 'inconclusive'


def judge(t, ref, cand):
    d = {'test': t}
    if set(ref) != set(cand):
        d.update(verdict='incomplete', why=f'item sets differ: reference {len(ref)}, mix {len(cand)}'); return d
    for side, rows in (('ref', ref), ('mix', cand)):
        n = len(rows)
        bad = 0 if t == 'terminal_bench' else sum(1 for r in rows.values() if r.get('error') or r.get('limit'))
        if any(r.get('score') is None or r.get('output_tokens') is None for r in rows.values()):
            d.update(verdict='incomplete', why=f'{side}: unscored rows'); return d
        if bad / n > 0.02:
            d.update(verdict='held', why=f'{side}: errored + timed out {bad}/{n} > 2%'); return d
    ks = sorted(ref); x = [ref[k]['output_tokens'] for k in ks]; y = [cand[k]['output_tokens'] for k in ks]
    mr, mc = st.mean(x), st.mean(y); ratio = mc / mr
    rci, dci = boot_ci(x, y)
    if mr >= 1000:
        verdict = three_way(*rci, 0.95, 1.05); rule = 'ratio interval against 0.95..1.05'; within = 0.95 <= round(ratio, 6) <= 1.05
    else:
        verdict = three_way(*dci, -50, 50); rule = 'difference interval against -50..+50 tokens'; within = abs(mc - mr) <= 50
    d.update(items=len(ks), ref_mean=mr, mix_mean=mc, ratio=ratio, ratio_ci95=list(rci), diff=mc - mr, diff_ci95=list(dci),
             rule=rule, point_within=within, ref_cap=sum(r['_cap'] for r in ref.values()),
             mix_cap=sum(r['_cap'] for r in cand.values()), verdict=verdict)
    return d


def negatives():
    out = []
    cases = [('gpqa', 'x1.06'), ('bfcl_live', '+51'), ('ifeval', 'drop1'), ('terminal_bench', 'x1.06'), ('gpqa', 'x1.03'),
             ('mmlu_pro', 'x1.5 of reference')]
    for t, mode in cases:
        own = load(CAND, t)
        if mode == 'x1.5 of reference':
            ref = load(REF, t); cand = {k: dict(v) for k, v in own.items()}
            f = 1.5 * st.mean(r['output_tokens'] for r in ref.values()) / st.mean(r['output_tokens'] for r in cand.values())
            for r in cand.values(): r['output_tokens'] *= f
        else:
            ref = own; cand = {k: dict(v) for k, v in own.items()}
            if mode == 'x1.06':
                for r in cand.values(): r['output_tokens'] *= 1.06
            elif mode == '+51':
                for r in cand.values(): r['output_tokens'] += 51
            elif mode == 'x1.03':
                for r in cand.values(): r['output_tokens'] *= 1.03
            elif mode == 'drop1':
                cand.pop(sorted(cand)[0])
        d = judge(t, ref, cand); want = 'pass' if mode == 'x1.03' else 'not pass'
        ok = (d['verdict'] == 'pass') == (want == 'pass')
        out.append({'test': t, 'variant': mode, 'verdict': d['verdict'], 'required': want, 'as_required': ok})
    return out


res = [judge(t, load(REF, t), load(CAND, t)) for t in TESTS]
for d in res:
    if 'ratio' not in d:
        print(f"{d['test']:17} {d['verdict']}: {d['why']}"); continue
    print(f"{d['test']:17} reference {d['ref_mean']:7,.0f}  mix {d['mix_mean']:7,.0f}  ratio {d['ratio']:.3f} "
          f"({d['ratio_ci95'][0]:.3f}-{d['ratio_ci95'][1]:.3f}{'' if d['point_within'] else '; point outside the band'})  "
          f"diff {d['diff']:+,.0f} ({d['diff_ci95'][0]:+,.0f} to {d['diff_ci95'][1]:+,.0f})  cap {d['ref_cap']} / {d['mix_cap']} of {d['items']}  {d['verdict']}")
v = [d['verdict'] for d in res]
overall = 'fail' if 'fail' in v else ('pass' if all(x == 'pass' for x in v) else 'inconclusive')
print(f"overall: {overall} ({v.count('pass')} pass, {v.count('inconclusive')} inconclusive, {v.count('fail')} fail)")
neg = negatives()
for n in neg:
    print(f"negative control {n['test']} {n['variant']}: {n['verdict']} (must {n['required']}) {'as required' if n['as_required'] else 'NOT AS REQUIRED'}")
if '--json' in sys.argv:
    with open(sys.argv[sys.argv.index('--json') + 1], 'w') as f:
        json.dump({'tests': res, 'overall': overall, 'negatives': neg}, f, indent=1); f.write('\n')
