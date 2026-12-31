#!/usr/bin/env python3
"""Fidelity tables of the DeepSeek V4.1 Flash paper, from the files in kl/ and fidelity/ next to this script.

  fidelity.py [--json OUT]

Table 6 and Table 10 (quality gate): share of the positions the engine wrote where its token is the top choice of our
FP32 re-run of DeepSeek's reference model code, with the Engram-off reference as the negative control
(fidelity/release-4x-fp32-agreement.json: release weights on four Sparks, 1,014 positions, bar 93.5% as recorded;
fidelity/exl3-mix-2x-fp32-agreement.json: our mix on two Sparks, 752 positions, bar 91.67% set in the plan before the run;
"floor" in the first file is the reference's own BF16 variant).
Table 8: held-out KL divergence from the release model and same-top-token share of the uniform 2.0, 2.5 and 3.0-bit
packs and of the two mixes (kl/exl3-mix-first-budget.json, kl/exl3-mix-chosen.json; ExLlamaV3 streamed forward over the
full vocabulary, 15,133 scored positions). "base_minus_mix" is the KL gain over all-2.5 with its 95% block-bootstrap
interval; "line_at_rate" is the straight line between all-2.5 and all-3.0 at the mix's mean bits.
Table 9: our chosen mix against two FITQ 2.0 packs on the same harness and held-out set; each pack scored twice
(run-a, run-b), compared position by position for bit identity (kl/*.positions.json: KL at each scored position).
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda p: json.load(open(os.path.join(HERE, p)))
res = {}

q4, q2 = J('fidelity/release-4x-fp32-agreement.json'), J('fidelity/exl3-mix-2x-fp32-agreement.json')
res['table6_release_4x'] = {'positions': q4['engine']['positions'], 'agree': q4['engine']['agree'],
                            'reference_bf16_agree': q4['floor']['agree'], 'engram_off_neg_agree': q4['neg']['agree'], 'bar': q4['bar_agree']}
res['table10_exl3_mix_2x'] = {'positions': q2['engine']['positions'], 'agree': q2['engine']['agree'],
                              'engram_off_neg_agree': q2['neg']['agree'], 'bar': 0.9167}

c, f = J('kl/exl3-mix-chosen.json'), J('kl/exl3-mix-first-budget.json')
res['table8'] = {
    'all_2.0': {'kl': c['kl']['u2.0'], 'top1': c['top1']['u2.0']},
    'all_2.5': {'kl': c['kl']['base_2.5'], 'top1': c['top1']['base_2.5']},
    'mix_first_budget': {'mean_bits': f['mean_rate'], 'kl': f['kl']['mix'], 'top1': f['top1']['mix']},
    'mix_chosen': {'mean_bits': c['mean_rate'], 'kl': c['kl']['mix'], 'top1': c['top1']['mix'],
                   'gain_over_all_2.5': c['base_minus_mix'][0], 'gain_ci95': c['base_minus_mix'][1:], 'line_at_mean_bits': c['line_at_rate']},
    'all_3.0': {'kl': c['kl']['u3.0'], 'top1': c['top1']['u3.0']},
}
assert f['kl']['base_2.5'] == c['kl']['base_2.5'] and f['kl']['u3.0'] == c['kl']['u3.0']

t9 = {}
for name in ('fitq2-2.60bpw', 'ours-exl3-2.725', 'fitq2-3.25bpw'):
    a, b = J(f'kl/{name}-run-a.json'), J(f'kl/{name}-run-b.json')
    pa, pb = J(f'kl/{name}-run-a.positions.json'), J(f'kl/{name}-run-b.positions.json')
    t9[name] = {'kl': a['kl'], 'top1': a['top1'], 'positions': a['positions'], 'per_position_values': len(pa),
                'runs_bit_identical': pa == pb and a['kl'] == b['kl'] and a['top1'] == b['top1']}
t9['ours_minus_fitq2_2.60_kl'] = t9['ours-exl3-2.725']['kl'] - t9['fitq2-2.60bpw']['kl']
t9['ours_same_as_table8'] = t9['ours-exl3-2.725']['kl'] == c['kl']['mix'] and t9['ours-exl3-2.725']['top1'] == c['top1']['mix']
res['table9'] = t9

print(f"Table 6: release weights, 4 Sparks: {res['table6_release_4x']['agree']:.1%} of {res['table6_release_4x']['positions']:,} "
      f"(reference BF16 {q4['floor']['agree']:.1%}; Engram-off control {q4['neg']['agree']:.1%}; bar {q4['bar_agree']:.1%})")
print(f"Table 10: our mix, 2 Sparks: {q2['engine']['agree']:.1%} of {q2['engine']['positions']} (Engram-off control {q2['neg']['agree']:.1%}; bar 91.67%)")
for k, v in res['table8'].items():
    print(f"Table 8: {k:16} KL {v['kl']:.4f}  same top token {v['top1']:.1%}")
m = res['table8']['mix_chosen']
print(f"Table 8: gain over all-2.5 {m['gain_over_all_2.5']:.4f} (95% {m['gain_ci95'][0]:.4f} to {m['gain_ci95'][1]:.4f}); line at {m['mean_bits']} bits {m['line_at_mean_bits']:.4f}")
for k in ('fitq2-2.60bpw', 'ours-exl3-2.725', 'fitq2-3.25bpw'):
    v = t9[k]
    print(f"Table 9: {k:16} KL {v['kl']:.4f} ({v['kl']:.6f})  same top token {v['top1']:.2%}  positions {v['positions']:,}  two runs bit-identical: {v['runs_bit_identical']}")
print(f"Table 9: ours minus FITQ2 2.60 bpw: {t9['ours_minus_fitq2_2.60_kl']:+.4f}; ours equals the Table 8 chosen mix: {t9['ours_same_as_table8']}")
if '--json' in sys.argv:
    with open(sys.argv[sys.argv.index('--json') + 1], 'w') as fo:
        json.dump(res, fo, indent=1); fo.write('\n')
