#!/usr/bin/env python3
"""Where MMLU-Pro's extra length is (section 6 of the DeepSeek V4.1 Flash paper, after Table 18). Descriptive only:
the length check's verdict and bar are unchanged.

  mmlu_length.py [--json OUT]      (reads results/ of this repo; RESULTS=<dir> overrides)

Scores and output tokens come from results/<label>/mmlu_pro.jsonl. The split of each reply into reasoning and final
answer, and each question's subject, come from mmlu-pro-reasoning.jsonl next to this script: the engine's
reasoning_tokens count and the subject field of the matching sample in each run's Inspect log (for our mix's resumed
run, the sample whose output_tokens equals the results row). Paired over the 700 items; 95% intervals by bootstrap over
items (10,000 resamples, seed 2026).
"""
import json, os, random, statistics as st, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get('RESULTS', os.path.join(HERE, '..', '..', 'results'))
MIX, REL = 'dsv41-1214-own-exl3-m2-2x', 'dsv41-1214-native-4x'

rea = defaultdict(dict)
for l in open(os.path.join(HERE, 'mmlu-pro-reasoning.jsonl')):
    r = json.loads(l); rea[r['label']][str(r['id'])] = r


def load(label):
    out = {}
    for l in open(f'{R}/{label}/mmlu_pro.jsonl'):
        r = json.loads(l); i = str(r['id']); x = rea[label][i]
        assert x['output_tokens'] == r['output_tokens'], f'{label} {i}: token count differs from results'
        out[i] = {'out': r['output_tokens'], 'rea': x['reasoning_tokens'], 'ans': r['output_tokens'] - x['reasoning_tokens'],
                  'right': r['score'] == 1, 'subject': x['subject']}
    return out


O, N = load(MIX), load(REL)
ks = sorted(set(O) & set(N)); n = len(ks)  # ids sorted as strings: the bootstrap draws follow this order
assert n == 700 and all(O[k]['subject'] == N[k]['subject'] for k in ks)
mean = lambda d, f, kk=ks: sum(d[k][f] for k in kk) / len(kk)
diff = {f: mean(O, f) - mean(N, f) for f in ('out', 'rea', 'ans')}
rng = random.Random(2026); bs = {f: [] for f in diff}
for _ in range(10000):
    idx = rng.choices(ks, k=n)
    for f in diff:
        bs[f].append(sum(O[k][f] - N[k][f] for k in idx) / n)
ci = {f: [sorted(v)[249], sorted(v)[9749]] for f, v in bs.items()}
d = sorted(((O[k]['out'] - N[k]['out'], k) for k in ks), reverse=True); tot = sum(x for x, _ in d)
top10 = d[:10]
res = {
    'items': n, 'mix_mean': mean(O, 'out'), 'release_mean': mean(N, 'out'),
    'diff': diff['out'], 'diff_reasoning': diff['rea'], 'diff_answer': diff['ans'], 'reasoning_share': diff['rea'] / diff['out'],
    'ci95': {'diff': ci['out'], 'reasoning': ci['rea'], 'answer': ci['ans']},
    'median_paired_diff': st.median(x for x, _ in d),
    'mix_longer': sum(1 for x, _ in d if x > 0), 'mix_shorter': sum(1 for x, _ in d if x < 0), 'equal': sum(1 for x, _ in d if x == 0),
    'top10_share': sum(x for x, _ in top10) / tot,
    'top10_release_right_mix_wrong': sum(1 for _, k in top10 if N[k]['right'] and not O[k]['right']),
    'by_outcome': {}, 'by_subject': {},
}
for name, f in (('both right', lambda k: N[k]['right'] and O[k]['right']), ('only mix wrong', lambda k: N[k]['right'] and not O[k]['right']),
                ('only release wrong', lambda k: O[k]['right'] and not N[k]['right']), ('both wrong', lambda k: not N[k]['right'] and not O[k]['right'])):
    kk = [k for k in ks if f(k)]
    res['by_outcome'][name] = {'items': len(kk), 'release_mean': mean(N, 'out', kk), 'mix_mean': mean(O, 'out', kk),
                               'share_of_net_extra': sum(O[k]['out'] - N[k]['out'] for k in kk) / tot}
subj = defaultdict(list)
for k in ks:
    subj[N[k]['subject']].append(k)
for s, kk in sorted(subj.items(), key=lambda x: -sum(O[k]['out'] - N[k]['out'] for k in x[1])):
    res['by_subject'][s] = {'items': len(kk), 'diff_per_reply': mean(O, 'out', kk) - mean(N, 'out', kk),
                            'share_of_net_extra': sum(O[k]['out'] - N[k]['out'] for k in kk) / tot}
print(f"MMLU-Pro, {n} paired items: mix {res['mix_mean']:,.1f} vs release {res['release_mean']:,.1f} output tokens a reply; "
      f"difference {diff['out']:+.1f} = reasoning {diff['rea']:+.1f} ({res['reasoning_share']:.0%}; 95% {ci['rea'][0]:+.0f} to {ci['rea'][1]:+.0f}) "
      f"+ answer {diff['ans']:+.1f} (95% {ci['ans'][0]:+.1f} to {ci['ans'][1]:+.1f})")
print(f"median paired difference {res['median_paired_diff']:+g}; mix longer on {res['mix_longer']}, shorter on {res['mix_shorter']}, "
      f"equal on {res['equal']}; the 10 largest differences carry {res['top10_share']:.0%} of the net extra "
      f"({res['top10_release_right_mix_wrong']} of them right on the release weights only)")
for name, v in res['by_outcome'].items():
    print(f"  {name:19} {v['items']:3} items: release {v['release_mean']:5,.0f}, mix {v['mix_mean']:5,.0f}; {v['share_of_net_extra']:6.1%} of the net extra")
for s, v in res['by_subject'].items():
    print(f"  {s:19} {v['items']:3} items: {v['diff_per_reply']:+5.0f} tokens a reply; {v['share_of_net_extra']:6.1%} of the net extra")
if '--json' in sys.argv:
    with open(sys.argv[sys.argv.index('--json') + 1], 'w') as f:
        json.dump(res, f, indent=1); f.write('\n')
