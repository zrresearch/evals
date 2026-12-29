# Muse Glimmer 1.5 on One Spark: results and analysis

The data and scripts behind the paper [Muse Glimmer 1.5 on One Spark](https://zrresearch.org/research/muse-glimmer-on-one-spark):
Meta's NVFP4 build of Muse Glimmer 1.5 against Inkling 2 Mini and Qwen4-35B-A3B, all three at the settings in Meta's
evaluation methodology, on the ZR Evaluation Suite (2026.11-2), Terminal-Bench 2.1 at 6x agent time (run twice) and a
post-cutoff math set.

## Results (per item, in `results/`)

| What | Muse Glimmer 1.5 | Inkling 2 Mini | Qwen4-35B-A3B |
| --- | --- | --- | --- |
| ZR Evaluation Suite, 8 tests | `muse-glimmer-15-nvfp4-1x` | `inkling-2-mini-1x-v3-meta` | `qwen4-35b-a3b-bf16-meta` |
| Post-cutoff set (arXivMath, merged) | `muse-glimmer-15-nvfp4-1x-arxivmath` | `inkling-2-mini-1x-v3-meta-arxivmath` | `qwen4-35b-a3b-bf16-meta-arxivmath` |
| Terminal-Bench 2.1, run 1 (merged) | `tb21-t2-6x-muse-glimmer-15-nvfp4-1x-merged` | `tb21-t2-6x-inkling-2-mini-1x-v3-meta-merged` | `tb21-t2-6x-qwen4-35b-a3b-bf16-meta-merged` |
| Terminal-Bench 2.1, run 2 (merged) | `tb21-t2-6x-r2-muse-glimmer-15-nvfp4-1x-p1-merged` | `tb21-t2-6x-r2-inkling-2-mini-1x-v3-meta-p1-merged` | `tb21-t2-6x-r2-qwen4-35b-a3b-bf16-meta-p1-merged` |

The split runs' parts (`-p1` ... `-p6`, `-left1`, `-left2`, `-p2` ... `-p5`) are included; each merged file counts every
task or sample once, from the part it was assigned to. `results/compare-*muse-glimmer*` are `compare.py`'s paired
comparisons. The post-cutoff task is `tasks/arxivmath.py` with its rows in `tasks/arxivmath-clean.jsonl` (152 problems
from MathArena's arXivMath sets for March to June 2026, CC BY-SA 4.0; `suite.py` tier `x`, test `arxivmath`).

## Scripts (this folder)

| Script | Paper | Output |
| --- | --- | --- |
| `account.py <label> [test ...]` | Tables 8 to 10: accounting before score (expected, scored, errored, limit, cap-hit) | printed |
| `claims.py --json OUT` | Tables 13 to 15: paired differences, output-token ratios, claim verdicts C1 to C4 | `claims.json` |
| `arxivmath_compare.py --json OUT` | Table 9: the post-cutoff comparison | `arxivmath-11b.json` |
| `tb_r2_compare.py --json OUT` | Tables 11 and 12, claim C2: the Terminal-Bench repeat | `tb-r2.json` |

Paired bootstrap over items, 10,000 resamples, seed 2026. The scripts read `results/` of this repo (set `RESULTS` to
use another folder) and need only the Python standard library. Run from this folder, each reproduces the JSON file
next to it byte for byte.
