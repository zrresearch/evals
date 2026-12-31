# DeepSeek V4.1 Flash 1214 on Two and Four Sparks: results and analysis

The data and scripts behind the paper [DeepSeek V4.1 Flash 1214 on Two and Four Sparks: a Blind Build](https://zrresearch.org/research/deepseek-v41-flash-on-sparks):
our own mixed-bit EXL3 pack of DeepSeek V4.1 Flash 1214 (2.725 bits a routed weight) on two DGX Sparks against
DeepSeek's release weights on four, on the ZR Evaluation Suite (2026.11-2) and Terminal-Bench 2.1 at 6x agent time,
with the KL and reference-agreement figures for the pack and two FITQ 2.0 packs of the same release.

## Results (per item, in `results/`)

| What | Our EXL3 mix, 2 Sparks | Release weights, 4 Sparks |
| --- | --- | --- |
| ZR Evaluation Suite, 8 tests | `dsv41-1214-own-exl3-m2-2x` | `dsv41-1214-native-4x` |
| Terminal-Bench 2.1 at 6x (merged) | `dsv41-1214-own-exl3-m2-2x-tb21x6` | `dsv41-1214-native-4x-tb21x6` |
| Terminal-Bench 2.1 parts | `terminal_bench.part1-raw.jsonl` in the merged folder, `-tb21x6-p2`, `-tb21x6-p3` | `-tb21x6-pb1` (all 89 tasks) |

Our mix's Terminal-Bench run ran in three parts on two server instances of the same build; each merged file counts every
task once, from the part it was assigned to (`part` field), and its manifest lists the 5 part-1 trials that are not
counted. A task stopped at the agent time limit is scored as its tests found it: its row carries `error: true` and
`limit: "AgentTimeoutError"`, and the paper counts it under timed out, not errored. `cap_hit` marks a task with at least
one reply at the 32,768-token cap. `results/compare-dsv41-1214-own-exl3-m2-2x-vs-dsv41-1214-native-4x.json` is
`compare.py`'s paired comparison of the 8 Inspect tests; `compare.py` drops rows with `error: true`, so Terminal-Bench's
paired comparison over all 89 tasks is `paired.py`'s.

## Scripts (this folder)

| Script | Paper | Output |
| --- | --- | --- |
| `account.py <label> [test ...]` | Tables 15 and 16: accounting before score (expected, scored, errored, timed out, cap-hit, mean reply, score ± SE) | printed |
| `paired.py --json OUT` | Table 17: items right on only one build, exact McNemar p | `paired.json` |
| `length_check.py --json OUT` | Table 18: the length check with its planted negative controls | `length-check.json` |
| `mmlu_length.py --json OUT` | Section 6, "Where MMLU-Pro's extra length is" | `mmlu-length.json` |
| `fidelity.py --json OUT` | Tables 6, 8, 9 and 10: agreement with the FP32 reference, held-out KL | `fidelity.json` |

Bootstraps resample items, 10,000 times, seed 2026. The scripts read `results/` of this repo (set `RESULTS` to use
another folder) and the files in this folder, and need only the Python standard library. Run from this folder, each
reproduces the JSON file next to it byte for byte.

## Data (this folder)

- `mmlu-pro-reasoning.jsonl`: per MMLU-Pro item and build, the subject and the engine's `reasoning_tokens` count, taken
  from the sample in each run's Inspect log whose `output_tokens` equals the results row (our mix's run was resumed
  after a power cut, so its log holds some items twice).
- `kl/exl3-mix-first-budget.json`, `kl/exl3-mix-chosen.json`: held-out KL divergence from the release model over the
  full vocabulary (ExLlamaV3 streamed forward, 15,133 scored positions) for the uniform 2.0, 2.5 and 3.0-bit packs and
  the mix at the first and the final size budget (Table 8). Files a Spark in Table 8 come from the safetensors headers
  and are not in these files.
- `kl/<pack>-run-a.json`, `-run-b.json`: the same measurement for the 2.60-bpw and 3.25-bpw FITQ 2.0 packs, decoded to
  FP16 with the reader in FITQ 2.0.4, and for our chosen mix, each scored twice on one workstation GPU (Table 9);
  `.positions.json` holds the KL at each scored position, `.cover.json` the decoder's coverage of each FITQ pack.
- `fidelity/release-4x-fp32-agreement.json`, `fidelity/exl3-mix-2x-fp32-agreement.json`: the quality gates of Tables 6
  and 10. The bar for our mix, 91.67%, was set in the plan before the run (3 points under the mix's 94.7% in
  ExLlamaV3 against the same reference).
