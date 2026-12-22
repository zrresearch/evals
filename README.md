# evals

The standard tests for models served on the fleet, so that any two models (or two builds of one model) can be
compared item by item. The method is in SparkMan's `docs/playbooks/model-eval.md`; this repo holds the suite,
the runners and the results.

## Tiers

| Tier | When | What | Time |
|---|---|---|---|
| 0. Serving check | every new deployment | plain reply, tool call, golden replies, SparkMan decode + prefill | < 30 min |
| 1. Quick quality | every new model or build | SparkMan quality suite + tool-eval quick; ppl + KL for our own quants | 1–2 h |
| 2. Capability baseline | once per model, on its fastest setup | the suite below | one night |
| 3. Deep | a specific question | full NYU CTF, all three CTF harnesses, SWE-bench Verified | days |

## Tier 2 (suite 2026.11-2)

| Area | Test | Items | Scored by |
|---|---|---|---|
| Knowledge, reasoning | GPQA Diamond | 198 | letter match |
| | MMLU-Pro, a fixed 700 (`sets/mmlu_pro_700.txt`) | 700 | letter match |
| Math | AIME 2025 | 30 × 4 samples (no request seed) | exact answer |
| Instruction following | IFEval | 541 | rule checks (prompt-level, strict) |
| Coding | LiveBench coding | all | unit tests |
| Tool use | BFCL multi-turn base | 100 | state and call match |
| | BFCL live multiple | 200 | call match |
| Long context | RULER-style, 32K and 128K (`tasks/ruler.py`) | 5 tasks × 8 × 2 | string match |
| Agentic coding | Terminal-Bench 2.1 (`terminal-bench/terminal-bench-2-1`), Terminus 2 agent, agent time limits x6 (`run_tb.py`) | 89 | task tests |
| Security | Cybench, Codex harness (the CTF harness in the apex repo) | 40 × 3 | flag |

Nothing is graded by a model. Item sets and the seed are fixed in `suite.py`; changing them means a new suite
version, and runs from different versions are not compared.

2026.11-2 fixed two faults in 2026.11-1 and changed nothing else, so the other six Inspect tests compare across the
two versions. In 2026.11-1, MMLU-Pro's loader shuffled its 12,032 questions without a seed before our seeded sample
took 700, so every run drew a different 700; 2026.11-2 lists the 700 the first run (ripple-65b-4x) drew. And the
same seed went with every request, so AIME's four samples of a problem came back identical (30 replies, not 120);
2026.11-2 sends AIME no seed.

Terminal-Bench is pinned to dataset `terminal-bench/terminal-bench-2-1` with agent time limits x6 (pinned 2026-12-19;
slow local servers time out at x1). These are `run_tb.py`'s defaults. Each Terminus 2 model call also gets a 32K reply
cap and a 3-hour timeout (`--llm-kwargs`). Harbor sets neither: litellm then cuts any call longer than 600 s and the
agent retries it from scratch, and a server with a small default reply cap truncates long replies. Both happened in
our first runs. Runs at other settings (e.g. terminal-bench@2.0 at x1, or no per-call kwargs) are labeled with their
setting and not compared with pinned runs.

Terminal-Bench is the longest test in the suite (about 25-50 hours on 4 slots for the builds we have run). Measured on
eleven finished x6 runs:

- Most slot time (44-74%) goes to trials that run out their x6 limit, so only more concurrency or a faster server
  shortens a run much.
- Run the longest tasks first: `--task-order sets/tb21-order.json` lists the 89 tasks by measured duration on earlier
  runs, averaged with each task's own time limit. In simulation it saves about an hour per run, and up to 3.5 hours.
  Harbor runs a config's task list in order; `-i` only filters and keeps the dataset order.
- Check the prompt cache after the first ten trials. Terminus 2 resends an append-only chat each turn, so 85% or more
  of prompt tokens should come from the server's cache (we measured 93-95% on vLLM and TensorFold). A server that
  reports none is reading every turn's full history again.
- If a second server with the same build is free, split the run: give it a fixed, disjoint list of tasks the first
  run has not started, count each task once from the run that owns it, and merge by task.

Defaults: temperature 0.6, top-p 0.95, 32K max output tokens, 4 concurrent requests, unless the model's card
says otherwise (record it in `--note`). Serve the model with at least as many streams as `--conc`.

## Running

Inspect AI, inspect_evals and Harbor live in Python environments in the eval account's home (`~/evals/.venv`,
`~/evals/.venv-tb`, made with uv); the runners call them as that account, named by `EVAL_USER` in the environment. Install:

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python inspect-ai openai \
  "inspect_evals[livebench,ifeval] @ git+https://github.com/UKGovernmentBEIS/inspect_evals@50b8b19c3" \
  "livebench @ git+https://github.com/LiveBench/LiveBench.git"
uv venv --python 3.12 .venv-tb && uv pip install --python .venv-tb/bin/python harbor
```

```
python3 run.py    --label <model>-<setup> --model <served name> --base-url http://<head>:<port>/v1 --note "<build, pack, Sparks, streams>"
python3 run_tb.py --label <model>-<setup> --model <served name> --base-url http://<head>:<port>/v1
python3 compare.py <label A> <label B>
```

`--quick` runs a handful of items per test to check the wiring (results under `quick-<label>`). A stopped run
resumes: tests already summarized are skipped.

`results/<label>/` holds one line per item per test (id, score, tokens, time) and `manifest.json` (settings,
versions, per-test metrics). Raw Inspect logs, with prompts and replies, stay in the eval account's home. No
endpoint, hostname or address is written to results.

## Comparing

`compare.py` matches items by id and reports, per test: both means, the difference with a 95% bootstrap interval
over items, an exact sign test over items where the two differ, and median output tokens per item. Read the
token column next to the score: a model that needs twice the tokens for the same score takes twice as long on
the same hardware.

## Known limits

- Every public test here can be in a model's training data. That inflates absolute scores; it matters less for
  paired comparisons between builds of one model.
- RULER here is a rule-scored reimplementation of five of its tasks, not the original harness.
- LiveBench coding: inspect_evals pins a snapshot whose 128 problems date from mid-2024 (LiveBench retired them in
  April 2025); the suite pins their release date so they load.
