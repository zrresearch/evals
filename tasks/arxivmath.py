"""ArXivMath (MathArena): final-answer questions written from recent arXiv papers, scored by rule with math-verify.

Rows come from a fixed JSONL (default: arxivmath-clean.jsonl next to this file). Each row: id, problem, answer, source
(arXiv id), month. The prompt is MathArena's own no-tool prompt for these months, byte for byte. The scorer takes the
last \\boxed{...} in the reply and checks it against the reference answer with math-verify (symbolic equivalence).

  inspect eval tasks/arxivmath.py -T epochs=2
"""
import json
import os

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate

HERE = os.path.dirname(os.path.abspath(__file__))
# MathArena's prompt for the 2026-03..06 sets (as stored in its *_outputs user_message, including the doubled backslash)
PROMPT = ("You are given a difficult question. Your task is to solve the problem.\n"
          "Put the final answer you find within \\\\boxed{}.\n\n\n{problem}")


def last_boxed(text):
    """content of the last \\boxed{...} (or \\fbox{...}) in text, braces matched; None if there is none"""
    if not text:
        return None
    best = None
    for tag in ("\\boxed{", "\\fbox{"):
        i = text.rfind(tag)
        if i >= 0 and (best is None or i > best[0]):
            best = (i, tag)
    if best is None:
        return None
    i = best[0] + len(best[1])
    depth, j = 1, i
    while j < len(text) and depth:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    return text[i:j - 1].strip() if depth == 0 else None


def _parse(expr):
    from math_verify import LatexExtractionConfig, parse
    e = expr.strip().strip("$").strip()
    if e.endswith("."):
        e = e[:-1]
    return parse(f"${e}$", extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
                 parsing_timeout=10)


RELATIONS = ("\\longrightarrow", "\\rightarrow", "\\to", "\\leq", "\\geq", "\\le", "\\ge", "\\approx",
             "\\sim", "\\simeq", "\\equiv", "\\cong", "=", "<", ">")
SPACING = ("\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad", "~")


def _top_level_split(expr):
    """split expr at relation symbols that sit outside every brace/paren group; returns [(segment, relation_after)]"""
    out, depth, cur, i = [], 0, "", 0
    while i < len(expr):
        c = expr[i]
        if c in "{([":
            depth += 1
        elif c in "})]":
            depth -= 1
        if depth == 0:
            hit = next((r for r in RELATIONS if expr.startswith(r, i)
                        and not (r[0] == "\\" and i + len(r) < len(expr) and expr[i + len(r)].isalpha())), None)
            if hit:
                out.append((cur, hit)); cur = ""; i += len(hit); continue
        cur += c; i += 1
    out.append((cur, None))
    return out


def _clean(seg):
    s = seg
    j = s.find("\\text")  # trailing prose ("for a.e. x", "with equality iff ...")
    if j > 0:
        s = s[:j]
    for sp in SPACING:
        s = s.replace(sp, " ")
    return s.strip().rstrip(".,;").strip()


def candidates(pred):
    """the whole boxed answer first, then each relation-separated part, right to left; parts after an \\approx
    (numeric approximations) are skipped"""
    parts = _top_level_split(pred)
    cands = [pred]
    if len(parts) > 1:
        cut = next((k for k, (_, r) in enumerate(parts) if r == "\\approx"), None)
        keep = parts[:cut + 1] if cut is not None else parts
        cands += [_clean(sg) for sg, _ in reversed(keep) if _clean(sg)]
    return cands


def equivalent(pred, gold):
    """True if pred (a LaTeX answer string), or one relation-separated part of it, is mathematically equivalent to
    gold per math-verify"""
    from math_verify import verify
    if pred is None:
        return False
    g = _parse(gold)
    if not g:
        return False
    for c in candidates(pred):
        p = _parse(c)
        if p and verify(g, p, timeout_seconds=10):
            return True
    return False


def grade(completion, gold):
    """(correct, extracted answer) for a full model reply"""
    ans = last_boxed(completion)
    return equivalent(ans, gold), ans


@scorer(metrics=[accuracy(), stderr()])
def arxivmath_scorer():
    async def score(state: TaskState, target: Target):
        ok, ans = grade(state.output.completion, target.text)
        return Score(value=CORRECT if ok else INCORRECT, answer=ans or "",
                     metadata={"boxed_found": ans is not None})
    return score


def load_rows(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


@task
def arxivmath(rows: str = "", epochs: int = 2):
    path = rows or os.path.join(HERE, "arxivmath-clean.jsonl")
    data = load_rows(path)
    samples = [Sample(id=r["id"], input=PROMPT.replace("{problem}", r["problem"]), target=r["answer"],
                      metadata={"source": r["source"], "month": r["month"]}) for r in data]
    return Task(dataset=MemoryDataset(samples, name="arxivmath"), solver=generate(), scorer=arxivmath_scorer(),
                epochs=epochs)
