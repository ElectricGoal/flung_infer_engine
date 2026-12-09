"""HumanEval failure audit and extraction-only re-scoring of saved engine replies (CPU, no GPU).

  python eval/he_audit.py results/engine_gptq_a8_humaneval_s64.jsonl [more.jsonl ...]

For every row: re-runs the current extraction (must reproduce the saved `correct` flag), classifies each
failure, and re-scores the same reply under alternative extractions so extraction-only fixes are measured
without new generations. Prints per-file counts and a paired comparison of each alternative vs current.
"""
import collections
import json
import re
import sys

from compare import paired
from tasks import extract_code, load_humaneval, run_sandboxed


# shortcut: legacy extraction kept verbatim (pre 2026-12-09) so saved `correct` flags reproduce; drop when
# no result file scored with it is still in use.
def legacy_extract(text: str, prompt: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = max(blocks, key=len) if blocks else text
    if "def " not in code:
        return prompt + code
    header = "\n".join(l for l in prompt.splitlines() if l.startswith(("import ", "from ")))
    return header + "\n\n" + code


FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def with_prompt(code: str, prompt: str) -> str:
    """Full prompt (imports + helper functions + stub) before the extracted code; later defs win."""
    return code if code.startswith(prompt) else prompt + "    pass\n\n" + code


def x_all_blocks(text: str, prompt: str) -> str:
    """All fenced blocks joined in order instead of the longest one."""
    blocks = FENCE.findall(text)
    return legacy_extract("```python\n" + "\n\n".join(blocks) + "```" if len(blocks) > 1 else text, prompt)


# "current" = extraction the saved flags were scored with; "fixed" = tasks.extract_code (stray fence lines
# dropped, a stripped bare body re-indented).
EXTRACT = {"current": legacy_extract, "fixed": extract_code,
           "prompt_prefix": lambda t, p: with_prompt(legacy_extract(t, p), p),
           "all_blocks": x_all_blocks,
           "fixed+prompt_prefix": lambda t, p: with_prompt(extract_code(t, p), p)}


def run(code: str, it: dict) -> tuple[bool, str]:
    return run_sandboxed(code + "\n\n" + it["test"] + f"\n\ncheck({it['entry_point']})\n")


def _compiles(code: str) -> bool:
    try:
        compile(code, "prog", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def classify(text: str, code: str, out: str, it: dict) -> str:
    if "```" not in text:
        return "no code block"
    if not FENCE.search(text):
        return "unpaired fence (" + ("syntax error" if not _compiles(code) else "runs") + ")"
    if not _compiles(code):
        return "syntax error"
    if out == "timeout":
        return "timeout"
    if f"def {it['entry_point']}" not in code:
        return "entry point missing"
    err = (re.findall(r"^(\w+(?:Error|Exception))\b", out, re.M) or ["other"])[-1]
    if err == "AssertionError":
        return "wrong logic (assert)"
    if err == "NameError":
        name = (re.findall(r"name '(\w+)' is not defined", out) or ["?"])[-1]
        return f"NameError ({'helper from prompt' if f'def {name}' in it['prompt'] else 'import' if name in ('math', 're', 'List', 'Tuple', 'Optional', 'Any', 'hashlib', 'collections', 'itertools') else 'other'})"
    return f"runtime {err}"


def audit(path: str, items: dict) -> dict:
    rows = [json.loads(l) for l in open(path)]
    ok = {k: {} for k in EXTRACT}
    cats, examples, mismatch = collections.Counter(), {}, 0
    for r in rows:
        it = items[r["id"].split("@")[0]]
        seen = {}  # identical program -> identical result (sandbox is deterministic up to timeouts)
        for name, fn in EXTRACT.items():
            code = fn(r["text"], it["prompt"])
            passed, out = seen[code] if code in seen else seen.setdefault(code, run(code, it))
            ok[name][r["id"]] = passed
            if name == "current":
                mismatch += passed != r["correct"]
                if not passed:
                    c = classify(r["text"], code, out, it)
                    cats[c] += 1
                    examples.setdefault(c, []).append(r["id"])
    return {"rows": rows, "ok": ok, "cats": cats, "examples": examples, "mismatch": mismatch}


def per(ok: dict) -> dict:
    """compare.paired input: {problem: {seed: passed}}."""
    out = {}
    for i, v in ok.items():
        pid, seed = i.split("@")
        out.setdefault(pid, {})[int(seed)] = v
    return {"per": out}


def main():
    items = {it["id"]: it for it in load_humaneval(n=164, stride=1)}
    for path in sys.argv[1:]:
        a = audit(path, items)
        n = len(a["rows"])
        print(f"== {path}: {n} rows, current pass {sum(a['ok']['current'].values())} "
              f"({100 * sum(a['ok']['current'].values()) / n:.2f}%), saved-flag mismatches {a['mismatch']}")
        for c, k in a["cats"].most_common():
            print(f"   {k:4d}  {c:28s} e.g. {', '.join(a['examples'][c][:6])}")
        for name in EXTRACT:
            if name == "current":
                continue
            gain = [i for i, v in a["ok"][name].items() if v and not a["ok"]["current"][i]]
            loss = [i for i, v in a["ok"][name].items() if not v and a["ok"]["current"][i]]
            print(f"   alt {name:15s} pass {100 * sum(a['ok'][name].values()) / n:.2f}%  +{len(gain)} {gain[:8]}  -{len(loss)} {loss[:8]}"
                  f"  paired {paired(per(a['ok']['current']), per(a['ok'][name]))}")


if __name__ == "__main__":
    main()
