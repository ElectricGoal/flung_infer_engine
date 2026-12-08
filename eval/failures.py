"""Categorize HumanEval failures of one engine result file (re-runs the sandbox, CPU only).

  python eval/failures.py results/engine_gptq_humaneval_s64.jsonl
"""
import collections
import json
import re
import sys

from tasks import extract_code, load_humaneval, run_sandboxed

items = {it["id"]: it for it in load_humaneval(n=164, stride=1)}
rows = [json.loads(l) for l in open(sys.argv[1])]
bad = [r for r in rows if not r["correct"]]
cat, ex = collections.Counter(), {}
for r in bad:
    it = items[r["id"].split("@")[0]]
    prog = extract_code(r["text"], it["prompt"]) + "\n\n" + it["test"] + f"\n\ncheck({it['entry_point']})\n"
    ok, out = run_sandboxed(prog)
    k = "timeout" if out == "timeout" else (re.findall(r"(\w+Error)", out) or ["other"])[-1]
    if "```" not in r["text"]:
        k += " (no code block)"
    cat[k] += 1
    ex.setdefault(k, (r["id"], out[-300:]))
print(len(bad), "failures of", len(rows), cat.most_common())
for k, (i, out) in ex.items():
    print("==", k, i, "\n", out)
